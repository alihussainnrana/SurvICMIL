"""Shared inference, leave-one-out context scoring, shortcut-gate, and protocol-guard helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence
import warnings

import numpy as np
from scipy import stats
from sklearn.model_selection import GroupKFold
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored, concordance_index_ipcw
from sksurv.nonparametric import CensoringDistributionEstimator
import torch

from icmil.survival_model import SurvivalICMIL
from pipeline.metrics import make_sksurv_y
from pipeline.models import _neg_breslow_pll


@torch.no_grad()
def predict_survival_icmil_ens20x20(
    model: SurvivalICMIL,
    ens_ctx_np: np.ndarray,
    t_ctx: np.ndarray,
    e_ctx: np.ndarray,
    ens_qry_np: np.ndarray,
    eval_grid: np.ndarray,
    device: torch.device,
    subset_batch: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Run frozen SurvivalICMIL across random 20-patch subsets and average subset risk/survival predictions."""
    n_subsets = ens_ctx_np.shape[0]
    q_len = ens_qry_np.shape[1]
    all_risks = np.empty((n_subsets, q_len), dtype=np.float64)
    all_survs = np.empty((n_subsets, q_len, len(eval_grid)), dtype=np.float64)

    t_ctx_base = torch.from_numpy(np.ascontiguousarray(t_ctx, dtype=np.float32)).to(device)
    e_ctx_base = torch.from_numpy(np.ascontiguousarray(e_ctx, dtype=np.float32)).to(device)
    use_bf16 = device.type == "cuda"

    for s0 in range(0, n_subsets, subset_batch):
        s1 = min(s0 + subset_batch, n_subsets)
        b_sub = s1 - s0
        X_c = torch.from_numpy(np.ascontiguousarray(ens_ctx_np[s0:s1], dtype=np.float32)).to(device)
        X_q = torch.from_numpy(np.ascontiguousarray(ens_qry_np[s0:s1], dtype=np.float32)).to(device)
        t_c = t_ctx_base.unsqueeze(0).expand(b_sub, -1)
        e_c = e_ctx_base.unsqueeze(0).expand(b_sub, -1)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(X_c, t_c, e_c, X_q)

        r_b = out["risk"].float().cpu().numpy().astype(np.float64)
        s_bins_b = out["survival"].float().cpu().numpy().astype(np.float64)
        t_scales = out["time_scale"].float().cpu().numpy().astype(np.float64)
        num_bins = s_bins_b.shape[-1]

        for bi in range(b_sub):
            all_risks[s0 + bi] = r_b[bi]
            knot_t = np.concatenate(
                [[0.0], (np.arange(1, num_bins + 1, dtype=np.float64) / float(num_bins)) * float(t_scales[bi])]
            )
            for qi in range(q_len):
                knot_s = np.concatenate([[1.0], s_bins_b[bi, qi]])
                all_survs[s0 + bi, qi] = np.interp(
                    eval_grid, knot_t, knot_s, left=1.0, right=float(s_bins_b[bi, qi, -1])
                )

    mean_risk = np.mean(all_risks, axis=0)
    mean_surv = np.clip(np.mean(all_survs, axis=0), 0.0, 1.0)
    return mean_risk, mean_surv


@torch.no_grad()
def compute_exact_loo_context_risks(
    model: SurvivalICMIL,
    ens50_ctx_np: np.ndarray,
    t_ctx: np.ndarray,
    e_ctx: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Compute exact leave-one-out SurvivalICMIL risk scores for all C context patients."""
    n_sub, n_ctx, _n_inst, _n_feat = ens50_ctx_np.shape
    sub_b = 50 if n_ctx <= 100 else 25
    use_bf16 = device.type == "cuda"

    X_gpu = torch.from_numpy(np.ascontiguousarray(ens50_ctx_np, dtype=np.float32)).to(device)
    t_gpu = torch.from_numpy(np.ascontiguousarray(t_ctx, dtype=np.float32)).to(device).unsqueeze(0).expand(n_sub, -1)
    e_gpu = torch.from_numpy(np.ascontiguousarray(e_ctx, dtype=np.float32)).to(device).unsqueeze(0).expand(n_sub, -1)

    loo_risks = np.empty(n_ctx, dtype=np.float64)
    for i in range(n_ctx):
        risk_sum = 0.0
        for s0 in range(0, n_sub, sub_b):
            s1 = min(s0 + sub_b, n_sub)
            X_c = torch.cat([X_gpu[s0:s1, :i], X_gpu[s0:s1, i + 1 :]], dim=1)
            t_c = torch.cat([t_gpu[s0:s1, :i], t_gpu[s0:s1, i + 1 :]], dim=1)
            e_c = torch.cat([e_gpu[s0:s1, :i], e_gpu[s0:s1, i + 1 :]], dim=1)
            X_q = X_gpu[s0:s1, i : i + 1]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(X_c, t_c, e_c, X_q)
            risk_sum += float(out["risk"].float().sum().item())
        loo_risks[i] = risk_sum / float(n_sub)

    del X_gpu, t_gpu, e_gpu
    return loo_risks


def compute_scale_free_uno_c(
    t_ctx: np.ndarray,
    e_ctx: np.ndarray,
    t_qry: np.ndarray,
    e_qry: np.ndarray,
    risk_qry: np.ndarray,
    min_censor_surv: float = 0.05,
) -> tuple[float, float]:
    """Compute Uno IPCW C-index with a unit-scale-invariant interior horizon tau."""
    scale = max(float(np.median(t_ctx)), 1e-8)
    tc = np.asarray(t_ctx, dtype=np.float64) / scale
    tq = np.asarray(t_qry, dtype=np.float64) / scale
    ec = np.asarray(e_ctx, dtype=bool)
    eq = np.asarray(e_qry, dtype=bool)
    r = np.nan_to_num(np.asarray(risk_qry, dtype=np.float64), nan=0.0, posinf=1e6, neginf=-1e6)

    y_ctx = make_sksurv_y(tc, ec)
    y_qry = make_sksurv_y(tq, eq)

    if int(ec.sum()) == 0 or int(eq.sum()) == 0:
        if int(eq.sum()) == 0:
            return 0.5, float("nan")
        hc = float(concordance_index_censored(eq, tq, r)[0])
        return hc, float("nan")

    cens_est = CensoringDistributionEstimator().fit(y_ctx)
    max_ctx_ev = float(np.max(tc[ec]))
    upper_cap = min(max_ctx_ev, float(np.max(tc)) * 0.99, float(np.max(tq)) * 0.99)
    lo = float(np.min(tc))
    if upper_cap <= lo:
        upper_cap = max_ctx_ev

    cand = np.linspace(lo, upper_cap, 400)
    g_vals = cens_est.predict_proba(cand)
    valid = g_vals >= min_censor_surv
    if np.any(valid):
        tau_scaled = float(cand[valid][-1])
    else:
        pos = g_vals > 1e-4
        tau_scaled = float(cand[pos][-1]) if np.any(pos) else upper_cap * 0.95

    for tau_try in (tau_scaled, max_ctx_ev * 0.999, None):
        try:
            uno = float(concordance_index_ipcw(y_ctx, y_qry, r, tau=tau_try)[0])
            if np.isfinite(uno):
                return uno, float((tau_try if tau_try is not None else max_ctx_ev) * scale)
        except Exception:
            continue

    hc = float(concordance_index_censored(eq, tq, r)[0])
    return hc, float(upper_cap * scale)


def extract_single_bag_raw_summaries(
    X_task: np.ndarray,
    mask_task: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute context-free per-patient bag summaries strictly from each bag alone."""
    n_pat, _, d_feat = X_task.shape
    inv_sqrt_d = 1.0 / np.sqrt(float(d_feat))
    stats_16 = np.zeros((n_pat, 16), dtype=np.float64)
    pooled_3d = np.zeros((n_pat, 3 * d_feat), dtype=np.float64)

    for i in range(n_pat):
        valid = X_task[i, mask_task[i]].astype(np.float64, copy=False)
        m_i = valid.shape[0]
        if m_i == 0:
            continue

        p_norms = np.linalg.norm(valid, axis=1) * inv_sqrt_d
        n_mean = float(np.mean(p_norms))
        n_std = float(np.std(p_norms))
        n_q50, n_q75, n_q90, n_q95 = np.quantile(p_norms, [0.50, 0.75, 0.90, 0.95])
        n_max = float(np.max(p_norms))

        c_mean = np.mean(valid, axis=0)
        c_std = np.std(valid, axis=0)
        c_q50, c_q90 = np.quantile(valid, [0.50, 0.90], axis=0)
        c_tail = c_q90 - c_q50

        centered_norms = np.linalg.norm(valid - c_mean[None, :], axis=1) * inv_sqrt_d
        cn_mean = float(np.mean(centered_norms))
        cn_std = float(np.std(centered_norms))
        cn_q90, cn_q95 = np.quantile(centered_norms, [0.90, 0.95])
        cn_max = float(np.max(centered_norms))

        stats_16[i] = [
            np.log1p(float(m_i)),
            n_mean,
            n_std,
            float(n_q50),
            float(n_q75),
            float(n_q90),
            float(n_q95),
            n_max,
            float(n_q90 - n_q50),
            cn_mean,
            cn_std,
            float(cn_q90),
            float(cn_q95),
            cn_max,
            float(np.mean(c_std)),
            float(np.quantile(c_tail, 0.90)),
        ]
        pooled_3d[i, :d_feat] = c_mean
        pooled_3d[i, d_feat : 2 * d_feat] = c_std
        pooled_3d[i, 2 * d_feat :] = c_q90

    return stats_16, pooled_3d


def extract_full_25d_bag_features(X_task: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract 166 context-free pooled bag features (16 norm/dispersion + 150 coordinate stats)."""
    n_bags, bag_size, _d_feat = X_task.shape
    mask_all = np.ones((n_bags, bag_size), dtype=bool)
    stats_16, _ = extract_single_bag_raw_summaries(X_task, mask_all)

    xf = X_task.astype(np.float64, copy=False)
    c_mean = xf.mean(axis=1)
    c_std = xf.std(axis=1)
    c_min = xf.min(axis=1)
    c_max = xf.max(axis=1)
    c_q50 = np.quantile(xf, 0.50, axis=1)
    c_q90 = np.quantile(xf, 0.90, axis=1)
    full_166 = np.hstack([stats_16, c_mean, c_std, c_min, c_max, c_q50, c_q90])
    return full_166, stats_16


def fit_single_global_ridge_cox(
    X_train: np.ndarray,
    t_train_norm: np.ndarray,
    e_train: np.ndarray,
    task_groups: np.ndarray,
) -> tuple[CoxPHSurvivalAnalysis, float, float]:
    """Fit ONE CoxPHSurvivalAnalysis model across pooled training tasks with 5-fold task-grouped CV."""
    y_train = make_sksurv_y(t_train_norm, e_train)
    n_samples = X_train.shape[0]
    alphas = float(n_samples) * np.logspace(-3.0, 2.5, 14)
    gkf = GroupKFold(n_splits=5)

    best_alpha = float(alphas[len(alphas) // 2])
    best_val_nll = np.inf

    for alpha in alphas:
        fold_nlls: list[float] = []
        ok = True
        for tr_idx, va_idx in gkf.split(X_train, e_train, groups=task_groups):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    est = CoxPHSurvivalAnalysis(
                        alpha=float(alpha), ties="breslow", n_iter=200, tol=1e-6
                    )
                    est.fit(X_train[tr_idx], y_train[tr_idx])
                    eta_va = est.predict(X_train[va_idx])
                if not np.all(np.isfinite(eta_va)):
                    ok = False
                    break
                va_nll = 0.0
                for g in np.unique(task_groups[va_idx]):
                    m_g = task_groups[va_idx] == g
                    va_nll += _neg_breslow_pll(
                        eta_va[m_g], t_train_norm[va_idx][m_g], e_train[va_idx][m_g]
                    )
                fold_nlls.append(va_nll)
            except Exception:
                ok = False
                break
        if ok and fold_nlls:
            mean_nll = float(np.mean(fold_nlls))
            if mean_nll < best_val_nll:
                best_val_nll = mean_nll
                best_alpha = float(alpha)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final_cox = CoxPHSurvivalAnalysis(
            alpha=best_alpha, ties="breslow", n_iter=300, tol=1e-7
        )
        final_cox.fit(X_train, y_train)
    return final_cox, best_alpha, best_val_nll


def _mean_and_ci95(values: np.ndarray, n_boot: int = 10_000, seed: int = 20260301) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    mean_v = float(np.mean(arr))
    sd_v = float(np.std(arr, ddof=1))
    se_v = float(sd_v / np.sqrt(n))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_t_low = mean_v - t_crit * se_v
    ci_t_high = mean_v + t_crit * se_v

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[boot_idx].mean(axis=1)
    ci_b_low, ci_b_high = np.quantile(boot_means, [0.025, 0.975])

    return {
        "n_tasks": n,
        "mean": mean_v,
        "sd": sd_v,
        "se": se_v,
        "median": float(np.median(arr)),
        "ci95_t_low": float(ci_t_low),
        "ci95_t_high": float(ci_t_high),
        "ci95_boot_low": float(ci_b_low),
        "ci95_boot_high": float(ci_b_high),
    }


def assert_context_label_sensitivity(
    risk_normal: Sequence[float] | np.ndarray,
    risk_ctx_shuffled: Sequence[float] | np.ndarray,
    uno_c_normal: float,
    uno_c_ctx_shuffled: float,
    *,
    max_spearman_rho: float = 0.95,
    min_uno_c_drop: float = 0.03,
) -> None:
    """Verify that query risk rankings change and lose discrimination under context-label permutation."""
    r_n = np.asarray(risk_normal, dtype=np.float64)
    r_s = np.asarray(risk_ctx_shuffled, dtype=np.float64)
    if r_n.shape != r_s.shape or r_n.ndim != 1 or len(r_n) < 3:
        raise ValueError("risk_normal and risk_ctx_shuffled must be matching 1D arrays of length >= 3")
    if float(np.std(r_n)) <= 1e-12 or float(np.std(r_s)) <= 1e-12:
        raise AssertionError("Context-use gate failed: collapsed constant query risk predictions.")
    rho = float(stats.spearmanr(r_n, r_s).statistic)
    c_drop = float(uno_c_normal) - float(uno_c_ctx_shuffled)
    if rho > max_spearman_rho or c_drop < min_uno_c_drop:
        raise AssertionError(
            f"Context-use gate failed: Spearman(normal, ctx_shuffled)={rho:.6f} "
            f"(must be <= {max_spearman_rho}) and Uno C drop={c_drop:.6f} "
            f"(must be >= {min_uno_c_drop})."
        )


def should_skip_finished_outputs(
    expected_outputs: Sequence[Path],
    *,
    force_rerun: bool = False,
) -> bool:
    """Return True if all expected output files already exist and are non-empty."""
    if force_rerun:
        return False
    return bool(expected_outputs) and all(
        Path(p).is_file() and Path(p).stat().st_size > 0 for p in expected_outputs
    )


def assert_zero_task_reuse(
    max_visits_per_used_task: int,
    any_wraparound: bool = False,
) -> None:
    """Verify that each synthetic task in the training corpus is visited at most once."""
    if any_wraparound or int(max_visits_per_used_task) > 1:
        raise AssertionError(
            f"Task-reuse gate failed: max_visits_per_used_task={max_visits_per_used_task}, "
            f"any_wraparound={any_wraparound}."
        )
