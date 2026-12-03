"""Survival evaluation metrics (Uno IPCW C-index, Integrated Brier Score) and
paired across-draw comparison intervals.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

from typing import Any

import numpy as np
from scipy import stats
from sksurv.metrics import brier_score, concordance_index_ipcw, integrated_brier_score
from sksurv.nonparametric import CensoringDistributionEstimator


def make_sksurv_y(time: np.ndarray, event: np.ndarray) -> np.ndarray:
    t = np.asarray(time, dtype=np.float64)
    e = np.asarray(event).astype(bool)
    if t.shape != e.shape:
        raise ValueError(f"Shape mismatch: time={t.shape}, event={e.shape}")
    y = np.empty(len(t), dtype=[("event", "?"), ("time", "<f8")])
    y["event"] = e
    y["time"] = t
    return y


def compute_eval_horizon_and_grid(
    t_ctx: np.ndarray,
    e_ctx: np.ndarray,
    t_qry: np.ndarray,
    n_grid: int = 50,
    min_censor_surv: float = 0.05,
) -> tuple[float, np.ndarray]:
    """Choose an interior time horizon ``tau`` and evaluation grid strictly inside
    context and query support where the context Kaplan-Meier censoring survival
    G(t) remains >= ``min_censor_surv`` so IPCW weights are finite and stable.
    """
    y_ctx = make_sksurv_y(t_ctx, e_ctx)
    cens_est = CensoringDistributionEstimator().fit(y_ctx)

    max_ctx_ev = float(np.max(t_ctx[e_ctx == 1]))
    max_ctx_all = float(np.max(t_ctx))
    max_qry_all = float(np.max(t_qry))

    upper_cap = min(max_ctx_ev, max_ctx_all * 0.98, max_qry_all * 0.98)
    cand_times = np.linspace(max(1.0, float(np.min(t_ctx))), upper_cap, 400)
    g_vals = cens_est.predict_proba(cand_times)

    valid_mask = g_vals >= min_censor_surv
    if np.any(valid_mask):
        tau = float(cand_times[valid_mask][-1])
    else:
        valid_pos = g_vals > 1e-3
        tau = float(cand_times[valid_pos][-1]) if np.any(valid_pos) else upper_cap * 0.9

    t_lo = max(
        float(np.min(t_ctx)) + 1e-3,
        float(np.min(t_qry)) + 1e-3,
        float(np.percentile(t_ctx[e_ctx == 1], 5)),
    )
    if t_lo >= tau * 0.9:
        t_lo = max(float(np.min(t_ctx)), float(np.min(t_qry))) + 1e-3
    t_hi = tau * 0.98
    eval_grid = np.linspace(t_lo, t_hi, n_grid, dtype=np.float64)
    return tau, eval_grid


def evaluate_survival_predictions(
    t_ctx: np.ndarray,
    e_ctx: np.ndarray,
    t_qry: np.ndarray,
    e_qry: np.ndarray,
    risk_scores: np.ndarray,
    surv_probs: np.ndarray,
    tau: float,
    eval_grid: np.ndarray,
) -> dict[str, float]:
    """Compute Uno IPCW C-index and Integrated Brier Score (IBS)."""
    y_ctx = make_sksurv_y(t_ctx, e_ctx)
    y_qry = make_sksurv_y(t_qry, e_qry)

    r = np.asarray(risk_scores, dtype=np.float64)
    if not np.all(np.isfinite(r)):
        r = np.nan_to_num(r, nan=0.0, posinf=1e6, neginf=-1e6)

    s = np.asarray(surv_probs, dtype=np.float64)
    s = np.nan_to_num(s, nan=0.5, posinf=1.0, neginf=0.0)
    s = np.clip(s, 0.0, 1.0)

    uno_res = concordance_index_ipcw(y_ctx, y_qry, r, tau=tau)
    uno_c = float(uno_res[0])

    # sksurv's brier_score calls cens.predict_proba(test_time) on ALL query times even though
    # Graf et al. (1999) IPCW Brier score at t <= eval_grid[-1] only weights cases with
    # test_time <= t (while subjects with test_time > eval_grid[-1] are controls at every t
    # in eval_grid and use only G(t)). Administratively censoring query times strictly between
    # eval_grid[-1] and max(t_ctx) leaves BS(t) at every t in eval_grid 100% mathematically
    # unchanged while keeping test_time strictly < max(t_ctx).
    tau_admin = 0.5 * (float(eval_grid[-1]) + min(float(np.max(t_ctx)), float(np.max(t_qry))))
    t_qry_ibs = np.where(t_qry > tau_admin, tau_admin, t_qry)
    e_qry_ibs = np.where(t_qry > tau_admin, False, e_qry.astype(bool))
    y_qry_ibs = make_sksurv_y(t_qry_ibs, e_qry_ibs)

    ibs = float(integrated_brier_score(y_ctx, y_qry_ibs, s, eval_grid))
    return {
        "uno_c_index": uno_c,
        "ibs": ibs,
        "tau_days": float(tau),
        "grid_min_days": float(eval_grid[0]),
        "grid_max_days": float(eval_grid[-1]),
    }


def paired_comparison_stats(
    vals_lhs: np.ndarray,
    vals_rhs: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired difference (lhs - rhs) across draws/folds with 95% intervals."""
    a = np.asarray(vals_lhs, dtype=np.float64)
    b = np.asarray(vals_rhs, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a = a[mask]
    b = b[mask]
    n = len(a)
    if n < 2:
        raise ValueError(f"Need at least 2 paired observations, got {n}")

    diff = a - b
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))
    se_diff = sd_diff / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_t_lo = mean_diff - t_crit * se_diff
    ci_t_hi = mean_diff + t_crit * se_diff

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[boot_idx].mean(axis=1)
    ci_boot_lo, ci_boot_hi = np.percentile(boot_means, [2.5, 97.5])

    return {
        "n_pairs": int(n),
        "mean_lhs": float(np.mean(a)),
        "mean_rhs": float(np.mean(b)),
        "mean_diff": mean_diff,
        "sd_diff": sd_diff,
        "median_diff": float(np.median(diff)),
        "ci95_t_low": float(ci_t_lo),
        "ci95_t_high": float(ci_t_hi),
        "ci95_boot_low": float(ci_boot_lo),
        "ci95_boot_high": float(ci_boot_hi),
    }


def nadeau_bengio_stats(
    vals_lhs: np.ndarray,
    vals_rhs: np.ndarray,
    n_train: int = 452,
    n_val: int = 113,
) -> dict[str, Any]:
    """Corrected resampled t-test (Nadeau & Bengio 2003; Bouckaert & Frank 2004)
    for repeated K-fold cross-validation where folds share training and test subjects.

    Var_NB(mean_diff) = (1 / J + n_val / n_train) * s_diff^2, df = J - 1.
    """
    a = np.asarray(vals_lhs, dtype=np.float64)
    b = np.asarray(vals_rhs, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a = a[mask]
    b = b[mask]
    j_folds = len(a)
    if j_folds < 2:
        raise ValueError(f"Need at least 2 CV folds, got {j_folds}")

    diff = a - b
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))

    se_naive = sd_diff / np.sqrt(j_folds)
    nb_factor = (1.0 / float(j_folds)) + (float(n_val) / float(n_train))
    se_nb = sd_diff * np.sqrt(nb_factor)

    t_crit = float(stats.t.ppf(0.975, df=j_folds - 1))
    ci_nb_lo = mean_diff - t_crit * se_nb
    ci_nb_hi = mean_diff + t_crit * se_nb
    ci_naive_lo = mean_diff - t_crit * se_naive
    ci_naive_hi = mean_diff + t_crit * se_naive

    t_stat_nb = mean_diff / se_nb if se_nb > 0 else 0.0
    p_nb = float(2.0 * stats.t.sf(abs(t_stat_nb), df=j_folds - 1)) if se_nb > 0 else 1.0

    return {
        "n_folds": int(j_folds),
        "n_train": int(n_train),
        "n_val": int(n_val),
        "nb_variance_factor": round(nb_factor, 6),
        "se_inflation_vs_naive": round(float(np.sqrt(nb_factor * j_folds)), 4),
        "mean_lhs": float(np.mean(a)),
        "mean_rhs": float(np.mean(b)),
        "mean_diff": mean_diff,
        "sd_diff": sd_diff,
        "se_naive": float(se_naive),
        "se_nb": float(se_nb),
        "ci95_naive_low": float(ci_naive_lo),
        "ci95_naive_high": float(ci_naive_hi),
        "ci95_nb_low": float(ci_nb_lo),
        "ci95_nb_high": float(ci_nb_hi),
        "t_stat_nb": float(t_stat_nb),
        "p_value_nb": p_nb,
    }


def precompute_query_metric_components(
    t_ctx: np.ndarray,
    e_ctx: np.ndarray,
    t_qry: np.ndarray,
    e_qry: np.ndarray,
    risk_scores: np.ndarray,
    surv_probs: np.ndarray,
    tau: float,
    eval_grid: np.ndarray,
    tied_tol: float = 1e-8,
    verify: bool = True,
) -> dict[str, Any]:
    """Precompute exact query-patient-level IPCW concordance pair matrices and
    per-patient integrated Brier losses for fast, exact patient-level bootstrap
    resampling over query patients.
    """
    y_ctx = make_sksurv_y(t_ctx, e_ctx)
    y_qry = make_sksurv_y(t_qry, e_qry)

    r = np.asarray(risk_scores, dtype=np.float64)
    if not np.all(np.isfinite(r)):
        r = np.nan_to_num(r, nan=0.0, posinf=1e6, neginf=-1e6)

    s = np.asarray(surv_probs, dtype=np.float64)
    s = np.nan_to_num(s, nan=0.5, posinf=1.0, neginf=0.0)
    s = np.clip(s, 0.0, 1.0)

    cens = CensoringDistributionEstimator().fit(y_ctx)

    # 1. Exact Uno IPCW pairwise matrices restricted to index events (e_i == 1 and t_i < tau)
    ev_mask = (e_qry == 1) & (t_qry < tau)
    ev_idx = np.where(ev_mask)[0]
    ipcw_ev = cens.predict_ipcw(y_qry[ev_mask])
    omega_ev = np.square(ipcw_ev)  # shape (n_ev,)

    t_ev = t_qry[ev_idx][:, None]  # (n_ev, 1)
    t_all = t_qry[None, :]  # (1, n_qry)
    e_all = (e_qry == 1)[None, :]  # (1, n_qry)

    # Comparable pairs in sksurv._estimate_concordance_index:
    # event_i == True and (t_i < t_j or (t_i == t_j and event_j == False))
    comp_mask = (t_ev < t_all) | ((t_ev == t_all) & (~e_all))
    W_pair = omega_ev[:, None] * comp_mask.astype(np.float64)  # (n_ev, n_qry)

    r_diff = r[ev_idx][:, None] - r[None, :]
    conc_score = np.where(np.abs(r_diff) <= tied_tol, 0.5, np.where(r_diff > 0.0, 1.0, 0.0))
    C_pair = W_pair * conc_score  # (n_ev, n_qry)

    # 2. Exact per-patient integrated Brier loss over eval_grid
    tau_admin = 0.5 * (float(eval_grid[-1]) + min(float(np.max(t_ctx)), float(np.max(t_qry))))
    t_qry_ibs = np.where(t_qry > tau_admin, tau_admin, t_qry)
    e_qry_ibs = np.where(t_qry > tau_admin, False, e_qry.astype(bool))

    prob_cens_t = cens.predict_proba(eval_grid)
    prob_cens_t = np.where(prob_cens_t == 0.0, np.inf, prob_cens_t)
    prob_cens_y = cens.predict_proba(t_qry_ibs)
    prob_cens_y = np.where(prob_cens_y == 0.0, np.inf, prob_cens_y)

    is_case = (t_qry_ibs[:, None] <= eval_grid[None, :]) & e_qry_ibs[:, None]
    is_ctrl = t_qry_ibs[:, None] > eval_grid[None, :]
    loss_grid = (
        np.square(s) * is_case.astype(np.float64) / prob_cens_y[:, None]
        + np.square(1.0 - s) * is_ctrl.astype(np.float64) / prob_cens_t[None, :]
    )  # (n_qry, n_grid)
    ibs_per_patient = np.trapezoid(loss_grid, eval_grid, axis=1) / float(
        eval_grid[-1] - eval_grid[0]
    )

    uno_full = float(np.sum(C_pair) / np.sum(W_pair))
    ibs_full = float(np.mean(ibs_per_patient))

    if verify:
        ref = evaluate_survival_predictions(
            t_ctx, e_ctx, t_qry, e_qry, r, s, tau, eval_grid
        )
        if abs(uno_full - ref["uno_c_index"]) > 1e-11:
            raise AssertionError(f"Uno C mismatch: {uno_full} vs {ref['uno_c_index']}")
        if abs(ibs_full - ref["ibs"]) > 1e-11:
            raise AssertionError(f"IBS mismatch: {ibs_full} vs {ref['ibs']}")

    return {
        "ev_idx": ev_idx,
        "W_pair": W_pair,
        "C_pair": C_pair,
        "ibs_per_patient": ibs_per_patient,
        "uno_c_index": uno_full,
        "ibs": ibs_full,
    }


def patient_bootstrap_across_draws(
    draw_qry_pool_indices: list[np.ndarray],
    lhs_components: list[dict[str, Any]],
    rhs_components: list[dict[str, Any]],
    n_pool_patients: int,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Cluster / patient-level bootstrap over the shared pool of development patients
    across repeated context/query draws.

    In each bootstrap replicate b = 1..n_boot:
      - Resample ``n_pool_patients`` patients with replacement from the patient pool,
        yielding patient multiplicity vector m^(b) of length ``n_pool_patients``.
      - Propagate the SAME patient multiplicities m^(b) simultaneously into every draw's
        query set Q_d, preserving cross-draw correlation caused by shared query patients.
      - Recompute Uno IPCW C-index and IBS on every draw d and average (LHS - RHS) over d.
    """
    n_draws = len(draw_qry_pool_indices)
    if not (n_draws == len(lhs_components) == len(rhs_components)):
        raise ValueError("Mismatched draw list lengths in patient_bootstrap_across_draws.")

    rng = np.random.default_rng(seed)
    probs = np.full(n_pool_patients, 1.0 / float(n_pool_patients), dtype=np.float64)
    # Shape: (n_boot, n_pool_patients)
    pool_mult = rng.multinomial(n_pool_patients, probs, size=n_boot).astype(np.float64)

    boot_uno_diffs = np.zeros(n_boot, dtype=np.float64)
    boot_ibs_diffs = np.zeros(n_boot, dtype=np.float64)
    boot_uno_lhs = np.zeros(n_boot, dtype=np.float64)
    boot_uno_rhs = np.zeros(n_boot, dtype=np.float64)
    boot_ibs_lhs = np.zeros(n_boot, dtype=np.float64)
    boot_ibs_rhs = np.zeros(n_boot, dtype=np.float64)

    obs_uno_lhs = np.array([c["uno_c_index"] for c in lhs_components], dtype=np.float64)
    obs_uno_rhs = np.array([c["uno_c_index"] for c in rhs_components], dtype=np.float64)
    obs_ibs_lhs = np.array([c["ibs"] for c in lhs_components], dtype=np.float64)
    obs_ibs_rhs = np.array([c["ibs"] for c in rhs_components], dtype=np.float64)

    for d in range(n_draws):
        q_idx = draw_qry_pool_indices[d]  # indices in [0, n_pool_patients)
        w_q = pool_mult[:, q_idx]  # (n_boot, n_qry)
        w_sum = np.maximum(np.sum(w_q, axis=1), 1.0)

        lc = lhs_components[d]
        rc = rhs_components[d]

        # Uno C-index for LHS and RHS across all n_boot replicates simultaneously
        w_ev_l = w_q[:, lc["ev_idx"]]  # (n_boot, n_ev)
        num_l = np.sum((w_ev_l @ lc["C_pair"]) * w_q, axis=1)
        den_l = np.maximum(np.sum((w_ev_l @ lc["W_pair"]) * w_q, axis=1), 1e-12)
        uno_l = num_l / den_l

        w_ev_r = w_q[:, rc["ev_idx"]]
        num_r = np.sum((w_ev_r @ rc["C_pair"]) * w_q, axis=1)
        den_r = np.maximum(np.sum((w_ev_r @ rc["W_pair"]) * w_q, axis=1), 1e-12)
        uno_r = num_r / den_r

        # IBS for LHS and RHS across all n_boot replicates simultaneously
        ibs_l = (w_q @ lc["ibs_per_patient"]) / w_sum
        ibs_r = (w_q @ rc["ibs_per_patient"]) / w_sum

        boot_uno_lhs += uno_l / float(n_draws)
        boot_uno_rhs += uno_r / float(n_draws)
        boot_uno_diffs += (uno_l - uno_r) / float(n_draws)

        boot_ibs_lhs += ibs_l / float(n_draws)
        boot_ibs_rhs += ibs_r / float(n_draws)
        boot_ibs_diffs += (ibs_l - ibs_r) / float(n_draws)

    naive_uno = paired_comparison_stats(obs_uno_lhs, obs_uno_rhs, n_boot=n_boot, seed=seed)
    naive_ibs = paired_comparison_stats(obs_ibs_lhs, obs_ibs_rhs, n_boot=n_boot, seed=seed)

    uno_ci = np.percentile(boot_uno_diffs, [2.5, 97.5])
    ibs_ci = np.percentile(boot_ibs_diffs, [2.5, 97.5])

    return {
        "uno_c_index": {
            "n_draws": int(n_draws),
            "n_pool_patients": int(n_pool_patients),
            "n_boot": int(n_boot),
            "mean_lhs": float(np.mean(obs_uno_lhs)),
            "mean_rhs": float(np.mean(obs_uno_rhs)),
            "mean_diff": float(np.mean(obs_uno_lhs - obs_uno_rhs)),
            "boot_mean_diff": float(np.mean(boot_uno_diffs)),
            "boot_se_patient": float(np.std(boot_uno_diffs, ddof=1)),
            "ci95_patient_boot_low": float(uno_ci[0]),
            "ci95_patient_boot_high": float(uno_ci[1]),
            "naive_draw_se": float(naive_uno["sd_diff"] / np.sqrt(n_draws)),
            "ci95_naive_draw_t_low": float(naive_uno["ci95_t_low"]),
            "ci95_naive_draw_t_high": float(naive_uno["ci95_t_high"]),
        },
        "ibs": {
            "n_draws": int(n_draws),
            "n_pool_patients": int(n_pool_patients),
            "n_boot": int(n_boot),
            "mean_lhs": float(np.mean(obs_ibs_lhs)),
            "mean_rhs": float(np.mean(obs_ibs_rhs)),
            "mean_diff": float(np.mean(obs_ibs_lhs - obs_ibs_rhs)),
            "boot_mean_diff": float(np.mean(boot_ibs_diffs)),
            "boot_se_patient": float(np.std(boot_ibs_diffs, ddof=1)),
            "ci95_patient_boot_low": float(ibs_ci[0]),
            "ci95_patient_boot_high": float(ibs_ci[1]),
            "naive_draw_se": float(naive_ibs["sd_diff"] / np.sqrt(n_draws)),
            "ci95_naive_draw_t_low": float(naive_ibs["ci95_t_low"]),
            "ci95_naive_draw_t_high": float(naive_ibs["ci95_t_high"]),
        },
    }
