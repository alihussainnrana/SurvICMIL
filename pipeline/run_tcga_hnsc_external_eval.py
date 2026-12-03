"""External validation evaluation runner for TCGA-HNSC (EXTERNAL_PROTOCOL.md).

Written, dry-run tested on permuted fake outcomes, and SHA-256 hashed BEFORE
running on real TCGA-HNSC outcomes (LESSONS.md Rule 12).

Implements EXTERNAL_PROTOCOL.md verbatim:
  - Verifies all core code/checkpoint hashes, git commits, curated manifest
    SHA-256 (8a4e514ce6114b50...), and 448-px level-0 .h5 extraction attributes.
  - Primary endpoint & pre-specified decision rules:
      SurvivalICMIL (step 4,000, slide-PCA25 ens50x20) minus ridge_cox_c16,
      averaged over C in {50, 100, 200} (20 draws each = 60 draws), B = 2,000
      patient-level bootstrap 95% CIs (Superior / Non-inferior / Inconclusive).
  - Main context sizes C in {50, 100, 200} (20 draws each): all 10 slide-only
    models with Part A tuning grids + 9 paired comparisons.
  - Low-context secondary regime C in {20, 30} (20 draws each): SurvivalICMIL,
    ridge_cox_c16, and abmil_cox + paired comparisons (at C=20, slide-PCA uses
    k_eff=min(25, C-1)=19 context PCs zero-padded to 25 dims; zero query stats).
  - Both shuffle sanity checks (ctx_label_shuffle, query_bag_shuffle, Spearman)
    on every draw across C in {20, 30, 50, 100, 200}.
  - Stability across draws (inter-draw SD, IQR, and patient-level pairwise
    Spearman risk-rank stability across draws).
  - Calibration curves at 2 and 5 years (730 and 1,825 days): quintile & decile
    predicted vs. Kaplan-Meier observed survival, ECE, calibration-in-the-large,
    and calibration slope.

Never touches HANCOCK locked-test data or results.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import gc
import hashlib
import json
import subprocess
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sksurv.nonparametric import kaplan_meier_estimator

EVAL_ROOT = Path(__file__).resolve().parents[1]
ICMIL_SURV_ROOT = EVAL_ROOT / "icmil_surv"
for p_str in (str(EVAL_ROOT), str(ICMIL_SURV_ROOT)):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from pipeline.metrics import (
    compute_eval_horizon_and_grid,
    evaluate_survival_predictions,
    patient_bootstrap_across_draws,
    precompute_query_metric_components,
)
from pipeline.mil_cox_models import (
    fit_predict_mil_cox_draw,
    fit_predict_rsf_c16,
)
from pipeline.models import SICRunner, SurvivalPFNRunner, fit_predict_ridge_cox
from pipeline.preprocessing import fit_transform_slide_pca
from pipeline.paths_config import assert_writable_path
from pipeline.icmil_helpers import predict_survival_icmil_ens20x20
from pipeline.slide_pca_ensemble import fit_context_slide_pca25_affine
from icmil.survival_model import build_survival_icmil

MIL_MODELS = ("abmil_cox", "transmil_cox", "dsmil_cox", "clam_cox", "nnmil_cox")

SLIDE_ONLY_MODELS = (
    "survival_icmil_step4000",
    "ridge_cox_c16",
    "abmil_cox",
    "clam_cox",
    "dsmil_cox",
    "transmil_cox",
    "nnmil_cox",
    "rsf_c16",
    "sic_c16",
    "survivalpfn_c16",
)

LOW_CTX_MODELS = (
    "survival_icmil_step4000",
    "ridge_cox_c16",
    "abmil_cox",
    "sic_c16",
    "survivalpfn_c16",
)
MAIN_CONTEXT_SIZES = (50, 100, 200)
LOW_CONTEXT_SIZES = (20, 30)
ALL_CONTEXT_SIZES = (20, 30, 50, 100, 200)
CALIBRATION_HORIZONS_DAYS = (730.0, 1825.0)

EXPECTED_CURATED_MANIFEST_SHA256 = "8a4e514ce6114b50d61968b245799d749defb1f1ad7a8d52efdcd796c8950c82"

EXPECTED_CORE_FILES: dict[str, tuple[int, str]] = {
    "icmil_surv/workdir/phase4b_checkpoints/checkpoint_step_0004000.pt": (
        100849067,
        "6b6d526b909360f0ecc46692733e500c4a77d80426d1a2d607890c7a4b6a5e90",
    ),
    "icmil_surv/icmil/survival_model.py": (
        17644,
        "26539230c2b0790c4476dd8bd8901c7bd7ddb1e9e84d43bf4fb70c24553ad2d5",
    ),
    "icmil_surv/icmil/train_surv.py": (
        38243,
        "2d02905874918afc23d585b7d31b323c36486c174e722828028bcab4efe32f56",
    ),
    "baselines/metrics.py": (
        16197,
        "6173f0ab50618a701ae36abd41a1ff663be06ea605df904eddc3d7db02e4c5d9",
    ),
    "baselines/preprocessing.py": (
        15514,
        "4350d11eba813802f0f5ac0209a2d6582e5487c4ba245227f933b3cafd4a6c15",
    ),
    "baselines/models.py": (
        13622,
        "d5f7416e7c52eab884d1fd573e077d690f8c20891c62e7b13e9429c0aec76894",
    ),
    "baselines/abmil.py": (
        13497,
        "e67913b0dae8ae20500256298f03c9db92b6a02e3d312896643c31dd44405157",
    ),
    "baselines/mil_cox_models.py": (
        29482,
        "74b5698f21a1870f4ae8cd816627ff19b06df2d9298171e678b7bc60600d7948",
    ),
    "diagnostics/run_phase4b_part1_slide_pca.py": (
        35830,
        "9972f42e2ebab79a5c876c05d20480e61f5df226121c780554eb982ade66e7a6",
    ),
}

EXPECTED_COMMITS: dict[str, str] = {
    "icmil_orig": "0cc4c6084d27b86c29932d82c93cce6bf414dd91",
    "nnmil_orig": "e92e8a0cf72dc1beb2a5915e27ca128af45fcb40",
}


@dataclass
class ExternalBagStore:
    """In-memory UNI float16 bag store for the external TCGA-HNSC cohort."""

    pids: list[str]
    bags_f16: list[np.ndarray]
    bag_sums: np.ndarray
    bag_sq_sums: np.ndarray
    bag_counts: np.ndarray

    def get_bag(self, idx: int) -> np.ndarray:
        return self.bags_f16[idx].astype(np.float32, copy=False)


def verify_core_hashes(manifest_csv: Path, verify_manifest_hash: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {"files": {}, "commits": {}}
    for rel, (exp_sz, exp_h) in EXPECTED_CORE_FILES.items():
        b = (EVAL_ROOT / rel).read_bytes()
        h = hashlib.sha256(b).hexdigest()
        if len(b) != exp_sz or h != exp_h:
            raise AssertionError(f"Hash mismatch for {rel}: got ({len(b)}, {h}), expected ({exp_sz}, {exp_h})")
        out["files"][rel] = {"bytes": len(b), "sha256": h, "verified": True}
    for repo, exp_c in EXPECTED_COMMITS.items():
        got_c = subprocess.check_output(
            ["git", "-C", str(EVAL_ROOT / repo), "rev-parse", "HEAD"], text=True
        ).strip()
        if got_c != exp_c:
            raise AssertionError(f"Commit mismatch for {repo}: got {got_c}, expected {exp_c}")
        out["commits"][repo] = {"commit": got_c, "verified": True}
    mf_b = manifest_csv.read_bytes()
    mf_h = hashlib.sha256(mf_b).hexdigest()
    if verify_manifest_hash and mf_h != EXPECTED_CURATED_MANIFEST_SHA256:
        raise AssertionError(
            f"Curated manifest SHA-256 mismatch: got {mf_h}, expected {EXPECTED_CURATED_MANIFEST_SHA256}"
        )
    out["curated_manifest"] = {"path": str(manifest_csv), "bytes": len(mf_b), "sha256": mf_h, "verified": True}
    self_b = Path(__file__).resolve().read_bytes()
    out["self_script"] = {
        "path": str(Path(__file__).resolve().relative_to(EVAL_ROOT).as_posix()),
        "bytes": len(self_b),
        "sha256": hashlib.sha256(self_b).hexdigest(),
    }
    return out


def load_external_bags(manifest_df: pd.DataFrame, h5_dir: Path) -> ExternalBagStore:
    """Load extracted 448-px level-0 1024-d UNI patch bags into float16 RAM."""
    pids = [str(p) for p in manifest_df["patient_id"].tolist()]
    n = len(pids)
    bags_f16: list[np.ndarray] = []
    bag_sums = np.zeros((n, 1024), dtype=np.float64)
    bag_sq_sums = np.zeros((n, 1024), dtype=np.float64)
    bag_counts = np.zeros(n, dtype=np.int64)

    for i, row in enumerate(manifest_df.itertuples(index=False)):
        fp = Path(row.h5_path) if hasattr(row, "h5_path") and pd.notna(row.h5_path) else (h5_dir / f"{row.patient_id}.h5")
        if not fp.is_file():
            raise FileNotFoundError(f"Missing UNI feature bag: {fp}")
        with h5py.File(fp, "r") as hf:
            if int(hf.attrs.get("target_tile_px", -1)) != 448 or int(hf.attrs.get("read_level", -1)) != 0:
                raise ValueError(
                    f"Feature bag {fp} is not confirmed 448-px level-0 extraction "
                    f"(target_tile_px={hf.attrs.get('target_tile_px')}, read_level={hf.attrs.get('read_level')})"
                )
            arr = np.asarray(hf["features"][:], dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 1024 or arr.shape[0] < 20:
            raise ValueError(f"Invalid UNI bag shape {arr.shape} in {fp}")
        arr_f64 = arr.astype(np.float64, copy=False)
        bag_sums[i] = np.sum(arr_f64, axis=0)
        bag_sq_sums[i] = np.sum(np.square(arr_f64), axis=0)
        bag_counts[i] = int(arr.shape[0])
        bags_f16.append(arr.astype(np.float16, copy=True))

    return ExternalBagStore(
        pids=pids,
        bags_f16=bags_f16,
        bag_sums=bag_sums,
        bag_sq_sums=bag_sq_sums,
        bag_counts=bag_counts,
    )


def fit_context_slide_pca25_affine_safe(U_ctx: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact fit_context_slide_pca25_affine when C >= 26; at C=20 (k_eff=19 < 25),
    fits k_eff = min(25, C-1) context PCs and zero-pads trailing dims to 25 (zero query stats).
    """
    n_ctx, feat_dim = U_ctx.shape
    if n_ctx >= 26:
        aff = fit_context_slide_pca25_affine(U_ctx, pca_dim=25, seed=seed)
        return aff["A_z"], aff["b_z"]

    k_eff = min(25, n_ctx - 1, feat_dim)
    scaler = StandardScaler()
    U_s = np.nan_to_num(scaler.fit_transform(U_ctx), nan=0.0)
    mu_u = scaler.mean_.astype(np.float64)
    sd_u = np.where(scaler.scale_ > 1e-12, scaler.scale_, 1.0).astype(np.float64)

    pca = PCA(n_components=k_eff, svd_solver="full", random_state=seed)
    Z_ctx = pca.fit_transform(U_s)
    W = pca.components_.T.astype(np.float64)  # (1024, k_eff)
    mu_p = pca.mean_.astype(np.float64)

    A_raw = W / sd_u[:, None]
    b_raw = -((mu_u / sd_u) + mu_p) @ W

    mu_z = Z_ctx.mean(axis=0)
    sd_z = np.where(Z_ctx.std(axis=0) > 1e-8, Z_ctx.std(axis=0), 1.0)
    A_k = A_raw / sd_z[None, :]
    b_k = (b_raw - mu_z) / sd_z

    A_full = np.zeros((feat_dim, 25), dtype=np.float64)
    b_full = np.zeros(25, dtype=np.float64)
    A_full[:, :k_eff] = A_k
    b_full[:k_eff] = b_k
    return A_full, b_full


def decide_uno_primary(ci_low: float) -> str:
    if ci_low > 0.0:
        return "Superior"
    if ci_low > -0.03:
        return "Non-inferior"
    return "Inconclusive"


def decide_ibs_primary(ci_high: float) -> str:
    if ci_high < 0.0:
        return "Superior"
    if ci_high < 0.01:
        return "Non-inferior"
    return "Inconclusive"


def _single_model_patient_bootstrap(
    draw_qry_indices: list[np.ndarray],
    comps: list[dict[str, Any]],
    n_pool: int,
    n_boot: int,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    probs = np.full(n_pool, 1.0 / float(n_pool), dtype=np.float64)
    pool_mult = rng.multinomial(n_pool, probs, size=n_boot).astype(np.float64)
    n_d = len(comps)
    b_uno = np.zeros(n_boot, dtype=np.float64)
    b_ibs = np.zeros(n_boot, dtype=np.float64)
    for d in range(n_d):
        w_q = pool_mult[:, draw_qry_indices[d]]
        w_sum = np.maximum(np.sum(w_q, axis=1), 1.0)
        c = comps[d]
        w_ev = w_q[:, c["ev_idx"]]
        num = np.sum((w_ev @ c["C_pair"]) * w_q, axis=1)
        den = np.maximum(np.sum((w_ev @ c["W_pair"]) * w_q, axis=1), 1e-12)
        b_uno += (num / den) / float(n_d)
        b_ibs += ((w_q @ c["ibs_per_patient"]) / w_sum) / float(n_d)
    u_lo, u_hi = np.percentile(b_uno, [2.5, 97.5])
    i_lo, i_hi = np.percentile(b_ibs, [2.5, 97.5])
    return {
        "uno_c_mean": float(np.mean([c["uno_c_index"] for c in comps])),
        "uno_c_ci95_low": float(u_lo),
        "uno_c_ci95_high": float(u_hi),
        "ibs_mean": float(np.mean([c["ibs"] for c in comps])),
        "ibs_ci95_low": float(i_lo),
        "ibs_ci95_high": float(i_hi),
    }


def compute_draw_stability(
    sub_df: pd.DataFrame,
    draw_recs_cs: list[dict[str, Any]],
    preds_npz: Any,
    n_pat: int,
) -> dict[str, float]:
    """Compute inter-draw SD/IQR of Uno C & IBS plus mean pairwise patient-level
    Spearman risk-rank correlation across all pairs of draws (d1 < d2) on shared
    query patients (EXTERNAL_PROTOCOL.md §1.3.3).
    """
    uno_vals = sub_df["uno_c_index"].to_numpy(dtype=np.float64)
    ibs_vals = sub_df["ibs"].to_numpy(dtype=np.float64)
    n_d = len(draw_recs_cs)
    risk_mat = np.full((n_d, n_pat), np.nan, dtype=np.float64)
    for idx, rec in enumerate(draw_recs_cs):
        cs, d_idx = rec["cs"], rec["draw"]
        risk_mat[idx, rec["qry_idx"]] = np.asarray(preds_npz[f"risk_cs{cs}_d{d_idx}"], dtype=np.float64)

    pair_rhos: list[float] = []
    for i in range(n_d):
        for j in range(i + 1, n_d):
            both = np.isfinite(risk_mat[i]) & np.isfinite(risk_mat[j])
            if int(np.sum(both)) >= 10:
                rho = float(stats.spearmanr(risk_mat[i, both], risk_mat[j, both]).statistic)
                if np.isfinite(rho):
                    pair_rhos.append(rho)

    return {
        "uno_c_draw_sd": round(float(np.std(uno_vals, ddof=1)) if len(uno_vals) > 1 else 0.0, 6),
        "uno_c_draw_iqr": round(float(np.percentile(uno_vals, 75) - np.percentile(uno_vals, 25)), 6),
        "ibs_draw_sd": round(float(np.std(ibs_vals, ddof=1)) if len(ibs_vals) > 1 else 0.0, 6),
        "ibs_draw_iqr": round(float(np.percentile(ibs_vals, 75) - np.percentile(ibs_vals, 25)), 6),
        "pairwise_risk_spearman_mean": round(float(np.mean(pair_rhos)), 6) if pair_rhos else float("nan"),
        "pairwise_risk_spearman_sd": round(float(np.std(pair_rhos, ddof=1)), 6) if len(pair_rhos) > 1 else 0.0,
        "n_draw_pairs": int(len(pair_rhos)),
    }


def _km_surv_at_t(t_arr: np.ndarray, e_arr: np.ndarray, t_eval: float) -> float:
    if len(t_arr) == 0:
        return float("nan")
    times, surv = kaplan_meier_estimator(e_arr.astype(bool), t_arr.astype(np.float64))
    idx = int(np.searchsorted(times, t_eval, side="right")) - 1
    if idx < 0:
        return 1.0
    return float(surv[min(idx, len(surv) - 1)])


def compute_calibration_at_horizons(
    model_key: str,
    cs: int,
    draw_recs_cs: list[dict[str, Any]],
    preds_npz: Any,
    t_all: np.ndarray,
    e_all: np.ndarray,
    horizons: tuple[float, ...] = CALIBRATION_HORIZONS_DAYS,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute 2-year (730 d) and 5-year (1,825 d) calibration curves (quintiles & deciles),
    ECE, calibration-in-the-large (intercept), and calibration slope using each patient's
    out-of-sample mean predicted survival S_i(t) across draws (EXTERNAL_PROTOCOL.md §1.3.4).
    """
    n_pat = len(t_all)
    summary_out: dict[str, Any] = {}
    curve_rows: list[dict[str, Any]] = []

    for h_days in horizons:
        pred_sums = np.zeros(n_pat, dtype=np.float64)
        pred_cnts = np.zeros(n_pat, dtype=np.int64)
        n_draws_cov = 0
        for rec in draw_recs_cs:
            eg = rec["eval_grid"]
            if h_days < float(eg[0]) or h_days > float(rec["tau"]):
                continue
            n_draws_cov += 1
            s_mat = np.asarray(preds_npz[f"surv_cs{cs}_d{rec['draw']}"], dtype=np.float64)
            # Linear interpolation of each query patient's survival curve at h_days
            s_at_h = np.array([float(np.interp(h_days, eg, row)) for row in s_mat], dtype=np.float64)
            pred_sums[rec["qry_idx"]] += s_at_h
            pred_cnts[rec["qry_idx"]] += 1

        valid = pred_cnts > 0
        if int(np.sum(valid)) < 20 or n_draws_cov == 0:
            summary_out[f"{int(h_days)}d"] = {"n_draws_covering": int(n_draws_cov), "n_patients": int(np.sum(valid))}
            continue

        p_mean = pred_sums[valid] / pred_cnts[valid].astype(np.float64)
        t_v = t_all[valid]
        e_v = e_all[valid]
        obs_overall = _km_surv_at_t(t_v, e_v, h_days)
        pred_overall = float(np.mean(p_mean))
        citl = pred_overall - obs_overall

        order = np.argsort(p_mean, kind="mergesort")
        q_ece = float("nan")
        q_slope = float("nan")
        for n_bins, bin_label in ((5, "quintile"), (10, "decile")):
            splits = np.array_split(order, n_bins)
            b_preds, b_obs, b_n = [], [], []
            for b_i, idxs in enumerate(splits):
                if len(idxs) == 0:
                    continue
                bp = float(np.mean(p_mean[idxs]))
                bo = _km_surv_at_t(t_v[idxs], e_v[idxs], h_days)
                b_preds.append(bp)
                b_obs.append(bo)
                b_n.append(len(idxs))
                curve_rows.append(
                    {
                        "model_key": model_key,
                        "context_size": cs,
                        "horizon_days": int(h_days),
                        "binning": bin_label,
                        "bin_index": b_i + 1,
                        "n_patients": int(len(idxs)),
                        "pred_surv_mean": round(bp, 6),
                        "obs_km_surv": round(bo, 6),
                    }
                )
            if bin_label == "quintile" and len(b_preds) >= 2:
                w = np.asarray(b_n, dtype=np.float64)
                bp_arr = np.asarray(b_preds, dtype=np.float64)
                bo_arr = np.asarray(b_obs, dtype=np.float64)
                q_ece = float(np.sum(w * np.abs(bp_arr - bo_arr)) / np.sum(w))
                if float(np.std(bp_arr)) > 1e-12:
                    q_slope = float(np.polyfit(bp_arr, bo_arr, 1, w=np.sqrt(w))[0])

        summary_out[f"{int(h_days)}d"] = {
            "n_draws_covering": int(n_draws_cov),
            "n_patients": int(np.sum(valid)),
            "pred_surv_overall": round(pred_overall, 6),
            "obs_km_surv_overall": round(obs_overall, 6),
            "calibration_in_the_large": round(citl, 6),
            "quintile_ece": round(q_ece, 6) if np.isfinite(q_ece) else None,
            "quintile_slope": round(q_slope, 6) if np.isfinite(q_slope) else None,
        }
    return summary_out, curve_rows


def run_external_tcga_hnsc(
    manifest_csv: Path,
    h5_dir: Path,
    out_dir: Path,
    *,
    dry_run_fake_outcomes: bool = False,
    dry_run_draws: int = 2,
    dry_run_perm_seed: int = 999999,
    dry_run_low_ctx_only: bool = False,
) -> dict[str, Any]:
    t0_all = time.perf_counter()
    if dry_run_low_ctx_only and not dry_run_fake_outcomes:
        raise ValueError("--dry-run-low-ctx-only is permitted only with --dry-run-fake-outcomes.")
    out_dir = assert_writable_path(out_dir)
    summary_path = out_dir / "external_summary.json"
    if not dry_run_fake_outcomes and summary_path.is_file() and summary_path.stat().st_size > 0:
        raise RuntimeError(
            f"Single-execution freeze violation: {summary_path} already exists. "
            "EXTERNAL_PROTOCOL.md forbids re-running the external cohort evaluation."
        )

    print("[TCGA-HNSC] Step 1: Verifying all core code, checkpoint & curated manifest SHA-256 hashes...", flush=True)
    hash_report = verify_core_hashes(manifest_csv, verify_manifest_hash=True)
    print("[TCGA-HNSC] All hashes and git commits verified byte-for-byte.", flush=True)

    cache_dir = assert_writable_path(out_dir / "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_str = "cuda" if device.type == "cuda" else "cpu"
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.85, device.index or 0)

    manifest_df = pd.read_csv(manifest_csv)
    req_cols = {"patient_id", "os_time_days", "os_event"}
    if not req_cols.issubset(manifest_df.columns):
        raise ValueError(f"Manifest {manifest_csv} missing required columns {req_cols}")
    manifest_df["patient_id"] = manifest_df["patient_id"].astype(str)
    manifest_df = manifest_df.sort_values("patient_id").reset_index(drop=True)
    if manifest_df["patient_id"].duplicated().any():
        raise ValueError("Duplicate patient_id rows found in TCGA-HNSC manifest.")

    n_pat = len(manifest_df)
    t_all = manifest_df["os_time_days"].to_numpy(dtype=np.float64)
    e_all = manifest_df["os_event"].to_numpy(dtype=np.int64)
    if np.any(~np.isfinite(t_all)) or np.any(t_all <= 0.0):
        raise ValueError("All TCGA-HNSC patients must have finite os_time_days > 0.")
    if n_pat < 250:
        raise ValueError(f"Expected >= 250 TCGA-HNSC patients for C=200 draws, got {n_pat}.")

    if dry_run_fake_outcomes:
        rng_perm = np.random.default_rng(dry_run_perm_seed)
        perm = rng_perm.permutation(n_pat)
        t_all = t_all[perm].copy()
        e_all = e_all[perm].copy()
        n_draws_per_cs = int(dry_run_draws)
        print(f"[TCGA-HNSC DRY RUN] Permuted (time, event) pairs with seed={dry_run_perm_seed}; {n_draws_per_cs} draws/C.", flush=True)
    else:
        n_draws_per_cs = 20

    n_deaths = int(np.sum(e_all))
    print(f"[TCGA-HNSC] Cohort counts: n_patients={n_pat}, n_deaths={n_deaths}", flush=True)

    t_b0 = time.perf_counter()
    store = load_external_bags(manifest_df, h5_dir)
    u_all = store.bag_sums / np.maximum(store.bag_counts[:, None], 1).astype(np.float64)
    print(f"[TCGA-HNSC] Loaded {n_pat} verified 448-px UNI bags ({int(store.bag_counts.sum()):,} patches) in {time.perf_counter() - t_b0:.1f}s.", flush=True)

    # Build event-stratified context/query draws for ALL_CONTEXT_SIZES = (20, 30, 50, 100, 200)
    # (or LOW_CONTEXT_SIZES = (20, 30) during --dry-run-low-ctx-only)
    active_context_sizes = LOW_CONTEXT_SIZES if dry_run_low_ctx_only else ALL_CONTEXT_SIZES
    active_models = LOW_CTX_MODELS if dry_run_low_ctx_only else SLIDE_ONLY_MODELS
    draw_records: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    for cs in active_context_sizes:
        for d_idx in range(n_draws_per_cs):
            split_seed = 20279000 + cs * 100 + d_idx
            draw_seed = 40000 + cs * 100 + d_idx
            sss = StratifiedShuffleSplit(n_splits=1, train_size=cs, random_state=split_seed)
            ctx_idx, qry_idx = next(sss.split(np.zeros(n_pat), e_all))
            ctx_idx = np.sort(ctx_idx.astype(np.int64))
            qry_idx = np.sort(qry_idx.astype(np.int64))
            t_ctx, e_ctx = t_all[ctx_idx], e_all[ctx_idx]
            t_qry, e_qry = t_all[qry_idx], e_all[qry_idx]
            tau, eval_grid = compute_eval_horizon_and_grid(t_ctx, e_ctx, t_qry, n_grid=50)
            draw_records.append(
                {
                    "cs": cs,
                    "draw": d_idx,
                    "split_seed": split_seed,
                    "draw_seed": draw_seed,
                    "ctx_idx": ctx_idx,
                    "qry_idx": qry_idx,
                    "t_ctx": t_ctx,
                    "e_ctx": e_ctx,
                    "t_qry": t_qry,
                    "e_qry": e_qry,
                    "tau": tau,
                    "eval_grid": eval_grid,
                }
            )
            manifest_rows.append(
                {
                    "context_size": cs,
                    "draw": d_idx,
                    "split_seed": split_seed,
                    "draw_seed": draw_seed,
                    "n_ctx": int(len(ctx_idx)),
                    "n_ctx_events": int(np.sum(e_ctx)),
                    "n_qry": int(len(qry_idx)),
                    "n_qry_events": int(np.sum(e_qry)),
                    "tau": float(tau),
                    "grid_lo": float(eval_grid[0]),
                    "grid_hi": float(eval_grid[-1]),
                }
            )
    pd.DataFrame(manifest_rows).to_csv(out_dir / "draw_manifest.csv", index=False)
    main_draw_records = [r for r in draw_records if r["cs"] in MAIN_CONTEXT_SIZES]

    # ----------------------------------------------------------------------- #
    # 1. Frozen SurvivalICMIL (step 4,000, slide-PCA25 ens50x20) + 2 shuffle checks
    #    across ALL_CONTEXT_SIZES = (20, 30, 50, 100, 200)
    # ----------------------------------------------------------------------- #
    print(f"[TCGA-HNSC] Step 2: Running frozen SurvivalICMIL + shuffle checks across {len(draw_records)} draws...", flush=True)
    ckpt_4k = ICMIL_SURV_ROOT / "workdir" / "phase4b_checkpoints" / "checkpoint_step_0004000.pt"
    st4 = torch.load(ckpt_4k, map_location=device, weights_only=True)
    model_4k = build_survival_icmil(st4["arch"]).to(device)
    model_4k.load_state_dict(st4["model_state_dict"], strict=True)
    model_4k.eval()

    n_draws_all = len(draw_records)
    A_all = np.zeros((n_draws_all, 1024, 25), dtype=np.float64)
    b_all = np.zeros((n_draws_all, 25), dtype=np.float64)
    for d_i, rec in enumerate(draw_records):
        A_z, b_z = fit_context_slide_pca25_affine_safe(u_all[rec["ctx_idx"]], seed=rec["draw_seed"])
        A_all[d_i] = A_z
        b_all[d_i] = b_z

    ens_dir = assert_writable_path(cache_dir / "ens50_proj")
    ens_dir.mkdir(parents=True, exist_ok=True)
    ens_paths: list[Path] = []
    mm_list: list[np.memmap] = []
    for d_i, rec in enumerate(draw_records):
        fp = ens_dir / f"ens50_cs{rec['cs']}_d{rec['draw']:02d}.dat"
        ens_paths.append(fp)
        mm_list.append(np.memmap(fp, dtype=np.float32, mode="w+", shape=(50, n_pat, 20, 25)))

    A_cat_gpu = torch.from_numpy(A_all.transpose(1, 0, 2).reshape(1024, n_draws_all * 25).astype(np.float32)).to(device)
    b_cat_gpu = torch.from_numpy(b_all.reshape(1, n_draws_all * 25).astype(np.float32)).to(device)

    t_p0 = time.perf_counter()
    for p_idx in range(n_pat):
        bag_np = store.get_bag(p_idx)
        bag_t = torch.from_numpy(bag_np).to(device=device, dtype=torch.float32)
        proj_all_np = (bag_t @ A_cat_gpu + b_cat_gpu).reshape(bag_np.shape[0], n_draws_all, 25).cpu().numpy()
        del bag_t
        m_i = bag_np.shape[0]
        pid_crc = int(zlib.crc32(store.pids[p_idx].encode("utf-8")) & 0xFFFFFFFF)
        for d_i, rec in enumerate(draw_records):
            base_seed = 20278000 + rec["cs"] * 100 + rec["draw"]
            p_seed = base_seed * 10_007 + (pid_crc % 99_991) * 31 + p_idx
            rng_sub = np.random.default_rng(p_seed)
            idx_mat = np.empty((50, 20), dtype=np.int64)
            for s_idx in range(50):
                idx_mat[s_idx] = rng_sub.choice(m_i, size=20, replace=(m_i < 20))
            mm_list[d_i][:, p_idx, :, :] = proj_all_np[idx_mat, d_i, :]

    for mm in mm_list:
        mm.flush()
        if getattr(mm, "_mmap", None) is not None:
            mm._mmap.close()
    del mm_list, A_cat_gpu, b_cat_gpu
    print(f"[TCGA-HNSC] Projected ens50x20 subsets for all {n_draws_all} draws in {time.perf_counter() - t_p0:.1f}s.", flush=True)

    npz_ic: dict[str, np.ndarray] = {}
    rows_ic: list[dict[str, Any]] = []
    rows_shuf: list[dict[str, Any]] = []
    for d_i, rec in enumerate(draw_records):
        cs, d_idx = rec["cs"], rec["draw"]
        mm_r = np.memmap(ens_paths[d_i], dtype=np.float32, mode="r", shape=(50, n_pat, 20, 25))
        ens_all = np.array(mm_r, copy=True)
        mm_r._mmap.close()
        del mm_r

        ens_ctx = ens_all[:, rec["ctx_idx"]]
        ens_qry = ens_all[:, rec["qry_idx"]]
        del ens_all

        t0 = time.perf_counter()
        r_norm, s_norm = predict_survival_icmil_ens20x20(
            model_4k, ens_ctx, rec["t_ctx"], rec["e_ctx"], ens_qry, rec["eval_grid"], device, subset_batch=10
        )
        dt_inf = float(time.perf_counter() - t0)
        met_norm = evaluate_survival_predictions(
            rec["t_ctx"], rec["e_ctx"], rec["t_qry"], rec["e_qry"], r_norm, s_norm, rec["tau"], rec["eval_grid"]
        )
        npz_ic[f"risk_cs{cs}_d{d_idx}"] = r_norm
        npz_ic[f"surv_cs{cs}_d{d_idx}"] = s_norm
        rows_ic.append(
            {
                "model_key": "survival_icmil_step4000",
                "input": "uni_slide_pca25_ens50x20",
                "context_size": cs,
                "draw": d_idx,
                "uno_c_index": met_norm["uno_c_index"],
                "ibs": met_norm["ibs"],
                "train_time_sec": 0.0,
                "infer_time_sec": round(dt_inf, 4),
                "hyperparams": "frozen_step4000_ens50x20",
            }
        )

        # Shuffle check 1: context label shuffle
        rng_cl = np.random.default_rng(950_000 + cs * 100 + d_idx)
        perm_c = rng_cl.permutation(cs)
        r_cl, s_cl = predict_survival_icmil_ens20x20(
            model_4k, ens_ctx, rec["t_ctx"][perm_c], rec["e_ctx"][perm_c], ens_qry, rec["eval_grid"], device, subset_batch=10
        )
        met_cl = evaluate_survival_predictions(
            rec["t_ctx"], rec["e_ctx"], rec["t_qry"], rec["e_qry"], r_cl, s_cl, rec["tau"], rec["eval_grid"]
        )
        rho_cl = float(stats.spearmanr(r_norm, r_cl).statistic)

        # Shuffle check 2: query bag shuffle
        rng_qb = np.random.default_rng(960_000 + cs * 100 + d_idx)
        perm_q = rng_qb.permutation(len(rec["qry_idx"]))
        r_qb, s_qb = predict_survival_icmil_ens20x20(
            model_4k, ens_ctx, rec["t_ctx"], rec["e_ctx"], ens_qry[:, perm_q], rec["eval_grid"], device, subset_batch=10
        )
        met_qb = evaluate_survival_predictions(
            rec["t_ctx"], rec["e_ctx"], rec["t_qry"], rec["e_qry"], r_qb, s_qb, rec["tau"], rec["eval_grid"]
        )
        rows_shuf.append(
            {
                "context_size": cs,
                "draw": d_idx,
                "uno_normal": met_norm["uno_c_index"],
                "uno_ctx_label_shuffle": met_cl["uno_c_index"],
                "uno_query_bag_shuffle": met_qb["uno_c_index"],
                "ibs_normal": met_norm["ibs"],
                "ibs_ctx_label_shuffle": met_cl["ibs"],
                "ibs_query_bag_shuffle": met_qb["ibs"],
                "spearman_normal_vs_ctx_shuffle": rho_cl,
            }
        )

    np.savez_compressed(cache_dir / "preds_survival_icmil_step4000.npz", **npz_ic)
    pd.DataFrame(rows_ic).to_csv(cache_dir / "draw_metrics_survival_icmil_step4000.csv", index=False)
    shuf_df = pd.DataFrame(rows_shuf)
    shuf_df.to_csv(cache_dir / "shuffle_checks_survival_icmil.csv", index=False)
    shuf_df.to_csv(out_dir / "external_shuffle_checks.csv", index=False)

    del model_4k
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    for fp in ens_paths:
        try:
            if fp.is_file():
                fp.unlink()
        except OSError:
            pass
    try:
        ens_dir.rmdir()
    except OSError:
        pass

    # ----------------------------------------------------------------------- #
    # 2. Tabular slide-only baselines on c_16:
    #    - ridge_cox_c16, sic_c16, survivalpfn_c16 across ALL_CONTEXT_SIZES (20, 30, 50, 100, 200)
    #    - rsf_c16 across MAIN_CONTEXT_SIZES (50, 100, 200)
    # ----------------------------------------------------------------------- #
    print(f"[TCGA-HNSC] Step 3a: Running ridge_cox_c16 across {len(draw_records)} draws...", flush=True)
    npz_d: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    for rec in draw_records:
        cs, d_idx = rec["cs"], rec["draw"]
        Zc, Zq, _ = fit_transform_slide_pca(u_all[rec["ctx_idx"]], u_all[rec["qry_idx"]], pca_dim=16, seed=rec["draw_seed"])
        t0 = time.perf_counter()
        pred = fit_predict_ridge_cox(Zc, rec["t_ctx"], rec["e_ctx"], Zq, rec["eval_grid"], seed=rec["draw_seed"])
        dt = float(time.perf_counter() - t0)
        met = evaluate_survival_predictions(
            rec["t_ctx"], rec["e_ctx"], rec["t_qry"], rec["e_qry"], pred.risk_scores, pred.surv_probs, rec["tau"], rec["eval_grid"]
        )
        npz_d[f"risk_cs{cs}_d{d_idx}"] = pred.risk_scores
        npz_d[f"surv_cs{cs}_d{d_idx}"] = pred.surv_probs
        rows.append(
            {
                "model_key": "ridge_cox_c16",
                "input": "c_16",
                "context_size": cs,
                "draw": d_idx,
                "uno_c_index": met["uno_c_index"],
                "ibs": met["ibs"],
                "train_time_sec": round(dt, 4),
                "infer_time_sec": 0.0,
                "hyperparams": json.dumps({"alpha": pred.extra_info.get("selected_alpha")}),
            }
        )
    np.savez_compressed(cache_dir / "preds_ridge_cox_c16.npz", **npz_d)
    pd.DataFrame(rows).to_csv(cache_dir / "draw_metrics_ridge_cox_c16.csv", index=False)

    if main_draw_records:
        print(f"[TCGA-HNSC] Step 3b: Running rsf_c16 across {len(main_draw_records)} draws...", flush=True)
        npz_d = {}
        rows = []
        for rec in main_draw_records:
            cs, d_idx = rec["cs"], rec["draw"]
            Zc, Zq, _ = fit_transform_slide_pca(u_all[rec["ctx_idx"]], u_all[rec["qry_idx"]], pca_dim=16, seed=rec["draw_seed"])
            pred = fit_predict_rsf_c16(Zc, rec["t_ctx"], rec["e_ctx"], Zq, rec["eval_grid"], seed=rec["draw_seed"], n_jobs=4)
            met = evaluate_survival_predictions(
                rec["t_ctx"], rec["e_ctx"], rec["t_qry"], rec["e_qry"], pred.risk_scores, pred.surv_probs, rec["tau"], rec["eval_grid"]
            )
            npz_d[f"risk_cs{cs}_d{d_idx}"] = pred.risk_scores
            npz_d[f"surv_cs{cs}_d{d_idx}"] = pred.surv_probs
            rows.append(
                {
                    "model_key": "rsf_c16",
                    "input": "c_16",
                    "context_size": cs,
                    "draw": d_idx,
                    "uno_c_index": met["uno_c_index"],
                    "ibs": met["ibs"],
                    "train_time_sec": round(float(pred.extra_info.get("train_time_sec", 0.0)), 4),
                    "infer_time_sec": round(float(pred.extra_info.get("infer_time_sec", 0.0)), 4),
                    "hyperparams": json.dumps(
                        {
                            "min_samples_leaf": pred.extra_info.get("selected_min_samples_leaf"),
                            "max_features": pred.extra_info.get("selected_max_features"),
                        }
                    ),
                }
            )
        np.savez_compressed(cache_dir / "preds_rsf_c16.npz", **npz_d)
        pd.DataFrame(rows).to_csv(cache_dir / "draw_metrics_rsf_c16.csv", index=False)

    print(f"[TCGA-HNSC] Step 3c: Running sic_c16 across {len(draw_records)} draws...", flush=True)
    sic_runner = SICRunner(survival_head="SuMoPP", device=device_str)
    npz_d = {}
    rows = []
    for rec in draw_records:
        cs, d_idx = rec["cs"], rec["draw"]
        Zc, Zq, _ = fit_transform_slide_pca(u_all[rec["ctx_idx"]], u_all[rec["qry_idx"]], pca_dim=16, seed=rec["draw_seed"])
        t0 = time.perf_counter()
        pred = sic_runner.fit_predict(Zc, rec["t_ctx"], rec["e_ctx"], Zq, rec["eval_grid"])
        dt = float(time.perf_counter() - t0)
        met = evaluate_survival_predictions(
            rec["t_ctx"], rec["e_ctx"], rec["t_qry"], rec["e_qry"], pred.risk_scores, pred.surv_probs, rec["tau"], rec["eval_grid"]
        )
        npz_d[f"risk_cs{cs}_d{d_idx}"] = pred.risk_scores
        npz_d[f"surv_cs{cs}_d{d_idx}"] = pred.surv_probs
        rows.append(
            {
                "model_key": "sic_c16",
                "input": "c_16",
                "context_size": cs,
                "draw": d_idx,
                "uno_c_index": met["uno_c_index"],
                "ibs": met["ibs"],
                "train_time_sec": 0.0,
                "infer_time_sec": round(dt, 4),
                "hyperparams": "frozen_yayapa_sic_SuMoPP",
            }
        )
    np.savez_compressed(cache_dir / "preds_sic_c16.npz", **npz_d)
    pd.DataFrame(rows).to_csv(cache_dir / "draw_metrics_sic_c16.csv", index=False)
    del sic_runner
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[TCGA-HNSC] Step 3d: Running survivalpfn_c16 across {len(draw_records)} draws...", flush=True)
    spfn_runner = SurvivalPFNRunner(device=device_str)
    npz_d = {}
    rows = []
    for rec in draw_records:
        cs, d_idx = rec["cs"], rec["draw"]
        Zc, Zq, _ = fit_transform_slide_pca(u_all[rec["ctx_idx"]], u_all[rec["qry_idx"]], pca_dim=16, seed=rec["draw_seed"])
        t0 = time.perf_counter()
        pred = spfn_runner.fit_predict(Zc, rec["t_ctx"], rec["e_ctx"], Zq, rec["eval_grid"])
        dt = float(time.perf_counter() - t0)
        met = evaluate_survival_predictions(
            rec["t_ctx"], rec["e_ctx"], rec["t_qry"], rec["e_qry"], pred.risk_scores, pred.surv_probs, rec["tau"], rec["eval_grid"]
        )
        npz_d[f"risk_cs{cs}_d{d_idx}"] = pred.risk_scores
        npz_d[f"surv_cs{cs}_d{d_idx}"] = pred.surv_probs
        rows.append(
            {
                "model_key": "survivalpfn_c16",
                "input": "c_16",
                "context_size": cs,
                "draw": d_idx,
                "uno_c_index": met["uno_c_index"],
                "ibs": met["ibs"],
                "train_time_sec": 0.0,
                "infer_time_sec": round(dt, 4),
                "hyperparams": "frozen_survivalpfn_v0.1",
            }
        )
    np.savez_compressed(cache_dir / "preds_survivalpfn_c16.npz", **npz_d)
    pd.DataFrame(rows).to_csv(cache_dir / "draw_metrics_survivalpfn_c16.csv", index=False)
    del spfn_runner
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ----------------------------------------------------------------------- #
    # 3. Five supervised MIL + Cox models on full 1024-d UNI patch bags
    #    - abmil_cox across ALL_CONTEXT_SIZES (20, 30, 50, 100, 200)
    #    - transmil_cox, dsmil_cox, clam_cox, nnmil_cox across MAIN_CONTEXT_SIZES (50, 100, 200)
    # ----------------------------------------------------------------------- #
    for m_name in MIL_MODELS:
        m_recs = draw_records if m_name == "abmil_cox" else main_draw_records
        if not m_recs:
            continue
        t_m0 = time.perf_counter()
        print(f"[TCGA-HNSC] Step 4: Training {m_name} across {len(m_recs)} draws...", flush=True)
        npz_d = {}
        rows = []
        for i_d, rec in enumerate(m_recs):
            cs, d_idx = rec["cs"], rec["draw"]
            pred = fit_predict_mil_cox_draw(
                m_name,
                store,
                rec["ctx_idx"],
                rec["t_ctx"],
                rec["e_ctx"],
                rec["qry_idx"],
                rec["eval_grid"],
                weight_decays=(1e-2, 1e-1),
                checkpoint_epochs=(5, 10, 15, 20, 25, 30),
                inner_folds=3,
                train_patch_cap=256,
                lr=5e-4,
                seed=rec["draw_seed"],
                device=device,
                ram_bags_f16=store.bags_f16,
            )
            met = evaluate_survival_predictions(
                rec["t_ctx"], rec["e_ctx"], rec["t_qry"], rec["e_qry"], pred.risk_scores, pred.surv_probs, rec["tau"], rec["eval_grid"]
            )
            npz_d[f"risk_cs{cs}_d{d_idx}"] = pred.risk_scores
            npz_d[f"surv_cs{cs}_d{d_idx}"] = pred.surv_probs
            rows.append(
                {
                    "model_key": m_name,
                    "input": "uni_patch_bags",
                    "context_size": cs,
                    "draw": d_idx,
                    "uno_c_index": met["uno_c_index"],
                    "ibs": met["ibs"],
                    "train_time_sec": round(float(pred.extra_info.get("train_time_sec", 0.0)), 4),
                    "infer_time_sec": round(float(pred.extra_info.get("infer_time_sec", 0.0)), 4),
                    "hyperparams": json.dumps(
                        {
                            "weight_decay": pred.extra_info.get("selected_weight_decay"),
                            "epoch": pred.extra_info.get("selected_epoch"),
                        }
                    ),
                }
            )
            if (i_d + 1) % 20 == 0:
                print(f"  [{m_name}] {i_d + 1}/{len(m_recs)} draws done ({time.perf_counter() - t_m0:.1f}s)", flush=True)
        np.savez_compressed(cache_dir / f"preds_{m_name}.npz", **npz_d)
        pd.DataFrame(rows).to_csv(cache_dir / f"draw_metrics_{m_name}.csv", index=False)

    # ----------------------------------------------------------------------- #
    # 4. Aggregate draw metrics, B = 2,000 patient-level bootstrap, stability
    #    across draws, and 2- & 5-year calibration curves
    # ----------------------------------------------------------------------- #
    print("[TCGA-HNSC] Step 5: Computing B = 2,000 bootstrap, draw stability & 2/5-year calibration...", flush=True)
    combined_df = pd.concat(
        [pd.read_csv(cache_dir / f"draw_metrics_{m}.csv") for m in active_models], ignore_index=True
    )
    combined_df.to_csv(out_dir / "external_draw_metrics.csv", index=False)

    recs_by_cs: dict[int, list[dict[str, Any]]] = {cs: [r for r in draw_records if r["cs"] == cs] for cs in active_context_sizes}
    comps_by_cs: dict[str, dict[int, list[dict[str, Any]]]] = {m: {} for m in active_models}
    qry_pool_idx_by_cs: dict[int, list[np.ndarray]] = {cs: [r["qry_idx"] for r in recs_by_cs[cs]] for cs in active_context_sizes}
    loaded_preds = {m: np.load(cache_dir / f"preds_{m}.npz") for m in active_models}

    for m in active_models:
        m_cs_list = active_context_sizes if m in LOW_CTX_MODELS else MAIN_CONTEXT_SIZES
        for cs in m_cs_list:
            comps_by_cs[m][cs] = []
            for rec in recs_by_cs[cs]:
                d_idx = rec["draw"]
                r_p = np.asarray(loaded_preds[m][f"risk_cs{cs}_d{d_idx}"], dtype=np.float64)
                s_p = np.asarray(loaded_preds[m][f"surv_cs{cs}_d{d_idx}"], dtype=np.float64)
                comps_by_cs[m][cs].append(
                    precompute_query_metric_components(
                        rec["t_ctx"],
                        rec["e_ctx"],
                        rec["t_qry"],
                        rec["e_qry"],
                        r_p,
                        s_p,
                        rec["tau"],
                        rec["eval_grid"],
                        verify=(d_idx == 0),
                    )
                )

    has_main = all(cs in qry_pool_idx_by_cs for cs in MAIN_CONTEXT_SIZES)
    all_main_qry_idx = (qry_pool_idx_by_cs[50] + qry_pool_idx_by_cs[100] + qry_pool_idx_by_cs[200]) if has_main else []

    def _concat_main(model_key: str) -> list[dict[str, Any]]:
        return comps_by_cs[model_key][50] + comps_by_cs[model_key][100] + comps_by_cs[model_key][200]

    per_model_summary: dict[str, Any] = {}
    all_cal_rows: list[dict[str, Any]] = []
    for m_idx, m in enumerate(SLIDE_ONLY_MODELS):
        if m not in active_models:
            continue
        sub_m = combined_df[combined_df["model_key"] == m]
        m_cs_list = active_context_sizes if m in LOW_CTX_MODELS else MAIN_CONTEXT_SIZES
        by_cs: dict[str, Any] = {}
        for cs in m_cs_list:
            b_self = _single_model_patient_bootstrap(
                qry_pool_idx_by_cs[cs], comps_by_cs[m][cs], n_pool=n_pat, n_boot=2000, seed=3_000_000 + m_idx * 1000 + cs
            )
            sub_cs = sub_m[sub_m["context_size"] == cs]
            stab = compute_draw_stability(sub_cs, recs_by_cs[cs], loaded_preds[m], n_pat=n_pat)
            cal_sum, cal_rows = compute_calibration_at_horizons(
                m, cs, recs_by_cs[cs], loaded_preds[m], t_all, e_all, CALIBRATION_HORIZONS_DAYS
            )
            all_cal_rows.extend(cal_rows)
            by_cs[str(cs)] = {
                "uno_c_mean": round(b_self["uno_c_mean"], 6),
                "uno_c_ci95_low": round(b_self["uno_c_ci95_low"], 6),
                "uno_c_ci95_high": round(b_self["uno_c_ci95_high"], 6),
                "ibs_mean": round(b_self["ibs_mean"], 6),
                "ibs_ci95_low": round(b_self["ibs_ci95_low"], 6),
                "ibs_ci95_high": round(b_self["ibs_ci95_high"], 6),
                "train_time_sec_mean": round(float(sub_cs["train_time_sec"].mean()), 4),
                "infer_time_sec_mean": round(float(sub_cs["infer_time_sec"].mean()), 4),
                "stability": stab,
                "calibration": cal_sum,
            }
        entry_m: dict[str, Any] = {"by_context_size": by_cs}
        if has_main:
            b_avg = _single_model_patient_bootstrap(
                all_main_qry_idx, _concat_main(m), n_pool=n_pat, n_boot=2000, seed=3_000_000 + m_idx * 1000
            )
            sub_main = sub_m[sub_m["context_size"].isin(MAIN_CONTEXT_SIZES)]
            entry_m["avg_over_50_100_200"] = {
                "uno_c_mean": round(b_avg["uno_c_mean"], 6),
                "uno_c_ci95_low": round(b_avg["uno_c_ci95_low"], 6),
                "uno_c_ci95_high": round(b_avg["uno_c_ci95_high"], 6),
                "ibs_mean": round(b_avg["ibs_mean"], 6),
                "ibs_ci95_low": round(b_avg["ibs_ci95_low"], 6),
                "ibs_ci95_high": round(b_avg["ibs_ci95_high"], 6),
                "train_time_sec_mean": round(float(sub_main["train_time_sec"].mean()), 4),
                "infer_time_sec_mean": round(float(sub_main["infer_time_sec"].mean()), 4),
            }
        per_model_summary[m] = entry_m
    pd.DataFrame(all_cal_rows).to_csv(out_dir / "external_calibration_curves.csv", index=False)

    paired_specs = [
        ("survival_icmil_minus_ridge_cox_c16", "survival_icmil_step4000", "ridge_cox_c16"),
        ("survival_icmil_minus_abmil_cox", "survival_icmil_step4000", "abmil_cox"),
        ("survival_icmil_minus_clam_cox", "survival_icmil_step4000", "clam_cox"),
        ("survival_icmil_minus_dsmil_cox", "survival_icmil_step4000", "dsmil_cox"),
        ("survival_icmil_minus_transmil_cox", "survival_icmil_step4000", "transmil_cox"),
        ("survival_icmil_minus_nnmil_cox", "survival_icmil_step4000", "nnmil_cox"),
        ("survival_icmil_minus_rsf_c16", "survival_icmil_step4000", "rsf_c16"),
        ("survival_icmil_minus_sic_c16", "survival_icmil_step4000", "sic_c16"),
        ("survival_icmil_minus_survivalpfn_c16", "survival_icmil_step4000", "survivalpfn_c16"),
    ]

    paired_summary: dict[str, Any] = {}
    for p_idx, (p_name, lhs, rhs) in enumerate(paired_specs):
        if lhs not in active_models or rhs not in active_models:
            continue
        p_cs_list = active_context_sizes if (lhs in LOW_CTX_MODELS and rhs in LOW_CTX_MODELS) else MAIN_CONTEXT_SIZES
        by_cs_p: dict[str, Any] = {}
        for cs in p_cs_list:
            bp = patient_bootstrap_across_draws(
                qry_pool_idx_by_cs[cs],
                comps_by_cs[lhs][cs],
                comps_by_cs[rhs][cs],
                n_pool_patients=n_pat,
                n_boot=2000,
                seed=3_100_000 + p_idx * 1000 + cs,
            )
            by_cs_p[str(cs)] = {
                "uno_diff_mean": round(float(bp["uno_c_index"]["mean_diff"]), 6),
                "uno_diff_ci95_low": round(float(bp["uno_c_index"]["ci95_patient_boot_low"]), 6),
                "uno_diff_ci95_high": round(float(bp["uno_c_index"]["ci95_patient_boot_high"]), 6),
                "ibs_diff_mean": round(float(bp["ibs"]["mean_diff"]), 6),
                "ibs_diff_ci95_low": round(float(bp["ibs"]["ci95_patient_boot_low"]), 6),
                "ibs_diff_ci95_high": round(float(bp["ibs"]["ci95_patient_boot_high"]), 6),
            }
        entry_p: dict[str, Any] = {"by_context_size": by_cs_p}
        if has_main:
            bp_avg = patient_bootstrap_across_draws(
                all_main_qry_idx,
                _concat_main(lhs),
                _concat_main(rhs),
                n_pool_patients=n_pat,
                n_boot=2000,
                seed=3_200_000 + p_idx * 1000,
            )
            entry_p["avg_over_50_100_200"] = {
                "uno_diff_mean": round(float(bp_avg["uno_c_index"]["mean_diff"]), 6),
                "uno_diff_ci95_low": round(float(bp_avg["uno_c_index"]["ci95_patient_boot_low"]), 6),
                "uno_diff_ci95_high": round(float(bp_avg["uno_c_index"]["ci95_patient_boot_high"]), 6),
                "ibs_diff_mean": round(float(bp_avg["ibs"]["mean_diff"]), 6),
                "ibs_diff_ci95_low": round(float(bp_avg["ibs"]["ci95_patient_boot_low"]), 6),
                "ibs_diff_ci95_high": round(float(bp_avg["ibs"]["ci95_patient_boot_high"]), 6),
            }
        paired_summary[p_name] = entry_p

    if has_main:
        prim_avg = paired_summary["survival_icmil_minus_ridge_cox_c16"]["avg_over_50_100_200"]
        primary_endpoint: dict[str, Any] = {
            "comparison": "SurvivalICMIL (step 4,000, slide-PCA25 ens50x20) minus ridge_cox_c16, averaged over C in {50, 100, 200}",
            "uno_c_index": {
                "mean_diff": prim_avg["uno_diff_mean"],
                "ci95_low": prim_avg["uno_diff_ci95_low"],
                "ci95_high": prim_avg["uno_diff_ci95_high"],
                "decision": decide_uno_primary(prim_avg["uno_diff_ci95_low"]),
                "rules": "Superior if ci95_low > 0; Non-inferior if ci95_low > -0.03; else Inconclusive",
            },
            "ibs": {
                "mean_diff": prim_avg["ibs_diff_mean"],
                "ci95_low": prim_avg["ibs_diff_ci95_low"],
                "ci95_high": prim_avg["ibs_diff_ci95_high"],
                "decision": decide_ibs_primary(prim_avg["ibs_diff_ci95_high"]),
                "rules": "Superior if ci95_high < 0; Non-inferior if ci95_high < +0.01; else Inconclusive",
            },
        }
    else:
        primary_endpoint = {"note": "dry_run_low_ctx_only (C in {20, 30})"}

    shuffle_summary: dict[str, Any] = {}
    for cs in active_context_sizes:
        s_cs = shuf_df[shuf_df["context_size"] == cs]
        shuffle_summary[str(cs)] = {
            "uno_normal_mean": round(float(s_cs["uno_normal"].mean()), 6),
            "uno_ctx_label_shuffle_mean": round(float(s_cs["uno_ctx_label_shuffle"].mean()), 6),
            "uno_query_bag_shuffle_mean": round(float(s_cs["uno_query_bag_shuffle"].mean()), 6),
            "uno_drop_ctx_shuffle": round(float((s_cs["uno_normal"] - s_cs["uno_ctx_label_shuffle"]).mean()), 6),
            "spearman_normal_vs_ctx_shuffle_mean": round(float(s_cs["spearman_normal_vs_ctx_shuffle"].mean()), 6),
            "ibs_normal_mean": round(float(s_cs["ibs_normal"].mean()), 6),
            "ibs_ctx_label_shuffle_mean": round(float(s_cs["ibs_ctx_label_shuffle"].mean()), 6),
            "ibs_query_bag_shuffle_mean": round(float(s_cs["ibs_query_bag_shuffle"].mean()), 6),
        }
    if has_main:
        s_main = shuf_df[shuf_df["context_size"].isin(MAIN_CONTEXT_SIZES)]
        shuffle_summary["avg_over_50_100_200"] = {
            "uno_normal_mean": round(float(s_main["uno_normal"].mean()), 6),
            "uno_ctx_label_shuffle_mean": round(float(s_main["uno_ctx_label_shuffle"].mean()), 6),
            "uno_query_bag_shuffle_mean": round(float(s_main["uno_query_bag_shuffle"].mean()), 6),
            "uno_drop_ctx_shuffle": round(float((s_main["uno_normal"] - s_main["uno_ctx_label_shuffle"]).mean()), 6),
            "spearman_normal_vs_ctx_shuffle_mean": round(float(s_main["spearman_normal_vs_ctx_shuffle"].mean()), 6),
        }

    summary = {
        "protocol_version": "EXTERNAL_PROTOCOL.md (TCGA-HNSC)",
        "dry_run_fake_outcomes": bool(dry_run_fake_outcomes),
        "total_runtime_sec": round(float(time.perf_counter() - t0_all), 2),
        "hash_verification": hash_report,
        "cohort_counts": {
            "n_patients_with_primary_diagnostic_slide": n_pat,
            "n_deaths_among_them": n_deaths,
            "event_rate": round(float(n_deaths / n_pat), 6),
        },
        "primary_endpoint": primary_endpoint,
        "per_model_summary": per_model_summary,
        "paired_comparisons": paired_summary,
        "shuffle_checks_survival_icmil": shuffle_summary,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[TCGA-HNSC] DONE in {summary['total_runtime_sec']:.1f}s.", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-execution EXTERNAL_PROTOCOL.md evaluation on TCGA-HNSC.")
    parser.add_argument("--manifest-csv", type=Path, required=True, help="Curated TCGA-HNSC manifest CSV.")
    parser.add_argument("--h5-dir", type=Path, required=True, help="Directory of extracted 448-px UNI .h5 bags.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Writable output directory under results/.")
    parser.add_argument(
        "--dry-run-fake-outcomes",
        action="store_true",
        help="Permute (time, event) pairs across patients and run dry-run draws only (never real outcomes).",
    )
    parser.add_argument("--dry-run-draws", type=int, default=2, help="Draws per context size in dry run.")
    parser.add_argument("--dry-run-perm-seed", type=int, default=999999, help="Permutation seed for fake outcomes.")
    parser.add_argument(
        "--dry-run-low-ctx-only",
        action="store_true",
        help="Dry run only: restrict to low-context sizes C in {20, 30} and LOW_CTX_MODELS.",
    )
    args = parser.parse_args()
    run_external_tcga_hnsc(
        manifest_csv=args.manifest_csv,
        h5_dir=args.h5_dir,
        out_dir=args.out_dir,
        dry_run_fake_outcomes=args.dry_run_fake_outcomes,
        dry_run_draws=args.dry_run_draws,
        dry_run_perm_seed=args.dry_run_perm_seed,
        dry_run_low_ctx_only=args.dry_run_low_ctx_only,
    )


if __name__ == "__main__":
    main()
