"""POST-HOC Follow-Up Analyses to the Locked Heatmap-TIL Alignment Run (Parts 1 & 2).

STRICTLY POST-HOC — DO NOT CONFLATE WITH LOCKED PRE-SPECIFIED ENDPOINTS.
- Read-only with respect to HEATMAP_TIL_PROTOCOL.md, locked scripts, locked TIL outputs,
  frozen evaluation results, and E: drive.
- Zero survival outcomes used.
- Writes ONLY to results/heatmap_til/posthoc/.

PART 1: Slide-level TIL link — site and stain confounding check (N = 247 evaluable slides)
  1. Tissue source site counts (2 chars after 'TCGA-' in barcode).
  2. Raw Spearman, (a) site-adjusted partial Spearman (sites < 5 merged to 'other'),
     (b) within-site permutation test (10,000 permutations, seed 20261201),
     (c) fully adjusted partial Spearman (+ slide mean stain RGB/OD, n_tiles, mean tissue_frac).
  3. Same for ABMIL.
  4. Leave-one-site-out (LOSO) across every large site (n >= 5, especially CV).

PART 2: ABMIL fairness check (POST-HOC, DESCRIPTIVE ONLY)
  - 180-degree within-slide rotation null and paired real-minus-rotation test for
    ABMIL attention vs TIL (FRACTIONAL primary, BINARY sensitivity), identical to SurvivalICMIL.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import h5py
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import pearsonr, rankdata, spearmanr, t as t_dist
import torch

EVAL_ROOT = Path(__file__).resolve().parents[3]
LOCKED_TIL_DIR = EVAL_ROOT / "results" / "heatmap_til"
POSTHOC_DIR = LOCKED_TIL_DIR / "posthoc"
for p in (str(EVAL_ROOT), str(LOCKED_TIL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from pipeline.paths_config import assert_writable_path
from pipeline.run_tcga_hnsc_external_eval import load_external_bags
from analyses import run_heatmap_til_analysis as locked_til

MASTER_SEED = locked_til.MASTER_SEED
N_PERM = 10000
N_BOOT = locked_til.N_BOOTSTRAP
MIN_SITE_N = 5


def compute_slide_stain_stats(pid: str) -> dict[str, float]:
    """Compute mean RGB and mean Optical Density (OD = -log10(RGB/255)) of tissue pixels
    (inside saved CLAM mask > 0) on the slide thumbnail.
    """
    thumb_rgb = np.asarray(Image.open(locked_til.THUMB_DIR / f"{pid}_thumb.png").convert("RGB"), dtype=np.float64)
    mask_bool = np.asarray(Image.open(locked_til.THUMB_DIR / f"{pid}_mask.png")) > 0
    pix = thumb_rgb[mask_bool] if mask_bool.any() else thumb_rgb.reshape(-1, 3)
    rgb_mean = pix.mean(axis=0)
    od = -np.log10(np.clip(pix, 1.0, 255.0) / 255.0)
    od_mean = od.mean(axis=0)
    return {
        "mean_rgb_r": float(rgb_mean[0]),
        "mean_rgb_g": float(rgb_mean[1]),
        "mean_rgb_b": float(rgb_mean[2]),
        "mean_rgb_gray": float(rgb_mean.mean()),
        "mean_od_r": float(od_mean[0]),
        "mean_od_g": float(od_mean[1]),
        "mean_od_b": float(od_mean[2]),
        "mean_od_intensity": float(od_mean.mean()),
    }


def partial_spearman_ols(
    x: np.ndarray,
    y: np.ndarray,
    Z: np.ndarray,
    seed: int,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Partial Spearman correlation between x and y adjusting for covariate matrix Z
    (which should NOT include intercept; intercept is added automatically).
    Computes exact OLS residual correlation, analytic two-sided t-test p-value (df = n - 2 - k),
    and B=10,000 case-resampling bootstrap 95% CI.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    n = len(x)
    X_des = np.column_stack([np.ones(n, dtype=np.float64), Z])
    rank_X = int(np.linalg.matrix_rank(X_des))
    k_cov = rank_X - 1  # number of independent non-intercept covariates
    df = n - 2 - k_cov

    def _fit_r(xv: np.ndarray, yv: np.ndarray, Xd: np.ndarray) -> float:
        rx = rankdata(xv, method="average")
        ry = rankdata(yv, method="average")
        bx, *_ = np.linalg.lstsq(Xd, rx, rcond=None)
        by, *_ = np.linalg.lstsq(Xd, ry, rcond=None)
        ex = rx - Xd @ bx
        ey = ry - Xd @ by
        if float(np.std(ex)) <= 1e-15 or float(np.std(ey)) <= 1e-15:
            return float("nan")
        return float(pearsonr(ex, ey).statistic)

    r_obs = _fit_r(x, y, X_des)
    if np.isfinite(r_obs) and df > 0 and abs(r_obs) < 1.0 - 1e-15:
        t_stat = r_obs * np.sqrt(df / max(1.0 - r_obs * r_obs, 1e-15))
        p_val = float(2.0 * t_dist.sf(abs(t_stat), df))
    else:
        t_stat, p_val = float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    boot_r = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_r[b] = _fit_r(x[idx], y[idx], X_des[idx])
    valid = boot_r[np.isfinite(boot_r)]
    ci = [float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))]

    return {
        "n_slides": int(n),
        "k_covariates": int(k_cov),
        "df": int(df),
        "partial_spearman_rho": round(r_obs, 6),
        "ci95": [round(ci[0], 6), round(ci[1], 6)],
        "t_stat": round(float(t_stat), 4),
        "p_two_sided": float(p_val),
    }


def within_site_permutation_test(
    risk: np.ndarray,
    til: np.ndarray,
    sites_raw: np.ndarray,
    X_site_merged: np.ndarray,
    seed: int,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Shuffle TIL ONLY within each tissue source site (10,000 permutations, seed 20261201).
    Evaluates BOTH:
      1. Raw Spearman(risk, til_perm): preserves between-site signal; tests whether observed
         raw Spearman exceeds the between-site null expectation.
      2. Site-adjusted partial Spearman(risk, til_perm | site_merged): null centered at 0;
         exact two-sided permutation p-value for within-site association.
    """
    n = len(risk)
    r_risk = rankdata(risk, method="average")
    r_til = rankdata(til, method="average")

    # Pre-center risk ranks for fast raw Spearman
    rc = r_risk - r_risk.mean()
    rc_norm = float(np.linalg.norm(rc))
    tc = r_til - r_til.mean()
    tc_norm = float(np.linalg.norm(tc))
    obs_raw = float(np.dot(rc, tc) / (rc_norm * tc_norm))

    # Precompute projection matrix onto orthogonal complement of X_site_merged (with intercept)
    Xd = np.column_stack([np.ones(n, dtype=np.float64), X_site_merged])
    Q, _ = np.linalg.qr(Xd)
    ex_risk = r_risk - Q @ (Q.T @ r_risk)
    ex_norm = float(np.linalg.norm(ex_risk))
    ey_obs = r_til - Q @ (Q.T @ r_til)
    obs_part = float(np.dot(ex_risk, ey_obs) / (ex_norm * float(np.linalg.norm(ey_obs))))

    # Group indices by exact raw site (strictest within-site shuffle)
    site_groups = [np.flatnonzero(sites_raw == s) for s in np.unique(sites_raw)]
    multi_groups = [g for g in site_groups if len(g) >= 2]

    rng = np.random.default_rng(seed)
    perm_raw = np.empty(n_perm, dtype=np.float64)
    perm_part = np.empty(n_perm, dtype=np.float64)
    t_buf = r_til.copy()

    for p in range(n_perm):
        t_buf[:] = r_til
        for g in multi_groups:
            t_buf[g] = r_til[rng.permutation(g)]
        # Raw Spearman (since permuting r_til preserves its mean & norm!)
        t_c = t_buf - r_til.mean()
        perm_raw[p] = float(np.dot(rc, t_c) / (rc_norm * tc_norm))
        # Site-adjusted partial Spearman
        ey = t_buf - Q @ (Q.T @ t_buf)
        perm_part[p] = float(np.dot(ex_risk, ey) / (ex_norm * float(np.linalg.norm(ey))))

    raw_null_mean = float(np.mean(perm_raw))
    raw_null_sd = float(np.std(perm_raw, ddof=1))
    p_raw_one_le = float((1 + int(np.sum(perm_raw <= obs_raw))) / (n_perm + 1))
    p_raw_two_centered = float(
        (1 + int(np.sum(np.abs(perm_raw - raw_null_mean) >= abs(obs_raw - raw_null_mean)))) / (n_perm + 1)
    )

    part_null_mean = float(np.mean(perm_part))
    part_null_sd = float(np.std(perm_part, ddof=1))
    p_part_one_le = float((1 + int(np.sum(perm_part <= obs_part))) / (n_perm + 1))
    p_part_two = float((1 + int(np.sum(np.abs(perm_part) >= abs(obs_part)))) / (n_perm + 1))

    return {
        "n_permutations": int(n_perm),
        "n_raw_sites": int(len(site_groups)),
        "n_sites_with_ge2_slides": int(len(multi_groups)),
        "raw_spearman_within_site_perm": {
            "obs_rho": round(obs_raw, 6),
            "null_mean_between_site": round(raw_null_mean, 6),
            "null_sd": round(raw_null_sd, 6),
            "null_p025": round(float(np.percentile(perm_raw, 2.5)), 6),
            "null_p975": round(float(np.percentile(perm_raw, 97.5)), 6),
            "p_one_sided_le": round(p_raw_one_le, 6),
            "p_two_sided_centered": round(p_raw_two_centered, 6),
        },
        "site_adjusted_partial_within_site_perm": {
            "obs_partial_rho": round(obs_part, 6),
            "null_mean": round(part_null_mean, 6),
            "null_sd": round(part_null_sd, 6),
            "null_p025": round(float(np.percentile(perm_part, 2.5)), 6),
            "null_p975": round(float(np.percentile(perm_part, 97.5)), 6),
            "p_one_sided_le": round(p_part_one_le, 6),
            "p_two_sided": round(p_part_two, 6),
        },
    }


def run_part1_site_stain(df_frac: pd.DataFrame, df_bin: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    print("=== PART 1 (POST-HOC): SITE & STAIN CONFOUNDING ANALYSIS (N = 247) ===", flush=True)
    sub = df_frac[df_frac["icmil_rho_plain"].notna()].copy().reset_index(drop=True)
    bin_by_pid = df_bin.set_index("patient_id")["slide_mean_til"].to_dict()
    sub["slide_mean_til_binary"] = sub["patient_id"].map(bin_by_pid)
    assert len(sub) == 247, f"Expected 247 evaluable slides, got {len(sub)}"

    # 1. Tissue source site = 2 characters after "TCGA-"
    sub["site_raw"] = sub["slide_barcode"].astype(str).str.split("-").str[1]
    site_counts_raw = sub["site_raw"].value_counts().to_dict()
    large_sites = sorted([s for s, cnt in site_counts_raw.items() if cnt >= MIN_SITE_N], key=lambda s: (-site_counts_raw[s], s))
    small_sites = sorted([s for s, cnt in site_counts_raw.items() if cnt < MIN_SITE_N], key=lambda s: (-site_counts_raw[s], s))
    sub["site_merged"] = np.where(sub["site_raw"].isin(large_sites), sub["site_raw"], "other")
    site_counts_merged = sub["site_merged"].value_counts().to_dict()

    # Compute slide stain intensity (mean RGB/OD on tissue pixels) & mean_tissue_frac from locked code
    stain_rows: list[dict[str, Any]] = []
    for _, row in sub.iterrows():
        pid = str(row["patient_id"])
        st = compute_slide_stain_stats(pid)
        with h5py.File(locked_til.H5_DIR / f"{pid}.h5", "r") as hf:
            coords = np.asarray(hf["coords"][:], dtype=np.float64)
            tile_px_l0 = float(hf.attrs["tile_px_l0"])
            sx = float(hf.attrs["level0_to_thumb_scale_x"])
            sy = float(hf.attrs["level0_to_thumb_scale_y"])
        qc = locked_til.compute_slide_tile_qc(pid, coords, tile_px_l0, sx, sy)
        st["mean_tissue_frac"] = float(np.mean(qc["tissue_frac"]))
        st["pen_flag_frac"] = float(np.mean(qc["pen_ink_flag"]))
        stain_rows.append(st)

    stain_df = pd.DataFrame(stain_rows)
    cov_df = pd.concat([sub.reset_index(drop=True), stain_df], axis=1)

    # Site dummy matrix (drop 'other' as reference so intercept + 13 dummies span all 14 merged site groups)
    site_dummy_cols = [s for s in large_sites]
    X_site = np.column_stack([(cov_df["site_merged"].to_numpy() == s).astype(np.float64) for s in site_dummy_cols])

    # Full covariate matrix: site dummies + rank(mean_od_r, g, b) + rank(n_tiles) + rank(mean_tissue_frac)
    r_od_r = rankdata(cov_df["mean_od_r"].to_numpy(), method="average")
    r_od_g = rankdata(cov_df["mean_od_g"].to_numpy(), method="average")
    r_od_b = rankdata(cov_df["mean_od_b"].to_numpy(), method="average")
    r_od_1d = rankdata(cov_df["mean_od_intensity"].to_numpy(), method="average")
    r_rgb_1d = rankdata(cov_df["mean_rgb_gray"].to_numpy(), method="average")
    r_ntiles = rankdata(cov_df["n_tiles_total"].to_numpy(), method="average")
    r_mtf = rankdata(cov_df["mean_tissue_frac"].to_numpy(), method="average")

    X_full_3ch_od = np.column_stack([X_site, r_od_r, r_od_g, r_od_b, r_ntiles, r_mtf])
    X_full_1d_od = np.column_stack([X_site, r_od_1d, r_ntiles, r_mtf])
    X_full_rgb_od = np.column_stack([X_site, r_od_1d, r_rgb_1d, r_ntiles, r_mtf])

    results_by_map: dict[str, Any] = {}
    loso_rows: list[dict[str, Any]] = []

    for map_name, til_col in [("FRACTIONAL", "slide_mean_til"), ("BINARY", "slide_mean_til_binary")]:
        til_vec = cov_df[til_col].to_numpy(dtype=np.float64)
        map_res: dict[str, Any] = {}
        for m_idx, (m_name, risk_col) in enumerate([("SurvivalICMIL", "icmil_risk_frozen"), ("ABMIL", "abmil_risk_frozen")]):
            risk_vec = cov_df[risk_col].to_numpy(dtype=np.float64)
            s_off = (0 if map_name == "FRACTIONAL" else 500) + m_idx * 100

            raw_res = locked_til.bootstrap_slide_level_spearman(risk_vec, til_vec, seed=MASTER_SEED + s_off + 1)
            site_adj = partial_spearman_ols(risk_vec, til_vec, X_site, seed=MASTER_SEED + s_off + 2)
            perm_res = within_site_permutation_test(
                risk_vec, til_vec, cov_df["site_raw"].to_numpy(), X_site, seed=MASTER_SEED + s_off + 3, n_perm=N_PERM
            )
            full_3ch = partial_spearman_ols(risk_vec, til_vec, X_full_3ch_od, seed=MASTER_SEED + s_off + 4)
            full_1d = partial_spearman_ols(risk_vec, til_vec, X_full_1d_od, seed=MASTER_SEED + s_off + 5)
            full_rgb_od = partial_spearman_ols(risk_vec, til_vec, X_full_rgb_od, seed=MASTER_SEED + s_off + 6)

            # Leave-one-site-out across all 13 large sites (n >= 5)
            loso_dict: dict[str, Any] = {}
            loso_rhos: list[float] = []
            for ls in large_sites:
                keep_m = cov_df["site_raw"].to_numpy() != ls
                r_lo = spearmanr(risk_vec[keep_m], til_vec[keep_m])
                rho_lo = float(r_lo.statistic)
                p_lo = float(r_lo.pvalue)
                loso_dict[ls] = {
                    "n_removed": int((~keep_m).sum()),
                    "n_remaining": int(keep_m.sum()),
                    "spearman_rho": round(rho_lo, 6),
                    "p_two_sided": float(p_lo),
                }
                loso_rhos.append(rho_lo)
                if map_name == "FRACTIONAL":
                    loso_rows.append(
                        {
                            "model": m_name,
                            "site_left_out": ls,
                            "n_removed": int((~keep_m).sum()),
                            "n_remaining": int(keep_m.sum()),
                            "spearman_rho": round(rho_lo, 6),
                            "p_two_sided": float(p_lo),
                        }
                    )

            map_res[m_name] = {
                "raw_spearman": raw_res,
                "a_site_adjusted_partial_spearman": site_adj,
                "b_within_site_permutation_10k": perm_res,
                "c_fully_adjusted_3ch_od_ntiles_tf": full_3ch,
                "c_fully_adjusted_1d_od_ntiles_tf": full_1d,
                "c_fully_adjusted_rgb_od_ntiles_tf": full_rgb_od,
                "d_leave_one_site_out": {
                    "n_large_sites_tested": len(large_sites),
                    "min_rho": round(float(min(loso_rhos)), 6),
                    "max_rho": round(float(max(loso_rhos)), 6),
                    "without_CV": loso_dict["CV"],
                    "by_site": loso_dict,
                },
            }
        results_by_map[map_name] = map_res

    part1_summary = {
        "label": "POST-HOC — SITE & STAIN CONFOUNDING ANALYSIS (NO SURVIVAL OUTCOMES USED)",
        "n_slides": int(len(cov_df)),
        "min_site_count_for_own_dummy": MIN_SITE_N,
        "n_raw_sites": int(len(site_counts_raw)),
        "large_sites_ge_5": {s: int(site_counts_raw[s]) for s in large_sites},
        "small_sites_merged_to_other": {s: int(site_counts_raw[s]) for s in small_sites},
        "merged_site_counts": {k: int(v) for k, v in site_counts_merged.items()},
        "results": results_by_map,
    }
    return cov_df, pd.DataFrame(loso_rows), part1_summary


def run_part2_abmil_rot180(device: torch.device) -> tuple[pd.DataFrame, dict[str, Any]]:
    print("=== PART 2 (POST-HOC): ABMIL 180-DEGREE ROTATION NULL & PAIRED TEST ===", flush=True)
    man, t_all, e_all, ctx_idx, qry_idx, _frozen_icmil, frozen_abmil = locked_til.load_cohort_split()
    all_q_pos = list(range(len(qry_idx)))

    store = load_external_bags(man, locked_til.H5_DIR)
    det_mode_used = False
    det_mode_note = ""
    try:
        torch.use_deterministic_algorithms(True)
        attn_by_qpos, ab_r, ab_mad = locked_til.refit_abmil_and_extract_attention(
            store, ctx_idx, t_all[ctx_idx], e_all[ctx_idx], qry_idx, all_q_pos, frozen_abmil, device
        )
        det_mode_used = True
        det_mode_note = "torch.use_deterministic_algorithms(True) succeeded with CUBLAS_WORKSPACE_CONFIG=:4096:8"
    except RuntimeError as e:
        torch.use_deterministic_algorithms(False)
        det_mode_used = False
        det_mode_note = f"Deterministic mode raised RuntimeError ({e}); fell back to standard CUDA refit with approved 1e-3 tolerance."
        print(f"[ABMIL Refit] {det_mode_note}", flush=True)
        attn_by_qpos, ab_r, ab_mad = locked_til.refit_abmil_and_extract_attention(
            store, ctx_idx, t_all[ctx_idx], e_all[ctx_idx], qry_idx, all_q_pos, frozen_abmil, device
        )
    finally:
        torch.use_deterministic_algorithms(False)

    # Verify match to locked til_alignment_per_slide_fractional.csv (approved tolerance: 1e-3)
    locked_frac = pd.read_csv(LOCKED_TIL_DIR / "til_alignment_per_slide_fractional.csv").set_index("patient_id")
    abs_deltas: list[tuple[str, float]] = []

    per_slide_rows: list[dict[str, Any]] = []
    for q_pos in all_q_pos:
        g_idx = int(qry_idx[q_pos])
        pid = str(man.loc[g_idx, "patient_id"])
        barcode = str(man.loc[g_idx, "slide_barcode"])
        with h5py.File(locked_til.H5_DIR / f"{pid}.h5", "r") as hf:
            coords = np.asarray(hf["coords"][:], dtype=np.float64)
            tile_px_l0 = float(hf.attrs["tile_px_l0"])
            mpp_l0 = float(hf.attrs["mpp_l0"])
            sx = float(hf.attrs["level0_to_thumb_scale_x"])
            sy = float(hf.attrs["level0_to_thumb_scale_y"])
        qc = locked_til.compute_slide_tile_qc(pid, coords, tile_px_l0, sx, sy)
        order = np.lexsort((coords[:, 1], coords[:, 0]))
        coords_o = coords[order]
        attn_o = attn_by_qpos[q_pos][order]
        tf_o = qc["tissue_frac"][order]
        pen_o = qc["pen_ink_flag"][order]
        fail_tf = tf_o < locked_til.TISSUE_FRAC_MIN
        fail_pen = pen_o

        row_out: dict[str, Any] = {"patient_id": pid, "slide_barcode": barcode, "abmil_risk_frozen": round(float(frozen_abmil[q_pos]), 6)}
        for seg_type in ("FRACTIONAL", "BINARY"):
            parsed = locked_til.parse_dicom_seg(locked_til.TIL_DIR / seg_type / f"{pid}_{barcode}.dcm")
            P_seg = parsed["P_seg"]
            P_rot = P_seg[::-1, ::-1]
            til_real, cov_real = locked_til.map_til_grid_to_tiles(P_seg, parsed["dx_um"], parsed["dy_um"], coords_o, tile_px_l0, mpp_l0)
            til_rot, cov_rot = locked_til.map_til_grid_to_tiles(P_rot, parsed["dx_um"], parsed["dy_um"], coords_o, tile_px_l0, mpp_l0)

            keep_r = (~fail_tf) & (~fail_pen) & (cov_real >= locked_til.TIL_COV_MIN) & np.isfinite(til_real) & np.isfinite(attn_o)
            keep_o = (~fail_tf) & (~fail_pen) & (cov_rot >= locked_til.TIL_COV_MIN) & np.isfinite(til_rot) & np.isfinite(attn_o)

            rho_real_pl = locked_til.safe_spearman(attn_o[keep_r], til_real[keep_r])
            rho_real_pa = locked_til.partial_spearman(attn_o[keep_r], til_real[keep_r], tf_o[keep_r])
            rho_rot_pl = locked_til.safe_spearman(attn_o[keep_o], til_rot[keep_o])
            rho_rot_pa = locked_til.partial_spearman(attn_o[keep_o], til_rot[keep_o], tf_o[keep_o])

            pref = seg_type.lower()
            row_out[f"{pref}_abmil_real_plain"] = round(rho_real_pl, 6) if np.isfinite(rho_real_pl) else np.nan
            row_out[f"{pref}_abmil_real_partial"] = round(rho_real_pa, 6) if np.isfinite(rho_real_pa) else np.nan
            row_out[f"{pref}_abmil_rot180_plain"] = round(rho_rot_pl, 6) if np.isfinite(rho_rot_pl) else np.nan
            row_out[f"{pref}_abmil_rot180_partial"] = round(rho_rot_pa, 6) if np.isfinite(rho_rot_pa) else np.nan
            row_out[f"{pref}_abmil_diff_real_minus_rot180_plain"] = (
                round(rho_real_pl - rho_rot_pl, 6) if (np.isfinite(rho_real_pl) and np.isfinite(rho_rot_pl)) else np.nan
            )
            row_out[f"{pref}_abmil_diff_real_minus_rot180_partial"] = (
                round(rho_real_pa - rho_rot_pa, 6) if (np.isfinite(rho_real_pa) and np.isfinite(rho_rot_pa)) else np.nan
            )

            if seg_type == "FRACTIONAL" and np.isfinite(rho_real_pl):
                locked_val = float(locked_frac.loc[pid, "abmil_rho_plain"])
                delta = abs(rho_real_pl - locked_val)
                abs_deltas.append((pid, delta))
                if delta > 1e-3:
                    raise RuntimeError(f"Parity mismatch (> 1e-3) vs locked ABMIL rho on {pid}: {rho_real_pl} vs {locked_val} (|delta|={delta:.6e})")
        per_slide_rows.append(row_out)

    max_pid, max_delta_rho = max(abs_deltas, key=lambda x: x[1])
    n_gt_1e4 = sum(1 for _, d in abs_deltas if d > 1e-4)
    n_gt_1e3 = sum(1 for _, d in abs_deltas if d > 1e-3)
    print(
        f"[Part 2 ABMIL Rank Parity vs Locked CSV] n={len(abs_deltas)}, max |delta rho|={max_delta_rho:.6e} ({max_pid}), "
        f"n(|delta rho| > 1e-4)={n_gt_1e4}, n(> 1e-3)={n_gt_1e3} | det_mode={det_mode_used}",
        flush=True,
    )

    df_ab = pd.DataFrame(per_slide_rows)
    part2_summary: dict[str, Any] = {
        "label": "POST-HOC — ABMIL 180-DEGREE ROTATION FAIRNESS CHECK (DESCRIPTIVE ONLY, NO SUPERIORITY CLAIM)",
        "abmil_refit_parity": {
            "pearson_r": ab_r,
            "max_abs_diff": ab_mad,
            "deterministic_mode_used": det_mode_used,
            "deterministic_mode_note": det_mode_note,
            "n_evaluable_slides_checked": len(abs_deltas),
            "max_per_slide_abs_delta_rho": float(max_delta_rho),
            "max_delta_rho_slide": max_pid,
            "n_slides_abs_delta_rho_gt_1e4": int(n_gt_1e4),
            "n_slides_abs_delta_rho_gt_1e3": int(n_gt_1e3),
            "approved_tolerance": 1e-3,
        },
    }
    for s_idx, seg_type in enumerate(("FRACTIONAL", "BINARY")):
        pref = seg_type.lower()
        base = MASTER_SEED + 9000 + s_idx * 100
        part2_summary[seg_type] = {
            "real_plain": locked_til.summarize_per_slide_vector(df_ab[f"{pref}_abmil_real_plain"].to_numpy(), seed=base + 1),
            "rot180_plain": locked_til.summarize_per_slide_vector(df_ab[f"{pref}_abmil_rot180_plain"].to_numpy(), seed=base + 2),
            "paired_real_minus_rot180_plain": locked_til.summarize_per_slide_vector(
                df_ab[f"{pref}_abmil_diff_real_minus_rot180_plain"].to_numpy(), seed=base + 3
            ),
            "real_partial": locked_til.summarize_per_slide_vector(df_ab[f"{pref}_abmil_real_partial"].to_numpy(), seed=base + 4),
            "rot180_partial": locked_til.summarize_per_slide_vector(df_ab[f"{pref}_abmil_rot180_partial"].to_numpy(), seed=base + 5),
            "paired_real_minus_rot180_partial": locked_til.summarize_per_slide_vector(
                df_ab[f"{pref}_abmil_diff_real_minus_rot180_partial"].to_numpy(), seed=base + 6
            ),
        }
    return df_ab, part2_summary


def main() -> None:
    t0 = time.perf_counter()
    assert_writable_path(POSTHOC_DIR)
    POSTHOC_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df_frac = pd.read_csv(LOCKED_TIL_DIR / "til_alignment_per_slide_fractional.csv")
    df_bin = pd.read_csv(LOCKED_TIL_DIR / "til_alignment_per_slide_binary.csv")

    cov_df, loso_df, p1_sum = run_part1_site_stain(df_frac, df_bin)
    ab_df, p2_sum = run_part2_abmil_rot180(device)

    cov_df.to_csv(POSTHOC_DIR / "posthoc_slide_covariates_247.csv", index=False)
    loso_df.to_csv(POSTHOC_DIR / "posthoc_loso_table.csv", index=False)
    ab_df.to_csv(POSTHOC_DIR / "posthoc_abmil_rot180_per_slide.csv", index=False)

    out_json = {
        "status": "POST-HOC",
        "disclaimer": "Strictly POST-HOC follow-up to the locked HEATMAP_TIL_PROTOCOL.md run. Zero survival outcomes used. Locked protocol, scripts, and outputs untouched.",
        "seed": MASTER_SEED,
        "part1_site_stain_confounding": p1_sum,
        "part2_abmil_rotation_fairness_descriptive": p2_sum,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (POSTHOC_DIR / "posthoc_site_stain_and_abmil_rot_summary.json").write_text(
        json.dumps(out_json, indent=2), encoding="utf-8"
    )
    print(f"[POST-HOC Parts 1 & 2 DONE] Elapsed {out_json['elapsed_sec']:.1f}s -> {POSTHOC_DIR}", flush=True)


if __name__ == "__main__":
    main()
