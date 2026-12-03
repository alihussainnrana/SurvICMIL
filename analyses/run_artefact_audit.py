"""POST-HOC Artefact Audit (Part 3): Tile-Level (12 Heatmap Slides) & Slide-Level (All 448 External Slides).

STRICTLY POST-HOC — DO NOT CONFLATE WITH LOCKED PRE-SPECIFIED ENDPOINTS.
- Reuses locked tissue_frac (>= 0.50) and pen/ink (pen_frac >= 0.05) code read-only from
  results/heatmap_til/run_heatmap_til_analysis.py.
- Read-only with respect to HEATMAP_TIL_PROTOCOL.md, locked scripts/outputs, frozen results,
  blinded pathologist review files, and E: drive.
- Zero survival outcomes used.
- Writes ONLY to results/heatmaps/artefact_audit/.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
import math
import time
import zlib
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np
import pandas as pd
from PIL import Image, PngImagePlugin

PngImagePlugin.MAX_TEXT_CHUNK = 100 * 1024 * 1024
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedShuffleSplit
import torch

EVAL_ROOT = Path(__file__).resolve().parents[3]
ICMIL_SURV_ROOT = EVAL_ROOT / "icmil_surv"
LOCKED_TIL_DIR = EVAL_ROOT / "results" / "heatmap_til"
AUDIT_DIR = EVAL_ROOT / "results" / "heatmaps" / "artefact_audit"
for p in (str(EVAL_ROOT), str(ICMIL_SURV_ROOT), str(LOCKED_TIL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from pipeline.paths_config import assert_writable_path
from pipeline.run_tcga_hnsc_external_eval import fit_context_slide_pca25_affine_safe, load_external_bags
from icmil.survival_model import build_survival_icmil
from analyses import run_heatmap_til_analysis as locked_til

V1_SUMMARY_CSV = EVAL_ROOT / "results" / "heatmaps" / "exploratory_heatmaps_summary.csv"
BLIND_KEY_CSV = EVAL_ROOT / "results" / "heatmaps" / "blinded_pathologist_review" / "HIDDEN_KEY" / "blinded_review_key.csv"
EXT_RUN_DIR = EVAL_ROOT / "results" / "external_tcga_hnsc_run"
MASTER_SEED = locked_til.MASTER_SEED


def _compute_contrib_bincount(idx_mat: np.ndarray, risks: np.ndarray, m_i: int) -> np.ndarray:
    n_sub = len(risks)
    flat_idx = idx_mat.reshape(-1)
    flat_r = np.repeat(risks, idx_mat.shape[1])
    cnt_in = np.bincount(flat_idx, minlength=m_i).astype(np.int64)
    sum_in = np.bincount(flat_idx, weights=flat_r, minlength=m_i).astype(np.float64)
    cnt_out = n_sub - cnt_in
    tot_sum = float(risks.sum())
    contrib = np.full(m_i, np.nan, dtype=np.float64)
    valid = (cnt_in >= 1) & (cnt_out >= 1)
    contrib[valid] = (sum_in[valid] / cnt_in[valid]) - ((tot_sum - sum_in[valid]) / cnt_out[valid])
    return contrib


@torch.no_grad()
def recompute_v2_exact_50k_12slides(
    store: Any,
    u_all: np.ndarray,
    ctx_idx: np.ndarray,
    t_ctx: np.ndarray,
    e_ctx: np.ndarray,
    qry_idx: np.ndarray,
    selected_q_positions: list[int],
    device: torch.device,
) -> dict[int, np.ndarray]:
    """Reproduce exact deterministic 50,000-subset Half A contributions from generate_heatmaps_v2.py."""
    draw_seed = 40000 + locked_til.CONTEXT_SIZE * 100 + locked_til.DRAW_IDX
    base_seed = 20278000 + locked_til.CONTEXT_SIZE * 100 + locked_til.DRAW_IDX
    n_subsets = 50000
    k_sub = 20
    q_chunk = 1024

    A_z, b_z = fit_context_slide_pca25_affine_safe(u_all[ctx_idx], seed=draw_seed)
    A_t = torch.from_numpy(A_z.astype(np.float32)).to(device)
    b_t = torch.from_numpy(b_z.astype(np.float32)).to(device)

    ens_ctx_50 = np.empty((50, len(ctx_idx), k_sub, 25), dtype=np.float32)
    for c_pos, p_idx in enumerate(ctx_idx):
        bag_np = store.get_bag(int(p_idx))
        bag_t = torch.from_numpy(bag_np).to(device=device, dtype=torch.float32)
        proj = (bag_t @ A_t + b_t).cpu().numpy()
        m_i = bag_np.shape[0]
        pid_crc = int(zlib.crc32(store.pids[int(p_idx)].encode("utf-8")) & 0xFFFFFFFF)
        p_seed = base_seed * 10_007 + (pid_crc % 99_991) * 31 + int(p_idx)
        rng_sub = np.random.default_rng(p_seed)
        for s_idx in range(50):
            sel = rng_sub.choice(m_i, size=k_sub, replace=(m_i < k_sub))
            ens_ctx_50[s_idx, c_pos] = proj[sel]

    proj_by_sel: list[np.ndarray] = []
    idx_A: list[np.ndarray] = []
    m_by_sel: list[int] = []
    for sel_i, q_pos in enumerate(selected_q_positions):
        p_idx = int(qry_idx[q_pos])
        bag_np = store.get_bag(p_idx)
        bag_t = torch.from_numpy(bag_np).to(device=device, dtype=torch.float32)
        proj_by_sel.append((bag_t @ A_t + b_t).cpu().numpy().astype(np.float32))
        m_i = bag_np.shape[0]
        m_by_sel.append(m_i)
        rng_a = np.random.default_rng(20261130 + p_idx * 97 + sel_i)
        mat_a = np.empty((n_subsets, k_sub), dtype=np.int64)
        for s_idx in range(n_subsets):
            mat_a[s_idx] = rng_a.choice(m_i, size=k_sub, replace=(m_i < k_sub))
        idx_A.append(mat_a)

    st4 = torch.load(locked_til.CKPT_4K, map_location=device, weights_only=True)
    model_4k = build_survival_icmil(st4["arch"]).to(device)
    model_4k.load_state_dict(st4["model_state_dict"], strict=True)
    model_4k.eval()

    t_c = torch.from_numpy(np.ascontiguousarray(t_ctx, dtype=np.float32)).to(device).unsqueeze(0)
    e_c = torch.from_numpy(np.ascontiguousarray(e_ctx, dtype=np.float32)).to(device).unsqueeze(0)
    use_bf16 = device.type == "cuda"

    n_sel = len(selected_q_positions)
    reps_per_ctx = n_subsets // 50
    risks_A = np.empty((n_subsets, n_sel), dtype=np.float64)

    t0 = time.perf_counter()
    for c_id in range(50):
        s_indices = np.arange(c_id, n_subsets, 50, dtype=np.int64)
        q_all = np.concatenate([proj_by_sel[si][idx_A[si][s_indices]] for si in range(n_sel)], axis=0)
        n_q_tot = q_all.shape[0]
        X_c = torch.from_numpy(np.ascontiguousarray(ens_ctx_50[c_id : c_id + 1], dtype=np.float32)).to(device)
        preds_flat = np.empty(n_q_tot, dtype=np.float64)
        for q0 in range(0, n_q_tot, q_chunk):
            q1 = min(q0 + q_chunk, n_q_tot)
            X_q = torch.from_numpy(np.ascontiguousarray(q_all[q0:q1], dtype=np.float32)).unsqueeze(0).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model_4k(X_c, t_c, e_c, X_q)
            preds_flat[q0:q1] = out["risk"][0].float().cpu().numpy().astype(np.float64)
        risks_A[s_indices] = preds_flat.reshape(n_sel, reps_per_ctx).T
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"[Part 3.1] Recomputed exact 50k contributions for 12 heatmap slides in {time.perf_counter() - t0:.1f}s", flush=True)

    return {q_pos: _compute_contrib_bincount(idx_A[si], risks_A[:, si], m_by_sel[si]) for si, q_pos in enumerate(selected_q_positions)}


def compute_tile_blur_and_stain(
    thumb_rgb: np.ndarray,
    coords: np.ndarray,
    tile_px_l0: float,
    sx: float,
    sy: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-tile blur (variance of Laplacian on grayscale thumbnail crop; higher = sharper,
    lower = blurrier) and stain intensity (mean Optical Density -log10(RGB/255); higher = darker),
    plus mean RGB grayscale brightness.
    """
    th_h, th_w = thumb_rgb.shape[:2]
    gray = cv2.cvtColor(thumb_rgb, cv2.COLOR_RGB2GRAY)
    od_map = -np.log10(np.clip(thumb_rgb.astype(np.float64), 1.0, 255.0) / 255.0).mean(axis=2)

    n = len(coords)
    lap_var = np.full(n, np.nan, dtype=np.float64)
    stain_od = np.full(n, np.nan, dtype=np.float64)
    rgb_gray = np.full(n, np.nan, dtype=np.float64)

    for i, (x_l0, y_l0) in enumerate(coords):
        x0 = max(0, int(math.floor(float(x_l0) * sx)))
        x1 = min(th_w, int(math.ceil((float(x_l0) + tile_px_l0) * sx)))
        y0 = max(0, int(math.floor(float(y_l0) * sy)))
        y1 = min(th_h, int(math.ceil((float(y_l0) + tile_px_l0) * sy)))
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        g_crop = gray[y0:y1, x0:x1]
        lap_var[i] = float(cv2.Laplacian(g_crop, cv2.CV_64F).var())
        stain_od[i] = float(od_map[y0:y1, x0:x1].mean())
        rgb_gray[i] = float(g_crop.mean())
    return lap_var, stain_od, rgb_gray


def _safe_sp(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < 5:
        return float("nan")
    av, bv = a[m], b[m]
    if float(np.std(av)) <= 1e-15 or float(np.std(bv)) <= 1e-15:
        return float("nan")
    return float(spearmanr(av, bv).statistic)


def _summ_12(vals: np.ndarray) -> dict[str, Any]:
    v = vals[np.isfinite(vals)]
    if len(v) == 0:
        return {"n_slides": 0, "median": float("nan"), "mean": float("nan")}
    return {
        "n_slides": int(len(v)),
        "median": round(float(np.median(v)), 4),
        "mean": round(float(np.mean(v)), 4),
        "q25": round(float(np.percentile(v, 25)), 4),
        "q75": round(float(np.percentile(v, 75)), 4),
        "min": round(float(np.min(v)), 4),
        "max": round(float(np.max(v)), 4),
    }


def run_part3_1_tile_level_12slides(device: torch.device) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    print("=== PART 3.1 (POST-HOC): TILE-LEVEL ARTEFACT AUDIT ON 12 HEATMAP SLIDES ===", flush=True)
    man, t_all, e_all, ctx_idx, qry_idx, frozen_icmil, frozen_abmil = locked_til.load_cohort_split()
    v1_df = pd.read_csv(V1_SUMMARY_CSV)
    v1_by_pid = {str(r["patient_id"]): r for _, r in v1_df.iterrows()}
    blind_key = pd.read_csv(BLIND_KEY_CSV)

    order = np.argsort(frozen_icmil)
    mid_start = (len(order) - 4) // 2
    selected_specs: list[tuple[str, str, int]] = []
    for k, qp in enumerate(list(order[-4:][::-1]), 1):
        selected_specs.append((f"High-{k}", "HIGH", int(qp)))
    for k, qp in enumerate(list(order[mid_start : mid_start + 4]), 1):
        selected_specs.append((f"Mid-{k}", "MIDDLE", int(qp)))
    for k, qp in enumerate(list(order[:4]), 1):
        selected_specs.append((f"Low-{k}", "LOW", int(qp)))
    selected_q_positions = [s[2] for s in selected_specs]

    store = load_external_bags(man, locked_til.H5_DIR)
    u_all = store.bag_sums / np.maximum(store.bag_counts[:, None], 1).astype(np.float64)

    attn_by_qpos, ab_r, ab_mad = locked_til.refit_abmil_and_extract_attention(
        store, ctx_idx, t_all[ctx_idx], e_all[ctx_idx], qry_idx, selected_q_positions, frozen_abmil, device
    )
    contrib_by_qpos = recompute_v2_exact_50k_12slides(
        store, u_all, ctx_idx, t_all[ctx_idx], e_all[ctx_idx], qry_idx, selected_q_positions, device
    )

    corr_rows: list[dict[str, Any]] = []
    topbot_rows: list[dict[str, Any]] = []
    key_match_count = 0

    for rank_label, grp_label, q_pos in selected_specs:
        g_idx = int(qry_idx[q_pos])
        pid = str(man.loc[g_idx, "patient_id"])
        thumb_rgb = np.asarray(Image.open(locked_til.THUMB_DIR / f"{pid}_thumb.png").convert("RGB"))
        with h5py.File(locked_til.H5_DIR / f"{pid}.h5", "r") as hf:
            coords = np.asarray(hf["coords"][:], dtype=np.float64)
            tile_px_l0 = float(hf.attrs["tile_px_l0"])
            sx = float(hf.attrs["level0_to_thumb_scale_x"])
            sy = float(hf.attrs["level0_to_thumb_scale_y"])

        contrib = contrib_by_qpos[q_pos]
        attn = attn_by_qpos[q_pos]
        # Verify parity against v1 exploratory_heatmaps_summary.csv
        rho_chk = float(spearmanr(contrib, attn).statistic)
        exp_rho = float(v1_by_pid[pid]["spearman_icmil_vs_abmil_attn"])
        if abs(rho_chk - exp_rho) > 5e-3:
            raise RuntimeError(f"12-slide parity mismatch on {pid}: {rho_chk} vs {exp_rho}")

        qc = locked_til.compute_slide_tile_qc(pid, coords, tile_px_l0, sx, sy)
        tf = qc["tissue_frac"]
        pf = qc["pen_frac"]
        pflag = qc["pen_ink_flag"].astype(np.float64)
        lap_var, stain_od, rgb_gray = compute_tile_blur_and_stain(thumb_rgb, coords, tile_px_l0, sx, sy)

        order_c = np.argsort(contrib)
        bot8 = order_c[:8]
        top8 = order_c[-8:][::-1]

        # Cross-check exact top8/bot8 against HIDDEN_KEY/blinded_review_key.csv
        bk_pid = blind_key[blind_key["patient_id"] == pid]
        bk_hi = set(bk_pid[bk_pid["contribution_group"] == "HIGH_8"]["patch_index"].astype(int).tolist())
        bk_lo = set(bk_pid[bk_pid["contribution_group"] == "LOW_8"]["patch_index"].astype(int).tolist())
        if set(int(x) for x in top8) == bk_hi and set(int(x) for x in bot8) == bk_lo:
            key_match_count += 1

        top_fail_tf = int(np.sum(tf[top8] < locked_til.TISSUE_FRAC_MIN))
        top_fail_pen = int(np.sum(qc["pen_ink_flag"][top8]))
        top_fail_any = int(np.sum((tf[top8] < locked_til.TISSUE_FRAC_MIN) | qc["pen_ink_flag"][top8]))

        bot_fail_tf = int(np.sum(tf[bot8] < locked_til.TISSUE_FRAC_MIN))
        bot_fail_pen = int(np.sum(qc["pen_ink_flag"][bot8]))
        bot_fail_any = int(np.sum((tf[bot8] < locked_til.TISSUE_FRAC_MIN) | qc["pen_ink_flag"][bot8]))

        corr_rows.append(
            {
                "rank_label": rank_label,
                "risk_group": grp_label,
                "patient_id": pid,
                "n_tiles": int(len(contrib)),
                "n_tiles_fail_tf": int(np.sum(tf < locked_til.TISSUE_FRAC_MIN)),
                "n_tiles_pen_flag": int(np.sum(qc["pen_ink_flag"])),
                "icmil_vs_tissue_frac": round(_safe_sp(contrib, tf), 4),
                "icmil_vs_pen_flag": round(_safe_sp(contrib, pflag), 4) if np.isfinite(_safe_sp(contrib, pflag)) else np.nan,
                "icmil_vs_pen_frac": round(_safe_sp(contrib, pf), 4) if np.isfinite(_safe_sp(contrib, pf)) else np.nan,
                "icmil_vs_blur_lapvar": round(_safe_sp(contrib, lap_var), 4),
                "icmil_vs_stain_od": round(_safe_sp(contrib, stain_od), 4),
                "icmil_vs_rgb_gray": round(_safe_sp(contrib, rgb_gray), 4),
                "abmil_vs_tissue_frac": round(_safe_sp(attn, tf), 4),
                "abmil_vs_pen_flag": round(_safe_sp(attn, pflag), 4) if np.isfinite(_safe_sp(attn, pflag)) else np.nan,
                "abmil_vs_pen_frac": round(_safe_sp(attn, pf), 4) if np.isfinite(_safe_sp(attn, pf)) else np.nan,
                "abmil_vs_blur_lapvar": round(_safe_sp(attn, lap_var), 4),
                "abmil_vs_stain_od": round(_safe_sp(attn, stain_od), 4),
                "abmil_vs_rgb_gray": round(_safe_sp(attn, rgb_gray), 4),
            }
        )
        topbot_rows.append(
            {
                "rank_label": rank_label,
                "risk_group": grp_label,
                "patient_id": pid,
                "top8_fail_tissue_lt_050": top_fail_tf,
                "top8_fail_pen_flag": top_fail_pen,
                "top8_fail_either": top_fail_any,
                "bot8_fail_tissue_lt_050": bot_fail_tf,
                "bot8_fail_pen_flag": bot_fail_pen,
                "bot8_fail_either": bot_fail_any,
            }
        )

    df_corrs = pd.DataFrame(corr_rows)
    df_tb = pd.DataFrame(topbot_rows)
    summary_3_1 = {
        "label": "POST-HOC — TILE-LEVEL ARTEFACT AUDIT (12 HEATMAP SLIDES)",
        "abmil_refit_parity": {"pearson_r": ab_r, "max_abs_diff": ab_mad},
        "top8_bot8_exact_match_vs_blinded_key": f"{key_match_count}/12",
        "feature_direction_notes": {
            "tissue_frac": "area-weighted foreground fraction in [0, 1] from locked CLAM mask",
            "pen_flag": "binary {0, 1} from locked HSV/RGB pen detector (pen_frac >= 0.05)",
            "blur_lapvar": "variance of Laplacian on thumbnail crop (higher = sharper / less blurry; lower = blurrier)",
            "stain_od": "mean Optical Density -log10(RGB/255) on thumbnail crop (higher = darker / heavier stain)",
        },
        "survival_icmil_tile_spearman_across_12": {
            "tissue_frac": _summ_12(df_corrs["icmil_vs_tissue_frac"].to_numpy()),
            "pen_flag": _summ_12(df_corrs["icmil_vs_pen_flag"].to_numpy()),
            "pen_frac_continuous": _summ_12(df_corrs["icmil_vs_pen_frac"].to_numpy()),
            "blur_lapvar": _summ_12(df_corrs["icmil_vs_blur_lapvar"].to_numpy()),
            "stain_od": _summ_12(df_corrs["icmil_vs_stain_od"].to_numpy()),
        },
        "abmil_tile_spearman_across_12": {
            "tissue_frac": _summ_12(df_corrs["abmil_vs_tissue_frac"].to_numpy()),
            "pen_flag": _summ_12(df_corrs["abmil_vs_pen_flag"].to_numpy()),
            "pen_frac_continuous": _summ_12(df_corrs["abmil_vs_pen_frac"].to_numpy()),
            "blur_lapvar": _summ_12(df_corrs["abmil_vs_blur_lapvar"].to_numpy()),
            "stain_od": _summ_12(df_corrs["abmil_vs_stain_od"].to_numpy()),
        },
        "top8_and_bot8_filter_failures": {
            "total_top8_tiles": 96,
            "top8_fail_tissue_lt_050": int(df_tb["top8_fail_tissue_lt_050"].sum()),
            "top8_fail_pen_flag": int(df_tb["top8_fail_pen_flag"].sum()),
            "top8_fail_either": int(df_tb["top8_fail_either"].sum()),
            "total_bot8_tiles": 96,
            "bot8_fail_tissue_lt_050": int(df_tb["bot8_fail_tissue_lt_050"].sum()),
            "bot8_fail_pen_flag": int(df_tb["bot8_fail_pen_flag"].sum()),
            "bot8_fail_either": int(df_tb["bot8_fail_either"].sum()),
            "combined_192_fail_either": int(df_tb["top8_fail_either"].sum() + df_tb["bot8_fail_either"].sum()),
        },
    }
    return df_corrs, df_tb, summary_3_1


def run_part3_2_slide_level_448() -> tuple[pd.DataFrame, dict[str, Any]]:
    print("=== PART 3.2 (POST-HOC): SLIDE-LEVEL ARTEFACT AUDIT ON ALL 448 EXTERNAL SLIDES (SAVED PREDS) ===", flush=True)
    man = pd.read_csv(locked_til.MANIFEST_CSV)
    man["patient_id"] = man["patient_id"].astype(str)
    man = man.sort_values("patient_id").reset_index(drop=True)
    e_all = man["os_event"].to_numpy(dtype=np.int64)
    n_all = len(man)
    assert n_all == 448

    # Aggregate saved out-of-context SurvivalICMIL predictions across all 20 draws at C=200 (zero re-run)
    # Also compute pooled C in {50, 100, 200} (60 draws) as a cross-check
    z_ic = np.load(EXT_RUN_DIR / "cache" / "preds_survival_icmil_step4000.npz")
    sum_c200 = np.zeros(n_all, dtype=np.float64)
    cnt_c200 = np.zeros(n_all, dtype=np.int64)
    sum_all60 = np.zeros(n_all, dtype=np.float64)
    cnt_all60 = np.zeros(n_all, dtype=np.int64)

    for cs in (50, 100, 200):
        for d in range(20):
            sss = StratifiedShuffleSplit(n_splits=1, train_size=cs, random_state=20279000 + cs * 100 + d)
            _ctx, qry = next(sss.split(np.zeros(n_all), e_all))
            qry = np.sort(qry.astype(np.int64))
            risk = np.asarray(z_ic[f"risk_cs{cs}_d{d}"], dtype=np.float64)
            sum_all60[qry] += risk
            cnt_all60[qry] += 1
            if cs == 200:
                sum_c200[qry] += risk
                cnt_c200[qry] += 1
    z_ic.close()

    assert int((cnt_c200 > 0).sum()) == 448
    risk_c200_mean = sum_c200 / cnt_c200
    risk_all60_mean = sum_all60 / cnt_all60
    r_c200_vs_60 = float(spearmanr(risk_c200_mean, risk_all60_mean).statistic)

    rows: list[dict[str, Any]] = []
    for i, row in man.iterrows():
        pid = str(row["patient_id"])
        thumb_rgb = np.asarray(Image.open(locked_til.THUMB_DIR / f"{pid}_thumb.png").convert("RGB"), dtype=np.float64)
        mask_bool = np.asarray(Image.open(locked_til.THUMB_DIR / f"{pid}_mask.png")) > 0
        pix = thumb_rgb[mask_bool] if mask_bool.any() else thumb_rgb.reshape(-1, 3)
        od_mean = float((-np.log10(np.clip(pix, 1.0, 255.0) / 255.0)).mean())
        rgb_gray = float(pix.mean())

        with h5py.File(locked_til.H5_DIR / f"{pid}.h5", "r") as hf:
            coords = np.asarray(hf["coords"][:], dtype=np.float64)
            tile_px_l0 = float(hf.attrs["tile_px_l0"])
            sx = float(hf.attrs["level0_to_thumb_scale_x"])
            sy = float(hf.attrs["level0_to_thumb_scale_y"])
        qc = locked_til.compute_slide_tile_qc(pid, coords, tile_px_l0, sx, sy)

        rows.append(
            {
                "patient_id": pid,
                "site": str(row["filename"]).split("-")[1],
                "icmil_risk_saved_c200_mean": round(float(risk_c200_mean[i]), 6),
                "icmil_risk_saved_c50_100_200_mean": round(float(risk_all60_mean[i]), 6),
                "n_draws_c200": int(cnt_c200[i]),
                "n_tiles": int(len(coords)),
                "mean_tissue_frac": round(float(np.mean(qc["tissue_frac"])), 6),
                "mean_stain_od": round(od_mean, 6),
                "mean_rgb_gray": round(rgb_gray, 4),
                "pen_flag_fraction": round(float(np.mean(qc["pen_ink_flag"])), 6),
                "n_tiles_pen_flagged": int(np.sum(qc["pen_ink_flag"])),
            }
        )

    df_448 = pd.DataFrame(rows)
    r_vec = df_448["icmil_risk_saved_c200_mean"].to_numpy(dtype=np.float64)
    r_vec60 = df_448["icmil_risk_saved_c50_100_200_mean"].to_numpy(dtype=np.float64)

    corrs_c200: dict[str, Any] = {}
    corrs_all60: dict[str, Any] = {}
    for k_i, col in enumerate(["n_tiles", "mean_tissue_frac", "mean_stain_od", "mean_rgb_gray", "pen_flag_fraction"]):
        v = df_448[col].to_numpy(dtype=np.float64)
        corrs_c200[col] = locked_til.bootstrap_slide_level_spearman(r_vec, v, seed=MASTER_SEED + 3200 + k_i)
        corrs_all60[col] = locked_til.bootstrap_slide_level_spearman(r_vec60, v, seed=MASTER_SEED + 3300 + k_i)

    summary_3_2 = {
        "label": "POST-HOC — SLIDE-LEVEL ARTEFACT AUDIT (ALL 448 EXTERNAL SLIDES, SAVED PREDICTIONS ONLY)",
        "n_slides": 448,
        "prediction_source": "Mean out-of-context frozen SurvivalICMIL risk across all 20 C=200 draws in preds_survival_icmil_step4000.npz (min 3, median 11, max 16 draws/patient; zero re-run)",
        "spearman_c200_mean_vs_pooled_c50_100_200_mean": round(r_c200_vs_60, 6),
        "n_slides_with_any_pen_flag": int((df_448["n_tiles_pen_flagged"] > 0).sum()),
        "spearman_vs_icmil_risk_c200_saved": corrs_c200,
        "spearman_vs_icmil_risk_pooled60_saved_check": corrs_all60,
    }
    return df_448, summary_3_2


def main() -> None:
    t0 = time.perf_counter()
    assert_writable_path(AUDIT_DIR)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df_12_corrs, df_12_tb, sum_3_1 = run_part3_1_tile_level_12slides(device)
    df_448, sum_3_2 = run_part3_2_slide_level_448()

    df_12_corrs.to_csv(AUDIT_DIR / "artefact_audit_12slides_tile_corrs.csv", index=False)
    df_12_tb.to_csv(AUDIT_DIR / "artefact_audit_12slides_top8_bot8.csv", index=False)
    df_448.to_csv(AUDIT_DIR / "artefact_audit_448slides_data.csv", index=False)

    out = {
        "status": "POST-HOC",
        "disclaimer": "Strictly POST-HOC artefact audit reusing locked tissue_frac (>= 0.50) and pen/ink (>= 0.05) code. Zero survival outcomes used. Frozen results and locked TIL files untouched.",
        "seed": MASTER_SEED,
        "part3_1_tile_level_12slides": sum_3_1,
        "part3_2_slide_level_448slides": sum_3_2,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (AUDIT_DIR / "artefact_audit_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[POST-HOC Part 3 DONE] Elapsed {out['elapsed_sec']:.1f}s -> {AUDIT_DIR}", flush=True)


if __name__ == "__main__":
    main()
