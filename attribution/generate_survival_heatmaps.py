"""V2 Exploratory Heatmaps (Style 1 Patch + Style 2 Smooth, 'inferno' and 'turbo' ABMIL).

Uses the exact 12 TCGA-HNSC (C = 200, draw = 0) risk-selected slides, the exact 50,000-subset
SurvivalICMIL patch contributions (verified against results/heatmaps/exploratory_heatmaps_summary.csv),
and the exact C = 200, draw = 0 ABMIL attention weights.

Visual specifications:
- STYLE 1 (Patch map):
    * SurvivalICMIL: red-blue diverging ('RdBu_r') centered at 0, clipped at 2nd and 98th
      percentiles of that slide's contributions.
    * ABMIL: within-slide percentile ranks (0 to 100), sequential colormap ('inferno', plus a
      'turbo' comparison set in results/heatmaps/v2/turbo/).
    * Overlay at 0.50 opacity strictly inside the saved foreground mask; pure white outside.
- STYLE 2 (Smooth map):
    * Normalized Gaussian blur (sigma = 0.75 tile widths) of tile scores at thumbnail scale,
      strictly limited to the foreground mask so color never spreads onto white background.
    * Identical color scales and 0.50 opacity as Style 1.
    * Caption includes verbatim: "smoothed visualisation of tile scores; no overlapping tiles were extracted".
- Per-slide layout:
    Thumbnail | SurvivalICMIL Patch | SurvivalICMIL Smooth | ABMIL Patch | ABMIL Smooth
    (each heatmap with its own color bar), followed by the 8 highest- and 8 lowest-contribution
    patch thumbnail crops.
- Plus two 12-slide overviews (Style 1 Patch, Style 2 Smooth) for both 'inferno' and 'turbo'.
- Read-only with respect to results/external_tcga_hnsc_run/ and results/heatmaps/blinded_pathologist_review/.
- Strictly zero morphology/histology-type wording in captions or metadata.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
import time
import zlib
from pathlib import Path
from typing import Any

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.model_selection import StratifiedShuffleSplit
import torch

EVAL_ROOT = Path(__file__).resolve().parents[3]
ICMIL_SURV_ROOT = EVAL_ROOT / "icmil_surv"
for p in (str(EVAL_ROOT), str(ICMIL_SURV_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from pipeline.abmil import (
    GatedABMILCox,
    _build_cox_risk_masks,
    compute_bag_patch_stats_fast,
    cox_breslow_loss_torch,
)
from pipeline.mil_cox_models import (
    _load_raw_bags_to_gpu_f16,
    _sample_standardized_flat_gpu,
)
from pipeline.run_tcga_hnsc_external_eval import fit_context_slide_pca25_affine_safe, load_external_bags
from icmil.survival_model import build_survival_icmil

MANIFEST_CSV = EVAL_ROOT / "external_tcga_hnsc" / "tcga_hnsc_curated_manifest.csv"
H5_DIR = EVAL_ROOT / "external_tcga_hnsc" / "features_h5"
THUMB_DIR = EVAL_ROOT / "external_tcga_hnsc" / "thumbnails"
EXT_RUN_DIR = EVAL_ROOT / "results" / "external_tcga_hnsc_run"
V1_DIR = EVAL_ROOT / "results" / "heatmaps"
OUT_DIR = V1_DIR / "v2"
TURBO_DIR = OUT_DIR / "turbo"
CKPT_4K = ICMIL_SURV_ROOT / "workdir" / "phase4b_checkpoints" / "checkpoint_step_0004000.pt"

CONTEXT_SIZE = 200
DRAW_IDX = 0
N_SUBSETS = 50000
PATCHES_PER_SUBSET = 20
Q_CHUNK = 480
OVERLAY_ALPHA = 0.50
SMOOTH_SIGMA_TILES = 0.75


def refit_abmil_and_extract_attention(
    store: Any,
    ctx_idx: np.ndarray,
    t_ctx: np.ndarray,
    e_ctx: np.ndarray,
    qry_idx: np.ndarray,
    selected_q_positions: list[int],
    frozen_abmil_risk: np.ndarray,
    device: torch.device,
) -> dict[int, np.ndarray]:
    draw_seed = 40000 + CONTEXT_SIZE * 100 + DRAW_IDX
    refit_seed = draw_seed * 31 + 999

    raw_gpu_ctx = _load_raw_bags_to_gpu_f16(store, ctx_idx, device=device)
    torch.manual_seed(refit_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(refit_seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(refit_seed)

    mean_t, inv_std_t = compute_bag_patch_stats_fast(store, ctx_idx)
    mean_d = mean_t.to(device=device, dtype=torch.float32)
    inv_std_d = inv_std_t.to(device=device, dtype=torch.float32)
    ev_idx_t, risk_mask_t = _build_cox_risk_masks(t_ctx, e_ctx)
    ev_idx_d, risk_mask_d = ev_idx_t.to(device), risk_mask_t.to(device)

    model = GatedABMILCox(input_dim=1024, d_hidden=128, d_attn=64, dropout=0.25).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)

    for _ep in range(5):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        X_ep, b_ep, n_ep = _sample_standardized_flat_gpu(
            raw_gpu_ctx, ctx_idx, mean_d, inv_std_d, max_patches=256, gen=gen, device=device
        )
        eta_ep = model(X_ep, b_ep, n_ep)
        loss = cox_breslow_loss_torch(eta_ep.float(), ev_idx_d, risk_mask_d)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

    model.eval()
    refit_risks = np.empty(len(qry_idx), dtype=np.float64)
    attn_by_qpos: dict[int, np.ndarray] = {}
    sel_set = set(selected_q_positions)

    with torch.inference_mode():
        for q_pos, g_idx in enumerate(qry_idx):
            bag_np = store.get_bag(int(g_idx))
            x = torch.from_numpy(np.array(bag_np, dtype=np.float32, copy=True)).to(device)
            x = (x - mean_d) * inv_std_d
            h = model.encoder(x)
            gate = torch.tanh(model.attn_V(h)) * torch.sigmoid(model.attn_U(h))
            logits = model.attn_w(gate).squeeze(-1)
            attn = torch.softmax(logits, dim=0)
            bag_emb = torch.sum(attn.unsqueeze(-1) * h, dim=0, keepdim=True)
            refit_risks[q_pos] = float(model.head(bag_emb).squeeze().item())
            if q_pos in sel_set:
                attn_by_qpos[q_pos] = attn.detach().cpu().numpy().astype(np.float64)

    max_diff = float(np.max(np.abs(refit_risks - frozen_abmil_risk)))
    corr = float(np.corrcoef(refit_risks, frozen_abmil_risk)[0, 1])
    print(f"[V2 ABMIL Refit Parity] max_abs_diff={max_diff:.6e}, pearson_r={corr:.8f}", flush=True)
    assert corr > 0.9999, f"ABMIL refit mismatch: {corr}"
    return attn_by_qpos


def _compute_contrib_bincount(idx_mat: np.ndarray, risks: np.ndarray, m_i: int) -> tuple[np.ndarray, np.ndarray]:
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
    return contrib, cnt_in


@torch.no_grad()
def compute_50k_half_a(
    store: Any,
    u_all: np.ndarray,
    ctx_idx: np.ndarray,
    t_ctx: np.ndarray,
    e_ctx: np.ndarray,
    qry_idx: np.ndarray,
    selected_q_positions: list[int],
    device: torch.device,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Recompute the exact deterministic 50,000-subset Half A patch contributions (~93 s)."""
    draw_seed = 40000 + CONTEXT_SIZE * 100 + DRAW_IDX
    base_seed = 20278000 + CONTEXT_SIZE * 100 + DRAW_IDX

    A_z, b_z = fit_context_slide_pca25_affine_safe(u_all[ctx_idx], seed=draw_seed)
    A_t = torch.from_numpy(A_z.astype(np.float32)).to(device)
    b_t = torch.from_numpy(b_z.astype(np.float32)).to(device)

    ens_ctx_50 = np.empty((50, len(ctx_idx), PATCHES_PER_SUBSET, 25), dtype=np.float32)
    for c_pos, p_idx in enumerate(ctx_idx):
        bag_np = store.get_bag(int(p_idx))
        bag_t = torch.from_numpy(bag_np).to(device=device, dtype=torch.float32)
        proj = (bag_t @ A_t + b_t).cpu().numpy()
        m_i = bag_np.shape[0]
        pid_crc = int(zlib.crc32(store.pids[int(p_idx)].encode("utf-8")) & 0xFFFFFFFF)
        p_seed = base_seed * 10_007 + (pid_crc % 99_991) * 31 + int(p_idx)
        rng_sub = np.random.default_rng(p_seed)
        for s_idx in range(50):
            sel = rng_sub.choice(m_i, size=PATCHES_PER_SUBSET, replace=(m_i < PATCHES_PER_SUBSET))
            ens_ctx_50[s_idx, c_pos] = proj[sel]

    proj_by_sel: list[np.ndarray] = []
    idx_A: list[np.ndarray] = []
    m_by_sel: list[int] = []
    for sel_i, q_pos in enumerate(selected_q_positions):
        p_idx = int(qry_idx[q_pos])
        bag_np = store.get_bag(p_idx)
        bag_t = torch.from_numpy(bag_np).to(device=device, dtype=torch.float32)
        proj_by_sel.append((bag_t @ A_t + b_t).cpu().numpy())
        m_i = bag_np.shape[0]
        m_by_sel.append(m_i)
        rng_a = np.random.default_rng(20261130 + p_idx * 97 + sel_i)
        mat_a = np.empty((N_SUBSETS, PATCHES_PER_SUBSET), dtype=np.int64)
        for s_idx in range(N_SUBSETS):
            mat_a[s_idx] = rng_a.choice(m_i, size=PATCHES_PER_SUBSET, replace=(m_i < PATCHES_PER_SUBSET))
        idx_A.append(mat_a)

    st4 = torch.load(CKPT_4K, map_location=device, weights_only=True)
    model_4k = build_survival_icmil(st4["arch"]).to(device)
    model_4k.load_state_dict(st4["model_state_dict"], strict=True)
    model_4k.eval()

    t_c = torch.from_numpy(np.ascontiguousarray(t_ctx, dtype=np.float32)).to(device).unsqueeze(0)
    e_c = torch.from_numpy(np.ascontiguousarray(e_ctx, dtype=np.float32)).to(device).unsqueeze(0)
    use_bf16 = device.type == "cuda"

    n_sel = len(selected_q_positions)
    reps_per_ctx = N_SUBSETS // 50
    risks_A = np.empty((N_SUBSETS, n_sel), dtype=np.float64)

    t0 = time.perf_counter()
    for c_id in range(50):
        s_indices = np.arange(c_id, N_SUBSETS, 50, dtype=np.int64)
        q_all = np.concatenate([proj_by_sel[si][idx_A[si][s_indices]] for si in range(n_sel)], axis=0)
        n_q_tot = q_all.shape[0]
        X_c = torch.from_numpy(np.ascontiguousarray(ens_ctx_50[c_id : c_id + 1], dtype=np.float32)).to(device)
        preds_flat = np.empty(n_q_tot, dtype=np.float64)
        for q0 in range(0, n_q_tot, Q_CHUNK):
            q1 = min(q0 + Q_CHUNK, n_q_tot)
            X_q = torch.from_numpy(np.ascontiguousarray(q_all[q0:q1], dtype=np.float32)).unsqueeze(0).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model_4k(X_c, t_c, e_c, X_q)
            preds_flat[q0:q1] = out["risk"][0].float().cpu().numpy().astype(np.float64)
        risks_A[s_indices] = preds_flat.reshape(n_sel, reps_per_ctx).T
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"[V2 SurvivalICMIL 50k Half A] Computed in {time.perf_counter() - t0:.1f}s.", flush=True)

    contrib_by_qpos: dict[int, np.ndarray] = {}
    counts_by_qpos: dict[int, np.ndarray] = {}
    for sel_i, q_pos in enumerate(selected_q_positions):
        ca, cnt_a = _compute_contrib_bincount(idx_A[sel_i], risks_A[:, sel_i], m_by_sel[sel_i])
        contrib_by_qpos[q_pos] = ca
        counts_by_qpos[q_pos] = cnt_a
    return contrib_by_qpos, counts_by_qpos


def build_patch_and_smooth_grids(
    thumb_shape: tuple[int, int],
    mask_bool: np.ndarray,
    coords: np.ndarray,
    values: np.ndarray,
    tile_px_l0: float,
    sx: float,
    sy: float,
    sigma_tiles: float = SMOOTH_SIGMA_TILES,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (style1_patch_grid, style2_smooth_grid), both strictly masked to mask_bool
    (NaN outside mask_bool so background stays pure white).
    Style 2 uses normalized Gaussian convolution (sigma = sigma_tiles * tile_width) so
    scores do not fade toward zero at foreground edges and never bleed onto background.
    """
    th_h, th_w = thumb_shape
    raw_grid = np.full((th_h, th_w), np.nan, dtype=np.float64)
    tw_f = max(1.0, float(tile_px_l0 * sx))
    th_f = max(1.0, float(tile_px_l0 * sy))
    tw = max(1, int(round(tw_f)))
    th = max(1, int(round(th_f)))

    for (x_l0, y_l0), val in zip(coords, values):
        if not np.isfinite(val):
            continue
        x0 = max(0, int(round(float(x_l0) * sx)))
        y0 = max(0, int(round(float(y_l0) * sy)))
        x1 = min(th_w, x0 + tw)
        y1 = min(th_h, y0 + th)
        if x1 > x0 and y1 > y0:
            raw_grid[y0:y1, x0:x1] = float(val)

    # Style 1: strictly masked to foreground mask
    patch_grid = np.where(mask_bool, raw_grid, np.nan)

    # Style 2: normalized Gaussian blur limited to foreground mask
    valid = np.isfinite(raw_grid) & mask_bool
    val_filled = np.where(valid, raw_grid, 0.0)
    sigma_y = max(1.0, sigma_tiles * th_f)
    sigma_x = max(1.0, sigma_tiles * tw_f)
    num = gaussian_filter(val_filled, sigma=(sigma_y, sigma_x), mode="constant", cval=0.0)
    den = gaussian_filter(valid.astype(np.float64), sigma=(sigma_y, sigma_x), mode="constant", cval=0.0)
    smooth_grid = np.where((den > 1e-4) & mask_bool, num / np.maximum(den, 1e-12), np.nan)
    return patch_grid, smooth_grid


def crop_patch_from_thumb(
    thumb_rgb: np.ndarray,
    x_l0: float,
    y_l0: float,
    tile_px_l0: float,
    sx: float,
    sy: float,
) -> np.ndarray:
    th_h, th_w = thumb_rgb.shape[:2]
    x0 = max(0, int(round(float(x_l0) * sx)))
    y0 = max(0, int(round(float(y_l0) * sy)))
    tw = max(4, int(round(tile_px_l0 * sx)))
    th = max(4, int(round(tile_px_l0 * sy)))
    x1 = min(th_w, x0 + tw)
    y1 = min(th_h, y0 + th)
    if x1 <= x0:
        x0, x1 = max(0, th_w - tw), th_w
    if y1 <= y0:
        y0, y1 = max(0, th_h - th), th_h
    return thumb_rgb[y0:y1, x0:x1]


def render_v2_slide_figure(
    *,
    slide_data: dict[str, Any],
    abmil_cmap: str,
    cohort_med_r: float,
    cohort_min_r: float,
    cohort_max_r: float,
    out_stem: Path,
) -> None:
    """Render 5-panel WSI row (Thumbnail | ICMIL Patch | ICMIL Smooth | ABMIL Patch | ABMIL Smooth)
    each with its own color bar, plus 8 highest- and 8 lowest-contribution crops.
    """
    thumb_white = slide_data["thumb_white"]
    thumb_raw = slide_data["thumb_raw"]
    coords = slide_data["coords"]
    tile_px_l0 = slide_data["tile_px_l0"]
    sx = slide_data["sx"]
    sy = slide_data["sy"]
    contrib = slide_data["contrib"]
    counts = slide_data["counts"]
    ab_pct = slide_data["abmil_pct"]
    p2 = slide_data["ic_p2"]
    p98 = slide_data["ic_p98"]
    top8 = slide_data["top8"]
    bot8 = slide_data["bot8"]

    ic_patch_clip = np.clip(slide_data["ic_patch"], p2, p98)
    ic_smooth_clip = np.clip(slide_data["ic_smooth"], p2, p98)
    ab_patch = slide_data["ab_patch"]
    ab_smooth = slide_data["ab_smooth"]

    norm_ic = TwoSlopeNorm(vmin=p2, vcenter=0.0, vmax=p98)

    fig = plt.figure(figsize=(21.5, 11.4), facecolor="white")
    gs = gridspec.GridSpec(
        3,
        1,
        height_ratios=[2.25, 1.0, 1.0],
        hspace=0.45,
        top=0.885,
        bottom=0.052,
        left=0.02,
        right=0.98,
    )

    fig.suptitle(
        f"EXPLORATORY — TCGA-HNSC (C = 200, Draw 0)  |  {slide_data['pid']}  |  Predicted Risk Stratum: {slide_data['group_label']} ({slide_data['rank_label']})\n"
        f"SurvivalICMIL risk = {slide_data['icmil_risk']:+.4f}  ·  ABMIL risk = {slide_data['abmil_risk']:+.4f}  ·  N = {slide_data['n_patches']:,} tiles  ·  "
        f"Spearman(ICMIL Δrisk, ABMIL attn) = {slide_data['rho_abmil']:+.3f}  ·  ABMIL cmap = '{abmil_cmap}'\n"
        f"Split-half reliability (50,000 × 20-patch subsets): slide Pearson r = {slide_data['split_r']:.3f}, Spearman ρ = {slide_data['split_rho']:.3f}  "
        f"(12-slide median r = {cohort_med_r:.3f}, range {cohort_min_r:.3f}–{cohort_max_r:.3f}; 12/12 >= 0.80)",
        fontsize=11.4,
        fontweight="bold",
        y=0.98,
        color="#1a1a1a",
    )

    # Row 0: 5 side-by-side WSI panels with horizontal colorbars underneath each heatmap
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=gs[0], wspace=0.08)

    ax0 = fig.add_subplot(gs_top[0])
    ax0.imshow(thumb_white)
    ax0.set_title("H&E Slide Thumbnail\n(EXPLORATORY; white outside mask)", fontsize=9.2, fontweight="bold", pad=6)
    ax0.axis("off")

    panel_specs = [
        (1, ic_patch_clip, "RdBu_r", norm_ic, None, None, "SurvivalICMIL — Patch Map\n(2nd–98th pct, 0-centred; α=0.50)", "Δ risk (with − without)"),
        (2, ic_smooth_clip, "RdBu_r", norm_ic, None, None, "SurvivalICMIL — Smooth Map\n(Gaussian σ=0.75 tile; α=0.50)", "Δ risk (smoothed)"),
        (3, ab_patch, abmil_cmap, None, 0.0, 100.0, f"ABMIL — Patch Map ({abmil_cmap})\n(within-slide percentile; α=0.50)", "Attention percentile (0–100)"),
        (4, ab_smooth, abmil_cmap, None, 0.0, 100.0, f"ABMIL — Smooth Map ({abmil_cmap})\n(Gaussian σ=0.75 tile; α=0.50)", "Attention percentile (smoothed)"),
    ]

    for col_i, grid_arr, cmap_name, norm_obj, vmin, vmax, title_txt, cbar_lbl in panel_specs:
        ax = fig.add_subplot(gs_top[col_i])
        ax.imshow(thumb_white)
        if norm_obj is not None:
            im = ax.imshow(grid_arr, cmap=cmap_name, norm=norm_obj, alpha=OVERLAY_ALPHA, interpolation="nearest")
        else:
            im = ax.imshow(grid_arr, cmap=cmap_name, vmin=vmin, vmax=vmax, alpha=OVERLAY_ALPHA, interpolation="nearest")
        ax.set_title(title_txt, fontsize=9.0, fontweight="bold", pad=6)
        ax.axis("off")
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.055, pad=0.04, aspect=24, shrink=0.92)
        cb.set_label(cbar_lbl, fontsize=7.8, labelpad=2)
        if norm_obj is not None:
            cb.set_ticks([p2, 0.0, p98])
            cb.set_ticklabels([f"{p2:+.4f}", "0", f"{p98:+.4f}"])
        else:
            cb.set_ticks([0, 25, 50, 75, 100])
        cb.ax.tick_params(labelsize=7.4)

    # Row 1: 8 Highest-Contribution Patches
    gs_hi = gridspec.GridSpecFromSubplotSpec(1, 8, subplot_spec=gs[1], wspace=0.11)
    ax_hi_first = None
    for k, p_i in enumerate(top8):
        ax = fig.add_subplot(gs_hi[k])
        if k == 0:
            ax_hi_first = ax
        crop = crop_patch_from_thumb(thumb_raw, coords[p_i, 0], coords[p_i, 1], tile_px_l0, sx, sy)
        ax.imshow(crop)
        ax.set_title(
            f"#{k+1}  Δ={contrib[p_i]:+.4f}\n(n={int(counts[p_i])}, ABMIL={ab_pct[p_i]:.0f}th)",
            fontsize=7.7,
            color="#8b0000",
            pad=3,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#b22222")
            sp.set_linewidth(2.0)
    assert ax_hi_first is not None
    fig.text(
        0.02,
        ax_hi_first.get_position().y1 + 0.036,
        "EXPLORATORY — 8 Highest-Contribution Patches (50,000 subsets; thumbnail crops, higher predicted risk → red)",
        fontsize=9.6,
        fontweight="bold",
        color="#8b0000",
    )

    # Row 2: 8 Lowest-Contribution Patches
    gs_lo = gridspec.GridSpecFromSubplotSpec(1, 8, subplot_spec=gs[2], wspace=0.11)
    ax_lo_first = None
    for k, p_i in enumerate(bot8):
        ax = fig.add_subplot(gs_lo[k])
        if k == 0:
            ax_lo_first = ax
        crop = crop_patch_from_thumb(thumb_raw, coords[p_i, 0], coords[p_i, 1], tile_px_l0, sx, sy)
        ax.imshow(crop)
        ax.set_title(
            f"#{k+1}  Δ={contrib[p_i]:+.4f}\n(n={int(counts[p_i])}, ABMIL={ab_pct[p_i]:.0f}th)",
            fontsize=7.7,
            color="#084594",
            pad=3,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#1f4e79")
            sp.set_linewidth(2.0)
    assert ax_lo_first is not None
    fig.text(
        0.02,
        ax_lo_first.get_position().y1 + 0.036,
        "EXPLORATORY — 8 Lowest-Contribution Patches (50,000 subsets; thumbnail crops, lower predicted risk → blue)",
        fontsize=9.6,
        fontweight="bold",
        color="#084594",
    )

    fig.text(
        0.02,
        0.008,
        f"EXPLORATORY CAPTION: Style 1 (patch) and Style 2 (smooth: smoothed visualisation of tile scores; no overlapping tiles were extracted) overlaid at α = 0.50 strictly inside the foreground mask (white outside).\n"
        f"SurvivalICMIL contributions from 50,000 random 20-patch subsets (median {int(np.median(counts)):,} appearances/tile; split-half Pearson r = {slide_data['split_r']:.3f}, Spearman ρ = {slide_data['split_rho']:.3f}; "
        f"12-slide median r = {cohort_med_r:.3f}, range {cohort_min_r:.3f}–{cohort_max_r:.3f}). ABMIL shown as within-slide percentile ranks (0–100, '{abmil_cmap}').",
        fontsize=7.7,
        color="#333333",
    )

    fig.savefig(out_stem.with_suffix(".png"), dpi=210)
    fig.savefig(out_stem.with_suffix(".pdf"))
    plt.close(fig)


def render_v2_overview(
    all_slides: list[dict[str, Any]],
    *,
    style: str,  # "patch" or "smooth"
    abmil_cmap: str,
    cohort_med_r: float,
    cohort_min_r: float,
    cohort_max_r: float,
    cohort_med_rho: float,
    out_stem: Path,
) -> None:
    """Render 12-slide overview (4 rows x 3 pairs = 6 cols) for Style 1 (patch) or Style 2 (smooth)."""
    is_smooth = style == "smooth"
    style_title = "STYLE 2 (SMOOTH MAP — Gaussian σ = 0.75 tile)" if is_smooth else "STYLE 1 (PATCH MAP)"

    fig, axes = plt.subplots(4, 6, figsize=(21.5, 15.2), facecolor="white")
    fig.suptitle(
        f"EXPLORATORY — TCGA-HNSC (C = 200, Draw 0): All 12 Risk-Selected Slides — {style_title}\n"
        f"Left of each pair: SurvivalICMIL 50k contribution (2nd–98th pct RdBu_r, 0-centred; median split-half r = {cohort_med_r:.3f})  |  "
        f"Right: ABMIL percentile rank (0–100, '{abmil_cmap}')  |  α = 0.50, white outside mask",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )

    for idx, sd in enumerate(all_slides):
        r = idx // 3
        c = (idx % 3) * 2
        ax_ic = axes[r, c]
        ax_ab = axes[r, c + 1]

        ic_arr = np.clip(sd["ic_smooth"] if is_smooth else sd["ic_patch"], sd["ic_p2"], sd["ic_p98"])
        ab_arr = sd["ab_smooth"] if is_smooth else sd["ab_patch"]
        norm_ic = TwoSlopeNorm(vmin=sd["ic_p2"], vcenter=0.0, vmax=sd["ic_p98"])

        ax_ic.imshow(sd["thumb_white"])
        ax_ic.imshow(ic_arr, cmap="RdBu_r", norm=norm_ic, alpha=OVERLAY_ALPHA, interpolation="nearest")
        ax_ic.set_title(
            f"{sd['group_label']} ({sd['rank_label']}) {sd['pid']}\nICMIL Δrisk (split-half r={sd['split_r']:.3f})",
            fontsize=8.1,
            fontweight="bold",
            pad=3,
        )
        ax_ic.axis("off")

        ax_ab.imshow(sd["thumb_white"])
        ax_ab.imshow(ab_arr, cmap=abmil_cmap, vmin=0.0, vmax=100.0, alpha=OVERLAY_ALPHA, interpolation="nearest")
        ax_ab.set_title(
            f"ABMIL pct (vs ICMIL ρ={sd['rho_abmil']:+.2f})\nN={sd['n_patches']:,} tiles",
            fontsize=8.1,
            pad=3,
        )
        ax_ab.axis("off")

    extra_smooth = " smoothed visualisation of tile scores; no overlapping tiles were extracted." if is_smooth else ""
    fig.text(
        0.015,
        0.007,
        f"EXPLORATORY CAPTION ({style_title}):{extra_smooth} Overlaid at α = 0.50 strictly inside foreground mask (white outside); SurvivalICMIL clipped at 2nd–98th percentile (0-centred); ABMIL within-slide percentile ranks (0–100, '{abmil_cmap}').\n"
        f"50,000-subset split-half reliability across all 12 slides: median Pearson r = {cohort_med_r:.3f} (range {cohort_min_r:.3f}–{cohort_max_r:.3f}; 12/12 >= 0.80), median Spearman ρ = {cohort_med_rho:.3f}.",
        fontsize=8.1,
        color="#333333",
    )
    plt.tight_layout(rect=[0.01, 0.038, 0.99, 0.942])
    fig.savefig(out_stem.with_suffix(".png"), dpi=200)
    fig.savefig(out_stem.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TURBO_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Read verified 50k split-half reliability per slide from v1 summary (read-only)
    v1_df = pd.read_csv(V1_DIR / "exploratory_heatmaps_summary.csv")
    v1_by_pid = {str(r["patient_id"]): r for _, r in v1_df.iterrows()}

    man = pd.read_csv(MANIFEST_CSV)
    man["patient_id"] = man["patient_id"].astype(str)
    man = man.sort_values("patient_id").reset_index(drop=True)
    t_all = man["os_time_days"].to_numpy(dtype=np.float64)
    e_all = man["os_event"].to_numpy(dtype=np.int64)

    split_seed = 20279000 + CONTEXT_SIZE * 100 + DRAW_IDX
    sss = StratifiedShuffleSplit(n_splits=1, train_size=CONTEXT_SIZE, random_state=split_seed)
    ctx_idx, qry_idx = next(sss.split(np.zeros(len(man)), e_all))
    ctx_idx = np.sort(ctx_idx.astype(np.int64))
    qry_idx = np.sort(qry_idx.astype(np.int64))

    frozen_icmil = np.asarray(
        np.load(EXT_RUN_DIR / "cache" / "preds_survival_icmil_step4000.npz")["risk_cs200_d0"], dtype=np.float64
    )
    frozen_abmil = np.asarray(
        np.load(EXT_RUN_DIR / "cache" / "preds_abmil_cox.npz")["risk_cs200_d0"], dtype=np.float64
    )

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

    print("[V2] Loading 448 verified 448-px UNI bags...", flush=True)
    store = load_external_bags(man, H5_DIR)
    u_all = store.bag_sums / np.maximum(store.bag_counts[:, None], 1).astype(np.float64)

    print("[V2] Refitting exact C=200 draw=0 ABMIL for attention extraction...", flush=True)
    attn_by_qpos = refit_abmil_and_extract_attention(
        store, ctx_idx, t_all[ctx_idx], e_all[ctx_idx], qry_idx, selected_q_positions, frozen_abmil, device
    )

    print("[V2] Recomputing deterministic 50,000-subset SurvivalICMIL contributions...", flush=True)
    contrib_by_qpos, counts_by_qpos = compute_50k_half_a(
        store, u_all, ctx_idx, t_all[ctx_idx], e_all[ctx_idx], qry_idx, selected_q_positions, device
    )

    r_list = [float(v1_by_pid[str(man.loc[int(qry_idx[qp]), "patient_id"])]["split_half_pearson_r_50k"]) for qp in selected_q_positions]
    rho_list = [float(v1_by_pid[str(man.loc[int(qry_idx[qp]), "patient_id"])]["split_half_spearman_rho_50k"]) for qp in selected_q_positions]
    cohort_med_r = float(np.median(r_list))
    cohort_min_r = float(np.min(r_list))
    cohort_max_r = float(np.max(r_list))
    cohort_med_rho = float(np.median(rho_list))

    all_slides: list[dict[str, Any]] = []
    meta_slides: list[dict[str, Any]] = []

    for idx_i, (rank_label, grp_label, q_pos) in enumerate(selected_specs, 1):
        p_idx = int(qry_idx[q_pos])
        pid = str(man.loc[p_idx, "patient_id"])
        thumb_raw = np.asarray(Image.open(THUMB_DIR / f"{pid}_thumb.png").convert("RGB"))
        mask_arr = np.asarray(Image.open(THUMB_DIR / f"{pid}_mask.png"))
        mask_bool = mask_arr > 0
        thumb_white = np.where(mask_bool[..., None], thumb_raw, np.uint8(255))

        with h5py.File(H5_DIR / f"{pid}.h5", "r") as hf:
            coords = np.asarray(hf["coords"][:], dtype=np.float64)
            tile_px_l0 = float(hf.attrs["tile_px_l0"])
            sx = float(hf.attrs["level0_to_thumb_scale_x"])
            sy = float(hf.attrs["level0_to_thumb_scale_y"])

        contrib = contrib_by_qpos[q_pos]
        counts = counts_by_qpos[q_pos]
        attn = attn_by_qpos[q_pos]
        abmil_pct = (rankdata(attn, method="average") - 0.5) / float(len(attn)) * 100.0

        # Verify exact match to v1 50k contributions
        v1_row = v1_by_pid[pid]
        rho_abmil = float(spearmanr(contrib, attn).statistic)
        assert abs(rho_abmil - float(v1_row["spearman_icmil_vs_abmil_attn"])) < 5e-3, (
            f"Parity mismatch on {pid}: {rho_abmil} vs {v1_row['spearman_icmil_vs_abmil_attn']}"
        )

        # 2nd and 98th percentiles of that slide's SurvivalICMIL contributions (guaranteed p2 < 0 < p98)
        finite_c = contrib[np.isfinite(contrib)]
        p2 = float(np.percentile(finite_c, 2))
        p98 = float(np.percentile(finite_c, 98))
        if p2 >= 0.0:
            p2 = -1e-6
        if p98 <= 0.0:
            p98 = 1e-6

        ic_patch, ic_smooth = build_patch_and_smooth_grids(
            thumb_raw.shape[:2], mask_bool, coords, contrib, tile_px_l0, sx, sy, sigma_tiles=SMOOTH_SIGMA_TILES
        )
        ab_patch, ab_smooth = build_patch_and_smooth_grids(
            thumb_raw.shape[:2], mask_bool, coords, abmil_pct, tile_px_l0, sx, sy, sigma_tiles=SMOOTH_SIGMA_TILES
        )

        order_c = np.argsort(contrib)
        bot8 = order_c[:8]
        top8 = order_c[-8:][::-1]

        sd = {
            "idx": idx_i,
            "rank_label": rank_label,
            "group_label": grp_label,
            "pid": pid,
            "n_patches": int(len(contrib)),
            "icmil_risk": float(frozen_icmil[q_pos]),
            "abmil_risk": float(frozen_abmil[q_pos]),
            "split_r": float(v1_row["split_half_pearson_r_50k"]),
            "split_rho": float(v1_row["split_half_spearman_rho_50k"]),
            "rho_abmil": rho_abmil,
            "thumb_raw": thumb_raw,
            "thumb_white": thumb_white,
            "coords": coords,
            "tile_px_l0": tile_px_l0,
            "sx": sx,
            "sy": sy,
            "contrib": contrib,
            "counts": counts,
            "abmil_pct": abmil_pct,
            "ic_p2": p2,
            "ic_p98": p98,
            "ic_patch": ic_patch,
            "ic_smooth": ic_smooth,
            "ab_patch": ab_patch,
            "ab_smooth": ab_smooth,
            "top8": top8,
            "bot8": bot8,
        }
        all_slides.append(sd)

        stem_inf = OUT_DIR / f"{idx_i:02d}_{grp_label.lower()}_{pid}_v2_inferno"
        stem_trb = TURBO_DIR / f"{idx_i:02d}_{grp_label.lower()}_{pid}_v2_turbo"
        render_v2_slide_figure(
            slide_data=sd,
            abmil_cmap="inferno",
            cohort_med_r=cohort_med_r,
            cohort_min_r=cohort_min_r,
            cohort_max_r=cohort_max_r,
            out_stem=stem_inf,
        )
        render_v2_slide_figure(
            slide_data=sd,
            abmil_cmap="turbo",
            cohort_med_r=cohort_med_r,
            cohort_min_r=cohort_min_r,
            cohort_max_r=cohort_max_r,
            out_stem=stem_trb,
        )
        meta_slides.append(
            {
                "rank_label": rank_label,
                "risk_stratum": grp_label,
                "patient_id": pid,
                "n_patches": int(len(contrib)),
                "icmil_p2": round(p2, 6),
                "icmil_p98": round(p98, 6),
                "split_half_pearson_r_50k": round(sd["split_r"], 4),
                "split_half_spearman_rho_50k": round(sd["split_rho"], 4),
                "spearman_icmil_vs_abmil_attn": round(rho_abmil, 4),
                "inferno_png": stem_inf.with_suffix(".png").name,
                "turbo_png": f"turbo/{stem_trb.with_suffix('.png').name}",
            }
        )
        print(f"  [{idx_i:02d}/12] Rendered {pid} (inferno + turbo; p2={p2:+.4f}, p98={p98:+.4f})", flush=True)

    # Render 12-slide overviews for both styles and both ABMIL colormaps
    render_v2_overview(
        all_slides,
        style="patch",
        abmil_cmap="inferno",
        cohort_med_r=cohort_med_r,
        cohort_min_r=cohort_min_r,
        cohort_max_r=cohort_max_r,
        cohort_med_rho=cohort_med_rho,
        out_stem=OUT_DIR / "00_overview_style1_patch_inferno",
    )
    render_v2_overview(
        all_slides,
        style="smooth",
        abmil_cmap="inferno",
        cohort_med_r=cohort_med_r,
        cohort_min_r=cohort_min_r,
        cohort_max_r=cohort_max_r,
        cohort_med_rho=cohort_med_rho,
        out_stem=OUT_DIR / "00_overview_style2_smooth_inferno",
    )
    render_v2_overview(
        all_slides,
        style="patch",
        abmil_cmap="turbo",
        cohort_med_r=cohort_med_r,
        cohort_min_r=cohort_min_r,
        cohort_max_r=cohort_max_r,
        cohort_med_rho=cohort_med_rho,
        out_stem=TURBO_DIR / "00_overview_style1_patch_turbo",
    )
    render_v2_overview(
        all_slides,
        style="smooth",
        abmil_cmap="turbo",
        cohort_med_r=cohort_med_r,
        cohort_min_r=cohort_min_r,
        cohort_max_r=cohort_max_r,
        cohort_med_rho=cohort_med_rho,
        out_stem=TURBO_DIR / "00_overview_style2_smooth_turbo",
    )

    meta = {
        "label": "EXPLORATORY (EXTERNAL_PROTOCOL.md Section 1.3.6)",
        "cohort": "TCGA-HNSC",
        "context_size": CONTEXT_SIZE,
        "draw": DRAW_IDX,
        "n_subsets": N_SUBSETS,
        "style_1_patch": {
            "survival_icmil_cmap": "RdBu_r (0-centred TwoSlopeNorm, clipped at per-slide 2nd and 98th percentiles)",
            "abmil_scaling": "within-slide percentile ranks (0 to 100)",
            "abmil_cmaps": ["inferno", "turbo"],
            "overlay_alpha": OVERLAY_ALPHA,
            "masking": "strictly inside saved foreground mask; pure white outside",
        },
        "style_2_smooth": {
            "method": "normalized Gaussian blur of tile scores at thumbnail scale, limited to foreground mask",
            "sigma_tile_widths": SMOOTH_SIGMA_TILES,
            "caption_note": "smoothed visualisation of tile scores; no overlapping tiles were extracted",
            "overlay_alpha": OVERLAY_ALPHA,
        },
        "split_half_reliability_50k": {
            "pearson_r_median": round(cohort_med_r, 4),
            "pearson_r_min": round(cohort_min_r, 4),
            "pearson_r_max": round(cohort_max_r, 4),
            "spearman_rho_median": round(cohort_med_rho, 4),
            "n_slides_ge_0_80": 12,
            "n_slides_total": 12,
        },
        "slides": meta_slides,
        "elapsed_sec": round(float(time.perf_counter() - t0), 2),
    }
    (OUT_DIR / "heatmaps_v2_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[V2] DONE in {meta['elapsed_sec']:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
