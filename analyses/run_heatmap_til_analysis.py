"""Pre-Specified Exploratory Analysis: Spatial Alignment of SurvivalICMIL & ABMIL
Patch Attributions with AI-Derived TIL Maps (TCGA-SBU-TIL-Maps).

Implements HEATMAP_TIL_PROTOCOL.md verbatim:
- Strictly EXPLORATORY; AI-derived TIL maps (Stony Brook Inception-V4 2022), NOT pathologist ground truth.
- Zero survival outcomes used in any TIL alignment test; zero writes to E:; read-only on frozen results.
- Modes:
    --mode dry_run         : Part 2 synthetic 10-slide dry run (neg_corr + random maps; no real TIL files).
    --mode alignment_gate  : Part 4 geometry (+/-5% physical size) & 3-slide visual orientation PNG gate.
    --mode run             : Part 4 single locked execution across all 248 TCGA-HNSC (C=200, draw=0) query slides.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import math
import time
import zlib
from pathlib import Path
from typing import Any

import cv2
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import pydicom
from scipy.stats import pearsonr, rankdata, spearmanr, wilcoxon
from sklearn.model_selection import StratifiedShuffleSplit
import torch

EVAL_ROOT = Path(__file__).resolve().parents[2]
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
from pipeline.paths_config import assert_writable_path
from pipeline.run_tcga_hnsc_external_eval import fit_context_slide_pca25_affine_safe, load_external_bags
from icmil.survival_model import build_survival_icmil

MANIFEST_CSV = EVAL_ROOT / "external_tcga_hnsc" / "tcga_hnsc_curated_manifest.csv"
H5_DIR = EVAL_ROOT / "external_tcga_hnsc" / "features_h5"
THUMB_DIR = EVAL_ROOT / "external_tcga_hnsc" / "thumbnails"
TIL_DIR = EVAL_ROOT / "external_tcga_hnsc" / "til_maps_idc"
EXT_RUN_DIR = EVAL_ROOT / "results" / "external_tcga_hnsc_run"
OUT_DIR = EVAL_ROOT / "results" / "heatmap_til"
CKPT_4K = ICMIL_SURV_ROOT / "workdir" / "phase4b_checkpoints" / "checkpoint_step_0004000.pt"

EXPECTED_MANIFEST_SHA256 = "8a4e514ce6114b50d61968b245799d749defb1f1ad7a8d52efdcd796c8950c82"
EXPECTED_CKPT_SHA256 = "6b6d526b909360f0ecc46692733e500c4a77d80426d1a2d607890c7a4b6a5e90"

CONTEXT_SIZE = 200
DRAW_IDX = 0
N_SUBSETS = 50000
PATCHES_PER_SUBSET = 20
Q_CHUNK = 1024
MASTER_SEED = 20261201
N_BOOTSTRAP = 10000
N_CROSS_PERMS = 100
TISSUE_FRAC_MIN = 0.50
PEN_FRAC_MAX = 0.05
TIL_COV_MIN = 0.50
MIN_VALID_TILES = 20
RELIABILITY_THRESH = 0.70
PHYS_SIZE_TOL = 0.05


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Exact Area-Weighted Grid Integration & Pen/Ink Artefact Detection
# ---------------------------------------------------------------------------
def compute_pen_ink_pixel_mask(thumb_rgb: np.ndarray) -> np.ndarray:
    """Pre-specified HSV/RGB pen/ink detector (HEATMAP_TIL_PROTOCOL.md Section 3.4).

    Calibrated strictly on local thumbnails (zero TIL data) to flag green/cyan,
    royal-blue (excluding purple H&E hematoxylin), and black/charcoal marker ink.
    """
    hsv = cv2.cvtColor(thumb_rgb, cv2.COLOR_RGB2HSV)
    H = hsv[:, :, 0]
    S = hsv[:, :, 1]
    V = hsv[:, :, 2]
    R = thumb_rgb[:, :, 0].astype(np.int16)
    G = thumb_rgb[:, :, 1].astype(np.int16)
    B = thumb_rgb[:, :, 2].astype(np.int16)

    green_ink = (H >= 35) & (H <= 95) & (S >= 50) & (V >= 20) & ((G - R) >= 15)
    blue_ink = (H >= 96) & (H <= 118) & (S >= 110) & (V >= 25) & ((B - R) >= 50) & ((B - G) >= 20)
    black_ink = V <= 45
    return green_ink | blue_ink | black_ink


def area_weighted_tile_means(
    grid: np.ndarray,
    r0s: np.ndarray,
    r1s: np.ndarray,
    c0s: np.ndarray,
    c1s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact sub-pixel area-weighted mean and in-bounds coverage fraction
    for each tile bounding box [r0, r1) x [c0, c1) over a 2D array `grid` (H, W).
    """
    H, W = grid.shape
    g_f64 = np.asarray(grid, dtype=np.float64)
    n = len(r0s)
    means = np.full(n, np.nan, dtype=np.float64)
    covs = np.zeros(n, dtype=np.float64)

    for i in range(n):
        r0 = float(r0s[i])
        r1 = float(r1s[i])
        c0 = float(c0s[i])
        c1 = float(c1s[i])
        box_area = max((r1 - r0) * (c1 - c0), 1e-12)

        rc0 = max(0.0, r0)
        rc1 = min(float(H), r1)
        cc0 = max(0.0, c0)
        cc1 = min(float(W), c1)
        if rc1 <= rc0 or cc1 <= cc0:
            covs[i] = 0.0
            means[i] = np.nan
            continue

        ir0 = int(math.floor(rc0))
        ir1 = min(H, int(math.ceil(rc1)))
        ic0 = int(math.floor(cc0))
        ic1 = min(W, int(math.ceil(cc1)))

        r_idx = np.arange(ir0, ir1, dtype=np.float64)
        c_idx = np.arange(ic0, ic1, dtype=np.float64)
        wr = np.minimum(rc1, r_idx + 1.0) - np.maximum(rc0, r_idx)
        wc = np.minimum(cc1, c_idx + 1.0) - np.maximum(cc0, c_idx)

        in_area = float(wr.sum() * wc.sum())
        covs[i] = in_area / box_area
        if in_area > 0.0:
            sub = g_f64[ir0:ir1, ic0:ic1]
            means[i] = float((wr @ sub) @ wc) / in_area
    return means, covs


def compute_slide_tile_qc(
    pid: str,
    coords: np.ndarray,
    tile_px_l0: float,
    sx: float,
    sy: float,
) -> dict[str, np.ndarray]:
    """Compute exact area-weighted tissue_frac and pen_frac for every tile of a slide."""
    thumb_rgb = np.asarray(Image.open(THUMB_DIR / f"{pid}_thumb.png").convert("RGB"))
    mask_bool = np.asarray(Image.open(THUMB_DIR / f"{pid}_mask.png")) > 0
    pen_bool = compute_pen_ink_pixel_mask(thumb_rgb)

    c0 = coords[:, 0] * sx
    c1 = (coords[:, 0] + tile_px_l0) * sx
    r0 = coords[:, 1] * sy
    r1 = (coords[:, 1] + tile_px_l0) * sy

    tissue_frac, _ = area_weighted_tile_means(mask_bool.astype(np.float64), r0, r1, c0, c1)
    pen_frac, _ = area_weighted_tile_means(pen_bool.astype(np.float64), r0, r1, c0, c1)
    tissue_frac = np.nan_to_num(tissue_frac, nan=0.0)
    pen_frac = np.nan_to_num(pen_frac, nan=0.0)
    return {
        "tissue_frac": tissue_frac,
        "pen_frac": pen_frac,
        "pen_ink_flag": pen_frac >= PEN_FRAC_MAX,
    }


# ---------------------------------------------------------------------------
# 2. DICOM-SEG Reconstruction
# ---------------------------------------------------------------------------
def parse_dicom_seg(dcm_path: Path) -> dict[str, Any]:
    """Reconstruct full-slide probability array P_seg (H_seg, W_seg) in [0, 1] from DICOM-SEG.

    Handles both TILED_SPARSE (via PerFrameFunctionalGroupsSequence -> PlanePositionSlideSequence;
    unencoded frames are zero per DICOM Part 3 C.8.20.2) and TILED_FULL / single-frame layouts.
    """
    ds = pydicom.dcmread(str(dcm_path))
    seg_type = str(getattr(ds, "SegmentationType", "FRACTIONAL")).upper()
    H_seg = int(getattr(ds, "TotalPixelMatrixRows", ds.Rows))
    W_seg = int(getattr(ds, "TotalPixelMatrixColumns", ds.Columns))
    max_frac = float(getattr(ds, "MaximumFractionalValue", 255.0 if seg_type == "FRACTIONAL" else 1.0))
    if max_frac <= 0.0:
        max_frac = 1.0

    # PixelSpacing = [row_spacing_mm, col_spacing_mm]
    ps = None
    if hasattr(ds, "SharedFunctionalGroupsSequence") and len(ds.SharedFunctionalGroupsSequence) > 0:
        sfg = ds.SharedFunctionalGroupsSequence[0]
        if hasattr(sfg, "PixelMeasuresSequence") and len(sfg.PixelMeasuresSequence) > 0:
            ps = sfg.PixelMeasuresSequence[0].PixelSpacing
    if ps is None and hasattr(ds, "PerFrameFunctionalGroupsSequence") and len(ds.PerFrameFunctionalGroupsSequence) > 0:
        pfg0 = ds.PerFrameFunctionalGroupsSequence[0]
        if hasattr(pfg0, "PixelMeasuresSequence") and len(pfg0.PixelMeasuresSequence) > 0:
            ps = pfg0.PixelMeasuresSequence[0].PixelSpacing
    if ps is None and hasattr(ds, "PixelSpacing"):
        ps = ds.PixelSpacing
    if ps is None:
        raise RuntimeError(f"Missing PixelSpacing in {dcm_path}")

    dy_um = float(ps[0]) * 1000.0
    dx_um = float(ps[1]) * 1000.0
    orient = [float(x) for x in getattr(ds, "ImageOrientationSlide", [1.0, 0.0, 0.0, 0.0, 1.0, 0.0])]
    dim_org = str(getattr(ds, "DimensionOrganizationType", "UNKNOWN"))

    arr = ds.pixel_array
    P_seg = np.zeros((H_seg, W_seg), dtype=np.float32)
    encoded_mask = np.zeros((H_seg, W_seg), dtype=bool)
    n_frames = 1

    if arr.ndim == 2:
        fh, fw = arr.shape
        r1 = min(H_seg, fh)
        c1 = min(W_seg, fw)
        P_seg[:r1, :c1] = arr[:r1, :c1].astype(np.float32) / max_frac
        encoded_mask[:r1, :c1] = True
    elif arr.ndim == 3:
        n_frames, fh, fw = arr.shape
        pfgs = getattr(ds, "PerFrameFunctionalGroupsSequence", None)
        if pfgs is not None and len(pfgs) == n_frames and hasattr(pfgs[0], "PlanePositionSlideSequence"):
            for k in range(n_frames):
                pps = pfgs[k].PlanePositionSlideSequence[0]
                r0 = int(pps.RowPositionInTotalImagePixelMatrix) - 1
                c0 = int(pps.ColumnPositionInTotalImagePixelMatrix) - 1
                r1 = min(H_seg, r0 + fh)
                c1 = min(W_seg, c0 + fw)
                if r1 > r0 and c1 > c0 and r0 >= 0 and c0 >= 0:
                    P_seg[r0:r1, c0:c1] = arr[k, : r1 - r0, : c1 - c0].astype(np.float32) / max_frac
                    encoded_mask[r0:r1, c0:c1] = True
        else:
            # TILED_FULL row-major fallback
            n_col_tiles = math.ceil(W_seg / fw)
            for k in range(n_frames):
                tr = k // n_col_tiles
                tc = k % n_col_tiles
                r0 = tr * fh
                c0 = tc * fw
                r1 = min(H_seg, r0 + fh)
                c1 = min(W_seg, c0 + fw)
                if r1 > r0 and c1 > c0:
                    P_seg[r0:r1, c0:c1] = arr[k, : r1 - r0, : c1 - c0].astype(np.float32) / max_frac
                    encoded_mask[r0:r1, c0:c1] = True
    else:
        raise RuntimeError(f"Unexpected DICOM-SEG pixel_array shape {arr.shape} in {dcm_path}")

    return {
        "P_seg": P_seg,
        "encoded_mask": encoded_mask,
        "H_seg": H_seg,
        "W_seg": W_seg,
        "dy_um": dy_um,
        "dx_um": dx_um,
        "seg_type": seg_type,
        "max_frac": max_frac,
        "image_orientation_slide": orient,
        "dimension_organization_type": dim_org,
        "n_frames": int(n_frames),
        "encoded_area_fraction": float(encoded_mask.mean()),
        "nonzero_area_fraction": float((P_seg > 0).mean()),
    }


def map_til_grid_to_tiles(
    P_seg: np.ndarray,
    dx_um: float,
    dy_um: float,
    coords: np.ndarray,
    tile_px_l0: float,
    mpp_l0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Area-weighted mapping from P_seg (H_seg, W_seg) onto UNI tile bounding boxes."""
    c0 = (coords[:, 0] * mpp_l0) / dx_um
    c1 = ((coords[:, 0] + tile_px_l0) * mpp_l0) / dx_um
    r0 = (coords[:, 1] * mpp_l0) / dy_um
    r1 = ((coords[:, 1] + tile_px_l0) * mpp_l0) / dy_um
    return area_weighted_tile_means(P_seg, r0, r1, c0, c1)


# ---------------------------------------------------------------------------
# 3. Statistical Helpers (Partial Spearman, Bootstrap, Wilcoxon, Cross-Slide Null)
# ---------------------------------------------------------------------------
def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < MIN_VALID_TILES:
        return float("nan")
    xv, yv = x[m], y[m]
    if float(np.std(xv)) <= 1e-15 or float(np.std(yv)) <= 1e-15:
        return float("nan")
    return float(spearmanr(xv, yv).statistic)


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Partial Spearman correlation of (x, y) controlling for z via OLS residualization of average ranks.
    If z is constant across the valid tiles, returns plain Spearman(x, y).
    """
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if int(m.sum()) < MIN_VALID_TILES:
        return float("nan")
    xv, yv, zv = x[m], y[m], z[m]
    if float(np.std(xv)) <= 1e-15 or float(np.std(yv)) <= 1e-15:
        return float("nan")
    rx = rankdata(xv, method="average")
    ry = rankdata(yv, method="average")
    rz = rankdata(zv, method="average")
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    rz = rz - rz.mean()
    denom = float(np.dot(rz, rz))
    if denom <= 1e-15:
        return float(pearsonr(rx, ry).statistic)
    ex = rx - (float(np.dot(rx, rz)) / denom) * rz
    ey = ry - (float(np.dot(ry, rz)) / denom) * rz
    if float(np.std(ex)) <= 1e-15 or float(np.std(ey)) <= 1e-15:
        return float("nan")
    return float(pearsonr(ex, ey).statistic)


def summarize_per_slide_vector(
    values: np.ndarray,
    seed: int,
    n_boot: int = N_BOOTSTRAP,
) -> dict[str, Any]:
    """Summarize a vector of per-slide correlations/contrasts with slide-level bootstrap CIs and Wilcoxon p."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return {"n_slides": 0, "median": float("nan"), "mean": float("nan")}

    med = float(np.median(v))
    mean = float(np.mean(v))
    q25, q75 = float(np.percentile(v, 25)), float(np.percentile(v, 75))
    n_neg = int(np.sum(v < 0.0))
    frac_neg = float(n_neg) / float(n)

    rng = np.random.default_rng(seed)
    boot_meds = np.empty(n_boot, dtype=np.float64)
    boot_means = np.empty(n_boot, dtype=np.float64)
    chunk = 2000
    for b0 in range(0, n_boot, chunk):
        b1 = min(b0 + chunk, n_boot)
        idx = rng.integers(0, n, size=(b1 - b0, n))
        samp = v[idx]
        boot_meds[b0:b1] = np.median(samp, axis=1)
        boot_means[b0:b1] = np.mean(samp, axis=1)

    med_ci = [float(np.percentile(boot_meds, 2.5)), float(np.percentile(boot_meds, 97.5))]
    mean_ci = [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))]

    if np.allclose(v, 0.0):
        w_stat, w_p = 0.0, 1.0
    else:
        w_res = wilcoxon(v, alternative="two-sided", zero_method="wilcox")
        w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)

    return {
        "n_slides": int(n),
        "median": round(med, 6),
        "median_ci95": [round(med_ci[0], 6), round(med_ci[1], 6)],
        "mean": round(mean, 6),
        "mean_ci95": [round(mean_ci[0], 6), round(mean_ci[1], 6)],
        "q25": round(q25, 6),
        "q75": round(q75, 6),
        "iqr": round(q75 - q25, 6),
        "min": round(float(np.min(v)), 6),
        "max": round(float(np.max(v)), 6),
        "n_neg": n_neg,
        "frac_neg": round(frac_neg, 6),
        "wilcoxon_stat": round(w_stat, 4),
        "wilcoxon_p_two_sided": float(w_p),
    }


def bootstrap_slide_level_spearman(
    x: np.ndarray,
    y: np.ndarray,
    seed: int,
    n_boot: int = N_BOOTSTRAP,
) -> dict[str, Any]:
    """Slide-level Spearman correlation with B=10,000 percentile bootstrap 95% CI."""
    m = np.isfinite(x) & np.isfinite(y)
    xv, yv = np.asarray(x[m], dtype=np.float64), np.asarray(y[m], dtype=np.float64)
    n = len(xv)
    if n < 5 or float(np.std(xv)) <= 1e-15 or float(np.std(yv)) <= 1e-15:
        return {"n_slides": int(n), "spearman_rho": float("nan"), "ci95": [float("nan"), float("nan")], "p_two_sided": float("nan")}
    res = spearmanr(xv, yv)
    rho = float(res.statistic)
    pval = float(res.pvalue)

    rng = np.random.default_rng(seed)
    boot_rhos = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        bx, by = xv[idx], yv[idx]
        if float(np.std(bx)) <= 1e-15 or float(np.std(by)) <= 1e-15:
            boot_rhos[b] = np.nan
        else:
            boot_rhos[b] = float(spearmanr(bx, by).statistic)
    valid = boot_rhos[np.isfinite(boot_rhos)]
    ci = [float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))] if len(valid) > 0 else [float("nan"), float("nan")]
    return {
        "n_slides": int(n),
        "spearman_rho": round(rho, 6),
        "ci95": [round(ci[0], 6), round(ci[1], 6)],
        "p_two_sided": float(pval),
    }


def generate_derangements(n: int, n_perm: int, seed: int) -> list[np.ndarray]:
    """Generate `n_perm` deterministic derangements of {0, ..., n-1} (perm[i] != i for all i)."""
    if n < 2:
        raise ValueError(f"Need at least 2 slides for cross-slide derangements, got {n}")
    rng = np.random.default_rng(seed)
    perms: list[np.ndarray] = []
    ident = np.arange(n, dtype=np.int64)
    while len(perms) < n_perm:
        p = rng.permutation(n).astype(np.int64)
        if not np.any(p == ident):
            perms.append(p)
    return perms


def compute_cross_slide_null(
    slide_kept_items: list[dict[str, np.ndarray]],
    real_plain_median: float,
    real_partial_median: float,
    seed: int,
    n_perm: int = N_CROSS_PERMS,
) -> dict[str, Any]:
    """Cross-slide null (100 permutations): pair each slide's kept-tile contributions
    with another slide's kept-tile TIL vector matched by (x, y) tile rank order.
    """
    n_s = len(slide_kept_items)
    perms = generate_derangements(n_s, n_perm, seed=seed)
    perm_plain_meds = np.empty(n_perm, dtype=np.float64)
    perm_plain_means = np.empty(n_perm, dtype=np.float64)
    perm_partial_meds = np.empty(n_perm, dtype=np.float64)
    perm_partial_means = np.empty(n_perm, dtype=np.float64)

    for p_i, perm in enumerate(perms):
        rhos_pl = np.full(n_s, np.nan, dtype=np.float64)
        rhos_pa = np.full(n_s, np.nan, dtype=np.float64)
        for s_i in range(n_s):
            d_i = int(perm[s_i])
            c_s = slide_kept_items[s_i]["contrib"]
            tf_s = slide_kept_items[s_i]["tissue_frac"]
            til_d = slide_kept_items[d_i]["til_prob"]
            len_s = len(c_s)
            len_d = len(til_d)
            if len_s < MIN_VALID_TILES or len_d < 1:
                continue
            j_idx = np.minimum(len_d - 1, np.floor(((np.arange(len_s) + 0.5) / float(len_s)) * float(len_d)).astype(np.int64))
            til_matched = til_d[j_idx]
            rhos_pl[s_i] = safe_spearman(c_s, til_matched)
            rhos_pa[s_i] = partial_spearman(c_s, til_matched, tf_s)

        v_pl = rhos_pl[np.isfinite(rhos_pl)]
        v_pa = rhos_pa[np.isfinite(rhos_pa)]
        perm_plain_meds[p_i] = float(np.median(v_pl)) if len(v_pl) > 0 else np.nan
        perm_plain_means[p_i] = float(np.mean(v_pl)) if len(v_pl) > 0 else np.nan
        perm_partial_meds[p_i] = float(np.median(v_pa)) if len(v_pa) > 0 else np.nan
        perm_partial_means[p_i] = float(np.mean(v_pa)) if len(v_pa) > 0 else np.nan

    def _summ_null(arr: np.ndarray, real_val: float) -> dict[str, Any]:
        v = arr[np.isfinite(arr)]
        n_ok = len(v)
        emp_p_le = float((1 + int(np.sum(v <= real_val))) / (n_ok + 1)) if n_ok > 0 else float("nan")
        emp_p_two = float((1 + int(np.sum(np.abs(v) >= abs(real_val)))) / (n_ok + 1)) if n_ok > 0 else float("nan")
        return {
            "n_permutations": int(n_ok),
            "real_median_rho": round(float(real_val), 6),
            "null_median_of_medians": round(float(np.median(v)), 6),
            "null_mean_of_medians": round(float(np.mean(v)), 6),
            "null_sd": round(float(np.std(v, ddof=1)), 6) if n_ok > 1 else 0.0,
            "null_p025": round(float(np.percentile(v, 2.5)), 6),
            "null_p975": round(float(np.percentile(v, 97.5)), 6),
            "null_min": round(float(np.min(v)), 6),
            "null_max": round(float(np.max(v)), 6),
            "emp_p_one_sided_less_equal": round(emp_p_le, 6),
            "emp_p_two_sided": round(emp_p_two, 6),
        }

    return {
        "n_slides": int(n_s),
        "n_permutations": int(n_perm),
        "plain_spearman": _summ_null(perm_plain_meds, real_plain_median),
        "partial_spearman": _summ_null(perm_partial_meds, real_partial_median),
    }


# ---------------------------------------------------------------------------
# 4. Exact Model Attribution Extraction (SurvivalICMIL 50k + Split-Half & ABMIL)
# ---------------------------------------------------------------------------
def load_cohort_split() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    man = pd.read_csv(MANIFEST_CSV)
    man["patient_id"] = man["patient_id"].astype(str)
    man = man.sort_values("patient_id").reset_index(drop=True)
    man["slide_barcode"] = man["filename"].astype(str).str.split(".").str[0]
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
    return man, t_all, e_all, ctx_idx, qry_idx, frozen_icmil, frozen_abmil


def refit_abmil_and_extract_attention(
    store: Any,
    ctx_idx: np.ndarray,
    t_ctx: np.ndarray,
    e_ctx: np.ndarray,
    qry_idx: np.ndarray,
    target_q_positions: list[int],
    frozen_abmil_risk: np.ndarray,
    device: torch.device,
) -> tuple[dict[int, np.ndarray], float, float]:
    """Exact C=200 draw=0 GatedABMILCox refit, verified to Pearson r >= 0.9999 vs frozen preds."""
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
    target_set = set(target_q_positions)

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
            if q_pos in target_set:
                attn_by_qpos[q_pos] = attn.detach().cpu().numpy().astype(np.float64)

    max_diff = float(np.max(np.abs(refit_risks - frozen_abmil_risk)))
    corr = float(np.corrcoef(refit_risks, frozen_abmil_risk)[0, 1])
    print(f"[ABMIL Refit Parity] max_abs_diff={max_diff:.6e}, pearson_r={corr:.8f}", flush=True)
    if corr < 0.9999 or max_diff > 1e-4:
        raise RuntimeError(f"ABMIL parity check failed: corr={corr}, max_diff={max_diff}")
    return attn_by_qpos, corr, max_diff


def _sample_subsets_fast(rng: np.random.Generator, m_i: int, n_rows: int, k: int = PATCHES_PER_SUBSET) -> np.ndarray:
    """Exact uniform random subsets of size k without replacement (or with replacement if m_i < k)."""
    if m_i < k:
        return rng.integers(0, m_i, size=(n_rows, k), dtype=np.int64)
    if m_i < 200:
        out = np.empty((n_rows, k), dtype=np.int64)
        for r in range(n_rows):
            out[r] = rng.choice(m_i, size=k, replace=False)
        return out
    # Exact rejection sampling: conditioning i.i.d. uniform draws on distinctness is exact uniform without replacement
    out = rng.integers(0, m_i, size=(n_rows, k), dtype=np.int64)
    s_out = np.sort(out, axis=1)
    dup_rows = np.flatnonzero(np.any(s_out[:, 1:] == s_out[:, :-1], axis=1))
    for r in dup_rows:
        out[r] = rng.choice(m_i, size=k, replace=False)
    return out


def _contrib_from_accum(cnt_in: np.ndarray, sum_in: np.ndarray, tot_sum: float, n_sub: int) -> np.ndarray:
    cnt_out = n_sub - cnt_in
    contrib = np.full(len(cnt_in), np.nan, dtype=np.float64)
    valid = (cnt_in >= 1) & (cnt_out >= 1)
    contrib[valid] = (sum_in[valid] / cnt_in[valid]) - ((tot_sum - sum_in[valid]) / cnt_out[valid])
    return contrib


@torch.no_grad()
def compute_icmil_attributions_and_reliability(
    store: Any,
    u_all: np.ndarray,
    ctx_idx: np.ndarray,
    t_ctx: np.ndarray,
    e_ctx: np.ndarray,
    qry_idx: np.ndarray,
    target_q_positions: list[int],
    frozen_icmil_risk: np.ndarray,
    device: torch.device,
    n_subsets: int = N_SUBSETS,
    q_chunk: int = Q_CHUNK,
) -> dict[str, Any]:
    """Compute exact 50,000-subset SurvivalICMIL tile contributions AND 25k vs 25k
    balanced split-half reliability r for all target query slides.
    Streams across the 50 context subsets to keep RAM tiny.
    """
    assert n_subsets % 100 == 0, "n_subsets must be divisible by 100 (50 contexts x 2 halves)"
    reps_per_ctx_half = n_subsets // 100  # 500 for 50,000 subsets
    reps_per_ctx = reps_per_ctx_half * 2  # 1,000 per context
    n_half = n_subsets // 2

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

    n_tgt = len(target_q_positions)
    proj_list: list[np.ndarray] = []
    m_list: list[int] = []
    p_idx_list: list[int] = []
    for q_pos in target_q_positions:
        p_idx = int(qry_idx[q_pos])
        bag_np = store.get_bag(p_idx)
        bag_t = torch.from_numpy(bag_np).to(device=device, dtype=torch.float32)
        proj_list.append((bag_t @ A_t + b_t).cpu().numpy().astype(np.float32))
        m_list.append(int(bag_np.shape[0]))
        p_idx_list.append(p_idx)

    # Accumulators for Half A and Half B
    cnt_A = [np.zeros(m, dtype=np.int64) for m in m_list]
    sum_A = [np.zeros(m, dtype=np.float64) for m in m_list]
    tot_A = np.zeros(n_tgt, dtype=np.float64)

    cnt_B = [np.zeros(m, dtype=np.int64) for m in m_list]
    sum_B = [np.zeros(m, dtype=np.float64) for m in m_list]
    tot_B = np.zeros(n_tgt, dtype=np.float64)

    st4 = torch.load(CKPT_4K, map_location=device, weights_only=True)
    model_4k = build_survival_icmil(st4["arch"]).to(device)
    model_4k.load_state_dict(st4["model_state_dict"], strict=True)
    model_4k.eval()

    t_c = torch.from_numpy(np.ascontiguousarray(t_ctx, dtype=np.float32)).to(device).unsqueeze(0)
    e_c = torch.from_numpy(np.ascontiguousarray(e_ctx, dtype=np.float32)).to(device).unsqueeze(0)
    use_bf16 = device.type == "cuda"

    # Process target slides in batches of 32 to bound peak CPU RAM (~65 MB)
    slide_batch = 32
    t0 = time.perf_counter()
    for c_id in range(50):
        X_c = torch.from_numpy(np.ascontiguousarray(ens_ctx_50[c_id : c_id + 1], dtype=np.float32)).to(device)
        for s0 in range(0, n_tgt, slide_batch):
            s1 = min(s0 + slide_batch, n_tgt)
            idx_a_batch: list[np.ndarray] = []
            idx_b_batch: list[np.ndarray] = []
            q_parts: list[np.ndarray] = []
            for si in range(s0, s1):
                p_idx = p_idx_list[si]
                m_i = m_list[si]
                rng_a = np.random.default_rng(MASTER_SEED * 1_000_003 + p_idx * 1009 + c_id * 2 + 0)
                rng_b = np.random.default_rng(MASTER_SEED * 1_000_003 + p_idx * 1009 + c_id * 2 + 1)
                mat_a = _sample_subsets_fast(rng_a, m_i, reps_per_ctx_half, PATCHES_PER_SUBSET)
                mat_b = _sample_subsets_fast(rng_b, m_i, reps_per_ctx_half, PATCHES_PER_SUBSET)
                idx_a_batch.append(mat_a)
                idx_b_batch.append(mat_b)
                q_parts.append(proj_list[si][mat_a])
                q_parts.append(proj_list[si][mat_b])

            q_all = np.concatenate(q_parts, axis=0)  # ((s1-s0)*reps_per_ctx, 20, 25)
            n_q_tot = q_all.shape[0]
            preds_flat = np.empty(n_q_tot, dtype=np.float64)
            for q0 in range(0, n_q_tot, q_chunk):
                q1 = min(q0 + q_chunk, n_q_tot)
                X_q = torch.from_numpy(np.ascontiguousarray(q_all[q0:q1], dtype=np.float32)).unsqueeze(0).to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model_4k(X_c, t_c, e_c, X_q)
                preds_flat[q0:q1] = out["risk"][0].float().cpu().numpy().astype(np.float64)

            offset = 0
            for local_i, si in enumerate(range(s0, s1)):
                m_i = m_list[si]
                ra = preds_flat[offset : offset + reps_per_ctx_half]
                offset += reps_per_ctx_half
                rb = preds_flat[offset : offset + reps_per_ctx_half]
                offset += reps_per_ctx_half

                fa = idx_a_batch[local_i].reshape(-1)
                wa = np.repeat(ra, PATCHES_PER_SUBSET)
                cnt_A[si] += np.bincount(fa, minlength=m_i)
                sum_A[si] += np.bincount(fa, weights=wa, minlength=m_i)
                tot_A[si] += float(ra.sum())

                fb = idx_b_batch[local_i].reshape(-1)
                wb = np.repeat(rb, PATCHES_PER_SUBSET)
                cnt_B[si] += np.bincount(fb, minlength=m_i)
                sum_B[si] += np.bincount(fb, weights=wb, minlength=m_i)
                tot_B[si] += float(rb.sum())

        if (c_id + 1) % 5 == 0 or c_id == 49:
            el = time.perf_counter() - t0
            eta = el * (50 - (c_id + 1)) / float(c_id + 1)
            print(
                f"  [SurvivalICMIL 50k] Context {c_id + 1:2d}/50 ({100*(c_id+1)/50:5.1f}%) | "
                f"elapsed={el:.1f}s | ETA={eta:.1f}s",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    contrib_by_qpos: dict[int, np.ndarray] = {}
    counts_by_qpos: dict[int, np.ndarray] = {}
    split_r_by_qpos: dict[int, float] = {}
    split_rho_by_qpos: dict[int, float] = {}
    split_sb_by_qpos: dict[int, float] = {}
    mean_risk_by_qpos: dict[int, float] = {}

    for si, q_pos in enumerate(target_q_positions):
        ca = _contrib_from_accum(cnt_A[si], sum_A[si], float(tot_A[si]), n_half)
        cb = _contrib_from_accum(cnt_B[si], sum_B[si], float(tot_B[si]), n_half)
        c_all = _contrib_from_accum(cnt_A[si] + cnt_B[si], sum_A[si] + sum_B[si], float(tot_A[si] + tot_B[si]), n_subsets)
        valid = np.isfinite(ca) & np.isfinite(cb)
        rp = float(pearsonr(ca[valid], cb[valid]).statistic) if int(valid.sum()) >= 3 else float("nan")
        rs = float(spearmanr(ca[valid], cb[valid]).statistic) if int(valid.sum()) >= 3 else float("nan")
        rsb = float(2.0 * rp / (1.0 + rp)) if (np.isfinite(rp) and rp > -0.99) else float("nan")

        contrib_by_qpos[q_pos] = c_all
        counts_by_qpos[q_pos] = cnt_A[si] + cnt_B[si]
        split_r_by_qpos[q_pos] = rp
        split_rho_by_qpos[q_pos] = rs
        split_sb_by_qpos[q_pos] = rsb
        mean_risk_by_qpos[q_pos] = float((tot_A[si] + tot_B[si]) / float(n_subsets))

    r_est = np.array([mean_risk_by_qpos[q] for q in target_q_positions])
    r_frz = np.array([frozen_icmil_risk[q] for q in target_q_positions])
    parity_r = float(np.corrcoef(r_est, r_frz)[0, 1]) if len(r_est) >= 2 else float("nan")
    parity_mad = float(np.max(np.abs(r_est - r_frz)))
    print(
        f"[SurvivalICMIL 50k Complete] {n_tgt} slides in {elapsed:.1f}s ({elapsed/n_tgt:.2f}s/slide) | "
        f"parity vs frozen ens50: r={parity_r:.6f}, max_abs_diff={parity_mad:.5f}",
        flush=True,
    )
    return {
        "contrib_by_qpos": contrib_by_qpos,
        "counts_by_qpos": counts_by_qpos,
        "split_r_by_qpos": split_r_by_qpos,
        "split_rho_by_qpos": split_rho_by_qpos,
        "split_sb_by_qpos": split_sb_by_qpos,
        "mean_risk_by_qpos": mean_risk_by_qpos,
        "parity_r": parity_r,
        "parity_max_abs_diff": parity_mad,
        "elapsed_sec": elapsed,
    }


# ---------------------------------------------------------------------------
# 5. Core Evaluation Pipeline (Shared Identically by Dry Run & Real Locked Run)
# ---------------------------------------------------------------------------
def evaluate_til_maps_pipeline(
    *,
    slide_records: list[dict[str, Any]],
    til_maps_by_pid: dict[str, dict[str, Any]],
    label: str,
    seed: int = MASTER_SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the complete locked HEATMAP_TIL_PROTOCOL.md analysis pipeline on a set of slides
    and TIL grids (identical code path for dry run, FRACTIONAL primary, and BINARY sensitivity).
    """
    rows: list[dict[str, Any]] = []
    kept_items_all: list[dict[str, np.ndarray]] = []
    kept_items_rel: list[dict[str, np.ndarray]] = []

    for rec in slide_records:
        pid = rec["patient_id"]
        coords = rec["coords"]
        tile_px_l0 = rec["tile_px_l0"]
        mpp_l0 = rec["mpp_l0"]
        contrib = rec["contrib"]
        attn = rec["attn"]
        tissue_frac = rec["tissue_frac"]
        pen_flag = rec["pen_ink_flag"]
        split_r = rec["split_half_r"]
        icmil_risk = rec["icmil_risk"]
        abmil_risk = rec["abmil_risk"]

        # Ensure deterministic (x, y) spatial tile rank order
        order = np.lexsort((coords[:, 1], coords[:, 0]))
        coords_o = coords[order]
        contrib_o = contrib[order]
        attn_o = attn[order]
        tf_o = tissue_frac[order]
        pen_o = pen_flag[order]

        tmap = til_maps_by_pid[pid]
        P_seg = tmap["P_seg"]
        dx_um = tmap["dx_um"]
        dy_um = tmap["dy_um"]

        til_prob, til_cov = map_til_grid_to_tiles(P_seg, dx_um, dy_um, coords_o, tile_px_l0, mpp_l0)
        # 180-degree rotation within the slide frame
        P_rot = P_seg[::-1, ::-1]
        til_rot, til_cov_rot = map_til_grid_to_tiles(P_rot, dx_um, dy_um, coords_o, tile_px_l0, mpp_l0)

        n_tot = len(contrib_o)
        fail_tf = tf_o < TISSUE_FRAC_MIN
        fail_pen = pen_o
        fail_cov_nan = (til_cov < TIL_COV_MIN) | (~np.isfinite(til_prob)) | (~np.isfinite(contrib_o))
        keep = (~fail_tf) & (~fail_pen) & (~fail_cov_nan)

        fail_cov_nan_rot = (til_cov_rot < TIL_COV_MIN) | (~np.isfinite(til_rot)) | (~np.isfinite(contrib_o))
        keep_rot = (~fail_tf) & (~fail_pen) & (~fail_cov_nan_rot)

        n_kept = int(keep.sum())
        n_kept_rot = int(keep_rot.sum())

        c_k = contrib_o[keep]
        a_k = attn_o[keep]
        tf_k = tf_o[keep]
        til_k = til_prob[keep]

        c_r = contrib_o[keep_rot]
        tf_r = tf_o[keep_rot]
        til_r = til_rot[keep_rot]

        rho_ic_plain = safe_spearman(c_k, til_k)
        rho_ic_partial = partial_spearman(c_k, til_k, tf_k)
        rho_ic_abs = safe_spearman(np.abs(c_k), til_k)

        rho_rot_plain = safe_spearman(c_r, til_r)
        rho_rot_partial = partial_spearman(c_r, til_r, tf_r)

        rho_ab_plain = safe_spearman(a_k, til_k)
        rho_ab_partial = partial_spearman(a_k, til_k, tf_k)

        # Direct negative-vs-positive contribution contrast
        neg_m = c_k < 0.0
        pos_m = c_k > 0.0
        if n_kept >= MIN_VALID_TILES and int(neg_m.sum()) >= 1 and int(pos_m.sum()) >= 1:
            delta_til_neg_minus_pos = float(np.mean(til_k[neg_m]) - np.mean(til_k[pos_m]))
        else:
            delta_til_neg_minus_pos = float("nan")

        slide_mean_til = float(np.mean(til_k)) if n_kept >= MIN_VALID_TILES else float("nan")
        slide_median_til = float(np.median(til_k)) if n_kept >= MIN_VALID_TILES else float("nan")

        # Determine slide exclusion reason if plain Spearman is NaN
        excl_reason = ""
        if not np.isfinite(rho_ic_plain):
            if n_kept < MIN_VALID_TILES:
                excl_reason = f"kept_tiles<{MIN_VALID_TILES}({n_kept})"
            elif float(np.std(til_k)) <= 1e-15:
                excl_reason = "zero_var_til"
            elif float(np.std(c_k)) <= 1e-15:
                excl_reason = "zero_var_contrib"
            else:
                excl_reason = "non_finite"

        rows.append(
            {
                "patient_id": pid,
                "slide_barcode": rec["slide_barcode"],
                "icmil_risk_frozen": round(float(icmil_risk), 6),
                "abmil_risk_frozen": round(float(abmil_risk), 6),
                "split_half_r": round(float(split_r), 6),
                "split_half_rho": round(float(rec["split_half_rho"]), 6),
                "split_half_r_sb": round(float(rec["split_half_r_sb"]), 6),
                "pass_rel_070": bool(np.isfinite(split_r) and split_r >= RELIABILITY_THRESH),
                "n_tiles_total": int(n_tot),
                "n_removed_tissue_frac": int(fail_tf.sum()),
                "n_removed_pen_ink": int(fail_pen.sum()),
                "n_removed_til_cov_or_nan": int(fail_cov_nan.sum()),
                "n_removed_total": int(n_tot - n_kept),
                "n_tiles_kept": int(n_kept),
                "frac_removed": round(float(n_tot - n_kept) / max(float(n_tot), 1.0), 6),
                "n_tiles_kept_rot180": int(n_kept_rot),
                "slide_mean_til": round(slide_mean_til, 6) if np.isfinite(slide_mean_til) else np.nan,
                "slide_median_til": round(slide_median_til, 6) if np.isfinite(slide_median_til) else np.nan,
                "icmil_rho_plain": round(rho_ic_plain, 6) if np.isfinite(rho_ic_plain) else np.nan,
                "icmil_rho_partial": round(rho_ic_partial, 6) if np.isfinite(rho_ic_partial) else np.nan,
                "icmil_abs_rho_plain": round(rho_ic_abs, 6) if np.isfinite(rho_ic_abs) else np.nan,
                "icmil_delta_til_neg_minus_pos": round(delta_til_neg_minus_pos, 6)
                if np.isfinite(delta_til_neg_minus_pos)
                else np.nan,
                "rot180_rho_plain": round(rho_rot_plain, 6) if np.isfinite(rho_rot_plain) else np.nan,
                "rot180_rho_partial": round(rho_rot_partial, 6) if np.isfinite(rho_rot_partial) else np.nan,
                "abmil_rho_plain": round(rho_ab_plain, 6) if np.isfinite(rho_ab_plain) else np.nan,
                "abmil_rho_partial": round(rho_ab_partial, 6) if np.isfinite(rho_ab_partial) else np.nan,
                "exclusion_reason": excl_reason,
            }
        )

        if np.isfinite(rho_ic_plain):
            item = {"contrib": c_k, "tissue_frac": tf_k, "til_prob": til_k}
            kept_items_all.append(item)
            if np.isfinite(split_r) and split_r >= RELIABILITY_THRESH:
                kept_items_rel.append(item)

    df = pd.DataFrame(rows)

    def _summarize_subset(sub_df: pd.DataFrame, kept_items: list[dict[str, np.ndarray]], seed_off: int) -> dict[str, Any]:
        plain_sum = summarize_per_slide_vector(sub_df["icmil_rho_plain"].to_numpy(), seed=seed + seed_off + 1)
        part_sum = summarize_per_slide_vector(sub_df["icmil_rho_partial"].to_numpy(), seed=seed + seed_off + 2)
        dtil_sum = summarize_per_slide_vector(sub_df["icmil_delta_til_neg_minus_pos"].to_numpy(), seed=seed + seed_off + 3)
        rot_plain_sum = summarize_per_slide_vector(sub_df["rot180_rho_plain"].to_numpy(), seed=seed + seed_off + 4)
        rot_part_sum = summarize_per_slide_vector(sub_df["rot180_rho_partial"].to_numpy(), seed=seed + seed_off + 5)

        # Paired real - rot180 difference on slides evaluable in both
        both_pl = sub_df["icmil_rho_plain"].to_numpy() - sub_df["rot180_rho_plain"].to_numpy()
        both_pa = sub_df["icmil_rho_partial"].to_numpy() - sub_df["rot180_rho_partial"].to_numpy()
        paired_rot_pl = summarize_per_slide_vector(both_pl, seed=seed + seed_off + 6)
        paired_rot_pa = summarize_per_slide_vector(both_pa, seed=seed + seed_off + 7)

        cross_null = (
            compute_cross_slide_null(
                kept_items,
                real_plain_median=float(plain_sum["median"]),
                real_partial_median=float(part_sum["median"]),
                seed=seed + seed_off + 8,
                n_perm=N_CROSS_PERMS,
            )
            if len(kept_items) >= 2
            else {"n_slides": len(kept_items), "note": "insufficient slides"}
        )

        # Slide-level SurvivalICMIL risk vs slide mean TIL (no outcomes used)
        slide_icmil_vs_til = bootstrap_slide_level_spearman(
            sub_df["icmil_risk_frozen"].to_numpy(),
            sub_df["slide_mean_til"].to_numpy(),
            seed=seed + seed_off + 9,
        )

        # ABMIL descriptive only (two-sided; NO ICMIL-vs-ABMIL superiority claim)
        ab_plain = summarize_per_slide_vector(sub_df["abmil_rho_plain"].to_numpy(), seed=seed + seed_off + 10)
        ab_part = summarize_per_slide_vector(sub_df["abmil_rho_partial"].to_numpy(), seed=seed + seed_off + 11)
        ic_abs = summarize_per_slide_vector(sub_df["icmil_abs_rho_plain"].to_numpy(), seed=seed + seed_off + 12)
        ab_pos = sub_df[sub_df["abmil_risk_frozen"] > 0.0]
        ab_neg = sub_df[sub_df["abmil_risk_frozen"] <= 0.0]
        ab_by_sign = {
            "abmil_risk_gt_0": summarize_per_slide_vector(ab_pos["abmil_rho_plain"].to_numpy(), seed=seed + seed_off + 13),
            "abmil_risk_le_0": summarize_per_slide_vector(ab_neg["abmil_rho_plain"].to_numpy(), seed=seed + seed_off + 14),
        }
        slide_abmil_vs_til = bootstrap_slide_level_spearman(
            sub_df["abmil_risk_frozen"].to_numpy(),
            sub_df["slide_mean_til"].to_numpy(),
            seed=seed + seed_off + 15,
        )

        return {
            "n_slides_in_subset": int(len(sub_df)),
            "co_primary_plain_spearman": plain_sum,
            "co_primary_partial_spearman": part_sum,
            "supporting_delta_til_neg_minus_pos": dtil_sum,
            "negative_control_rot180_plain": rot_plain_sum,
            "negative_control_rot180_partial": rot_part_sum,
            "paired_real_minus_rot180_plain": paired_rot_pl,
            "paired_real_minus_rot180_partial": paired_rot_pa,
            "negative_control_cross_slide_null": cross_null,
            "secondary_slide_icmil_risk_vs_mean_til": slide_icmil_vs_til,
            "abmil_descriptive_only": {
                "governance_note": "Two-sided, descriptive only. No SurvivalICMIL-vs-ABMIL superiority claim.",
                "plain_spearman": ab_plain,
                "partial_spearman": ab_part,
                "stratified_by_abmil_risk_sign": ab_by_sign,
                "icmil_abs_delta_risk_vs_til_descriptive": ic_abs,
                "slide_abmil_risk_vs_mean_til_descriptive": slide_abmil_vs_til,
            },
        }

    # Tile filter summary across all slides
    tile_filter_summary = {
        "n_slides": int(len(df)),
        "total_tiles_raw": int(df["n_tiles_total"].sum()),
        "total_removed_tissue_frac_lt_050": int(df["n_removed_tissue_frac"].sum()),
        "total_removed_pen_ink_ge_005": int(df["n_removed_pen_ink"].sum()),
        "total_removed_til_cov_or_nan": int(df["n_removed_til_cov_or_nan"].sum()),
        "total_removed_combined": int(df["n_removed_total"].sum()),
        "total_tiles_kept": int(df["n_tiles_kept"].sum()),
        "pct_tiles_removed_overall": round(100.0 * float(df["n_removed_total"].sum()) / max(float(df["n_tiles_total"].sum()), 1.0), 3),
        "pct_removed_tissue_frac": round(100.0 * float(df["n_removed_tissue_frac"].sum()) / max(float(df["n_tiles_total"].sum()), 1.0), 3),
        "pct_removed_pen_ink": round(100.0 * float(df["n_removed_pen_ink"].sum()) / max(float(df["n_tiles_total"].sum()), 1.0), 3),
        "n_slides_with_any_pen_ink_removed": int((df["n_removed_pen_ink"] > 0).sum()),
        "per_slide_removed_median": float(df["n_removed_total"].median()),
        "per_slide_removed_iqr": [float(df["n_removed_total"].quantile(0.25)), float(df["n_removed_total"].quantile(0.75))],
        "per_slide_removed_min_max": [int(df["n_removed_total"].min()), int(df["n_removed_total"].max())],
        "per_slide_kept_median": float(df["n_tiles_kept"].median()),
        "per_slide_kept_min_max": [int(df["n_tiles_kept"].min()), int(df["n_tiles_kept"].max())],
        "excluded_slides": df[df["exclusion_reason"] != ""][["patient_id", "exclusion_reason", "n_tiles_kept"]].to_dict(orient="records"),
    }

    rel_vals = df["split_half_r"].to_numpy(dtype=np.float64)
    rel_summary = {
        "n_slides_total": int(len(df)),
        "n_slides_r_ge_070": int(np.sum(np.isfinite(rel_vals) & (rel_vals >= RELIABILITY_THRESH))),
        "n_slides_r_lt_070": int(np.sum(~(np.isfinite(rel_vals) & (rel_vals >= RELIABILITY_THRESH)))),
        "split_half_r_median": round(float(np.nanmedian(rel_vals)), 6),
        "split_half_r_mean": round(float(np.nanmean(rel_vals)), 6),
        "split_half_r_iqr": [round(float(np.nanpercentile(rel_vals, 25)), 6), round(float(np.nanpercentile(rel_vals, 75)), 6)],
        "split_half_r_min_max": [round(float(np.nanmin(rel_vals)), 6), round(float(np.nanmax(rel_vals)), 6)],
        "split_half_r_sb_median": round(float(np.nanmedian(df["split_half_r_sb"].to_numpy())), 6),
    }

    df_rel = df[df["pass_rel_070"]].reset_index(drop=True)
    summary = {
        "label": f"EXPLORATORY — AI-DERIVED TIL MAPS, NOT PATHOLOGIST GROUND TRUTH ({label})",
        "seed": int(seed),
        "tile_filter_rules": {
            "tissue_frac_min": TISSUE_FRAC_MIN,
            "pen_ink_frac_max": PEN_FRAC_MAX,
            "til_coverage_min": TIL_COV_MIN,
            "min_valid_tiles_per_slide": MIN_VALID_TILES,
        },
        "tile_filter_summary": tile_filter_summary,
        "reliability_summary": rel_summary,
        "main_all_slides": _summarize_subset(df, kept_items_all, seed_off=100),
        "sensitivity_reliability_r_ge_070": _summarize_subset(df_rel, kept_items_rel, seed_off=200),
    }
    return df, summary


# ---------------------------------------------------------------------------
# 6. Mode: Dry Run (Part 2 — 10 Slides, Fake Neg-Corr & Random TIL Maps)
# ---------------------------------------------------------------------------
def build_synthetic_til_grid(
    *,
    coords: np.ndarray,
    tile_px_l0: float,
    mpp_l0: float,
    thumb_w: int,
    thumb_h: int,
    sx: float,
    sy: float,
    contrib: np.ndarray,
    icmil_risk: float,
    kind: str,  # "neg_corr" or "random"
    rng: np.random.Generator,
    binary: bool = False,
) -> dict[str, Any]:
    """Construct a synthetic 50x50 um TIL probability grid matching exact slide physical geometry."""
    dx_um = 50.0
    dy_um = 50.0
    w_l0 = float(thumb_w) / float(sx)
    h_l0 = float(thumb_h) / float(sy)
    W_seg = max(10, int(round((w_l0 * mpp_l0) / dx_um)))
    H_seg = max(10, int(round((h_l0 * mpp_l0) / dy_um)))

    if kind == "random":
        P_seg = rng.uniform(0.0, 1.0, size=(H_seg, W_seg)).astype(np.float32)
        if binary:
            P_seg = (P_seg >= 0.5).astype(np.float32)
        return {"P_seg": P_seg, "H_seg": H_seg, "W_seg": W_seg, "dx_um": dx_um, "dy_um": dy_um}

    # kind == "neg_corr": build a map negatively correlated with tile contributions
    # and with a slide-level shift negatively correlated with slide risk
    P_seg = np.zeros((H_seg, W_seg), dtype=np.float32)
    fin = np.isfinite(contrib)
    c_mean = float(np.mean(contrib[fin]))
    c_std = max(float(np.std(contrib[fin])), 1e-8)
    z_c = (contrib - c_mean) / c_std
    slide_shift = -0.35 * float(np.clip(icmil_risk, -2.0, 2.0))
    noise = rng.normal(0.0, 0.35, size=len(contrib))
    logits = -2.2 * z_c + slide_shift + noise
    tile_p = 1.0 / (1.0 + np.exp(-np.clip(logits, -10.0, 10.0)))

    for i, (x_l0, y_l0) in enumerate(coords):
        c0 = max(0, int(math.floor((x_l0 * mpp_l0) / dx_um)))
        c1 = min(W_seg, int(math.ceil(((x_l0 + tile_px_l0) * mpp_l0) / dx_um)))
        r0 = max(0, int(math.floor((y_l0 * mpp_l0) / dy_um)))
        r1 = min(H_seg, int(math.ceil(((y_l0 + tile_px_l0) * mpp_l0) / dy_um)))
        if r1 > r0 and c1 > c0 and np.isfinite(tile_p[i]):
            P_seg[r0:r1, c0:c1] = float(tile_p[i])
    if binary:
        P_seg = (P_seg >= 0.5).astype(np.float32)
    return {"P_seg": P_seg, "H_seg": H_seg, "W_seg": W_seg, "dx_um": dx_um, "dy_um": dy_um}


def run_dry_run(device: torch.device) -> None:
    print("=== PART 2: SYNTHETIC DRY RUN (10 SLIDES, ZERO REAL TIL MAPS) ===", flush=True)
    dry_dir = OUT_DIR / "dry_run"
    assert_writable_path(dry_dir)
    dry_dir.mkdir(parents=True, exist_ok=True)

    man, t_all, e_all, ctx_idx, qry_idx, frozen_icmil, frozen_abmil = load_cohort_split()
    q_pids = [str(man.loc[int(g), "patient_id"]) for g in qry_idx]

    # Pick 10 diverse query slides including 2 slides known to have pen/ink marks so the pen filter is exercised
    must_have = ["TCGA-P3-A6SX", "TCGA-BA-A6DF"]
    sel_q_pos: list[int] = []
    for p in must_have:
        if p in q_pids:
            sel_q_pos.append(q_pids.index(p))
    order = np.argsort(frozen_icmil)
    for idx_pick in np.linspace(0, len(order) - 1, 10, dtype=int):
        qp = int(order[idx_pick])
        if qp not in sel_q_pos and len(sel_q_pos) < 10:
            sel_q_pos.append(qp)
    sel_q_pos = sorted(sel_q_pos[:10])
    print("Dry-run 10 slides:", [q_pids[q] for q in sel_q_pos], flush=True)

    store = load_external_bags(man, H5_DIR)
    u_all = store.bag_sums / np.maximum(store.bag_counts[:, None], 1).astype(np.float64)

    attn_by_qpos, ab_r, ab_mad = refit_abmil_and_extract_attention(
        store, ctx_idx, t_all[ctx_idx], e_all[ctx_idx], qry_idx, sel_q_pos, frozen_abmil, device
    )
    ic_res = compute_icmil_attributions_and_reliability(
        store, u_all, ctx_idx, t_all[ctx_idx], e_all[ctx_idx], qry_idx, sel_q_pos, frozen_icmil, device, n_subsets=N_SUBSETS
    )

    slide_records: list[dict[str, Any]] = []
    for q_pos in sel_q_pos:
        g_idx = int(qry_idx[q_pos])
        pid = str(man.loc[g_idx, "patient_id"])
        barcode = str(man.loc[g_idx, "slide_barcode"])
        with h5py.File(H5_DIR / f"{pid}.h5", "r") as hf:
            coords = np.asarray(hf["coords"][:], dtype=np.float64)
            tile_px_l0 = float(hf.attrs["tile_px_l0"])
            mpp_l0 = float(hf.attrs["mpp_l0"])
            sx = float(hf.attrs["level0_to_thumb_scale_x"])
            sy = float(hf.attrs["level0_to_thumb_scale_y"])
            tw = int(hf.attrs["thumb_width"])
            th = int(hf.attrs["thumb_height"])
        qc = compute_slide_tile_qc(pid, coords, tile_px_l0, sx, sy)
        slide_records.append(
            {
                "q_pos": q_pos,
                "patient_id": pid,
                "slide_barcode": barcode,
                "coords": coords,
                "tile_px_l0": tile_px_l0,
                "mpp_l0": mpp_l0,
                "sx": sx,
                "sy": sy,
                "thumb_w": tw,
                "thumb_h": th,
                "contrib": ic_res["contrib_by_qpos"][q_pos],
                "attn": attn_by_qpos[q_pos],
                "split_half_r": ic_res["split_r_by_qpos"][q_pos],
                "split_half_rho": ic_res["split_rho_by_qpos"][q_pos],
                "split_half_r_sb": ic_res["split_sb_by_qpos"][q_pos],
                "icmil_risk": float(frozen_icmil[q_pos]),
                "abmil_risk": float(frozen_abmil[q_pos]),
                **qc,
            }
        )

    rng_neg = np.random.default_rng(MASTER_SEED + 7001)
    rng_rnd = np.random.default_rng(MASTER_SEED + 7002)
    maps_neg = {
        r["patient_id"]: build_synthetic_til_grid(
            coords=r["coords"],
            tile_px_l0=r["tile_px_l0"],
            mpp_l0=r["mpp_l0"],
            thumb_w=r["thumb_w"],
            thumb_h=r["thumb_h"],
            sx=r["sx"],
            sy=r["sy"],
            contrib=r["contrib"],
            icmil_risk=r["icmil_risk"],
            kind="neg_corr",
            rng=rng_neg,
            binary=False,
        )
        for r in slide_records
    }
    maps_rnd = {
        r["patient_id"]: build_synthetic_til_grid(
            coords=r["coords"],
            tile_px_l0=r["tile_px_l0"],
            mpp_l0=r["mpp_l0"],
            thumb_w=r["thumb_w"],
            thumb_h=r["thumb_h"],
            sx=r["sx"],
            sy=r["sy"],
            contrib=r["contrib"],
            icmil_risk=r["icmil_risk"],
            kind="random",
            rng=rng_rnd,
            binary=False,
        )
        for r in slide_records
    }

    df_neg, sum_neg = evaluate_til_maps_pipeline(
        slide_records=slide_records, til_maps_by_pid=maps_neg, label="DRY_RUN_NEG_CORR", seed=MASTER_SEED
    )
    df_rnd, sum_rnd = evaluate_til_maps_pipeline(
        slide_records=slide_records, til_maps_by_pid=maps_rnd, label="DRY_RUN_RANDOM", seed=MASTER_SEED
    )

    # Strict Pass/Fail Assertions
    neg_pl = sum_neg["main_all_slides"]["co_primary_plain_spearman"]["median"]
    neg_pa = sum_neg["main_all_slides"]["co_primary_partial_spearman"]["median"]
    neg_rot = sum_neg["main_all_slides"]["negative_control_rot180_plain"]["median"]
    neg_x = sum_neg["main_all_slides"]["negative_control_cross_slide_null"]["plain_spearman"]["null_median_of_medians"]

    rnd_pl = sum_rnd["main_all_slides"]["co_primary_plain_spearman"]["median"]
    rnd_pa = sum_rnd["main_all_slides"]["co_primary_partial_spearman"]["median"]
    rnd_rot = sum_rnd["main_all_slides"]["negative_control_rot180_plain"]["median"]
    rnd_x = sum_rnd["main_all_slides"]["negative_control_cross_slide_null"]["plain_spearman"]["null_median_of_medians"]

    tf_rem = sum_neg["tile_filter_summary"]["total_removed_tissue_frac_lt_050"]
    pen_rem = sum_neg["tile_filter_summary"]["total_removed_pen_ink_ge_005"]

    checks = {
        "neg_plain_strongly_negative": bool(neg_pl < -0.70),
        "neg_partial_strongly_negative": bool(neg_pa < -0.70),
        "neg_all_10_slides_negative": bool(sum_neg["main_all_slides"]["co_primary_plain_spearman"]["frac_neg"] == 1.0),
        "neg_rot180_near_zero": bool(abs(neg_rot) < 0.30),
        "neg_cross_slide_near_zero": bool(abs(neg_x) < 0.20),
        "rnd_plain_near_zero": bool(abs(rnd_pl) < 0.15),
        "rnd_partial_near_zero": bool(abs(rnd_pa) < 0.15),
        "rnd_rot180_near_zero": bool(abs(rnd_rot) < 0.15),
        "rnd_cross_slide_near_zero": bool(abs(rnd_x) < 0.15),
        "tissue_filter_removed_gt_0": bool(tf_rem > 0),
        "pen_ink_filter_removed_gt_0": bool(pen_rem > 0),
    }
    all_pass = all(checks.values())

    report = {
        "status": "PASSED" if all_pass else "FAILED",
        "checks": checks,
        "abmil_refit_parity": {"pearson_r": ab_r, "max_abs_diff": ab_mad},
        "icmil_50k_benchmark": {
            "n_slides": 10,
            "elapsed_sec": round(ic_res["elapsed_sec"], 2),
            "sec_per_slide": round(ic_res["elapsed_sec"] / 10.0, 2),
            "parity_r": ic_res["parity_r"],
            "parity_max_abs_diff": ic_res["parity_max_abs_diff"],
        },
        "neg_corr_summary": sum_neg,
        "random_summary": sum_rnd,
    }
    (dry_dir / "dry_run_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    df_neg.to_csv(dry_dir / "dry_run_neg_corr_per_slide.csv", index=False)
    df_rnd.to_csv(dry_dir / "dry_run_random_per_slide.csv", index=False)

    print(
        f"[Dry Run Result] status={report['status']}\n"
        f"  (a) neg_corr: plain_med={neg_pl:+.4f}, partial_med={neg_pa:+.4f}, rot180_med={neg_rot:+.4f}, cross_null_med={neg_x:+.4f}\n"
        f"  (b) random  : plain_med={rnd_pl:+.4f}, partial_med={rnd_pa:+.4f}, rot180_med={rnd_rot:+.4f}, cross_null_med={rnd_x:+.4f}\n"
        f"  Tile filter : tissue_frac_removed={tf_rem}, pen_ink_removed={pen_rem}\n"
        f"  Checks      : {checks}",
        flush=True,
    )
    if not all_pass:
        raise RuntimeError(f"Dry run failed checks: {checks}")


# ---------------------------------------------------------------------------
# 7. Mode: Alignment Gate (Part 4 — +/-5% Physical Size + 3 Visual PNGs)
# ---------------------------------------------------------------------------
def _binary_dice(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.sum(a & b))
    denom = float(np.sum(a) + np.sum(b))
    return (2.0 * inter / denom) if denom > 0.0 else 0.0


def run_alignment_gate() -> None:
    print("=== PART 4 STEP 2: ALIGNMENT GATE (+/-5% PHYSICAL SIZE + 3 VISUAL PNGs) ===", flush=True)
    assert_writable_path(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    man, _t, _e, _ctx_idx, qry_idx, _fic, _fab = load_cohort_split()
    records: list[dict[str, Any]] = []
    failed_slides: list[dict[str, Any]] = []
    orientations_seen: set[tuple[float, ...]] = set()
    dim_orgs_seen: set[str] = set()
    visual_candidates: list[tuple[str, str, float, int]] = []

    for q_pos, g_idx in enumerate(qry_idx):
        pid = str(man.loc[int(g_idx), "patient_id"])
        barcode = str(man.loc[int(g_idx), "slide_barcode"])
        with h5py.File(H5_DIR / f"{pid}.h5", "r") as hf:
            mpp_l0 = float(hf.attrs["mpp_l0"])
            sx = float(hf.attrs["level0_to_thumb_scale_x"])
            sy = float(hf.attrs["level0_to_thumb_scale_y"])
            tw = int(hf.attrs["thumb_width"])
            th = int(hf.attrs["thumb_height"])
            n_tiles = int(hf["coords"].shape[0])

        wsi_w_um = (float(tw) / sx) * mpp_l0
        wsi_h_um = (float(th) / sy) * mpp_l0
        aspect = max(wsi_w_um / max(wsi_h_um, 1e-6), wsi_h_um / max(wsi_w_um, 1e-6))

        mask_bool = np.asarray(Image.open(THUMB_DIR / f"{pid}_mask.png")) > 0

        slide_rec: dict[str, Any] = {
            "patient_id": pid,
            "slide_barcode": barcode,
            "wsi_w_um": round(wsi_w_um, 2),
            "wsi_h_um": round(wsi_h_um, 2),
            "mpp_l0": round(mpp_l0, 6),
            "n_tiles": n_tiles,
        }

        for seg_type in ("FRACTIONAL", "BINARY"):
            dcm_path = TIL_DIR / seg_type / f"{pid}_{barcode}.dcm"
            if not dcm_path.is_file():
                raise FileNotFoundError(f"Missing DICOM-SEG file: {dcm_path}")
            parsed = parse_dicom_seg(dcm_path)
            seg_w_um = float(parsed["W_seg"]) * parsed["dx_um"]
            seg_h_um = float(parsed["H_seg"]) * parsed["dy_um"]
            w_ratio = seg_w_um / max(wsi_w_um, 1e-6)
            h_ratio = seg_h_um / max(wsi_h_um, 1e-6)
            ok = (1.0 - PHYS_SIZE_TOL <= w_ratio <= 1.0 + PHYS_SIZE_TOL) and (
                1.0 - PHYS_SIZE_TOL <= h_ratio <= 1.0 + PHYS_SIZE_TOL
            )
            orientations_seen.add(tuple(round(x, 4) for x in parsed["image_orientation_slide"]))
            dim_orgs_seen.add(parsed["dimension_organization_type"])

            prefix = seg_type.lower()
            slide_rec[f"{prefix}_W_seg"] = parsed["W_seg"]
            slide_rec[f"{prefix}_H_seg"] = parsed["H_seg"]
            slide_rec[f"{prefix}_dx_um"] = round(parsed["dx_um"], 4)
            slide_rec[f"{prefix}_dy_um"] = round(parsed["dy_um"], 4)
            slide_rec[f"{prefix}_w_ratio"] = round(w_ratio, 6)
            slide_rec[f"{prefix}_h_ratio"] = round(h_ratio, 6)
            slide_rec[f"{prefix}_pass_5pct"] = bool(ok)
            slide_rec[f"{prefix}_nonzero_frac"] = round(parsed["nonzero_area_fraction"], 6)

            if seg_type == "FRACTIONAL":
                # Quantitative orientation check against saved tissue mask at thumbnail scale
                p_res = cv2.resize(parsed["P_seg"], (tw, th), interpolation=cv2.INTER_NEAREST) > 0
                d_orig = _binary_dice(p_res, mask_bool)
                d_rot180 = _binary_dice(p_res[::-1, ::-1], mask_bool)
                d_fliph = _binary_dice(p_res[:, ::-1], mask_bool)
                d_flipv = _binary_dice(p_res[::-1, :], mask_bool)
                slide_rec["dice_orig"] = round(d_orig, 4)
                slide_rec["dice_rot180"] = round(d_rot180, 4)
                slide_rec["dice_fliph"] = round(d_fliph, 4)
                slide_rec["dice_flipv"] = round(d_flipv, 4)
                if aspect >= 1.35 and n_tiles >= 400 and parsed["nonzero_area_fraction"] >= 0.02:
                    visual_candidates.append((pid, barcode, aspect, n_tiles))

            if not ok:
                failed_slides.append(
                    {"patient_id": pid, "seg_type": seg_type, "w_ratio": w_ratio, "h_ratio": h_ratio}
                )

        records.append(slide_rec)

    df_gate = pd.DataFrame(records)
    df_gate.to_csv(OUT_DIR / "alignment_gate_per_slide.csv", index=False)

    # Select 3 non-square slides deterministically across the sorted candidate list (start, middle, end)
    if len(visual_candidates) < 3:
        visual_picks = [(r["patient_id"], r["slide_barcode"]) for r in records[:3]]
    else:
        idxs = [0, len(visual_candidates) // 2, len(visual_candidates) - 1]
        visual_picks = [(visual_candidates[i][0], visual_candidates[i][1]) for i in idxs]

    png_paths: list[str] = []
    for k, (pid, barcode) in enumerate(visual_picks, 1):
        thumb_rgb = np.asarray(Image.open(THUMB_DIR / f"{pid}_thumb.png").convert("RGB"))
        mask_bool = np.asarray(Image.open(THUMB_DIR / f"{pid}_mask.png")) > 0
        th, tw = mask_bool.shape
        parsed = parse_dicom_seg(TIL_DIR / "FRACTIONAL" / f"{pid}_{barcode}.dcm")
        P_scaled = cv2.resize(parsed["P_seg"], (tw, th), interpolation=cv2.INTER_NEAREST)

        row_g = df_gate[df_gate["patient_id"] == pid].iloc[0]
        fig, axes = plt.subplots(1, 4, figsize=(20.0, 5.2), facecolor="white")
        fig.suptitle(
            f"EXPLORATORY ALIGNMENT GATE — Slide {k}/3: {pid} ({barcode})\n"
            f"WSI physical = {row_g['wsi_w_um']:.0f} x {row_g['wsi_h_um']:.0f} um  |  "
            f"SEG = {int(row_g['fractional_W_seg'])} x {int(row_g['fractional_H_seg'])} @ "
            f"{row_g['fractional_dx_um']:.1f}x{row_g['fractional_dy_um']:.1f} um  |  "
            f"Size ratios: W={row_g['fractional_w_ratio']:.4f}, H={row_g['fractional_h_ratio']:.4f}\n"
            f"Mask-vs-(TIL>0) Dice: orig={row_g['dice_orig']:.3f} vs rot180={row_g['dice_rot180']:.3f}, "
            f"flipH={row_g['dice_fliph']:.3f}, flipV={row_g['dice_flipv']:.3f}",
            fontsize=10.5,
            fontweight="bold",
            y=0.99,
        )

        axes[0].imshow(thumb_rgb)
        axes[0].set_title("H&E Thumbnail", fontsize=10, fontweight="bold")
        axes[0].axis("off")

        axes[1].imshow(mask_bool, cmap="gray")
        axes[1].set_title("Saved CLAM Tissue Mask", fontsize=10, fontweight="bold")
        axes[1].axis("off")

        im2 = axes[2].imshow(P_scaled, cmap="viridis", vmin=0.0, vmax=1.0)
        axes[2].set_title("FRACTIONAL TIL Map (P_seg)\n(AI-derived, not ground truth)", fontsize=9.5, fontweight="bold")
        axes[2].axis("off")
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.02)

        axes[3].imshow(thumb_rgb)
        overlay = np.where(P_scaled > 0.0, P_scaled, np.nan)
        axes[3].imshow(overlay, cmap="magma", vmin=0.0, vmax=1.0, alpha=0.60)
        # Draw tissue mask contour in bright cyan to show exact boundary alignment
        contours, _ = cv2.findContours(mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            pts = cnt.squeeze(1)
            if pts.ndim == 2 and len(pts) >= 3:
                axes[3].plot(pts[:, 0], pts[:, 1], color="#00ffff", linewidth=1.1)
        axes[3].set_title("Overlay: TIL (magma) + Mask Contour (cyan)", fontsize=9.5, fontweight="bold")
        axes[3].axis("off")

        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.87])
        out_png = OUT_DIR / f"alignment_check_slide{k}_{pid}.png"
        assert_writable_path(out_png)
        fig.savefig(out_png, dpi=180)
        plt.close(fig)
        png_paths.append(str(out_png))
        print(
            f"  Saved {out_png.name} | ratios=({row_g['fractional_w_ratio']:.4f}, {row_g['fractional_h_ratio']:.4f}) | "
            f"Dice orig={row_g['dice_orig']:.3f} vs rot180={row_g['dice_rot180']:.3f}, flipH={row_g['dice_fliph']:.3f}, flipV={row_g['dice_flipv']:.3f}",
            flush=True,
        )

    med_orig = float(df_gate["dice_orig"].median())
    med_rot180 = float(df_gate["dice_rot180"].median())
    med_fliph = float(df_gate["dice_fliph"].median())
    med_flipv = float(df_gate["dice_flipv"].median())
    orient_ok = (med_orig > med_rot180) and (med_orig > med_fliph) and (med_orig > med_flipv)
    size_ok = len(failed_slides) == 0
    passed = bool(size_ok and orient_ok)

    gate_report = {
        "passed": passed,
        "size_gate_passed": size_ok,
        "orientation_dice_gate_passed": orient_ok,
        "n_slides_checked": int(len(df_gate)),
        "n_failed_5pct": int(len(failed_slides)),
        "failed_slides": failed_slides,
        "fractional_w_ratio_min_max": [float(df_gate["fractional_w_ratio"].min()), float(df_gate["fractional_w_ratio"].max())],
        "fractional_h_ratio_min_max": [float(df_gate["fractional_h_ratio"].min()), float(df_gate["fractional_h_ratio"].max())],
        "binary_w_ratio_min_max": [float(df_gate["binary_w_ratio"].min()), float(df_gate["binary_w_ratio"].max())],
        "binary_h_ratio_min_max": [float(df_gate["binary_h_ratio"].min()), float(df_gate["binary_h_ratio"].max())],
        "cohort_median_dice_orig": round(med_orig, 4),
        "cohort_median_dice_rot180": round(med_rot180, 4),
        "cohort_median_dice_fliph": round(med_fliph, 4),
        "cohort_median_dice_flipv": round(med_flipv, 4),
        "image_orientations_seen": [list(x) for x in sorted(orientations_seen)],
        "dimension_org_types_seen": sorted(dim_orgs_seen),
        "visual_check_pngs": png_paths,
    }
    report_path = OUT_DIR / "alignment_gate_report.json"
    assert_writable_path(report_path)
    report_path.write_text(json.dumps(gate_report, indent=2), encoding="utf-8")

    print(
        f"[Alignment Gate] passed={passed} (size_ok={size_ok}, orient_ok={orient_ok})\n"
        f"  FRACTIONAL ratios W={gate_report['fractional_w_ratio_min_max']}, H={gate_report['fractional_h_ratio_min_max']}\n"
        f"  Cohort median Dice(TIL>0, mask): orig={med_orig:.4f} vs rot180={med_rot180:.4f}, flipH={med_fliph:.4f}, flipV={med_flipv:.4f}",
        flush=True,
    )
    if not passed:
        raise RuntimeError(f"ALIGNMENT GATE FAILED — STOP. See {report_path}")


# ---------------------------------------------------------------------------
# 8. Exploratory Summary Figure
# ---------------------------------------------------------------------------
def render_summary_figure(df_frac: pd.DataFrame, summary_frac: dict[str, Any], out_stem: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6), facecolor="white")
    fig.suptitle(
        "EXPLORATORY — AI-DERIVED TIL MAPS (NOT PATHOLOGIST GROUND TRUTH)\n"
        "TCGA-HNSC (C = 200, Draw 0, 248 Query Slides): SurvivalICMIL & ABMIL Spatial Alignment with FRACTIONAL TIL Maps",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )

    # Panel A: Per-slide Spearman distributions (ICMIL plain, ICMIL partial, 180-deg null, ABMIL descriptive)
    ax0 = axes[0]
    series_list = [
        ("ICMIL\nPlain ρ", df_frac["icmil_rho_plain"].dropna().to_numpy(), "#1f77b4"),
        ("ICMIL\nPartial ρ", df_frac["icmil_rho_partial"].dropna().to_numpy(), "#2b5c8f"),
        ("180° Rot\nNull ρ", df_frac["rot180_rho_plain"].dropna().to_numpy(), "#999999"),
        ("ABMIL\nPlain ρ\n(desc.)", df_frac["abmil_rho_plain"].dropna().to_numpy(), "#d95f02"),
    ]
    positions = np.arange(len(series_list))
    bp = ax0.boxplot(
        [s[1] for s in series_list],
        positions=positions,
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 2.0},
    )
    for patch, (_, _, col) in zip(bp["boxes"], series_list):
        patch.set_facecolor(col)
        patch.set_alpha(0.55)
    rng_j = np.random.default_rng(MASTER_SEED)
    for pos, (_, vals, col) in zip(positions, series_list):
        jit = rng_j.uniform(-0.14, 0.14, size=len(vals))
        ax0.scatter(pos + jit, vals, s=8, alpha=0.30, color=col, edgecolors="none")
    ax0.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax0.set_xticks(positions)
    ax0.set_xticklabels([s[0] for s in series_list], fontsize=9)
    ax0.set_ylabel("Within-Slide Spearman ρ (vs. FRACTIONAL TIL)", fontsize=9.5)
    ax0.set_title("Within-Slide Tile Alignment (All Evaluable Slides)", fontsize=10, fontweight="bold")
    ax0.grid(axis="y", alpha=0.25)

    # Panel B: Real median rho vs Cross-Slide Null & 180-deg Rotation Null
    ax1 = axes[1]
    m_all = summary_frac["main_all_slides"]
    real_pl = m_all["co_primary_plain_spearman"]["median"]
    real_pa = m_all["co_primary_partial_spearman"]["median"]
    rot_pl = m_all["negative_control_rot180_plain"]["median"]
    xnull = m_all["negative_control_cross_slide_null"]["plain_spearman"]

    labels_b = ["Real Plain\n(ICMIL)", "Real Partial\n(ICMIL)", "180° Rot\nNull", "Cross-Slide\nNull (100p)"]
    vals_b = [real_pl, real_pa, rot_pl, xnull["null_median_of_medians"]]
    lo_b = [
        real_pl - m_all["co_primary_plain_spearman"]["median_ci95"][0],
        real_pa - m_all["co_primary_partial_spearman"]["median_ci95"][0],
        rot_pl - m_all["negative_control_rot180_plain"]["median_ci95"][0],
        xnull["null_median_of_medians"] - xnull["null_p025"],
    ]
    hi_b = [
        m_all["co_primary_plain_spearman"]["median_ci95"][1] - real_pl,
        m_all["co_primary_partial_spearman"]["median_ci95"][1] - real_pa,
        m_all["negative_control_rot180_plain"]["median_ci95"][1] - rot_pl,
        xnull["null_p975"] - xnull["null_median_of_medians"],
    ]
    cols_b = ["#1f77b4", "#2b5c8f", "#999999", "#666666"]
    xb = np.arange(len(labels_b))
    ax1.bar(xb, vals_b, color=cols_b, alpha=0.75, width=0.55)
    ax1.errorbar(xb, vals_b, yerr=[lo_b, hi_b], fmt="none", ecolor="black", capsize=4, linewidth=1.4)
    ax1.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax1.set_xticks(xb)
    ax1.set_xticklabels(labels_b, fontsize=9)
    ax1.set_ylabel("Cohort Median Spearman ρ (95% CI / Null 2.5–97.5%)", fontsize=9.2)
    ax1.set_title("Co-Primary Medians vs. Both Null Controls", fontsize=10, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)

    # Panel C: Slide-level SurvivalICMIL Risk vs Slide Mean TIL Density (no outcomes used)
    ax2 = axes[2]
    m_fin = np.isfinite(df_frac["icmil_risk_frozen"]) & np.isfinite(df_frac["slide_mean_til"])
    ax2.scatter(
        df_frac.loc[m_fin, "slide_mean_til"],
        df_frac.loc[m_fin, "icmil_risk_frozen"],
        s=18,
        alpha=0.55,
        color="#1f77b4",
        edgecolors="white",
        linewidth=0.3,
    )
    sl_res = m_all["secondary_slide_icmil_risk_vs_mean_til"]
    ax2.set_xlabel("Slide Mean FRACTIONAL TIL Density (Post-Filter)", fontsize=9.5)
    ax2.set_ylabel("Frozen SurvivalICMIL Predicted Risk (C=200, Draw 0)", fontsize=9.5)
    ax2.set_title(
        f"Slide-Level Risk vs. Mean TIL (No Outcomes)\n"
        f"Spearman ρ = {sl_res['spearman_rho']:+.3f} [{sl_res['ci95'][0]:+.3f}, {sl_res['ci95'][1]:+.3f}]",
        fontsize=9.5,
        fontweight="bold",
    )
    ax2.grid(alpha=0.25)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.89])
    assert_writable_path(out_stem.with_suffix(".png"))
    fig.savefig(out_stem.with_suffix(".png"), dpi=200)
    fig.savefig(out_stem.with_suffix(".pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# 9. Mode: Single Locked Execution (Part 4 Step 3)
# ---------------------------------------------------------------------------
def run_locked_analysis(device: torch.device) -> None:
    print("=== PART 4 STEP 3: LOCKED HEATMAP-TIL ALIGNMENT ANALYSIS (SINGLE RUN) ===", flush=True)
    t_start = time.perf_counter()
    assert_writable_path(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify alignment gate passed and frozen inputs match SHA-256
    gate_path = OUT_DIR / "alignment_gate_report.json"
    if not gate_path.is_file():
        raise RuntimeError(f"Alignment gate report missing ({gate_path}). Run --mode alignment_gate first.")
    gate_info = json.loads(gate_path.read_text(encoding="utf-8"))
    if not gate_info.get("passed", False):
        raise RuntimeError("Alignment gate did NOT pass. Refusing to run analysis.")

    man_sha = sha256_file(MANIFEST_CSV)
    ckpt_sha = sha256_file(CKPT_4K)
    if man_sha != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError(f"Manifest SHA-256 mismatch: {man_sha} != {EXPECTED_MANIFEST_SHA256}")
    if ckpt_sha != EXPECTED_CKPT_SHA256:
        raise RuntimeError(f"Checkpoint SHA-256 mismatch: {ckpt_sha} != {EXPECTED_CKPT_SHA256}")
    print("[Lock Check] Alignment gate PASSED; manifest and checkpoint SHA-256 verified.", flush=True)

    man, t_all, e_all, ctx_idx, qry_idx, frozen_icmil, frozen_abmil = load_cohort_split()
    all_q_pos = list(range(len(qry_idx)))
    assert len(all_q_pos) == 248, f"Expected 248 query slides, got {len(all_q_pos)}"

    print("[Step 1/4] Loading 448 verified UNI bags...", flush=True)
    store = load_external_bags(man, H5_DIR)
    u_all = store.bag_sums / np.maximum(store.bag_counts[:, None], 1).astype(np.float64)

    print("[Step 2/4] Refitting exact C=200 draw=0 ABMIL for all 248 query slides...", flush=True)
    attn_by_qpos, ab_r, ab_mad = refit_abmil_and_extract_attention(
        store, ctx_idx, t_all[ctx_idx], e_all[ctx_idx], qry_idx, all_q_pos, frozen_abmil, device
    )

    print("[Step 3/4] Computing 50,000-subset SurvivalICMIL contributions & 25k/25k split-half r for all 248 slides...", flush=True)
    ic_res = compute_icmil_attributions_and_reliability(
        store, u_all, ctx_idx, t_all[ctx_idx], e_all[ctx_idx], qry_idx, all_q_pos, frozen_icmil, device, n_subsets=N_SUBSETS
    )

    print("[Step 4/4] Computing tile QC, loading FRACTIONAL & BINARY DICOM-SEG maps, and running locked statistics...", flush=True)
    slide_records: list[dict[str, Any]] = []
    frac_maps: dict[str, dict[str, Any]] = {}
    bin_maps: dict[str, dict[str, Any]] = {}

    for q_pos in all_q_pos:
        g_idx = int(qry_idx[q_pos])
        pid = str(man.loc[g_idx, "patient_id"])
        barcode = str(man.loc[g_idx, "slide_barcode"])
        with h5py.File(H5_DIR / f"{pid}.h5", "r") as hf:
            coords = np.asarray(hf["coords"][:], dtype=np.float64)
            tile_px_l0 = float(hf.attrs["tile_px_l0"])
            mpp_l0 = float(hf.attrs["mpp_l0"])
            sx = float(hf.attrs["level0_to_thumb_scale_x"])
            sy = float(hf.attrs["level0_to_thumb_scale_y"])
        qc = compute_slide_tile_qc(pid, coords, tile_px_l0, sx, sy)
        slide_records.append(
            {
                "q_pos": q_pos,
                "patient_id": pid,
                "slide_barcode": barcode,
                "coords": coords,
                "tile_px_l0": tile_px_l0,
                "mpp_l0": mpp_l0,
                "contrib": ic_res["contrib_by_qpos"][q_pos],
                "attn": attn_by_qpos[q_pos],
                "split_half_r": ic_res["split_r_by_qpos"][q_pos],
                "split_half_rho": ic_res["split_rho_by_qpos"][q_pos],
                "split_half_r_sb": ic_res["split_sb_by_qpos"][q_pos],
                "icmil_risk": float(frozen_icmil[q_pos]),
                "abmil_risk": float(frozen_abmil[q_pos]),
                **qc,
            }
        )
        frac_maps[pid] = parse_dicom_seg(TIL_DIR / "FRACTIONAL" / f"{pid}_{barcode}.dcm")
        bin_maps[pid] = parse_dicom_seg(TIL_DIR / "BINARY" / f"{pid}_{barcode}.dcm")

    df_frac, sum_frac = evaluate_til_maps_pipeline(
        slide_records=slide_records, til_maps_by_pid=frac_maps, label="FRACTIONAL_PRIMARY", seed=MASTER_SEED
    )
    df_bin, sum_bin = evaluate_til_maps_pipeline(
        slide_records=slide_records, til_maps_by_pid=bin_maps, label="BINARY_SENSITIVITY", seed=MASTER_SEED
    )

    df_frac.to_csv(OUT_DIR / "til_alignment_per_slide_fractional.csv", index=False)
    df_bin.to_csv(OUT_DIR / "til_alignment_per_slide_binary.csv", index=False)

    render_summary_figure(df_frac, sum_frac, OUT_DIR / "fig_exploratory_til_alignment")

    full_summary = {
        "disclaimer": "EXPLORATORY — AI-derived TIL maps (TCGA-SBU-TIL-Maps, Stony Brook Inception-V4 2022), NOT pathologist ground truth. Zero survival outcomes used.",
        "cohort": "TCGA-HNSC C=200 draw=0 (248 query slides)",
        "seed": MASTER_SEED,
        "n_subsets": N_SUBSETS,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "manifest_sha256": man_sha,
        "checkpoint_sha256": ckpt_sha,
        "abmil_refit_parity": {"pearson_r": ab_r, "max_abs_diff": ab_mad},
        "icmil_50k_parity": {
            "pearson_r_vs_frozen_ens50": ic_res["parity_r"],
            "max_abs_diff_vs_frozen_ens50": ic_res["parity_max_abs_diff"],
            "gpu_elapsed_sec": round(ic_res["elapsed_sec"], 2),
        },
        "alignment_gate_summary": {
            "passed": gate_info["passed"],
            "n_slides_checked": gate_info["n_slides_checked"],
            "n_failed_5pct": gate_info["n_failed_5pct"],
            "fractional_w_ratio_min_max": gate_info["fractional_w_ratio_min_max"],
            "fractional_h_ratio_min_max": gate_info["fractional_h_ratio_min_max"],
            "cohort_median_dice_orig": gate_info["cohort_median_dice_orig"],
            "cohort_median_dice_rot180": gate_info["cohort_median_dice_rot180"],
            "visual_check_pngs": gate_info["visual_check_pngs"],
        },
        "fractional_primary": sum_frac,
        "binary_sensitivity": sum_bin,
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    (OUT_DIR / "til_alignment_summary.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    print(f"[DONE] Locked analysis complete in {full_summary['total_elapsed_sec']:.1f}s -> {OUT_DIR}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Locked Heatmap-TIL Alignment Pipeline.")
    parser.add_argument("--mode", type=str, required=True, choices=["dry_run", "alignment_gate", "run"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "dry_run":
        run_dry_run(device)
    elif args.mode == "alignment_gate":
        run_alignment_gate()
    elif args.mode == "run":
        run_locked_analysis(device)


if __name__ == "__main__":
    main()
