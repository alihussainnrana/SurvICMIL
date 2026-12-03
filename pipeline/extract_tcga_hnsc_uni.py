"""Sharded TCGA-HNSC UNI (ViT-L/16, 1024-d) feature extraction & sanity-check pipeline.

Implements EXTERNAL_PROTOCOL.md verbatim, matching HANCOCK's CONFIRMED CLAM + UNI
pipeline (verified on HANCOCK CUP PrimaryTumor_HE_484.svs -> med_cos >= 0.999):
  - Tissue segmentation: CLAM HSV saturation channel on downsample~64 thumbnail,
    median blur (mthresh=7), binary threshold (sthresh=8), morphological closing
    (close=4), contour filtering (min tissue area 1.543 mm^2 matching CLAM a_t=100
    at HANCOCK 0.2426 um/px; min hole area 0.247 mm^2 matching a_h=16; max_n_holes=8).
  - Grid origin & tile filtering: CLAM contour bounding-box origin (bx, by) with
    non-overlapping stride = tile_px_l0, four_pt contour check + isWhitePatch(satThresh=5)
    + isBlackPatch(rgbThresh=50).
  - Physical FOV & read level: 496.8 x 496.8 um non-overlapping tiles
    (tile_px_l0 = round(496.8 / mpp_l0): 2048 px at 0.2426 um/px, 1987 px at
    0.25 um/px, 994 px at 0.50 um/px), read at OpenSlide level 0 and resized with
    PIL/torchvision BILINEAR to 448 x 448 px (28 x 28 ViT tokens).
  - Colour normalisation: None (raw H&E + ImageNet RGB normalization only).
  - Encoder: MahmoodLab/UNI (ViT-L/16, 1024-d, init_values=1e-5, dynamic_img_size=True),
    authenticated via os.environ["HF_TOKEN"] or existing local HF cache (never written
    to any file or log).
  - Parallel CPU tile decoding (8-12 workers, each with its own OpenSlide handle) +
    pipelined next-shard gdc-client -n 8 download (TMP/TEMP on D:).
  - Saves a <=2,048 px RGB thumbnail PNG, matching binary tissue mask PNG, and
    level-0-to-thumbnail scale factor for every slide before deleting the raw .svs.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import gc
import json
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np
import openslide
import pandas as pd
import timm
import torch
from PIL import Image
from torchvision import transforms

EVAL_ROOT = Path(__file__).resolve().parents[1]
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from pipeline.paths_config import assert_writable_path
from pipeline.dev_bag_loader import ensure_wsi_dev_memmap

# Confirmed extraction constants (matched on HANCOCK CUP PrimaryTumor_HE_484.svs)
TARGET_FOV_UM = 496.8
TARGET_TILE_PX = 448
SEG_MTHRESH = 7
SEG_STHRESH = 8
SEG_CLOSE = 4
MIN_TISSUE_AREA_MM2 = 1.543  # Equivalent to CLAM a_t=100 at 512 px, 0.242591 um/px
MIN_HOLE_AREA_MM2 = 0.247    # Equivalent to CLAM a_h=16 at 512 px, 0.242591 um/px
MAX_N_HOLES = 8
WHITE_SAT_THRESH = 5.0
BLACK_RGB_THRESH = 50.0
MIN_TISSUE_TILES = 20
MPP_MIN_VALID = 0.10
MPP_MAX_VALID = 1.00
MPP_MAX_ASPECT_DEV = 0.05
DEFAULT_SHARD_SIZE = 25
DEFAULT_NUM_WORKERS = 10


def build_uni_transform() -> transforms.Compose:
    """HANCOCK-confirmed UNI transform (Resize 448 BILINEAR + ToTensor + ImageNet Normalize)."""
    return transforms.Compose(
        [
            transforms.Resize(
                (TARGET_TILE_PX, TARGET_TILE_PX),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def load_uni_model(device: torch.device) -> torch.nn.Module:
    """Load MahmoodLab/UNI ViT-L/16 using HF_TOKEN from environment or existing local HF cache."""
    model = timm.create_model(
        "hf-hub:MahmoodLab/UNI",
        pretrained=True,
        init_values=1e-5,
        dynamic_img_size=True,
    )
    model.eval().to(device)
    return model


def get_valid_mpp(slide: openslide.OpenSlide) -> tuple[float, float] | None:
    """Extract and validate OpenSlide level-0 microns-per-pixel (mpp-x, mpp-y)."""
    try:
        mx = float(slide.properties.get(openslide.PROPERTY_NAME_MPP_X, "nan"))
        my = float(slide.properties.get(openslide.PROPERTY_NAME_MPP_Y, "nan"))
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(mx) and np.isfinite(my)):
        return None
    if not (MPP_MIN_VALID <= mx <= MPP_MAX_VALID and MPP_MIN_VALID <= my <= MPP_MAX_VALID):
        return None
    if abs(mx / my - 1.0) > MPP_MAX_ASPECT_DEV:
        return None
    return mx, my


def segment_tissue_clam(
    slide: openslide.OpenSlide,
    mpp_l0: float,
) -> tuple[list[np.ndarray], list[list[np.ndarray]], float]:
    """CLAM-equivalent HSV saturation tissue segmentation returning level-0 contours and holes."""
    seg_level = slide.get_best_level_for_downsample(64.0)
    ds = float(slide.level_downsamples[seg_level])
    w_s, h_s = slide.level_dimensions[seg_level]
    thumb = np.array(slide.read_region((0, 0), seg_level, (w_s, h_s)).convert("RGB"))
    hsv = cv2.cvtColor(thumb, cv2.COLOR_RGB2HSV)
    sat = cv2.medianBlur(hsv[:, :, 1], SEG_MTHRESH)
    _, mask = cv2.threshold(sat, SEG_STHRESH, 255, cv2.THRESH_BINARY)
    if SEG_CLOSE > 0:
        kernel = np.ones((SEG_CLOSE, SEG_CLOSE), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None or len(contours) == 0:
        return [], [], ds
    hierarchy = np.squeeze(hierarchy, axis=(0,))[:, 2:]

    mpp_seg_mm = (mpp_l0 * ds) / 1000.0
    px_area_mm2 = mpp_seg_mm * mpp_seg_mm
    min_fg_px = MIN_TISSUE_AREA_MM2 / max(px_area_mm2, 1e-12)
    min_hole_px = MIN_HOLE_AREA_MM2 / max(px_area_mm2, 1e-12)

    fg_indices = np.flatnonzero(hierarchy[:, 1] == -1)
    kept_fg: list[np.ndarray] = []
    kept_holes: list[list[np.ndarray]] = []
    for fg_i in fg_indices:
        c = contours[fg_i]
        hole_indices = np.flatnonzero(hierarchy[:, 1] == fg_i)
        hole_areas = [cv2.contourArea(contours[h_i]) for h_i in hole_indices]
        net_area = cv2.contourArea(c) - float(sum(hole_areas))
        if net_area <= 0.0 or net_area < min_fg_px:
            continue
        valid_holes = [
            (contours[h_i], cv2.contourArea(contours[h_i]))
            for h_i in hole_indices
            if cv2.contourArea(contours[h_i]) > min_hole_px
        ]
        valid_holes.sort(key=lambda x: x[1], reverse=True)
        valid_holes = valid_holes[:MAX_N_HOLES]
        kept_fg.append((c.astype(np.float64) * ds).astype(np.int32))
        kept_holes.append([(h_c.astype(np.float64) * ds).astype(np.int32) for h_c, _ in valid_holes])
    return kept_fg, kept_holes, ds


def _point_in_tissue(pt: tuple[float, float], fg: np.ndarray, holes: list[np.ndarray]) -> bool:
    if cv2.pointPolygonTest(fg, pt, False) < 0:
        return False
    for h in holes:
        if cv2.pointPolygonTest(h, pt, False) >= 0:
            return False
    return True


def generate_tile_coords_four_pt(
    slide_w: int,
    slide_h: int,
    tile_px_l0: int,
    fg_contours: list[np.ndarray],
    hole_contours: list[list[np.ndarray]],
) -> np.ndarray:
    """CLAM-exact four_pt non-overlapping tile coordinate generator starting at each
    tissue contour's level-0 bounding-box origin (bx, by), matching HANCOCK's coordinates.
    """
    coords: list[tuple[int, int]] = []
    half = tile_px_l0 * 0.5
    q = tile_px_l0 * 0.25
    seen: set[tuple[int, int]] = set()
    for fg, holes in zip(fg_contours, hole_contours):
        bx, by, bw, bh = cv2.boundingRect(fg)
        x0 = max(0, int(bx))
        y0 = max(0, int(by))
        x1 = min(slide_w - tile_px_l0, bx + bw)
        y1 = min(slide_h - tile_px_l0, by + bh)
        for x in range(x0, x1 + 1, tile_px_l0):
            for y in range(y0, y1 + 1, tile_px_l0):
                if (x, y) in seen:
                    continue
                cx, cy = x + half, y + half
                pts = ((cx - q, cy - q), (cx + q, cy - q), (cx - q, cy + q), (cx + q, cy + q))
                if any(_point_in_tissue(pt, fg, holes) for pt in pts):
                    seen.add((x, y))
                    coords.append((x, y))
    coords.sort()
    return np.asarray(coords, dtype=np.int32)


def is_white_or_black_patch(img_rgb: np.ndarray) -> bool:
    """CLAM isWhitePatch(satThresh=5) and isBlackPatch(rgbThresh=50) artifact filter."""
    if float(np.mean(img_rgb)) < BLACK_RGB_THRESH:
        return True
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    if float(np.mean(hsv[:, :, 1])) < WHITE_SAT_THRESH:
        return True
    return False


@torch.no_grad()
def save_slide_thumbnail_and_mask(
    slide: openslide.OpenSlide,
    fg_contours: list[np.ndarray],
    hole_contours: list[list[np.ndarray]],
    thumb_dir: Path,
    patient_id: str,
    max_side: int = 2048,
) -> dict[str, Any]:
    """Save an RGB thumbnail PNG (longest side <= 2,048 px), matching binary tissue mask PNG,
    and level-0-to-thumbnail scale factor before deleting the raw .svs slide.
    """
    w0, h0 = slide.dimensions
    scale = min(float(max_side) / float(max(w0, h0)), 1.0)
    tw = max(1, int(round(w0 * scale)))
    th = max(1, int(round(h0 * scale)))
    scale_x = float(tw) / float(w0)
    scale_y = float(th) / float(h0)

    read_lvl = 0
    for lvl in range(slide.level_count):
        lw, lh = slide.level_dimensions[lvl]
        if lw >= tw and lh >= th:
            read_lvl = lvl
    lw, lh = slide.level_dimensions[read_lvl]
    thumb_pil = slide.read_region((0, 0), read_lvl, (lw, lh)).convert("RGB")
    if (lw, lh) != (tw, th):
        thumb_pil = thumb_pil.resize((tw, th), Image.Resampling.BILINEAR)

    mask = np.zeros((th, tw), dtype=np.uint8)
    for fg, holes in zip(fg_contours, hole_contours):
        fg_s = np.round(fg.astype(np.float64) * np.array([scale_x, scale_y])).astype(np.int32)
        cv2.drawContours(mask, [fg_s], -1, 255, thickness=-1)
        for h in holes:
            h_s = np.round(h.astype(np.float64) * np.array([scale_x, scale_y])).astype(np.int32)
            cv2.drawContours(mask, [h_s], -1, 0, thickness=-1)

    thumb_dir.mkdir(parents=True, exist_ok=True)
    thumb_path = thumb_dir / f"{patient_id}_thumb.png"
    mask_path = thumb_dir / f"{patient_id}_mask.png"
    thumb_pil.save(thumb_path, format="PNG", optimize=True)
    Image.fromarray(mask, mode="L").save(mask_path, format="PNG", optimize=True)

    return {
        "thumb_path": str(thumb_path),
        "mask_path": str(mask_path),
        "thumb_width": int(tw),
        "thumb_height": int(th),
        "level0_to_thumb_scale_x": round(scale_x, 8),
        "level0_to_thumb_scale_y": round(scale_y, 8),
        "thumb_bytes": int(thumb_path.stat().st_size),
        "mask_bytes": int(mask_path.stat().st_size),
    }


def _read_and_transform_tile(
    svs_path_str: str,
    tls: threading.local,
    open_handles: list[openslide.OpenSlide],
    handles_lock: threading.Lock,
    coord: tuple[int, int],
    tile_px_l0: int,
    tfm: transforms.Compose,
) -> tuple[tuple[int, int], torch.Tensor] | None:
    """Worker function: opens a thread-local OpenSlide handle, reads level-0 tile,
    filters white/black patches, and applies the confirmed BILINEAR 448 UNI transform.
    """
    sl = getattr(tls, "slide", None)
    if sl is None:
        sl = openslide.OpenSlide(svs_path_str)
        tls.slide = sl
        with handles_lock:
            open_handles.append(sl)
    x0, y0 = int(coord[0]), int(coord[1])
    pil_tile = sl.read_region((x0, y0), 0, (tile_px_l0, tile_px_l0)).convert("RGB")
    if is_white_or_black_patch(np.asarray(pil_tile)):
        return None
    return (x0, y0), tfm(pil_tile)


@torch.no_grad()
def extract_single_slide(
    svs_path: Path,
    out_h5_path: Path,
    model: torch.nn.Module,
    tfm: transforms.Compose,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = DEFAULT_NUM_WORKERS,
    thumb_dir: Path | None = None,
    patient_id: str | None = None,
) -> dict[str, Any]:
    """Extract 1024-d UNI features at level 0 (496.8 um -> Resize 448 BILINEAR) for one .svs slide."""
    slide = openslide.OpenSlide(str(svs_path))
    thumb_info: dict[str, Any] = {}
    try:
        mpp_pair = get_valid_mpp(slide)
        if mpp_pair is None:
            return {"status": "excluded_invalid_mpp", "n_tiles": 0}
        mpp_l0 = 0.5 * (mpp_pair[0] + mpp_pair[1])
        tile_px_l0 = int(round(TARGET_FOV_UM / mpp_l0))
        fg_contours, hole_contours, seg_ds = segment_tissue_clam(slide, mpp_l0)
        if not fg_contours:
            return {"status": "excluded_no_tissue", "n_tiles": 0, "mpp_l0": mpp_l0}
        if thumb_dir is not None and patient_id is not None:
            thumb_info = save_slide_thumbnail_and_mask(
                slide, fg_contours, hole_contours, thumb_dir=thumb_dir, patient_id=patient_id, max_side=2048
            )
        w0, h0 = slide.dimensions
        cand_coords = generate_tile_coords_four_pt(w0, h0, tile_px_l0, fg_contours, hole_contours)
    finally:
        slide.close()

    if len(cand_coords) < MIN_TISSUE_TILES:
        return {"status": "excluded_too_few_tiles", "n_tiles": int(len(cand_coords)), "mpp_l0": mpp_l0}

    kept_coords: list[tuple[int, int]] = []
    feat_chunks: list[np.ndarray] = []
    batch_tensors: list[torch.Tensor] = []
    use_bf16 = device.type == "cuda"

    def _flush_batch() -> None:
        if not batch_tensors:
            return
        x = torch.stack(batch_tensors, dim=0).to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            feats = model(x)
        feat_chunks.append(feats.float().cpu().numpy())
        batch_tensors.clear()

    svs_str = str(svs_path)
    coord_list = [(int(x), int(y)) for x, y in cand_coords]

    if num_workers <= 0:
        sl_seq = openslide.OpenSlide(svs_str)
        try:
            for x0, y0 in coord_list:
                pil_tile = sl_seq.read_region((x0, y0), 0, (tile_px_l0, tile_px_l0)).convert("RGB")
                if is_white_or_black_patch(np.asarray(pil_tile)):
                    continue
                kept_coords.append((x0, y0))
                batch_tensors.append(tfm(pil_tile))
                if len(batch_tensors) >= batch_size:
                    _flush_batch()
            _flush_batch()
        finally:
            sl_seq.close()
    else:
        tls = threading.local()
        open_handles: list[openslide.OpenSlide] = []
        handles_lock = threading.Lock()
        try:
            with ThreadPoolExecutor(max_workers=int(num_workers)) as pool:
                # Process in bounded chunks to keep RAM usage low while saturating CPU & GPU
                chunk_size = max(batch_size * 4, int(num_workers) * 8)
                for c0 in range(0, len(coord_list), chunk_size):
                    sub_coords = coord_list[c0 : c0 + chunk_size]
                    results = list(
                        pool.map(
                            lambda c: _read_and_transform_tile(
                                svs_str, tls, open_handles, handles_lock, c, tile_px_l0, tfm
                            ),
                            sub_coords,
                        )
                    )
                    for item in results:
                        if item is None:
                            continue
                        kept_coords.append(item[0])
                        batch_tensors.append(item[1])
                        if len(batch_tensors) >= batch_size:
                            _flush_batch()
                _flush_batch()
        finally:
            for h in open_handles:
                try:
                    h.close()
                except Exception:
                    pass

    if len(kept_coords) < MIN_TISSUE_TILES:
        return {"status": "excluded_too_few_tiles", "n_tiles": int(len(kept_coords)), "mpp_l0": mpp_l0}

    feats_np = np.concatenate(feat_chunks, axis=0).astype(np.float32)
    coords_np = np.asarray(kept_coords, dtype=np.int32)
    if feats_np.shape != (len(kept_coords), 1024) or not np.all(np.isfinite(feats_np)):
        raise RuntimeError(f"Non-finite or malformed UNI features extracted for {svs_path.name}")

    tmp_h5 = out_h5_path.with_suffix(".h5.tmp")
    with h5py.File(tmp_h5, "w") as hf:
        hf.create_dataset("features", data=feats_np, dtype="float32")
        hf.create_dataset("coords", data=coords_np, dtype="int32")
        hf.attrs["encoder"] = "MahmoodLab/UNI"
        hf.attrs["target_tile_px"] = int(TARGET_TILE_PX)
        hf.attrs["mpp_l0"] = float(mpp_l0)
        hf.attrs["tile_px_l0"] = int(tile_px_l0)
        hf.attrs["read_level"] = 0
        hf.attrs["read_downsample"] = 1.0
        hf.attrs["tile_px_read_level"] = int(tile_px_l0)
        hf.attrs["seg_downsample"] = float(seg_ds)
        hf.attrs["fov_um_actual"] = float(tile_px_l0 * mpp_l0)
        if thumb_info:
            hf.attrs["thumb_width"] = int(thumb_info["thumb_width"])
            hf.attrs["thumb_height"] = int(thumb_info["thumb_height"])
            hf.attrs["level0_to_thumb_scale_x"] = float(thumb_info["level0_to_thumb_scale_x"])
            hf.attrs["level0_to_thumb_scale_y"] = float(thumb_info["level0_to_thumb_scale_y"])
    tmp_h5.replace(out_h5_path)

    res: dict[str, Any] = {
        "status": "ok",
        "n_tiles": int(len(kept_coords)),
        "mpp_l0": round(float(mpp_l0), 6),
        "tile_px_l0": int(tile_px_l0),
        "read_level": 0,
        "tile_px_read_level": int(tile_px_l0),
        "fov_um_actual": round(float(tile_px_l0 * mpp_l0), 2),
    }
    res.update(thumb_info)
    return res


def _load_hancock_ref_stats(work_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load HANCOCK dev per-feature mean, std, and tile counts from D: reference_stats
    (no E: drive dependency during extraction), falling back to dev memmap if absent.
    """
    candidates: list[Path] = []
    if work_dir is not None:
        candidates.append(work_dir / "reference_stats" / "hancock_dev_uni_ref_stats.npz")
    candidates.append(EVAL_ROOT / "external_tcga_hnsc" / "reference_stats" / "hancock_dev_uni_ref_stats.npz")
    for p in candidates:
        if p.is_file():
            z = np.load(p)
            return (
                np.asarray(z["h_mean"], dtype=np.float64),
                np.asarray(z["h_std"], dtype=np.float64),
                np.asarray(z["h_counts"], dtype=np.int64),
            )
    hancock_dev = ensure_wsi_dev_memmap(EVAL_ROOT)
    h_counts = np.asarray(hancock_dev.bag_counts, dtype=np.int64)
    h_tot = float(h_counts.sum())
    h_mean = hancock_dev.bag_sums.sum(axis=0) / h_tot
    h_std = np.sqrt(np.maximum(hancock_dev.bag_sq_sums.sum(axis=0) / h_tot - h_mean**2, 0.0))
    return h_mean, h_std, h_counts


def check_h5_set_against_hancock(
    h5_paths: list[Path],
    h_mean: np.ndarray,
    h_std: np.ndarray,
    h_counts: np.ndarray,
    out_json: Path,
    total_attempted_slides: int | None = None,
    label: str = "cohort",
    min_std_r: float = 0.85,
) -> dict[str, Any]:
    """Run the approved EXTERNAL_PROTOCOL.md sanity checks on a set of extracted .h5 bags
    against HANCOCK dev (565 slides):
      - std-vector Pearson r vs HANCOCK dev >= min_std_r (0.75 per-shard gross check; 0.85 whole-cohort review)
      - median tiles/slide in [100, 15000]
      - 0 non-finite bags
      - 0 zero-variance dimensions
      - < 10% of slides failing QC
    """
    counts: list[int] = []
    sums = np.zeros(1024, dtype=np.float64)
    sq_sums = np.zeros(1024, dtype=np.float64)
    n_nonfinite_bags = 0

    for fp in h5_paths:
        with h5py.File(fp, "r") as hf:
            arr = np.asarray(hf["features"][:], dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            n_nonfinite_bags += 1
        counts.append(int(arr.shape[0]))
        sums += np.sum(arr, axis=0)
        sq_sums += np.sum(np.square(arr), axis=0)

    cnts = np.asarray(counts, dtype=np.int64)
    tot = float(cnts.sum())
    t_mean = sums / max(tot, 1.0)
    t_std = np.sqrt(np.maximum(sq_sums / max(tot, 1.0) - t_mean**2, 0.0))
    n_zero_var = int(np.sum(t_std <= 1e-8))
    mean_corr = float(np.corrcoef(h_mean, t_mean)[0, 1]) if len(cnts) > 0 else float("nan")
    std_corr = float(np.corrcoef(h_std, t_std)[0, 1]) if len(cnts) > 0 else float("nan")

    med_tiles = float(np.median(cnts)) if len(cnts) > 0 else 0.0
    med_std = float(np.median(t_std)) if len(cnts) > 0 else 0.0
    fail_rate = (
        float(1.0 - len(cnts) / float(total_attempted_slides))
        if total_attempted_slides and total_attempted_slides > 0
        else 0.0
    )

    flags: list[str] = []
    if not np.isfinite(std_corr) or std_corr < min_std_r:
        flags.append(f"SERIOUS_MISMATCH [{label}]: std-vector Pearson r={std_corr:.4f} < {min_std_r:.2f} vs HANCOCK dev")
    if med_tiles < 100.0 or med_tiles > 15000.0:
        flags.append(f"SERIOUS_MISMATCH [{label}]: median tiles/slide={med_tiles:.1f} outside [100, 15000]")
    if fail_rate >= 0.10:
        flags.append(f"SERIOUS_MISMATCH [{label}]: slide QC failure rate={fail_rate:.3f} >= 0.10")
    if n_nonfinite_bags > 0:
        flags.append(f"SERIOUS_MISMATCH [{label}]: n_nonfinite_bags={n_nonfinite_bags} > 0")
    if n_zero_var > 0:
        flags.append(f"SERIOUS_MISMATCH [{label}]: n_zero_var_dims={n_zero_var} > 0")

    report = {
        "label": label,
        "n_slides_checked": int(len(cnts)),
        "total_attempted_slides": int(total_attempted_slides) if total_attempted_slides is not None else int(len(cnts)),
        "qc_fail_rate": round(fail_rate, 6),
        "total_patches": int(cnts.sum()) if len(cnts) > 0 else 0,
        "tcga_hnsc_tiles_per_slide": {
            "min": int(cnts.min()) if len(cnts) > 0 else 0,
            "p5": round(float(np.percentile(cnts, 5)), 1) if len(cnts) > 0 else 0.0,
            "median": round(med_tiles, 1),
            "p95": round(float(np.percentile(cnts, 95)), 1) if len(cnts) > 0 else 0.0,
            "max": int(cnts.max()) if len(cnts) > 0 else 0,
        },
        "hancock_dev_tiles_per_slide": {
            "min": int(h_counts.min()),
            "median": round(float(np.median(h_counts)), 1),
            "max": int(h_counts.max()),
        },
        "tcga_hnsc_per_feature_mean": {
            "min": round(float(t_mean.min()), 4),
            "median": round(float(np.median(t_mean)), 4),
            "max": round(float(t_mean.max()), 4),
        },
        "tcga_hnsc_per_feature_std": {
            "min": round(float(t_std.min()), 4),
            "median": round(med_std, 4),
            "max": round(float(t_std.max()), 4),
        },
        "hancock_dev_per_feature_std_median": round(float(np.median(h_std)), 4),
        "pearson_r_global_mean_vs_hancock_dev": round(mean_corr, 6),
        "pearson_r_global_std_vs_hancock_dev": round(std_corr, 6),
        "n_nonfinite_bags": n_nonfinite_bags,
        "n_zero_var_dims": n_zero_var,
        "serious_mismatch_flags": flags,
        "passed": len(flags) == 0,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    assert_writable_path(out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if flags:
        raise RuntimeError(
            f"Feature sanity check [{label}] triggered serious-mismatch stop gat<READONLY_DATA_ROOT>" + "\n".join(flags)
        )
    return report


def run_feature_sanity_check(
    manifest_csv: Path,
    h5_dir: Path,
    out_json: Path,
    total_attempted_slides: int | None = None,
) -> dict[str, Any]:
    """Compare extracted TCGA-HNSC UNI features against HANCOCK dev (565 slides)
    and enforce pre-defined serious-mismatch stop gates before any evaluation.
    """
    h_mean, h_std, h_counts = _load_hancock_ref_stats(work_dir=h5_dir.parent)

    df = pd.read_csv(manifest_csv)
    h5_paths = [
        Path(row.h5_path) if hasattr(row, "h5_path") and pd.notna(row.h5_path) else (h5_dir / f"{row.patient_id}.h5")
        for row in df.itertuples(index=False)
    ]
    return check_h5_set_against_hancock(
        h5_paths=h5_paths,
        h_mean=h_mean,
        h_std=h_std,
        h_counts=h_counts,
        out_json=out_json,
        total_attempted_slides=total_attempted_slides,
        label="whole_cohort",
        min_std_r=0.85,
    )


def _launch_shard_download(
    gdc_client_bin: Path,
    pending_rows: list[Any],
    shard_idx: int,
    tmp_dir: Path,
    dl_env: dict[str, str],
) -> tuple[subprocess.Popen[Any], Path, int, float]:
    shard_dir = tmp_dir / f"shard_{shard_idx:02d}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_manifest = shard_dir / f"manifest_shard_{shard_idx:02d}.txt"
    pd.DataFrame(pending_rows)[["id", "filename", "md5", "size", "state"]].to_csv(
        shard_manifest, sep="\t", index=False
    )
    shard_bytes = int(sum(int(r.size) for r in pending_rows))
    print(
        f"[Shard {shard_idx + 1}] Launching gdc-client -n 8 for {len(pending_rows)} slides ({shard_bytes / 1e9:.2f} GB)...",
        flush=True,
    )
    t_dl0 = time.perf_counter()
    proc = subprocess.Popen(
        [str(gdc_client_bin), "download", "-n", "8", "-m", str(shard_manifest), "-d", str(shard_dir)],
        env=dl_env,
    )
    return proc, shard_dir, shard_bytes, t_dl0


def run_sharded_extraction(
    gdc_manifest_tsv: Path,
    gdc_client_bin: Path,
    work_dir: Path,
    shard_size: int = DEFAULT_SHARD_SIZE,
    batch_size: int = 64,
    num_workers: int = DEFAULT_NUM_WORKERS,
    max_shards: int | None = None,
) -> None:
    """Download 25 .svs slides per shard (pipelining next shard download while current
    shard extracts on GPU), extract 496.8 um -> 448x448 UNI .h5 + thumbnails/masks,
    then delete raw .svs files immediately.
    """
    work_dir = assert_writable_path(work_dir)
    h5_dir = assert_writable_path(work_dir / "features_h5")
    thumb_dir = assert_writable_path(work_dir / "thumbnails")
    tmp_dir = assert_writable_path(work_dir / "tmp_shard")
    gdc_tmp_dir = assert_writable_path(tmp_dir / "_gdc_tmp")
    h5_dir.mkdir(parents=True, exist_ok=True)
    thumb_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    gdc_tmp_dir.mkdir(parents=True, exist_ok=True)
    dl_env = {**os.environ, "TMP": str(gdc_tmp_dir), "TEMP": str(gdc_tmp_dir)}

    gdc_df = pd.read_csv(gdc_manifest_tsv, sep="\t")
    req = {"id", "filename", "md5", "size", "state", "patient_id"}
    if not req.issubset(gdc_df.columns):
        raise ValueError(f"GDC manifest missing required columns {req}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_uni_model(device)
    tfm = build_uni_transform()

    # Load HANCOCK dev reference stats once from D: for automatic per-shard sanity checks (E: not required)
    h_mean, h_std, h_counts = _load_hancock_ref_stats(work_dir=work_dir)
    shard_checks_dir = assert_writable_path(work_dir / "shard_checks")
    shard_checks_dir.mkdir(parents=True, exist_ok=True)

    log_path = work_dir / "extraction_qc_log.csv"
    log_rows: list[dict[str, Any]] = pd.read_csv(log_path).to_dict("records") if log_path.is_file() else []
    done_pids = {str(r["patient_id"]) for r in log_rows}
    shard_stats_path = work_dir / "shard_download_stats.json"
    shard_stats: list[dict[str, Any]] = (
        json.loads(shard_stats_path.read_text(encoding="utf-8")) if shard_stats_path.is_file() else []
    )

    # Build queue of pending shards up to max_shards
    shard_queue: list[tuple[int, list[Any]]] = []
    for start in range(0, len(gdc_df), shard_size):
        shard_idx = start // shard_size
        shard_df = gdc_df.iloc[start : start + shard_size].copy()
        pending_rows = [
            r
            for r in shard_df.itertuples(index=False)
            if str(r.patient_id) not in done_pids and not (h5_dir / f"{r.patient_id}.h5").is_file()
        ]
        if pending_rows:
            shard_queue.append((shard_idx, pending_rows))
        if max_shards is not None and len(shard_queue) >= max_shards:
            break

    if not shard_queue:
        print("[Extract] No pending shards to process.", flush=True)
        return

    # Kick off download for first shard in queue
    next_dl: tuple[subprocess.Popen[Any], Path, int, float] | None = _launch_shard_download(
        gdc_client_bin, shard_queue[0][1], shard_queue[0][0], tmp_dir, dl_env
    )

    for q_pos, (shard_idx, pending_rows) in enumerate(shard_queue):
        assert next_dl is not None
        proc, shard_dir, shard_bytes, t_dl0 = next_dl
        rc = proc.wait()
        if rc != 0:
            raise subprocess.CalledProcessError(rc, proc.args)
        dl_sec = float(time.perf_counter() - t_dl0)
        dl_mbps = (shard_bytes / 1e6) / max(dl_sec, 1e-6)
        print(
            f"[Shard {shard_idx + 1}] Download complete in {dl_sec:.1f}s ({dl_mbps:.2f} MB/s). Extracting UNI ({num_workers} CPU workers)...",
            flush=True,
        )

        # Pipeline: start downloading shard q_pos + 1 while extracting shard q_pos
        if q_pos + 1 < len(shard_queue):
            n_idx, n_rows = shard_queue[q_pos + 1]
            next_dl = _launch_shard_download(gdc_client_bin, n_rows, n_idx, tmp_dir, dl_env)
        else:
            next_dl = None

        t_ext0 = time.perf_counter()
        shard_ok_h5s: list[Path] = []
        for r in pending_rows:
            svs_path = shard_dir / str(r.id) / str(r.filename)
            out_h5 = h5_dir / f"{r.patient_id}.h5"
            t0 = time.perf_counter()
            info = extract_single_slide(
                svs_path,
                out_h5,
                model,
                tfm,
                device,
                batch_size=batch_size,
                num_workers=num_workers,
                thumb_dir=thumb_dir,
                patient_id=str(r.patient_id),
            )
            info["shard_idx"] = int(shard_idx + 1)
            info["patient_id"] = str(r.patient_id)
            info["file_id"] = str(r.id)
            info["filename"] = str(r.filename)
            info["svs_bytes"] = int(r.size)
            info["extract_sec"] = round(float(time.perf_counter() - t0), 2)
            log_rows.append(info)
            done_pids.add(str(r.patient_id))
            if info.get("status") == "ok" and out_h5.is_file():
                shard_ok_h5s.append(out_h5)
            shutil.rmtree(shard_dir / str(r.id), ignore_errors=True)
            print(
                f"  [{r.patient_id}] status={info['status']} tiles={info['n_tiles']} ({info['extract_sec']:.1f}s)",
                flush=True,
            )

        ext_sec = float(time.perf_counter() - t_ext0)
        shutil.rmtree(shard_dir, ignore_errors=True)
        shard_stats.append(
            {
                "shard_idx": int(shard_idx + 1),
                "n_slides": int(len(pending_rows)),
                "download_bytes": shard_bytes,
                "download_sec": round(dl_sec, 2),
                "download_mb_per_sec": round(dl_mbps, 3),
                "extract_total_sec": round(ext_sec, 2),
                "num_workers": int(num_workers),
            }
        )
        pd.DataFrame(log_rows).to_csv(log_path, index=False)
        shard_stats_path.write_text(json.dumps(shard_stats, indent=2), encoding="utf-8")

        # Automatic per-shard sanity check (gross-failure threshold min_std_r=0.75; terminate bg download on failure)
        try:
            chk_rep = check_h5_set_against_hancock(
                h5_paths=shard_ok_h5s,
                h_mean=h_mean,
                h_std=h_std,
                h_counts=h_counts,
                out_json=shard_checks_dir / f"shard_{shard_idx + 1:02d}_sanity.json",
                total_attempted_slides=len(pending_rows),
                label=f"shard_{shard_idx + 1:02d}",
                min_std_r=0.75,
            )
            print(
                f"[Shard {shard_idx + 1}] Sanity check PASSED: ok={chk_rep['n_slides_checked']}/{len(pending_rows)}, "
                f"med_tiles={chk_rep['tcga_hnsc_tiles_per_slide']['median']}, "
                f"std_r={chk_rep['pearson_r_global_std_vs_hancock_dev']:.4f}, "
                f"mean_r={chk_rep['pearson_r_global_mean_vs_hancock_dev']:.4f}",
                flush=True,
            )
        except Exception:
            if next_dl is not None:
                try:
                    next_dl[0].terminate()
                except Exception:
                    pass
            raise

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="TCGA-HNSC UNI extraction and feature sanity check.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract", help="Run sharded gdc-client download -> UNI extract -> delete.")
    p_ext.add_argument("--gdc-manifest", type=Path, required=True)
    p_ext.add_argument("--gdc-client", type=Path, required=True)
    p_ext.add_argument("--work-dir", type=Path, required=True)
    p_ext.add_argument("--shard-size", type=int, default=DEFAULT_SHARD_SIZE)
    p_ext.add_argument("--batch-size", type=int, default=64)
    p_ext.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    p_ext.add_argument("--max-shards", type=int, default=None)

    p_chk = sub.add_parser("sanity-check", help="Run post-extraction feature sanity check vs HANCOCK dev.")
    p_chk.add_argument("--manifest-csv", type=Path, required=True)
    p_chk.add_argument("--h5-dir", type=Path, required=True)
    p_chk.add_argument("--out-json", type=Path, required=True)
    p_chk.add_argument("--total-attempted", type=int, default=None)

    args = parser.parse_args()
    if args.cmd == "extract":
        run_sharded_extraction(
            gdc_manifest_tsv=args.gdc_manifest,
            gdc_client_bin=args.gdc_client,
            work_dir=args.work_dir,
            shard_size=args.shard_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_shards=args.max_shards,
        )
    elif args.cmd == "sanity-check":
        rep = run_feature_sanity_check(
            manifest_csv=args.manifest_csv,
            h5_dir=args.h5_dir,
            out_json=args.out_json,
            total_attempted_slides=args.total_attempted,
        )
        print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
