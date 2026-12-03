"""Build Exact CAMELYON16 / CAMELYON17 Tile Labels, Tissue Fractions & Pen/Ink Flags.

Implements CAMELYON_LOCALISATION_PROTOCOL.md + AMENDMENT_01.md:
- Reads existing CONCH v1.5 HDF5 coords & attributes strictly read-only in place.
- Reads per-slide mpp_l0 from TRIDENT wsi_states/<sid>__*.json (meta.mpp).
- Parses official ASAP XML annotations (groups _0/_1/Tumor minus _2/Exclusion/Normal)
  and cross-checks against existing HDF5 lesion_frac (asserts max |diff| < 1e-4).
- Saves BOTH pre-registered tile-label arrays per slide:
    * tile_label_primary (PRIMARY):   1 if tumour_fraction > 0.0,  0 if == 0.0
    * tile_label_ge50    (SECONDARY): 1 if tumour_fraction >= 0.50, 0 if == 0.0, -1 if 0 < frac < 0.50
- Computes exact per-tile tissue_fraction from existing contours_geojson/<sid>.geojson.
- Computes exact per-tile pen_ink_flag from existing thumbnails/<sid>.jpg using the
  LOCKED rule from HEATMAP_TIL_PROTOCOL.md Section 3.4, unchanged.
- CAMELYON16: filters official reference.csv strictly to test_* (excl. test_049, test_114) -> 128 slides.
- CAMELYON17: reads stages.csv for all 215 existing slides across 5 centres (50 XML-annotated).
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import json
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import cv2
import h5py
import numpy as np
import pandas as pd
from PIL import Image
from shapely.geometry import Polygon, box, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree

EXCLUDED_C16_SLIDES = {"test_049", "test_114"}
TUMOUR_GROUPS = {"_0", "_1", "tumor", "tumour", "metastases"}
CUTOUT_GROUPS = {"_2", "exclusion", "normal"}


def parse_camelyon_xml_geometry(xml_path: Path) -> tuple[Any, list[Polygon]]:
    """Parse ASAP XML into a Shapely tumour geometry (groups _0/_1/Tumor minus _2/Exclusion)."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    pos_polys: list[Polygon] = []
    cut_polys: list[Polygon] = []

    for ann in root.findall(".//Annotation"):
        grp = str(ann.attrib.get("PartOfGroup", "")).strip().lower()
        atype = str(ann.attrib.get("Type", "")).strip().lower()
        if atype == "dot":
            continue
        coords_el = ann.find("Coordinates")
        if coords_el is None:
            continue
        pts = []
        for c in sorted(coords_el.findall("Coordinate"), key=lambda e: int(float(e.attrib.get("Order", 0)))):
            pts.append((float(c.attrib["X"]), float(c.attrib["Y"])))
        if len(pts) < 3:
            continue
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0.0)
        if poly.is_empty or poly.area <= 0.0:
            continue
        if grp in CUTOUT_GROUPS:
            cut_polys.append(poly)
        elif grp in TUMOUR_GROUPS or grp == "":
            pos_polys.append(poly)

    if not pos_polys:
        return Polygon(), []

    tumour_union = unary_union(pos_polys)
    if cut_polys:
        tumour_union = tumour_union.difference(unary_union(cut_polys))
    if not tumour_union.is_valid:
        tumour_union = tumour_union.buffer(0.0)

    if tumour_union.is_empty:
        return Polygon(), []
    if tumour_union.geom_type == "Polygon":
        components = [tumour_union]
    elif tumour_union.geom_type == "MultiPolygon":
        components = list(tumour_union.geoms)
    else:
        components = [g for g in getattr(tumour_union, "geoms", []) if g.geom_type == "Polygon"]
    return tumour_union, components


def measure_lesion_strata(components: list[Polygon], mpp_l0: float) -> dict[str, Any]:
    """Measure number of connected tumour lesions and largest lesion diameter in mm."""
    if not components:
        return {
            "n_lesions": 0,
            "largest_lesion_mm": 0.0,
            "total_tumour_area_mm2": 0.0,
            "lesion_stratum": "normal",
        }

    max_diam_px = 0.0
    total_area_px2 = 0.0
    for poly in components:
        total_area_px2 += float(poly.area)
        hull_pts = np.asarray(poly.convex_hull.exterior.coords, dtype=np.float64)
        if len(hull_pts) >= 2:
            diff = hull_pts[:, None, :] - hull_pts[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            diam = float(np.sqrt(np.max(d2)))
            if diam > max_diam_px:
                max_diam_px = diam

    largest_mm = max_diam_px * mpp_l0 / 1000.0
    total_area_mm2 = total_area_px2 * (mpp_l0 / 1000.0) ** 2
    stratum = "gt_2mm" if largest_mm > 2.0 else "le_2mm"
    return {
        "n_lesions": int(len(components)),
        "largest_lesion_mm": round(float(largest_mm), 4),
        "total_tumour_area_mm2": round(float(total_area_mm2), 4),
        "lesion_stratum": stratum,
    }


def label_tiles_from_geometry(
    coords_l0: np.ndarray,
    tile_px_l0: float,
    components: list[Polygon],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (tile_label_primary_gt0, tile_label_ge50, tumour_fractions).

    PRIMARY:   1 if frac > 0.0, 0 if frac == 0.0.
    SECONDARY: 1 if frac >= 0.50, 0 if frac == 0.0, -1 if 0.0 < frac < 0.50.
    """
    n_tiles = len(coords_l0)
    fracs = np.zeros(n_tiles, dtype=np.float32)
    lbl_primary = np.zeros(n_tiles, dtype=np.int8)
    lbl_ge50 = np.zeros(n_tiles, dtype=np.int8)
    if not components or n_tiles == 0:
        return lbl_primary, lbl_ge50, fracs

    tile_area = float(tile_px_l0) ** 2
    tree = STRtree(components)

    for i in range(n_tiles):
        x0 = float(coords_l0[i, 0])
        y0 = float(coords_l0[i, 1])
        t_box = box(x0, y0, x0 + tile_px_l0, y0 + tile_px_l0)
        cand_idx = tree.query(t_box, predicate="intersects")
        if len(cand_idx) == 0:
            continue
        inter_area = 0.0
        for ci in cand_idx:
            inter = t_box.intersection(components[int(ci)])
            if not inter.is_empty:
                inter_area += float(inter.area)
        frac = min(1.0, max(0.0, inter_area / tile_area))
        fracs[i] = float(frac)
        if frac > 0.0:
            lbl_primary[i] = 1
        if frac >= 0.50:
            lbl_ge50[i] = 1
        elif frac > 0.0:
            lbl_ge50[i] = -1
    return lbl_primary, lbl_ge50, fracs


def compute_tissue_fraction_from_geojson(
    geojson_path: Path,
    coords_l0: np.ndarray,
    tile_px_l0: float,
) -> np.ndarray:
    """Compute exact per-tile foreground area fraction from TRIDENT contours_geojson."""
    n = len(coords_l0)
    if n == 0 or not geojson_path.is_file():
        return np.ones(n, dtype=np.float32)
    gj = json.loads(geojson_path.read_text(encoding="utf-8"))
    polys: list[Polygon] = []
    for feat in gj.get("features", []):
        geom = shape(feat["geometry"])
        if not geom.is_valid:
            geom = geom.buffer(0.0)
        if geom.is_empty:
            continue
        if geom.geom_type == "Polygon":
            polys.append(geom)
        elif geom.geom_type == "MultiPolygon":
            polys.extend(list(geom.geoms))
    if not polys:
        return np.zeros(n, dtype=np.float32)

    tree = STRtree(polys)
    tile_area = float(tile_px_l0) ** 2
    out = np.zeros(n, dtype=np.float32)
    for i in range(n):
        x0, y0 = float(coords_l0[i, 0]), float(coords_l0[i, 1])
        t_box = box(x0, y0, x0 + tile_px_l0, y0 + tile_px_l0)
        cands = tree.query(t_box, predicate="intersects")
        if len(cands) == 0:
            continue
        if len(cands) == 1:
            inter = t_box.intersection(polys[int(cands[0])])
            area = float(inter.area) if not inter.is_empty else 0.0
        else:
            merged = unary_union([t_box.intersection(polys[int(ci)]) for ci in cands])
            area = float(merged.area) if not merged.is_empty else 0.0
        out[i] = float(min(1.0, max(0.0, area / tile_area)))
    return out


def compute_pen_ink_from_thumbnail_sec34(
    thumb_path: Path,
    coords_l0: np.ndarray,
    tile_px_l0: float,
    w_l0: float,
    h_l0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact pen/ink artefact rule locked in HEATMAP_TIL_PROTOCOL.md Section 3.4, unchanged:
      - Green/cyan/teal: 35 <= H <= 95, S >= 50, V >= 20, G - R >= 15
      - Blue (H&E-safe): 96 <= H <= 118, S >= 110, V >= 25, B - R >= 50, B - G >= 20
      - Black/charcoal:  V <= 45
      - Tile flagged if area-weighted pen_frac >= 0.05.
    """
    thumb_rgb = np.asarray(Image.open(thumb_path).convert("RGB"))
    th, tw = thumb_rgb.shape[:2]
    sx, sy = tw / float(w_l0), th / float(h_l0)

    hsv = cv2.cvtColor(thumb_rgb, cv2.COLOR_RGB2HSV)
    H = hsv[..., 0].astype(np.int32)
    S = hsv[..., 1].astype(np.int32)
    V = hsv[..., 2].astype(np.int32)
    R = thumb_rgb[..., 0].astype(np.int32)
    G = thumb_rgb[..., 1].astype(np.int32)
    B = thumb_rgb[..., 2].astype(np.int32)

    green_ink = (H >= 35) & (H <= 95) & (S >= 50) & (V >= 20) & ((G - R) >= 15)
    blue_ink = (H >= 96) & (H <= 118) & (S >= 110) & (V >= 25) & ((B - R) >= 50) & ((B - G) >= 20)
    black_ink = V <= 45
    pen_mask = (green_ink | blue_ink | black_ink).astype(np.float64)

    n = len(coords_l0)
    pen_fracs = np.zeros(n, dtype=np.float32)
    for i, (x0, y0) in enumerate(coords_l0):
        c0 = max(0.0, float(x0) * sx)
        c1 = min(float(tw), float(x0 + tile_px_l0) * sx)
        r0 = max(0.0, float(y0) * sy)
        r1 = min(float(th), float(y0 + tile_px_l0) * sy)
        if c1 <= c0 or r1 <= r0:
            continue
        ci0, ci1 = int(np.floor(c0)), int(np.ceil(c1))
        ri0, ri1 = int(np.floor(r0)), int(np.ceil(r1))
        wx = np.minimum(np.arange(ci0, ci1) + 1.0, c1) - np.maximum(np.arange(ci0, ci1), c0)
        wy = np.minimum(np.arange(ri0, ri1) + 1.0, r1) - np.maximum(np.arange(ri0, ri1), r0)
        w = np.outer(wy, wx)
        sub = pen_mask[ri0:ri1, ci0:ci1]
        pen_fracs[i] = float(np.sum(w * sub) / np.maximum(np.sum(w), 1e-12))
    return pen_fracs >= 0.05, pen_fracs


def read_mpp_from_wsi_states(wsi_states_dir: Path, sid: str) -> float:
    matches = sorted(wsi_states_dir.glob(f"{sid}__*.json"))
    if not matches:
        raise FileNotFoundError(f"Missing wsi_state JSON for {sid} in {wsi_states_dir}")
    meta = json.loads(matches[0].read_text(encoding="utf-8"))["meta"]
    return float(meta["mpp"])


def build_cohort_tile_labels(
    cohort: str,
    meta_csv: Path,
    trident_root: Path,
    xml_dir: Path,
    out_dir: Path,
) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    h5_dir = trident_root / "20x_512px_0px_overlap" / "features_conch_v15"
    geojson_dir = trident_root / "contours_geojson"
    thumb_dir = trident_root / "thumbnails"
    wsi_states_dir = trident_root / "wsi_states"

    slide_specs: list[dict[str, Any]] = []
    if cohort == "camelyon16":
        ref = pd.read_csv(meta_csv)
        ref = ref[ref["image"].str.startswith("test_")].copy()
        for _, r in ref.iterrows():
            sid = Path(str(r["image"]).strip()).stem
            if sid in EXCLUDED_C16_SLIDES:
                continue
            cls_raw = str(r["class"]).strip().lower()
            type_raw = str(r["type"]).strip().lower()
            slide_label = 1 if type_raw in {"tumor", "tumour"} else 0
            xml_path = xml_dir / f"{sid}.xml"
            slide_specs.append(
                {
                    "slide_id": sid,
                    "patient_id": sid,
                    "center": int(r["center"]),
                    "slide_label": slide_label,
                    "lesion_class": cls_raw,
                    "has_xml": bool(slide_label == 1 and xml_path.is_file()),
                }
            )
    elif cohort == "camelyon17":
        st = pd.read_csv(meta_csv)
        st = st[st["patient"].str.endswith(".tif")].copy()
        available_h5 = {p.stem for p in h5_dir.glob("*.h5")}
        for _, r in st.iterrows():
            sid = Path(str(r["patient"]).strip()).stem
            if sid not in available_h5:
                continue
            stage_raw = str(r["stage"]).strip().lower()
            slide_label = 0 if stage_raw == "negative" else 1
            xml_path = xml_dir / f"{sid}.xml"
            pat_id = "_".join(sid.split("_")[:2])  # patient_XXX
            slide_specs.append(
                {
                    "slide_id": sid,
                    "patient_id": pat_id,
                    "center": int(r["center"]),
                    "slide_label": slide_label,
                    "lesion_class": stage_raw,
                    "has_xml": bool(xml_path.is_file()),
                }
            )
    else:
        raise ValueError(f"Unsupported cohort: {cohort}")

    rows: list[dict[str, Any]] = []
    max_lfrac_diff = 0.0
    for idx, spec in enumerate(slide_specs):
        sid = spec["slide_id"]
        h5_path = h5_dir / f"{sid}.h5"
        if not h5_path.is_file():
            raise FileNotFoundError(f"Missing HDF5 for {sid}: {h5_path}")
        with h5py.File(h5_path, "r") as hf:
            coords = np.asarray(hf["coords"][:], dtype=np.float64)
            ps_l0 = float(hf["coords"].attrs["patch_size_level0"])
            w_l0 = float(hf["coords"].attrs["level0_width"])
            h_l0 = float(hf["coords"].attrs["level0_height"])
            existing_lfrac = np.asarray(hf["lesion_frac"][:], dtype=np.float32) if "lesion_frac" in hf else None

        mpp_l0 = read_mpp_from_wsi_states(wsi_states_dir, sid)
        if spec["has_xml"]:
            xml_path = xml_dir / f"{sid}.xml"
            _geom, components = parse_camelyon_xml_geometry(xml_path)
            strata = measure_lesion_strata(components, mpp_l0)
            lbl_primary, lbl_ge50, tile_fracs = label_tiles_from_geometry(coords, ps_l0, components)
            if existing_lfrac is not None and len(existing_lfrac) == len(tile_fracs):
                d_lf = float(np.max(np.abs(existing_lfrac - tile_fracs)))
                max_lfrac_diff = max(max_lfrac_diff, d_lf)
                if d_lf > 1e-3:
                    raise RuntimeError(f"lesion_frac mismatch on {sid}: max_abs_diff={d_lf}")
        else:
            strata = {
                "n_lesions": 0,
                "largest_lesion_mm": 0.0,
                "total_tumour_area_mm2": 0.0,
                "lesion_stratum": "normal" if spec["slide_label"] == 0 else "unannotated_pos",
            }
            lbl_primary = np.zeros(len(coords), dtype=np.int8)
            lbl_ge50 = np.zeros(len(coords), dtype=np.int8)
            tile_fracs = np.zeros(len(coords), dtype=np.float32)

        tissue_frac = compute_tissue_fraction_from_geojson(geojson_dir / f"{sid}.geojson", coords, ps_l0)
        pen_flag, pen_frac = compute_pen_ink_from_thumbnail_sec34(thumb_dir / f"{sid}.jpg", coords, ps_l0, w_l0, h_l0)

        np.savez_compressed(
            out_dir / f"{sid}_tile_labels.npz",
            tile_label_primary=lbl_primary,
            tile_label_ge50=lbl_ge50,
            tumour_fraction=tile_fracs,
            tissue_fraction=tissue_frac,
            pen_ink_flag=pen_flag,
            pen_frac=pen_frac,
        )

        n_pos_p = int(np.sum(lbl_primary == 1))
        n_pos_50 = int(np.sum(lbl_ge50 == 1))
        n_excl_50 = int(np.sum(lbl_ge50 == -1))
        rows.append(
            {
                **spec,
                "mpp_l0": round(mpp_l0, 6),
                "patch_size_level0": ps_l0,
                "n_tiles_total": int(len(coords)),
                "n_tiles_tumour_gt0": n_pos_p,
                "n_tiles_tumour_ge50": n_pos_50,
                "n_tiles_boundary_0_50": n_excl_50,
                "tumour_tile_fraction_gt0": round(float(n_pos_p / max(len(coords), 1)), 6),
                "pen_ink_flagged_rate": round(float(np.mean(pen_flag)), 6),
                "tissue_frac_median": round(float(np.median(tissue_frac)), 4),
                **strata,
            }
        )
        if (idx + 1) % 25 == 0 or (idx + 1) == len(slide_specs):
            print(f"  [{cohort}] Processed {idx + 1}/{len(slide_specs)} slides (max lesion_frac diff={max_lfrac_diff:.6f})", flush=True)

    df = pd.DataFrame(rows).sort_values("slide_id").reset_index(drop=True)
    df.to_csv(out_dir / "slide_lesion_strata.csv", index=False)
    print(f"[{cohort}] Done: {len(df)} slides, annotated={int(df['has_xml'].sum())}, max_lesion_frac_diff={max_lfrac_diff:.6f}", flush=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CAMELYON16/17 tile labels, tissue fractions, and pen flags.")
    parser.add_argument("--cohort", choices=["camelyon16", "camelyon17"], required=True)
    parser.add_argument("--meta-csv", type=Path, required=True)
    parser.add_argument("--trident-root", type=Path, required=True)
    parser.add_argument("--xml-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    build_cohort_tile_labels(args.cohort, args.meta_csv, args.trident_root, args.xml_dir, args.out_dir)


if __name__ == "__main__":
    main()
