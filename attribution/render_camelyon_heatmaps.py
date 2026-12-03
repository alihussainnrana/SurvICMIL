"""POST-HOC CPU-Only ICMIL vs. ABMIL Heatmap Comparison Renderer (CAMELYON16 & CAMELYON17).

Strictly CPU-only (never imports torch; CUDA_VISIBLE_DEVICES=""). Zero re-scoring.
Reads:
  - ICMIL 4x contributions from posthoc/contrib_4x_npz/<sid>.npz
  - Locked ABMIL attention (averaged across 5 matched C=96 draws) from posthoc/abmil_attention/<sid>_abmil_attn.npz
    (extracted read-only from results_camelyon{16,17}/contrib_npz/<sid>.npz with max |diff| == 0.0000 parity)
  - Existing colour thumbnails, coords, contours_geojson tissue masks, labels/*/tissue_fraction, and XML outlines.

Generates in camelyon16_localisation/posthoc/heatmaps_icmil_vs_abmil/:
  - 12 per-slide 2x3 comparison figures (Row 1 = whole-slide smooth maps, Row 2 = zoom on largest lesion
    or highest ICMIL ranks for normal; Cols = Original+annotation | ICMIL | ABMIL) in turbo & inferno.
  - 4 paper summary grids (6 rows x 3 cols, whole-slide smooth maps):
      * summary/camelyon16_icmil_vs_abmil_turbo.png, summary/camelyon17_icmil_vs_abmil_turbo.png
      * summary/camelyon16_icmil_vs_abmil_inferno.png, summary/camelyon17_icmil_vs_abmil_inferno.png
All figures at 180 mm width (7.087 in), 300 dpi, minimum font 9 pt, labelled POST-HOC.
"""

from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import json
from pathlib import Path
from typing import Any

import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Polygon as MplPolygon, Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.stats import rankdata, spearmanr
from shapely.geometry import Polygon, shape

POSTHOC_DIR = Path(__file__).resolve().parent
LOCAL_DIR = POSTHOC_DIR.parent
sys.path.insert(0, str(LOCAL_DIR))

from analyses.camelyon_make_tile_labels import parse_camelyon_xml_geometry

C16_ROOT = Path(r"<CONFIGURED_PATH>")
C17_ROOT = Path(r"<CONFIGURED_PATH>")

C16_CENTRE_NAMES = {0: "Radboudumc", 1: "UMCU"}
C17_CENTRE_NAMES = {0: "CWZ", 1: "Radboudumc", 2: "UMCU", 3: "Rijnstate", 4: "LabPON"}

EDGE_THRESH = 0.50
FIG_WIDTH_IN = 180.0 / 25.4  # 180 mm
DPI = 300
CBAR_LABEL = "Within-slide percentile (0 = lowest, 100 = highest)"
FOOTER_TEXT = (
    "POST-HOC exploratory visualisation. ICMIL: frozen synthetic-only checkpoint, no training on\n"
    "real data, 4x subsets. ABMIL: supervised on the same 96 context slides per fold. Both shown\n"
    "as within-slide percentile ranks; ICMIL contributions are signed, ABMIL attention is unsigned."
)

# Exact same 12 pre-specified slides logged in POSTHOC_LOG.md
FIXED_C16 = [
    ("gt_2mm_p25", "test_082"),
    ("gt_2mm_p50", "test_002"),
    ("gt_2mm_p75", "test_051"),
    ("le_2mm_p25", "test_038"),
    ("le_2mm_p75", "test_092"),
    ("normal_first", "test_003"),
]
FIXED_C17 = [
    ("centre_0_median", "patient_017_node_2"),
    ("centre_1_median", "patient_024_node_1"),
    ("centre_2_median", "patient_040_node_2"),
    ("centre_3_median", "patient_067_node_4"),
    ("centre_4_median", "patient_089_node_3"),
    ("itc_median", "patient_024_node_2"),
]


def rasterize_geojson_mask(geojson_path: Path, tw: int, th: int, sx: float, sy: float) -> np.ndarray:
    mask = np.zeros((th, tw), dtype=np.uint8)
    if not geojson_path.is_file():
        return np.ones((th, tw), dtype=bool)
    gj = json.loads(geojson_path.read_text(encoding="utf-8"))
    for feat in gj.get("features", []):
        geom = shape(feat["geometry"])
        polys = [geom] if geom.geom_type == "Polygon" else (list(geom.geoms) if geom.geom_type == "MultiPolygon" else [])
        for poly in polys:
            ext = np.asarray(poly.exterior.coords, dtype=np.float64)
            pts_ext = np.round(np.column_stack([ext[:, 0] * sx, ext[:, 1] * sy])).astype(np.int32)
            cv2.fillPoly(mask, [pts_ext], 1)
            for ring in poly.interiors:
                hole = np.asarray(ring.coords, dtype=np.float64)
                pts_h = np.round(np.column_stack([hole[:, 0] * sx, hole[:, 1] * sy])).astype(np.int32)
                cv2.fillPoly(mask, [pts_h], 0)
    return mask > 0


def compute_pct_ranks(vals: np.ndarray, keep: np.ndarray) -> np.ndarray:
    out = np.full(len(vals), np.nan, dtype=np.float64)
    ok = keep & np.isfinite(vals)
    n = int(np.sum(ok))
    if n >= 2:
        rk = rankdata(vals[ok], method="average")
        out[ok] = 100.0 * (rk - 1.0) / float(n - 1)
    elif n == 1:
        out[ok] = 50.0
    return out


def build_smooth_map(
    pct_ranks: np.ndarray,
    keep: np.ndarray,
    coords: np.ndarray,
    ps_l0: float,
    sx: float,
    sy: float,
    tw: int,
    th: int,
    tissue_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rank_grid = np.zeros((th, tw), dtype=np.float64)
    kept_grid = np.zeros((th, tw), dtype=np.float64)
    edge_grid = np.zeros((th, tw), dtype=bool)
    for i, (x0, y0) in enumerate(coords):
        c0 = max(0, int(round(x0 * sx)))
        c1 = min(tw, int(round((x0 + ps_l0) * sx)))
        r0 = max(0, int(round(y0 * sy)))
        r1 = min(th, int(round((y0 + ps_l0) * sy)))
        if c1 <= c0 or r1 <= r0:
            continue
        if keep[i] and np.isfinite(pct_ranks[i]):
            rank_grid[r0:r1, c0:c1] = pct_ranks[i]
            kept_grid[r0:r1, c0:c1] = 1.0
        else:
            edge_grid[r0:r1, c0:c1] = True

    sigma_y = max(0.5, 0.75 * ps_l0 * sy)
    sigma_x = max(0.5, 0.75 * ps_l0 * sx)
    num = gaussian_filter(rank_grid * kept_grid, sigma=(sigma_y, sigma_x), mode="constant", cval=0.0)
    den = gaussian_filter(kept_grid, sigma=(sigma_y, sigma_x), mode="constant", cval=0.0)
    smooth_rank = np.full((th, tw), np.nan, dtype=np.float64)
    valid = tissue_mask & (den > 0.05)
    smooth_rank[valid] = np.clip(num[valid] / den[valid], 0.0, 100.0)
    edge_only = edge_grid & (~valid)
    return smooth_rank, edge_only


def prepare_slide_comparison(cohort: str, role: str, sid: str, df_cohort: pd.DataFrame) -> dict[str, Any]:
    r = df_cohort[df_cohort["slide_id"] == sid].iloc[0]
    trident_root = C16_ROOT if cohort == "camelyon16" else C17_ROOT
    labels_dir = LOCAL_DIR / "labels" / cohort
    xml_dir = LOCAL_DIR / "annotations" / cohort / "xml"
    c_names = C16_CENTRE_NAMES if cohort == "camelyon16" else C17_CENTRE_NAMES
    centre_label = f"C{int(r['center'])} ({c_names[int(r['center'])]})"

    rgb = np.asarray(Image.open(trident_root / "thumbnails" / f"{sid}.jpg").convert("RGB"))
    gray = np.asarray(Image.open(trident_root / "thumbnails" / f"{sid}.jpg").convert("L"))
    th, tw = gray.shape[:2]

    with h5py.File(trident_root / "20x_512px_0px_overlap" / "features_conch_v15" / f"{sid}.h5", "r") as hf:
        coords = np.asarray(hf["coords"][:], dtype=np.float64)
        ps_l0 = float(hf["coords"].attrs["patch_size_level0"])
        w_l0 = float(hf["coords"].attrs["level0_width"])
        h_l0 = float(hf["coords"].attrs["level0_height"])

    z_ic = np.load(POSTHOC_DIR / "contrib_4x_npz" / f"{sid}.npz")
    icmil_4x = np.asarray(z_ic["icmil_contrib_4x"], dtype=np.float64)
    z_ic.close()

    z_ab = np.load(POSTHOC_DIR / "abmil_attention" / f"{sid}_abmil_attn.npz")
    abmil_attn = np.asarray(z_ab["abmil_attn"], dtype=np.float64)
    z_ab.close()

    z_lbl = np.load(labels_dir / f"{sid}_tile_labels.npz")
    tf = np.asarray(z_lbl["tissue_fraction"], dtype=np.float32)
    z_lbl.close()

    keep = tf >= EDGE_THRESH
    icmil_rk = compute_pct_ranks(icmil_4x, keep)
    abmil_rk = compute_pct_ranks(abmil_attn, keep)
    both_ok = keep & np.isfinite(icmil_rk) & np.isfinite(abmil_rk)
    rho = float(spearmanr(icmil_rk[both_ok], abmil_rk[both_ok]).statistic)

    sx, sy = tw / w_l0, th / h_l0
    tissue_mask = rasterize_geojson_mask(trident_root / "contours_geojson" / f"{sid}.geojson", tw, th, sx, sy)
    icmil_smooth, icmil_edge = build_smooth_map(icmil_rk, keep, coords, ps_l0, sx, sy, tw, th, tissue_mask)
    abmil_smooth, abmil_edge = build_smooth_map(abmil_rk, keep, coords, ps_l0, sx, sy, tw, th, tissue_mask)

    components: list[Polygon] = []
    xml_path = xml_dir / f"{sid}.xml"
    if bool(r["has_xml"]) and xml_path.is_file():
        _g, components = parse_camelyon_xml_geometry(xml_path)

    xs_all = np.concatenate([coords[:, 0] * sx, (coords[:, 0] + ps_l0) * sx])
    ys_all = np.concatenate([coords[:, 1] * sy, (coords[:, 1] + ps_l0) * sy])
    pad_x = max(12.0, 0.06 * (xs_all.max() - xs_all.min()))
    pad_y = max(12.0, 0.06 * (ys_all.max() - ys_all.min()))
    ws_box = (
        max(0.0, float(xs_all.min()) - pad_x),
        min(float(tw), float(xs_all.max()) + pad_x),
        max(0.0, float(ys_all.min()) - pad_y),
        min(float(th), float(ys_all.max()) + pad_y),
    )

    tile_w_px = ps_l0 * sx
    if components:
        best_poly = max(components, key=lambda p: p.area)
        px, py = best_poly.exterior.xy
        lx0, lx1 = min(px) * sx, max(px) * sx
        ly0, ly1 = min(py) * sy, max(py) * sy
        span = max(lx1 - lx0, ly1 - ly0, 8.0 * tile_w_px)
        cx, cy = 0.5 * (lx0 + lx1), 0.5 * (ly0 + ly1)
        half = max(0.85 * span, 6.0 * tile_w_px)
    else:
        sm_safe = np.where(np.isfinite(icmil_smooth), icmil_smooth, -1.0)
        py_max, px_max = np.unravel_index(int(np.argmax(sm_safe)), sm_safe.shape)
        cx, cy = float(px_max), float(py_max)
        half = max(7.0 * tile_w_px, 65.0)

    zoom_box = (max(0.0, cx - half), min(float(tw), cx + half), max(0.0, cy - half), min(float(th), cy + half))

    return {
        "cohort": cohort,
        "role": role,
        "sid": sid,
        "centre_label": centre_label,
        "row": r,
        "spearman_icmil_abmil": rho,
        "rgb": rgb,
        "gray": gray,
        "sx": sx,
        "sy": sy,
        "icmil_smooth": icmil_smooth,
        "icmil_edge": icmil_edge,
        "abmil_smooth": abmil_smooth,
        "abmil_edge": abmil_edge,
        "components": components,
        "ws_box": ws_box,
        "zoom_box": zoom_box,
    }


def make_rgba(rank_arr: np.ndarray, edge_mask: np.ndarray, cmap_name: str, alpha: float = 0.60) -> np.ndarray:
    cmap = plt.get_cmap(cmap_name)
    h, w = rank_arr.shape
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    rgba[edge_mask, :3] = (0.78, 0.78, 0.78)
    rgba[edge_mask, 3] = 0.70
    valid = np.isfinite(rank_arr)
    if np.any(valid):
        cols = cmap(np.clip(rank_arr[valid] / 100.0, 0.0, 1.0))
        rgba[valid, :3] = cols[:, :3]
        rgba[valid, 3] = alpha
    return rgba


def draw_xml(ax: plt.Axes, components: list[Polygon], sx: float, sy: float, lw: float) -> None:
    for poly in components:
        ext = np.asarray(poly.exterior.coords, dtype=np.float64)
        xy = np.column_stack([ext[:, 0] * sx, ext[:, 1] * sy])
        ax.add_patch(MplPolygon(xy, closed=True, facecolor="none", edgecolor="#000000", linewidth=lw + 0.6))
        ax.add_patch(MplPolygon(xy, closed=True, facecolor="none", edgecolor="#00ff00", linewidth=lw))
        for ring in poly.interiors:
            hole = np.asarray(ring.coords, dtype=np.float64)
            hxy = np.column_stack([hole[:, 0] * sx, hole[:, 1] * sy])
            ax.add_patch(MplPolygon(hxy, closed=True, facecolor="none", edgecolor="#ffff00", linewidth=max(0.6, lw * 0.8), linestyle="--"))


def render_per_slide_comparison(data: dict[str, Any], cmap_name: str, out_png: Path) -> None:
    plt.rcParams.update({"font.size": 9.0, "axes.titlesize": 9.0, "xtick.labelsize": 9.0, "ytick.labelsize": 9.0})
    r = data["row"]
    sid = data["sid"]
    has_xml = bool(r["has_xml"])
    rgb, gray = data["rgb"], data["gray"]
    sx, sy = data["sx"], data["sy"]
    components = data["components"]
    ws0, ws1, wy0, wy1 = data["ws_box"]
    zx0, zx1, zy0, zy1 = data["zoom_box"]

    ic_rgba = make_rgba(data["icmil_smooth"], data["icmil_edge"], cmap_name, alpha=0.60)
    ab_rgba = make_rgba(data["abmil_smooth"], data["abmil_edge"], cmap_name, alpha=0.60)

    fig = plt.figure(figsize=(FIG_WIDTH_IN, 7.1), dpi=DPI)
    gs = fig.add_gridspec(2, 3, left=0.025, right=0.975, top=0.835, bottom=0.205, wspace=0.06, hspace=0.14)
    axes = [[fig.add_subplot(gs[ri, ci]) for ci in range(3)] for ri in range(2)]

    col_titles = [
        "Original H&E +\npathologist annotation" if has_xml else "Original H&E\n(no tumour annotation)",
        "ICMIL\n(synthetic-only, in-context)",
        "ABMIL\n(supervised, trained on 96 slides)",
    ]

    for ri, (x0, x1, y0, y1, is_zoom) in enumerate([(ws0, ws1, wy0, wy1, False), (zx0, zx1, zy0, zy1, True)]):
        ax0, ax1, ax2 = axes[ri]
        ax0.imshow(rgb)
        if components:
            draw_xml(ax0, components, sx, sy, lw=1.2 if is_zoom else 0.9)

        ax1.imshow(gray, cmap="gray", vmin=0, vmax=255)
        ax1.imshow(ic_rgba)
        if components:
            draw_xml(ax1, components, sx, sy, lw=1.0 if is_zoom else 0.7)

        ax2.imshow(gray, cmap="gray", vmin=0, vmax=255)
        ax2.imshow(ab_rgba)
        if components:
            draw_xml(ax2, components, sx, sy, lw=1.0 if is_zoom else 0.7)

        if not is_zoom:
            for ax, ttl in zip((ax0, ax1, ax2), col_titles):
                ax.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, facecolor="none", edgecolor="#ff00ff", linewidth=1.1, linestyle="--"))
                ax.set_title(ttl, fontsize=9.0, pad=4)
        else:
            ax0.set_title("Zoom: largest lesion" if has_xml else "Zoom: highest ICMIL ranks", fontsize=9.0, pad=3)
            ax1.set_title("ICMIL (zoom)", fontsize=9.0, pad=3)
            ax2.set_title("ABMIL (zoom)", fontsize=9.0, pad=3)

        for ax in (ax0, ax1, ax2):
            ax.set_xlim(x0, x1)
            ax.set_ylim(y1, y0)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])

    cls_s = f"{r['lesion_class']} ({r['largest_lesion_mm']:.2f} mm)" if has_xml else "normal (0 mm)"
    ic_s = f"{r['icmil_auroc_4x_all']:.3f}" if pd.notna(r["icmil_auroc_4x_all"]) else "N/A"
    ab_s = f"{r['abmil_auroc_all']:.3f}" if pd.notna(r["abmil_auroc_all"]) else "N/A"
    rho_s = f"{data['spearman_icmil_abmil']:.3f}"
    title_txt = (
        f"POST-HOC: {sid} | {data['centre_label']} | {cls_s}\n"
        f"AUROC ICMIL 4x = {ic_s} | AUROC ABMIL = {ab_s} | Spearman(ICMIL, ABMIL) = {rho_s}"
    )
    fig.suptitle(title_txt, fontsize=9.2, fontweight="bold", y=0.975)

    cax = fig.add_axes([0.10, 0.140, 0.56, 0.020])
    sm = plt.cm.ScalarMappable(cmap=plt.get_cmap(cmap_name), norm=plt.Normalize(vmin=0.0, vmax=100.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0, 25, 50, 75, 100])
    cbar.set_label(CBAR_LABEL, fontsize=9.0, labelpad=3)
    cbar.ax.tick_params(labelsize=9.0)

    leg_ax = fig.add_axes([0.68, 0.126, 0.30, 0.045])
    leg_ax.axis("off")
    leg_ax.legend(
        handles=[Patch(facecolor=(0.78, 0.78, 0.78), edgecolor="#666666", label="Filtered (tissue < 0.5)")],
        loc="center left",
        fontsize=9.0,
        frameon=False,
    )

    fig.text(0.5, 0.010, FOOTER_TEXT, ha="center", va="bottom", fontsize=9.0, style="italic", linespacing=1.25)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=DPI)
    plt.close(fig)


def render_summary_comparison(slides_data: list[dict[str, Any]], cohort: str, cmap_name: str, out_png: Path) -> None:
    plt.rcParams.update({"font.size": 9.0, "axes.titlesize": 9.0, "xtick.labelsize": 9.0, "ytick.labelsize": 9.0})
    n_rows = len(slides_data)
    fig = plt.figure(figsize=(FIG_WIDTH_IN, 10.8), dpi=DPI)
    gs = fig.add_gridspec(n_rows, 3, left=0.255, right=0.985, top=0.915, bottom=0.140, wspace=0.04, hspace=0.06)

    col_headers = [
        "Original +\nannotation",
        "ICMIL\n(synthetic-only)",
        "ABMIL\n(supervised, 96 slides)",
    ]

    for ri, data in enumerate(slides_data):
        r = data["row"]
        sid = data["sid"]
        rgb, gray = data["rgb"], data["gray"]
        sx, sy = data["sx"], data["sy"]
        components = data["components"]
        ws0, ws1, wy0, wy1 = data["ws_box"]

        ic_rgba = make_rgba(data["icmil_smooth"], data["icmil_edge"], cmap_name, alpha=0.60)
        ab_rgba = make_rgba(data["abmil_smooth"], data["abmil_edge"], cmap_name, alpha=0.60)

        for ci in range(3):
            ax = fig.add_subplot(gs[ri, ci])
            if ci == 0:
                ax.imshow(rgb)
                if components:
                    draw_xml(ax, components, sx, sy, lw=0.8)
            elif ci == 1:
                ax.imshow(gray, cmap="gray", vmin=0, vmax=255)
                ax.imshow(ic_rgba)
                if components:
                    draw_xml(ax, components, sx, sy, lw=0.65)
            else:
                ax.imshow(gray, cmap="gray", vmin=0, vmax=255)
                ax.imshow(ab_rgba)
                if components:
                    draw_xml(ax, components, sx, sy, lw=0.65)

            ax.set_xlim(ws0, ws1)
            ax.set_ylim(wy1, wy0)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])

            if ri == 0:
                ax.set_title(col_headers[ci], fontsize=9.0, fontweight="bold", pad=4)

            if ci == 0:
                has_xml = bool(r["has_xml"])
                if has_xml:
                    auc_line = f"IC {r['icmil_auroc_4x_all']:.2f} | AB {r['abmil_auroc_all']:.2f}"
                else:
                    auc_line = "normal (no XML)"
                tag_itc = " [ITC]" if data["role"] == "itc_median" else ""
                lbl = f"{sid}\n{data['centre_label']}{tag_itc}\n{r['lesion_class']} ({r['largest_lesion_mm']:.2f} mm)\n{auc_line}"
                ax.set_ylabel(lbl, fontsize=9.0, rotation=0, ha="right", va="center", labelpad=5)

    ctitle = "CAMELYON16" if cohort == "camelyon16" else "CAMELYON17 (5-Centre LOCO)"
    fig.suptitle(f"POST-HOC {ctitle}: ICMIL (4x) vs. ABMIL ({cmap_name}, smooth, tissue >= 0.5)", fontsize=9.3, fontweight="bold", y=0.978)

    cax = fig.add_axes([0.12, 0.095, 0.54, 0.014])
    sm = plt.cm.ScalarMappable(cmap=plt.get_cmap(cmap_name), norm=plt.Normalize(vmin=0.0, vmax=100.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0, 25, 50, 75, 100])
    cbar.set_label(CBAR_LABEL, fontsize=9.0, labelpad=3)
    cbar.ax.tick_params(labelsize=9.0)

    leg_ax = fig.add_axes([0.68, 0.086, 0.30, 0.030])
    leg_ax.axis("off")
    leg_ax.legend(
        handles=[Patch(facecolor=(0.78, 0.78, 0.78), edgecolor="#666666", label="Filtered (<0.5)")],
        loc="center left",
        fontsize=9.0,
        frameon=False,
    )

    fig.text(0.5, 0.008, FOOTER_TEXT, ha="center", va="bottom", fontsize=9.0, style="italic", linespacing=1.25)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=DPI)
    plt.close(fig)


def main() -> None:
    out_root = POSTHOC_DIR / "heatmaps_icmil_vs_abmil"
    df16 = pd.read_csv(POSTHOC_DIR / "posthoc_4x_per_slide_camelyon16.csv")
    df17 = pd.read_csv(POSTHOC_DIR / "posthoc_4x_per_slide_camelyon17.csv")

    c16_data = [prepare_slide_comparison("camelyon16", role, sid, df16) for role, sid in FIXED_C16]
    c17_data = [prepare_slide_comparison("camelyon17", role, sid, df17) for role, sid in FIXED_C17]

    written_files: list[str] = []
    table_rows: list[dict[str, Any]] = []

    for cohort, data_list in [("camelyon16", c16_data), ("camelyon17", c17_data)]:
        for d in data_list:
            sid, role, r = d["sid"], d["role"], d["row"]
            p_t = out_root / cohort / f"posthoc_icmil_vs_abmil_{role}_{sid}_turbo.png"
            p_i = out_root / "inferno" / cohort / f"posthoc_icmil_vs_abmil_{role}_{sid}_inferno.png"
            render_per_slide_comparison(d, "turbo", p_t)
            render_per_slide_comparison(d, "inferno", p_i)
            written_files.extend([str(p_t), str(p_i)])
            table_rows.append(
                {
                    "cohort": cohort,
                    "role": role,
                    "slide_id": sid,
                    "centre": d["centre_label"],
                    "lesion_class": str(r["lesion_class"]),
                    "largest_lesion_mm": round(float(r["largest_lesion_mm"]), 2),
                    "auroc_icmil_4x": round(float(r["icmil_auroc_4x_all"]), 4) if pd.notna(r["icmil_auroc_4x_all"]) else None,
                    "auroc_abmil": round(float(r["abmil_auroc_all"]), 4) if pd.notna(r["abmil_auroc_all"]) else None,
                    "spearman_icmil_vs_abmil_kept": round(float(d["spearman_icmil_abmil"]), 4),
                }
            )
            print(f"  Rendered {cohort} {sid} (turbo + inferno) | rho={d['spearman_icmil_abmil']:.4f}", flush=True)

        p_st = out_root / "summary" / f"{cohort}_icmil_vs_abmil_turbo.png"
        p_si = out_root / "summary" / f"{cohort}_icmil_vs_abmil_inferno.png"
        render_summary_comparison(data_list, cohort, "turbo", p_st)
        render_summary_comparison(data_list, cohort, "inferno", p_si)
        written_files.extend([str(p_st), str(p_si)])
        print(f"  Rendered {cohort} summary grids (turbo + inferno)", flush=True)

    meta = {
        "status": "POST-HOC",
        "cpu_only": True,
        "abmil_source": "saved locked results_camelyon{16,17}/contrib_npz/*.npz (averaged across 5 C=96 draws, verified max |diff| == 0.0000)",
        "slides_table": table_rows,
        "n_files_written": len(written_files),
        "files": written_files,
    }
    (out_root / "posthoc_icmil_vs_abmil_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"DONE: rendered {len(written_files)} PNGs on CPU.", flush=True)


if __name__ == "__main__":
    main()
