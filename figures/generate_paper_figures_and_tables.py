"""Regenerate every paper figure (Figs. 1-5) and summary table (Tables 1-2, S1-S6) from results/.

Usage:
    python figures/generate_paper_figures_and_tables.py --out-dir figures/output
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Polygon as MplPolygon, Rectangle
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from scipy.stats import rankdata
from shapely.geometry import Polygon, shape

from analyses.camelyon_make_tile_labels import parse_camelyon_xml_geometry

RESULTS_DIR = REPO_ROOT / "results"
IEEE_2COL_W = 7.16

MODEL_LABELS = {
    "ridge_cox_c16": "Ridge-Cox (PCA-16)",
    "abmil_cox": "ABMIL-Cox",
    "clam_cox": "CLAM-Cox",
    "dsmil_cox": "DSMIL-Cox",
    "transmil_cox": "TransMIL-Cox",
    "nnmil_cox": "nnMIL-Cox",
    "rsf_c16": "RSF (PCA-16)",
    "sic_c16": "SIC (PCA-16)",
    "survivalpfn_c16": "SurvivalPFN (PCA-16)",
}


def set_f1_to_f4_rc() -> None:
    matplotlib.rcdefaults()
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "font.size": 8.2,
        "axes.titlesize": 8.4,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "axes.linewidth": 0.7,
    })


EXPECTED_FIG1_SHA256 = "788c47637e7c59a11c073dadf0b1391fed803e5e62de267c72cb37a4df6301e0"


def copy_authored_fig1(out_dir: Path) -> Path:
    import hashlib
    import shutil

    src_png = REPO_ROOT / "figures" / "fig1_method_stripped.png"
    if not src_png.is_file():
        raise FileNotFoundError(f"Authored Fig. 1 not found at {src_png}")
    src_sha = hashlib.sha256(src_png.read_bytes()).hexdigest()
    if src_sha != EXPECTED_FIG1_SHA256:
        raise ValueError(f"Authored Fig. 1 SHA-256 {src_sha} != {EXPECTED_FIG1_SHA256}")
    dst_png = out_dir / "fig1_method_stripped.png"
    if dst_png.resolve() != src_png.resolve():
        shutil.copyfile(src_png, dst_png)
        assert hashlib.sha256(dst_png.read_bytes()).hexdigest() == src_sha
    return dst_png


def generate_fig2_forest(out_dir: Path) -> Path:
    set_f1_to_f4_rc()
    fs = json.loads((RESULTS_DIR / "final_protocol_run/final_summary.json").read_text(encoding="utf-8"))
    es = json.loads((RESULTS_DIR / "external_tcga_hnsc_run/external_summary.json").read_text(encoding="utf-8"))

    comp_order = [
        "ridge_cox_c16",
        "abmil_cox",
        "clam_cox",
        "dsmil_cox",
        "transmil_cox",
        "nnmil_cox",
        "rsf_c16",
        "sic_c16",
        "survivalpfn_c16",
    ]
    y_pos = np.arange(len(comp_order))[::-1]
    y_labels = [MODEL_LABELS[m] for m in comp_order]

    fig, axes = plt.subplots(2, 2, figsize=(IEEE_2COL_W, 3.20), sharey=True)
    plt.subplots_adjust(left=0.22, right=0.985, top=0.92, bottom=0.12, wspace=0.09, hspace=0.35)

    datasets = [
        ("HANCOCK (n = 136, 37 deaths)", fs),
        ("TCGA-HNSC (n = 448, 208 deaths)", es),
    ]

    for row_idx, (cohort_short, data) in enumerate(datasets):
        ax_uno = axes[row_idx, 0]
        ax_ibs = axes[row_idx, 1]

        ax_uno.axvspan(-0.03, 0.12, color="#ecfdf5", alpha=0.85, zorder=0)
        ax_uno.axvline(-0.03, color="#dc2626", linestyle="--", linewidth=0.95, zorder=1)
        ax_uno.axvline(0.0, color="#475569", linestyle=":", linewidth=0.85, zorder=1)

        ax_ibs.axvspan(-0.12, 0.01, color="#ecfdf5", alpha=0.85, zorder=0)
        ax_ibs.axvline(0.01, color="#dc2626", linestyle="--", linewidth=0.95, zorder=1)
        ax_ibs.axvline(0.0, color="#475569", linestyle=":", linewidth=0.85, zorder=1)

        for yi, m in zip(y_pos, comp_order):
            d = data["paired_comparisons"][f"survival_icmil_minus_{m}"]["avg_over_50_100_200"]
            is_prim = m == "ridge_cox_c16"
            col = "#b91c1c" if is_prim else "#1d4ed8"
            mk = "D" if is_prim else "o"
            ms = 4.5 if is_prim else 3.7
            lw = 1.35 if is_prim else 1.0

            u_m, u_lo, u_hi = d["uno_diff_mean"], d["uno_diff_ci95_low"], d["uno_diff_ci95_high"]
            ax_uno.errorbar(u_m, yi, xerr=[[u_m - u_lo], [u_hi - u_m]], fmt=mk, color=col,
                            markersize=ms, elinewidth=lw, capsize=2.1, capthick=0.85, zorder=3)

            b_m, b_lo, b_hi = d["ibs_diff_mean"], d["ibs_diff_ci95_low"], d["ibs_diff_ci95_high"]
            ax_ibs.errorbar(b_m, yi, xerr=[[b_m - b_lo], [b_hi - b_m]], fmt=mk, color=col,
                            markersize=ms, elinewidth=lw, capsize=2.1, capthick=0.85, zorder=3)

        ax_uno.set_yticks(y_pos)
        ax_uno.set_yticklabels(y_labels)
        ax_uno.set_xlim(-0.052, 0.084)
        ax_ibs.set_xlim(-0.092, 0.022)
        ax_uno.set_ylim(-0.75, len(comp_order) - 0.25)
        ax_uno.grid(axis="x", color="#e2e8f0", linewidth=0.5)
        ax_ibs.grid(axis="x", color="#e2e8f0", linewidth=0.5)

        p_let_u = "a" if row_idx == 0 else "c"
        p_let_b = "b" if row_idx == 0 else "d"
        ax_uno.set_title(f"({p_let_u}) {cohort_short}: Delta Uno C", fontsize=8.3, fontweight="bold", pad=3)
        ax_ibs.set_title(f"({p_let_b}) {cohort_short}: Delta IBS", fontsize=8.3, fontweight="bold", pad=3)

    axes[0, 0].text(0.98, 0.06, "NI > -0.03", transform=axes[0, 0].transAxes, color="#b91c1c", fontsize=8.0, ha="right", va="bottom")
    axes[0, 1].text(0.03, 0.06, "NI < +0.01", transform=axes[0, 1].transAxes, color="#b91c1c", fontsize=8.0, ha="left", va="bottom")
    axes[1, 0].set_xlabel("Paired Delta Uno C (SurvICMIL - baseline)", fontsize=8.1)
    axes[1, 1].set_xlabel("Paired Delta IBS (SurvICMIL - baseline)", fontsize=8.1)

    out_path = out_dir / "fig2_forest.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return out_path


def generate_fig3_calibration_scaling(out_dir: Path) -> Path:
    set_f1_to_f4_rc()
    es = json.loads((RESULTS_DIR / "external_tcga_hnsc_run/external_summary.json").read_text(encoding="utf-8"))
    cal_df = pd.read_csv(RESULTS_DIR / "external_tcga_hnsc_run/external_calibration_curves.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(IEEE_2COL_W, 2.50))
    plt.subplots_adjust(left=0.075, right=0.99, top=0.80, bottom=0.18, wspace=0.30)

    cs = [20, 30, 50, 100, 200]
    series = [
        ("survival_icmil_step4000", "SurvICMIL", "#b91c1c", "o", "-"),
        ("ridge_cox_c16", "Ridge-Cox (PCA-16)", "#1d4ed8", "s", "--"),
        ("abmil_cox", "ABMIL-Cox", "#047857", "^", "-."),
        ("sic_c16", "SIC (PCA-16)", "#7c3aed", "d", ":"),
    ]

    ax1.axvspan(72, 199, color="#dbeafe", alpha=0.55, label="Trained [72, 199]")
    for mk, lbl, col, marker, ls in series:
        ys = [es["per_model_summary"][mk]["by_context_size"][str(c)]["uno_c_mean"] for c in cs]
        ax1.plot(cs, ys, marker=marker, linestyle=ls, color=col, linewidth=1.25, markersize=3.8, label=lbl)
    ax1.set_xticks([20, 50, 100, 200])
    ax1.set_xlim(12, 208)
    ax1.set_ylim(0.518, 0.573)
    ax1.set_xlabel("Context size C (slides)")
    ax1.set_ylabel("Mean Uno IPCW C-index")
    ax1.set_title("(a) Context-Size Scaling", fontweight="bold")
    ax1.grid(True, color="#e2e8f0", linewidth=0.5)
    ax1.legend(loc="upper center", bbox_to_anchor=(1.12, 1.31), ncol=5, frameon=False,
               handlelength=1.4, columnspacing=0.9)

    for mk, lbl, col, marker, ls in series[:3]:
        rhos = [es["per_model_summary"][mk]["by_context_size"][str(c)]["stability"]["pairwise_risk_spearman_mean"] for c in cs]
        ax2.plot(cs, rhos, marker=marker, linestyle=ls, color=col, linewidth=1.25, markersize=3.8, label=lbl)
    ax2.axvspan(72, 199, color="#dbeafe", alpha=0.55)
    ax2.set_xticks([20, 50, 100, 200])
    ax2.set_xlim(12, 208)
    ax2.set_ylim(0.0, 0.78)
    ax2.set_xlabel("Context size C (slides)")
    ax2.set_ylabel("Cross-draw risk Spearman")
    ax2.set_title("(b) Cross-Draw Stability", fontweight="bold")
    ax2.grid(True, color="#e2e8f0", linewidth=0.5)

    ax3.plot([0.18, 0.90], [0.18, 0.90], color="#475569", linestyle=":", linewidth=0.95)
    cal_sub = cal_df[(cal_df["context_size"] == 200) & (cal_df["binning"] == "quintile")]
    cal_specs = [
        ("survival_icmil_step4000", 730, "SurvICMIL 2y", "#b91c1c", "o", "-"),
        ("survival_icmil_step4000", 1825, "SurvICMIL 5y", "#ef4444", "s", "--"),
        ("abmil_cox", 730, "ABMIL 2y", "#047857", "^", "-"),
        ("abmil_cox", 1825, "ABMIL 5y", "#10b981", "v", "--"),
    ]
    for mk, hz, lbl, col, marker, ls in cal_specs:
        sub = cal_sub[(cal_sub["model_key"] == mk) & (cal_sub["horizon_days"] == hz)].sort_values("bin_index")
        ax3.plot(sub["pred_surv_mean"], sub["obs_km_surv"], marker=marker, linestyle=ls,
                 color=col, linewidth=1.15, markersize=3.6, label=lbl)
    ax3.set_xlim(0.18, 0.88)
    ax3.set_ylim(0.18, 0.88)
    ax3.set_xlabel("Mean predicted S(t)")
    ax3.set_ylabel("Observed KM S(t)")
    ax3.set_title("(c) C = 200 Calibration", fontweight="bold")
    ax3.grid(True, color="#e2e8f0", linewidth=0.5)
    ax3.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", framealpha=0.92,
               borderpad=0.2, handlelength=1.1, columnspacing=0.6)

    out_path = out_dir / "fig3_calibration_scaling.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return out_path


def generate_fig4_checks_til(out_dir: Path) -> Path:
    set_f1_to_f4_rc()
    fs = json.loads((RESULTS_DIR / "final_protocol_run/final_summary.json").read_text(encoding="utf-8"))
    es = json.loads((RESULTS_DIR / "external_tcga_hnsc_run/external_summary.json").read_text(encoding="utf-8"))
    art = json.loads((RESULTS_DIR / "heatmaps/artefact_audit/artefact_audit_summary.json").read_text(encoding="utf-8"))
    til_df = pd.read_csv(RESULTS_DIR / "heatmap_til/til_alignment_per_slide_fractional.csv")
    til_valid = til_df[til_df["exclusion_reason"].isna() | (til_df["exclusion_reason"] == "")].copy()

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(IEEE_2COL_W, 2.40))
    plt.subplots_adjust(left=0.085, right=0.99, top=0.86, bottom=0.22, wspace=0.35)

    art_dict = art["part3_2_slide_level_448slides"]["spearman_vs_icmil_risk_c200_saved"]
    art_keys = [
        ("n_tiles", "Tile count"),
        ("mean_tissue_frac", "Tissue frac"),
        ("mean_stain_od", "Stain OD"),
        ("mean_rgb_gray", "RGB gray"),
        ("pen_flag_fraction", "Pen-mark frac"),
    ]
    y_a = np.arange(len(art_keys))[::-1]
    ax1.axvline(0.0, color="#475569", linestyle=":", linewidth=0.9)
    for yi, (k, lbl) in zip(y_a, art_keys):
        r_m = art_dict[k]["spearman_rho"]
        lo, hi = art_dict[k]["ci95"]
        ax1.errorbar(r_m, yi, xerr=[[r_m - lo], [hi - r_m]], fmt="o", color="#1d4ed8",
                     markersize=3.9, elinewidth=1.1, capsize=2.1)
    ax1.set_yticks(y_a)
    ax1.set_yticklabels([lbl for _, lbl in art_keys])
    ax1.set_ylim(-2.15, 4.55)
    ax1.set_xlim(-0.22, 0.22)
    ax1.set_xlabel("Slide Spearman rho (n = 448)")
    ax1.set_title("(a) Artefact & Shuffle Checks", fontweight="bold")
    ax1.grid(axis="x", color="#e2e8f0", linewidth=0.5)
    h_sh = fs["shuffle_checks_survival_icmil"]["avg_over_50_100_200"]
    e_sh = es["shuffle_checks_survival_icmil"]["avg_over_50_100_200"]
    sh_txt = (
        f"Shuffle C: HAN {h_sh['uno_normal_mean']:.4f}->{h_sh['uno_ctx_label_shuffle_mean']:.4f}\n"
        f"TCGA {e_sh['uno_normal_mean']:.4f}->{e_sh['uno_ctx_label_shuffle_mean']:.4f}"
    )
    ax1.text(0.50, 0.03, sh_txt, transform=ax1.transAxes, ha="center", va="bottom", fontsize=8.0,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.7))

    ic_part = til_valid["icmil_rho_partial"].dropna().to_numpy()
    rot_part = til_valid["rot180_rho_partial"].dropna().to_numpy()
    diff_part = (til_valid["icmil_rho_partial"] - til_valid["rot180_rho_partial"]).dropna().to_numpy()
    ab_part = til_valid["abmil_rho_partial"].dropna().to_numpy()

    bp = ax2.boxplot(
        [ic_part, rot_part, diff_part, ab_part],
        positions=[1, 2, 3, 4],
        widths=0.50,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#111827", linewidth=1.3),
        whiskerprops=dict(linewidth=0.85, color="#475569"),
        capprops=dict(linewidth=0.85, color="#475569"),
    )
    for patch, fc in zip(bp["boxes"], ["#bfdbfe", "#e2e8f0", "#fde68a", "#fecaca"]):
        patch.set_facecolor(fc)
        patch.set_edgecolor("#334155")
        patch.set_linewidth(0.8)
    ax2.axhline(0.0, color="#475569", linestyle=":", linewidth=0.9)
    ax2.set_xticks([1, 2, 3, 4])
    ax2.set_xticklabels(["SurvICMIL\nreal", "Rot.\n180\u00b0", "Real -\nrot180", "ABMIL\nattn"])
    ax2.set_ylim(-0.85, 1.06)
    ax2.set_ylabel("Within-slide partial rho")
    ax2.set_title("(b) Tile vs TIL (n = 247, Null)", fontweight="bold")
    ax2.grid(axis="y", color="#e2e8f0", linewidth=0.5)
    ax2.text(0.50, 0.96, "Real - rot180: med -0.0181 (p = 0.9837)", transform=ax2.transAxes,
             ha="center", va="top", fontsize=8.0,
             bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#cbd5e1", lw=0.7))

    x_til = til_valid["slide_mean_til"].to_numpy()
    y_rsk = til_valid["icmil_risk_frozen"].to_numpy()
    ax3.scatter(x_til, y_rsk, s=11, alpha=0.55, color="#1d4ed8", edgecolors="none")
    m_fit, b_fit = np.polyfit(x_til, y_rsk, 1)
    xs_line = np.linspace(float(x_til.min()), float(x_til.max()), 100)
    ax3.plot(xs_line, m_fit * xs_line + b_fit, color="#b91c1c", linewidth=1.35)
    ax3.set_ylim(-0.595, -0.425)
    ax3.set_xlabel("Slide-mean TIL probability")
    ax3.set_ylabel("SurvICMIL risk score")
    ax3.set_title("(c) Slide Risk vs TIL (n = 247)", fontweight="bold")
    ax3.grid(True, color="#e2e8f0", linewidth=0.5)
    ax3.text(
        0.97, 0.96,
        "Raw rho = -0.1936 (p = 0.0022)\nSite-adj = -0.1989 (p = 0.0022)\nFull-adj = -0.1372 (p = 0.0380)",
        transform=ax3.transAxes, ha="right", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cbd5e1", lw=0.7),
    )

    out_path = out_dir / "fig4_checks_til.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return out_path


def _rasterize_geojson_box(geojson_path: Path, box_l0: tuple[float, float, float, float], out_w: int, out_h: int) -> np.ndarray:
    bx0, bx1, by0, by1 = box_l0
    sx, sy = out_w / (bx1 - bx0), out_h / (by1 - by0)
    mask_img = Image.new("L", (out_w, out_h), 0)
    draw = ImageDraw.Draw(mask_img)
    gj = json.loads(geojson_path.read_text(encoding="utf-8"))
    for feat in gj.get("features", []):
        geom = shape(feat["geometry"])
        polys = [geom] if geom.geom_type == "Polygon" else (list(geom.geoms) if geom.geom_type == "MultiPolygon" else [])
        for poly in polys:
            ext = np.asarray(poly.exterior.coords, dtype=np.float64)
            pts_ext = [(float((x - bx0) * sx), float((y - by0) * sy)) for x, y in ext]
            if len(pts_ext) >= 3:
                draw.polygon(pts_ext, fill=1)
            for ring in poly.interiors:
                hole = np.asarray(ring.coords, dtype=np.float64)
                pts_h = [(float((x - bx0) * sx), float((y - by0) * sy)) for x, y in hole]
                if len(pts_h) >= 3:
                    draw.polygon(pts_h, fill=0)
    return np.asarray(mask_img, dtype=np.uint8) > 0


def _compute_pct_ranks(vals: np.ndarray, keep: np.ndarray) -> np.ndarray:
    out = np.full(len(vals), np.nan, dtype=np.float64)
    ok = keep & np.isfinite(vals)
    n = int(np.sum(ok))
    if n >= 2:
        rk = rankdata(vals[ok], method="average")
        out[ok] = 100.0 * (rk - 1.0) / float(n - 1)
    elif n == 1:
        out[ok] = 50.0
    return out


def _build_smooth_box_map(
    pct_ranks: np.ndarray,
    keep: np.ndarray,
    coords: np.ndarray,
    ps_l0: float,
    box_l0: tuple[float, float, float, float],
    out_w: int,
    out_h: int,
    tissue_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    bx0, bx1, by0, by1 = box_l0
    sx, sy = out_w / (bx1 - bx0), out_h / (by1 - by0)
    rank_grid = np.zeros((out_h, out_w), dtype=np.float64)
    kept_grid = np.zeros((out_h, out_w), dtype=np.float64)
    edge_grid = np.zeros((out_h, out_w), dtype=bool)
    for i, (x0, y0) in enumerate(coords):
        c0, c1 = max(0, int(round((x0 - bx0) * sx))), min(out_w, int(round((x0 + ps_l0 - bx0) * sx)))
        r0, r1 = max(0, int(round((y0 - by0) * sy))), min(out_h, int(round((y0 + ps_l0 - by0) * sy)))
        if c1 <= c0 or r1 <= r0:
            continue
        if keep[i] and np.isfinite(pct_ranks[i]):
            rank_grid[r0:r1, c0:c1] = pct_ranks[i]
            kept_grid[r0:r1, c0:c1] = 1.0
        else:
            edge_grid[r0:r1, c0:c1] = True
    sigma_y, sigma_x = max(0.75, 0.75 * ps_l0 * sy), max(0.75, 0.75 * ps_l0 * sx)
    num = gaussian_filter(rank_grid * kept_grid, sigma=(sigma_y, sigma_x), mode="constant", cval=0.0)
    den = gaussian_filter(kept_grid, sigma=(sigma_y, sigma_x), mode="constant", cval=0.0)
    smooth_rank = np.full((out_h, out_w), np.nan, dtype=np.float64)
    valid = tissue_mask & (den > 0.05)
    smooth_rank[valid] = np.clip(num[valid] / den[valid], 0.0, 100.0)
    return smooth_rank, (edge_grid & (~valid))


def _make_rgba(rank_arr: np.ndarray, edge_mask: np.ndarray, cmap_name: str, alpha: float) -> np.ndarray:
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


def _draw_xml_in_box(ax: plt.Axes, components: list[Polygon], box_l0: tuple[float, float, float, float], out_w: int, out_h: int, lw: float) -> None:
    bx0, bx1, by0, by1 = box_l0
    sx, sy = out_w / (bx1 - bx0), out_h / (by1 - by0)
    for poly in components:
        ext = np.asarray(poly.exterior.coords, dtype=np.float64)
        xy = np.column_stack([(ext[:, 0] - bx0) * sx, (ext[:, 1] - by0) * sy])
        ax.add_patch(MplPolygon(xy, closed=True, facecolor="none", edgecolor="#000000", linewidth=lw + 0.65))
        ax.add_patch(MplPolygon(xy, closed=True, facecolor="none", edgecolor="#00ff44", linewidth=lw))
        for ring in poly.interiors:
            hole = np.asarray(ring.coords, dtype=np.float64)
            hxy = np.column_stack([(hole[:, 0] - bx0) * sx, (hole[:, 1] - by0) * sy])
            ax.add_patch(MplPolygon(hxy, closed=True, facecolor="none", edgecolor="#000000", linewidth=max(0.8, lw * 0.85) + 0.45))
            ax.add_patch(MplPolygon(hxy, closed=True, facecolor="none", edgecolor="#00ff44", linewidth=max(0.65, lw * 0.85), linestyle="--"))


def _load_fig5_bundle(sid: str) -> dict[str, Any]:
    bdir = RESULTS_DIR / "camelyon_localisation/fig5_display_bundle"
    with np.load(bdir / f"{sid}_display_arrays.npz") as z:
        coords = np.asarray(z["coords"], dtype=np.float64)
        ps_l0 = float(z["patch_size_level0"])
        w_l0 = float(z["level0_width"])
        h_l0 = float(z["level0_height"])
        icmil_4x = np.asarray(z["icmil_contrib_4x"], dtype=np.float64)
        abmil_attn = np.asarray(z["abmil_attn"], dtype=np.float64)
        tf = np.asarray(z["tissue_fraction"], dtype=np.float32)

    keep = tf >= 0.50
    ic_rk = _compute_pct_ranks(icmil_4x, keep)
    ab_rk = _compute_pct_ranks(abmil_attn, keep)
    _g, components = parse_camelyon_xml_geometry(bdir / f"{sid}.xml")

    xs_all = np.concatenate([coords[:, 0], coords[:, 0] + ps_l0])
    ys_all = np.concatenate([coords[:, 1], coords[:, 1] + ps_l0])
    pad_x = max(2500.0, 0.06 * (xs_all.max() - xs_all.min()))
    pad_y = max(2500.0, 0.06 * (ys_all.max() - ys_all.min()))
    ws_l0 = (max(0.0, float(xs_all.min()) - pad_x), min(w_l0, float(xs_all.max()) + pad_x),
             max(0.0, float(ys_all.min()) - pad_y), min(h_l0, float(ys_all.max()) + pad_y))

    best_poly = max(components, key=lambda p: p.area)
    px, py = best_poly.exterior.xy
    lx0, lx1, ly0, ly1 = float(min(px)), float(max(px)), float(min(py)), float(max(py))
    span = max(lx1 - lx0, ly1 - ly0, 8.0 * ps_l0)
    cx, cy = 0.5 * (lx0 + lx1), 0.5 * (ly0 + ly1)
    half = max(0.85 * span, 6.0 * ps_l0)
    zm_l0 = (max(0.0, cx - half), min(w_l0, cx + half), max(0.0, cy - half), min(h_l0, cy + half))

    ws_rgb = np.asarray(Image.open(bdir / f"{sid}_ws_clean.png").convert("RGB"))
    zm_rgb = np.asarray(Image.open(bdir / f"{sid}_zoom_highres.png").convert("RGB"))
    ws_gray = np.asarray(Image.fromarray(ws_rgb).convert("L"))
    zm_gray = np.asarray(Image.fromarray(zm_rgb).convert("L"))

    ws_h, ws_w = ws_rgb.shape[:2]
    zm_h, zm_w = zm_rgb.shape[:2]
    zm_map_w, zm_map_h = min(zm_w, 720), min(zm_h, 720)

    gj_path = bdir / f"{sid}.geojson"
    tmask_ws = _rasterize_geojson_box(gj_path, ws_l0, ws_w, ws_h)
    ic_ws, ed_ic_ws = _build_smooth_box_map(ic_rk, keep, coords, ps_l0, ws_l0, ws_w, ws_h, tmask_ws)
    ab_ws, ed_ab_ws = _build_smooth_box_map(ab_rk, keep, coords, ps_l0, ws_l0, ws_w, ws_h, tmask_ws)

    tmask_zm = _rasterize_geojson_box(gj_path, zm_l0, zm_map_w, zm_map_h)
    ic_zm, ed_ic_zm = _build_smooth_box_map(ic_rk, keep, coords, ps_l0, zm_l0, zm_map_w, zm_map_h, tmask_zm)
    ab_zm, ed_ab_zm = _build_smooth_box_map(ab_rk, keep, coords, ps_l0, zm_l0, zm_map_w, zm_map_h, tmask_zm)

    return {
        "components": components, "ws_l0": ws_l0, "zm_l0": zm_l0,
        "ws_rgb": ws_rgb, "ws_gray": ws_gray, "ic_ws": ic_ws, "ed_ic_ws": ed_ic_ws, "ab_ws": ab_ws, "ed_ab_ws": ed_ab_ws,
        "zm_rgb": zm_rgb, "zm_gray": zm_gray, "ic_zm": ic_zm, "ed_ic_zm": ed_ic_zm, "ab_zm": ab_zm, "ed_ab_zm": ed_ab_zm,
    }


def generate_fig5_camelyon_turbo(out_dir: Path) -> Path:
    matplotlib.rcdefaults()
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.8, "axes.titlesize": 8.8, "axes.labelsize": 8.8,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.6,
    })
    locked16 = pd.read_csv(RESULTS_DIR / "camelyon_localisation/results_camelyon16/per_slide_localisation.csv").set_index("slide_id")
    locked17 = pd.read_csv(RESULTS_DIR / "camelyon_localisation/results_camelyon17/per_slide_localisation.csv").set_index("slide_id")

    row_lbl_16 = (
        f"CAMELYON16 test_051,\n"
        f"{locked16.loc['test_051', 'lesion_class']} {locked16.loc['test_051', 'largest_lesion_mm']:.1f} mm,\n"
        f"AUROC ICMIL {locked16.loc['test_051', 'icmil_tile_auroc']:.2f} / ABMIL {locked16.loc['test_051', 'abmil_tile_auroc']:.2f}"
    )
    row_lbl_17 = (
        f"CAMELYON17 patient_017_node_2\n"
        f"(Centre 0), {locked17.loc['patient_017_node_2', 'lesion_class']} {locked17.loc['patient_017_node_2', 'largest_lesion_mm']:.1f} mm,\n"
        f"AUROC ICMIL {locked17.loc['patient_017_node_2', 'icmil_tile_auroc']:.2f} / ABMIL {locked17.loc['patient_017_node_2', 'abmil_tile_auroc']:.2f}"
    )

    d16 = _load_fig5_bundle("test_051")
    d17 = _load_fig5_bundle("patient_017_node_2")
    ws16_h, ws16_w = d16["ws_rgb"].shape[:2]
    ws17_h, ws17_w = d17["ws_rgb"].shape[:2]
    hr = [ws16_h / ws16_w, 1.0, ws17_h / ws17_w, 1.0]

    fig = plt.figure(figsize=(7.16, 7.45), dpi=300)
    left_x, right_x, top_y, bot_y = 0.285, 0.992, 0.938, 0.092
    inter_gap, intra_hspace, col_wspace = 0.024, 0.045, 0.032
    s_top, s_bot = hr[0] + hr[1], hr[2] + hr[3]
    avail_h = (top_y - bot_y) - inter_gap
    h_top_frac = avail_h * (s_top / (s_top + s_bot))
    h_bot_frac = avail_h * (s_bot / (s_top + s_bot))

    gs_top = fig.add_gridspec(2, 3, left=left_x, right=right_x, top=top_y, bottom=top_y - h_top_frac, height_ratios=[hr[0], hr[1]], wspace=col_wspace, hspace=intra_hspace)
    gs_bot = fig.add_gridspec(2, 3, left=left_x, right=right_x, top=bot_y + h_bot_frac, bottom=bot_y, height_ratios=[hr[2], hr[3]], wspace=col_wspace, hspace=intra_hspace)

    col_headers = ["H&E + pathologist\noutline (green)", "ICMIL (synthetic-only,\nin-context)", "ABMIL (supervised,\n96 slides)"]
    rows_spec = [(gs_top, 0, d16, False), (gs_top, 1, d16, True), (gs_bot, 0, d17, False), (gs_bot, 1, d17, True)]

    all_axes: list[list[plt.Axes]] = []
    for global_ri, (gs, local_ri, bundle, is_zoom) in enumerate(rows_spec):
        row_axes = [fig.add_subplot(gs[local_ri, ci]) for ci in range(3)]
        all_axes.append(row_axes)
        if not is_zoom:
            rgb_im, gray_im = bundle["ws_rgb"], bundle["ws_gray"]
            ic_rgba = _make_rgba(bundle["ic_ws"], bundle["ed_ic_ws"], "turbo", alpha=0.60)
            ab_rgba = _make_rgba(bundle["ab_ws"], bundle["ed_ab_ws"], "turbo", alpha=0.60)
            box_l0 = bundle["ws_l0"]
        else:
            rgb_im, gray_im = bundle["zm_rgb"], bundle["zm_gray"]
            ic_rgba = _make_rgba(bundle["ic_zm"], bundle["ed_ic_zm"], "turbo", alpha=0.56)
            ab_rgba = _make_rgba(bundle["ab_zm"], bundle["ed_ab_zm"], "turbo", alpha=0.56)
            box_l0 = bundle["zm_l0"]
        ih, iw = rgb_im.shape[:2]
        extent = (0, iw, ih, 0)

        row_axes[0].imshow(rgb_im, extent=extent, interpolation="bilinear")
        _draw_xml_in_box(row_axes[0], bundle["components"], box_l0, iw, ih, lw=1.10 if is_zoom else 0.80)
        row_axes[1].imshow(gray_im, cmap="gray", vmin=0, vmax=255, extent=extent, interpolation="bilinear")
        row_axes[1].imshow(ic_rgba, extent=extent, interpolation="bilinear")
        _draw_xml_in_box(row_axes[1], bundle["components"], box_l0, iw, ih, lw=0.95 if is_zoom else 0.72)
        row_axes[2].imshow(gray_im, cmap="gray", vmin=0, vmax=255, extent=extent, interpolation="bilinear")
        row_axes[2].imshow(ab_rgba, extent=extent, interpolation="bilinear")
        _draw_xml_in_box(row_axes[2], bundle["components"], box_l0, iw, ih, lw=0.95 if is_zoom else 0.72)

        for ci, ax in enumerate(row_axes):
            if not is_zoom:
                wx0, wx1, wy0, wy1 = bundle["ws_l0"]
                zx0, zx1, zy0, zy1 = bundle["zm_l0"]
                rx0, rx1 = (zx0 - wx0) / (wx1 - wx0) * iw, (zx1 - wx0) / (wx1 - wx0) * iw
                ry0, ry1 = (zy0 - wy0) / (wy1 - wy0) * ih, (zy1 - wy0) / (wy1 - wy0) * ih
                ax.add_patch(Rectangle((rx0, ry0), rx1 - rx0, ry1 - ry0, facecolor="none", edgecolor="#ff00ff", linewidth=1.15, linestyle="--"))
            ax.set_xlim(0, iw)
            ax.set_ylim(ih, 0)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#d946ef" if is_zoom else "#475569")
                sp.set_linewidth(0.95 if is_zoom else 0.65)
            if global_ri == 0:
                ax.set_title(col_headers[ci], fontsize=8.8, fontweight="bold", pad=5)

    fig.canvas.draw()
    for (r_start, r_end, lbl_text) in [(0, 1, row_lbl_16), (2, 3, row_lbl_17)]:
        pos_hi, pos_lo = all_axes[r_start][0].get_position(), all_axes[r_end][0].get_position()
        y_top, y_bot = pos_hi.y1 - 0.004, pos_lo.y0 + 0.004
        bx, tick_w = pos_hi.x0 - 0.012, 0.006
        fig.add_artist(Line2D([bx + tick_w, bx, bx, bx + tick_w], [y_top, y_top, y_bot, y_bot], transform=fig.transFigure, color="#475569", linewidth=0.85, clip_on=False))
        fig.text(bx - 0.008, 0.5 * (y_top + y_bot), lbl_text, ha="right", va="center", fontsize=8.6, color="#0f172a", linespacing=1.32)

    cax = fig.add_axes([0.290, 0.048, 0.440, 0.016])
    sm = plt.cm.ScalarMappable(cmap=plt.get_cmap("turbo"), norm=plt.Normalize(vmin=0.0, vmax=100.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0, 25, 50, 75, 100])
    cbar.set_label("Within-slide percentile (0 = lowest, 100 = highest)", fontsize=8.6, labelpad=2.5)
    cbar.ax.tick_params(labelsize=8.5, pad=2)

    leg_ax = fig.add_axes([0.755, 0.034, 0.235, 0.036])
    leg_ax.axis("off")
    leg_ax.legend(handles=[Patch(facecolor=(0.78, 0.78, 0.78), edgecolor="#64748b", linewidth=0.7, label="Filtered (tissue < 0.5)")],
                  loc="center left", fontsize=8.6, frameon=False, handlelength=1.4, handletextpad=0.5)

    out_pdf = out_dir / "fig5_camelyon_examples_turbo.pdf"
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_dir / "fig5_camelyon_examples_turbo.png", dpi=300)
    plt.close(fig)
    return out_pdf


def generate_tables(out_dir: Path) -> list[Path]:
    fs = json.loads((RESULTS_DIR / "final_protocol_run/final_summary.json").read_text(encoding="utf-8"))
    es = json.loads((RESULTS_DIR / "external_tcga_hnsc_run/external_summary.json").read_text(encoding="utf-8"))
    c16_lk = json.loads((RESULTS_DIR / "camelyon_localisation/results_camelyon16/localisation_summary.json").read_text(encoding="utf-8"))
    c17_lk = json.loads((RESULTS_DIR / "camelyon_localisation/results_camelyon17/localisation_summary.json").read_text(encoding="utf-8"))
    c16_ph = json.loads((RESULTS_DIR / "camelyon_localisation/posthoc/posthoc_4x_summary_camelyon16.json").read_text(encoding="utf-8"))
    c17_ph = json.loads((RESULTS_DIR / "camelyon_localisation/posthoc/posthoc_4x_summary_camelyon17.json").read_text(encoding="utf-8"))
    til_df = pd.read_csv(RESULTS_DIR / "heatmap_til/til_alignment_per_slide_fractional.csv")
    n_til_eval = int((til_df["exclusion_reason"].isna() | (til_df["exclusion_reason"] == "")).sum())

    written: list[Path] = []

    # Table 1: Cohort summary
    t1_rows = [
        {"cohort": "HANCOCK (dev WSI)", "task": "OS survival", "encoder": "UNI (1024-d)", "n_slides_or_patients": 565, "n_events_or_tumour": 155, "context_sizes": "50, 100, 200", "draws": 60},
        {"cohort": "HANCOCK (locked test)", "task": "OS survival", "encoder": "UNI (1024-d)", "n_slides_or_patients": fs["heldout_cohort_counts"]["n_patients_with_primary_tumour_slide"], "n_events_or_tumour": fs["heldout_cohort_counts"]["n_deaths_among_them"], "context_sizes": "50, 100, 200", "draws": 60},
        {"cohort": "TCGA-HNSC (external)", "task": "OS survival", "encoder": "UNI (1024-d)", "n_slides_or_patients": es["cohort_counts"]["n_patients_with_primary_diagnostic_slide"], "n_events_or_tumour": es["cohort_counts"]["n_deaths_among_them"], "context_sizes": "20, 30, 50, 100, 200", "draws": 100},
        {"cohort": "TCGA-HNSC TIL subset", "task": "TIL alignment", "encoder": "UNI (1024-d)", "n_slides_or_patients": n_til_eval, "n_events_or_tumour": n_til_eval, "context_sizes": "200", "draws": 1},
        {"cohort": "CAMELYON16", "task": "Tile localisation", "encoder": "CONCH v1.5 (768-d)", "n_slides_or_patients": c16_lk["n_slides_total"], "n_events_or_tumour": c16_lk["n_tumour_slides_annotated"], "context_sizes": "96", "draws": 20},
        {"cohort": "CAMELYON17", "task": "Tile localisation (LOCO)", "encoder": "CONCH v1.5 (768-d)", "n_slides_or_patients": c17_lk["n_slides_total"], "n_events_or_tumour": c17_lk["n_tumour_slides_annotated"], "context_sizes": "96", "draws": 25},
    ]
    p_t1 = out_dir / "table1_cohorts.csv"
    pd.DataFrame(t1_rows).to_csv(p_t1, index=False)
    written.append(p_t1)

    # Table 2: Pooled C in {50, 100, 200} main survival comparison
    models = [
        ("survival_icmil_step4000", "SurvICMIL (synth. only)"),
        ("ridge_cox_c16", "Ridge-Cox (PCA-16, co-prim.)"),
        ("abmil_cox", "ABMIL-Cox"),
        ("clam_cox", "CLAM-Cox"),
        ("dsmil_cox", "DSMIL-Cox"),
        ("transmil_cox", "TransMIL-Cox"),
        ("nnmil_cox", "nnMIL-Cox"),
        ("rsf_c16", "RSF (PCA-16)"),
        ("sic_c16", "SIC (PCA-16)"),
        ("survivalpfn_c16", "SurvivalPFN (PCA-16)"),
    ]
    rows_t2 = []
    for cohort_lbl, summary in [("HANCOCK_Locked_Test_n136", fs), ("TCGA_HNSC_External_n448", es)]:
        for mk, mname in models:
            pm = summary["per_model_summary"][mk]["avg_over_50_100_200"]
            rt = summary["per_model_summary"][mk].get("runtime", {}).get("total_sec", float("nan"))
            rec = {
                "cohort": cohort_lbl,
                "model_key": mk,
                "model_name": mname,
                "uno_c_mean": round(pm["uno_c_mean"], 4),
                "uno_c_ci95_low": round(pm["uno_c_ci95_low"], 4),
                "uno_c_ci95_high": round(pm["uno_c_ci95_high"], 4),
                "ibs_mean": round(pm["ibs_mean"], 4),
                "ibs_ci95_low": round(pm["ibs_ci95_low"], 4),
                "ibs_ci95_high": round(pm["ibs_ci95_high"], 4),
                "total_runtime_s": round(float(rt), 2) if np.isfinite(rt) else float("nan"),
            }
            if mk != "survival_icmil_step4000":
                pc = summary["paired_comparisons"][f"survival_icmil_minus_{mk}"]["avg_over_50_100_200"]
                rec["delta_uno_c_mean"] = round(pc["uno_diff_mean"], 4)
                rec["delta_uno_c_ci95_low"] = round(pc["uno_diff_ci95_low"], 4)
                rec["delta_uno_c_ci95_high"] = round(pc["uno_diff_ci95_high"], 4)
                rec["delta_ibs_mean"] = round(pc["ibs_diff_mean"], 4)
                rec["delta_ibs_ci95_low"] = round(pc["ibs_diff_ci95_low"], 4)
                rec["delta_ibs_ci95_high"] = round(pc["ibs_diff_ci95_high"], 4)
            rows_t2.append(rec)
    p_t2 = out_dir / "table2_main_survival.csv"
    pd.DataFrame(rows_t2).to_csv(p_t2, index=False)
    written.append(p_t2)

    # Tables S1 & S2: Extended per-context-size HANCOCK & TCGA-HNSC
    for fname, summary, cs_list in [
        ("tableS1_extended_hancock_per_C.csv", fs, ["50", "100", "200"]),
        ("tableS2_extended_tcga_hnsc_per_C.csv", es, ["20", "30", "50", "100", "200"]),
    ]:
        s_rows = []
        for mk, pm_all in summary["per_model_summary"].items():
            for c_key in cs_list:
                if c_key in pm_all.get("by_context_size", {}):
                    d = pm_all["by_context_size"][c_key]
                    s_rows.append({
                        "model_key": mk, "context_size": c_key,
                        "uno_c_mean": round(d["uno_c_mean"], 4), "uno_c_ci95_low": round(d["uno_c_ci95_low"], 4), "uno_c_ci95_high": round(d["uno_c_ci95_high"], 4),
                        "ibs_mean": round(d["ibs_mean"], 4), "ibs_ci95_low": round(d["ibs_ci95_low"], 4), "ibs_ci95_high": round(d["ibs_ci95_high"], 4),
                    })
        p_s = out_dir / fname
        pd.DataFrame(s_rows).to_csv(p_s, index=False)
        written.append(p_s)

    # Table S3: Calibration at C = 200
    cal_rows = []
    for mk, pm_all in es["per_model_summary"].items():
        c200_cal = pm_all.get("by_context_size", {}).get("200", {}).get("calibration", {})
        for hz_key, cd in c200_cal.items():
            if isinstance(cd, dict) and "calibration_in_the_large" in cd:
                cal_rows.append({
                    "model_key": mk, "horizon": hz_key,
                    "citl_mean": round(cd["calibration_in_the_large"], 4),
                    "ece_quintile_mean": round(cd["quintile_ece"], 4),
                    "slope_quintile_mean": round(cd["quintile_slope"], 4),
                })
    p_s3 = out_dir / "tableS3_tcga_calibration_c200.csv"
    pd.DataFrame(cal_rows).to_csv(p_s3, index=False)
    written.append(p_s3)

    # Table S4: LOSO TIL table & Table S5/S6: CAMELYON strata + 12-slide comparison
    p_s4 = out_dir / "tableS4_til_loso.csv"
    pd.read_csv(RESULTS_DIR / "heatmap_til/posthoc/posthoc_loso_table.csv").to_csv(p_s4, index=False)
    written.append(p_s4)

    cam_rows = [
        {"cohort": "CAMELYON16", "version": "locked_1x", "n_tumour": c16_lk["n_tumour_slides_annotated"], "icmil_auroc": round(c16_lk["primary_endpoint_gt0"]["icmil"]["mean"], 4), "abmil_auroc": round(c16_lk["primary_endpoint_gt0"]["abmil"]["mean"], 4), "linear_auroc": round(c16_lk["primary_endpoint_gt0"]["linear"]["mean"], 4), "split_half_r_median": round(c16_lk["split_half_reliability"]["pearson_r_median"], 4)},
        {"cohort": "CAMELYON16", "version": "posthoc_4x_edge", "n_tumour": c16_ph["edge_filter_tissue_ge_050"]["n_tumour_slides_evaluable_after_edge"], "icmil_auroc": round(c16_ph["edge_filter_tissue_ge_050"]["posthoc_4x_edge"]["icmil"]["mean"], 4), "abmil_auroc": round(c16_ph["edge_filter_tissue_ge_050"]["locked_1x_edge"]["abmil"]["mean"], 4), "linear_auroc": round(c16_ph["edge_filter_tissue_ge_050"]["locked_1x_edge"]["linear"]["mean"], 4), "split_half_r_median": round(c16_ph["reliability_comparison"]["posthoc_4x_pearson_r_median_all"], 4)},
        {"cohort": "CAMELYON17", "version": "locked_1x", "n_tumour": c17_lk["n_tumour_slides_annotated"], "icmil_auroc": round(c17_lk["primary_endpoint_gt0"]["icmil"]["mean"], 4), "abmil_auroc": round(c17_lk["primary_endpoint_gt0"]["abmil"]["mean"], 4), "linear_auroc": round(c17_lk["primary_endpoint_gt0"]["linear"]["mean"], 4), "split_half_r_median": round(c17_lk["split_half_reliability"]["pearson_r_median"], 4)},
        {"cohort": "CAMELYON17", "version": "posthoc_4x_edge", "n_tumour": c17_ph["edge_filter_tissue_ge_050"]["n_tumour_slides_evaluable_after_edge"], "icmil_auroc": round(c17_ph["edge_filter_tissue_ge_050"]["posthoc_4x_edge"]["icmil"]["mean"], 4), "abmil_auroc": round(c17_ph["edge_filter_tissue_ge_050"]["locked_1x_edge"]["abmil"]["mean"], 4), "linear_auroc": round(c17_ph["edge_filter_tissue_ge_050"]["locked_1x_edge"]["linear"]["mean"], 4), "split_half_r_median": round(c17_ph["reliability_comparison"]["posthoc_4x_pearson_r_median_all"], 4)},
    ]
    p_s5 = out_dir / "tableS5_camelyon_summary.csv"
    pd.DataFrame(cam_rows).to_csv(p_s5, index=False)
    written.append(p_s5)

    p_s6 = out_dir / "tableS6_posthoc_12slide_icmil_vs_abmil.csv"
    pd.read_csv(RESULTS_DIR / "camelyon_localisation/posthoc/posthoc_icmil_vs_abmil_table.csv").to_csv(p_s6, index=False)
    written.append(p_s6)
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "figures" / "output")
    args = ap.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        copy_authored_fig1(out_dir),
        generate_fig2_forest(out_dir),
        generate_fig3_calibration_scaling(out_dir),
        generate_fig4_checks_til(out_dir),
        generate_fig5_camelyon_turbo(out_dir),
        *generate_tables(out_dir),
    ]
    for p in outputs:
        print("Generated:", p.relative_to(REPO_ROOT) if p.is_relative_to(REPO_ROOT) else p)


if __name__ == "__main__":
    main()
