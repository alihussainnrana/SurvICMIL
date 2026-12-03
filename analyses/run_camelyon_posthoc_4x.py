"""POST-HOC CAMELYON16 & CAMELYON17 4x-Subset Reliability, Edge-Filter & Overlay Analysis.

Strictly POST-HOC. Read-only on all locked inputs (Vision_Language_Model CONCH v1.5 features,
camelyon16_localisation/labels/, camelyon16_localisation/results_camelyon16/,
camelyon16_localisation/results_camelyon17/). Writes ONLY to camelyon16_localisation/posthoc/.

Implements:
  1. 4x subset count (median tile appearances ~880-900 vs locked ~220) using the EXACT SAME
     C = 96 folds, draws, PCA-25 projections, and frozen icmil-c5trd795.pt checkpoint.
     Reuses locked Linear and ABMIL per-tile scores (read-only) for exact paired comparisons.
  2. Edge filter (tissue_fraction >= 0.50 from contours_geojson) on BOTH locked (1x) and 4x
     attributions, reporting exact tumour tiles removed.
  3. Per-centre CAMELYON17 LOCO breakdown for 4x (and locked 1x / edge-filtered).
  4. Re-renders the exact same 6 pre-specified CAMELYON16 overlays from 4x contributions with
     edge-filtered tiles (tissue_fraction < 0.50) shown in light grey, clearly labelled POST-HOC.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import json
import time
from pathlib import Path
from typing import Any

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Polygon as MplPolygon, Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score
import torch

POSTHOC_DIR = Path(__file__).resolve().parent
LOCAL_DIR = POSTHOC_DIR.parent
EVAL_ROOT = LOCAL_DIR.parent
ICMIL_ORIG_ROOT = EVAL_ROOT / "icmil_orig"
for p in (str(LOCAL_DIR), str(ICMIL_ORIG_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from analyses.camelyon_baselines import compute_random_tile_scores
from icmil.model import load_icmil
from analyses.camelyon_make_tile_labels import parse_camelyon_xml_geometry
from analyses.run_camelyon_localisation import (
    BOOT_SEED,
    CONTEXT_SIZE,
    DEFAULT_CKPT_SEED,
    N_CONTEXT_DRAWS,
    compute_contrib_from_subsets,
    evaluate_icmil_subsets_for_context,
    fit_context_slide_pca25,
    make_camelyon16_draws,
    make_camelyon17_loco_draws,
    sample_subsets_exact_wor,
    slide_bootstrap_ci,
    subsets_required_for_slide,
)

SUBSET_MULTIPLIER = 4
EDGE_TISSUE_THRESH = 0.50


def _eval_auroc(y_t: np.ndarray, mask: np.ndarray, score: np.ndarray) -> float:
    ym = y_t[mask]
    if not (np.any(ym == 1) and np.any(ym == 0)):
        return float("nan")
    vm = score[mask]
    ok = np.isfinite(vm)
    if not (np.any(ym[ok] == 1) and np.any(ym[ok] == 0)):
        return float("nan")
    return float(roc_auc_score(ym[ok], vm[ok]))


def _group_table(df_pos: pd.DataFrame, col_ic: str, col_ln: str, col_ab: str, col_rn: str, seed_off: int) -> dict[str, Any]:
    return {
        "n_slides": int(len(df_pos)),
        "icmil": slide_bootstrap_ci(df_pos[col_ic].to_numpy(), seed=BOOT_SEED + seed_off),
        "linear": slide_bootstrap_ci(df_pos[col_ln].to_numpy(), seed=BOOT_SEED + seed_off + 1),
        "abmil": slide_bootstrap_ci(df_pos[col_ab].to_numpy(), seed=BOOT_SEED + seed_off + 2),
        "random": slide_bootstrap_ci(df_pos[col_rn].to_numpy(), seed=BOOT_SEED + seed_off + 3),
        "icmil_minus_linear": slide_bootstrap_ci((df_pos[col_ic] - df_pos[col_ln]).to_numpy(), seed=BOOT_SEED + seed_off + 4),
        "icmil_minus_abmil": slide_bootstrap_ci((df_pos[col_ic] - df_pos[col_ab]).to_numpy(), seed=BOOT_SEED + seed_off + 5),
    }


def run_posthoc_cohort(
    *,
    cohort: str,
    trident_root: Path,
    labels_dir: Path,
    locked_results_dir: Path,
    xml_dir: Path,
    out_dir: Path,
    render_overlays: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    h5_dir = trident_root / "20x_512px_0px_overlap" / "features_conch_v15"
    locked_contrib_dir = locked_results_dir / "contrib_npz"
    strata_df = pd.read_csv(labels_dir / "slide_lesion_strata.csv")

    slide_ids: list[str] = []
    patient_ids: list[str] = []
    slide_labels: list[int] = []
    has_xml: list[bool] = []
    centres: list[int] = []
    lesion_strata: list[str] = []
    lesion_classes: list[str] = []
    largest_mm: list[float] = []
    bags: list[np.ndarray] = []
    tl_prim: list[np.ndarray] = []
    t_fracs: list[np.ndarray] = []
    locked_icmil_list: list[np.ndarray] = []
    locked_linear_list: list[np.ndarray] = []
    locked_abmil_list: list[np.ndarray] = []

    for _, r in strata_df.iterrows():
        sid = str(r["slide_id"])
        with h5py.File(h5_dir / f"{sid}.h5", "r") as hf:
            feats = np.asarray(hf["features"][:], dtype=np.float32)
        z = np.load(labels_dir / f"{sid}_tile_labels.npz")
        lp = np.asarray(z["tile_label_primary"], dtype=np.int8)
        tf = np.asarray(z["tissue_fraction"], dtype=np.float32)
        z.close()

        zc = np.load(locked_contrib_dir / f"{sid}.npz")
        c_1x = np.asarray(zc["icmil_contrib"], dtype=np.float64)
        lin_sc = np.asarray(zc["linear_score"], dtype=np.float64)
        ab_sc = np.asarray(zc["abmil_attn"], dtype=np.float64)
        zc.close()

        slide_ids.append(sid)
        patient_ids.append(str(r["patient_id"]))
        slide_labels.append(int(r["slide_label"]))
        has_xml.append(bool(r["has_xml"]))
        centres.append(int(r["center"]))
        lesion_strata.append(str(r["lesion_stratum"]))
        lesion_classes.append(str(r["lesion_class"]))
        largest_mm.append(float(r["largest_lesion_mm"]))
        bags.append(feats)
        tl_prim.append(lp)
        t_fracs.append(tf)
        locked_icmil_list.append(c_1x)
        locked_linear_list.append(lin_sc)
        locked_abmil_list.append(ab_sc)

    n_slides = len(slide_ids)
    y_arr = np.asarray(slide_labels, dtype=np.int64)
    c_arr = np.asarray(centres, dtype=np.int64)
    has_xml_arr = np.asarray(has_xml, dtype=bool)
    slide_means = np.stack([b.mean(axis=0, dtype=np.float64) for b in bags], axis=0)

    if cohort == "camelyon16":
        draws = make_camelyon16_draws(y_arr, n_splits=4, n_repeats=N_CONTEXT_DRAWS)
    elif cohort == "camelyon17":
        draws = make_camelyon17_loco_draws(y_arr, c_arr, patient_ids, context_size=CONTEXT_SIZE, n_draws=N_CONTEXT_DRAWS)
    else:
        raise ValueError(f"Unknown cohort: {cohort}")

    # 4x subset counts (exact 4x locked formula -> median appearances ~880-900)
    s_total_4x: list[int] = []
    s_draw_4x: list[int] = []
    for b in bags:
        st_1x, sd_1x = subsets_required_for_slide(len(b))
        s_total_4x.append(st_1x * SUBSET_MULTIPLIER)
        s_draw_4x.append(sd_1x * SUBSET_MULTIPLIER)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[POST-HOC 4x {cohort}] Loading frozen icmil_orig '{DEFAULT_CKPT_SEED}' on {device} (N={n_slides}, total_subsets={sum(s_total_4x):,})...", flush=True)
    icmil_model = load_icmil(source=ICMIL_ORIG_ROOT / "checkpoints", seed=DEFAULT_CKPT_SEED, device=device)
    icmil_model.eval()

    icmil_4x_draws: list[list[np.ndarray]] = [[] for _ in range(n_slides)]
    icmil_4x_ha: list[list[np.ndarray]] = [[] for _ in range(n_slides)]
    icmil_4x_hb: list[list[np.ndarray]] = [[] for _ in range(n_slides)]
    icmil_4x_counts: list[np.ndarray] = [np.zeros(len(b), dtype=np.int64) for b in bags]

    total_folds = sum(len(dp) for dp in draws)
    fold_counter = 0
    for d_idx, draw_pairs in enumerate(draws):
        for pair_i, (ctx_idx, qry_idx, fold_seed) in enumerate(draw_pairs):
            fold_counter += 1
            tf0 = time.perf_counter()
            assert len(set(ctx_idx.tolist()) & set(qry_idx.tolist())) == 0

            # Exact same PCA-25 projection and context views as locked run
            A_z, b_z = fit_context_slide_pca25(slide_means[ctx_idx], seed=fold_seed)
            ctx_proj = [(bags[int(ci)].astype(np.float64) @ A_z + b_z).astype(np.float32) for ci in ctx_idx]
            qry_proj = {int(qi): (bags[int(qi)].astype(np.float64) @ A_z + b_z).astype(np.float32) for qi in qry_idx}

            qry_idx_mats: dict[int, np.ndarray] = {}
            for qi in qry_idx:
                qi_i = int(qi)
                # Use distinct posthoc offset seed so subsets are fresh independent 4x draws
                rng_q = np.random.default_rng(fold_seed * 1009 + qi_i * 31 + 400000)
                qry_idx_mats[qi_i] = sample_subsets_exact_wor(rng_q, len(bags[qi_i]), s_draw_4x[qi_i])

            probs_map = evaluate_icmil_subsets_for_context(
                icmil_model,
                ctx_proj,
                y_arr[ctx_idx],
                qry_proj,
                qry_idx_mats,
                n_ctx_views=20,
                seed=fold_seed + 777,
                device=device,
            )

            for qi in qry_idx:
                qi_i = int(qi)
                m_q = len(bags[qi_i])
                mat = qry_idx_mats[qi_i]
                p_vec = probs_map[qi_i]
                c_all, cnt_all = compute_contrib_from_subsets(mat, p_vec, m_q)
                half = len(p_vec) // 2
                c_ha, _ = compute_contrib_from_subsets(mat[:half], p_vec[:half], m_q)
                c_hb, _ = compute_contrib_from_subsets(mat[half : 2 * half], p_vec[half : 2 * half], m_q)

                icmil_4x_draws[qi_i].append(c_all)
                icmil_4x_ha[qi_i].append(c_ha)
                icmil_4x_hb[qi_i].append(c_hb)
                icmil_4x_counts[qi_i] += cnt_all

            print(
                f"  [POST-HOC 4x {cohort}] fold {fold_counter:2d}/{total_folds} (repeat {d_idx}, split {pair_i}) "
                f"done in {time.perf_counter() - tf0:.1f}s (elapsed {(time.perf_counter() - t0)/60.0:.1f} min)",
                flush=True,
            )

    rand_scores = compute_random_tile_scores([len(b) for b in bags])
    locked_df = pd.read_csv(locked_results_dir / "per_slide_localisation.csv").set_index("slide_id")

    contrib_4x_dir = out_dir / "contrib_4x_npz"
    contrib_4x_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    tot_tum_tiles_before = 0
    tot_tum_tiles_after = 0
    tot_all_tiles_before = 0
    tot_all_tiles_after = 0

    for i in range(n_slides):
        sid = slide_ids[i]
        c_4x = np.nanmean(np.stack(icmil_4x_draws[i], axis=0), axis=0)
        ha_4x = np.nanmean(np.stack(icmil_4x_ha[i], axis=0), axis=0)
        hb_4x = np.nanmean(np.stack(icmil_4x_hb[i], axis=0), axis=0)

        np.savez_compressed(contrib_4x_dir / f"{sid}.npz", icmil_contrib_4x=c_4x.astype(np.float32))

        c_1x = locked_icmil_list[i]
        lin_sc = locked_linear_list[i]
        ab_sc = locked_abmil_list[i]
        rnd_sc = rand_scores[i]

        valid_rel = np.isfinite(ha_4x) & np.isfinite(hb_4x)
        sh_r_4x = float(pearsonr(ha_4x[valid_rel], hb_4x[valid_rel]).statistic) if valid_rel.sum() >= 3 else float("nan")
        sh_rho_4x = float(spearmanr(ha_4x[valid_rel], hb_4x[valid_rel]).statistic) if valid_rel.sum() >= 3 else float("nan")
        r_1x_vs_4x = float(pearsonr(c_1x[np.isfinite(c_1x) & np.isfinite(c_4x)], c_4x[np.isfinite(c_1x) & np.isfinite(c_4x)]).statistic)

        lp = tl_prim[i]
        tf = t_fracs[i]
        keep_edge = tf >= EDGE_TISSUE_THRESH
        m_all = (lp == 0) | (lp == 1)
        m_edge = m_all & keep_edge

        tot_all_tiles_before += int(len(lp))
        tot_all_tiles_after += int(np.sum(keep_edge))

        n_tum_before = int(np.sum(lp == 1)) if bool(has_xml_arr[i]) else 0
        n_tum_after = int(np.sum((lp == 1) & keep_edge)) if bool(has_xml_arr[i]) else 0
        n_tum_removed = n_tum_before - n_tum_after
        if bool(has_xml_arr[i]):
            tot_tum_tiles_before += n_tum_before
            tot_tum_tiles_after += n_tum_after

        if bool(has_xml_arr[i]):
            ic_1x_all = _eval_auroc(lp, m_all, c_1x)
            ic_4x_all = _eval_auroc(lp, m_all, c_4x)
            ln_all = _eval_auroc(lp, m_all, lin_sc)
            ab_all = _eval_auroc(lp, m_all, ab_sc)
            rn_all = _eval_auroc(lp, m_all, rnd_sc)

            ic_1x_edge = _eval_auroc(lp, m_edge, c_1x)
            ic_4x_edge = _eval_auroc(lp, m_edge, c_4x)
            ln_edge = _eval_auroc(lp, m_edge, lin_sc)
            ab_edge = _eval_auroc(lp, m_edge, ab_sc)
            rn_edge = _eval_auroc(lp, m_edge, rnd_sc)
        else:
            ic_1x_all = ic_4x_all = ln_all = ab_all = rn_all = float("nan")
            ic_1x_edge = ic_4x_edge = ln_edge = ab_edge = rn_edge = float("nan")

        ok_tf_all = np.isfinite(c_4x) & np.isfinite(tf)
        rho_tf_4x_all = float(spearmanr(c_4x[ok_tf_all], tf[ok_tf_all]).statistic) if (ok_tf_all.sum() >= 3 and np.std(tf[ok_tf_all]) > 0) else float("nan")
        ok_tf_edge = ok_tf_all & keep_edge
        rho_tf_4x_edge = float(spearmanr(c_4x[ok_tf_edge], tf[ok_tf_edge]).statistic) if (ok_tf_edge.sum() >= 3 and np.std(tf[ok_tf_edge]) > 0) else float("nan")

        rows.append(
            {
                "slide_id": sid,
                "slide_label": int(y_arr[i]),
                "has_xml": bool(has_xml_arr[i]),
                "center": int(c_arr[i]),
                "lesion_stratum": lesion_strata[i],
                "lesion_class": lesion_classes[i],
                "largest_lesion_mm": float(largest_mm[i]),
                "n_tiles_total": int(len(lp)),
                "n_tiles_kept_edge": int(np.sum(keep_edge)),
                "n_tiles_removed_edge": int(np.sum(~keep_edge)),
                "n_tumour_tiles_before_edge": n_tum_before,
                "n_tumour_tiles_after_edge": n_tum_after,
                "n_tumour_tiles_removed_edge": n_tum_removed,
                "s_total_4x": int(s_total_4x[i]),
                "median_tile_appearances_4x": float(np.median(icmil_4x_counts[i])),
                "split_half_r_1x_locked": float(locked_df.loc[sid, "split_half_pearson_r"]),
                "split_half_r_4x": round(sh_r_4x, 4) if np.isfinite(sh_r_4x) else float("nan"),
                "split_half_rho_4x": round(sh_rho_4x, 4) if np.isfinite(sh_rho_4x) else float("nan"),
                "pearson_r_1x_vs_4x": round(r_1x_vs_4x, 4) if np.isfinite(r_1x_vs_4x) else float("nan"),
                "icmil_auroc_1x_all": round(ic_1x_all, 4) if np.isfinite(ic_1x_all) else float("nan"),
                "icmil_auroc_4x_all": round(ic_4x_all, 4) if np.isfinite(ic_4x_all) else float("nan"),
                "linear_auroc_all": round(ln_all, 4) if np.isfinite(ln_all) else float("nan"),
                "abmil_auroc_all": round(ab_all, 4) if np.isfinite(ab_all) else float("nan"),
                "random_auroc_all": round(rn_all, 4) if np.isfinite(rn_all) else float("nan"),
                "icmil_auroc_1x_edge": round(ic_1x_edge, 4) if np.isfinite(ic_1x_edge) else float("nan"),
                "icmil_auroc_4x_edge": round(ic_4x_edge, 4) if np.isfinite(ic_4x_edge) else float("nan"),
                "linear_auroc_edge": round(ln_edge, 4) if np.isfinite(ln_edge) else float("nan"),
                "abmil_auroc_edge": round(ab_edge, 4) if np.isfinite(ab_edge) else float("nan"),
                "random_auroc_edge": round(rn_edge, 4) if np.isfinite(rn_edge) else float("nan"),
                "spearman_4x_vs_tissue_frac_all": round(rho_tf_4x_all, 4) if np.isfinite(rho_tf_4x_all) else float("nan"),
                "spearman_4x_vs_tissue_frac_edge": round(rho_tf_4x_edge, 4) if np.isfinite(rho_tf_4x_edge) else float("nan"),
                "icmil_4x_max_contrib_all": round(float(np.nanmax(c_4x)), 6),
                "icmil_4x_max_contrib_edge": round(float(np.nanmax(c_4x[keep_edge])), 6) if keep_edge.any() else float("nan"),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"posthoc_4x_per_slide_{cohort}.csv", index=False)

    pos_all = df[df["has_xml"] & df["icmil_auroc_4x_all"].notna()].copy()
    pos_edge = df[df["has_xml"] & df["icmil_auroc_4x_edge"].notna()].copy()
    dropped_slides_edge = df[df["has_xml"] & df["icmil_auroc_4x_edge"].isna()][["slide_id", "lesion_class", "largest_lesion_mm", "n_tumour_tiles_before_edge"]].to_dict("records")

    summary: dict[str, Any] = {
        "status": "POST-HOC",
        "cohort": cohort,
        "subset_multiplier": SUBSET_MULTIPLIER,
        "edge_tissue_fraction_threshold": EDGE_TISSUE_THRESH,
        "n_slides_total": int(len(df)),
        "n_annotated_tumour_slides": int(len(pos_all)),
        "min_median_tile_appearances_4x": float(df["median_tile_appearances_4x"].min()),
        "median_tile_appearances_4x_cohort_median": float(df["median_tile_appearances_4x"].median()),
        "reliability_comparison": {
            "locked_1x_pearson_r_median_all": round(float(df["split_half_r_1x_locked"].median()), 4),
            "locked_1x_pearson_r_median_tumour": round(float(pos_all["split_half_r_1x_locked"].median()), 4),
            "locked_1x_pearson_r_min_all": round(float(df["split_half_r_1x_locked"].min()), 4),
            "posthoc_4x_pearson_r_median_all": round(float(df["split_half_r_4x"].median()), 4),
            "posthoc_4x_pearson_r_median_tumour": round(float(pos_all["split_half_r_4x"].median()), 4),
            "posthoc_4x_pearson_r_min_all": round(float(df["split_half_r_4x"].min()), 4),
            "posthoc_4x_spearman_rho_median_all": round(float(df["split_half_rho_4x"].median()), 4),
            "pearson_r_1x_vs_4x_median": round(float(df["pearson_r_1x_vs_4x"].median()), 4),
        },
        "primary_gt0_all_tiles": {
            "locked_1x": _group_table(pos_all, "icmil_auroc_1x_all", "linear_auroc_all", "abmil_auroc_all", "random_auroc_all", 0),
            "posthoc_4x": _group_table(pos_all, "icmil_auroc_4x_all", "linear_auroc_all", "abmil_auroc_all", "random_auroc_all", 20),
            "delta_4x_minus_1x": slide_bootstrap_ci((pos_all["icmil_auroc_4x_all"] - pos_all["icmil_auroc_1x_all"]).to_numpy(), seed=BOOT_SEED + 30),
        },
        "edge_filter_tissue_ge_050": {
            "all_tiles_before": int(tot_all_tiles_before),
            "all_tiles_after": int(tot_all_tiles_after),
            "all_tiles_removed": int(tot_all_tiles_before - tot_all_tiles_after),
            "all_tiles_removed_pct": round(100.0 * (tot_all_tiles_before - tot_all_tiles_after) / max(tot_all_tiles_before, 1), 2),
            "tumour_tiles_before": int(tot_tum_tiles_before),
            "tumour_tiles_after": int(tot_tum_tiles_after),
            "tumour_tiles_removed": int(tot_tum_tiles_before - tot_tum_tiles_after),
            "tumour_tiles_removed_pct": round(100.0 * (tot_tum_tiles_before - tot_tum_tiles_after) / max(tot_tum_tiles_before, 1), 2),
            "slides_with_any_tumour_tile_removed": int((pos_all["n_tumour_tiles_removed_edge"] > 0).sum()),
            "n_tumour_slides_evaluable_after_edge": int(len(pos_edge)),
            "slides_losing_all_tumour_tiles": dropped_slides_edge,
            "locked_1x_edge": _group_table(pos_edge, "icmil_auroc_1x_edge", "linear_auroc_edge", "abmil_auroc_edge", "random_auroc_edge", 40),
            "posthoc_4x_edge": _group_table(pos_edge, "icmil_auroc_4x_edge", "linear_auroc_edge", "abmil_auroc_edge", "random_auroc_edge", 60),
            "spearman_4x_vs_tissue_frac_all_median": round(float(df["spearman_4x_vs_tissue_frac_all"].median()), 4),
            "spearman_4x_vs_tissue_frac_edge_median": round(float(df["spearman_4x_vs_tissue_frac_edge"].median()), 4),
        },
        "strata_gt_2mm_vs_le_2mm_4x": {
            st: _group_table(pos_all[pos_all["lesion_stratum"] == st], "icmil_auroc_4x_all", "linear_auroc_all", "abmil_auroc_all", "random_auroc_all", 100 + idx * 10)
            for idx, st in enumerate(sorted(pos_all["lesion_stratum"].unique()))
        },
        "strata_lesion_class_4x": {
            cls: _group_table(pos_all[pos_all["lesion_class"] == cls], "icmil_auroc_4x_all", "linear_auroc_all", "abmil_auroc_all", "random_auroc_all", 200 + idx * 10)
            for idx, cls in enumerate(sorted(pos_all["lesion_class"].unique()))
        },
        "per_centre_4x_all_tiles": {
            f"centre_{int(c)}": _group_table(pos_all[pos_all["center"] == c], "icmil_auroc_4x_all", "linear_auroc_all", "abmil_auroc_all", "random_auroc_all", 300 + int(c) * 10)
            for c in sorted(pos_all["center"].unique())
        },
        "per_centre_4x_edge_filtered": {
            f"centre_{int(c)}": _group_table(pos_edge[pos_edge["center"] == c], "icmil_auroc_4x_edge", "linear_auroc_edge", "abmil_auroc_edge", "random_auroc_edge", 400 + int(c) * 10)
            for c in sorted(pos_edge["center"].unique())
        },
        "elapsed_sec": round(float(time.perf_counter() - t0), 2),
    }

    if render_overlays:
        overlays = render_six_posthoc_overlays(
            df_posthoc=df,
            contrib_4x_dir=contrib_4x_dir,
            labels_dir=labels_dir,
            trident_root=trident_root,
            xml_dir=xml_dir,
            out_dir=out_dir / "overlays_4x_edge",
        )
        summary["posthoc_overlays_4x_edge"] = overlays

    (out_dir / f"posthoc_4x_summary_{cohort}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def render_six_posthoc_overlays(
    *,
    df_posthoc: pd.DataFrame,
    contrib_4x_dir: Path,
    labels_dir: Path,
    trident_root: Path,
    xml_dir: Path,
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Re-render the EXACT SAME 6 pre-specified CAMELYON16 slides from 4x contributions with the
    edge filter (tissue_fraction < 0.50 shown in light grey), clearly labelled POST-HOC.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    h5_dir = trident_root / "20x_512px_0px_overlap" / "features_conch_v15"
    thumb_dir = trident_root / "thumbnails"

    # Exact same 6 slides as locked Part 4 (test_104, test_026, test_013, test_069, test_003, test_005)
    fixed_six = [
        ("large_1", "test_104"),
        ("large_2", "test_026"),
        ("small_1", "test_013"),
        ("small_2", "test_069"),
        ("normal_1", "test_003"),
        ("normal_2", "test_005"),
    ]
    by_sid = df_posthoc.set_index("slide_id")
    cmap = plt.get_cmap("RdBu_r")
    rendered: list[dict[str, Any]] = []

    for tag, sid in fixed_six:
        row = by_sid.loc[sid]
        gray = np.asarray(Image.open(thumb_dir / f"{sid}.jpg").convert("L"))
        th, tw = gray.shape[:2]

        with h5py.File(h5_dir / f"{sid}.h5", "r") as hf:
            coords = np.asarray(hf["coords"][:], dtype=np.float64)
            ps_l0 = float(hf["coords"].attrs["patch_size_level0"])
            w_l0 = float(hf["coords"].attrs["level0_width"])
            h_l0 = float(hf["coords"].attrs["level0_height"])

        z = np.load(contrib_4x_dir / f"{sid}.npz")
        contrib = np.asarray(z["icmil_contrib_4x"], dtype=np.float64)
        z.close()

        zl = np.load(labels_dir / f"{sid}_tile_labels.npz")
        tf = np.asarray(zl["tissue_fraction"], dtype=np.float32)
        zl.close()

        keep = tf >= EDGE_TISSUE_THRESH
        sx, sy = tw / w_l0, th / h_l0
        fin_kept = contrib[keep & np.isfinite(contrib)]
        vmax = float(max(abs(np.percentile(fin_kept, 2)), abs(np.percentile(fin_kept, 98)), 1e-4)) if len(fin_kept) else 1e-3

        # Overlay RGBA: kept tiles in RdBu_r (alpha 0.62); edge-filtered tiles (<0.5) in light grey (alpha 0.72)
        overlay_rgba = np.zeros((th, tw, 4), dtype=np.float32)
        for i, (x0, y0) in enumerate(coords):
            c0 = max(0, int(round(x0 * sx)))
            c1 = min(tw, int(round((x0 + ps_l0) * sx)))
            r0 = max(0, int(round(y0 * sy)))
            r1 = min(th, int(round((y0 + ps_l0) * sy)))
            if c1 <= c0 or r1 <= r0:
                continue
            if not keep[i]:
                overlay_rgba[r0:r1, c0:c1, :3] = (0.78, 0.78, 0.78)
                overlay_rgba[r0:r1, c0:c1, 3] = 0.72
            elif np.isfinite(contrib[i]):
                norm_v = 0.5 + 0.5 * float(np.clip(contrib[i] / vmax, -1.0, 1.0))
                rgba = cmap(norm_v)
                overlay_rgba[r0:r1, c0:c1, :3] = rgba[:3]
                overlay_rgba[r0:r1, c0:c1, 3] = 0.62

        components = []
        xml_path = xml_dir / f"{sid}.xml"
        if bool(row["has_xml"]) and xml_path.is_file():
            _g, components = parse_camelyon_xml_geometry(xml_path)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.9), dpi=180)
        if components:
            all_x, all_y = [], []
            for poly in components:
                px, py = poly.exterior.xy
                all_x.extend([x * sx for x in px])
                all_y.extend([y * sy for y in py])
            pad_px = max(45.0, 3.0 * ps_l0 * sx)
            zx0, zx1 = max(0.0, min(all_x) - pad_px), min(float(tw), max(all_x) + pad_px)
            zy0, zy1 = max(0.0, min(all_y) - pad_px), min(float(th), max(all_y) + pad_px)

            for ax, is_zoom in [(ax1, False), (ax2, True)]:
                ax.imshow(gray, cmap="gray", vmin=0, vmax=255)
                ax.imshow(overlay_rgba)
                for poly in components:
                    ext = np.column_stack([np.asarray(poly.exterior.coords)[:, 0] * sx, np.asarray(poly.exterior.coords)[:, 1] * sy])
                    ax.add_patch(MplPolygon(ext, closed=True, facecolor="none", edgecolor="#000000", linewidth=2.4 if is_zoom else 1.6))
                    ax.add_patch(MplPolygon(ext, closed=True, facecolor="none", edgecolor="#00ff00", linewidth=1.4 if is_zoom else 0.9))
                    for ring in poly.interiors:
                        hole = np.column_stack([np.asarray(ring.coords)[:, 0] * sx, np.asarray(ring.coords)[:, 1] * sy])
                        ax.add_patch(MplPolygon(hole, closed=True, facecolor="none", edgecolor="#ffff00", linewidth=1.0, linestyle="--"))
                if not is_zoom:
                    ax.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, facecolor="none", edgecolor="#ff00ff", linewidth=1.5, linestyle="--"))
                    ax.set_title("POST-HOC Full slide (4x ICMIL + light grey = tissue_frac < 0.5 + green XML)", fontsize=9.5)
                    ax.set_xlim(0, tw); ax.set_ylim(th, 0)
                else:
                    ax.set_title(f"POST-HOC Zoomed lesion ({row['largest_lesion_mm']:.2f} mm; kept {int(row['n_tiles_kept_edge']):,}/{int(row['n_tiles_total']):,} tiles)", fontsize=9.5)
                    ax.set_xlim(zx0, zx1); ax.set_ylim(zy1, zy0)
                ax.set_xticks([]); ax.set_yticks([])
        else:
            ax1.imshow(gray, cmap="gray", vmin=0, vmax=255)
            ax1.set_title("Greyscale thumbnail (normal slide, no tumour XML)", fontsize=10)
            ax1.set_xticks([]); ax1.set_yticks([])
            ax2.imshow(gray, cmap="gray", vmin=0, vmax=255)
            ax2.imshow(overlay_rgba)
            ax2.set_title(f"POST-HOC 4x overlay (light grey = tissue_frac < 0.5; kept {int(row['n_tiles_kept_edge']):,}/{int(row['n_tiles_total']):,})", fontsize=9.5)
            ax2.set_xticks([]); ax2.set_yticks([])

        legend_handles = [Patch(facecolor=(0.78, 0.78, 0.78, 0.85), edgecolor="#666666", label="Filtered edge tile (tissue_frac < 0.5)")]
        ax2.legend(handles=legend_handles, loc="lower right", fontsize=8.5, framealpha=0.88)

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=-vmax, vmax=vmax))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=[ax1, ax2], fraction=0.025, pad=0.02)
        cbar.set_label("POST-HOC 4x ICMIL ΔP(tumour) [clipped at p2/p98 of kept tiles]", fontsize=9.5)

        if pd.notna(row["icmil_auroc_4x_edge"]):
            metric_txt = f"AUROC 4x all={row['icmil_auroc_4x_all']:.4f}, edge={row['icmil_auroc_4x_edge']:.4f}"
        else:
            metric_txt = f"Normal | max ΔP(edge)={row['icmil_4x_max_contrib_edge']:+.4f}"
        fig.suptitle(
            f"POST-HOC 4x + EDGE FILTER — {tag.upper()} CAMELYON16 {sid} ({row['lesion_stratum']}, {row['lesion_class']}) | "
            f"{metric_txt} | split-half r: {row['split_half_r_1x_locked']:.3f} -> {row['split_half_r_4x']:.3f}",
            fontsize=10.5,
            fontweight="bold",
        )
        out_png = out_dir / f"posthoc_4x_edge_{tag}_{sid}.png"
        fig.savefig(out_png, dpi=180, bbox_inches="tight")
        plt.close(fig)
        rendered.append(
            {
                "tag": tag,
                "slide_id": sid,
                "split_half_r_1x": float(row["split_half_r_1x_locked"]),
                "split_half_r_4x": float(row["split_half_r_4x"]),
                "auroc_4x_all": float(row["icmil_auroc_4x_all"]) if pd.notna(row["icmil_auroc_4x_all"]) else None,
                "auroc_4x_edge": float(row["icmil_auroc_4x_edge"]) if pd.notna(row["icmil_auroc_4x_edge"]) else None,
                "png": str(out_png),
            }
        )
    return rendered


def main() -> None:
    parser = argparse.ArgumentParser(description="POST-HOC 4x subset & edge-filter follow-up.")
    parser.add_argument("--cohort", choices=["camelyon16", "camelyon17"], required=True)
    parser.add_argument("--trident-root", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--locked-results-dir", type=Path, required=True)
    parser.add_argument("--xml-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--render-overlays", action="store_true")
    args = parser.parse_args()

    res = run_posthoc_cohort(
        cohort=args.cohort,
        trident_root=args.trident_root,
        labels_dir=args.labels_dir,
        locked_results_dir=args.locked_results_dir,
        xml_dir=args.xml_dir,
        out_dir=args.out_dir,
        render_overlays=args.render_overlays,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
