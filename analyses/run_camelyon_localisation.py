"""CAMELYON16 (Primary) & CAMELYON17 (Secondary) Attribution Localisation Pipeline.

Implements CAMELYON_LOCALISATION_PROTOCOL.md + AMENDMENT_01.md:
- Frozen synthetic-only ICMIL classification checkpoint (icmil_orig/checkpoints/icmil-c5trd795.pt;
  zero training on CAMELYON16 or CAMELYON17).
- Existing CONCH v1.5 768-d features (512 px @ 20x, L0=1024 px) read strictly read-only in place.
- Context size C = 96 (inside icmil_orig trained range [72, 101]), K = 20 patches per subset
  (inside trained Stage 2 range [6, 20]):
    * CAMELYON16 (128 slides: 48 tumour + 80 normal):
      5 repeats of StratifiedKFold(n_splits=4, shuffle=True, random_state=20261200 + d)
      -> C = 96 (36 tumour + 60 normal) context, 32 query per fold; 5 draws per slide.
    * CAMELYON17 (215 slides across 5 centres; 50 XML-annotated, 10 per centre):
      Leave-One-Centre-Out (LOCO): for each held-out centre k in {0..4}, 5 stratified draws of
      C = 96 from the other 4 centres (random_state=20261300 + k*100 + d; zero same-centre
      and zero same-patient slides in context).
- Linear and ABMIL baselines are trained on the EXACT SAME C = 96 context slides of every fold
  and draw as ICMIL, and averaged across the 5 draws per slide.
- Subset count formula (unchanged):
    S_total(M) = max(1000, 100 * ceil(1.10 * 200 * M / (20 * 100))), S_draw = S_total // 5
  guaranteeing median tile appearances >= 200 across the 5 draws.
- Tile labels:
    * PRIMARY:   > 0% overlap vs. 0% (all 48 C16 tumour slides; all 50 C17 annotated slides).
    * SECONDARY: >= 50% overlap vs. 0%, excluding (0%, 50%) (33 C16 slides; 28 C17 slides).
- Modes:
    * --synthetic-dry-run : Gate 3 (128 fake 768-d slides with exact C = 96 4-fold x 5 repeats).
    * --benchmark-runtime : Gate 4 (times 1 median + 1 largest real slide with placeholder labels).
    * --cohort camelyon16 / camelyon17 : Part 4 single locked evaluation run (+ 6 overlay PNGs).
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
import torch

LOCAL_DIR = Path(__file__).resolve().parent
EVAL_ROOT = LOCAL_DIR.parent
ICMIL_ORIG_ROOT = EVAL_ROOT / "icmil_orig"
for p in (str(LOCAL_DIR), str(ICMIL_ORIG_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from analyses.camelyon_baselines import (
    compute_abmil_tile_scores_for_draw,
    compute_linear_tile_scores_for_draw,
    compute_random_tile_scores,
)
from icmil.model import load_icmil
from analyses.camelyon_make_tile_labels import parse_camelyon_xml_geometry

DEFAULT_CKPT_SEED = "c5trd795"
PATCHES_PER_SUBSET = 20
N_CONTEXT_DRAWS = 5
CONTEXT_SIZE = 96
TARGET_MEDIAN_APPEARANCES = 200
BOOT_RESAMPLES = 2000
BOOT_SEED = 20261201
DRAW_BASE_SEED_C16 = 20261200
DRAW_BASE_SEED_C17 = 20261300


def fit_context_slide_pca25(u_ctx: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit slide-level PCA-25 strictly on context slides' mean features (zero query stats)."""
    n_c, d_in = u_ctx.shape
    mu = u_ctx.mean(axis=0, dtype=np.float64)
    sd = np.maximum(u_ctx.std(axis=0, dtype=np.float64), 1e-6)
    u_std = (u_ctx - mu) / sd

    k_eff = min(25, n_c - 1, d_in)
    pca = PCA(n_components=k_eff, svd_solver="full", random_state=seed)
    z_ctx = pca.fit_transform(u_std)
    pc_sd = np.maximum(z_ctx.std(axis=0, dtype=np.float64), 1e-6)

    w_scaled = (pca.components_.T / sd[:, None]) / pc_sd[None, :]
    b_scaled = -(mu @ w_scaled)

    A = np.zeros((d_in, 25), dtype=np.float64)
    b = np.zeros((25,), dtype=np.float64)
    A[:, :k_eff] = w_scaled
    b[:k_eff] = b_scaled
    return A, b


def subsets_required_for_slide(n_tiles: int, target_median_appearances: int = TARGET_MEDIAN_APPEARANCES) -> tuple[int, int]:
    """Unchanged formula ensuring median tile appearances >= 200 across the 5 draws:
      S_total(M) = max(1000, 100 * ceil(1.10 * target * M / (20 * 100)))
      S_draw(M)  = S_total(M) // 5  (always an even integer for clean split-half).
    """
    raw_total = 1.10 * float(target_median_appearances) * float(n_tiles) / float(PATCHES_PER_SUBSET)
    s_total = max(1000, int(math.ceil(raw_total / 100.0)) * 100)
    s_draw = s_total // N_CONTEXT_DRAWS
    return s_total, s_draw


def sample_subsets_exact_wor(rng: np.random.Generator, n_tiles: int, n_subsets: int, k: int = PATCHES_PER_SUBSET) -> np.ndarray:
    """Fast exact uniform sampling of n_subsets k-element subsets without replacement."""
    if n_tiles < k:
        return rng.integers(0, n_tiles, size=(n_subsets, k), dtype=np.int64)
    mat = rng.integers(0, n_tiles, size=(n_subsets, k), dtype=np.int64)
    # Identify any rows with duplicate indices and replace them with exact choice(replace=False)
    sorted_m = np.sort(mat, axis=1)
    dup_rows = np.flatnonzero(np.any(sorted_m[:, 1:] == sorted_m[:, :-1], axis=1))
    for r in dup_rows:
        mat[r] = rng.choice(n_tiles, size=k, replace=False)
    return mat


def compute_contrib_from_subsets(idx_mat: np.ndarray, probs: np.ndarray, n_tiles: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean P(tumour) of subsets containing tile i minus mean P(tumour) of subsets without tile i."""
    n_sub = len(probs)
    flat_idx = idx_mat.reshape(-1)
    flat_p = np.repeat(probs, idx_mat.shape[1])
    cnt_in = np.bincount(flat_idx, minlength=n_tiles).astype(np.int64)
    sum_in = np.bincount(flat_idx, weights=flat_p, minlength=n_tiles).astype(np.float64)
    cnt_out = n_sub - cnt_in
    tot_sum = float(probs.sum())
    contrib = np.full(n_tiles, np.nan, dtype=np.float64)
    valid = (cnt_in >= 1) & (cnt_out >= 1)
    contrib[valid] = (sum_in[valid] / cnt_in[valid]) - ((tot_sum - sum_in[valid]) / cnt_out[valid])
    return contrib, cnt_in


@torch.no_grad()
def evaluate_icmil_subsets_for_context(
    model: torch.nn.Module,
    ctx_bags_proj: list[np.ndarray],
    y_ctx: np.ndarray,
    qry_bags_proj: dict[int, np.ndarray],
    qry_idx_mats: dict[int, np.ndarray],
    n_ctx_views: int,
    seed: int,
    device: torch.device,
    q_chunk: int = 384,
) -> dict[int, np.ndarray]:
    """Evaluate frozen ICMIL P(tumour) over all query subsets paired cyclically across n_ctx_views."""
    rng_ctx = np.random.default_rng(seed)
    n_ctx = len(ctx_bags_proj)
    ens_ctx = np.empty((n_ctx_views, n_ctx, PATCHES_PER_SUBSET, 25), dtype=np.float32)
    for ci in range(n_ctx):
        b_arr = ctx_bags_proj[ci]
        m = len(b_arr)
        for v in range(n_ctx_views):
            sel = rng_ctx.choice(m, size=PATCHES_PER_SUBSET, replace=(m < PATCHES_PER_SUBSET))
            ens_ctx[v, ci] = b_arr[sel]

    y_ctx_t = torch.from_numpy(y_ctx.astype(np.int64)).to(device).unsqueeze(0)
    use_bf16 = device.type == "cuda"
    qry_ids = sorted(qry_bags_proj.keys())
    probs_out: dict[int, np.ndarray] = {qi: np.empty(len(qry_idx_mats[qi]), dtype=np.float64) for qi in qry_ids}

    for v in range(n_ctx_views):
        chunks_np: list[np.ndarray] = []
        slices: list[tuple[int, np.ndarray]] = []
        for qi in qry_ids:
            k_q = len(qry_idx_mats[qi])
            s_idx = np.arange(v, k_q, n_ctx_views, dtype=np.int64)
            if len(s_idx) == 0:
                continue
            chunks_np.append(qry_bags_proj[qi][qry_idx_mats[qi][s_idx]])
            slices.append((qi, s_idx))
        if not chunks_np:
            continue
        q_all = np.concatenate(chunks_np, axis=0)
        n_q_tot = len(q_all)
        X_c = torch.from_numpy(np.ascontiguousarray(ens_ctx[v : v + 1], dtype=np.float32)).to(device)
        probs_flat = np.empty(n_q_tot, dtype=np.float64)

        for q0 in range(0, n_q_tot, q_chunk):
            q1 = min(q0 + q_chunk, n_q_tot)
            X_q = torch.from_numpy(np.ascontiguousarray(q_all[q0:q1], dtype=np.float32)).unsqueeze(0).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(X_c, y_ctx_t, X_q)
            p1 = torch.softmax(logits[0].float(), dim=-1)[:, 1].cpu().numpy().astype(np.float64)
            probs_flat[q0:q1] = p1

        cursor = 0
        for qi, s_idx in slices:
            cnt = len(s_idx)
            probs_out[qi][s_idx] = probs_flat[cursor : cursor + cnt]
            cursor += cnt

    return probs_out


def slide_bootstrap_ci(values: np.ndarray, n_boot: int = BOOT_RESAMPLES, seed: int = BOOT_SEED) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "mean_ci95_low": float("nan"),
            "mean_ci95_high": float("nan"),
            "median": float("nan"),
            "median_ci95_low": float("nan"),
            "median_ci95_high": float("nan"),
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    samp = arr[idx]
    b_means = samp.mean(axis=1)
    b_meds = np.median(samp, axis=1)
    return {
        "n": int(n),
        "mean": round(float(np.mean(arr)), 4),
        "mean_ci95_low": round(float(np.percentile(b_means, 2.5)), 4),
        "mean_ci95_high": round(float(np.percentile(b_means, 97.5)), 4),
        "median": round(float(np.median(arr)), 4),
        "median_ci95_low": round(float(np.percentile(b_meds, 2.5)), 4),
        "median_ci95_high": round(float(np.percentile(b_meds, 97.5)), 4),
    }


def make_camelyon16_draws(
    slide_labels: np.ndarray,
    n_splits: int = 4,
    n_repeats: int = N_CONTEXT_DRAWS,
    base_seed: int = DRAW_BASE_SEED_C16,
) -> list[list[tuple[np.ndarray, np.ndarray, int]]]:
    """5 repeats of StratifiedKFold(n_splits=4): C = 96 context (36 tumour + 60 normal), 32 query."""
    n = len(slide_labels)
    y = slide_labels.astype(np.int64)
    draws: list[list[tuple[np.ndarray, np.ndarray, int]]] = []
    for d in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=base_seed + d)
        pairs: list[tuple[np.ndarray, np.ndarray, int]] = []
        for f_idx, (ctx_idx, qry_idx) in enumerate(skf.split(np.zeros(n), y)):
            ctx_s = np.sort(ctx_idx.astype(np.int64))
            qry_s = np.sort(qry_idx.astype(np.int64))
            assert len(set(ctx_s.tolist()) & set(qry_s.tolist())) == 0
            pairs.append((ctx_s, qry_s, base_seed + d * 1000 + f_idx * 37))
        draws.append(pairs)
    return draws


def make_camelyon17_loco_draws(
    slide_labels: np.ndarray,
    centres: np.ndarray,
    patient_ids: list[str],
    context_size: int = CONTEXT_SIZE,
    n_draws: int = N_CONTEXT_DRAWS,
    base_seed: int = DRAW_BASE_SEED_C17,
) -> list[list[tuple[np.ndarray, np.ndarray, int]]]:
    """Leave-One-Centre-Out (LOCO): for each centre k in {0..4}, 5 stratified draws of C = 96
    from the other 4 centres. Asserts zero same-centre and zero same-patient overlap.
    """
    y = slide_labels.astype(np.int64)
    unique_centres = sorted(int(c) for c in np.unique(centres))
    draws: list[list[tuple[np.ndarray, np.ndarray, int]]] = []
    for d in range(n_draws):
        pairs: list[tuple[np.ndarray, np.ndarray, int]] = []
        for k in unique_centres:
            qry_idx = np.sort(np.flatnonzero(centres == k).astype(np.int64))
            pool_idx = np.sort(np.flatnonzero(centres != k).astype(np.int64))
            seed_kd = base_seed + k * 100 + d
            sss = StratifiedShuffleSplit(n_splits=1, train_size=context_size, random_state=seed_kd)
            sub_pos, _ = next(sss.split(np.zeros(len(pool_idx)), y[pool_idx]))
            ctx_idx = np.sort(pool_idx[sub_pos].astype(np.int64))

            # Strict leakage assertions
            assert len(ctx_idx) == context_size
            assert len(set(ctx_idx.tolist()) & set(qry_idx.tolist())) == 0
            assert k not in set(int(centres[ci]) for ci in ctx_idx), f"Same-centre leakage for centre {k}!"
            ctx_pats = {patient_ids[int(ci)] for ci in ctx_idx}
            qry_pats = {patient_ids[int(qi)] for qi in qry_idx}
            assert ctx_pats.isdisjoint(qry_pats), f"Same-patient leakage for centre {k}!"

            pairs.append((ctx_idx, qry_idx, seed_kd * 17 + 13))
        draws.append(pairs)
    return draws


def _eval_tile_metrics(y_t: np.ndarray, valid_mask: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    """Return (tile_auroc, top8_precision) over tiles where valid_mask is True."""
    ym = y_t[valid_mask]
    if not (np.any(ym == 1) and np.any(ym == 0)):
        return float("nan"), float("nan")
    vm = score[valid_mask]
    ok = np.isfinite(vm)
    if not (np.any(ym[ok] == 1) and np.any(ym[ok] == 0)):
        return float("nan"), float("nan")
    auroc = float(roc_auc_score(ym[ok], vm[ok]))
    order = np.argsort(np.where(np.isfinite(vm), vm, -np.inf))[::-1]
    k = min(8, len(order))
    top8 = float(np.mean(ym[order[:k]] == 1))
    return auroc, top8


def run_pipeline_on_dataset(
    *,
    cohort_name: str,
    slide_ids: list[str],
    slide_labels: np.ndarray,
    has_xml: np.ndarray,
    centres: np.ndarray,
    lesion_strata: list[str],
    lesion_classes: list[str],
    largest_lesion_mm: list[float],
    bags: list[np.ndarray],
    tile_labels_primary_list: list[np.ndarray],
    tile_labels_ge50_list: list[np.ndarray],
    tissue_fracs_list: list[np.ndarray],
    pen_flags_list: list[np.ndarray],
    draws: list[list[tuple[np.ndarray, np.ndarray, int]]],
    out_dir: Path,
    ckpt_seed: str = DEFAULT_CKPT_SEED,
    n_ctx_views: int = 20,
    target_median_appearances: int = TARGET_MEDIAN_APPEARANCES,
    save_contrib_npz: bool = True,
    extra_null_masks: dict[int, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run frozen ICMIL + matched-fold Linear & ABMIL + Random localisation pipeline."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_slides = len(slide_ids)
    feat_dim = int(bags[0].shape[1])
    slide_means = np.stack([b.mean(axis=0, dtype=np.float64) for b in bags], axis=0)
    context_size = int(len(draws[0][0][0]))

    print(f"[{cohort_name}] Loading frozen icmil_orig checkpoint '{ckpt_seed}' on {device} (N={n_slides}, D={feat_dim}, C={context_size})...", flush=True)
    icmil_model = load_icmil(source=ICMIL_ORIG_ROOT / "checkpoints", seed=ckpt_seed, device=device)
    icmil_model.eval()

    s_total_per_slide: list[int] = []
    s_draw_per_slide: list[int] = []
    for b in bags:
        st, sd = subsets_required_for_slide(len(b), target_median_appearances=target_median_appearances)
        s_total_per_slide.append(st)
        s_draw_per_slide.append(sd)

    icmil_contrib_draws: list[list[np.ndarray]] = [[] for _ in range(n_slides)]
    icmil_half_a_draws: list[list[np.ndarray]] = [[] for _ in range(n_slides)]
    icmil_half_b_draws: list[list[np.ndarray]] = [[] for _ in range(n_slides)]
    icmil_total_counts: list[np.ndarray] = [np.zeros(len(b), dtype=np.int64) for b in bags]
    icmil_slide_probs_draws: list[list[float]] = [[] for _ in range(n_slides)]

    linear_scores_draws: list[list[np.ndarray]] = [[] for _ in range(n_slides)]
    linear_slide_probs_draws: list[list[float]] = [[] for _ in range(n_slides)]

    abmil_scores_draws: list[list[np.ndarray]] = [[] for _ in range(n_slides)]
    abmil_slide_probs_draws: list[list[float]] = [[] for _ in range(n_slides)]

    total_folds = sum(len(dp) for dp in draws)
    fold_counter = 0
    for d_idx, draw_pairs in enumerate(draws):
        for pair_i, (ctx_idx, qry_idx, fold_seed) in enumerate(draw_pairs):
            fold_counter += 1
            tf0 = time.perf_counter()
            assert len(set(ctx_idx.tolist()) & set(qry_idx.tolist())) == 0, "Context/query overlap!"

            # 1. Context-only slide-PCA25 + frozen ICMIL
            A_z, b_z = fit_context_slide_pca25(slide_means[ctx_idx], seed=fold_seed)
            ctx_proj = [(bags[int(ci)].astype(np.float64) @ A_z + b_z).astype(np.float32) for ci in ctx_idx]
            qry_proj = {int(qi): (bags[int(qi)].astype(np.float64) @ A_z + b_z).astype(np.float32) for qi in qry_idx}

            qry_idx_mats: dict[int, np.ndarray] = {}
            for qi in qry_idx:
                qi_i = int(qi)
                rng_q = np.random.default_rng(fold_seed * 1009 + qi_i * 31)
                qry_idx_mats[qi_i] = sample_subsets_exact_wor(rng_q, len(bags[qi_i]), s_draw_per_slide[qi_i])

            probs_map = evaluate_icmil_subsets_for_context(
                icmil_model,
                ctx_proj,
                slide_labels[ctx_idx],
                qry_proj,
                qry_idx_mats,
                n_ctx_views=n_ctx_views,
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

                icmil_contrib_draws[qi_i].append(c_all)
                icmil_half_a_draws[qi_i].append(c_ha)
                icmil_half_b_draws[qi_i].append(c_hb)
                icmil_total_counts[qi_i] += cnt_all
                icmil_slide_probs_draws[qi_i].append(float(np.mean(p_vec)))

            # 2. Linear baseline on exact same C = 96 context slides
            lin_tiles, lin_probs = compute_linear_tile_scores_for_draw(
                bags, slide_means, slide_labels, ctx_idx, qry_idx, seed=fold_seed
            )
            for qi in qry_idx:
                qi_i = int(qi)
                linear_scores_draws[qi_i].append(lin_tiles[qi_i])
                linear_slide_probs_draws[qi_i].append(lin_probs[qi_i])

            # 3. ABMIL baseline on exact same C = 96 context slides
            ab_tiles, ab_probs = compute_abmil_tile_scores_for_draw(
                bags, slide_labels, ctx_idx, qry_idx, seed=fold_seed + 50000, device=device
            )
            for qi in qry_idx:
                qi_i = int(qi)
                abmil_scores_draws[qi_i].append(ab_tiles[qi_i])
                abmil_slide_probs_draws[qi_i].append(ab_probs[qi_i])

            print(
                f"  [{cohort_name}] fold {fold_counter:2d}/{total_folds} (repeat {d_idx}, split {pair_i}, C={len(ctx_idx)}, Q={len(qry_idx)}) "
                f"done in {time.perf_counter() - tf0:.1f}s (elapsed {time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    # Verify every slide got exactly N_CONTEXT_DRAWS draws
    for i in range(n_slides):
        assert len(icmil_contrib_draws[i]) == N_CONTEXT_DRAWS, f"Slide {slide_ids[i]} got {len(icmil_contrib_draws[i])} draws!"
        assert len(linear_scores_draws[i]) == N_CONTEXT_DRAWS
        assert len(abmil_scores_draws[i]) == N_CONTEXT_DRAWS

    rand_scores = compute_random_tile_scores([len(b) for b in bags])

    contrib_dir = out_dir / "contrib_npz"
    if save_contrib_npz:
        contrib_dir.mkdir(parents=True, exist_ok=True)

    per_slide_rows: list[dict[str, Any]] = []
    null_control_aurocs_icmil: list[float] = []
    null_control_aurocs_lin: list[float] = []
    null_control_aurocs_abmil: list[float] = []

    for i in range(n_slides):
        c_avg = np.nanmean(np.stack(icmil_contrib_draws[i], axis=0), axis=0)
        c_ha_avg = np.nanmean(np.stack(icmil_half_a_draws[i], axis=0), axis=0)
        c_hb_avg = np.nanmean(np.stack(icmil_half_b_draws[i], axis=0), axis=0)
        lin_avg = np.mean(np.stack(linear_scores_draws[i], axis=0), axis=0)
        ab_avg = np.mean(np.stack(abmil_scores_draws[i], axis=0), axis=0)
        rnd_sc = rand_scores[i]

        if save_contrib_npz:
            np.savez_compressed(
                contrib_dir / f"{slide_ids[i]}.npz",
                icmil_contrib=c_avg.astype(np.float32),
                linear_score=lin_avg.astype(np.float32),
                abmil_attn=ab_avg.astype(np.float32),
            )

        valid_rel = np.isfinite(c_ha_avg) & np.isfinite(c_hb_avg)
        sh_r = float(pearsonr(c_ha_avg[valid_rel], c_hb_avg[valid_rel]).statistic) if valid_rel.sum() >= 3 else float("nan")
        sh_rho = float(spearmanr(c_ha_avg[valid_rel], c_hb_avg[valid_rel]).statistic) if valid_rel.sum() >= 3 else float("nan")

        # PRIMARY (>0% vs 0%)
        t_prim = tile_labels_primary_list[i]
        m_prim = (t_prim == 0) | (t_prim == 1)
        if bool(has_xml[i]):
            ic_p_auc, ic_p_t8 = _eval_tile_metrics(t_prim, m_prim, c_avg)
            ln_p_auc, ln_p_t8 = _eval_tile_metrics(t_prim, m_prim, lin_avg)
            ab_p_auc, ab_p_t8 = _eval_tile_metrics(t_prim, m_prim, ab_avg)
            rn_p_auc, _ = _eval_tile_metrics(t_prim, m_prim, rnd_sc)
            chance_p = float(np.mean(t_prim[m_prim] == 1)) if m_prim.any() else float("nan")
        else:
            ic_p_auc = ln_p_auc = ab_p_auc = rn_p_auc = float("nan")
            ic_p_t8 = ln_p_t8 = ab_p_t8 = chance_p = float("nan")

        # SECONDARY (>=50% vs 0%, excluding (0, 50%))
        t_50 = tile_labels_ge50_list[i]
        m_50 = (t_50 == 0) | (t_50 == 1)
        if bool(has_xml[i]):
            ic_50_auc, ic_50_t8 = _eval_tile_metrics(t_50, m_50, c_avg)
            ln_50_auc, _ = _eval_tile_metrics(t_50, m_50, lin_avg)
            ab_50_auc, _ = _eval_tile_metrics(t_50, m_50, ab_avg)
            rn_50_auc, _ = _eval_tile_metrics(t_50, m_50, rnd_sc)
            chance_50 = float(np.mean(t_50[m_50] == 1)) if (m_50.any() and np.any(t_50[m_50] == 1)) else float("nan")
        else:
            ic_50_auc = ln_50_auc = ab_50_auc = rn_50_auc = ic_50_t8 = chance_50 = float("nan")

        # Artefact checks
        tf_arr = tissue_fracs_list[i]
        pf_arr = pen_flags_list[i]
        ok_tf = np.isfinite(c_avg) & np.isfinite(tf_arr)
        rho_tf = float(spearmanr(c_avg[ok_tf], tf_arr[ok_tf]).statistic) if (ok_tf.sum() >= 3 and np.std(tf_arr[ok_tf]) > 0) else float("nan")
        top8_all_idx = np.argsort(np.where(np.isfinite(c_avg), c_avg, -np.inf))[::-1][: min(8, len(c_avg))]
        pen_top8_rate = float(np.mean(pf_arr[top8_all_idx])) if len(top8_all_idx) > 0 else 0.0

        if extra_null_masks is not None and i in extra_null_masks:
            nm = extra_null_masks[i]
            null_control_aurocs_icmil.append(float(roc_auc_score(nm, np.nan_to_num(c_avg, nan=0.0))))
            null_control_aurocs_lin.append(float(roc_auc_score(nm, lin_avg)))
            null_control_aurocs_abmil.append(float(roc_auc_score(nm, ab_avg)))

        per_slide_rows.append(
            {
                "slide_id": slide_ids[i],
                "slide_label": int(slide_labels[i]),
                "has_xml": bool(has_xml[i]),
                "center": int(centres[i]),
                "lesion_stratum": lesion_strata[i],
                "lesion_class": lesion_classes[i],
                "largest_lesion_mm": float(largest_lesion_mm[i]),
                "n_tiles": int(len(bags[i])),
                "n_tiles_tumour_gt0": int(np.sum(t_prim == 1)),
                "n_tiles_tumour_ge50": int(np.sum(t_50 == 1)),
                "n_tiles_boundary_0_50": int(np.sum(t_50 == -1)),
                "tumour_fraction_chance_gt0": round(chance_p, 6) if np.isfinite(chance_p) else float("nan"),
                "tumour_fraction_chance_ge50": round(chance_50, 6) if np.isfinite(chance_50) else float("nan"),
                "s_total_subsets": int(s_total_per_slide[i]),
                "median_tile_appearances": float(np.median(icmil_total_counts[i])),
                "split_half_pearson_r": round(sh_r, 4) if np.isfinite(sh_r) else float("nan"),
                "split_half_spearman_rho": round(sh_rho, 4) if np.isfinite(sh_rho) else float("nan"),
                "icmil_tile_auroc": round(ic_p_auc, 4) if np.isfinite(ic_p_auc) else float("nan"),
                "linear_tile_auroc": round(ln_p_auc, 4) if np.isfinite(ln_p_auc) else float("nan"),
                "abmil_tile_auroc": round(ab_p_auc, 4) if np.isfinite(ab_p_auc) else float("nan"),
                "random_tile_auroc": round(rn_p_auc, 4) if np.isfinite(rn_p_auc) else float("nan"),
                "icmil_top8_precision": round(ic_p_t8, 4) if np.isfinite(ic_p_t8) else float("nan"),
                "linear_top8_precision": round(ln_p_t8, 4) if np.isfinite(ln_p_t8) else float("nan"),
                "abmil_top8_precision": round(ab_p_t8, 4) if np.isfinite(ab_p_t8) else float("nan"),
                "icmil_tile_auroc_ge50": round(ic_50_auc, 4) if np.isfinite(ic_50_auc) else float("nan"),
                "linear_tile_auroc_ge50": round(ln_50_auc, 4) if np.isfinite(ln_50_auc) else float("nan"),
                "abmil_tile_auroc_ge50": round(ab_50_auc, 4) if np.isfinite(ab_50_auc) else float("nan"),
                "random_tile_auroc_ge50": round(rn_50_auc, 4) if np.isfinite(rn_50_auc) else float("nan"),
                "icmil_top8_precision_ge50": round(ic_50_t8, 4) if np.isfinite(ic_50_t8) else float("nan"),
                "icmil_max_contrib": round(float(np.nanmax(c_avg)), 6),
                "artefact_spearman_tissue_frac": round(rho_tf, 4) if np.isfinite(rho_tf) else float("nan"),
                "artefact_pen_ink_top8_rate": round(pen_top8_rate, 4),
                "artefact_pen_ink_slide_rate": round(float(np.mean(pf_arr)), 4),
                "icmil_slide_prob": round(float(np.mean(icmil_slide_probs_draws[i])), 6),
                "linear_slide_prob": round(float(np.mean(linear_slide_probs_draws[i])), 6),
                "abmil_slide_prob": round(float(np.mean(abmil_slide_probs_draws[i])), 6),
            }
        )

    df = pd.DataFrame(per_slide_rows)
    df.to_csv(out_dir / "per_slide_localisation.csv", index=False)

    pos_df = df[df["has_xml"] & df["icmil_tile_auroc"].notna()].copy()
    pos50_df = df[df["has_xml"] & df["icmil_tile_auroc_ge50"].notna()].copy()
    neg_df = df[df["slide_label"] == 0].copy()

    # Primary endpoint (>0% vs 0%)
    prim_ic = slide_bootstrap_ci(pos_df["icmil_tile_auroc"].to_numpy(), seed=BOOT_SEED)
    prim_passed = bool((prim_ic["median"] >= 0.80) and (prim_ic["mean_ci95_low"] > 0.50))
    diff_lin = slide_bootstrap_ci((pos_df["icmil_tile_auroc"] - pos_df["linear_tile_auroc"]).to_numpy(), seed=BOOT_SEED + 1)
    diff_ab = slide_bootstrap_ci((pos_df["icmil_tile_auroc"] - pos_df["abmil_tile_auroc"]).to_numpy(), seed=BOOT_SEED + 2)

    # Secondary endpoint (>=50% vs 0%, excl boundary)
    sec50_ic = slide_bootstrap_ci(pos50_df["icmil_tile_auroc_ge50"].to_numpy(), seed=BOOT_SEED + 20)
    sec50_lin = slide_bootstrap_ci(pos50_df["linear_tile_auroc_ge50"].to_numpy(), seed=BOOT_SEED + 21)
    sec50_ab = slide_bootstrap_ci(pos50_df["abmil_tile_auroc_ge50"].to_numpy(), seed=BOOT_SEED + 22)
    sec50_rnd = slide_bootstrap_ci(pos50_df["random_tile_auroc_ge50"].to_numpy(), seed=BOOT_SEED + 23)
    sec50_diff_lin = slide_bootstrap_ci((pos50_df["icmil_tile_auroc_ge50"] - pos50_df["linear_tile_auroc_ge50"]).to_numpy(), seed=BOOT_SEED + 24)
    sec50_diff_ab = slide_bootstrap_ci((pos50_df["icmil_tile_auroc_ge50"] - pos50_df["abmil_tile_auroc_ge50"]).to_numpy(), seed=BOOT_SEED + 25)

    def _group_stats(sub: pd.DataFrame, seed_offset: int) -> dict[str, Any]:
        return {
            "n_slides": int(len(sub)),
            "icmil": slide_bootstrap_ci(sub["icmil_tile_auroc"].to_numpy(), seed=BOOT_SEED + seed_offset),
            "linear": slide_bootstrap_ci(sub["linear_tile_auroc"].to_numpy(), seed=BOOT_SEED + seed_offset + 1),
            "abmil": slide_bootstrap_ci(sub["abmil_tile_auroc"].to_numpy(), seed=BOOT_SEED + seed_offset + 2),
            "random": slide_bootstrap_ci(sub["random_tile_auroc"].to_numpy(), seed=BOOT_SEED + seed_offset + 3),
        }

    strata_summary = {
        st_name: _group_stats(pos_df[pos_df["lesion_stratum"] == st_name], 100 + idx * 10)
        for idx, st_name in enumerate(sorted(pos_df["lesion_stratum"].unique()))
    }
    class_summary = {
        cls_name: _group_stats(pos_df[pos_df["lesion_class"] == cls_name], 200 + idx * 10)
        for idx, cls_name in enumerate(sorted(pos_df["lesion_class"].unique()))
    }
    centre_summary = {
        f"centre_{int(c)}": _group_stats(pos_df[pos_df["center"] == c], 300 + int(c) * 10)
        for c in sorted(pos_df["center"].unique())
    }

    # Normal vs tumour slide max contribution & slide-level AUROCs
    max_contrib_auroc_all = float(roc_auc_score(df["slide_label"].to_numpy(), df["icmil_max_contrib"].to_numpy()))
    xml_or_neg = df[df["has_xml"] | (df["slide_label"] == 0)]
    max_contrib_auroc_ann = float(roc_auc_score(xml_or_neg["slide_label"].to_numpy(), xml_or_neg["icmil_max_contrib"].to_numpy()))

    summary = {
        "cohort": cohort_name,
        "n_slides_total": int(len(df)),
        "n_tumour_slides_annotated": int(len(pos_df)),
        "n_tumour_slides_all": int((df["slide_label"] == 1).sum()),
        "n_normal_slides": int(len(neg_df)),
        "feature_dim": feat_dim,
        "context_size": context_size,
        "n_context_draws": int(N_CONTEXT_DRAWS),
        "ckpt_seed": ckpt_seed,
        "min_median_tile_appearances": float(df["median_tile_appearances"].min()),
        "split_half_reliability": {
            "pearson_r_median": round(float(df["split_half_pearson_r"].median()), 4),
            "pearson_r_min": round(float(df["split_half_pearson_r"].min()), 4),
            "pearson_r_tumour_median": round(float(pos_df["split_half_pearson_r"].median()), 4),
            "spearman_rho_median": round(float(df["split_half_spearman_rho"].median()), 4),
        },
        "primary_endpoint_gt0": {
            "icmil": {**prim_ic, "success_criterion": "median >= 0.80 AND mean_ci95_low > 0.50", "success": prim_passed},
            "linear": slide_bootstrap_ci(pos_df["linear_tile_auroc"].to_numpy(), seed=BOOT_SEED + 3),
            "abmil": slide_bootstrap_ci(pos_df["abmil_tile_auroc"].to_numpy(), seed=BOOT_SEED + 4),
            "random": slide_bootstrap_ci(pos_df["random_tile_auroc"].to_numpy(), seed=BOOT_SEED + 5),
        },
        "paired_differences_gt0": {
            "icmil_minus_linear": {**diff_lin, "better": bool(diff_lin["mean_ci95_low"] > 0.0)},
            "icmil_minus_abmil": {**diff_ab, "better": bool(diff_ab["mean_ci95_low"] > 0.0)},
        },
        "strata_gt_2mm_vs_le_2mm": strata_summary,
        "strata_lesion_class": class_summary,
        "strata_by_centre": centre_summary,
        "secondary_ge50": {
            "n_slides_evaluable": int(len(pos50_df)),
            "icmil": sec50_ic,
            "linear": sec50_lin,
            "abmil": sec50_ab,
            "random": sec50_rnd,
            "icmil_minus_linear": sec50_diff_lin,
            "icmil_minus_abmil": sec50_diff_ab,
        },
        "top8_precision_gt0": {
            "icmil_mean": round(float(pos_df["icmil_top8_precision"].mean()), 4),
            "icmil_median": round(float(pos_df["icmil_top8_precision"].median()), 4),
            "linear_mean": round(float(pos_df["linear_top8_precision"].mean()), 4),
            "abmil_mean": round(float(pos_df["abmil_top8_precision"].mean()), 4),
            "chance_mean": round(float(pos_df["tumour_fraction_chance_gt0"].mean()), 4),
            "chance_median": round(float(pos_df["tumour_fraction_chance_gt0"].median()), 4),
        },
        "top8_precision_ge50": {
            "icmil_mean": round(float(pos50_df["icmil_top8_precision_ge50"].mean()), 4) if len(pos50_df) else float("nan"),
            "icmil_median": round(float(pos50_df["icmil_top8_precision_ge50"].median()), 4) if len(pos50_df) else float("nan"),
            "chance_mean": round(float(pos50_df["tumour_fraction_chance_ge50"].mean()), 4) if len(pos50_df) else float("nan"),
        },
        "artefact_checks": {
            "spearman_contrib_vs_tissue_frac_all": slide_bootstrap_ci(df["artefact_spearman_tissue_frac"].to_numpy(), seed=BOOT_SEED + 30),
            "spearman_contrib_vs_tissue_frac_tumour": slide_bootstrap_ci(pos_df["artefact_spearman_tissue_frac"].to_numpy(), seed=BOOT_SEED + 31),
            "pen_ink_top8_rate_mean_all": round(float(df["artefact_pen_ink_top8_rate"].mean()), 4),
            "pen_ink_top8_rate_mean_tumour": round(float(pos_df["artefact_pen_ink_top8_rate"].mean()), 4),
            "pen_ink_slide_rate_mean_all": round(float(df["artefact_pen_ink_slide_rate"].mean()), 4),
        },
        "normal_vs_tumour_max_contrib": {
            "tumour_annotated_median": round(float(pos_df["icmil_max_contrib"].median()), 5),
            "tumour_annotated_iqr": [round(float(pos_df["icmil_max_contrib"].quantile(0.25)), 5), round(float(pos_df["icmil_max_contrib"].quantile(0.75)), 5)],
            "normal_median": round(float(neg_df["icmil_max_contrib"].median()), 5),
            "normal_iqr": [round(float(neg_df["icmil_max_contrib"].quantile(0.25)), 5), round(float(neg_df["icmil_max_contrib"].quantile(0.75)), 5)],
            "max_contrib_slide_auroc_annotated_vs_normal": round(max_contrib_auroc_ann, 4),
            "max_contrib_slide_auroc_all": round(max_contrib_auroc_all, 4),
        },
        "slide_level_auroc_reported_only": {
            "icmil": round(float(roc_auc_score(df["slide_label"].to_numpy(), df["icmil_slide_prob"].to_numpy())), 4),
            "linear": round(float(roc_auc_score(df["slide_label"].to_numpy(), df["linear_slide_prob"].to_numpy())), 4),
            "abmil": round(float(roc_auc_score(df["slide_label"].to_numpy(), df["abmil_slide_prob"].to_numpy())), 4),
        },
        "elapsed_sec": round(float(time.perf_counter() - t0), 2),
    }
    if null_control_aurocs_icmil:
        summary["synthetic_null_control_slides"] = {
            "n_null_slides": len(null_control_aurocs_icmil),
            "icmil_auroc_mean": round(float(np.mean(null_control_aurocs_icmil)), 4),
            "icmil_auroc_median": round(float(np.median(null_control_aurocs_icmil)), 4),
            "linear_auroc_mean": round(float(np.mean(null_control_aurocs_lin)), 4),
            "abmil_auroc_mean": round(float(np.mean(null_control_aurocs_abmil)), 4),
        }

    (out_dir / "localisation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def render_six_example_overlays(
    *,
    per_slide_csv: Path,
    contrib_dir: Path,
    trident_root: Path,
    xml_dir: Path,
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Render 6 deterministically chosen example overlay PNGs (2 large gt_2mm, 2 small le_2mm,
    2 normal): ICMIL contribution map on a greyscale thumbnail with the XML tumour outline on top.

    Pre-specified deterministic selection (zero cherry-picking):
      - 2 large (gt_2mm): 25th and 75th percentile slides sorted by (largest_lesion_mm, slide_id).
      - 2 small (le_2mm): 25th and 75th percentile slides sorted by (largest_lesion_mm, slide_id).
      - 2 normal: first 2 normal slides sorted by slide_id.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(per_slide_csv)
    h5_dir = trident_root / "20x_512px_0px_overlap" / "features_conch_v15"
    thumb_dir = trident_root / "thumbnails"

    gt2 = df[df["lesion_stratum"] == "gt_2mm"].sort_values(["largest_lesion_mm", "slide_id"]).reset_index(drop=True)
    le2 = df[df["lesion_stratum"] == "le_2mm"].sort_values(["largest_lesion_mm", "slide_id"]).reset_index(drop=True)
    nor = df[df["slide_label"] == 0].sort_values("slide_id").reset_index(drop=True)

    selected: list[tuple[str, pd.Series]] = [
        ("large_1", gt2.iloc[int(0.25 * (len(gt2) - 1))]),
        ("large_2", gt2.iloc[int(0.75 * (len(gt2) - 1))]),
        ("small_1", le2.iloc[int(0.25 * (len(le2) - 1))]),
        ("small_2", le2.iloc[int(0.75 * (len(le2) - 1))]),
        ("normal_1", nor.iloc[0]),
        ("normal_2", nor.iloc[1]),
    ]

    cmap = plt.get_cmap("RdBu_r")
    rendered: list[dict[str, Any]] = []

    for tag, row in selected:
        sid = str(row["slide_id"])
        gray = np.asarray(Image.open(thumb_dir / f"{sid}.jpg").convert("L"))
        th, tw = gray.shape[:2]

        with h5py.File(h5_dir / f"{sid}.h5", "r") as hf:
            coords = np.asarray(hf["coords"][:], dtype=np.float64)
            ps_l0 = float(hf["coords"].attrs["patch_size_level0"])
            w_l0 = float(hf["coords"].attrs["level0_width"])
            h_l0 = float(hf["coords"].attrs["level0_height"])

        z = np.load(contrib_dir / f"{sid}.npz")
        contrib = np.asarray(z["icmil_contrib"], dtype=np.float64)
        z.close()

        sx, sy = tw / w_l0, th / h_l0
        fin = contrib[np.isfinite(contrib)]
        vmax = float(max(abs(np.percentile(fin, 2)), abs(np.percentile(fin, 98)), 1e-4)) if len(fin) else 1e-3

        # Build tile contribution raster at thumbnail scale
        overlay_rgba = np.zeros((th, tw, 4), dtype=np.float32)
        for i, (x0, y0) in enumerate(coords):
            val = contrib[i]
            if not np.isfinite(val):
                continue
            c0 = max(0, int(round(x0 * sx)))
            c1 = min(tw, int(round((x0 + ps_l0) * sx)))
            r0 = max(0, int(round(y0 * sy)))
            r1 = min(th, int(round((y0 + ps_l0) * sy)))
            if c1 <= c0 or r1 <= r0:
                continue
            norm_v = 0.5 + 0.5 * float(np.clip(val / vmax, -1.0, 1.0))
            rgba = cmap(norm_v)
            overlay_rgba[r0:r1, c0:c1, :3] = rgba[:3]
            overlay_rgba[r0:r1, c0:c1, 3] = 0.60

        components = []
        xml_path = xml_dir / f"{sid}.xml"
        if bool(row["has_xml"]) and xml_path.is_file():
            _g, components = parse_camelyon_xml_geometry(xml_path)

        # Render 2-panel figure: full slide + zoomed lesion (for tumour) or raw greyscale + overlay (for normal)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.8), dpi=180)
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
                    ax.set_title("Full slide (greyscale + ICMIL contribution + green XML outline)", fontsize=10)
                    ax.set_xlim(0, tw); ax.set_ylim(th, 0)
                else:
                    ax.set_title(f"Zoomed lesion region (max diam {row['largest_lesion_mm']:.2f} mm)", fontsize=10)
                    ax.set_xlim(zx0, zx1); ax.set_ylim(zy1, zy0)
                ax.set_xticks([]); ax.set_yticks([])
        else:
            ax1.imshow(gray, cmap="gray", vmin=0, vmax=255)
            ax1.set_title("Greyscale thumbnail (normal slide, no tumour XML)", fontsize=10)
            ax1.set_xticks([]); ax1.set_yticks([])
            ax2.imshow(gray, cmap="gray", vmin=0, vmax=255)
            ax2.imshow(overlay_rgba)
            ax2.set_title("ICMIL contribution overlay (same colour scale)", fontsize=10)
            ax2.set_xticks([]); ax2.set_yticks([])

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=-vmax, vmax=vmax))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=[ax1, ax2], fraction=0.025, pad=0.02)
        cbar.set_label("ICMIL patch contribution ΔP(tumour) [clipped at p2/p98]", fontsize=9.5)

        auroc_txt = f"Tile AUROC (>0%) = {row['icmil_tile_auroc']:.4f}" if pd.notna(row["icmil_tile_auroc"]) else f"Normal slide | max ΔP = {row['icmil_max_contrib']:+.4f}"
        fig.suptitle(
            f"{tag.upper()} — CAMELYON16 {sid} ({row['lesion_stratum']}, {row['lesion_class']}, n={int(row['n_tiles']):,} tiles) | "
            f"{auroc_txt} | split-half r = {row['split_half_pearson_r']:.3f}",
            fontsize=11,
            fontweight="bold",
        )
        out_png = out_dir / f"overlay_{tag}_{sid}.png"
        fig.savefig(out_png, dpi=180, bbox_inches="tight")
        plt.close(fig)
        rendered.append({"tag": tag, "slide_id": sid, "lesion_stratum": str(row["lesion_stratum"]), "largest_lesion_mm": float(row["largest_lesion_mm"]), "icmil_tile_auroc": float(row["icmil_tile_auroc"]) if pd.notna(row["icmil_tile_auroc"]) else None, "png": str(out_png)})
    return rendered


def run_synthetic_dry_run_768(out_dir: Path, seed: int = 20261130) -> dict[str, Any]:
    """Gate 3: 768-d synthetic dry run using the EXACT C = 96 (5 repeats of 4-fold) scheme on
    128 fake slides (36 gt_2mm + 12 tiny 5-tile le_2mm + 80 normal/null, 120-180 tiles each).
    """
    rng = np.random.default_rng(seed)
    feat_dim = 768
    bg_basis = rng.standard_normal((16, feat_dim)).astype(np.float64) / math.sqrt(16.0)
    tum_dir = rng.standard_normal(feat_dim).astype(np.float64)
    tum_dir /= np.linalg.norm(tum_dir)
    tum_shift = 12.0 * tum_dir

    slide_ids: list[str] = []
    slide_labels: list[int] = []
    has_xml: list[bool] = []
    centres: list[int] = []
    lesion_strata: list[str] = []
    lesion_classes: list[str] = []
    largest_mm: list[float] = []
    bags: list[np.ndarray] = []
    tl_prim: list[np.ndarray] = []
    tl_50: list[np.ndarray] = []
    t_fracs: list[np.ndarray] = []
    p_flags: list[np.ndarray] = []
    null_masks: dict[int, np.ndarray] = {}

    # 36 gt_2mm planted tumour slides
    for k in range(36):
        n_t = int(rng.integers(120, 180))
        z = rng.standard_normal((n_t, 16))
        x = (z @ bg_basis + 0.6 * rng.standard_normal((n_t, feat_dim))).astype(np.float32)
        n_pos = int(round(0.20 * n_t))
        start = int(rng.integers(10, n_t - n_pos - 10))
        lp = np.zeros(n_t, dtype=np.int8); lp[start : start + n_pos] = 1
        l50 = lp.copy(); l50[max(0, start - 2) : start] = -1
        x[lp == 1] += tum_shift.astype(np.float32)

        slide_ids.append(f"fake_gt2_{k+1:02d}"); slide_labels.append(1); has_xml.append(True); centres.append(k % 2)
        lesion_strata.append("gt_2mm"); lesion_classes.append("macro"); largest_mm.append(round(float(rng.uniform(3.0, 8.0)), 2))
        bags.append(x); tl_prim.append(lp); tl_50.append(l50)
        t_fracs.append(rng.uniform(0.55, 1.0, size=n_t).astype(np.float32)); p_flags.append(rng.random(n_t) < 0.01)

    # 12 tiny 5-tile le_2mm planted slides
    for k in range(12):
        n_t = int(rng.integers(120, 180))
        z = rng.standard_normal((n_t, 16))
        x = (z @ bg_basis + 0.6 * rng.standard_normal((n_t, feat_dim))).astype(np.float32)
        start = int(rng.integers(15, n_t - 20))
        lp = np.zeros(n_t, dtype=np.int8); lp[start : start + 5] = 1
        l50 = np.zeros(n_t, dtype=np.int8); l50[start : start + 5] = (-1 if k < 4 else 1)
        x[lp == 1] += tum_shift.astype(np.float32)

        slide_ids.append(f"fake_tiny5_{k+1:02d}"); slide_labels.append(1); has_xml.append(True); centres.append(k % 2)
        lesion_strata.append("le_2mm"); lesion_classes.append("micro"); largest_mm.append(round(float(rng.uniform(0.2, 0.9)), 2))
        bags.append(x); tl_prim.append(lp); tl_50.append(l50)
        t_fracs.append(rng.uniform(0.55, 1.0, size=n_t).astype(np.float32)); p_flags.append(rng.random(n_t) < 0.01)

    # 80 normal/null slides
    for k in range(80):
        n_t = int(rng.integers(120, 180))
        z = rng.standard_normal((n_t, 16))
        x = (z @ bg_basis + 0.6 * rng.standard_normal((n_t, feat_dim))).astype(np.float32)
        lp = np.zeros(n_t, dtype=np.int8); l50 = np.zeros(n_t, dtype=np.int8)
        dm = np.zeros(n_t, dtype=np.int8); dm[20 : 20 + max(15, n_t // 5)] = 1
        null_masks[len(slide_ids)] = dm
        slide_ids.append(f"fake_normal_{k+1:02d}"); slide_labels.append(0); has_xml.append(False); centres.append(k % 2)
        lesion_strata.append("normal"); lesion_classes.append("negative"); largest_mm.append(0.0)
        bags.append(x); tl_prim.append(lp); tl_50.append(l50)
        t_fracs.append(rng.uniform(0.55, 1.0, size=n_t).astype(np.float32)); p_flags.append(rng.random(n_t) < 0.01)

    y_arr = np.asarray(slide_labels, dtype=np.int64)
    draws = make_camelyon16_draws(y_arr, n_splits=4, n_repeats=N_CONTEXT_DRAWS)
    return run_pipeline_on_dataset(
        cohort_name="synthetic_dry_run_768d_C96",
        slide_ids=slide_ids,
        slide_labels=y_arr,
        has_xml=np.asarray(has_xml, dtype=bool),
        centres=np.asarray(centres, dtype=np.int64),
        lesion_strata=lesion_strata,
        lesion_classes=lesion_classes,
        largest_lesion_mm=largest_mm,
        bags=bags,
        tile_labels_primary_list=tl_prim,
        tile_labels_ge50_list=tl_50,
        tissue_fracs_list=t_fracs,
        pen_flags_list=p_flags,
        draws=draws,
        out_dir=out_dir,
        save_contrib_npz=False,
        extra_null_masks=null_masks,
    )


def run_runtime_benchmark(c16_root: Path, c17_root: Path, out_json: Path) -> dict[str, Any]:
    """Gate 4: Time 1 median-size and 1 largest real CAMELYON16 slide using PLACEHOLDER random
    context labels (ZERO real slide labels, ZERO annotation/mask loading).
    """
    h5_dir = c16_root / "20x_512px_0px_overlap" / "features_conch_v15"
    c16_h5s = sorted(p for p in h5_dir.glob("*.h5") if p.stem not in {"test_049", "test_114"})
    counts = []
    for p in c16_h5s:
        with h5py.File(p, "r") as f:
            counts.append((int(f["features"].shape[0]), p.stem))
    counts.sort()
    med_n, med_sid = counts[len(counts) // 2]
    max_n, max_sid = counts[-1]
    total_subsets_c16 = sum(subsets_required_for_slide(n)[0] for n, _ in counts)

    c17_h5_dir = c17_root / "20x_512px_0px_overlap" / "features_conch_v15"
    c17_counts = []
    for p in sorted(c17_h5_dir.glob("*.h5")):
        with h5py.File(p, "r") as f:
            c17_counts.append(int(f["features"].shape[0]))
    total_subsets_c17 = sum(subsets_required_for_slide(n)[0] for n in c17_counts)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    icmil_model = load_icmil(source=ICMIL_ORIG_ROOT / "checkpoints", seed=DEFAULT_CKPT_SEED, device=device)
    icmil_model.eval()

    # Synthetic 96-slide context (placeholder only; no real outcomes)
    rng = np.random.default_rng(12345)
    ctx_proj = [rng.standard_normal((200, 25)).astype(np.float32) for _ in range(CONTEXT_SIZE)]
    y_ctx = np.array([1] * 36 + [0] * 60, dtype=np.int64)

    timings: dict[str, Any] = {}
    for label, sid, n_t in [("median_slide", med_sid, med_n), ("largest_slide", max_sid, max_n)]:
        with h5py.File(h5_dir / f"{sid}.h5", "r") as f:
            feats = np.asarray(f["features"][:], dtype=np.float32)
        proj = (feats @ rng.standard_normal((768, 25)).astype(np.float32)) / math.sqrt(768.0)
        s_tot, s_draw = subsets_required_for_slide(n_t)
        t0 = time.perf_counter()
        for d in range(N_CONTEXT_DRAWS):
            mat = sample_subsets_exact_wor(rng, n_t, s_draw)
            probs_map = evaluate_icmil_subsets_for_context(
                icmil_model, ctx_proj, y_ctx, {0: proj}, {0: mat}, n_ctx_views=20, seed=100 + d, device=device
            )
            _c, _cnt = compute_contrib_from_subsets(mat, probs_map[0], n_t)
        dt = time.perf_counter() - t0
        timings[label] = {
            "slide_id": sid,
            "n_tiles": n_t,
            "s_total_subsets": s_tot,
            "elapsed_sec_all_5_draws": round(dt, 2),
            "sec_per_1000_subsets": round(dt / (s_tot / 1000.0), 4),
        }

    # Extrapolate using the slower (conservative) sec_per_1000_subsets + ABMIL overhead (~2s/fold x 45 folds)
    sec_per_1k = max(timings["median_slide"]["sec_per_1000_subsets"], timings["largest_slide"]["sec_per_1000_subsets"])
    est_c16_sec = (total_subsets_c16 / 1000.0) * sec_per_1k + 20 * 3.0
    est_c17_sec = (total_subsets_c17 / 1000.0) * sec_per_1k + 25 * 3.0
    est_total_hr = (est_c16_sec + est_c17_sec) / 3600.0

    res = {
        "device": str(device),
        "context_size": CONTEXT_SIZE,
        "timings": timings,
        "c16_n_slides": len(counts),
        "c16_total_subsets": int(total_subsets_c16),
        "c17_n_slides": len(c17_counts),
        "c17_total_subsets": int(total_subsets_c17),
        "est_c16_min": round(est_c16_sec / 60.0, 2),
        "est_c17_min": round(est_c17_sec / 60.0, 2),
        "est_total_min": round((est_c16_sec + est_c17_sec) / 60.0, 2),
        "est_total_hours": round(est_total_hr, 4),
        "passed_under_24h": bool(est_total_hr < 24.0),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def run_real_cohort(
    *,
    cohort: str,
    trident_root: Path,
    labels_dir: Path,
    xml_dir: Path,
    out_dir: Path,
    render_overlays: bool = False,
) -> dict[str, Any]:
    h5_dir = trident_root / "20x_512px_0px_overlap" / "features_conch_v15"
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
    tl_50: list[np.ndarray] = []
    t_fracs: list[np.ndarray] = []
    p_flags: list[np.ndarray] = []

    for _, r in strata_df.iterrows():
        sid = str(r["slide_id"])
        with h5py.File(h5_dir / f"{sid}.h5", "r") as hf:
            feats = np.asarray(hf["features"][:], dtype=np.float32)
        z = np.load(labels_dir / f"{sid}_tile_labels.npz")
        lp = np.asarray(z["tile_label_primary"], dtype=np.int8)
        l50 = np.asarray(z["tile_label_ge50"], dtype=np.int8)
        tf = np.asarray(z["tissue_fraction"], dtype=np.float32)
        pf = np.asarray(z["pen_ink_flag"], dtype=bool)
        z.close()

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
        tl_50.append(l50)
        t_fracs.append(tf)
        p_flags.append(pf)

    y_arr = np.asarray(slide_labels, dtype=np.int64)
    c_arr = np.asarray(centres, dtype=np.int64)
    if cohort == "camelyon16":
        draws = make_camelyon16_draws(y_arr, n_splits=4, n_repeats=N_CONTEXT_DRAWS)
    elif cohort == "camelyon17":
        draws = make_camelyon17_loco_draws(y_arr, c_arr, patient_ids, context_size=CONTEXT_SIZE, n_draws=N_CONTEXT_DRAWS)
    else:
        raise ValueError(f"Unknown cohort: {cohort}")

    summary = run_pipeline_on_dataset(
        cohort_name=cohort,
        slide_ids=slide_ids,
        slide_labels=y_arr,
        has_xml=np.asarray(has_xml, dtype=bool),
        centres=c_arr,
        lesion_strata=lesion_strata,
        lesion_classes=lesion_classes,
        largest_lesion_mm=largest_mm,
        bags=bags,
        tile_labels_primary_list=tl_prim,
        tile_labels_ge50_list=tl_50,
        tissue_fracs_list=t_fracs,
        pen_flags_list=p_flags,
        draws=draws,
        out_dir=out_dir,
        save_contrib_npz=True,
    )

    if render_overlays:
        overlays = render_six_example_overlays(
            per_slide_csv=out_dir / "per_slide_localisation.csv",
            contrib_dir=out_dir / "contrib_npz",
            trident_root=trident_root,
            xml_dir=xml_dir,
            out_dir=out_dir / "overlays",
        )
        summary["example_overlays"] = overlays
        (out_dir / "localisation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="CAMELYON16/17 ICMIL attribution localisation pipeline.")
    parser.add_argument("--synthetic-dry-run", action="store_true", help="Gate 3: 768-d dry run with exact C=96 4-fold x 5 repeats.")
    parser.add_argument("--benchmark-runtime", action="store_true", help="Gate 4: placeholder runtime benchmark on median + largest slide.")
    parser.add_argument("--cohort", choices=["camelyon16", "camelyon17"], default=None)
    parser.add_argument("--trident-root", type=Path, default=None)
    parser.add_argument("--c17-root", type=Path, default=None, help="Used with --benchmark-runtime.")
    parser.add_argument("--labels-dir", type=Path, default=None)
    parser.add_argument("--xml-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--render-overlays", action="store_true")
    args = parser.parse_args()

    if args.synthetic_dry_run:
        res = run_synthetic_dry_run_768(args.out_dir)
    elif args.benchmark_runtime:
        res = run_runtime_benchmark(args.trident_root, args.c17_root, args.out_dir / "runtime_benchmark.json")
    else:
        if not (args.cohort and args.trident_root and args.labels_dir and args.xml_dir):
            raise ValueError("Specify --cohort, --trident-root, --labels-dir, and --xml-dir.")
        res = run_real_cohort(
            cohort=args.cohort,
            trident_root=args.trident_root,
            labels_dir=args.labels_dir,
            xml_dir=args.xml_dir,
            out_dir=args.out_dir,
            render_overlays=args.render_overlays,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
