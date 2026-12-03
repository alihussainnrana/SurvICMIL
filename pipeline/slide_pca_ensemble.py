"""Phase 4B Part 1: Slide-level PCA-25 input evaluation on frozen step-2,000 SurvivalICMIL (NO training).

Strictly adheres to all rules in README.md and LESSONS.md (never reads or references the
held-out split; E: is strictly read-only; SurvICMIL and icmil_orig are untouched):
  - Inside each development draw (context_size in {50, 100, 200}, 20 draws each = 60 draws),
    computes each context patient's mean patch vector directly from their primary-tumour patches.
  - Fits StandardScaler and 25-d PCA strictly on these context slide means only.
  - Projects every patch (context and query) into that 25-d slide-PCA space via the exact
    context-fitted affine map (so the mean of projected patches for every patient equals their
    exact slide-PCA25 vector).
  - Runs frozen checkpoint_step_0002000.pt with ens50x20 (averaging risks across 50 random
    20-patch subsets, not features) across context 50, 100, and 200 (20 draws each), including
    both context_label_shuffle and query_bag_shuffle checks.
  - Compares against ridge_cox c_16 and ridge_cox on the exact same slide-PCA25 means (c_25)
    with B = 2,000 patient-level bootstrap 95% confidence intervals (plus paired comparison
    against Phase 4A's patch-level PCA-25 ens50x20 on the identical 60 draws).
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import torch

EVAL_ROOT = Path(__file__).resolve().parents[1]
ICMIL_SURV_ROOT = EVAL_ROOT / "icmil_surv"
for p_str in (str(EVAL_ROOT), str(ICMIL_SURV_ROOT)):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from pipeline.metrics import (
    compute_eval_horizon_and_grid,
    evaluate_survival_predictions,
    paired_comparison_stats,
    patient_bootstrap_across_draws,
    precompute_query_metric_components,
)
from pipeline.models import fit_predict_ridge_cox
from pipeline.preprocessing import fit_transform_slide_pca
from pipeline.paths_config import assert_writable_path, load_project_paths
from pipeline.split_io import load_context_query_draw, load_dev_pool_manifest
from pipeline.icmil_helpers import predict_survival_icmil_ens20x20
from pipeline.dev_bag_loader import DevBagMemmapStore, ensure_wsi_dev_memmap
from icmil.survival_model import build_survival_icmil
from pipeline.icmil_helpers import assert_context_label_sensitivity, should_skip_finished_outputs


def fit_context_slide_pca25_affine(
    U_ctx: np.ndarray,
    pca_dim: int = 25,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Fit StandardScaler + PCA(25) + PC z-scoring strictly on context slide means ``U_ctx``.

    Returns both:
      - ``(A_z, b_z)``: exact affine map matching ``fit_transform_slide_pca(U_ctx, ..., 25)``
      - ``(A_raw, b_raw)``: affine map ``pca.transform(scaler_in.transform(x))`` prior to PC z-scoring
    Query vectors are never accepted by this function, guaranteeing zero query leakage by construction.
    """
    U_ctx_64 = np.asarray(U_ctx, dtype=np.float64)
    scaler_in = StandardScaler()
    U_ctx_s = scaler_in.fit_transform(U_ctx_64)
    U_ctx_s = np.nan_to_num(U_ctx_s, nan=0.0)

    k_eff = min(int(pca_dim), U_ctx_s.shape[0] - 1, U_ctx_s.shape[1])
    if k_eff != pca_dim:
        raise ValueError(f"Expected effective PCA rank {pca_dim}, got {k_eff} for U_ctx shape {U_ctx_64.shape}")

    pca = PCA(n_components=k_eff, svd_solver="full", random_state=seed)
    Z_ctx_raw = pca.fit_transform(U_ctx_s)  # (C, 25)

    mu_in = np.where(np.isfinite(scaler_in.mean_), scaler_in.mean_, 0.0)  # (1024,)
    scale_in = np.where(np.isfinite(scaler_in.scale_) & (scaler_in.scale_ > 0.0), scaler_in.scale_, 1.0)  # (1024,)
    W = pca.components_.T.astype(np.float64)  # (1024, 25)
    mu_pca = pca.mean_.astype(np.float64)  # (1024,)

    # Raw slide-PCA projection: ((x - mu_in) / scale_in - mu_pca) @ W = x @ A_raw + b_raw
    A_raw = (1.0 / scale_in)[:, None] * W  # (1024, 25)
    b_raw = -((mu_in / scale_in + mu_pca) @ W)  # (25,)

    # Component z-score on context slide means (matching baselines.preprocessing.fit_transform_slide_pca)
    mu_z = np.mean(Z_ctx_raw, axis=0)
    std_z = np.std(Z_ctx_raw, axis=0)
    mu_z = np.where(np.isfinite(mu_z), mu_z, 0.0)
    std_z = np.where(np.isfinite(std_z) & (std_z > 1e-12), std_z, 1.0)

    A_z = A_raw * (1.0 / std_z)[None, :]
    b_z = (b_raw - mu_z) / std_z

    return {
        "A_z": A_z,
        "b_z": b_z,
        "A_raw": A_raw,
        "b_raw": b_raw,
    }


@torch.no_grad()
def build_or_load_all60_slide_pca25_ens50(
    store: DevBagMemmapStore,
    u_all: np.ndarray,
    all_draw_specs: list[tuple[int, int, np.ndarray, np.ndarray]],
    cache_dir: Path,
    device: torch.device,
    n_subsets: int = 50,
) -> tuple[dict[tuple[int, int], tuple[np.ndarray, np.ndarray]], dict[tuple[int, int], Path], dict[str, Any]]:
    """Fit context-only slide-PCA25 for all 60 draws and build/load cached ``(50, 565, 20, 25)``
    float32 patch-subset projections in a single pass over ``store``.
    """
    cache_dir = assert_writable_path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    n_draws = len(all_draw_specs)
    n_dev = len(store.pids)
    feat_dim = 1024

    A_all_f64 = np.zeros((n_draws, feat_dim, 25), dtype=np.float64)
    b_all_f64 = np.zeros((n_draws, 25), dtype=np.float64)
    A_raw_d0: np.ndarray | None = None
    b_raw_d0: np.ndarray | None = None

    slide_pca25_by_draw: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    max_ref_diff = 0.0

    for d_i, (cs, d_idx, ctx_idx, qry_idx) in enumerate(all_draw_specs):
        draw_seed = 10000 + cs * 100 + d_idx
        U_ctx = u_all[ctx_idx]
        U_qry = u_all[qry_idx]

        aff = fit_context_slide_pca25_affine(U_ctx, pca_dim=25, seed=draw_seed)
        A_z, b_z = aff["A_z"], aff["b_z"]
        A_all_f64[d_i] = A_z
        b_all_f64[d_i] = b_z
        if cs == 50 and d_idx == 0:
            A_raw_d0 = aff["A_raw"]
            b_raw_d0 = aff["b_raw"]

        Z_ctx = U_ctx @ A_z + b_z
        Z_qry = U_qry @ A_z + b_z

        # Verify exact algebraic equivalence with baselines.preprocessing.fit_transform_slide_pca
        Z_ctx_ref, Z_qry_ref, k_eff = fit_transform_slide_pca(U_ctx, U_qry, pca_dim=25, seed=draw_seed)
        assert k_eff == 25
        diff = max(float(np.max(np.abs(Z_ctx - Z_ctx_ref))), float(np.max(np.abs(Z_qry - Z_qry_ref))))
        max_ref_diff = max(max_ref_diff, diff)
        if diff > 1e-9:
            raise AssertionError(f"Slide-PCA25 affine mismatch on cs={cs}, d={d_idx}: max_diff={diff}")

        slide_pca25_by_draw[(cs, d_idx)] = (Z_ctx, Z_qry)

    mm_paths: dict[tuple[int, int], Path] = {}
    missing_any = False
    expected_bytes = n_subsets * n_dev * 20 * 25 * 4
    for cs, d_idx, _c, _q in all_draw_specs:
        fp = assert_writable_path(cache_dir / f"ens{n_subsets}_slidepca25_cs{cs}_d{d_idx:02d}.dat")
        mm_paths[(cs, d_idx)] = fp
        if not fp.is_file() or fp.stat().st_size != expected_bytes:
            missing_any = True

    raw_d0_path = assert_writable_path(cache_dir / f"raw_noscale_check_cs50_d00_ens{n_subsets}.npy")
    if not raw_d0_path.is_file():
        missing_any = True

    t_pass0 = time.perf_counter()
    if missing_any:
        memmaps: list[np.memmap] = []
        for cs, d_idx, _c, _q in all_draw_specs:
            mm = np.memmap(mm_paths[(cs, d_idx)], dtype=np.float32, mode="w+", shape=(n_subsets, n_dev, 20, 25))
            memmaps.append(mm)

        raw_d0_arr = np.empty((n_subsets, n_dev, 20, 25), dtype=np.float32)
        assert A_raw_d0 is not None and b_raw_d0 is not None

        A_cat_gpu = torch.from_numpy(
            A_all_f64.transpose(1, 0, 2).reshape(feat_dim, n_draws * 25).astype(np.float32)
        ).to(device)
        b_cat_gpu = torch.from_numpy(b_all_f64.reshape(1, n_draws * 25).astype(np.float32)).to(device)
        A_raw0_gpu = torch.from_numpy(A_raw_d0.astype(np.float32)).to(device)
        b_raw0_gpu = torch.from_numpy(b_raw_d0.reshape(1, 25).astype(np.float32)).to(device)

        max_patch_mean_vs_slide_diff = 0.0
        for p_idx, pid in enumerate(store.pids):
            bag_np = np.array(store.get_bag(p_idx), dtype=np.float32, copy=True)
            bag_t = torch.from_numpy(bag_np).to(device=device, dtype=torch.float32)
            proj_all_t = (bag_t @ A_cat_gpu + b_cat_gpu).reshape(bag_np.shape[0], n_draws, 25)
            proj_raw0_np = (bag_t @ A_raw0_gpu + b_raw0_gpu).cpu().numpy()

            # Check on draw 0 that the mean of projected patches equals the projected slide mean
            mean_proj_d0 = proj_all_t[:, 0, :].double().mean(dim=0).cpu().numpy()
            target_d0 = u_all[p_idx] @ A_all_f64[0] + b_all_f64[0]
            max_patch_mean_vs_slide_diff = max(
                max_patch_mean_vs_slide_diff, float(np.max(np.abs(mean_proj_d0 - target_d0)))
            )

            proj_all_np = proj_all_t.cpu().numpy()
            m_i = bag_np.shape[0]
            pid_int = int(pid)

            for d_i, (cs, d_idx, _c, _q) in enumerate(all_draw_specs):
                base_seed = 20264000 + cs * 100 + d_idx
                p_seed = base_seed * 10_007 + pid_int * 31 + p_idx
                rng_sub = np.random.default_rng(p_seed)
                idx_mat = np.empty((n_subsets, 20), dtype=np.int64)
                for s_idx in range(n_subsets):
                    idx_mat[s_idx] = rng_sub.choice(m_i, size=20, replace=(m_i < 20))
                memmaps[d_i][:, p_idx, :, :] = proj_all_np[idx_mat, d_i, :]
                if d_i == 0:
                    raw_d0_arr[:, p_idx, :, :] = proj_raw0_np[idx_mat, :]

            del bag_t, proj_all_t

        for mm in memmaps:
            mm.flush()
        del memmaps
        np.save(raw_d0_path, raw_d0_arr)
        if max_patch_mean_vs_slide_diff > 5e-4:
            raise AssertionError(
                f"Mean of projected patches diverged from projected slide mean: {max_patch_mean_vs_slide_diff}"
            )
    else:
        max_patch_mean_vs_slide_diff = 0.0

    prep_meta = {
        "cache_built_now": bool(missing_any),
        "prep_pass_seconds": round(float(time.perf_counter() - t_pass0), 3),
        "max_abs_diff_vs_fit_transform_slide_pca": max_ref_diff,
        "max_abs_diff_mean_projected_patches_vs_slide_pca_d0": max_patch_mean_vs_slide_diff,
        "raw_d0_path": str(raw_d0_path),
    }
    return slide_pca25_by_draw, mm_paths, prep_meta


def evaluate_checkpoint_slide_pca25_ens50(
    ckpt_path: Path,
    expected_step: int | None = 2000,
    out_summary_name: str = "phase4b_part1_summary.json",
    out_csv_name: str = "phase4b_part1_draw_metrics.csv",
    stage_label: str = "phase4b_part1",
    force_rerun: bool = False,
) -> dict[str, Any]:
    """Evaluate a frozen SurvivalICMIL checkpoint with slide-level PCA-25 + ens50x20 across
    context_size in {50, 100, 200} x 20 draws (60 draws total), including both shuffle checks
    and paired bootstrap comparisons vs. ridge_cox c_16, ridge_cox slide-PCA25 (c_25), and
    Phase 4A's patch-PCA25 ens50x20.
    """
    t0_all = time.perf_counter()
    paths = load_project_paths()
    res_dir = assert_writable_path(paths.results_root)
    data_dir = paths.data_root
    feat_dir = paths.features_root

    out_json = assert_writable_path(res_dir / out_summary_name)
    out_csv = assert_writable_path(res_dir / out_csv_name)
    if should_skip_finished_outputs([out_json, out_csv], force_rerun=force_rerun):
        return json.loads(out_json.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.85, device.index or 0)

    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    step = int(state["step"])
    if expected_step is not None and step != expected_step:
        raise ValueError(f"Expected step={expected_step}, got step={step} in {ckpt_path}")

    model = build_survival_icmil(state["arch"]).to(device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    base_df = pd.read_parquet(data_dir / "tables" / "hancock_baseline_table.parquet")
    base_df["patient_id"] = base_df["patient_id"].astype(str)
    base_by_pid = base_df.set_index("patient_id", drop=False)

    dev_manifest = load_dev_pool_manifest(eval_root=EVAL_ROOT)
    wsi_dev_pids = [str(p) for p in dev_manifest["wsi_dev_patient_ids"]]
    n_dev = len(wsi_dev_pids)
    pid_to_dev_idx = {pid: idx for idx, pid in enumerate(wsi_dev_pids)}

    store = ensure_wsi_dev_memmap(EVAL_ROOT)
    assert store.pids == wsi_dev_pids
    u_all = store.bag_sums / np.maximum(store.bag_counts[:, None], 1).astype(np.float64)  # (565, 1024)

    # Cross-check that patch-bag means match hancock_uni_primary_pooled.parquet
    uni_df = pd.read_parquet(feat_dir / "hancock_uni_primary_pooled.parquet")
    uni_df["patient_id"] = uni_df["patient_id"].astype(str)
    uni_cols = [f"uni_{j:04d}" for j in range(1024)]
    uni_dev_mat = uni_df.set_index("patient_id").loc[wsi_dev_pids, uni_cols].to_numpy(dtype=np.float64)
    max_pooled_diff = float(np.max(np.abs(u_all - uni_dev_mat)))
    if max_pooled_diff > 1e-4:
        raise AssertionError(f"Dev bag mean mismatch vs pooled parquet: {max_pooled_diff}")

    c16_cache = np.load(res_dir / "cache_c16_query_preds.npz")
    p4a_df = pd.read_csv(res_dir / "phase4a_item4_wider_60draws.csv")

    draw_objs: dict[tuple[int, int], dict[str, Any]] = {}
    all_draw_specs: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for cs in (50, 100, 200):
        for d_idx in range(20):
            d_obj = load_context_query_draw(cs, d_idx, eval_root=EVAL_ROOT)
            draw_objs[(cs, d_idx)] = d_obj
            ctx_idx = np.asarray([pid_to_dev_idx[str(p)] for p in d_obj["context_patient_ids"]], dtype=np.int64)
            qry_idx = np.asarray([pid_to_dev_idx[str(p)] for p in d_obj["query_patient_ids"]], dtype=np.int64)
            all_draw_specs.append((cs, d_idx, ctx_idx, qry_idx))

    cache_dir = assert_writable_path(res_dir / "cache_phase4b_slide_pca25_ens50")
    slide_pca25_by_draw, mm_paths, prep_meta = build_or_load_all60_slide_pca25_ens50(
        store=store,
        u_all=u_all,
        all_draw_specs=all_draw_specs,
        cache_dir=cache_dir,
        device=device,
        n_subsets=50,
    )

    method_name = "uni_slide_pca25_ens50x20"
    model_tag = f"survival_icmil_step{step}"

    draw_rows: list[dict[str, Any]] = []
    comps: dict[str, dict[int, list[dict[str, Any]]]] = {
        k: {50: [], 100: [], 200: []}
        for k in ("icmil_orig", "icmil_ctx_lbl_shuf", "icmil_qry_shuf", "cox_slide_pca25", "cox_c16", "chance")
    }
    qry_idx_by_cs: dict[int, list[np.ndarray]] = {50: [], 100: [], 200: []}
    spearman_ctx_by_cs: dict[int, list[float]] = {50: [], 100: [], 200: []}
    invariance_check_d0: dict[str, float] = {}

    for cs, d_idx, ctx_idx, qry_idx in all_draw_specs:
        d_obj = draw_objs[(cs, d_idx)]
        ctx_ids = [str(p) for p in d_obj["context_patient_ids"]]
        qry_ids = [str(p) for p in d_obj["query_patient_ids"]]
        qry_idx_by_cs[cs].append(qry_idx)

        df_ctx = base_by_pid.loc[ctx_ids].reset_index(drop=True)
        df_qry = base_by_pid.loc[qry_ids].reset_index(drop=True)
        t_ctx = df_ctx["os_time_days"].to_numpy(dtype=np.float64)
        e_ctx = df_ctx["os_event"].to_numpy(dtype=np.int64)
        t_qry = df_qry["os_time_days"].to_numpy(dtype=np.float64)
        e_qry = df_qry["os_event"].to_numpy(dtype=np.int64)
        tau, eval_grid = compute_eval_horizon_and_grid(t_ctx, e_ctx, t_qry, n_grid=50)
        draw_seed = 10000 + cs * 100 + d_idx

        mm = np.memmap(mm_paths[(cs, d_idx)], dtype=np.float32, mode="r", shape=(50, n_dev, 20, 25))
        ens50 = np.array(mm, dtype=np.float32, copy=True)
        del mm

        rng_c = np.random.default_rng(800_000 + cs * 100 + d_idx)
        perm_c = rng_c.permutation(len(ctx_ids))
        t_ctx_shuf, e_ctx_shuf = t_ctx[perm_c], e_ctx[perm_c]

        rng_q = np.random.default_rng(700_000 + cs * 100 + d_idx)
        perm_q = rng_q.permutation(len(qry_ids))

        r_orig_saved = np.empty(0, dtype=np.float64)
        for cond, comp_key in (
            ("orig", "icmil_orig"),
            ("ctx_lbl_shuf", "icmil_ctx_lbl_shuf"),
            ("qry_shuf", "icmil_qry_shuf"),
        ):
            tc_in = t_ctx_shuf if cond == "ctx_lbl_shuf" else t_ctx
            ec_in = e_ctx_shuf if cond == "ctx_lbl_shuf" else e_ctx
            q_sel = qry_idx[perm_q] if cond == "qry_shuf" else qry_idx

            t_m0 = time.perf_counter()
            r_pred, s_pred = predict_survival_icmil_ens20x20(
                model,
                ens50[:, ctx_idx],
                tc_in,
                ec_in,
                ens50[:, q_sel],
                eval_grid,
                device,
                subset_batch=10,
            )
            dt_call = time.perf_counter() - t_m0

            met = evaluate_survival_predictions(t_ctx, e_ctx, t_qry, e_qry, r_pred, s_pred, tau, eval_grid)
            comps[comp_key][cs].append(
                precompute_query_metric_components(
                    t_ctx, e_ctx, t_qry, e_qry, r_pred, s_pred, tau, eval_grid, verify=False
                )
            )

            if cond == "orig":
                r_orig_saved = r_pred
                comps["chance"][cs].append(
                    precompute_query_metric_components(
                        t_ctx,
                        e_ctx,
                        t_qry,
                        e_qry,
                        np.zeros_like(r_pred),
                        np.full_like(s_pred, 0.5),
                        tau,
                        eval_grid,
                        verify=False,
                    )
                )
                if cs == 50 and d_idx == 0:
                    raw_d0_arr = np.load(prep_meta["raw_d0_path"])
                    r_raw, s_raw = predict_survival_icmil_ens20x20(
                        model,
                        raw_d0_arr[:, ctx_idx],
                        t_ctx,
                        e_ctx,
                        raw_d0_arr[:, qry_idx],
                        eval_grid,
                        device,
                        subset_batch=10,
                    )
                    met_raw = evaluate_survival_predictions(
                        t_ctx, e_ctx, t_qry, e_qry, r_raw, s_raw, tau, eval_grid
                    )
                    invariance_check_d0 = {
                        "max_abs_risk_diff_zscored_vs_raw_slide_pca25": float(np.max(np.abs(r_pred - r_raw))),
                        "uno_c_diff_zscored_vs_raw_slide_pca25": float(
                            abs(met["uno_c_index"] - met_raw["uno_c_index"])
                        ),
                    }
                    del raw_d0_arr
            elif cond == "ctx_lbl_shuf":
                if np.std(r_orig_saved) > 1e-12 and np.std(r_pred) > 1e-12:
                    rho_val = float(stats.spearmanr(r_orig_saved, r_pred).statistic)
                else:
                    rho_val = 1.0
                spearman_ctx_by_cs[cs].append(rho_val)

            inp_label = method_name if cond == "orig" else f"{method_name}_{cond}"
            draw_rows.append(
                {
                    "stage": stage_label,
                    "step": step,
                    "model": model_tag,
                    "input": inp_label,
                    "pca_dim": 25,
                    "context_size": cs,
                    "query_size": len(qry_ids),
                    "draw": d_idx,
                    "uno_c_index": met["uno_c_index"],
                    "ibs": met["ibs"],
                    "tau_days": met["tau_days"],
                    "runtime_sec": round(dt_call, 4),
                }
            )

        del ens50

        # Baseline 1: ridge_cox on the EXACT SAME slide-PCA25 means (c_25)
        Z_ctx_s25, Z_qry_s25 = slide_pca25_by_draw[(cs, d_idx)]
        t_c25 = time.perf_counter()
        pred_c25 = fit_predict_ridge_cox(Z_ctx_s25, t_ctx, e_ctx, Z_qry_s25, eval_grid, seed=draw_seed)
        dt_c25 = time.perf_counter() - t_c25
        met_c25 = evaluate_survival_predictions(
            t_ctx, e_ctx, t_qry, e_qry, pred_c25.risk_scores, pred_c25.surv_probs, tau, eval_grid
        )
        comps["cox_slide_pca25"][cs].append(
            precompute_query_metric_components(
                t_ctx, e_ctx, t_qry, e_qry, pred_c25.risk_scores, pred_c25.surv_probs, tau, eval_grid, verify=False
            )
        )
        draw_rows.append(
            {
                "stage": stage_label,
                "step": 0,
                "model": "ridge_cox",
                "input": "c_25_slide_pca25",
                "pca_dim": 25,
                "context_size": cs,
                "query_size": len(qry_ids),
                "draw": d_idx,
                "uno_c_index": met_c25["uno_c_index"],
                "ibs": met_c25["ibs"],
                "tau_days": met_c25["tau_days"],
                "runtime_sec": round(dt_c25, 4),
            }
        )

        # Baseline 2: ridge_cox on c_16 (exact cached query predictions)
        r_c16 = np.asarray(c16_cache[f"risk_ridge_cox_c16_cs{cs}_d{d_idx}"], dtype=np.float64)
        s_c16 = np.asarray(c16_cache[f"surv_ridge_cox_c16_cs{cs}_d{d_idx}"], dtype=np.float64)
        met_c16 = evaluate_survival_predictions(t_ctx, e_ctx, t_qry, e_qry, r_c16, s_c16, tau, eval_grid)
        comps["cox_c16"][cs].append(
            precompute_query_metric_components(
                t_ctx, e_ctx, t_qry, e_qry, r_c16, s_c16, tau, eval_grid, verify=False
            )
        )
        draw_rows.append(
            {
                "stage": stage_label,
                "step": 0,
                "model": "ridge_cox",
                "input": "c_16",
                "pca_dim": 16,
                "context_size": cs,
                "query_size": len(qry_ids),
                "draw": d_idx,
                "uno_c_index": met_c16["uno_c_index"],
                "ibs": met_c16["ibs"],
                "tau_days": met_c16["tau_days"],
                "runtime_sec": 0.0,
            }
        )

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    draw_df = pd.DataFrame(draw_rows)
    draw_df.to_csv(out_csv, index=False)

    # Compute B = 2,000 patient-bootstrap 95% CIs per context_size
    by_context_summary: list[dict[str, Any]] = []
    for cs in (50, 100, 200):
        sub_orig = draw_df[(draw_df["input"] == method_name) & (draw_df["context_size"] == cs)].sort_values("draw")
        sub_csh = draw_df[
            (draw_df["input"] == f"{method_name}_ctx_lbl_shuf") & (draw_df["context_size"] == cs)
        ].sort_values("draw")
        sub_qsh = draw_df[
            (draw_df["input"] == f"{method_name}_qry_shuf") & (draw_df["context_size"] == cs)
        ].sort_values("draw")
        sub_c25 = draw_df[(draw_df["input"] == "c_25_slide_pca25") & (draw_df["context_size"] == cs)].sort_values(
            "draw"
        )
        sub_c16 = draw_df[(draw_df["input"] == "c_16") & (draw_df["context_size"] == cs)].sort_values("draw")
        sub_p4a = p4a_df[p4a_df["context_size"] == cs].sort_values("draw")

        b_ic = patient_bootstrap_across_draws(
            qry_idx_by_cs[cs],
            comps["icmil_orig"][cs],
            comps["chance"][cs],
            n_pool_patients=n_dev,
            n_boot=2000,
            seed=1_010_000 + step + cs,
        )
        b_csh = patient_bootstrap_across_draws(
            qry_idx_by_cs[cs],
            comps["icmil_ctx_lbl_shuf"][cs],
            comps["chance"][cs],
            n_pool_patients=n_dev,
            n_boot=2000,
            seed=1_020_000 + step + cs,
        )
        b_qsh = patient_bootstrap_across_draws(
            qry_idx_by_cs[cs],
            comps["icmil_qry_shuf"][cs],
            comps["chance"][cs],
            n_pool_patients=n_dev,
            n_boot=2000,
            seed=1_030_000 + step + cs,
        )
        b_c25 = patient_bootstrap_across_draws(
            qry_idx_by_cs[cs],
            comps["cox_slide_pca25"][cs],
            comps["chance"][cs],
            n_pool_patients=n_dev,
            n_boot=2000,
            seed=1_040_000 + cs,
        )
        b_c16 = patient_bootstrap_across_draws(
            qry_idx_by_cs[cs],
            comps["cox_c16"][cs],
            comps["chance"][cs],
            n_pool_patients=n_dev,
            n_boot=2000,
            seed=1_050_000 + cs,
        )

        # Paired differences with B = 2,000 patient-bootstrap CIs
        b_drop_ctx = patient_bootstrap_across_draws(
            qry_idx_by_cs[cs],
            comps["icmil_orig"][cs],
            comps["icmil_ctx_lbl_shuf"][cs],
            n_pool_patients=n_dev,
            n_boot=2000,
            seed=1_060_000 + step + cs,
        )
        b_drop_qry = patient_bootstrap_across_draws(
            qry_idx_by_cs[cs],
            comps["icmil_orig"][cs],
            comps["icmil_qry_shuf"][cs],
            n_pool_patients=n_dev,
            n_boot=2000,
            seed=1_070_000 + step + cs,
        )
        b_vs_c25 = patient_bootstrap_across_draws(
            qry_idx_by_cs[cs],
            comps["icmil_orig"][cs],
            comps["cox_slide_pca25"][cs],
            n_pool_patients=n_dev,
            n_boot=2000,
            seed=1_080_000 + step + cs,
        )
        b_vs_c16 = patient_bootstrap_across_draws(
            qry_idx_by_cs[cs],
            comps["icmil_orig"][cs],
            comps["cox_c16"][cs],
            n_pool_patients=n_dev,
            n_boot=2000,
            seed=1_090_000 + step + cs,
        )
        b_c25_vs_c16 = patient_bootstrap_across_draws(
            qry_idx_by_cs[cs],
            comps["cox_slide_pca25"][cs],
            comps["cox_c16"][cs],
            n_pool_patients=n_dev,
            n_boot=2000,
            seed=1_095_000 + cs,
        )

        # Verify LESSONS.md Rule 1 context-label sensitivity on mean real-data scores
        mean_uno_orig = float(sub_orig["uno_c_index"].mean())
        mean_uno_csh = float(sub_csh["uno_c_index"].mean())
        mean_rho = float(np.mean(spearman_ctx_by_cs[cs]))
        if mean_rho > 0.95 or (mean_uno_orig - mean_uno_csh) < 0.03:
            raise AssertionError(
                f"Real-data context-label sensitivity failed at cs={cs}: "
                f"uno_orig={mean_uno_orig:.4f}, uno_ctx_shuf={mean_uno_csh:.4f}, rho={mean_rho:.4f}"
            )

        naive_vs_p4a = paired_comparison_stats(
            sub_orig["uno_c_index"].to_numpy(), sub_p4a["uno_c_icmil"].to_numpy()
        )
        naive_ibs_vs_p4a = paired_comparison_stats(
            sub_orig["ibs"].to_numpy(), sub_p4a["ibs_icmil"].to_numpy()
        )

        by_context_summary.append(
            {
                "context_size": cs,
                "n_draws": 20,
                "step": step,
                "method": method_name,
                # SurvivalICMIL (orig)
                "icmil_uno_c_mean": mean_uno_orig,
                "icmil_uno_c_sd": float(sub_orig["uno_c_index"].std(ddof=1)),
                "icmil_uno_c_patient_boot_ci95": [
                    float(0.5 + b_ic["uno_c_index"]["ci95_patient_boot_low"]),
                    float(0.5 + b_ic["uno_c_index"]["ci95_patient_boot_high"]),
                ],
                "icmil_ibs_mean": float(sub_orig["ibs"].mean()),
                "icmil_ibs_sd": float(sub_orig["ibs"].std(ddof=1)),
                "icmil_ibs_patient_boot_ci95": [
                    float(sub_orig["ibs"].mean() + (b_ic["ibs"]["ci95_patient_boot_low"] - b_ic["ibs"]["mean_diff"])),
                    float(sub_orig["ibs"].mean() + (b_ic["ibs"]["ci95_patient_boot_high"] - b_ic["ibs"]["mean_diff"])),
                ],
                # Shuffle checks
                "icmil_ctx_lbl_shuf_uno_c_mean": mean_uno_csh,
                "icmil_ctx_lbl_shuf_uno_c_patient_boot_ci95": [
                    float(0.5 + b_csh["uno_c_index"]["ci95_patient_boot_low"]),
                    float(0.5 + b_csh["uno_c_index"]["ci95_patient_boot_high"]),
                ],
                "icmil_ctx_lbl_shuf_ibs_mean": float(sub_csh["ibs"].mean()),
                "icmil_drop_orig_minus_ctx_lbl_shuf_uno_c_mean": float(b_drop_ctx["uno_c_index"]["mean_diff"]),
                "icmil_drop_orig_minus_ctx_lbl_shuf_patient_boot_ci95": [
                    float(b_drop_ctx["uno_c_index"]["ci95_patient_boot_low"]),
                    float(b_drop_ctx["uno_c_index"]["ci95_patient_boot_high"]),
                ],
                "spearman_orig_vs_ctx_lbl_shuf_mean": mean_rho,
                "icmil_qry_shuf_uno_c_mean": float(sub_qsh["uno_c_index"].mean()),
                "icmil_qry_shuf_uno_c_patient_boot_ci95": [
                    float(0.5 + b_qsh["uno_c_index"]["ci95_patient_boot_low"]),
                    float(0.5 + b_qsh["uno_c_index"]["ci95_patient_boot_high"]),
                ],
                "icmil_qry_shuf_ibs_mean": float(sub_qsh["ibs"].mean()),
                "icmil_drop_orig_minus_qry_shuf_uno_c_mean": float(b_drop_qry["uno_c_index"]["mean_diff"]),
                "icmil_drop_orig_minus_qry_shuf_patient_boot_ci95": [
                    float(b_drop_qry["uno_c_index"]["ci95_patient_boot_low"]),
                    float(b_drop_qry["uno_c_index"]["ci95_patient_boot_high"]),
                ],
                # Baselines
                "ridge_cox_slide_pca25_uno_c_mean": float(sub_c25["uno_c_index"].mean()),
                "ridge_cox_slide_pca25_uno_c_sd": float(sub_c25["uno_c_index"].std(ddof=1)),
                "ridge_cox_slide_pca25_uno_c_patient_boot_ci95": [
                    float(0.5 + b_c25["uno_c_index"]["ci95_patient_boot_low"]),
                    float(0.5 + b_c25["uno_c_index"]["ci95_patient_boot_high"]),
                ],
                "ridge_cox_slide_pca25_ibs_mean": float(sub_c25["ibs"].mean()),
                "ridge_cox_c16_uno_c_mean": float(sub_c16["uno_c_index"].mean()),
                "ridge_cox_c16_uno_c_sd": float(sub_c16["uno_c_index"].std(ddof=1)),
                "ridge_cox_c16_uno_c_patient_boot_ci95": [
                    float(0.5 + b_c16["uno_c_index"]["ci95_patient_boot_low"]),
                    float(0.5 + b_c16["uno_c_index"]["ci95_patient_boot_high"]),
                ],
                "ridge_cox_c16_ibs_mean": float(sub_c16["ibs"].mean()),
                # Paired comparisons vs baselines
                "diff_icmil_minus_cox_slide_pca25_uno_c_mean": float(b_vs_c25["uno_c_index"]["mean_diff"]),
                "diff_icmil_minus_cox_slide_pca25_uno_c_patient_boot_ci95": [
                    float(b_vs_c25["uno_c_index"]["ci95_patient_boot_low"]),
                    float(b_vs_c25["uno_c_index"]["ci95_patient_boot_high"]),
                ],
                "diff_icmil_minus_cox_slide_pca25_ibs_mean": float(b_vs_c25["ibs"]["mean_diff"]),
                "diff_icmil_minus_cox_slide_pca25_ibs_patient_boot_ci95": [
                    float(b_vs_c25["ibs"]["ci95_patient_boot_low"]),
                    float(b_vs_c25["ibs"]["ci95_patient_boot_high"]),
                ],
                "diff_icmil_minus_cox_c16_uno_c_mean": float(b_vs_c16["uno_c_index"]["mean_diff"]),
                "diff_icmil_minus_cox_c16_uno_c_patient_boot_ci95": [
                    float(b_vs_c16["uno_c_index"]["ci95_patient_boot_low"]),
                    float(b_vs_c16["uno_c_index"]["ci95_patient_boot_high"]),
                ],
                "diff_icmil_minus_cox_c16_ibs_mean": float(b_vs_c16["ibs"]["mean_diff"]),
                "diff_icmil_minus_cox_c16_ibs_patient_boot_ci95": [
                    float(b_vs_c16["ibs"]["ci95_patient_boot_low"]),
                    float(b_vs_c16["ibs"]["ci95_patient_boot_high"]),
                ],
                "diff_cox_slide_pca25_minus_cox_c16_uno_c_mean": float(b_c25_vs_c16["uno_c_index"]["mean_diff"]),
                "diff_cox_slide_pca25_minus_cox_c16_uno_c_patient_boot_ci95": [
                    float(b_c25_vs_c16["uno_c_index"]["ci95_patient_boot_low"]),
                    float(b_c25_vs_c16["uno_c_index"]["ci95_patient_boot_high"]),
                ],
                # Reference comparison vs Phase 4A patch-PCA25 ens50x20 (step 2,000)
                "phase4a_patch_pca25_ens50x20_uno_c_mean": float(sub_p4a["uno_c_icmil"].mean()),
                "phase4a_patch_pca25_ens50x20_ibs_mean": float(sub_p4a["ibs_icmil"].mean()),
                "gain_slide_pca25_minus_phase4a_patch_pca25_uno_c_mean": float(naive_vs_p4a["mean_diff"]),
                "gain_slide_pca25_minus_phase4a_patch_pca25_ibs_mean": float(naive_ibs_vs_p4a["mean_diff"]),
                "mean_runtime_sec_per_draw_orig": float(sub_orig["runtime_sec"].mean()),
            }
        )

    # Exercise assert_context_label_sensitivity helper directly on synthetic rank-sized vectors
    assert_context_label_sensitivity(
        np.linspace(-1.0, 1.0, 50),
        np.zeros(50) + np.random.default_rng(7).normal(0, 0.1, 50),
        uno_c_normal=by_context_summary[0]["icmil_uno_c_mean"],
        uno_c_ctx_shuffled=by_context_summary[0]["icmil_ctx_lbl_shuf_uno_c_mean"],
    )

    overall_slide_uno = float(np.mean([r["icmil_uno_c_mean"] for r in by_context_summary]))
    overall_patch_uno = float(np.mean([r["phase4a_patch_pca25_ens50x20_uno_c_mean"] for r in by_context_summary]))

    summary = {
        "stage": stage_label,
        "checkpoint_path": str(ckpt_path),
        "step": step,
        "method": method_name,
        "context_sizes": [50, 100, 200],
        "num_draws_per_context_size": 20,
        "total_draws": 60,
        "max_dev_bag_mean_diff_vs_pooled_parquet": max_pooled_diff,
        "prep_meta": prep_meta,
        "invariance_check_draw0": invariance_check_d0,
        "overall_mean_uno_c_slide_pca25_ens50x20": overall_slide_uno,
        "overall_mean_uno_c_phase4a_patch_pca25_ens50x20": overall_patch_uno,
        "best_input_method_so_far": (
            "uni_slide_pca25_ens50x20" if overall_slide_uno >= overall_patch_uno else "uni_pca25_ens50x20"
        ),
        "by_context_size": by_context_summary,
        "total_elapsed_seconds": round(float(time.perf_counter() - t0_all), 3),
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=ICMIL_SURV_ROOT / "workdir" / "phase3_checkpoints" / "checkpoint_step_0002000.pt",
    )
    ap.add_argument("--step", type=int, default=2000)
    ap.add_argument("--force-rerun", action="store_true")
    args = ap.parse_args()

    res = evaluate_checkpoint_slide_pca25_ens50(
        ckpt_path=args.ckpt,
        expected_step=args.step,
        force_rerun=args.force_rerun,
    )
    print(
        json.dumps(
            {
                "status": "completed",
                "step": res["step"],
                "best_input_method_so_far": res["best_input_method_so_far"],
                "overall_mean_uno_c_slide_pca25_ens50x20": res["overall_mean_uno_c_slide_pca25_ens50x20"],
                "overall_mean_uno_c_phase4a_patch_pca25_ens50x20": res[
                    "overall_mean_uno_c_phase4a_patch_pca25_ens50x20"
                ],
                "total_elapsed_seconds": res["total_elapsed_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
