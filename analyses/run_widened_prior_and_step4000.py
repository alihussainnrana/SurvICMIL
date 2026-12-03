"""Phase 4B Part 2: Single-pass 256,000-task generation (n_bags 90..250), 2,000-step
retraining from checkpoint_step_0002000.pt, and slide-PCA25 ens50x20 evaluation.

Strictly adheres to all rules in README.md and LESSONS.md (never reads or references the
held-out split; E: is strictly read-only; SurvICMIL, icmil_orig, priors_phase3, and
phase3_checkpoints are never modified):
  1. Runs the 300-test-task shortcut gate on the widened n_bags in [90, 250], bag_size = 20,
     80% context survival prior (95% CI upper limit <= 0.53).
  2. Builds the fixed 200-task high-context (150..200 context bags) synthetic validation set.
  3. Generates 256,000 fresh synthetic tasks (2,000 batches x 128 tasks/batch = [330, 315, 1355]
     batches across cont/disc/joint matching epochs 400..799), verifies zero task reuse
     (max_visits == 1, min_visits == 1, zero wrap-around), records exact generation time and
     disk size in results/phase4b_part2_generation_report.json, and STOPS before training if
     disk size > 100 GB or generation time > 12 hours.
  4. Retrains SurvivalICMIL for 2,000 steps (steps 2,000 -> 4,000) starting from Phase 3's
     checkpoint_step_0002000.pt with gradient_checkpointing=True, micro_batch_size=8,
     effective_batch_size=128, validating every 500 steps on both the standard 200-task set
     and the 150..200-context validation set (logging rank correlation between normal and
     context-shuffled predictions) and enforcing the context-shuffle gate (>= 0.05 drop).
  5. Evaluates frozen checkpoint_step_0004000.pt with slide-PCA25 + ens50x20 across context
     50, 100, and 200 (20 draws each = 60 draws) with both shuffle checks, Spearman rank
     correlation, and B = 2,000 patient-bootstrap 95% CIs vs. step 2,000, ridge_cox c_25,
     and ridge_cox c_16.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import csv
import gc
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

EVAL_ROOT = Path(__file__).resolve().parents[1]
ICMIL_SURV_ROOT = EVAL_ROOT / "icmil_surv"
for p_str in (str(EVAL_ROOT), str(ICMIL_SURV_ROOT)):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from pipeline.metrics import (
    compute_eval_horizon_and_grid,
    paired_comparison_stats,
    patient_bootstrap_across_draws,
    precompute_query_metric_components,
)
from pipeline.paths_config import assert_writable_path, load_project_paths
from pipeline.split_io import load_context_query_draw, load_dev_pool_manifest
from pipeline.icmil_helpers import compute_scale_free_uno_c, fit_single_global_ridge_cox
from pipeline.icmil_helpers import extract_full_25d_bag_features
from pipeline.icmil_helpers import predict_survival_icmil_ens20x20
from pipeline.icmil_helpers import _mean_and_ci95
from pipeline.slide_pca_ensemble import evaluate_checkpoint_slide_pca25_ens50
from icmil.datagen.config import (
    PAPER_TRAIN_WEIGHTS,
    SURVIVAL_PAPER_CONFIG,
    CurriculumStage,
    GenConfig,
    ShapeConfig,
)
from icmil.datagen.generate import _pin_thread_counts, generate_arm
from icmil.datagen.h5_dataset import BaggedPriorH5Dataset, MultiPriorH5Dataset
from icmil.datagen.priors.dataset import BaggedPriorDataset
from icmil.survival_model import build_survival_icmil
from icmil.train_surv import (
    DEFAULT_HIGHCTX_VAL_H5,
    DEFAULT_VAL_H5,
    build_fixed_validation_h5,
    build_highctx_validation_h5,
    build_parser,
    train_survival,
)
from pipeline.icmil_helpers import assert_zero_task_reuse


# --------------------------------------------------------------------------- #
# 1. Shortcut Gate on Widened Phase 4B Generator (n_bags 90..250, bag_size 20)
# --------------------------------------------------------------------------- #
def _sample_widened_tasks(n_tasks: int, seed: int, gen_device: str) -> list[dict[str, Any]]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    rng = np.random.default_rng(seed)
    arm_map = {arm.name: arm for arm in SURVIVAL_PAPER_CONFIG.arms}
    arm_names = list(PAPER_TRAIN_WEIGHTS.keys())
    arm_probs = np.array([PAPER_TRAIN_WEIGHTS[k] for k in arm_names], dtype=np.float64)
    arm_probs = arm_probs / arm_probs.sum()

    datasets: dict[str, BaggedPriorDataset] = {}
    for name in arm_names:
        arm = arm_map[name]
        datasets[name] = BaggedPriorDataset(
            batch_size=1,
            min_features=25,
            max_features=25,
            min_classes=2,
            max_classes=2,
            min_bag_size=20,
            max_bag_size=20,
            min_n_bags=90,
            max_n_bags=250,
            min_train_size=0.800001,
            max_train_size=0.800002,
            device=gen_device,
            **arm.prior_kwargs,
        )

    tasks: list[dict[str, Any]] = []
    for idx in range(n_tasks):
        arm_name = str(rng.choice(arm_names, p=arm_probs))
        ds = datasets[arm_name]
        params = ds.sample_params()
        params.n_bags = int(rng.integers(90, 251))
        params.bag_size = 20
        params.max_instance_classes = int(rng.integers(2, 21))
        params.n_train = max(72, min(int(params.n_bags * 0.800001), 200))

        X, y, _d, _nb, _bs, n_train_t = ds.get_batch(batch_size=1, params=params)
        X_np = X[0].detach().cpu().numpy().astype(np.float32)
        y_np = y[0].detach().cpu().numpy().astype(np.float64)
        n_tr = int(n_train_t[0].item())

        tasks.append(
            {
                "task_idx": idx,
                "arm": arm_name,
                "X": X_np,
                "time": y_np[:, 0],
                "event": y_np[:, 1] > 0.5,
                "oracle_eta": y_np[:, 2],
                "n_train": n_tr,
                "n_bags": int(X_np.shape[0]),
                "bag_size": int(X_np.shape[1]),
            }
        )
    return tasks


def ensure_phase4b_shortcut_300tasks(results_dir: Path) -> dict[str, Any]:
    json_out = assert_writable_path(results_dir / "phase4b_part2_shortcut_300tasks.json")
    csv_out = assert_writable_path(results_dir / "phase4b_part2_shortcut_300tasks.csv")
    if json_out.is_file() and csv_out.is_file():
        existing = json.loads(json_out.read_text(encoding="utf-8"))
        if existing.get("passes_gate_ci95_upper_le_0_53", False):
            return existing

    t0 = time.perf_counter()
    gen_device = "cuda" if torch.cuda.is_available() else "cpu"
    train_tasks = _sample_widened_tasks(100, seed=20264101, gen_device=gen_device)
    test_tasks = _sample_widened_tasks(300, seed=20264102, gen_device=gen_device)

    tr_full, tr_stats, tr_t, tr_e, tr_g = [], [], [], [], []
    for g_idx, task in enumerate(train_tasks):
        f166, s16 = extract_full_25d_bag_features(task["X"])
        t_raw = task["time"]
        t_med = max(float(np.median(t_raw)), 1e-8)
        tr_full.append(f166)
        tr_stats.append(s16)
        tr_t.append(t_raw / t_med)
        tr_e.append(task["event"])
        tr_g.append(np.full(t_raw.shape[0], g_idx, dtype=np.int64))

    X_tr_full = np.vstack(tr_full)
    X_tr_stats = np.vstack(tr_stats)
    t_tr_all = np.concatenate(tr_t)
    e_tr_all = np.concatenate(tr_e)
    g_tr_all = np.concatenate(tr_g)

    sc_full = StandardScaler().fit(X_tr_full)
    sc_stats = StandardScaler().fit(X_tr_stats)
    cox_full, alpha_full, cv_full = fit_single_global_ridge_cox(
        sc_full.transform(X_tr_full), t_tr_all, e_tr_all, g_tr_all
    )
    cox_stats, alpha_stats, cv_stats = fit_single_global_ridge_cox(
        sc_stats.transform(X_tr_stats), t_tr_all, e_tr_all, g_tr_all
    )

    rows: list[dict[str, Any]] = []
    for task in test_tasks:
        n_tr = task["n_train"]
        t_ctx, e_ctx = task["time"][:n_tr], task["event"][:n_tr]
        t_qry, e_qry = task["time"][n_tr:], task["event"][n_tr:]
        eta_qry = task["oracle_eta"][n_tr:]
        fq, sq = extract_full_25d_bag_features(task["X"][n_tr:])
        pf = cox_full.predict(sc_full.transform(fq))
        ps = cox_stats.predict(sc_stats.transform(sq))
        uno_f, tau_u = compute_scale_free_uno_c(t_ctx, e_ctx, t_qry, e_qry, pf)
        uno_s, _ = compute_scale_free_uno_c(t_ctx, e_ctx, t_qry, e_qry, ps)
        uno_o, _ = compute_scale_free_uno_c(t_ctx, e_ctx, t_qry, e_qry, eta_qry)
        rows.append(
            {
                "test_task_idx": task["task_idx"],
                "arm": task["arm"],
                "n_bags": task["n_bags"],
                "n_train": n_tr,
                "n_query": task["n_bags"] - n_tr,
                "bag_size": task["bag_size"],
                "censor_rate": float(1.0 - np.mean(task["event"])),
                "tau_used": tau_u,
                "uno_c_fixed_ridge_cox_166f": uno_f,
                "uno_c_fixed_ridge_cox_16stats": uno_s,
                "uno_c_oracle_true_risk": uno_o,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(csv_out, index=False)
    st_166 = _mean_and_ci95(df["uno_c_fixed_ridge_cox_166f"].to_numpy(), seed=20264111)
    st_16 = _mean_and_ci95(df["uno_c_fixed_ridge_cox_16stats"].to_numpy(), seed=20264112)
    st_oracle = _mean_and_ci95(df["uno_c_oracle_true_risk"].to_numpy(), seed=20264113)

    passes = bool(
        st_166["ci95_t_high"] <= 0.53
        and st_166["ci95_boot_high"] <= 0.53
        and st_16["ci95_t_high"] <= 0.53
        and st_16["ci95_boot_high"] <= 0.53
    )
    out = {
        "n_train_tasks": 100,
        "n_test_tasks": 300,
        "n_bags_range": [90, 250],
        "context_bags_range": [int(df["n_train"].min()), int(df["n_train"].max())],
        "bag_size": 20,
        "passes_gate_ci95_upper_le_0_53": passes,
        "fixed_ridge_cox_166f": {**st_166, "selected_l2_alpha": alpha_full, "cv_neg_pll": cv_full},
        "fixed_ridge_cox_16stats_rotation_invariant": {
            **st_16,
            "selected_l2_alpha": alpha_stats,
            "cv_neg_pll": cv_stats,
        },
        "oracle_true_log_risk": st_oracle,
        "elapsed_seconds": float(time.perf_counter() - t0),
    }
    json_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    if not passes:
        raise RuntimeError(f"Phase 4B Part 2 Shortcut Gate FAILED (> 0.53): {out['fixed_ridge_cox_166f']}")
    return out


# --------------------------------------------------------------------------- #
# 2. Fresh 256,000-Task Corpus Generation & Zero-Reuse Audit
# --------------------------------------------------------------------------- #
def compute_exact_batches_for_epoch_window(
    start_epoch: int = 400,
    end_epoch: int = 800,
    steps_per_epoch: int = 5,
    mix_seed: int = 0,
) -> dict[str, int]:
    """Compute exact per-arm batch counts drawn across epochs [start_epoch, end_epoch)."""
    sorted_names = sorted(PAPER_TRAIN_WEIGHTS.keys())
    raw = np.array([PAPER_TRAIN_WEIGHTS[n] for n in sorted_names], dtype=np.float64)
    weights = raw / raw.sum()
    counts = [0] * len(sorted_names)
    for ep in range(start_epoch, end_epoch):
        p_idx = int(np.random.default_rng(mix_seed + ep).choice(len(sorted_names), p=weights))
        counts[p_idx] += 1
    return {name: counts[i] * steps_per_epoch for i, name in enumerate(sorted_names)}


def generate_and_verify_256k_corpus(prior_dir: Path, results_dir: Path, num_workers: int = 12) -> dict[str, Any]:
    """Generate 256,000 fresh synthetic tasks (n_bags in [90, 250], bag_size = 20, 80% context),
    verify zero task reuse, and enforce <= 100 GB disk size and <= 12 hours generation time.
    """
    prior_dir = assert_writable_path(prior_dir)
    prior_dir.mkdir(parents=True, exist_ok=True)
    timings_file = assert_writable_path(prior_dir / "arm_generation_timings.json")
    saved_timings: dict[str, float] = (
        json.loads(timings_file.read_text(encoding="utf-8")) if timings_file.is_file() else {}
    )

    arm_batches = compute_exact_batches_for_epoch_window(start_epoch=400, end_epoch=800, steps_per_epoch=5)
    assert sum(arm_batches.values()) == 2000

    _pin_thread_counts()
    shape = ShapeConfig(
        batch_size=128,
        min_features=25,
        max_features=25,
        min_classes=2,
        max_classes=2,
        min_bag_size=20,
        max_bag_size=20,
        min_n_bags=90,
        max_n_bags=250,
        min_train_size=0.800001,
        max_train_size=0.800002,
    )

    per_arm_stats: dict[str, Any] = {}
    for arm_idx, arm in enumerate(SURVIVAL_PAPER_CONFIG.arms):
        n_b = arm_batches[arm.name]
        out_h5 = assert_writable_path(prior_dir / f"{arm.name}.h5")
        reused_existing = False
        if out_h5.is_file():
            try:
                ds_chk = BaggedPriorH5Dataset(str(out_h5))
                if (
                    ds_chk.num_batches == n_b
                    and ds_chk.batch_size == 128
                    and ds_chk.max_n_bags == 250
                    and ds_chk.max_bag_size == 20
                    and ds_chk.survival_mode
                ):
                    reused_existing = True
            except Exception:
                out_h5.unlink(missing_ok=True)

        if not reused_existing:
            curr = [CurriculumStage(until_batch=n_b, min_bag_size=20, max_bag_size=20, max_instance_classes=20)]
            cfg = GenConfig(
                arms=[arm],
                shape=shape,
                curriculum=curr,
                num_batches=n_b,
                num_workers=num_workers,
                seed=20266000 + arm_idx,
                device="cpu",
            )
            tmp_h5 = assert_writable_path(prior_dir / f"{arm.name}.h5.partial")
            if tmp_h5.exists():
                tmp_h5.unlink()
            t_arm0 = time.perf_counter()
            generate_arm(cfg, arm, tmp_h5)
            dt_arm = float(time.perf_counter() - t_arm0)
            tmp_h5.replace(out_h5)
            saved_timings[arm.name] = dt_arm
            timings_file.write_text(json.dumps(saved_timings, indent=2), encoding="utf-8")
            gc.collect()

            # Early check after each arm so we stop immediately if cumulative size ever exceeds 100 GB
            cum_bytes = sum(p.stat().st_size for p in prior_dir.glob("*.h5"))
            cum_s = sum(saved_timings.values())
            if cum_bytes > 100_000_000_000 or cum_s > 12.0 * 3600.0:
                raise RuntimeError(
                    f"STOP GATE TRIGGERED during generation: size={cum_bytes / 1e9:.3f} GB, time={cum_s / 3600.0:.3f} h"
                )

        sz_bytes = int(out_h5.stat().st_size)
        dt_recorded = float(saved_timings.get(arm.name, 0.0))
        per_arm_stats[arm.name] = {
            "num_batches": n_b,
            "distinct_tasks": n_b * 128,
            "disk_bytes": sz_bytes,
            "disk_gb_decimal": round(sz_bytes / 1e9, 4),
            "disk_gib_binary": round(sz_bytes / (1024.0**3), 4),
            "generation_seconds": round(dt_recorded, 3),
            "generation_minutes": round(dt_recorded / 60.0, 3),
            "seconds_per_batch": round(dt_recorded / max(1, n_b), 4),
        }

    # Verify exact single-use task visits across epochs 400..799 (steps 2,001..4,000)
    mp_ds = MultiPriorH5Dataset(str(prior_dir), weights=PAPER_TRAIN_WEIGHTS)
    visits = [np.zeros(sub.num_batches, dtype=np.int64) for sub in mp_ds.datasets]
    counters = [0] * len(mp_ds.datasets)
    any_wrap = False
    for ep in range(400, 800):
        p_idx = int(np.random.default_rng(0 + ep).choice(len(mp_ds.datasets), p=mp_ds.weights))
        p_ep = counters[p_idx]
        counters[p_idx] += 1
        nb = mp_ds.datasets[p_idx].num_batches
        order = mp_ds.datasets[p_idx].batch_order
        for s in range(p_ep * 5, (p_ep + 1) * 5):
            if s >= nb:
                any_wrap = True
            visits[p_idx][order[s % nb]] += 1

    all_v = np.concatenate(visits)
    min_v = int(all_v.min())
    max_v = int(all_v.max())
    assert_zero_task_reuse(max_visits_per_used_task=max_v, any_wraparound=any_wrap)
    if min_v != 1 or max_v != 1:
        raise AssertionError(f"Expected every one of the 256,000 tasks to be seen once; got min={min_v}, max={max_v}")

    # Sample metadata check on generated n_bags and n_train_bags ranges
    n_bags_obs, n_train_obs, bag_sz_obs = [], [], []
    for sub in mp_ds.datasets:
        f = sub._ensure_file_open()
        for b_i in range(sub.num_batches):
            grp = f[f"batch_{b_i}"]
            n_bags_obs.append(int(grp["n_bags"][0]))
            n_train_obs.append(int(grp["n_train_bags"][0]))
            bag_sz_obs.append(int(grp["bag_sizes"][0]))

    total_bytes = sum(v["disk_bytes"] for v in per_arm_stats.values())
    total_gb_dec = total_bytes / 1e9
    total_gib_bin = total_bytes / (1024.0**3)
    total_gen_s = sum(float(saved_timings.get(k, 0.0)) for k in per_arm_stats)
    total_gen_h = total_gen_s / 3600.0

    passes_size_and_time = bool(total_gb_dec <= 100.0 and total_gen_h <= 12.0)
    report = {
        "prior_dir": str(prior_dir),
        "num_workers": num_workers,
        "distinct_batches_total": 2000,
        "distinct_tasks_total": 256000,
        "n_bags_observed_min": int(min(n_bags_obs)),
        "n_bags_observed_max": int(max(n_bags_obs)),
        "n_bags_observed_mean": round(float(np.mean(n_bags_obs)), 2),
        "context_bags_observed_min": int(min(n_train_obs)),
        "context_bags_observed_max": int(max(n_train_obs)),
        "bag_size_observed_unique": sorted(set(bag_sz_obs)),
        "zero_reuse_verification": {
            "epochs_simulated": [400, 799],
            "steps_simulated": 2000,
            "total_task_presentations": 256000,
            "distinct_tasks_seen_at_least_once": int(np.sum(all_v > 0) * 128),
            "min_visits_per_task": min_v,
            "max_visits_per_task": max_v,
            "any_wraparound": any_wrap,
            "passes_zero_reuse_gate": True,
        },
        "total_disk_bytes": total_bytes,
        "total_disk_gb_decimal": round(total_gb_dec, 4),
        "total_disk_gib_binary": round(total_gib_bin, 4),
        "total_generation_seconds": round(total_gen_s, 3),
        "total_generation_minutes": round(total_gen_s / 60.0, 3),
        "total_generation_hours": round(total_gen_h, 4),
        "limit_disk_gb_decimal": 100.0,
        "limit_generation_hours": 12.0,
        "passes_size_and_time_gate": passes_size_and_time,
        "per_arm": per_arm_stats,
    }
    out_rep = assert_writable_path(results_dir / "phase4b_part2_generation_report.json")
    out_rep.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not passes_size_and_time:
        raise RuntimeError(
            f"Phase 4B Part 2 pre-training gate STOP: disk={total_gb_dec:.3f} GB (limit 100 GB), "
            f"time={total_gen_h:.3f} h (limit 12 h)."
        )
    return report


# --------------------------------------------------------------------------- #
# 3. Retraining 2,000 Steps (Step 2,000 -> Step 4,000) + Real-Data Evaluation
# --------------------------------------------------------------------------- #
def _highest_phase4b_ckpt(ckpt_dir: Path, cap_step: int = 4000) -> tuple[int, Path | None]:
    best_st = 0
    best_fp: Path | None = None
    if ckpt_dir.is_dir():
        for fp in sorted(ckpt_dir.glob("checkpoint_step_*.pt")):
            stem = fp.stem.removeprefix("checkpoint_step_")
            if stem.isdigit():
                st = int(stem)
                if 2000 < st <= cap_step and st >= best_st:
                    best_st = st
                    best_fp = fp
    return best_st, best_fp


@torch.no_grad()
def compute_paired_step4000_vs_step2000_bootstrap(
    ckpt_2000: Path,
    ckpt_4000: Path,
    results_dir: Path,
) -> list[dict[str, Any]]:
    """Compute exact B = 2,000 patient-bootstrap 95% CIs for (step 4,000 - step 2,000)
    on the identical cached slide-PCA25 ens50x20 arrays across all 60 draws.
    """
    paths = load_project_paths()
    data_dir = paths.data_root
    cache_dir = results_dir / "cache_phase4b_slide_pca25_ens50"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.82, device.index or 0)

    s2 = torch.load(ckpt_2000, map_location=device, weights_only=True)
    s4 = torch.load(ckpt_4000, map_location=device, weights_only=True)
    m2 = build_survival_icmil(s2["arch"]).to(device)
    m2.load_state_dict(s2["model_state_dict"], strict=True)
    m2.eval()
    m4 = build_survival_icmil(s4["arch"]).to(device)
    m4.load_state_dict(s4["model_state_dict"], strict=True)
    m4.eval()

    base_df = pd.read_parquet(data_dir / "tables" / "hancock_baseline_table.parquet")
    base_df["patient_id"] = base_df["patient_id"].astype(str)
    base_by_pid = base_df.set_index("patient_id", drop=False)

    dev_manifest = load_dev_pool_manifest(eval_root=EVAL_ROOT)
    wsi_dev_pids = [str(p) for p in dev_manifest["wsi_dev_patient_ids"]]
    n_dev = len(wsi_dev_pids)
    pid_to_dev_idx = {pid: idx for idx, pid in enumerate(wsi_dev_pids)}

    p1_summary = json.loads((results_dir / "phase4b_part1_summary.json").read_text(encoding="utf-8"))
    p2_summary = json.loads((results_dir / "phase4b_part2_hancock_step4000_summary.json").read_text(encoding="utf-8"))
    p1_by_cs = {int(r["context_size"]): r for r in p1_summary["by_context_size"]}
    p2_by_cs = {int(r["context_size"]): r for r in p2_summary["by_context_size"]}

    out_rows: list[dict[str, Any]] = []
    for cs in (50, 100, 200):
        comps_2k: list[dict[str, Any]] = []
        comps_4k: list[dict[str, Any]] = []
        qry_idxs: list[np.ndarray] = []

        for d_idx in range(20):
            d_obj = load_context_query_draw(cs, d_idx, eval_root=EVAL_ROOT)
            ctx_ids = [str(p) for p in d_obj["context_patient_ids"]]
            qry_ids = [str(p) for p in d_obj["query_patient_ids"]]
            ctx_idx = np.asarray([pid_to_dev_idx[p] for p in ctx_ids], dtype=np.int64)
            qry_idx = np.asarray([pid_to_dev_idx[p] for p in qry_ids], dtype=np.int64)
            qry_idxs.append(qry_idx)

            df_ctx = base_by_pid.loc[ctx_ids].reset_index(drop=True)
            df_qry = base_by_pid.loc[qry_ids].reset_index(drop=True)
            t_ctx = df_ctx["os_time_days"].to_numpy(dtype=np.float64)
            e_ctx = df_ctx["os_event"].to_numpy(dtype=np.int64)
            t_qry = df_qry["os_time_days"].to_numpy(dtype=np.float64)
            e_qry = df_qry["os_event"].to_numpy(dtype=np.int64)
            tau, eval_grid = compute_eval_horizon_and_grid(t_ctx, e_ctx, t_qry, n_grid=50)

            mm = np.memmap(
                cache_dir / f"ens50_slidepca25_cs{cs}_d{d_idx:02d}.dat",
                dtype=np.float32,
                mode="r",
                shape=(50, n_dev, 20, 25),
            )
            ens50 = np.array(mm, dtype=np.float32, copy=True)
            del mm

            r2, sv2 = predict_survival_icmil_ens20x20(
                m2, ens50[:, ctx_idx], t_ctx, e_ctx, ens50[:, qry_idx], eval_grid, device, subset_batch=10
            )
            r4, sv4 = predict_survival_icmil_ens20x20(
                m4, ens50[:, ctx_idx], t_ctx, e_ctx, ens50[:, qry_idx], eval_grid, device, subset_batch=10
            )
            del ens50

            comps_2k.append(
                precompute_query_metric_components(t_ctx, e_ctx, t_qry, e_qry, r2, sv2, tau, eval_grid, verify=False)
            )
            comps_4k.append(
                precompute_query_metric_components(t_ctx, e_ctx, t_qry, e_qry, r4, sv4, tau, eval_grid, verify=False)
            )

        b_4k_minus_2k = patient_bootstrap_across_draws(
            qry_idxs, comps_4k, comps_2k, n_pool_patients=n_dev, n_boot=2000, seed=1_200_000 + cs
        )
        out_rows.append(
            {
                "context_size": cs,
                "step2000_uno_c_mean": p1_by_cs[cs]["icmil_uno_c_mean"],
                "step4000_uno_c_mean": p2_by_cs[cs]["icmil_uno_c_mean"],
                "diff_step4000_minus_step2000_uno_c_mean": float(b_4k_minus_2k["uno_c_index"]["mean_diff"]),
                "diff_step4000_minus_step2000_uno_c_patient_boot_ci95": [
                    float(b_4k_minus_2k["uno_c_index"]["ci95_patient_boot_low"]),
                    float(b_4k_minus_2k["uno_c_index"]["ci95_patient_boot_high"]),
                ],
                "step2000_ibs_mean": p1_by_cs[cs]["icmil_ibs_mean"],
                "step4000_ibs_mean": p2_by_cs[cs]["icmil_ibs_mean"],
                "diff_step4000_minus_step2000_ibs_mean": float(b_4k_minus_2k["ibs"]["mean_diff"]),
                "diff_step4000_minus_step2000_ibs_patient_boot_ci95": [
                    float(b_4k_minus_2k["ibs"]["ci95_patient_boot_low"]),
                    float(b_4k_minus_2k["ibs"]["ci95_patient_boot_high"]),
                ],
                "step2000_spearman_orig_vs_ctx_shuf_mean": p1_by_cs[cs]["spearman_orig_vs_ctx_lbl_shuf_mean"],
                "step4000_spearman_orig_vs_ctx_shuf_mean": p2_by_cs[cs]["spearman_orig_vs_ctx_lbl_shuf_mean"],
                "diff_step4000_minus_step2000_spearman_mean": float(
                    p2_by_cs[cs]["spearman_orig_vs_ctx_lbl_shuf_mean"]
                    - p1_by_cs[cs]["spearman_orig_vs_ctx_lbl_shuf_mean"]
                ),
            }
        )

    del m2, m4
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_rows


def run_phase4b_part2(stage: str = "all", num_workers: int = 12) -> dict[str, Any]:
    paths = load_project_paths()
    res_dir = assert_writable_path(paths.results_root)
    res_dir.mkdir(parents=True, exist_ok=True)
    prior_dir = assert_writable_path(ICMIL_SURV_ROOT / "workdir" / "priors_phase4b")
    ckpt_dir = assert_writable_path(ICMIL_SURV_ROOT / "workdir" / "phase4b_checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    val_std_h5 = assert_writable_path(DEFAULT_VAL_H5)
    if not val_std_h5.is_file():
        build_fixed_validation_h5(val_std_h5, num_tasks=200, seed=20261119)

    val_highctx_h5 = assert_writable_path(DEFAULT_HIGHCTX_VAL_H5)
    if not val_highctx_h5.is_file():
        build_highctx_validation_h5(val_highctx_h5, num_tasks=200, min_n_bags=188, max_n_bags=250, bag_size=20)

    if stage in ("generate", "all"):
        shortcut_res = ensure_phase4b_shortcut_300tasks(res_dir)
        gen_report = generate_and_verify_256k_corpus(prior_dir, res_dir, num_workers=num_workers)
        if stage == "generate":
            return {"shortcut_300tasks": shortcut_res, "generation_report": gen_report}
    else:
        shortcut_res = json.loads((res_dir / "phase4b_part2_shortcut_300tasks.json").read_text(encoding="utf-8"))
        gen_report = json.loads((res_dir / "phase4b_part2_generation_report.json").read_text(encoding="utf-8"))
        if not shortcut_res["passes_gate_ci95_upper_le_0_53"]:
            raise RuntimeError("Shortcut gate did not pass.")
        if not gen_report["passes_size_and_time_gate"]:
            raise RuntimeError("Generation size/time gate did not pass.")
        assert_zero_task_reuse(
            max_visits_per_used_task=int(gen_report["zero_reuse_verification"]["max_visits_per_task"]),
            any_wraparound=bool(gen_report["zero_reuse_verification"]["any_wraparound"]),
        )

    # Stage 2: Retrain 2,000 steps (step 2,000 -> step 4,000)
    ckpt_2000_src = ICMIL_SURV_ROOT / "workdir" / "phase3_checkpoints" / "checkpoint_step_0002000.pt"
    if not ckpt_2000_src.is_file():
        raise FileNotFoundError(f"Missing Phase 3 step-2,000 checkpoint: {ckpt_2000_src}")

    val_csv = assert_writable_path(res_dir / "phase4b_part2_val_curve.csv")
    cur_step, cur_ckpt = _highest_phase4b_ckpt(ckpt_dir, cap_step=4000)
    resume_ckpt = cur_ckpt if (cur_ckpt is not None and cur_step > 2000) else ckpt_2000_src

    if cur_step >= 4000 and cur_ckpt is not None:
        meta_4k = torch.load(cur_ckpt, map_location="cpu", weights_only=True)
        train_stats: dict[str, Any] = {
            "skipped_already_done": True,
            "steps_completed": 4000,
            "cumulative_train_wall_s": float(meta_4k.get("cumulative_train_wall_s", 0.0)),
        }
    else:
        cli_args = [
            "--data-dir",
            str(prior_dir),
            "--val-h5",
            str(val_std_h5),
            "--extra-val-h5",
            str(val_highctx_h5),
            "--val-log-csv",
            str(val_csv),
            "--ckpt-dir",
            str(ckpt_dir),
            "--save-every",
            "500",
            "--out",
            str(ckpt_dir / "latest.pt"),
            "--resume",
            str(resume_ckpt),
            "--reset-prior-counters-at-step",
            "2000",
            "--max-steps",
            "4000",
            "--steps-per-epoch",
            "5",
            "--effective-batch-size",
            "128",
            "--micro-batch-size",
            "8",
            "--vram-fraction",
            "0.78",
            "--gradient-checkpointing",
            "--head-lr",
            "8e-4",
            "--backbone-lr",
            "1.5e-4",
            "--warmup-steps",
            "400",
            "--eval-every",
            "500",
            "--eval-on-resume",
            "--ctx-shuffle-gate-min-drop",
            "0.05",
            "--log-every",
            "50",
            "--seed",
            "20261119",
            "--device",
            "cuda",
        ]
        train_stats = train_survival(build_parser().parse_args(cli_args))

    # Stage 3: Evaluate checkpoint_step_0004000.pt with Part 1 protocol + paired comparison vs step 2,000
    ckpt_4000 = ckpt_dir / "checkpoint_step_0004000.pt"
    if not ckpt_4000.is_file():
        raise FileNotFoundError(f"Expected step-4,000 checkpoint at {ckpt_4000}")

    hancock_4000 = evaluate_checkpoint_slide_pca25_ens50(
        ckpt_path=ckpt_4000,
        expected_step=4000,
        out_summary_name="phase4b_part2_hancock_step4000_summary.json",
        out_csv_name="phase4b_part2_hancock_step4000_draw_metrics.csv",
        stage_label="phase4b_part2_step4000",
        force_rerun=False,
    )

    paired_vs_2000 = compute_paired_step4000_vs_step2000_bootstrap(
        ckpt_2000=ckpt_2000_src,
        ckpt_4000=ckpt_4000,
        results_dir=res_dir,
    )

    with val_csv.open("r", newline="", encoding="utf-8") as fh:
        val_curve = [{k: (int(v) if k == "step" else float(v)) for k, v in r.items()} for r in csv.DictReader(fh)]

    final_summary = {
        "shortcut_300tasks": shortcut_res,
        "generation_report": gen_report,
        "train_stats": train_stats,
        "validation_curve_500step": val_curve,
        "hancock_step4000_slide_pca25_ens50x20": hancock_4000,
        "paired_step4000_minus_step2000_comparison": paired_vs_2000,
    }
    out_summary = assert_writable_path(res_dir / "phase4b_part2_summary.json")
    out_summary.write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    return final_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["generate", "train_and_eval", "all"], default="all")
    ap.add_argument("--num-workers", type=int, default=min(12, max(4, (os.cpu_count() or 8) - 2)))
    args = ap.parse_args()

    res = run_phase4b_part2(stage=args.stage, num_workers=args.num_workers)
    if args.stage == "generate":
        gen = res["generation_report"]
        print(
            json.dumps(
                {
                    "status": "generation_completed",
                    "distinct_tasks": gen["distinct_tasks_total"],
                    "total_disk_gb_decimal": gen["total_disk_gb_decimal"],
                    "total_disk_gib_binary": gen["total_disk_gib_binary"],
                    "total_generation_minutes": gen["total_generation_minutes"],
                    "total_generation_hours": gen["total_generation_hours"],
                    "passes_size_and_time_gate": gen["passes_size_and_time_gate"],
                    "shortcut_passes_gate": res["shortcut_300tasks"]["passes_gate_ci95_upper_le_0_53"],
                },
                indent=2,
            )
        )
    else:
        print(
            json.dumps(
                {
                    "status": "phase4b_part2_completed",
                    "step4000_overall_uno_c": res["hancock_step4000_slide_pca25_ens50x20"][
                        "overall_mean_uno_c_slide_pca25_ens50x20"
                    ],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
