"""Phase 3 Step 1: 300-test-task shortcut test with 95% confidence interval gate.

Fits ONE global context-free ``ridge_cox`` (``CoxPHSurvivalAnalysis`` with 5-fold
task-grouped CV) on pooled bag features from 100 synthetic training tasks and applies
it unchanged (zero access to test-task context bags or context labels) to 300 unseen
synthetic test tasks.

Gate (Phase 3 Step 1):
  - Report mean Uno C-index with a 95% confidence interval (both two-sided Student-t
    95% CI and 10,000-resample task-level percentile bootstrap 95% CI).
  - The 95% upper confidence limit MUST be <= 0.53.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
import torch

EVAL_ROOT = Path(__file__).resolve().parents[1]
ICMIL_SURV_ROOT = EVAL_ROOT / "icmil_surv"
for p_str in (str(EVAL_ROOT), str(ICMIL_SURV_ROOT)):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from pipeline.paths_config import assert_writable_path, load_project_paths
from pipeline.icmil_helpers import (
    compute_scale_free_uno_c,
    fit_single_global_ridge_cox,
)
from pipeline.icmil_helpers import extract_full_25d_bag_features
from icmil.datagen.config import PAPER_TRAIN_WEIGHTS, SURVIVAL_PAPER_CONFIG
from icmil.datagen.priors.dataset import BaggedPriorDataset


def _mean_and_ci95(values: np.ndarray, n_boot: int = 10_000, seed: int = 20260301) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    mean_v = float(np.mean(arr))
    sd_v = float(np.std(arr, ddof=1))
    se_v = float(sd_v / np.sqrt(n))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_t_low = mean_v - t_crit * se_v
    ci_t_high = mean_v + t_crit * se_v

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[boot_idx].mean(axis=1)
    ci_b_low, ci_b_high = np.quantile(boot_means, [0.025, 0.975])

    return {
        "n_tasks": n,
        "mean": mean_v,
        "sd": sd_v,
        "se": se_v,
        "median": float(np.median(arr)),
        "ci95_t_low": float(ci_t_low),
        "ci95_t_high": float(ci_t_high),
        "ci95_boot_low": float(ci_b_low),
        "ci95_boot_high": float(ci_b_high),
    }


def sample_survival_tasks_on_device(
    n_tasks: int,
    seed: int,
    gen_device: str,
) -> list[dict[str, Any]]:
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

    shape = SURVIVAL_PAPER_CONFIG.shape
    datasets: dict[str, BaggedPriorDataset] = {}
    for name in arm_names:
        arm = arm_map[name]
        datasets[name] = BaggedPriorDataset(
            batch_size=1,
            min_features=shape.min_features,
            max_features=shape.max_features,
            min_classes=shape.min_classes,
            max_classes=shape.max_classes,
            min_bag_size=6,
            max_bag_size=20,
            min_n_bags=shape.min_n_bags,
            max_n_bags=shape.max_n_bags,
            min_train_size=shape.min_train_size,
            max_train_size=shape.max_train_size,
            device=gen_device,
            **arm.prior_kwargs,
        )

    tasks: list[dict[str, Any]] = []
    for idx in range(n_tasks):
        arm_name = str(rng.choice(arm_names, p=arm_probs))
        ds = datasets[arm_name]
        params = ds.sample_params()
        params.bag_size = int(rng.integers(6, 21))
        params.max_instance_classes = int(rng.integers(2, 21))
        train_ratio = float(rng.uniform(shape.min_train_size, shape.max_train_size))
        params.n_train = max(1, min(int(params.n_bags * train_ratio), params.n_bags - 1))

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


def run_phase3_shortcut_300tasks(
    n_train_tasks: int = 100,
    n_test_tasks: int = 300,
    train_seed: int = 20261101,
    test_seed: int = 20261202,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    paths = load_project_paths()
    results_dir = assert_writable_path(paths.results_root)
    results_dir.mkdir(parents=True, exist_ok=True)

    gen_device = "cuda" if torch.cuda.is_available() else "cpu"
    train_tasks = sample_survival_tasks_on_device(n_train_tasks, seed=train_seed, gen_device=gen_device)
    test_tasks = sample_survival_tasks_on_device(n_test_tasks, seed=test_seed, gen_device=gen_device)

    tr_full_list: list[np.ndarray] = []
    tr_stats_list: list[np.ndarray] = []
    tr_t_norm_list: list[np.ndarray] = []
    tr_e_list: list[np.ndarray] = []
    tr_groups: list[np.ndarray] = []

    for g_idx, task in enumerate(train_tasks):
        full_166, stats_16 = extract_full_25d_bag_features(task["X"])
        t_raw = task["time"]
        t_med = max(float(np.median(t_raw)), 1e-8)
        tr_full_list.append(full_166)
        tr_stats_list.append(stats_16)
        tr_t_norm_list.append(t_raw / t_med)
        tr_e_list.append(task["event"])
        tr_groups.append(np.full(t_raw.shape[0], g_idx, dtype=np.int64))

    X_tr_full_raw = np.vstack(tr_full_list)
    X_tr_stats_raw = np.vstack(tr_stats_list)
    t_tr_all = np.concatenate(tr_t_norm_list)
    e_tr_all = np.concatenate(tr_e_list)
    groups_tr_all = np.concatenate(tr_groups)

    scaler_full = StandardScaler().fit(X_tr_full_raw)
    scaler_stats = StandardScaler().fit(X_tr_stats_raw)

    cox_full, alpha_full, cv_nll_full = fit_single_global_ridge_cox(
        scaler_full.transform(X_tr_full_raw), t_tr_all, e_tr_all, groups_tr_all
    )
    cox_stats, alpha_stats, cv_nll_stats = fit_single_global_ridge_cox(
        scaler_stats.transform(X_tr_stats_raw), t_tr_all, e_tr_all, groups_tr_all
    )

    rows: list[dict[str, Any]] = []
    for task in test_tasks:
        n_tr = task["n_train"]
        t_ctx, e_ctx = task["time"][:n_tr], task["event"][:n_tr]
        t_qry, e_qry = task["time"][n_tr:], task["event"][n_tr:]
        eta_qry = task["oracle_eta"][n_tr:]

        full_qry, stats_qry = extract_full_25d_bag_features(task["X"][n_tr:])
        pred_full = cox_full.predict(scaler_full.transform(full_qry))
        pred_stats = cox_stats.predict(scaler_stats.transform(stats_qry))

        uno_full, tau_used = compute_scale_free_uno_c(t_ctx, e_ctx, t_qry, e_qry, pred_full)
        uno_stats, _ = compute_scale_free_uno_c(t_ctx, e_ctx, t_qry, e_qry, pred_stats)
        uno_oracle, _ = compute_scale_free_uno_c(t_ctx, e_ctx, t_qry, e_qry, eta_qry)

        rows.append(
            {
                "test_task_idx": task["task_idx"],
                "arm": task["arm"],
                "n_bags": task["n_bags"],
                "n_train": n_tr,
                "n_query": task["n_bags"] - n_tr,
                "bag_size": task["bag_size"],
                "censor_rate": float(1.0 - np.mean(task["event"])),
                "tau_used": tau_used,
                "uno_c_fixed_ridge_cox_166f": uno_full,
                "uno_c_fixed_ridge_cox_16stats": uno_stats,
                "uno_c_oracle_true_risk": uno_oracle,
            }
        )

    df = pd.DataFrame(rows)
    csv_out = assert_writable_path(results_dir / "phase3_shortcut_test_300tasks.csv")
    df.to_csv(csv_out, index=False)

    st_166 = _mean_and_ci95(df["uno_c_fixed_ridge_cox_166f"].to_numpy(), seed=20260311)
    st_16 = _mean_and_ci95(df["uno_c_fixed_ridge_cox_16stats"].to_numpy(), seed=20260312)
    st_oracle = _mean_and_ci95(df["uno_c_oracle_true_risk"].to_numpy(), seed=20260313)

    passes_gate = bool(
        st_166["ci95_t_high"] <= 0.53
        and st_166["ci95_boot_high"] <= 0.53
        and st_16["ci95_t_high"] <= 0.53
        and st_16["ci95_boot_high"] <= 0.53
    )

    per_arm = {}
    for arm_name, gdf in df.groupby("arm"):
        per_arm[str(arm_name)] = {
            "n_tasks": int(len(gdf)),
            "uno_c_166f_mean": float(gdf["uno_c_fixed_ridge_cox_166f"].mean()),
            "uno_c_16stats_mean": float(gdf["uno_c_fixed_ridge_cox_16stats"].mean()),
            "uno_c_oracle_mean": float(gdf["uno_c_oracle_true_risk"].mean()),
            "censor_rate_mean": float(gdf["censor_rate"].mean()),
        }

    summary = {
        "n_train_tasks": n_train_tasks,
        "n_test_tasks": n_test_tasks,
        "train_seed": train_seed,
        "test_seed": test_seed,
        "generation_device": gen_device,
        "n_pooled_train_bags": int(X_tr_full_raw.shape[0]),
        "gate_upper_ci95_limit": 0.53,
        "passes_gate_ci95_upper_le_0_53": passes_gate,
        "fixed_ridge_cox_166f": {
            **st_166,
            "selected_l2_alpha": alpha_full,
            "cv_neg_pll": cv_nll_full,
            "passes_upper_le_0_53": bool(st_166["ci95_t_high"] <= 0.53 and st_166["ci95_boot_high"] <= 0.53),
        },
        "fixed_ridge_cox_16stats_rotation_invariant": {
            **st_16,
            "selected_l2_alpha": alpha_stats,
            "cv_neg_pll": cv_nll_stats,
            "passes_upper_le_0_53": bool(st_16["ci95_t_high"] <= 0.53 and st_16["ci95_boot_high"] <= 0.53),
        },
        "oracle_true_log_risk": st_oracle,
        "observed_censoring_rate": {
            "mean": float(df["censor_rate"].mean()),
            "median": float(df["censor_rate"].median()),
            "q10": float(df["censor_rate"].quantile(0.10)),
            "q90": float(df["censor_rate"].quantile(0.90)),
        },
        "per_arm_breakdown": per_arm,
        "elapsed_seconds": float(time.perf_counter() - t0),
    }

    json_out = assert_writable_path(results_dir / "phase3_shortcut_test_300tasks.json")
    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    summary = run_phase3_shortcut_300tasks()
    print(json.dumps(summary, indent=2))
    if not summary["passes_gate_ci95_upper_le_0_53"]:
        raise SystemExit(
            f"PHASE 3 STEP 1 SHORTCUT GATE FAILED: 95% CI upper exceeded 0.53 -> {summary['fixed_ridge_cox_166f']}"
        )


if __name__ == "__main__":
    main()
