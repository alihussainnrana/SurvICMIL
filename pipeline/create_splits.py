"""Stage 2: Create patient-level locked 20% test split and 20 repeated draws
at context sizes 50, 100, and 200 from the remaining 80% development pool.

All splits are stratified by overall-survival event (``os_event``) at the
patient level.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedShuffleSplit


EVAL_ROOT = Path(__file__).resolve().parents[1]
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from pipeline.paths_config import assert_writable_path, load_project_paths


def _resolve_split_cfg_path(rel_str: str, eval_root: Path) -> Path:
    paths = load_project_paths()
    if eval_root.resolve() == EVAL_ROOT.resolve():
        return paths.resolve_stage_rel(rel_str)
    return eval_root / rel_str


def generate_all_splits(eval_root: Path = EVAL_ROOT) -> dict[str, Any]:
    cfg = yaml.safe_load((eval_root / "configs" / "hancock_stage1_2.yaml").read_text(encoding="utf-8"))
    scfg = cfg["splits"]
    table_path = _resolve_split_cfg_path(cfg["hancock"]["outputs"]["patient_table_parquet"], eval_root)

    df = pd.read_parquet(table_path)[["patient_id", "os_event", "recurrence_event", "has_wsi"]].copy()
    assert df["patient_id"].is_unique, "Duplicate patient_id in patient table"
    df = df.sort_values("patient_id").reset_index(drop=True)

    seed = int(scfg["seed"])
    test_fraction = float(scfg["test_fraction"])
    strat_col = str(scfg["stratify_col"])
    context_sizes = [int(c) for c in scfg["context_sizes"]]
    n_draws = int(scfg["n_draws"])

    n_total = len(df)
    n_test = int(round(n_total * test_fraction))
    y_all = df[strat_col].astype(int).to_numpy()

    outer_sss = StratifiedShuffleSplit(n_splits=1, test_size=n_test, random_state=seed)
    dev_idx, test_idx = next(outer_sss.split(df["patient_id"].to_numpy(), y_all))

    dev_df = df.iloc[np.sort(dev_idx)].reset_index(drop=True)
    test_df = df.iloc[np.sort(test_idx)].reset_index(drop=True)

    assert len(dev_df) + len(test_df) == n_total
    assert set(dev_df["patient_id"]).isdisjoint(set(test_df["patient_id"]))

    # Save locked 20% test split
    locked_json_path = assert_writable_path(_resolve_split_cfg_path(scfg["paths"]["locked_test_json"], eval_root))
    locked_csv_path = assert_writable_path(_resolve_split_cfg_path(scfg["paths"]["locked_test_csv"], eval_root))
    locked_json_path.parent.mkdir(parents=True, exist_ok=True)

    locked_payload = {
        "split_name": "locked_test_20pct",
        "seed": seed,
        "stratify_col": strat_col,
        "test_fraction_target": test_fraction,
        "n_patients": int(len(test_df)),
        "n_os_events": int(test_df["os_event"].sum()),
        "os_event_rate": round(float(test_df["os_event"].mean()), 6),
        "n_recurrence_events": int(test_df["recurrence_event"].sum()),
        "n_has_wsi": int(test_df["has_wsi"].sum()),
        "patient_ids": test_df["patient_id"].tolist(),
    }
    locked_json_path.write_text(json.dumps(locked_payload, indent=2), encoding="utf-8")
    test_df[["patient_id"]].to_csv(locked_csv_path, index=False)

    # Save development pool manifest (contains ONLY the 80% remainder IDs)
    dev_pool_path = assert_writable_path(_resolve_split_cfg_path(scfg["paths"]["dev_pool_json"], eval_root))
    dev_payload = {
        "split_name": "dev_pool_80pct",
        "seed": seed,
        "stratify_col": strat_col,
        "n_patients": int(len(dev_df)),
        "n_os_events": int(dev_df["os_event"].sum()),
        "os_event_rate": round(float(dev_df["os_event"].mean()), 6),
        "n_recurrence_events": int(dev_df["recurrence_event"].sum()),
        "n_has_wsi": int(dev_df["has_wsi"].sum()),
        "context_sizes": context_sizes,
        "n_draws_per_context_size": n_draws,
        "patient_ids": dev_df["patient_id"].tolist(),
    }
    dev_pool_path.write_text(json.dumps(dev_payload, indent=2), encoding="utf-8")

    # Generate 20 repeated stratified context/query draws from dev_df for each context size
    draws_root = assert_writable_path(_resolve_split_cfg_path(scfg["paths"]["draws_dir"], eval_root))
    y_dev = dev_df[strat_col].astype(int).to_numpy()
    dev_pids = dev_df["patient_id"].to_numpy()

    draw_summaries: dict[str, Any] = {}
    for c_size in context_sizes:
        c_dir = draws_root / f"context_{c_size}"
        c_dir.mkdir(parents=True, exist_ok=True)
        # Deterministic seed offset per context size
        c_seed = seed + c_size * 1000
        sss = StratifiedShuffleSplit(n_splits=n_draws, train_size=c_size, random_state=c_seed)
        ctx_event_counts: list[int] = []
        qry_event_counts: list[int] = []

        for draw_idx, (ctx_i, qry_i) in enumerate(sss.split(dev_pids, y_dev)):
            ctx_sub = dev_df.iloc[np.sort(ctx_i)]
            qry_sub = dev_df.iloc[np.sort(qry_i)]

            assert len(ctx_sub) == c_size
            assert len(qry_sub) == len(dev_df) - c_size
            assert set(ctx_sub["patient_id"]).isdisjoint(set(qry_sub["patient_id"]))
            assert set(ctx_sub["patient_id"]).isdisjoint(set(test_df["patient_id"]))
            assert set(qry_sub["patient_id"]).isdisjoint(set(test_df["patient_id"]))

            ctx_ev = int(ctx_sub["os_event"].sum())
            qry_ev = int(qry_sub["os_event"].sum())
            ctx_event_counts.append(ctx_ev)
            qry_event_counts.append(qry_ev)

            draw_payload = {
                "context_size": c_size,
                "query_size": int(len(qry_sub)),
                "draw_index": draw_idx,
                "seed": c_seed,
                "stratify_col": strat_col,
                "n_context_os_events": ctx_ev,
                "n_query_os_events": qry_ev,
                "n_context_has_wsi": int(ctx_sub["has_wsi"].sum()),
                "n_query_has_wsi": int(qry_sub["has_wsi"].sum()),
                "context_patient_ids": ctx_sub["patient_id"].tolist(),
                "query_patient_ids": qry_sub["patient_id"].tolist(),
            }
            (c_dir / f"draw_{draw_idx:02d}.json").write_text(
                json.dumps(draw_payload, indent=2), encoding="utf-8"
            )
            draw_csv = pd.DataFrame(
                {
                    "patient_id": ctx_sub["patient_id"].tolist() + qry_sub["patient_id"].tolist(),
                    "role": ["context"] * len(ctx_sub) + ["query"] * len(qry_sub),
                }
            )
            draw_csv.to_csv(c_dir / f"draw_{draw_idx:02d}.csv", index=False)

        draw_summaries[f"context_{c_size}"] = {
            "context_size": c_size,
            "query_size": int(len(dev_df) - c_size),
            "n_draws": n_draws,
            "context_os_events_min_max": [min(ctx_event_counts), max(ctx_event_counts)],
            "query_os_events_min_max": [min(qry_event_counts), max(qry_event_counts)],
        }

    summary = {
        "n_total_patients": n_total,
        "locked_test": {
            "n_patients": int(len(test_df)),
            "fraction_actual": round(len(test_df) / n_total, 6),
            "n_os_events": int(test_df["os_event"].sum()),
            "os_event_rate": round(float(test_df["os_event"].mean()), 6),
            "n_recurrence_events": int(test_df["recurrence_event"].sum()),
            "n_has_wsi": int(test_df["has_wsi"].sum()),
        },
        "dev_pool": {
            "n_patients": int(len(dev_df)),
            "fraction_actual": round(len(dev_df) / n_total, 6),
            "n_os_events": int(dev_df["os_event"].sum()),
            "os_event_rate": round(float(dev_df["os_event"].mean()), 6),
            "n_recurrence_events": int(dev_df["recurrence_event"].sum()),
            "n_has_wsi": int(dev_df["has_wsi"].sum()),
        },
        "repeated_draws": draw_summaries,
        "total_draw_files_json": len(context_sizes) * n_draws,
        "total_draw_files_csv": len(context_sizes) * n_draws,
    }
    sum_out = assert_writable_path(_resolve_split_cfg_path(scfg["paths"]["splits_summary_json"], eval_root))
    sum_out.parent.mkdir(parents=True, exist_ok=True)
    sum_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def regenerate_wsi_dev_draws(eval_root: Path = EVAL_ROOT) -> dict[str, Any]:
    """Fix F4: Regenerate the 60 context/query draws using ONLY development patients
    who have a primary-tumour slide, keeping the locked test split untouched and unread.
    """
    cfg = yaml.safe_load((eval_root / "configs" / "hancock_stage1_2.yaml").read_text(encoding="utf-8"))
    scfg = cfg["splits"]
    hcfg = cfg["hancock"]

    locked_json_path = _resolve_split_cfg_path(scfg["paths"]["locked_test_json"], eval_root)
    locked_csv_path = _resolve_split_cfg_path(scfg["paths"]["locked_test_csv"], eval_root)
    assert locked_json_path.exists() and locked_csv_path.exists(), "Locked test split files must already exist."
    stat_json_before = (locked_json_path.stat().st_size, locked_json_path.stat().st_mtime_ns)
    stat_csv_before = (locked_csv_path.stat().st_size, locked_csv_path.stat().st_mtime_ns)

    dev_pool_path = assert_writable_path(_resolve_split_cfg_path(scfg["paths"]["dev_pool_json"], eval_root))
    dev_payload = json.loads(dev_pool_path.read_text(encoding="utf-8"))
    dev_all_ids = [str(pid) for pid in dev_payload["patient_ids"]]
    dev_all_set = set(dev_all_ids)
    assert len(dev_all_ids) == 610 and len(dev_all_set) == 610

    baseline_path = _resolve_split_cfg_path("data/tables/hancock_baseline_table.parquet", eval_root)
    df_base = pd.read_parquet(baseline_path)[
        ["patient_id", "os_event", "recurrence_event", "has_wsi", "n_primary_tumor_wsi"]
    ].copy()
    df_base["patient_id"] = df_base["patient_id"].astype(str)

    # Cross-check primary-tumour WSI UNI encoding patient IDs in manifest
    wsi_manifest = pd.read_csv(_resolve_split_cfg_path(hcfg["raw_paths"]["wsi_manifest_csv"], eval_root), dtype={"patient_id": str})
    uni_prim_pids = set(
        wsi_manifest.loc[
            (wsi_manifest["archive"] == "WSI_UNI_encodings")
            & (wsi_manifest["filename"].str.startswith("WSI_PrimaryTumor/")),
            "patient_id",
        ].unique()
    )
    table_prim_pids = set(df_base.loc[df_base["has_wsi"], "patient_id"])
    assert uni_prim_pids == table_prim_pids, "Mismatch between primary_tumor_wsi and WSI_UNI_encodings WSI_PrimaryTumor!"

    dev_df = df_base[df_base["patient_id"].isin(dev_all_set)].sort_values("patient_id").reset_index(drop=True)
    assert len(dev_df) == 610

    wsi_dev_df = dev_df[dev_df["has_wsi"]].sort_values("patient_id").reset_index(drop=True)
    assert (wsi_dev_df["n_primary_tumor_wsi"] > 0).all()

    seed = int(scfg["seed"])
    strat_col = str(scfg["stratify_col"])
    context_sizes = [int(c) for c in scfg["context_sizes"]]
    n_draws = int(scfg["n_draws"])

    # Update dev_pool_manifest.json with primary-WSI dev subset metadata
    dev_payload["wsi_dev_filter"] = "has_wsi == True (primary-tumour slide present)"
    dev_payload["n_wsi_dev_patients"] = int(len(wsi_dev_df))
    dev_payload["n_wsi_dev_os_events"] = int(wsi_dev_df["os_event"].sum())
    dev_payload["wsi_dev_os_event_rate"] = round(float(wsi_dev_df["os_event"].mean()), 6)
    dev_payload["n_wsi_dev_recurrence_events"] = int(wsi_dev_df["recurrence_event"].sum())
    dev_payload["wsi_dev_patient_ids"] = wsi_dev_df["patient_id"].tolist()
    dev_pool_path.write_text(json.dumps(dev_payload, indent=2), encoding="utf-8")

    draws_root = assert_writable_path(_resolve_split_cfg_path(scfg["paths"]["draws_dir"], eval_root))
    y_wsi_dev = wsi_dev_df[strat_col].astype(int).to_numpy()
    wsi_dev_pids = wsi_dev_df["patient_id"].to_numpy()

    draw_summaries: dict[str, Any] = {}
    for c_size in context_sizes:
        c_dir = draws_root / f"context_{c_size}"
        c_dir.mkdir(parents=True, exist_ok=True)
        c_seed = seed + c_size * 1000
        sss = StratifiedShuffleSplit(n_splits=n_draws, train_size=c_size, random_state=c_seed)
        ctx_event_counts: list[int] = []
        qry_event_counts: list[int] = []

        for draw_idx, (ctx_i, qry_i) in enumerate(sss.split(wsi_dev_pids, y_wsi_dev)):
            ctx_sub = wsi_dev_df.iloc[np.sort(ctx_i)]
            qry_sub = wsi_dev_df.iloc[np.sort(qry_i)]

            assert len(ctx_sub) == c_size
            assert len(qry_sub) == len(wsi_dev_df) - c_size
            assert bool(ctx_sub["has_wsi"].all()) and bool(qry_sub["has_wsi"].all())
            assert set(ctx_sub["patient_id"]).isdisjoint(set(qry_sub["patient_id"]))

            ctx_ev = int(ctx_sub["os_event"].sum())
            qry_ev = int(qry_sub["os_event"].sum())
            ctx_event_counts.append(ctx_ev)
            qry_event_counts.append(qry_ev)

            draw_payload = {
                "context_size": c_size,
                "query_size": int(len(qry_sub)),
                "draw_index": draw_idx,
                "seed": c_seed,
                "stratify_col": strat_col,
                "pool_filter": "dev_pool_primary_tumor_wsi_only",
                "n_pool_patients": int(len(wsi_dev_df)),
                "n_context_os_events": ctx_ev,
                "n_query_os_events": qry_ev,
                "n_context_has_wsi": int(ctx_sub["has_wsi"].sum()),
                "n_query_has_wsi": int(qry_sub["has_wsi"].sum()),
                "context_patient_ids": ctx_sub["patient_id"].tolist(),
                "query_patient_ids": qry_sub["patient_id"].tolist(),
            }
            (c_dir / f"draw_{draw_idx:02d}.json").write_text(
                json.dumps(draw_payload, indent=2), encoding="utf-8"
            )
            draw_csv = pd.DataFrame(
                {
                    "patient_id": ctx_sub["patient_id"].tolist() + qry_sub["patient_id"].tolist(),
                    "role": ["context"] * len(ctx_sub) + ["query"] * len(qry_sub),
                }
            )
            draw_csv.to_csv(c_dir / f"draw_{draw_idx:02d}.csv", index=False)

        draw_summaries[f"context_{c_size}"] = {
            "context_size": c_size,
            "query_size": int(len(wsi_dev_df) - c_size),
            "n_draws": n_draws,
            "context_os_events_min_max": [min(ctx_event_counts), max(ctx_event_counts)],
            "query_os_events_min_max": [min(qry_event_counts), max(qry_event_counts)],
        }

    sum_out = assert_writable_path(_resolve_split_cfg_path(scfg["paths"]["splits_summary_json"], eval_root))
    prev_summary = json.loads(sum_out.read_text(encoding="utf-8")) if sum_out.exists() else {}
    summary = {
        "n_total_patients": int(len(df_base)),
        "locked_test": prev_summary.get("locked_test", {"unchanged": True}),
        "dev_pool": {
            "n_patients": int(len(dev_df)),
            "fraction_actual": round(len(dev_df) / len(df_base), 6),
            "n_os_events": int(dev_df["os_event"].sum()),
            "os_event_rate": round(float(dev_df["os_event"].mean()), 6),
            "n_recurrence_events": int(dev_df["recurrence_event"].sum()),
            "n_has_wsi": int(dev_df["has_wsi"].sum()),
        },
        "wsi_dev_pool": {
            "n_patients": int(len(wsi_dev_df)),
            "n_excluded_no_primary_wsi": int(len(dev_df) - len(wsi_dev_df)),
            "n_os_events": int(wsi_dev_df["os_event"].sum()),
            "os_event_rate": round(float(wsi_dev_df["os_event"].mean()), 6),
            "n_recurrence_events": int(wsi_dev_df["recurrence_event"].sum()),
        },
        "repeated_draws": draw_summaries,
        "total_draw_files_json": len(context_sizes) * n_draws,
        "total_draw_files_csv": len(context_sizes) * n_draws,
    }
    sum_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Verify locked test files were neither touched nor modified
    assert (locked_json_path.stat().st_size, locked_json_path.stat().st_mtime_ns) == stat_json_before
    assert (locked_csv_path.stat().st_size, locked_csv_path.stat().st_mtime_ns) == stat_csv_before
    return summary


def main() -> None:
    cfg = yaml.safe_load((EVAL_ROOT / "configs" / "hancock_stage1_2.yaml").read_text(encoding="utf-8"))
    locked_json_path = _resolve_split_cfg_path(cfg["splits"]["paths"]["locked_test_json"], EVAL_ROOT)
    if locked_json_path.exists():
        summary = regenerate_wsi_dev_draws(EVAL_ROOT)
    else:
        summary = generate_all_splits(EVAL_ROOT)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
