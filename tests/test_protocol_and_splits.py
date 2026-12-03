"""Unit tests for protocol SHA-256 integrity, HANCOCK split disjointness, context-label sensitivity, and clean imports."""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pipeline.icmil_helpers import (
    assert_context_label_sensitivity,
    assert_zero_task_reuse,
    should_skip_finished_outputs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def assert_splits_disjoint(
    locked_test_ids: list[str],
    dev_pool_ids: list[str],
    draws: list[dict[str, Any]],
    expected_total: int | None = None,
    draw_pool_ids: list[str] | None = None,
) -> None:
    if len(locked_test_ids) != len(set(locked_test_ids)):
        raise AssertionError("Duplicate patient_id detected inside locked_test split.")
    if len(dev_pool_ids) != len(set(dev_pool_ids)):
        raise AssertionError("Duplicate patient_id detected inside dev_pool split.")

    test_set = set(locked_test_ids)
    dev_set = set(dev_pool_ids)
    if test_set & dev_set:
        raise AssertionError("Patient(s) appear in both locked_test and dev_pool.")
    if expected_total is not None and (len(test_set) + len(dev_set) != expected_total):
        raise AssertionError(f"Expected {expected_total} total patients, got {len(test_set) + len(dev_set)}")

    expected_draw_set = set(draw_pool_ids) if draw_pool_ids is not None else dev_set
    if not expected_draw_set.issubset(dev_set) or (expected_draw_set & test_set):
        raise AssertionError("Invalid draw_pool_ids.")

    for d in draws:
        ctx_ids = d["context_patient_ids"]
        qry_ids = d["query_patient_ids"]
        ctx_set, qry_set = set(ctx_ids), set(qry_ids)
        if len(ctx_ids) != len(ctx_set) or len(qry_ids) != len(qry_set):
            raise AssertionError("Duplicate patient_id in draw.")
        if ctx_set & qry_set:
            raise AssertionError("Patient(s) appear in both context and query.")
        if (ctx_set & test_set) or (qry_set & test_set):
            raise AssertionError("Locked test patient(s) leaked into draw.")
        if (ctx_set | qry_set) != expected_draw_set:
            raise AssertionError("Union of context and query does not match expected draw pool.")


def test_protocols_sha256sums_match_frozen_files() -> None:
    sums_path = REPO_ROOT / "protocols" / "SHA256SUMS.txt"
    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 5
    for ln in lines:
        expected_sha, fname = ln.split()
        fpath = REPO_ROOT / "protocols" / fname
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"SHA-256 mismatch on {fname}"


def test_hancock_release_splits_are_strictly_disjoint() -> None:
    s_root = REPO_ROOT / "splits" / "hancock"
    locked_ids = pd.read_csv(s_root / "locked_test_all_153_ids.csv", dtype=str)["patient_id"].tolist()
    dev_all_ids = pd.read_csv(s_root / "dev_pool_all_610_ids.csv", dtype=str)["patient_id"].tolist()
    dev_wsi_ids = pd.read_csv(s_root / "dev_pool_wsi_565_ids.csv", dtype=str)["patient_id"].tolist()

    assert len(locked_ids) == 153
    assert len(dev_all_ids) == 610
    assert len(dev_wsi_ids) == 565

    draws = []
    for c_size, expected_q in [(50, 515), (100, 465), (200, 365)]:
        for d_idx in range(20):
            df = pd.read_csv(s_root / "draws" / f"context_{c_size}" / f"draw_{d_idx:02d}.csv", dtype=str)
            ctx_ids = df.loc[df["role"] == "context", "patient_id"].tolist()
            qry_ids = df.loc[df["role"] == "query", "patient_id"].tolist()
            assert len(ctx_ids) == c_size
            assert len(qry_ids) == expected_q
            draws.append({"context_size": c_size, "draw_index": d_idx, "context_patient_ids": ctx_ids, "query_patient_ids": qry_ids})

    assert len(draws) == 60
    assert_splits_disjoint(locked_ids, dev_all_ids, draws, expected_total=763, draw_pool_ids=dev_wsi_ids)

    # Confirm negative checks trigger AssertionError
    bad_draw = copy.deepcopy(draws[:1])
    bad_draw[0]["query_patient_ids"][0] = bad_draw[0]["context_patient_ids"][0]
    with pytest.raises(AssertionError):
        assert_splits_disjoint(locked_ids, dev_all_ids, bad_draw, draw_pool_ids=dev_wsi_ids)


def test_context_label_sensitivity_and_zero_reuse_guards(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    r_norm = np.linspace(-2.0, 2.0, 50)
    r_shuf = rng.permutation(r_norm)
    assert_context_label_sensitivity(r_norm, r_shuf, uno_c_normal=0.68, uno_c_ctx_shuffled=0.50)

    with pytest.raises(AssertionError, match="Context-use gate failed"):
        assert_context_label_sensitivity(r_norm, r_norm + 1e-5, uno_c_normal=0.50, uno_c_ctx_shuffled=0.50)

    assert_zero_task_reuse(max_visits_per_used_task=1, any_wraparound=False)
    with pytest.raises(AssertionError, match="Task-reuse gate failed"):
        assert_zero_task_reuse(max_visits_per_used_task=2, any_wraparound=False)

    f1 = tmp_path / "done.json"
    assert not should_skip_finished_outputs([f1])
    f1.write_text("{}", encoding="utf-8")
    assert should_skip_finished_outputs([f1])
    assert not should_skip_finished_outputs([f1], force_rerun=True)

    p1 = json.loads((REPO_ROOT / "results/development_and_audits/phase1_summary.json").read_text(encoding="utf-8"))
    d1 = p1["d1_exact_v2_generator_200_tasks"]
    assert d1["spearman_normal_vs_ctx_shuffle_mean"] > 0.99


def test_all_release_modules_import_cleanly() -> None:
    modules = [
        "survicmil",
        "pipeline.metrics",
        "pipeline.models",
        "pipeline.preprocessing",
        "pipeline.abmil",
        "pipeline.mil_cox_models",
        "pipeline.slide_pca_ensemble",
        "pipeline.icmil_helpers",
        "attribution.subset_attribution",
        "analyses.camelyon_baselines",
        "analyses.camelyon_make_tile_labels",
        "figures.generate_paper_figures_and_tables",
    ]
    for mod in modules:
        importlib.import_module(mod)
