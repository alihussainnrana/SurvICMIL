"""Guarded I/O helpers for reading HANCOCK patient splits.

- Development scripts MUST use ``load_dev_pool_manifest`` and
  ``load_context_query_draw``, which touch ONLY ``dev_pool_manifest.json`` and
  ``draws/context_*/draw_*.json`` (never the locked test file).
- ``load_locked_test_split`` enforces a runtime call-stack check and raises
  ``PermissionError`` if called by any script outside the explicit test/audit
  allowlist or without ``_unlock_locked_test=True``.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import inspect
import json
from pathlib import Path
from typing import Any


EVAL_ROOT = Path(__file__).resolve().parents[1]
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from pipeline.paths_config import load_project_paths

AUTHORIZED_LOCKED_TEST_CALLERS = frozenset(
    {
        (EVAL_ROOT / "tests" / "test_splits_disjointness.py").resolve(),
        (EVAL_ROOT / "tests" / "test_locked_test_guard.py").resolve(),
    }
)


def _resolve_splits_dir(eval_root: Path | None = None) -> Path:
    paths = load_project_paths()
    if eval_root is not None and eval_root.resolve() != EVAL_ROOT.resolve():
        return eval_root / "data" / "splits"
    return paths.data_root / "splits"


def load_dev_pool_manifest(eval_root: Path = EVAL_ROOT) -> dict[str, Any]:
    """Load the 80% non-test development pool manifest (contains zero test IDs)."""
    path = _resolve_splits_dir(eval_root) / "dev_pool_manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_context_query_draw(
    context_size: int,
    draw_index: int,
    eval_root: Path = EVAL_ROOT,
) -> dict[str, Any]:
    """Load one repeated context/query draw from the 80% development remainder."""
    path = (
        _resolve_splits_dir(eval_root)
        / "draws"
        / f"context_{int(context_size)}"
        / f"draw_{int(draw_index):02d}.json"
    )
    if not path.is_file():
        raise FileNotFoundError(f"Split draw file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_locked_test_split(
    *,
    _unlock_locked_test: bool = False,
    eval_root: Path = EVAL_ROOT,
) -> dict[str, Any]:
    """Load the locked 20% test split ONLY from explicitly authorized callers."""
    if not _unlock_locked_test:
        raise PermissionError(
            "Access denied: locked test split cannot be loaded without explicit "
            "_unlock_locked_test=True from an authorized audit/evaluation test."
        )

    caller_frame = inspect.stack()[1]
    caller_path = Path(caller_frame.filename).resolve()
    if caller_path not in AUTHORIZED_LOCKED_TEST_CALLERS:
        raise PermissionError(
            f"Access denied: unauthorized script {caller_path} attempted to read "
            f"the locked test split."
        )

    locked_path = _resolve_splits_dir(eval_root) / "locked_test_split.json"
    return json.loads(locked_path.read_text(encoding="utf-8"))
