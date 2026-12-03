"""Disk-backed float32 memory-mapped bag cache strictly for the 565 WSI-development
patients (wsi_dev_patient_ids).

Held-out test slides inside WSI_UNI_encodings.zip are skipped by filename PID check
before decompressing any HDF5 payload. Using np.memmap keeps resident Python RAM
under a few hundred MB even on memory-constrained hosts.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import io
import json
import re
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

EVAL_ROOT = Path(__file__).resolve().parents[1]
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from pipeline.paths_config import assert_writable_path, load_project_paths
from pipeline.split_io import load_dev_pool_manifest

PID_RE = re.compile(r"PrimaryTumor_HE_(\d+)")


@dataclass
class DevBagMemmapStore:
    pids: list[str]
    flat_features: np.memmap
    offsets: np.ndarray
    bag_sums: np.ndarray
    bag_sq_sums: np.ndarray
    bag_counts: np.ndarray
    meta: dict[str, Any]

    def get_bag(self, idx: int) -> np.ndarray:
        s = int(self.offsets[idx])
        e = int(self.offsets[idx + 1])
        return self.flat_features[s:e]


def _resolve_features_and_data_dirs(eval_root: Path = EVAL_ROOT) -> tuple[Path, Path]:
    paths = load_project_paths()
    if eval_root.resolve() != EVAL_ROOT.resolve():
        return eval_root / "features", eval_root / "data"
    return paths.features_root, paths.data_root


def ensure_wsi_dev_memmap(eval_root: Path = EVAL_ROOT) -> DevBagMemmapStore:
    """Open (or build only if writable) the float32 flat patch memmap for the
    565 WSI development patients from ``FEATURES_ROOT`` in ``paths.yaml``.
    """
    feat_dir, data_dir = _resolve_features_and_data_dirs(eval_root)
    dat_path = feat_dir / "cache_wsi_dev_patches_f32.dat"
    stats_path = feat_dir / "cache_wsi_dev_patches_stats.npz"
    meta_path = feat_dir / "cache_wsi_dev_patches_meta.json"

    dev_manifest = load_dev_pool_manifest(eval_root=eval_root)
    wsi_dev_pids = [str(p) for p in dev_manifest["wsi_dev_patient_ids"]]
    dev_pid_set = set(wsi_dev_pids)

    if not (dat_path.exists() and stats_path.exists() and meta_path.exists()):
        assert_writable_path(feat_dir)
        assert_writable_path(dat_path)
        feat_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        zip_path = data_dir / "raw" / "WSI_UNI_encodings.zip"
        if not zip_path.exists():
            raise FileNotFoundError(f"Missing {zip_path}")

        # Pass 1: Read HDF5 shapes only from metadata headers or single streaming write?
        # Read pooled parquet patch counts first so we know exact total patches in 0.05s!
        import pandas as pd

        pooled_df = pd.read_parquet(feat_dir / "hancock_uni_primary_pooled.parquet")
        pooled_df["patient_id"] = pooled_df["patient_id"].astype(str)
        counts_by_pid = dict(
            zip(pooled_df["patient_id"], pooled_df["n_total_patches"].astype(int))
        )

        bag_counts = np.asarray([counts_by_pid[p] for p in wsi_dev_pids], dtype=np.int64)
        offsets = np.zeros(len(wsi_dev_pids) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(bag_counts)
        total_patches = int(offsets[-1])

        mm = np.memmap(dat_path, dtype=np.float32, mode="w+", shape=(total_patches, 1024))
        write_cursor = {pid: int(offsets[i]) for i, pid in enumerate(wsi_dev_pids)}
        pid_to_idx = {pid: i for i, pid in enumerate(wsi_dev_pids)}

        bag_sums = np.zeros((len(wsi_dev_pids), 1024), dtype=np.float64)
        bag_sq_sums = np.zeros((len(wsi_dev_pids), 1024), dtype=np.float64)

        h5_raw_dtypes: set[str] = set()
        n_skipped_non_dev = 0
        n_read_slides = 0

        with zipfile.ZipFile(zip_path, "r") as zf:
            prim_names = sorted(
                n for n in zf.namelist() if n.startswith("WSI_PrimaryTumor/") and n.endswith(".h5")
            )
            for zname in prim_names:
                m = PID_RE.search(Path(zname).name)
                if not m:
                    raise ValueError(f"Cannot parse patient_id from {zname}")
                pid = m.group(1)
                if pid not in dev_pid_set:
                    n_skipped_non_dev += 1
                    continue

                raw_bytes = zf.read(zname)
                with h5py.File(io.BytesIO(raw_bytes), "r") as hf:
                    feats = np.asarray(hf["features"][:], dtype=np.float32)
                    h5_raw_dtypes.add(str(hf["features"].dtype))

                n_p = int(feats.shape[0])
                cur = write_cursor[pid]
                mm[cur : cur + n_p] = feats
                write_cursor[pid] = cur + n_p

                b_idx = pid_to_idx[pid]
                feats_f64 = feats.astype(np.float64, copy=False)
                bag_sums[b_idx] += feats_f64.sum(axis=0)
                bag_sq_sums[b_idx] += np.square(feats_f64).sum(axis=0)
                n_read_slides += 1

        for i, pid in enumerate(wsi_dev_pids):
            if write_cursor[pid] != int(offsets[i + 1]):
                raise AssertionError(
                    f"Patch count mismatch for {pid}: wrote {write_cursor[pid] - offsets[i]}, "
                    f"expected {bag_counts[i]}"
                )

        mm.flush()
        del mm

        np.savez(
            stats_path,
            offsets=offsets,
            bag_counts=bag_counts,
            bag_sums=bag_sums,
            bag_sq_sums=bag_sq_sums,
        )
        meta = {
            "n_dev_patients": len(wsi_dev_pids),
            "n_dev_primary_slides_read": n_read_slides,
            "n_non_dev_primary_slides_skipped_unread": n_skipped_non_dev,
            "h5_raw_dtypes": sorted(h5_raw_dtypes),
            "storage_dtype": "float32",
            "bag_size_min": int(bag_counts.min()),
            "bag_size_p25": float(np.percentile(bag_counts, 25)),
            "bag_size_median": float(np.median(bag_counts)),
            "bag_size_mean": round(float(bag_counts.mean()), 2),
            "bag_size_p75": float(np.percentile(bag_counts, 75)),
            "bag_size_max": int(bag_counts.max()),
            "total_dev_patches": total_patches,
            "n_bags_gt_1024": int(np.sum(bag_counts > 1024)),
            "frac_bags_gt_1024": round(float(np.mean(bag_counts > 1024)), 6),
            "build_sec": round(time.perf_counter() - t0, 3),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    st = np.load(stats_path)
    offsets = st["offsets"]
    bag_counts = st["bag_counts"]
    bag_sums = st["bag_sums"]
    bag_sq_sums = st["bag_sq_sums"]
    mm_ro = np.memmap(
        dat_path, dtype=np.float32, mode="r", shape=(int(offsets[-1]), 1024)
    )
    return DevBagMemmapStore(
        pids=wsi_dev_pids,
        flat_features=mm_ro,
        offsets=offsets,
        bag_sums=bag_sums,
        bag_sq_sums=bag_sq_sums,
        bag_counts=bag_counts,
        meta=meta,
    )


def ensure_wsi_dev_v2_budget_memmap(
    eval_root: Path = EVAL_ROOT,
    *,
    patch_budget: int = 1024,
    base_seed: int = 20260911,
) -> tuple[list[str], np.memmap, np.ndarray, dict[str, Any]]:
    """Build (if not cached) and open a disk-backed float32 memmap of shape
    (565, patch_budget, 1024) and bool mask (565, patch_budget) using V2's
    deterministic evaluation patch-budget sampler from ``ensure_wsi_dev_memmap``.
    """
    store = ensure_wsi_dev_memmap(eval_root)
    feat_dir, _ = _resolve_features_and_data_dirs(eval_root)
    x_path = feat_dir / f"cache_wsi_dev_v2_budget{patch_budget}_f32.dat"
    m_path = feat_dir / f"cache_wsi_dev_v2_budget{patch_budget}_mask.npy"
    meta_path = feat_dir / f"cache_wsi_dev_v2_budget{patch_budget}_meta.json"

    n_dev = len(store.pids)
    if not (x_path.exists() and m_path.exists() and meta_path.exists()):
        assert_writable_path(feat_dir)
        assert_writable_path(x_path)
        t0 = time.perf_counter()
        x_mm = np.memmap(x_path, dtype=np.float32, mode="w+", shape=(n_dev, patch_budget, 1024))
        mask = np.zeros((n_dev, patch_budget), dtype=bool)
        sampled_sizes: list[int] = []

        for i, pid in enumerate(store.pids):
            bag = store.get_bag(i)
            m_true = int(bag.shape[0])
            n_sample = min(m_true, patch_budget)
            sampled_sizes.append(n_sample)
            if m_true <= patch_budget:
                x_mm[i, :n_sample] = bag
            else:
                p_seed = int((base_seed * 1_000_003 + int(pid) * 9_176 + i) % (2**63 - 1))
                gen = torch.Generator(device="cpu")
                gen.manual_seed(p_seed)
                idx = torch.randperm(m_true, generator=gen)[:n_sample].numpy()
                x_mm[i, :n_sample] = bag[idx]
            mask[i, :n_sample] = True

        x_mm.flush()
        del x_mm
        np.save(m_path, mask)
        s_arr = np.asarray(sampled_sizes, dtype=np.int64)
        meta = {
            "n_dev_patients": n_dev,
            "patch_budget": patch_budget,
            "h5_raw_dtypes": store.meta["h5_raw_dtypes"],
            "n_dev_primary_slides_read": store.meta["n_dev_primary_slides_read"],
            "n_non_dev_primary_slides_skipped_unread": store.meta[
                "n_non_dev_primary_slides_skipped_unread"
            ],
            "true_bag_size_min": store.meta["bag_size_min"],
            "true_bag_size_p25": store.meta["bag_size_p25"],
            "true_bag_size_median": store.meta["bag_size_median"],
            "true_bag_size_mean": store.meta["bag_size_mean"],
            "true_bag_size_p75": store.meta["bag_size_p75"],
            "true_bag_size_max": store.meta["bag_size_max"],
            "n_bags_truncated_at_budget": store.meta["n_bags_gt_1024"],
            "frac_bags_truncated_at_budget": store.meta["frac_bags_gt_1024"],
            "sampled_bag_size_min": int(s_arr.min()),
            "sampled_bag_size_median": float(np.median(s_arr)),
            "sampled_bag_size_mean": round(float(s_arr.mean()), 2),
            "sampled_bag_size_max": int(s_arr.max()),
            "build_sec": round(time.perf_counter() - t0, 3),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    mask = np.load(m_path)
    x_ro = np.memmap(x_path, dtype=np.float32, mode="r", shape=(n_dev, patch_budget, 1024))
    return store.pids, x_ro, mask, meta
