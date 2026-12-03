"""Single-execution final evaluation runner implementing PROTOCOL.md verbatim.

Verifies all 16 file SHA-256 hashes and 2 git commits from PROTOCOL.md before
loading any held-out split, reports the two pre-run cohort counts, runs all
10 slide-only models + 2 shuffle checks + 6 clinical/multimodal secondary
models across all 60 draws (C in {50, 100, 200} x 20 event-stratified draws),
and computes B = 2,000 patient-level bootstrap 95% CIs over the held-out
patients, including the single primary endpoint and pre-specified decision rules.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import gc
import hashlib
import io
import json
import re
import subprocess
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.model_selection import StratifiedShuffleSplit

EVAL_ROOT = Path(__file__).resolve().parents[1]
ICMIL_SURV_ROOT = EVAL_ROOT / "icmil_surv"
for p_str in (str(EVAL_ROOT), str(ICMIL_SURV_ROOT)):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from pipeline.metrics import (
    compute_eval_horizon_and_grid,
    evaluate_survival_predictions,
    patient_bootstrap_across_draws,
    precompute_query_metric_components,
)
from pipeline.mil_cox_models import (
    fit_predict_mil_cox_draw,
    fit_predict_rsf_c16,
)

MIL_MODELS = ("abmil_cox", "transmil_cox", "dsmil_cox", "clam_cox", "nnmil_cox")
from pipeline.models import SICRunner, SurvivalPFNRunner, fit_predict_ridge_cox
from pipeline.preprocessing import (
    _safe_zscore_fit_transform,
    encode_for_linear_or_tree,
    encode_for_pfn_capped100,
    fit_transform_slide_pca,
)
from pipeline.paths_config import assert_writable_path, load_project_paths
from pipeline.split_io import load_dev_pool_manifest
from pipeline.icmil_helpers import predict_survival_icmil_ens20x20
from pipeline.slide_pca_ensemble import fit_context_slide_pca25_affine
from pipeline.icmil_helpers import compute_exact_loo_context_risks
from pipeline.dev_bag_loader import DevBagMemmapStore, ensure_wsi_dev_memmap
from icmil.survival_model import build_survival_icmil

PID_RE = re.compile(r"PrimaryTumor_HE_(\d+)")

EXPECTED_PROTOCOL_FILES: dict[str, tuple[int, str]] = {
    "icmil_surv/workdir/phase4b_checkpoints/checkpoint_step_0004000.pt": (
        100849067,
        "6b6d526b909360f0ecc46692733e500c4a77d80426d1a2d607890c7a4b6a5e90",
    ),
    "icmil_surv/icmil/survival_model.py": (
        17644,
        "26539230c2b0790c4476dd8bd8901c7bd7ddb1e9e84d43bf4fb70c24553ad2d5",
    ),
    "icmil_surv/icmil/train_surv.py": (
        38243,
        "2d02905874918afc23d585b7d31b323c36486c174e722828028bcab4efe32f56",
    ),
    "baselines/metrics.py": (
        16197,
        "6173f0ab50618a701ae36abd41a1ff663be06ea605df904eddc3d7db02e4c5d9",
    ),
    "baselines/preprocessing.py": (
        15514,
        "4350d11eba813802f0f5ac0209a2d6582e5487c4ba245227f933b3cafd4a6c15",
    ),
    "baselines/models.py": (
        13622,
        "d5f7416e7c52eab884d1fd573e077d690f8c20891c62e7b13e9429c0aec76894",
    ),
    "baselines/abmil.py": (
        13497,
        "e67913b0dae8ae20500256298f03c9db92b6a02e3d312896643c31dd44405157",
    ),
    "baselines/mil_cox_models.py": (
        29482,
        "74b5698f21a1870f4ae8cd816627ff19b06df2d9298171e678b7bc60600d7948",
    ),
    "diagnostics/run_phase4b_part1_slide_pca.py": (
        35830,
        "9972f42e2ebab79a5c876c05d20480e61f5df226121c780554eb982ade66e7a6",
    ),
    "diagnostics/run_phase4c_part_a.py": (
        22140,
        "de3744680d1110520cfff637f681e3acea89927257b17755dad60acbcedc08b2",
    ),
    "diagnostics/run_phase4c_part_b.py": (
        19921,
        "eb2b48d585f60722c72896c172cb7fddd1ea65f0fc93ca67cebd8539fd2c828b",
    ),
    "configs/paths_config.py": (
        6919,
        "47bfa209107f2926c50ec30c48cc8501b73bca43ffd26af9a59f9dacd8a8a84d",
    ),
    "data/split_io.py": (
        2986,
        "2601ff7694199140cdb95a6f079345d4aa191624f1b72e8677a66dd71e87fa61",
    ),
    "features/dev_bag_loader.py": (
        10600,
        "d2a5bf76c1eab2832ad96ef4e1744fc92416ee2261cc05212477ecefd3644a42",
    ),
    "results/f3_feature_manifest.csv": (
        15819,
        "dcf6c2fafa6c9c96960561337314b149008812b8c79b2e8ac7f5b01ea02df841",
    ),
    "results/f3_baseline_summary.json": (
        2644,
        "36f2c6b875aed07b30c599941f81519e62dfb73a8ae6475693b9f12bb0687347",
    ),
}

EXPECTED_PROTOCOL_COMMITS: dict[str, str] = {
    "icmil_orig": "0cc4c6084d27b86c29932d82c93cce6bf414dd91",
    "nnmil_orig": "e92e8a0cf72dc1beb2a5915e27ca128af45fcb40",
}

SLIDE_ONLY_MODELS = (
    "survival_icmil_step4000",
    "ridge_cox_c16",
    "abmil_cox",
    "clam_cox",
    "dsmil_cox",
    "transmil_cox",
    "nnmil_cox",
    "rsf_c16",
    "sic_c16",
    "survivalpfn_c16",
)

CLINICAL_MULTIMODAL_MODELS = (
    "sic_clin",
    "ridge_cox_clin",
    "sic_d16",
    "ridge_cox_d16",
    "sic_clin_icmil_risk",
    "ridge_cox_clin_icmil_risk",
)

ALL_MODELS = SLIDE_ONLY_MODELS + CLINICAL_MULTIMODAL_MODELS


@dataclass
class CombinedBagStore:
    """In-memory combined bag store (indices 0..564 = WSI dev, 565..end = held-out WSI query)."""

    pids: list[str]
    bags_f16: list[np.ndarray]
    bag_sums: np.ndarray
    bag_sq_sums: np.ndarray
    bag_counts: np.ndarray

    def get_bag(self, idx: int) -> np.ndarray:
        return self.bags_f16[idx].astype(np.float32, copy=False)


def verify_protocol_hashes() -> dict[str, Any]:
    results: dict[str, Any] = {"files": {}, "commits": {}}
    for rel, (exp_sz, exp_h) in EXPECTED_PROTOCOL_FILES.items():
        fp = EVAL_ROOT / rel
        raw = fp.read_bytes()
        got_h = hashlib.sha256(raw).hexdigest()
        if len(raw) != exp_sz or got_h != exp_h:
            raise AssertionError(
                f"PROTOCOL.md hash mismatch for {rel}: got ({len(raw)}, {got_h}), expected ({exp_sz}, {exp_h})"
            )
        results["files"][rel] = {"bytes": len(raw), "sha256": got_h, "verified": True}

    for repo, exp_c in EXPECTED_PROTOCOL_COMMITS.items():
        got_c = subprocess.check_output(
            ["git", "-C", str(EVAL_ROOT / repo), "rev-parse", "HEAD"], text=True
        ).strip()
        if got_c != exp_c:
            raise AssertionError(f"PROTOCOL.md commit mismatch for {repo}: got {got_c}, expected {exp_c}")
        results["commits"][repo] = {"commit": got_c, "verified": True}
    return results


def load_heldout_bags_from_zip(
    zip_path: Path,
    heldout_pids: list[str],
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Read primary-tumour UNI patch bags for the held-out WSI patients directly from zip (read-only)."""
    pid_to_pos = {pid: i for i, pid in enumerate(heldout_pids)}
    n_q = len(heldout_pids)
    chunks_by_pos: list[list[np.ndarray]] = [[] for _ in range(n_q)]
    with zipfile.ZipFile(zip_path, "r") as zf:
        prim_names = sorted(
            n for n in zf.namelist() if n.startswith("WSI_PrimaryTumor/") and n.endswith(".h5")
        )
        for zname in prim_names:
            m = PID_RE.search(Path(zname).name)
            if not m:
                continue
            pid = m.group(1)
            pos = pid_to_pos.get(pid)
            if pos is None:
                continue
            with zf.open(zname, "r") as f_in:
                buf = io.BytesIO(f_in.read())
            with h5py.File(buf, "r") as hf:
                arr = np.asarray(hf["features"][:], dtype=np.float32)
                if arr.ndim != 2 or arr.shape[1] != 1024:
                    raise ValueError(f"Unexpected bag shape {arr.shape} in {zname}")
                chunks_by_pos[pos].append(arr)

    bags_f16: list[np.ndarray] = []
    bag_sums = np.zeros((n_q, 1024), dtype=np.float64)
    bag_sq_sums = np.zeros((n_q, 1024), dtype=np.float64)
    bag_counts = np.zeros(n_q, dtype=np.int64)
    for pos, chunks in enumerate(chunks_by_pos):
        if not chunks:
            raise RuntimeError(f"Missing primary-tumour HDF5 bag for held-out patient {heldout_pids[pos]}")
        full = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
        full_f64 = full.astype(np.float64, copy=False)
        bag_sums[pos] = np.sum(full_f64, axis=0)
        bag_sq_sums[pos] = np.sum(np.square(full_f64), axis=0)
        bag_counts[pos] = int(full.shape[0])
        bags_f16.append(full.astype(np.float16, copy=True))
    return bags_f16, bag_sums, bag_sq_sums, bag_counts


def decide_uno_primary(ci_low: float) -> str:
    if ci_low > 0.0:
        return "Superior"
    if ci_low > -0.03:
        return "Non-inferior"
    return "Inconclusive"


def decide_ibs_primary(ci_high: float) -> str:
    if ci_high < 0.0:
        return "Superior"
    if ci_high < 0.01:
        return "Non-inferior"
    return "Inconclusive"


def _cache_complete(npz_path: Path, csv_path: Path) -> bool:
    return npz_path.is_file() and csv_path.is_file() and npz_path.stat().st_size > 0 and csv_path.stat().st_size > 0


def run_final_evaluation(split_path: Path, out_dir: Path) -> dict[str, Any]:
    t0_all = time.perf_counter()
    out_dir = assert_writable_path(out_dir)
    final_summary_path = out_dir / "final_summary.json"
    if final_summary_path.is_file() and final_summary_path.stat().st_size > 0:
        raise RuntimeError(
            f"Single-execution freeze violation: {final_summary_path} already exists. "
            "PROTOCOL.md forbids re-running the held-out evaluation."
        )

    print("[FinalEval] Step 1: Verifying all 16 file SHA-256 hashes & 2 git commits...", flush=True)
    hash_report = verify_protocol_hashes()
    print("[FinalEval] All 16 file hashes and 2 git commits verified byte-for-byte.", flush=True)

    paths = load_project_paths()
    res_dir = paths.results_root
    data_dir = paths.data_root
    feat_dir = paths.features_root

    cache_dir = assert_writable_path(out_dir / "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    loo_dir = assert_writable_path(cache_dir / "loo_ctx_risks")
    loo_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_str = "cuda" if device.type == "cuda" else "cpu"
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.85, device.index or 0)

    # Exact 60-feature list from f3_baseline_summary.json (verified above)
    f3_meta = json.loads((res_dir / "f3_baseline_summary.json").read_text(encoding="utf-8"))
    cat_cols: list[str] = f3_meta["kept_categorical_features"]
    num_cols: list[str] = f3_meta["kept_numeric_features"]
    assert len(cat_cols) == 16 and len(num_cols) == 44, (len(cat_cols), len(num_cols))

    base_df = pd.read_parquet(data_dir / "tables" / "hancock_baseline_table.parquet")
    base_df["patient_id"] = base_df["patient_id"].astype(str)
    base_by_pid = base_df.set_index("patient_id", drop=False)

    # Load dev WSI pool (565 patients)
    dev_manifest = load_dev_pool_manifest(eval_root=EVAL_ROOT)
    wsi_dev_pids = [str(p) for p in dev_manifest["wsi_dev_patient_ids"]]
    n_dev = len(wsi_dev_pids)
    assert n_dev == 565, f"Expected 565 WSI-dev patients, got {n_dev}"

    # Load held-out split and intersect with primary-tumour slides
    split_obj = json.loads(split_path.read_text(encoding="utf-8"))
    raw_qry_pids = [str(p) for p in split_obj["patient_ids"]]
    assert set(wsi_dev_pids).isdisjoint(set(raw_qry_pids)), "Dev/held-out overlap detected!"

    pooled_df = pd.read_parquet(feat_dir / "hancock_uni_primary_pooled.parquet")
    pooled_pids = set(pooled_df["patient_id"].astype(str))
    wsi_qry_pids = [p for p in raw_qry_pids if p in pooled_pids]
    n_qry = len(wsi_qry_pids)
    df_qry = base_by_pid.loc[wsi_qry_pids].reset_index(drop=True)
    t_qry = df_qry["os_time_days"].to_numpy(dtype=np.float64)
    e_qry = df_qry["os_event"].to_numpy(dtype=np.int64)
    n_qry_deaths = int(np.sum(e_qry))

    print(f"[FinalEval] Held-out cohort counts: n_wsi_patients={n_qry}, n_deaths={n_qry_deaths}", flush=True)

    # Build combined bag store only if at least one model cache is still pending
    any_pending = any(
        not _cache_complete(cache_dir / f"preds_{m}.npz", cache_dir / f"draw_metrics_{m}.csv")
        for m in ALL_MODELS
    ) or not (cache_dir / "shuffle_checks_survival_icmil.csv").is_file()
    comb_store: CombinedBagStore | None = None
    all_bags_f16: list[np.ndarray] | None = None
    u_all: np.ndarray | None = None
    all_pids = wsi_dev_pids + wsi_qry_pids
    if any_pending:
        t_bag0 = time.perf_counter()
        dev_store: DevBagMemmapStore = ensure_wsi_dev_memmap(EVAL_ROOT)
        assert dev_store.pids == wsi_dev_pids
        dev_bags_f16 = [np.array(dev_store.get_bag(i), dtype=np.float16, copy=True) for i in range(n_dev)]
        qry_bags_f16, qry_sums, qry_sq_sums, qry_counts = load_heldout_bags_from_zip(
            data_dir / "raw" / "WSI_UNI_encodings.zip", wsi_qry_pids
        )
        all_bags_f16 = dev_bags_f16 + qry_bags_f16
        all_sums = np.vstack([dev_store.bag_sums, qry_sums])
        all_sq_sums = np.vstack([dev_store.bag_sq_sums, qry_sq_sums])
        all_counts = np.concatenate([dev_store.bag_counts, qry_counts])
        comb_store = CombinedBagStore(
            pids=all_pids,
            bags_f16=all_bags_f16,
            bag_sums=all_sums,
            bag_sq_sums=all_sq_sums,
            bag_counts=all_counts,
        )
        u_all = all_sums / np.maximum(all_counts[:, None], 1).astype(np.float64)
        print(f"[FinalEval] Loaded {n_dev} dev + {n_qry} held-out UNI bags in {time.perf_counter() - t_bag0:.1f}s.", flush=True)
    else:
        print("[FinalEval] All 16 model caches complete; skipping UNI bag reload and proceeding to bootstrap.", flush=True)
    qry_comb_idx = np.arange(n_dev, n_dev + n_qry, dtype=np.int64)

    # Construct 60 event-stratified context draws from the 565 WSI-dev patients using exact PROTOCOL.md seeds
    e_dev_all = base_by_pid.loc[wsi_dev_pids, "os_event"].to_numpy(dtype=np.int64)
    draw_records: list[dict[str, Any]] = []
    draw_manifest_rows: list[dict[str, Any]] = []
    for cs in (50, 100, 200):
        for d_idx in range(20):
            split_seed = 20269000 + cs * 100 + d_idx
            draw_seed = 30000 + cs * 100 + d_idx
            sss = StratifiedShuffleSplit(n_splits=1, train_size=cs, random_state=split_seed)
            ctx_idx, _ = next(sss.split(np.zeros(n_dev), e_dev_all))
            ctx_idx = np.sort(ctx_idx.astype(np.int64))
            ctx_ids = [wsi_dev_pids[i] for i in ctx_idx]
            df_ctx = base_by_pid.loc[ctx_ids].reset_index(drop=True)
            t_ctx = df_ctx["os_time_days"].to_numpy(dtype=np.float64)
            e_ctx = df_ctx["os_event"].to_numpy(dtype=np.int64)
            tau, eval_grid = compute_eval_horizon_and_grid(t_ctx, e_ctx, t_qry, n_grid=50)
            draw_records.append(
                {
                    "cs": cs,
                    "draw": d_idx,
                    "split_seed": split_seed,
                    "draw_seed": draw_seed,
                    "ctx_idx": ctx_idx,
                    "qry_idx": qry_comb_idx,
                    "ctx_ids": ctx_ids,
                    "df_ctx": df_ctx,
                    "t_ctx": t_ctx,
                    "e_ctx": e_ctx,
                    "t_qry": t_qry,
                    "e_qry": e_qry,
                    "tau": tau,
                    "eval_grid": eval_grid,
                }
            )
            draw_manifest_rows.append(
                {
                    "context_size": cs,
                    "draw": d_idx,
                    "split_seed": split_seed,
                    "draw_seed": draw_seed,
                    "n_ctx": len(ctx_idx),
                    "n_ctx_events": int(np.sum(e_ctx)),
                    "tau": float(tau),
                    "grid_lo": float(eval_grid[0]),
                    "grid_hi": float(eval_grid[-1]),
                }
            )
    pd.DataFrame(draw_manifest_rows).to_csv(out_dir / "draw_manifest.csv", index=False)

    # ----------------------------------------------------------------------- #
    # 1. SurvivalICMIL (step 4,000, slide-PCA25 ens50x20) + shuffle checks + LOO context risks
    # ----------------------------------------------------------------------- #
    icmil_npz = assert_writable_path(cache_dir / "preds_survival_icmil_step4000.npz")
    icmil_csv = assert_writable_path(cache_dir / "draw_metrics_survival_icmil_step4000.csv")
    shuf_csv = assert_writable_path(cache_dir / "shuffle_checks_survival_icmil.csv")
    if not (_cache_complete(icmil_npz, icmil_csv) and shuf_csv.is_file()):
        print("[FinalEval] Step 2: Running frozen SurvivalICMIL (step 4,000, slide-PCA25 ens50x20) + shuffle checks + LOO ctx risks...", flush=True)
        ckpt_4k = ICMIL_SURV_ROOT / "workdir" / "phase4b_checkpoints" / "checkpoint_step_0004000.pt"
        st4 = torch.load(ckpt_4k, map_location=device, weights_only=True)
        model_4k = build_survival_icmil(st4["arch"]).to(device)
        model_4k.load_state_dict(st4["model_state_dict"], strict=True)
        model_4k.eval()

        # Fit context-only slide-PCA25 affine transforms for all 60 draws
        n_draws = len(draw_records)
        A_all = np.zeros((n_draws, 1024, 25), dtype=np.float64)
        b_all = np.zeros((n_draws, 25), dtype=np.float64)
        for d_i, rec in enumerate(draw_records):
            aff = fit_context_slide_pca25_affine(u_all[rec["ctx_idx"]], pca_dim=25, seed=rec["draw_seed"])
            A_all[d_i] = aff["A_z"]
            b_all[d_i] = aff["b_z"]

        # Project all 565+n_qry patients once on GPU & build per-draw (50, N_ctx, 20, 25) and (50, N_qry, 20, 25)
        n_tot = len(all_pids)
        A_cat_gpu = torch.from_numpy(A_all.transpose(1, 0, 2).reshape(1024, n_draws * 25).astype(np.float32)).to(device)
        b_cat_gpu = torch.from_numpy(b_all.reshape(1, n_draws * 25).astype(np.float32)).to(device)

        # Store per-draw projected subsets in memmap files under cache_dir/ens50_proj
        ens_dir = assert_writable_path(cache_dir / "ens50_proj")
        ens_dir.mkdir(parents=True, exist_ok=True)
        ens_ctx_paths: list[Path] = []
        ens_qry_paths: list[Path] = []
        ctx_pos_maps: list[dict[int, int]] = []
        need_proj = False
        for d_i, rec in enumerate(draw_records):
            cs, d_idx = rec["cs"], rec["draw"]
            cp = ens_dir / f"ctx_cs{cs}_d{d_idx:02d}.dat"
            qp = ens_dir / f"qry_cs{cs}_d{d_idx:02d}.dat"
            ens_ctx_paths.append(cp)
            ens_qry_paths.append(qp)
            ctx_pos_maps.append({int(g_idx): local_i for local_i, g_idx in enumerate(rec["ctx_idx"])})
            if not (cp.is_file() and cp.stat().st_size == 50 * cs * 20 * 25 * 4):
                need_proj = True
            if not (qp.is_file() and qp.stat().st_size == 50 * n_qry * 20 * 25 * 4):
                need_proj = True

        if need_proj:
            mm_ctx_list: list[np.memmap] = []
            mm_qry_list: list[np.memmap] = []
            for d_i, rec in enumerate(draw_records):
                cs = rec["cs"]
                mm_ctx_list.append(np.memmap(ens_ctx_paths[d_i], dtype=np.float32, mode="w+", shape=(50, cs, 20, 25)))
                mm_qry_list.append(np.memmap(ens_qry_paths[d_i], dtype=np.float32, mode="w+", shape=(50, n_qry, 20, 25)))

            t_proj0 = time.perf_counter()
            for p_idx in range(n_tot):
                bag_np = comb_store.get_bag(p_idx)
                bag_t = torch.from_numpy(bag_np).to(device=device, dtype=torch.float32)
                proj_all_np = (bag_t @ A_cat_gpu + b_cat_gpu).reshape(bag_np.shape[0], n_draws, 25).cpu().numpy()
                del bag_t
                m_i = bag_np.shape[0]
                pid_int = int(all_pids[p_idx])
                is_qry = p_idx >= n_dev
                qry_local = p_idx - n_dev

                for d_i, rec in enumerate(draw_records):
                    if not is_qry:
                        c_local = ctx_pos_maps[d_i].get(p_idx)
                        if c_local is None:
                            continue
                    cs, d_idx = rec["cs"], rec["draw"]
                    base_seed = 20268000 + cs * 100 + d_idx
                    p_seed = base_seed * 10_007 + pid_int * 31 + p_idx
                    rng_sub = np.random.default_rng(p_seed)
                    idx_mat = np.empty((50, 20), dtype=np.int64)
                    for s_idx in range(50):
                        idx_mat[s_idx] = rng_sub.choice(m_i, size=20, replace=(m_i < 20))
                    sub_proj = proj_all_np[idx_mat, d_i, :]
                    if is_qry:
                        mm_qry_list[d_i][:, qry_local, :, :] = sub_proj
                    else:
                        mm_ctx_list[d_i][:, c_local, :, :] = sub_proj

            for mm in mm_ctx_list + mm_qry_list:
                mm.flush()
                if getattr(mm, "_mmap", None) is not None:
                    mm._mmap.close()
            del mm_ctx_list, mm_qry_list
            print(f"[FinalEval] Projected ens50x20 subsets for all 60 draws in {time.perf_counter() - t_proj0:.1f}s.", flush=True)
        else:
            print("[FinalEval] Reusing existing ens50x20 projected subsets.", flush=True)
        del A_cat_gpu, b_cat_gpu

        npz_ic: dict[str, np.ndarray] = {}
        rows_ic: list[dict[str, Any]] = []
        rows_shuf: list[dict[str, Any]] = []

        for d_i, rec in enumerate(draw_records):
            cs, d_idx = rec["cs"], rec["draw"]
            mm_c = np.memmap(ens_ctx_paths[d_i], dtype=np.float32, mode="r", shape=(50, cs, 20, 25))
            ens_ctx = np.array(mm_c, copy=True)
            mm_c._mmap.close()
            del mm_c
            mm_q = np.memmap(ens_qry_paths[d_i], dtype=np.float32, mode="r", shape=(50, n_qry, 20, 25))
            ens_qry = np.array(mm_q, copy=True)
            mm_q._mmap.close()
            del mm_q

            # Normal prediction
            t0 = time.perf_counter()
            r_norm, s_norm = predict_survival_icmil_ens20x20(
                model_4k, ens_ctx, rec["t_ctx"], rec["e_ctx"], ens_qry, rec["eval_grid"], device, subset_batch=10
            )
            dt_inf = float(time.perf_counter() - t0)
            met_norm = evaluate_survival_predictions(
                rec["t_ctx"], rec["e_ctx"], rec["t_qry"], rec["e_qry"], r_norm, s_norm, rec["tau"], rec["eval_grid"]
            )
            npz_ic[f"risk_cs{cs}_d{d_idx}"] = r_norm
            npz_ic[f"surv_cs{cs}_d{d_idx}"] = s_norm
            rows_ic.append(
                {
                    "model_key": "survival_icmil_step4000",
                    "input": "uni_slide_pca25_ens50x20",
                    "context_size": cs,
                    "draw": d_idx,
                    "uno_c_index": met_norm["uno_c_index"],
                    "ibs": met_norm["ibs"],
                    "train_time_sec": 0.0,
                    "infer_time_sec": round(dt_inf, 4),
                    "hyperparams": "frozen_step4000_ens50x20",
                }
            )

            # Shuffle check 1: context label shuffle
            rng_cl = np.random.default_rng(850_000 + cs * 100 + d_idx)
            perm_c = rng_cl.permutation(cs)
            r_cl, s_cl = predict_survival_icmil_ens20x20(
                model_4k,
                ens_ctx,
                rec["t_ctx"][perm_c],
                rec["e_ctx"][perm_c],
                ens_qry,
                rec["eval_grid"],
                device,
                subset_batch=10,
            )
            met_cl = evaluate_survival_predictions(
                rec["t_ctx"], rec["e_ctx"], rec["t_qry"], rec["e_qry"], r_cl, s_cl, rec["tau"], rec["eval_grid"]
            )
            rho_cl = float(stats.spearmanr(r_norm, r_cl).statistic)

            # Shuffle check 2: query bag shuffle
            rng_qb = np.random.default_rng(750_000 + cs * 100 + d_idx)
            perm_q = rng_qb.permutation(n_qry)
            r_qb, s_qb = predict_survival_icmil_ens20x20(
                model_4k,
                ens_ctx,
                rec["t_ctx"],
                rec["e_ctx"],
                ens_qry[:, perm_q],
                rec["eval_grid"],
                device,
                subset_batch=10,
            )
            met_qb = evaluate_survival_predictions(
                rec["t_ctx"], rec["e_ctx"], rec["t_qry"], rec["e_qry"], r_qb, s_qb, rec["tau"], rec["eval_grid"]
            )
            rows_shuf.append(
                {
                    "context_size": cs,
                    "draw": d_idx,
                    "uno_normal": met_norm["uno_c_index"],
                    "uno_ctx_label_shuffle": met_cl["uno_c_index"],
                    "uno_query_bag_shuffle": met_qb["uno_c_index"],
                    "ibs_normal": met_norm["ibs"],
                    "ibs_ctx_label_shuffle": met_cl["ibs"],
                    "ibs_query_bag_shuffle": met_qb["ibs"],
                    "spearman_normal_vs_ctx_shuffle": rho_cl,
                }
            )

            # Exact LOO context slide risks for secondary clinical + slide-risk analysis
            loo_p = loo_dir / f"loo_cs{cs}_d{d_idx:02d}.npy"
            if not loo_p.is_file():
                loo_r = compute_exact_loo_context_risks(model_4k, ens_ctx, rec["t_ctx"], rec["e_ctx"], device)
                np.save(loo_p, loo_r)

            if (d_i + 1) % 20 == 0:
                print(f"  [SurvivalICMIL + shuffles + LOO] {d_i + 1}/60 draws done", flush=True)

        np.savez_compressed(icmil_npz, **npz_ic)
        pd.DataFrame(rows_ic).to_csv(icmil_csv, index=False)
        pd.DataFrame(rows_shuf).to_csv(shuf_csv, index=False)

        del model_4k
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Best-effort cleanup of temporary ens50 memmaps
        for p in ens_ctx_paths + ens_qry_paths:
            try:
                if p.is_file():
                    p.unlink()
            except OSError:
                pass
        try:
            ens_dir.rmdir()
        except OSError:
            pass

    # ----------------------------------------------------------------------- #
    # 2. Tabular slide-only baselines on c_16: ridge_cox_c16, rsf_c16, sic_c16, survivalpfn_c16
    # ----------------------------------------------------------------------- #
    # 2a. ridge_cox_c16
    rc16_npz = assert_writable_path(cache_dir / "preds_ridge_cox_c16.npz")
    rc16_csv = assert_writable_path(cache_dir / "draw_metrics_ridge_cox_c16.csv")
    if not _cache_complete(rc16_npz, rc16_csv):
        print("[FinalEval] Step 3a: Running ridge_cox_c16 across 60 draws...", flush=True)
        npz_d: dict[str, np.ndarray] = {}
        rows: list[dict[str, Any]] = []
        for rec in draw_records:
            cs, d_idx = rec["cs"], rec["draw"]
            Zc, Zq, _ = fit_transform_slide_pca(u_all[rec["ctx_idx"]], u_all[rec["qry_idx"]], pca_dim=16, seed=rec["draw_seed"])
            t0 = time.perf_counter()
            pred = fit_predict_ridge_cox(Zc, rec["t_ctx"], rec["e_ctx"], Zq, rec["eval_grid"], seed=rec["draw_seed"])
            dt = float(time.perf_counter() - t0)
            met = evaluate_survival_predictions(
                rec["t_ctx"], rec["e_ctx"], rec["t_qry"], rec["e_qry"], pred.risk_scores, pred.surv_probs, rec["tau"], rec["eval_grid"]
            )
            npz_d[f"risk_cs{cs}_d{d_idx}"] = pred.risk_scores
            npz_d[f"surv_cs{cs}_d{d_idx}"] = pred.surv_probs
            rows.append(
                {
                    "model_key": "ridge_cox_c16",
                    "input": "c_16",
                    "context_size": cs,
                    "draw": d_idx,
                    "uno_c_index": met["uno_c_index"],
                    "ibs": met["ibs"],
                    "train_time_sec": round(dt, 4),
                    "infer_time_sec": 0.0,
                    "hyperparams": json.dumps({"alpha": pred.extra_info.get("selected_alpha")}),
                }
            )
        np.savez_compressed(rc16_npz, **npz_d)
        pd.DataFrame(rows).to_csv(rc16_csv, index=False)

    # 2b. rsf_c16
    rsf_npz = assert_writable_path(cache_dir / "preds_rsf_c16.npz")
    rsf_csv = assert_writable_path(cache_dir / "draw_metrics_rsf_c16.csv")
    if not _cache_complete(rsf_npz, rsf_csv):
        print("[FinalEval] Step 3b: Running rsf_c16 across 60 draws...", flush=True)
        npz_d = {}
        rows = []
        for i_d, rec in enumerate(draw_records):
            cs, d_idx = rec["cs"], rec["draw"]
            Zc, Zq, _ = fit_transform_slide_pca(u_all[rec["ctx_idx"]], u_all[rec["qry_idx"]], pca_dim=16, seed=rec["draw_seed"])
            pred = fit_predict_rsf_c16(Zc, rec["t_ctx"], rec["e_ctx"], Zq, rec["eval_grid"], seed=rec["draw_seed"], n_jobs=4)
            met = evaluate_survival_predictions(
                rec["t_ctx"], rec["e_ctx"], rec["t_qry"], rec["e_qry"], pred.risk_scores, pred.surv_probs, rec["tau"], rec["eval_grid"]
            )
            npz_d[f"risk_cs{cs}_d{d_idx}"] = pred.risk_scores
            npz_d[f"surv_cs{cs}_d{d_idx}"] = pred.surv_probs
            rows.append(
                {
                    "model_key": "rsf_c16",
                    "input": "c_16",
                    "context_size": cs,
                    "draw": d_idx,
                    "uno_c_index": met["uno_c_index"],
                    "ibs": met["ibs"],
                    "train_time_sec": round(float(pred.extra_info.get("train_time_sec", 0.0)), 4),
                    "infer_time_sec": round(float(pred.extra_info.get("infer_time_sec", 0.0)), 4),
                    "hyperparams": json.dumps(
                        {
                            "min_samples_leaf": pred.extra_info["selected_min_samples_leaf"],
                            "max_features": pred.extra_info["selected_max_features"],
                        }
                    ),
                }
            )
            if (i_d + 1) % 20 == 0:
                print(f"  [rsf_c16] {i_d + 1}/60 draws done", flush=True)
        np.savez_compressed(rsf_npz, **npz_d)
        pd.DataFrame(rows).to_csv(rsf_csv, index=False)

    # 2c. sic_c16 + secondary SIC clinical/multimodal models (load SIC once on GPU)
    sic_needed = [
        m
        for m in ("sic_c16", "sic_clin", "sic_d16", "sic_clin_icmil_risk")
        if not _cache_complete(cache_dir / f"preds_{m}.npz", cache_dir / f"draw_metrics_{m}.csv")
    ]
    if sic_needed:
        print(f"[FinalEval] Step 3c: Running SIC models {sic_needed} across 60 draws...", flush=True)
        sic_runner = SICRunner(survival_head="SuMoPP", device=device_str)
        icmil_preds = np.load(icmil_npz)
        per_model_npz: dict[str, dict[str, np.ndarray]] = {m: {} for m in sic_needed}
        per_model_rows: dict[str, list[dict[str, Any]]] = {m: [] for m in sic_needed}
        for i_d, rec in enumerate(draw_records):
            cs, d_idx = rec["cs"], rec["draw"]
            seed = rec["draw_seed"]
            U_ctx = u_all[rec["ctx_idx"]]
            U_qry = u_all[rec["qry_idx"]]

            inputs_map: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
            if "sic_c16" in sic_needed:
                Zc, Zq, _ = fit_transform_slide_pca(U_ctx, U_qry, pca_dim=16, seed=seed)
                inputs_map["sic_c16"] = ("c_16", Zc, Zq)
            if any(m in sic_needed for m in ("sic_clin", "sic_clin_icmil_risk")):
                enc_a = encode_for_pfn_capped100(rec["df_ctx"], df_qry, cat_cols, num_cols, input_variant="a", seed=seed)
                if "sic_clin" in sic_needed:
                    inputs_map["sic_clin"] = ("a", enc_a.X_ctx, enc_a.X_qry)
                if "sic_clin_icmil_risk" in sic_needed:
                    r_ctx_loo = np.load(loo_dir / f"loo_cs{cs}_d{d_idx:02d}.npy").astype(np.float64)
                    r_qry_ic = np.asarray(icmil_preds[f"risk_cs{cs}_d{d_idx}"], dtype=np.float64)
                    zc_r, zq_r = _safe_zscore_fit_transform(r_ctx_loo[:, None], r_qry_ic[:, None])
                    inputs_map["sic_clin_icmil_risk"] = (
                        "a_plus_icmil_risk",
                        np.hstack([enc_a.X_ctx, zc_r]),
                        np.hstack([enc_a.X_qry, zq_r]),
                    )
            if "sic_d16" in sic_needed:
                enc_d16 = encode_for_pfn_capped100(
                    rec["df_ctx"], df_qry, cat_cols, num_cols, input_variant="d_16", U_ctx=U_ctx, U_qry=U_qry, pca_dim=16, seed=seed
                )
                inputs_map["sic_d16"] = ("d_16", enc_d16.X_ctx, enc_d16.X_qry)

            for m_key in sic_needed:
                inp_name, Xc, Xq = inputs_map[m_key]
                t0 = time.perf_counter()
                pred = sic_runner.fit_predict(Xc, rec["t_ctx"], rec["e_ctx"], Xq, rec["eval_grid"])
                dt = float(time.perf_counter() - t0)
                met = evaluate_survival_predictions(
                    rec["t_ctx"], rec["e_ctx"], rec["t_qry"], rec["e_qry"], pred.risk_scores, pred.surv_probs, rec["tau"], rec["eval_grid"]
                )
                per_model_npz[m_key][f"risk_cs{cs}_d{d_idx}"] = pred.risk_scores
                per_model_npz[m_key][f"surv_cs{cs}_d{d_idx}"] = pred.surv_probs
                per_model_rows[m_key].append(
                    {
                        "model_key": m_key,
                        "input": inp_name,
                        "context_size": cs,
                        "draw": d_idx,
                        "uno_c_index": met["uno_c_index"],
                        "ibs": met["ibs"],
                        "train_time_sec": 0.0,
                        "infer_time_sec": round(dt, 4),
                        "hyperparams": "frozen_yayapa_sic_SuMoPP",
                    }
                )
            if (i_d + 1) % 20 == 0:
                print(f"  [SIC] {i_d + 1}/60 draws done", flush=True)

        for m_key in sic_needed:
            np.savez_compressed(cache_dir / f"preds_{m_key}.npz", **per_model_npz[m_key])
            pd.DataFrame(per_model_rows[m_key]).to_csv(cache_dir / f"draw_metrics_{m_key}.csv", index=False)
        del sic_runner
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 2d. survivalpfn_c16
    spfn_npz = assert_writable_path(cache_dir / "preds_survivalpfn_c16.npz")
    spfn_csv = assert_writable_path(cache_dir / "draw_metrics_survivalpfn_c16.csv")
    if not _cache_complete(spfn_npz, spfn_csv):
        print("[FinalEval] Step 3d: Running survivalpfn_c16 across 60 draws...", flush=True)
        spfn_runner = SurvivalPFNRunner(device=device_str)
        npz_d = {}
        rows = []
        for i_d, rec in enumerate(draw_records):
            cs, d_idx = rec["cs"], rec["draw"]
            Zc, Zq, _ = fit_transform_slide_pca(u_all[rec["ctx_idx"]], u_all[rec["qry_idx"]], pca_dim=16, seed=rec["draw_seed"])
            t0 = time.perf_counter()
            pred = spfn_runner.fit_predict(Zc, rec["t_ctx"], rec["e_ctx"], Zq, rec["eval_grid"])
            dt = float(time.perf_counter() - t0)
            met = evaluate_survival_predictions(
                rec["t_ctx"], rec["e_ctx"], rec["t_qry"], rec["e_qry"], pred.risk_scores, pred.surv_probs, rec["tau"], rec["eval_grid"]
            )
            npz_d[f"risk_cs{cs}_d{d_idx}"] = pred.risk_scores
            npz_d[f"surv_cs{cs}_d{d_idx}"] = pred.surv_probs
            rows.append(
                {
                    "model_key": "survivalpfn_c16",
                    "input": "c_16",
                    "context_size": cs,
                    "draw": d_idx,
                    "uno_c_index": met["uno_c_index"],
                    "ibs": met["ibs"],
                    "train_time_sec": 0.0,
                    "infer_time_sec": round(dt, 4),
                    "hyperparams": "frozen_survivalpfn_v0.1",
                }
            )
            if (i_d + 1) % 20 == 0:
                print(f"  [survivalpfn_c16] {i_d + 1}/60 draws done", flush=True)
        np.savez_compressed(spfn_npz, **npz_d)
        pd.DataFrame(rows).to_csv(spfn_csv, index=False)
        del spfn_runner
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 2e. Secondary Ridge Cox clinical / multimodal models (ridge_cox_clin, ridge_cox_d16, ridge_cox_clin_icmil_risk)
    cox_sec_needed = [
        m
        for m in ("ridge_cox_clin", "ridge_cox_d16", "ridge_cox_clin_icmil_risk")
        if not _cache_complete(cache_dir / f"preds_{m}.npz", cache_dir / f"draw_metrics_{m}.csv")
    ]
    if cox_sec_needed:
        print(f"[FinalEval] Step 3e: Running Ridge Cox secondary models {cox_sec_needed} across 60 draws...", flush=True)
        icmil_preds = np.load(icmil_npz)
        per_model_npz = {m: {} for m in cox_sec_needed}
        per_model_rows = {m: [] for m in cox_sec_needed}
        for rec in draw_records:
            cs, d_idx = rec["cs"], rec["draw"]
            seed = rec["draw_seed"]
            U_ctx = u_all[rec["ctx_idx"]]
            U_qry = u_all[rec["qry_idx"]]

            inputs_map = {}
            if any(m in cox_sec_needed for m in ("ridge_cox_clin", "ridge_cox_clin_icmil_risk")):
                enc_a = encode_for_linear_or_tree(
                    rec["df_ctx"], df_qry, cat_cols, num_cols, input_variant="a", standardize=True, seed=seed
                )
                if "ridge_cox_clin" in cox_sec_needed:
                    inputs_map["ridge_cox_clin"] = ("a", enc_a.X_ctx, enc_a.X_qry)
                if "ridge_cox_clin_icmil_risk" in cox_sec_needed:
                    r_ctx_loo = np.load(loo_dir / f"loo_cs{cs}_d{d_idx:02d}.npy").astype(np.float64)
                    r_qry_ic = np.asarray(icmil_preds[f"risk_cs{cs}_d{d_idx}"], dtype=np.float64)
                    zc_r, zq_r = _safe_zscore_fit_transform(r_ctx_loo[:, None], r_qry_ic[:, None])
                    inputs_map["ridge_cox_clin_icmil_risk"] = (
                        "a_plus_icmil_risk",
                        np.hstack([enc_a.X_ctx, zc_r]),
                        np.hstack([enc_a.X_qry, zq_r]),
                    )
            if "ridge_cox_d16" in cox_sec_needed:
                enc_d16 = encode_for_linear_or_tree(
                    rec["df_ctx"],
                    df_qry,
                    cat_cols,
                    num_cols,
                    input_variant="d_16",
                    U_ctx=U_ctx,
                    U_qry=U_qry,
                    pca_dim=16,
                    standardize=True,
                    seed=seed,
                )
                inputs_map["ridge_cox_d16"] = ("d_16", enc_d16.X_ctx, enc_d16.X_qry)

            for m_key in cox_sec_needed:
                inp_name, Xc, Xq = inputs_map[m_key]
                t0 = time.perf_counter()
                pred = fit_predict_ridge_cox(Xc, rec["t_ctx"], rec["e_ctx"], Xq, rec["eval_grid"], seed=seed)
                dt = float(time.perf_counter() - t0)
                met = evaluate_survival_predictions(
                    rec["t_ctx"], rec["e_ctx"], rec["t_qry"], rec["e_qry"], pred.risk_scores, pred.surv_probs, rec["tau"], rec["eval_grid"]
                )
                per_model_npz[m_key][f"risk_cs{cs}_d{d_idx}"] = pred.risk_scores
                per_model_npz[m_key][f"surv_cs{cs}_d{d_idx}"] = pred.surv_probs
                per_model_rows[m_key].append(
                    {
                        "model_key": m_key,
                        "input": inp_name,
                        "context_size": cs,
                        "draw": d_idx,
                        "uno_c_index": met["uno_c_index"],
                        "ibs": met["ibs"],
                        "train_time_sec": round(dt, 4),
                        "infer_time_sec": 0.0,
                        "hyperparams": json.dumps({"alpha": pred.extra_info.get("selected_alpha")}),
                    }
                )
        for m_key in cox_sec_needed:
            np.savez_compressed(cache_dir / f"preds_{m_key}.npz", **per_model_npz[m_key])
            pd.DataFrame(per_model_rows[m_key]).to_csv(cache_dir / f"draw_metrics_{m_key}.csv", index=False)

    # ----------------------------------------------------------------------- #
    # 3. Five supervised MIL + Cox models on full 1024-d UNI patch bags
    # ----------------------------------------------------------------------- #
    for m_name in MIL_MODELS:
        m_npz = assert_writable_path(cache_dir / f"preds_{m_name}.npz")
        m_csv = assert_writable_path(cache_dir / f"draw_metrics_{m_name}.csv")
        if _cache_complete(m_npz, m_csv):
            continue
        t_m0 = time.perf_counter()
        print(f"[FinalEval] Step 4: Training {m_name} across 60 draws...", flush=True)
        npz_d = {}
        rows = []
        for i_d, rec in enumerate(draw_records):
            cs, d_idx = rec["cs"], rec["draw"]
            pred = fit_predict_mil_cox_draw(
                m_name,
                comb_store,
                rec["ctx_idx"],
                rec["t_ctx"],
                rec["e_ctx"],
                rec["qry_idx"],
                rec["eval_grid"],
                weight_decays=(1e-2, 1e-1),
                checkpoint_epochs=(5, 10, 15, 20, 25, 30),
                inner_folds=3,
                train_patch_cap=256,
                lr=5e-4,
                seed=rec["draw_seed"],
                device=device,
                ram_bags_f16=all_bags_f16,
            )
            met = evaluate_survival_predictions(
                rec["t_ctx"], rec["e_ctx"], rec["t_qry"], rec["e_qry"], pred.risk_scores, pred.surv_probs, rec["tau"], rec["eval_grid"]
            )
            npz_d[f"risk_cs{cs}_d{d_idx}"] = pred.risk_scores
            npz_d[f"surv_cs{cs}_d{d_idx}"] = pred.surv_probs
            rows.append(
                {
                    "model_key": m_name,
                    "input": "uni_patch_bags",
                    "context_size": cs,
                    "draw": d_idx,
                    "uno_c_index": met["uno_c_index"],
                    "ibs": met["ibs"],
                    "train_time_sec": round(float(pred.extra_info.get("train_time_sec", 0.0)), 4),
                    "infer_time_sec": round(float(pred.extra_info.get("infer_time_sec", 0.0)), 4),
                    "hyperparams": json.dumps(
                        {
                            "weight_decay": pred.extra_info["selected_weight_decay"],
                            "epoch": pred.extra_info["selected_epoch"],
                        }
                    ),
                }
            )
            if (i_d + 1) % 20 == 0:
                print(
                    f"  [{m_name}] {i_d + 1}/60 draws done ({time.perf_counter() - t_m0:.1f}s elapsed)",
                    flush=True,
                )
        np.savez_compressed(m_npz, **npz_d)
        pd.DataFrame(rows).to_csv(m_csv, index=False)

    # ----------------------------------------------------------------------- #
    # 4. Aggregate draw metrics & compute B = 2,000 patient-level bootstrap CIs
    #    resampling the n_qry held-out patients
    # ----------------------------------------------------------------------- #
    print("[FinalEval] Step 5: Computing B = 2,000 patient-level bootstrap CIs over held-out patients...", flush=True)
    all_draw_dfs = [pd.read_csv(cache_dir / f"draw_metrics_{m}.csv") for m in ALL_MODELS]
    combined_df = pd.concat(all_draw_dfs, ignore_index=True)
    combined_df.to_csv(out_dir / "final_draw_metrics.csv", index=False)

    shuf_df = pd.read_csv(shuf_csv)
    shuf_df.to_csv(out_dir / "final_shuffle_checks.csv", index=False)

    # Precompute exact query-patient components for every model and every draw
    comps_by_cs: dict[str, dict[int, list[dict[str, Any]]]] = {
        m: {50: [], 100: [], 200: []} for m in ALL_MODELS + ("chance",)
    }
    qry_pool_idx_by_cs: dict[int, list[np.ndarray]] = {50: [], 100: [], 200: []}
    fixed_qry_local = np.arange(n_qry, dtype=np.int64)

    loaded_preds = {m: np.load(cache_dir / f"preds_{m}.npz") for m in ALL_MODELS}
    for rec in draw_records:
        cs, d_idx = rec["cs"], rec["draw"]
        qry_pool_idx_by_cs[cs].append(fixed_qry_local)
        comps_by_cs["chance"][cs].append(
            precompute_query_metric_components(
                rec["t_ctx"],
                rec["e_ctx"],
                rec["t_qry"],
                rec["e_qry"],
                np.zeros(n_qry, dtype=np.float64),
                np.full((n_qry, len(rec["eval_grid"])), 0.5, dtype=np.float64),
                rec["tau"],
                rec["eval_grid"],
                verify=False,
            )
        )
        for m in ALL_MODELS:
            r_p = np.asarray(loaded_preds[m][f"risk_cs{cs}_d{d_idx}"], dtype=np.float64)
            s_p = np.asarray(loaded_preds[m][f"surv_cs{cs}_d{d_idx}"], dtype=np.float64)
            comps_by_cs[m][cs].append(
                precompute_query_metric_components(
                    rec["t_ctx"],
                    rec["e_ctx"],
                    rec["t_qry"],
                    rec["e_qry"],
                    r_p,
                    s_p,
                    rec["tau"],
                    rec["eval_grid"],
                    verify=(d_idx == 0),
                )
            )

    all_60_qry_idx = qry_pool_idx_by_cs[50] + qry_pool_idx_by_cs[100] + qry_pool_idx_by_cs[200]

    def _concat60(model_key: str) -> list[dict[str, Any]]:
        return comps_by_cs[model_key][50] + comps_by_cs[model_key][100] + comps_by_cs[model_key][200]

    def _single_model_patient_bootstrap(
        draw_qry_indices: list[np.ndarray],
        comps: list[dict[str, Any]],
        n_pool: int,
        n_boot: int,
        seed: int,
    ) -> dict[str, float]:
        rng = np.random.default_rng(seed)
        probs = np.full(n_pool, 1.0 / float(n_pool), dtype=np.float64)
        pool_mult = rng.multinomial(n_pool, probs, size=n_boot).astype(np.float64)
        n_d = len(comps)
        b_uno = np.zeros(n_boot, dtype=np.float64)
        b_ibs = np.zeros(n_boot, dtype=np.float64)
        for d in range(n_d):
            w_q = pool_mult[:, draw_qry_indices[d]]
            w_sum = np.maximum(np.sum(w_q, axis=1), 1.0)
            c = comps[d]
            w_ev = w_q[:, c["ev_idx"]]
            num = np.sum((w_ev @ c["C_pair"]) * w_q, axis=1)
            den = np.maximum(np.sum((w_ev @ c["W_pair"]) * w_q, axis=1), 1e-12)
            b_uno += (num / den) / float(n_d)
            b_ibs += ((w_q @ c["ibs_per_patient"]) / w_sum) / float(n_d)
        u_lo, u_hi = np.percentile(b_uno, [2.5, 97.5])
        i_lo, i_hi = np.percentile(b_ibs, [2.5, 97.5])
        return {
            "uno_c_mean": float(np.mean([c["uno_c_index"] for c in comps])),
            "uno_c_ci95_low": float(u_lo),
            "uno_c_ci95_high": float(u_hi),
            "ibs_mean": float(np.mean([c["ibs"] for c in comps])),
            "ibs_ci95_low": float(i_lo),
            "ibs_ci95_high": float(i_hi),
        }

    # Single-model summaries (per C and averaged across C in {50, 100, 200})
    per_model_summary: dict[str, Any] = {}
    for m_idx, m in enumerate(ALL_MODELS):
        sub_m = combined_df[combined_df["model_key"] == m]
        by_cs: dict[str, Any] = {}
        for cs in (50, 100, 200):
            b_self = _single_model_patient_bootstrap(
                qry_pool_idx_by_cs[cs],
                comps_by_cs[m][cs],
                n_pool=n_qry,
                n_boot=2000,
                seed=2_000_000 + m_idx * 1000 + cs,
            )
            sub_cs = sub_m[sub_m["context_size"] == cs]
            by_cs[str(cs)] = {
                "uno_c_mean": round(b_self["uno_c_mean"], 6),
                "uno_c_ci95_low": round(b_self["uno_c_ci95_low"], 6),
                "uno_c_ci95_high": round(b_self["uno_c_ci95_high"], 6),
                "ibs_mean": round(b_self["ibs_mean"], 6),
                "ibs_ci95_low": round(b_self["ibs_ci95_low"], 6),
                "ibs_ci95_high": round(b_self["ibs_ci95_high"], 6),
                "train_time_sec_mean": round(float(sub_cs["train_time_sec"].mean()), 4),
                "infer_time_sec_mean": round(float(sub_cs["infer_time_sec"].mean()), 4),
            }
        b_avg = _single_model_patient_bootstrap(
            all_60_qry_idx,
            _concat60(m),
            n_pool=n_qry,
            n_boot=2000,
            seed=2_000_000 + m_idx * 1000,
        )
        per_model_summary[m] = {
            "by_context_size": by_cs,
            "avg_over_50_100_200": {
                "uno_c_mean": round(b_avg["uno_c_mean"], 6),
                "uno_c_ci95_low": round(b_avg["uno_c_ci95_low"], 6),
                "uno_c_ci95_high": round(b_avg["uno_c_ci95_high"], 6),
                "ibs_mean": round(b_avg["ibs_mean"], 6),
                "ibs_ci95_low": round(b_avg["ibs_ci95_low"], 6),
                "ibs_ci95_high": round(b_avg["ibs_ci95_high"], 6),
                "train_time_sec_mean": round(float(sub_m["train_time_sec"].mean()), 4),
                "infer_time_sec_mean": round(float(sub_m["infer_time_sec"].mean()), 4),
            },
        }

    # Paired comparisons (pair_idx=0 is the SINGLE PRIMARY ENDPOINT: survival_icmil_step4000 - ridge_cox_c16)
    paired_specs = [
        ("survival_icmil_minus_ridge_cox_c16", "survival_icmil_step4000", "ridge_cox_c16"),
        ("survival_icmil_minus_abmil_cox", "survival_icmil_step4000", "abmil_cox"),
        ("survival_icmil_minus_clam_cox", "survival_icmil_step4000", "clam_cox"),
        ("survival_icmil_minus_dsmil_cox", "survival_icmil_step4000", "dsmil_cox"),
        ("survival_icmil_minus_transmil_cox", "survival_icmil_step4000", "transmil_cox"),
        ("survival_icmil_minus_nnmil_cox", "survival_icmil_step4000", "nnmil_cox"),
        ("survival_icmil_minus_rsf_c16", "survival_icmil_step4000", "rsf_c16"),
        ("survival_icmil_minus_sic_c16", "survival_icmil_step4000", "sic_c16"),
        ("survival_icmil_minus_survivalpfn_c16", "survival_icmil_step4000", "survivalpfn_c16"),
        ("sic_clin_minus_ridge_cox_clin", "sic_clin", "ridge_cox_clin"),
        ("sic_d16_minus_sic_clin", "sic_d16", "sic_clin"),
        ("sic_clin_icmil_risk_minus_sic_clin", "sic_clin_icmil_risk", "sic_clin"),
        ("sic_d16_minus_sic_clin_icmil_risk", "sic_d16", "sic_clin_icmil_risk"),
        ("ridge_cox_d16_minus_ridge_cox_clin", "ridge_cox_d16", "ridge_cox_clin"),
        ("ridge_cox_clin_icmil_risk_minus_ridge_cox_clin", "ridge_cox_clin_icmil_risk", "ridge_cox_clin"),
        ("ridge_cox_d16_minus_ridge_cox_clin_icmil_risk", "ridge_cox_d16", "ridge_cox_clin_icmil_risk"),
    ]

    paired_summary: dict[str, Any] = {}
    for p_idx, (p_name, lhs, rhs) in enumerate(paired_specs):
        by_cs_p: dict[str, Any] = {}
        for cs in (50, 100, 200):
            bp = patient_bootstrap_across_draws(
                qry_pool_idx_by_cs[cs],
                comps_by_cs[lhs][cs],
                comps_by_cs[rhs][cs],
                n_pool_patients=n_qry,
                n_boot=2000,
                seed=2_100_000 + p_idx * 1000 + cs,
            )
            by_cs_p[str(cs)] = {
                "uno_diff_mean": round(float(bp["uno_c_index"]["mean_diff"]), 6),
                "uno_diff_ci95_low": round(float(bp["uno_c_index"]["ci95_patient_boot_low"]), 6),
                "uno_diff_ci95_high": round(float(bp["uno_c_index"]["ci95_patient_boot_high"]), 6),
                "ibs_diff_mean": round(float(bp["ibs"]["mean_diff"]), 6),
                "ibs_diff_ci95_low": round(float(bp["ibs"]["ci95_patient_boot_low"]), 6),
                "ibs_diff_ci95_high": round(float(bp["ibs"]["ci95_patient_boot_high"]), 6),
            }
        bp_avg = patient_bootstrap_across_draws(
            all_60_qry_idx,
            _concat60(lhs),
            _concat60(rhs),
            n_pool_patients=n_qry,
            n_boot=2000,
            seed=2_200_000 + p_idx * 1000,
        )
        paired_summary[p_name] = {
            "by_context_size": by_cs_p,
            "avg_over_50_100_200": {
                "uno_diff_mean": round(float(bp_avg["uno_c_index"]["mean_diff"]), 6),
                "uno_diff_ci95_low": round(float(bp_avg["uno_c_index"]["ci95_patient_boot_low"]), 6),
                "uno_diff_ci95_high": round(float(bp_avg["uno_c_index"]["ci95_patient_boot_high"]), 6),
                "ibs_diff_mean": round(float(bp_avg["ibs"]["mean_diff"]), 6),
                "ibs_diff_ci95_low": round(float(bp_avg["ibs"]["ci95_patient_boot_low"]), 6),
                "ibs_diff_ci95_high": round(float(bp_avg["ibs"]["ci95_patient_boot_high"]), 6),
            },
        }

    # Primary endpoint & pre-specified decision rules
    prim_avg = paired_summary["survival_icmil_minus_ridge_cox_c16"]["avg_over_50_100_200"]
    primary_endpoint = {
        "comparison": "SurvivalICMIL (step 4,000, slide-PCA25 ens50x20) minus ridge_cox_c16, averaged over C in {50, 100, 200}",
        "uno_c_index": {
            "mean_diff": prim_avg["uno_diff_mean"],
            "ci95_low": prim_avg["uno_diff_ci95_low"],
            "ci95_high": prim_avg["uno_diff_ci95_high"],
            "decision": decide_uno_primary(prim_avg["uno_diff_ci95_low"]),
            "rules": "Superior if ci95_low > 0; Non-inferior if ci95_low > -0.03; else Inconclusive",
        },
        "ibs": {
            "mean_diff": prim_avg["ibs_diff_mean"],
            "ci95_low": prim_avg["ibs_diff_ci95_low"],
            "ci95_high": prim_avg["ibs_diff_ci95_high"],
            "decision": decide_ibs_primary(prim_avg["ibs_diff_ci95_high"]),
            "rules": "Superior if ci95_high < 0; Non-inferior if ci95_high < +0.01; else Inconclusive",
        },
    }

    # Shuffle sanity check summary
    shuffle_summary: dict[str, Any] = {}
    for cs in (50, 100, 200):
        s_cs = shuf_df[shuf_df["context_size"] == cs]
        shuffle_summary[str(cs)] = {
            "uno_normal_mean": round(float(s_cs["uno_normal"].mean()), 6),
            "uno_ctx_label_shuffle_mean": round(float(s_cs["uno_ctx_label_shuffle"].mean()), 6),
            "uno_query_bag_shuffle_mean": round(float(s_cs["uno_query_bag_shuffle"].mean()), 6),
            "uno_drop_ctx_shuffle": round(float((s_cs["uno_normal"] - s_cs["uno_ctx_label_shuffle"]).mean()), 6),
            "spearman_normal_vs_ctx_shuffle_mean": round(float(s_cs["spearman_normal_vs_ctx_shuffle"].mean()), 6),
            "ibs_normal_mean": round(float(s_cs["ibs_normal"].mean()), 6),
            "ibs_ctx_label_shuffle_mean": round(float(s_cs["ibs_ctx_label_shuffle"].mean()), 6),
            "ibs_query_bag_shuffle_mean": round(float(s_cs["ibs_query_bag_shuffle"].mean()), 6),
        }
    shuffle_summary["avg_over_50_100_200"] = {
        "uno_normal_mean": round(float(shuf_df["uno_normal"].mean()), 6),
        "uno_ctx_label_shuffle_mean": round(float(shuf_df["uno_ctx_label_shuffle"].mean()), 6),
        "uno_query_bag_shuffle_mean": round(float(shuf_df["uno_query_bag_shuffle"].mean()), 6),
        "uno_drop_ctx_shuffle": round(float((shuf_df["uno_normal"] - shuf_df["uno_ctx_label_shuffle"]).mean()), 6),
        "spearman_normal_vs_ctx_shuffle_mean": round(float(shuf_df["spearman_normal_vs_ctx_shuffle"].mean()), 6),
    }

    summary = {
        "protocol_version": "PROTOCOL.md (2026-11-23, approved)",
        "total_runtime_sec": round(float(time.perf_counter() - t0_all), 2),
        "hash_verification": hash_report,
        "heldout_cohort_counts": {
            "n_patients_with_primary_tumour_slide": n_qry,
            "n_deaths_among_them": n_qry_deaths,
            "event_rate": round(float(n_qry_deaths / n_qry), 6),
        },
        "primary_endpoint": primary_endpoint,
        "per_model_summary": per_model_summary,
        "paired_comparisons": paired_summary,
        "shuffle_checks_survival_icmil": shuffle_summary,
    }

    final_summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[FinalEval] DONE in {summary['total_runtime_sec']:.1f}s. Saved {final_summary_path}", flush=True)
    print(f"[FinalEval] PRIMARY Uno C: {primary_endpoint['uno_c_index']}", flush=True)
    print(f"[FinalEval] PRIMARY IBS:   {primary_endpoint['ibs']}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-execution PROTOCOL.md final evaluation.")
    parser.add_argument("--split-path", type=Path, required=True, help="Path to held-out split JSON.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Writable output directory under results/.")
    args = parser.parse_args()
    run_final_evaluation(split_path=args.split_path, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
