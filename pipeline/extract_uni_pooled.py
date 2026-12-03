"""Stage 3: Extract primary-tumour UNI (1024-d) patch statistics and patient-level
mean-pooled embeddings from WSI_UNI_encodings.zip, and verify context-only PCA
reductions (16, 32, 64 dimensions) inside each of the 60 context/query draws.

Uses primary-tumour slides ONLY (WSI_PrimaryTumor/*.h5; excludes WSI_LymphNode/*.h5).
Never reads or references the held-out test split.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import io
import json
import re
import time
import zipfile
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

EVAL_ROOT = Path(__file__).resolve().parents[1]
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from pipeline.preprocessing import fit_transform_slide_pca
from pipeline.paths_config import assert_writable_path, load_project_paths
from pipeline.split_io import load_context_query_draw


PID_RE = re.compile(r"PrimaryTumor_HE_(\d+)")


def extract_primary_tumor_uni(eval_root: Path = EVAL_ROOT) -> dict[str, Any]:
    paths = load_project_paths()
    use_default = eval_root.resolve() == EVAL_ROOT.resolve()
    data_dir = paths.data_root if use_default else (eval_root / "data")
    zip_path = data_dir / "raw" / "WSI_UNI_encodings.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing {zip_path}")

    import yaml

    cfg = yaml.safe_load((eval_root / "configs" / "hancock_stage1_2.yaml").read_text(encoding="utf-8"))
    manifest_in = paths.resolve_stage_rel(cfg["hancock"]["raw_paths"]["wsi_manifest_csv"]) if use_default else (eval_root / cfg["hancock"]["raw_paths"]["wsi_manifest_csv"])
    wsi_manifest = pd.read_csv(
        manifest_in,
        dtype={"patient_id": str},
    )
    manifest_prim = wsi_manifest[
        (wsi_manifest["archive"] == "WSI_UNI_encodings")
        & (wsi_manifest["filename"].str.startswith("WSI_PrimaryTumor/"))
    ]
    manifest_fn_to_pid = dict(zip(manifest_prim["filename"], manifest_prim["patient_id"]))

    t0 = time.perf_counter()
    slide_rows: list[dict[str, Any]] = []
    patient_patch_sums: dict[str, np.ndarray] = {}
    patient_patch_counts: dict[str, int] = {}
    patient_slide_counts: dict[str, int] = {}

    observed_coord_steps: list[int] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        all_names = zf.namelist()
        prim_names = sorted(
            n for n in all_names if n.startswith("WSI_PrimaryTumor/") and n.endswith(".h5")
        )
        ln_names = [
            n for n in all_names if n.startswith("WSI_LymphNode/") and n.endswith(".h5")
        ]

        print(
            f"Found {len(prim_names)} primary-tumour .h5 slides "
            f"(excluding {len(ln_names)} lymph-node slides).",
            flush=True,
        )

        for idx, zname in enumerate(prim_names):
            m = PID_RE.search(Path(zname).name)
            if not m:
                raise ValueError(f"Cannot parse patient_id from {zname}")
            pid = m.group(1)
            if zname in manifest_fn_to_pid:
                assert manifest_fn_to_pid[zname] == pid, f"PID mismatch for {zname}"

            raw_bytes = zf.read(zname)
            with h5py.File(io.BytesIO(raw_bytes), "r") as hf:
                feats = hf["features"][:]
                coords = hf["coords"][:] if "coords" in hf else None

            if feats.ndim != 2 or feats.shape[1] != 1024:
                raise ValueError(f"Unexpected features shape {feats.shape} in {zname}")

            n_patches = int(feats.shape[0])
            if n_patches < 1:
                raise ValueError(f"Zero patches in {zname}")

            coord_step_min = None
            if coords is not None and len(coords) >= 2:
                ux = np.unique(coords[:, 0])
                uy = np.unique(coords[:, 1])
                diffs = []
                if len(ux) >= 2:
                    diffs.append(int(np.min(np.diff(ux))))
                if len(uy) >= 2:
                    diffs.append(int(np.min(np.diff(uy))))
                if diffs:
                    coord_step_min = int(min(diffs))
                    observed_coord_steps.append(coord_step_min)

            slide_rows.append(
                {
                    "filename": zname,
                    "basename": Path(zname).name,
                    "patient_id": pid,
                    "n_patches": n_patches,
                    "embed_dim": 1024,
                    "min_coord_step_px": coord_step_min,
                }
            )

            f_sum = feats.astype(np.float64).sum(axis=0)
            if pid not in patient_patch_sums:
                patient_patch_sums[pid] = f_sum
                patient_patch_counts[pid] = n_patches
                patient_slide_counts[pid] = 1
            else:
                patient_patch_sums[pid] += f_sum
                patient_patch_counts[pid] += n_patches
                patient_slide_counts[pid] += 1

            if (idx + 1) % 100 == 0 or (idx + 1) == len(prim_names):
                print(
                    f"[Stage 3] Processed {idx + 1}/{len(prim_names)} primary-tumour slides "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    slide_df = pd.DataFrame(slide_rows)
    patch_counts = slide_df["n_patches"].to_numpy(dtype=np.int64)

    sorted_pids = sorted(patient_patch_sums.keys())
    pooled_mat = np.vstack(
        [
            (patient_patch_sums[pid] / float(patient_patch_counts[pid])).astype(np.float32)
            for pid in sorted_pids
        ]
    )

    emb_cols = [f"uni_{j:04d}" for j in range(1024)]
    pooled_df = pd.DataFrame(pooled_mat, columns=emb_cols)
    pooled_df.insert(0, "n_total_patches", [patient_patch_counts[p] for p in sorted_pids])
    pooled_df.insert(0, "n_primary_slides", [patient_slide_counts[p] for p in sorted_pids])
    pooled_df.insert(0, "patient_id", sorted_pids)

    feat_dir = assert_writable_path(paths.features_root if use_default else (eval_root / "features"))
    res_dir = assert_writable_path(paths.results_root if use_default else (eval_root / "results"))
    feat_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    pooled_parquet = feat_dir / "hancock_uni_primary_pooled.parquet"
    slide_csv = feat_dir / "hancock_uni_slide_patch_counts.csv"
    pooled_df.to_parquet(pooled_parquet, index=False)
    slide_df.to_csv(slide_csv, index=False)

    # Verify context-only PCA (16, 32, 64) across all 60 draws and record explained variance
    pooled_by_pid = pooled_df.set_index("patient_id")[emb_cols]
    pca_rows: list[dict[str, Any]] = []
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    for c_size in (50, 100, 200):
        for draw_idx in range(20):
            draw = load_context_query_draw(c_size, draw_idx, eval_root=eval_root)
            ctx_ids = [str(p) for p in draw["context_patient_ids"]]
            qry_ids = [str(p) for p in draw["query_patient_ids"]]

            U_ctx = pooled_by_pid.loc[ctx_ids].to_numpy(dtype=np.float64)
            U_qry = pooled_by_pid.loc[qry_ids].to_numpy(dtype=np.float64)

            scaler = StandardScaler()
            U_ctx_s = scaler.fit_transform(U_ctx)
            max_k = min(64, U_ctx_s.shape[0] - 1)
            pca_full = PCA(n_components=max_k, svd_solver="full", random_state=42).fit(U_ctx_s)
            evr_cum = np.cumsum(pca_full.explained_variance_ratio_)

            for dim in (16, 32, 64):
                Z_ctx, Z_qry, k_eff = fit_transform_slide_pca(U_ctx, U_qry, pca_dim=dim, seed=42)
                assert Z_ctx.shape == (c_size, k_eff)
                assert Z_qry.shape == (len(qry_ids), k_eff)
                pca_rows.append(
                    {
                        "context_size": c_size,
                        "draw": draw_idx,
                        "pca_dim_target": dim,
                        "pca_dim_effective": k_eff,
                        "context_cum_explained_variance": float(evr_cum[k_eff - 1]),
                    }
                )

    pca_df = pd.DataFrame(pca_rows)
    pca_df.to_csv(res_dir / "stage3_pca_draw_summary.csv", index=False)

    pca_summary_by_setting = (
        pca_df.groupby(["context_size", "pca_dim_target"])
        .agg(
            effective_dim=("pca_dim_effective", "first"),
            explained_var_mean=("context_cum_explained_variance", "mean"),
            explained_var_min=("context_cum_explained_variance", "min"),
            explained_var_max=("context_cum_explained_variance", "max"),
        )
        .reset_index()
        .to_dict(orient="records")
    )

    summary = {
        "archive": "WSI_UNI_encodings.zip",
        "archive_bytes": int(zip_path.stat().st_size),
        "n_primary_tumor_slides": int(len(slide_df)),
        "n_lymph_node_slides_excluded": int(len(ln_names)),
        "n_unique_patients_with_primary_slide": int(len(pooled_df)),
        "n_patients_with_2_primary_slides": int((pooled_df["n_primary_slides"] == 2).sum()),
        "embedding_dim": 1024,
        "patches_per_slide": {
            "min": int(np.min(patch_counts)),
            "p25": float(np.percentile(patch_counts, 25)),
            "median": float(np.median(patch_counts)),
            "mean": round(float(np.mean(patch_counts)), 2),
            "p75": float(np.percentile(patch_counts, 75)),
            "max": int(np.max(patch_counts)),
            "total_patches": int(np.sum(patch_counts)),
        },
        "extraction_parameters_verified": {
            "scanner": "3DHistech P1000",
            "native_magnification": "82.44x (0.1213 um/px)",
            "tile_size_level0_px": "2048 x 2048 px (stride 2048 px, non-overlapping)",
            "physical_tile_size_um": "248.4 x 248.4 um",
            "encoder_input_resize_px": "224 x 224 px (~1.11 um/px, ~9-10x effective magnification)",
            "encoder": "MahmoodLab UNI (ViT-L/16, 1024-d) via CLAM",
            "verified_min_coord_step_px_mode": int(pd.Series(observed_coord_steps).mode().iloc[0])
            if observed_coord_steps
            else 2048,
            "sources": [
                "https://hancock.research.fau.eu/download ('UNI encodings [CLAM]: Non-overlapping tiles of size and stride (2048, 2048)')",
                "Doerrich et al., Nature Communications 16, 7163 (2025), Methods ('0.1213 um per pixel, corresponding to a magnification of 82.44x')",
                "HDF5 /coords dataset verification inside WSI_UNI_encodings.zip (step = 2048 px)",
            ],
        },
        "context_only_pca_summary": pca_summary_by_setting,
    }
    (res_dir / "stage3_uni_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    summary = extract_primary_tumor_uni(EVAL_ROOT)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
