"""Download FRACTIONAL and BINARY DICOM-SEG TIL maps from NCI IDC for the 248 TCGA-HNSC
(C = 200, draw = 0) query slides strictly to D: (zero writes to E:).

Source: TCGA-SBU-TIL-Maps (NCI IDC analysis_result_id = tcga_sbu_til_maps, CC BY 4.0,
Stony Brook Inception-V4 2022 / Abousamra et al. 2022 TIL-Maps-23).
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pydicom
from sklearn.model_selection import StratifiedShuffleSplit

EVAL_ROOT = Path(__file__).resolve().parents[2]
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from pipeline.paths_config import assert_writable_path

MANIFEST_CSV = EVAL_ROOT / "external_tcga_hnsc" / "tcga_hnsc_curated_manifest.csv"
DEFAULT_OUT_DIR = EVAL_ROOT / "external_tcga_hnsc" / "til_maps_idc"
IDC_INDEX_BASE = "https://github.com/ImagingDataCommons/idc-index-data/releases/download/25.0.5"
CONTEXT_SIZE = 200
DRAW_IDX = 0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_parquet(name: str, columns: list[str] | None = None) -> pd.DataFrame:
    url = f"{IDC_INDEX_BASE}/{name}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        raw = resp.read()
    return pd.read_parquet(io.BytesIO(raw), columns=columns)


def get_query_slides() -> pd.DataFrame:
    man = pd.read_csv(MANIFEST_CSV)
    man["patient_id"] = man["patient_id"].astype(str)
    man = man.sort_values("patient_id").reset_index(drop=True)
    e_all = man["os_event"].to_numpy(dtype=np.int64)

    split_seed = 20279000 + CONTEXT_SIZE * 100 + DRAW_IDX
    sss = StratifiedShuffleSplit(n_splits=1, train_size=CONTEXT_SIZE, random_state=split_seed)
    _ctx_idx, qry_idx = next(sss.split(np.zeros(len(man)), e_all))
    qry_idx = np.sort(qry_idx.astype(np.int64))

    qdf = man.iloc[qry_idx].copy().reset_index(drop=True)
    qdf["slide_barcode"] = qdf["filename"].astype(str).str.split(".").str[0]
    return qdf


def resolve_s3_dicom_key(bucket: str, series_uuid: str) -> str:
    list_url = f"https://{bucket}.s3.amazonaws.com/?list-type=2&prefix={series_uuid}/"
    req = urllib.request.Request(list_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        xml_bytes = resp.read()
    root = ET.fromstring(xml_bytes)
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    keys = [el.text for el in root.findall(".//s3:Contents/s3:Key", ns) if el.text]
    dcm_keys = [k for k in keys if k.lower().endswith(".dcm")]
    if len(dcm_keys) != 1:
        raise RuntimeError(f"Expected 1 .dcm in s3://{bucket}/{series_uuid}/, found {len(dcm_keys)}: {keys}")
    return dcm_keys[0]


def download_one_series(task: dict[str, Any], max_retries: int = 3) -> dict[str, Any]:
    out_path = Path(task["out_path"])
    assert_writable_path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.is_file() and out_path.stat().st_size > 0:
        # Validate existing file header
        ds = pydicom.dcmread(str(out_path), stop_before_pixels=True)
        return {
            **task,
            "status": "cached_ok",
            "bytes": int(out_path.stat().st_size),
            "sha256": sha256_file(out_path),
            "sop_instance_uid": str(getattr(ds, "SOPInstanceUID", "")),
        }

    bucket = str(task["aws_bucket"])
    series_uuid = str(task["crdc_series_uuid"])
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            key = resolve_s3_dicom_key(bucket, series_uuid)
            url = f"https://{bucket}.s3.amazonaws.com/{key}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if len(data) == 0:
                raise RuntimeError(f"Empty download from {url}")
            tmp_path = out_path.with_suffix(".dcm.tmp")
            assert_writable_path(tmp_path)
            tmp_path.write_bytes(data)
            ds = pydicom.dcmread(str(tmp_path), stop_before_pixels=True)
            tmp_path.replace(out_path)
            return {
                **task,
                "status": "downloaded_ok",
                "s3_key": key,
                "bytes": int(out_path.stat().st_size),
                "sha256": sha256_file(out_path),
                "sop_instance_uid": str(getattr(ds, "SOPInstanceUID", "")),
            }
        except Exception as e:
            last_err = e
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed downloading {task['patient_id']} ({task['seg_type']}): {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download 248 TCGA-HNSC TIL DICOM-SEG maps from NCI IDC.")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir).resolve()
    assert_writable_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    qdf = get_query_slides()
    print(f"[IDC Download] Target query slides (C=200, draw=0): {len(qdf)}", flush=True)

    print("[IDC Download] Loading IDC 25.0.5 catalog metadata...", flush=True)
    idc = fetch_parquet(
        "idc_index.parquet",
        columns=[
            "collection_id",
            "analysis_result_id",
            "PatientID",
            "Modality",
            "SeriesInstanceUID",
            "SeriesDescription",
            "series_size_MB",
            "instanceCount",
            "aws_bucket",
            "crdc_series_uuid",
            "source_DOI",
            "license_short_name",
        ],
    )
    hnsc_til = idc[(idc["collection_id"] == "tcga_hnsc") & (idc["analysis_result_id"] == "tcga_sbu_til_maps")].copy()
    seg = fetch_parquet(
        "seg_index.parquet",
        columns=["SeriesInstanceUID", "SegmentationType", "total_segments", "AlgorithmName", "segmented_SeriesInstanceUID"],
    )
    sm = fetch_parquet(
        "sm_index.parquet",
        columns=[
            "SeriesInstanceUID",
            "ContainerIdentifier",
            "min_PixelSpacing_2sf",
            "max_TotalPixelMatrixColumns",
            "max_TotalPixelMatrixRows",
        ],
    )

    merged = hnsc_til.merge(seg, on="SeriesInstanceUID", how="inner").merge(
        sm, left_on="segmented_SeriesInstanceUID", right_on="SeriesInstanceUID", how="inner", suffixes=("", "_sm")
    )
    merged["ContainerIdentifier"] = merged["ContainerIdentifier"].astype(str)
    merged["SegmentationType"] = merged["SegmentationType"].astype(str).str.upper()

    tasks: list[dict[str, Any]] = []
    missing: list[tuple[str, str, str]] = []
    for _, row in qdf.iterrows():
        pid = str(row["patient_id"])
        barcode = str(row["slide_barcode"])
        for seg_type in ("FRACTIONAL", "BINARY"):
            hit = merged[(merged["ContainerIdentifier"] == barcode) & (merged["SegmentationType"] == seg_type)]
            if len(hit) != 1:
                missing.append((pid, barcode, f"{seg_type}:matches={len(hit)}"))
                continue
            r = hit.iloc[0]
            out_path = out_dir / seg_type / f"{pid}_{barcode}.dcm"
            tasks.append(
                {
                    "patient_id": pid,
                    "slide_barcode": barcode,
                    "seg_type": seg_type,
                    "series_instance_uid": str(r["SeriesInstanceUID"]),
                    "crdc_series_uuid": str(r["crdc_series_uuid"]),
                    "aws_bucket": str(r["aws_bucket"]),
                    "expected_mb": float(r["series_size_MB"]),
                    "sm_cols": int(r["max_TotalPixelMatrixColumns"]) if pd.notna(r["max_TotalPixelMatrixColumns"]) else -1,
                    "sm_rows": int(r["max_TotalPixelMatrixRows"]) if pd.notna(r["max_TotalPixelMatrixRows"]) else -1,
                    "out_path": str(out_path),
                }
            )

    if missing:
        raise RuntimeError(f"Missing or ambiguous IDC TIL series ({len(missing)}): {missing[:10]}")

    exp_mb = sum(t["expected_mb"] for t in tasks)
    print(
        f"[IDC Download] Exact match 248/248 FRACTIONAL + 248/248 BINARY = {len(tasks)} files "
        f"(expected {exp_mb:.2f} MB). Starting download with {args.workers} workers...",
        flush=True,
    )

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(download_one_series, t) for t in tasks]
        done_n = 0
        for fut in as_completed(futs):
            rec = fut.result()
            records.append(rec)
            done_n += 1
            if done_n % 50 == 0 or done_n == len(tasks):
                tot_mb = sum(r["bytes"] for r in records) / (1024 * 1024)
                print(
                    f"  [{done_n:3d}/{len(tasks)}] {tot_mb:.2f} MB downloaded ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    records.sort(key=lambda r: (r["seg_type"], r["patient_id"]))
    total_bytes = sum(r["bytes"] for r in records)
    frac_bytes = sum(r["bytes"] for r in records if r["seg_type"] == "FRACTIONAL")
    bin_bytes = sum(r["bytes"] for r in records if r["seg_type"] == "BINARY")

    manifest_out = {
        "collection": "TCGA-SBU-TIL-Maps",
        "idc_release": "25.0.5",
        "license": "CC BY 4.0",
        "cohort": "TCGA-HNSC C=200 draw=0 query slides",
        "n_slides": len(qdf),
        "n_files": len(records),
        "total_bytes": int(total_bytes),
        "total_mb": round(total_bytes / (1024 * 1024), 3),
        "fractional_mb": round(frac_bytes / (1024 * 1024), 3),
        "binary_mb": round(bin_bytes / (1024 * 1024), 3),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "files": records,
    }
    manifest_path = out_dir / "download_manifest.json"
    assert_writable_path(manifest_path)
    manifest_path.write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")
    print(
        f"[IDC Download] DONE: {len(records)} files, {manifest_out['total_mb']:.2f} MB "
        f"(FRACTIONAL={manifest_out['fractional_mb']:.2f} MB, BINARY={manifest_out['binary_mb']:.2f} MB) "
        f"in {manifest_out['elapsed_sec']:.1f}s -> {manifest_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
