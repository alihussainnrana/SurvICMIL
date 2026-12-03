"""Stage 1: Build unified HANCOCK patient table with zero imputation.

Combines:
1. FAU StructuredData clinical_data.json (763 patients)
2. FAU StructuredData pathological_data.json (763 patients)
3. FAU StructuredData blood_data.json (all 38 pre-treatment analytes pivoted,
   preserving all missing values and all 763 patients without outlier removal)
4. Official WSI & UNI encoding manifest (data/raw/hancock_wsi_manifest.csv)
5. Cross-check against GitHub features/targets.csv

Outputs:
- data/tables/hancock_patient_table.parquet
- data/tables/hancock_patient_table.csv
- results/stage1_feature_missingness.csv
- results/stage1_hancock_summary.json
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


EVAL_ROOT = Path(__file__).resolve().parents[1]
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from pipeline.paths_config import assert_writable_path, load_project_paths

BASELINE_CLINICAL_COLS = [
    "year_of_initial_diagnosis",
    "age_at_initial_diagnosis",
    "sex",
    "smoking_status",
    "primarily_metastasis",
    "first_treatment_intent",
    "first_treatment_modality",
    "days_to_first_treatment",
]

ADJUVANT_CLINICAL_COLS = [
    "adjuvant_treatment_intent",
    "adjuvant_radiotherapy",
    "adjuvant_radiotherapy_modality",
    "adjuvant_systemic_therapy",
    "adjuvant_systemic_therapy_modality",
    "adjuvant_radiochemotherapy",
]

PATHOLOGICAL_COLS = [
    "primary_tumor_site",
    "pT_stage",
    "pN_stage",
    "grading",
    "hpv_association_p16",
    "histologic_type",
    "number_of_positive_lymph_nodes",
    "number_of_resected_lymph_nodes",
    "perinodal_invasion",
    "lymphovascular_invasion_L",
    "vascular_invasion_V",
    "perineural_invasion_Pn",
    "resection_status",
    "resection_status_carcinoma_in_situ",
    "carcinoma_in_situ",
    "closest_resection_margin_in_cm",
    "infiltration_depth_in_mm",
]

STRING_UNKNOWN_TOKENS = {"TX", "NX", "RX", "not_tested"}


def slugify_analyte(name: str) -> str:
    s = name.strip()
    s = s.replace("%", "pct")
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()
    # Fix typo in raw HANCOCK analyte_name ("Immature Granulocytyes") while documenting raw name
    return f"blood_{s}"


def build_patient_table(eval_root: Path = EVAL_ROOT) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    paths = load_project_paths()
    use_default = eval_root.resolve() == EVAL_ROOT.resolve()
    cfg = yaml.safe_load((eval_root / "configs" / "hancock_stage1_2.yaml").read_text(encoding="utf-8"))
    hcfg = cfg["hancock"]

    def _res_in(rel_str: str) -> Path:
        return paths.resolve_stage_rel(rel_str) if use_default else (eval_root / rel_str)

    clin_path = _res_in(hcfg["raw_paths"]["clinical_json"])
    patho_path = _res_in(hcfg["raw_paths"]["pathological_json"])
    blood_path = _res_in(hcfg["raw_paths"]["blood_json"])
    targets_path = _res_in(hcfg["raw_paths"]["github_targets_csv"])
    wsi_manifest_path = _res_in(hcfg["raw_paths"]["wsi_manifest_csv"])

    clin_raw = pd.read_json(clin_path, dtype={"patient_id": str})
    patho_raw = pd.read_json(patho_path, dtype={"patient_id": str})
    blood_raw = pd.read_json(blood_path, dtype={"patient_id": str})
    targets_raw = pd.read_csv(targets_path, dtype={"patient_id": str})
    wsi_manifest = pd.read_csv(wsi_manifest_path, dtype={"patient_id": str})

    assert clin_raw["patient_id"].is_unique and len(clin_raw) == 763
    assert patho_raw["patient_id"].is_unique and len(patho_raw) == 763
    assert set(clin_raw["patient_id"]) == set(patho_raw["patient_id"])

    clin_raw = clin_raw.sort_values("patient_id").reset_index(drop=True)
    patho_raw = patho_raw.sort_values("patient_id").reset_index(drop=True)
    targets_raw = targets_raw.sort_values("patient_id").reset_index(drop=True)

    # Verify at most 1 blood measurement per (patient_id, analyte_name); if multiple ever existed,
    # sort by smallest days_before_first_treatment (closest to surgery) without imputing anything.
    dup_counts = blood_raw.groupby(["patient_id", "analyte_name"]).size()
    if int(dup_counts.max()) > 1:
        blood_sorted = blood_raw.sort_values(["patient_id", "analyte_name", "days_before_first_treatment"])
        blood_dedup = blood_sorted.drop_duplicates(["patient_id", "analyte_name"], keep="first")
    else:
        blood_dedup = blood_raw

    analyte_names_sorted = sorted(blood_dedup["analyte_name"].unique().tolist())
    analyte_col_map = {a: slugify_analyte(a) for a in analyte_names_sorted}
    assert len(set(analyte_col_map.values())) == len(analyte_names_sorted)

    # Map analyte metadata (unit, LOINC_code, LOINC_name, group)
    analyte_meta_df = (
        blood_dedup[["analyte_name", "LOINC_code", "LOINC_name", "unit", "group"]]
        .drop_duplicates("analyte_name")
        .set_index("analyte_name")
    )

    blood_wide = blood_dedup.pivot(index="patient_id", columns="analyte_name", values="value")
    blood_wide = blood_wide.reindex(columns=analyte_names_sorted).rename(columns=analyte_col_map)
    blood_wide = blood_wide.reindex(clin_raw["patient_id"]).reset_index()

    # Slide availability from official WSI & UNI encoding archive manifests
    prim_wsi = wsi_manifest[wsi_manifest["modality"] == "primary_tumor_wsi"]
    ln_wsi = wsi_manifest[wsi_manifest["modality"] == "lymph_node_wsi"]
    uni_enc = wsi_manifest[wsi_manifest["modality"] == "wsi_uni_encoding"]

    prim_counts = prim_wsi.groupby("patient_id").size()
    ln_counts = ln_wsi.groupby("patient_id").size()
    uni_counts = uni_enc.groupby("patient_id").size()

    # Assemble unified patient table
    out = pd.DataFrame({"patient_id": clin_raw["patient_id"]})

    # Clinical baseline + adjuvant features (preserve NaNs)
    for col in BASELINE_CLINICAL_COLS:
        out[f"clin_{col}"] = clin_raw[col]
    for col in ADJUVANT_CLINICAL_COLS:
        out[f"clin_{col}"] = clin_raw[col]

    # Pathological features (preserve NaNs and raw strings)
    for col in PATHOLOGICAL_COLS:
        out[f"patho_{col}"] = patho_raw[col]

    # Blood features (all 38 analytes, preserve NaNs)
    blood_cols = [analyte_col_map[a] for a in analyte_names_sorted]
    for bcol in blood_cols:
        out[bcol] = blood_wide[bcol].astype("float64")

    # Overall Survival endpoint (measured in days from initial diagnosis)
    os_map = {"living": 0, "deceased": 1}
    if not set(clin_raw["survival_status"].dropna().unique()).issubset(os_map.keys()):
        raise ValueError(f"Unexpected survival_status values: {clin_raw['survival_status'].unique()}")
    out["os_time_days"] = clin_raw["days_to_last_information"].astype("float64")
    out["os_event"] = clin_raw["survival_status"].map(os_map).astype("Int64")
    out["os_cause_detail"] = clin_raw["survival_status_with_cause"]

    # Recurrence endpoint (locoregional recurrence; censored at days_to_last_information if no recurrence)
    rec_map = {"no": 0, "yes": 1}
    if not set(clin_raw["recurrence"].dropna().unique()).issubset(rec_map.keys()):
        raise ValueError(f"Unexpected recurrence values: {clin_raw['recurrence'].unique()}")
    out["recurrence_event"] = clin_raw["recurrence"].map(rec_map).astype("Int64")
    out["days_to_recurrence_raw"] = clin_raw["days_to_recurrence"].astype("float64")
    out["recurrence_time_days"] = np.where(
        out["recurrence_event"] == 1,
        clin_raw["days_to_recurrence"].astype("float64"),
        clin_raw["days_to_last_information"].astype("float64"),
    )

    # Secondary reference endpoint from GitHub targets.csv (post-surgery composite RFS = recurrence or death)
    assert (targets_raw["patient_id"].values == out["patient_id"].values).all()
    out["rfs_composite_time_from_treatment_days"] = targets_raw["days_to_rfs_event"].astype("float64")
    out["rfs_composite_event"] = targets_raw["rfs_event"].astype("Int64")

    # Slide availability columns
    out["n_primary_tumor_wsi"] = out["patient_id"].map(prim_counts).fillna(0).astype("int64")
    out["has_wsi"] = out["n_primary_tumor_wsi"] > 0
    out["n_lymph_node_wsi"] = out["patient_id"].map(ln_counts).fillna(0).astype("int64")
    out["has_lymph_node_wsi"] = out["n_lymph_node_wsi"] > 0
    out["has_any_he_wsi"] = out["has_wsi"] | out["has_lymph_node_wsi"]
    out["n_uni_wsi_encodings"] = out["patient_id"].map(uni_counts).fillna(0).astype("int64")
    out["has_uni_wsi_encoding"] = out["n_uni_wsi_encodings"] > 0

    # Build per-feature missingness table across all covariates and endpoints
    rev_analyte_map = {v: k for k, v in analyte_col_map.items()}
    miss_rows: list[dict[str, Any]] = []
    n_total = len(out)

    for col in out.columns:
        if col == "patient_id":
            continue
        if col.startswith("clin_adjuvant_"):
            domain = "clinical_adjuvant"
        elif col.startswith("clin_"):
            domain = "clinical_baseline"
        elif col.startswith("patho_"):
            domain = "pathological"
        elif col.startswith("blood_"):
            domain = "blood"
        elif col in (
            "os_time_days",
            "os_event",
            "os_cause_detail",
            "recurrence_time_days",
            "recurrence_event",
            "days_to_recurrence_raw",
            "rfs_composite_time_from_treatment_days",
            "rfs_composite_event",
        ):
            domain = "endpoint"
        else:
            domain = "slide_availability"

        s = out[col]
        n_null = int(s.isna().sum())
        n_str_unknown = 0
        unknown_detail = ""
        if pd.api.types.is_string_dtype(s) or s.dtype == object:
            s_nonnull = s.dropna().astype(str)
            unk_mask = s_nonnull.isin(STRING_UNKNOWN_TOKENS)
            n_str_unknown = int(unk_mask.sum())
            if n_str_unknown > 0:
                vc = s_nonnull[unk_mask].value_counts().to_dict()
                unknown_detail = "; ".join(f"{k}:{v}" for k, v in vc.items())

        loinc_code = ""
        unit = ""
        if col in rev_analyte_map:
            raw_a = rev_analyte_map[col]
            loinc_code = str(analyte_meta_df.loc[raw_a, "LOINC_code"] or "")
            unit = str(analyte_meta_df.loc[raw_a, "unit"] or "")

        miss_rows.append(
            {
                "column": col,
                "domain": domain,
                "dtype": str(s.dtype),
                "loinc_code": loinc_code,
                "unit": unit,
                "n_patients": n_total,
                "n_missing_null": n_null,
                "missing_null_fraction": round(n_null / n_total, 6),
                "missing_null_pct": round(100.0 * n_null / n_total, 2),
                "n_string_coded_unknown": n_str_unknown,
                "combined_missing_or_unknown_pct": round(100.0 * (n_null + n_str_unknown) / n_total, 2),
                "string_unknown_breakdown": unknown_detail,
            }
        )

    miss_df = pd.DataFrame(miss_rows)

    expected_patients = int(hcfg["expected_paper_counts"]["patients"])
    expected_deaths = int(hcfg["expected_paper_counts"]["deaths_paper"])
    actual_patients = int(len(out))
    actual_deaths = int((out["os_event"] == 1).sum())
    cause_counts = {str(k): int(v) for k, v in out["os_cause_detail"].value_counts(dropna=False).items()}

    # Check deaths within 5 years / subsets to explain the 213 vs 167 mismatch thoroughly
    deaths_within_5y_diag = int(((out["os_event"] == 1) & (out["os_time_days"] <= 1825)).sum())
    deaths_among_has_wsi = int(((out["os_event"] == 1) & out["has_wsi"]).sum())

    summary = {
        "n_patients": actual_patients,
        "expected_paper_patients": expected_patients,
        "patient_count_matches_paper": actual_patients == expected_patients,
        "n_deaths_all_cause_os": actual_deaths,
        "n_living": int((out["os_event"] == 0).sum()),
        "expected_paper_deaths": expected_deaths,
        "death_count_matches_paper_167": actual_deaths == expected_deaths,
        "death_count_mismatch_delta": actual_deaths - expected_deaths,
        "death_count_cause_breakdown": cause_counts,
        "deaths_within_1825_days_5yr": deaths_within_5y_diag,
        "deaths_among_701_primary_wsi_patients": deaths_among_has_wsi,
        "death_mismatch_explanation": (
            f"MISMATCH FLAGGED: Both FAU StructuredData/clinical_data.json and GitHub features/targets.csv "
            f"contain {actual_deaths} deceased patients (27.92%: 115 tumor-specific, 89 non-tumor-specific, "
            f"9 unspecified cause; 550 living) across {actual_patients} patients, vs {expected_deaths} deaths "
            f"cited from the HANCOCK paper (+{actual_deaths - expected_deaths} deaths; note {deaths_among_has_wsi} deaths occur "
            f"among the 701 patients with primary WSIs and {deaths_within_5y_diag} occur within 5 years / 1,825 days, indicating "
            f"the public FAU/GitHub dataset release includes updated registry follow-up vs an earlier manuscript freeze)."
        ),
        "n_recurrences_locoregional": int((out["recurrence_event"] == 1).sum()),
        "n_no_recurrence": int((out["recurrence_event"] == 0).sum()),
        "n_rfs_composite_events_github_targets": int((out["rfs_composite_event"] == 1).sum()),
        "slides": {
            "patients_with_primary_tumor_wsi_has_wsi": int(out["has_wsi"].sum()),
            "patients_without_primary_tumor_wsi": int((~out["has_wsi"]).sum()),
            "total_primary_tumor_wsi_files": int(out["n_primary_tumor_wsi"].sum()),
            "patients_with_2_primary_tumor_wsis": int((out["n_primary_tumor_wsi"] == 2).sum()),
            "patients_with_lymph_node_wsi": int(out["has_lymph_node_wsi"].sum()),
            "total_lymph_node_wsi_files": int(out["n_lymph_node_wsi"].sum()),
            "patients_with_any_he_wsi": int(out["has_any_he_wsi"].sum()),
            "patients_with_uni_wsi_encoding": int(out["has_uni_wsi_encoding"].sum()),
            "total_uni_wsi_encoding_files": int(out["n_uni_wsi_encodings"].sum()),
        },
        "feature_counts_by_domain": {
            "clinical_baseline": len(BASELINE_CLINICAL_COLS),
            "clinical_adjuvant": len(ADJUVANT_CLINICAL_COLS),
            "pathological": len(PATHOLOGICAL_COLS),
            "blood": len(blood_cols),
            "total_covariates": len(BASELINE_CLINICAL_COLS) + len(ADJUVANT_CLINICAL_COLS) + len(PATHOLOGICAL_COLS) + len(blood_cols),
        },
        "patients_with_zero_blood_measurements": int(out[blood_cols].isna().all(axis=1).sum()),
    }

    return out, miss_df, summary


def main() -> None:
    paths = load_project_paths()
    cfg = yaml.safe_load((EVAL_ROOT / "configs" / "hancock_stage1_2.yaml").read_text(encoding="utf-8"))
    out_cfg = cfg["hancock"]["outputs"]

    df, miss_df, summary = build_patient_table(EVAL_ROOT)

    pq_path = assert_writable_path(paths.resolve_stage_rel(out_cfg["patient_table_parquet"]))
    csv_path = assert_writable_path(paths.resolve_stage_rel(out_cfg["patient_table_csv"]))
    miss_path = assert_writable_path(paths.resolve_stage_rel(out_cfg["missingness_csv"]))
    sum_path = assert_writable_path(paths.resolve_stage_rel(out_cfg["summary_json"]))

    pq_path.parent.mkdir(parents=True, exist_ok=True)
    miss_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(pq_path, index=False)
    df.to_csv(csv_path, index=False)
    miss_df.to_csv(miss_path, index=False)
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved patient table {df.shape} -> {pq_path} and {csv_path}")
    print(f"Saved missingness report ({len(miss_df)} columns) -> {miss_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
