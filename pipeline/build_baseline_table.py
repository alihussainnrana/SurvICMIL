"""Fix F3: Build baseline feature set anchored at time zero = surgery / first treatment.

Rules enforced:
1. Time zero = date of surgery / first treatment (all 763 HANCOCK patients underwent local surgery).
   Primary endpoint: all-cause death with full follow-up from time zero:
   os_time_from_treatment_raw_days = days_to_last_information - days_to_first_treatment,
   os_time_days = max(os_time_from_treatment_raw_days, 0.5) (1 censored living patient '626' had
   last follow-up on day 0; 0.5-day continuity avoids log(0) in log-time models).
2. Excludes year_of_initial_diagnosis, constant treatment-modality/intent fields, all adjuvant_*
   fields, and all post-time-zero progression/metastasis/recurrence/outcome fields.
3. Codes structural 'not applicable' as its own category ('not_applicable'), NEVER as missing.
4. Preserves all true missing values as NaN.
5. Writes a complete feature manifest (results/f3_feature_manifest.csv) listing every kept and
   dropped field with its domain, type, missing count, not_applicable count, and exact reason.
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


def slugify_analyte(name: str) -> str:
    s = name.strip().replace("%", "pct")
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()
    return f"blood_{s}"


def parse_margin_cm(val: Any) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip()
    if s == "" or s.lower() == "nan" or s.lower() == "none":
        return np.nan
    if s == "<0.1":
        return 0.05
    return float(s)


def build_baseline_table(eval_root: Path = EVAL_ROOT) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    paths = load_project_paths()
    use_default = eval_root.resolve() == EVAL_ROOT.resolve()
    cfg = yaml.safe_load((eval_root / "configs" / "hancock_stage1_2.yaml").read_text(encoding="utf-8"))
    hcfg = cfg["hancock"]

    def _res_in(rel_str: str) -> Path:
        return paths.resolve_stage_rel(rel_str) if use_default else (eval_root / rel_str)

    clin_raw = pd.read_json(_res_in(hcfg["raw_paths"]["clinical_json"]), dtype={"patient_id": str})
    patho_raw = pd.read_json(_res_in(hcfg["raw_paths"]["pathological_json"]), dtype={"patient_id": str})
    blood_raw = pd.read_json(_res_in(hcfg["raw_paths"]["blood_json"]), dtype={"patient_id": str})
    wsi_manifest = pd.read_csv(_res_in(hcfg["raw_paths"]["wsi_manifest_csv"]), dtype={"patient_id": str})

    clin_raw = clin_raw.sort_values("patient_id").reset_index(drop=True)
    patho_raw = patho_raw.sort_values("patient_id").reset_index(drop=True)
    assert (clin_raw["patient_id"].values == patho_raw["patient_id"].values).all()

    # Verify all blood rows are on or before time zero (days_before_first_treatment >= 0)
    if (blood_raw["days_before_first_treatment"] < 0).any():
        raise ValueError("Found blood measurement recorded after first treatment!")

    dup_counts = blood_raw.groupby(["patient_id", "analyte_name"]).size()
    if int(dup_counts.max()) > 1:
        blood_dedup = (
            blood_raw.sort_values(["patient_id", "analyte_name", "days_before_first_treatment"])
            .drop_duplicates(["patient_id", "analyte_name"], keep="first")
        )
    else:
        blood_dedup = blood_raw

    analyte_names = sorted(blood_dedup["analyte_name"].unique().tolist())
    analyte_col_map = {a: slugify_analyte(a) for a in analyte_names}
    blood_wide = (
        blood_dedup.pivot(index="patient_id", columns="analyte_name", values="value")
        .reindex(columns=analyte_names)
        .rename(columns=analyte_col_map)
        .reindex(clin_raw["patient_id"])
        .reset_index()
    )

    out = pd.DataFrame({"patient_id": clin_raw["patient_id"]})
    manifest_rows: list[dict[str, Any]] = []

    def log_feature(
        feature_name: str,
        raw_field: str,
        domain: str,
        status: str,
        feature_kind: str,
        n_missing: int,
        n_not_applicable: int,
        reason: str,
    ) -> None:
        manifest_rows.append(
            {
                "feature_name": feature_name,
                "raw_field": raw_field,
                "domain": domain,
                "status": status,
                "feature_kind": feature_kind,
                "n_patients": len(clin_raw),
                "n_true_missing": int(n_missing),
                "n_not_applicable": int(n_not_applicable),
                "reason": reason,
            }
        )

    # --- 1. CLINICAL FIELDS ---
    # Kept pre-treatment / time-zero clinical features (5)
    out["clin_age_at_initial_diagnosis"] = clin_raw["age_at_initial_diagnosis"].astype("float64")
    log_feature(
        "clin_age_at_initial_diagnosis",
        "age_at_initial_diagnosis",
        "clinical",
        "kept",
        "numeric",
        int(out["clin_age_at_initial_diagnosis"].isna().sum()),
        0,
        "Pre-treatment demographic age known at diagnosis and at time zero (surgery).",
    )

    out["clin_sex"] = clin_raw["sex"].astype("object")
    log_feature(
        "clin_sex",
        "sex",
        "clinical",
        "kept",
        "categorical",
        int(out["clin_sex"].isna().sum()),
        0,
        "Pre-treatment biological sex known at time zero.",
    )

    out["clin_smoking_status"] = clin_raw["smoking_status"].astype("object")
    log_feature(
        "clin_smoking_status",
        "smoking_status",
        "clinical",
        "kept",
        "categorical",
        int(out["clin_smoking_status"].isna().sum()),
        0,
        "Baseline smoking history recorded at pre-treatment workup; 16 unrecorded values kept as true NaN.",
    )

    out["clin_primarily_metastasis"] = clin_raw["primarily_metastasis"].astype("object")
    log_feature(
        "clin_primarily_metastasis",
        "primarily_metastasis",
        "clinical",
        "kept",
        "categorical",
        int(out["clin_primarily_metastasis"].isna().sum()),
        0,
        "Distant metastasis status at initial presentation prior to surgery; 24 unrecorded values kept as true NaN.",
    )

    out["clin_days_to_first_treatment"] = clin_raw["days_to_first_treatment"].astype("float64")
    log_feature(
        "clin_days_to_first_treatment",
        "days_to_first_treatment",
        "clinical",
        "kept",
        "numeric",
        int(out["clin_days_to_first_treatment"].isna().sum()),
        0,
        "Waiting interval (days) from initial diagnosis to time zero (surgery), known exactly at time zero.",
    )

    # Dropped clinical fields (every raw clinical column accounted for)
    dropped_clinical_reasons = {
        "year_of_initial_diagnosis": "Explicitly excluded per F3 instruction (calendar year / cohort era artifact).",
        "first_treatment_intent": "Zero variance across cohort ('curative' for all 763/763 patients).",
        "first_treatment_modality": "Zero variance across cohort ('local surgery' for all 763/763 patients; defines time zero).",
        "adjuvant_treatment_intent": "Excluded per F3: adjuvant therapy field determined/administered after time zero (surgery).",
        "adjuvant_radiotherapy": "Excluded per F3: adjuvant radiotherapy administered after time zero (surgery).",
        "adjuvant_radiotherapy_modality": "Excluded per F3: adjuvant radiotherapy modality administered after time zero (surgery).",
        "adjuvant_systemic_therapy": "Excluded per F3: adjuvant systemic therapy administered after time zero (surgery).",
        "adjuvant_systemic_therapy_modality": "Excluded per F3: adjuvant systemic therapy modality administered after time zero (surgery).",
        "adjuvant_radiochemotherapy": "Excluded per F3: adjuvant radiochemotherapy administered after time zero (surgery).",
        "survival_status": "Excluded as covariate: post-time-zero outcome variable (used to define os_event target).",
        "survival_status_with_cause": "Excluded as covariate: post-time-zero cause-of-death outcome variable.",
        "days_to_last_information": "Excluded as covariate: post-time-zero follow-up duration (used to define os_time_days target).",
        "recurrence": "Excluded as covariate: post-time-zero locoregional recurrence outcome.",
        "days_to_recurrence": "Excluded as covariate: post-time-zero time to recurrence.",
    }
    for raw_c in clin_raw.columns:
        if raw_c in ("patient_id", "age_at_initial_diagnosis", "sex", "smoking_status", "primarily_metastasis", "days_to_first_treatment"):
            continue
        reason = dropped_clinical_reasons.get(
            raw_c,
            f"Excluded per F3: post-time-zero disease progression/metastasis follow-up field ({raw_c}).",
        )
        log_feature(
            f"clin_{raw_c}",
            raw_c,
            "clinical",
            "dropped",
            "dropped",
            int(clin_raw[raw_c].isna().sum()),
            0,
            reason,
        )

    # --- 2. PATHOLOGICAL FIELDS (all 17 measured on the primary surgical specimen at time zero) ---
    is_cup = patho_raw["primary_tumor_site"] == "CUP"
    no_ln_resected = patho_raw["number_of_resected_lymph_nodes"] == 0
    pos_ln_zero = patho_raw["number_of_positive_lymph_nodes"] == 0

    # 2.1 primary_tumor_site
    out["patho_primary_tumor_site"] = patho_raw["primary_tumor_site"].astype("object")
    log_feature(
        "patho_primary_tumor_site",
        "primary_tumor_site",
        "pathological",
        "kept",
        "categorical",
        0,
        0,
        "Anatomical primary site known at surgery (time zero).",
    )

    # 2.2 histologic_type
    out["patho_histologic_type"] = patho_raw["histologic_type"].astype("object")
    log_feature(
        "patho_histologic_type",
        "histologic_type",
        "pathological",
        "kept",
        "categorical",
        int(out["patho_histologic_type"].isna().sum()),
        0,
        "Histologic subtype from surgical pathology at time zero; 20 unrecorded values kept as true NaN.",
    )

    # 2.3 pT_stage: CUP ('TX', n=2) -> 'not_applicable'; non-CUP 'TX' (n=2) -> true NaN
    pt_s = patho_raw["pT_stage"].astype("object").copy()
    pt_s = np.where(is_cup & (pt_s == "TX"), "not_applicable", np.where(pt_s == "TX", np.nan, pt_s))
    out["patho_pT_stage"] = pd.Series(pt_s, dtype="object")
    log_feature(
        "patho_pT_stage",
        "pT_stage",
        "pathological",
        "kept",
        "categorical",
        int(out["patho_pT_stage"].isna().sum()),
        int((out["patho_pT_stage"] == "not_applicable").sum()),
        "Pathological T stage at surgery; 2 CUP cases ('TX', no primary tumor) coded 'not_applicable'; 2 non-CUP 'TX' kept as true NaN.",
    )

    # 2.4 pN_stage: 152/152 'NX' have number_of_resected_lymph_nodes == 0 -> 'not_applicable'
    pn_s = patho_raw["pN_stage"].astype("object").copy()
    pn_s = np.where(no_ln_resected & (pn_s == "NX"), "not_applicable", np.where(pn_s == "NX", np.nan, pn_s))
    out["patho_pN_stage"] = pd.Series(pn_s, dtype="object")
    log_feature(
        "patho_pN_stage",
        "pN_stage",
        "pathological",
        "kept",
        "categorical",
        int(out["patho_pN_stage"].isna().sum()),
        int((out["patho_pN_stage"] == "not_applicable").sum()),
        "Pathological N stage at surgery; all 152 'NX' cases had 0 resected lymph nodes (no neck dissection) -> coded 'not_applicable'.",
    )

    # 2.5 grading: 'hpv_association_p16' (n=141, HPV+ OSCC is ungraded per WHO) -> 'not_applicable'
    grad_s = patho_raw["grading"].replace({"hpv_association_p16": "not_applicable"}).astype("object")
    out["patho_grading"] = grad_s
    log_feature(
        "patho_grading",
        "grading",
        "pathological",
        "kept",
        "categorical",
        int(out["patho_grading"].isna().sum()),
        int((out["patho_grading"] == "not_applicable").sum()),
        "Histologic grade at surgery; 141 HPV+ oropharyngeal carcinomas are structurally ungraded per WHO rules -> coded 'not_applicable'.",
    )

    # 2.6 hpv_association_p16: non-oropharyngeal 'not_tested' (n=430) -> 'not_applicable'; Oropharynx 'not_tested' (n=1) -> true NaN
    is_oro = patho_raw["primary_tumor_site"] == "Oropharynx"
    hpv_s = patho_raw["hpv_association_p16"].astype("object").copy()
    hpv_s = np.where((~is_oro) & (hpv_s == "not_tested"), "not_applicable", np.where(hpv_s == "not_tested", np.nan, hpv_s))
    out["patho_hpv_association_p16"] = pd.Series(hpv_s, dtype="object")
    log_feature(
        "patho_hpv_association_p16",
        "hpv_association_p16",
        "pathological",
        "kept",
        "categorical",
        int(out["patho_hpv_association_p16"].isna().sum()),
        int((out["patho_hpv_association_p16"] == "not_applicable").sum()),
        "p16 HPV status at surgery; per HANCOCK dictionary only oropharyngeal tumors are routinely tested (430 non-oropharynx 'not_tested' -> 'not_applicable'; 1 untested Oropharynx -> true NaN).",
    )

    # 2.7 number_of_resected_lymph_nodes
    out["patho_number_of_resected_lymph_nodes"] = patho_raw["number_of_resected_lymph_nodes"].astype("float64")
    log_feature(
        "patho_number_of_resected_lymph_nodes",
        "number_of_resected_lymph_nodes",
        "pathological",
        "kept",
        "numeric",
        int(out["patho_number_of_resected_lymph_nodes"].isna().sum()),
        0,
        "Count of resected lymph nodes at surgery (0 when no neck dissection was performed).",
    )

    # 2.8 number_of_positive_lymph_nodes: when 0 nodes were resected (152 patients), resected positive nodes is 0 (paired with patho_pN_stage == 'not_applicable')
    pos_ln = patho_raw["number_of_positive_lymph_nodes"].astype("float64").copy()
    n_pos_ln_struct = int((no_ln_resected & pos_ln.isna()).sum())
    pos_ln = np.where(no_ln_resected & pos_ln.isna(), 0.0, pos_ln)
    out["patho_number_of_positive_lymph_nodes"] = pd.Series(pos_ln, dtype="float64")
    log_feature(
        "patho_number_of_positive_lymph_nodes",
        "number_of_positive_lymph_nodes",
        "pathological",
        "kept",
        "numeric",
        int(out["patho_number_of_positive_lymph_nodes"].isna().sum()),
        n_pos_ln_struct,
        "Count of positive resected lymph nodes at surgery; 152 cases with 0 resected nodes set to 0 resected positive nodes (not missing; 'not_applicable' captured by patho_pN_stage).",
    )

    # 2.9 perinodal_invasion: null when no_ln_resected or pos_ln_zero (349 cases) -> 'not_applicable'; null when pos_ln > 0 (16 cases) -> true NaN
    pni_raw = patho_raw["perinodal_invasion"].astype("object")
    pni_na_mask = pni_raw.isna() & (no_ln_resected | pos_ln_zero)
    pni_clean = np.where(pni_na_mask, "not_applicable", pni_raw)
    out["patho_perinodal_invasion"] = pd.Series(pni_clean, dtype="object")
    log_feature(
        "patho_perinodal_invasion",
        "perinodal_invasion",
        "pathological",
        "kept",
        "categorical",
        int(out["patho_perinodal_invasion"].isna().sum()),
        int((out["patho_perinodal_invasion"] == "not_applicable").sum()),
        "Extranodal extension at surgery; 349 cases with 0 resected or 0 positive lymph nodes coded 'not_applicable'; 16 unrecorded N+ cases kept as true NaN.",
    )

    # 2.10 - 2.13 binary invasion & CIS flags
    for raw_c, desc in [
        ("lymphovascular_invasion_L", "Lymphovascular invasion (L0/L1) on surgical specimen at time zero."),
        ("vascular_invasion_V", "Venous invasion (V0/V1) on surgical specimen at time zero."),
        ("perineural_invasion_Pn", "Perineural invasion (Pn0/Pn1) on surgical specimen at time zero."),
        ("carcinoma_in_situ", "Presence of carcinoma in situ on surgical specimen at time zero."),
    ]:
        col_name = f"patho_{raw_c}"
        out[col_name] = patho_raw[raw_c].astype("object")
        log_feature(col_name, raw_c, "pathological", "kept", "categorical", int(out[col_name].isna().sum()), 0, desc)

    # 2.14 resection_status_carcinoma_in_situ: 'CIS Absent' (471) -> 'not_applicable'
    rcis = patho_raw["resection_status_carcinoma_in_situ"].replace({"CIS Absent": "not_applicable"}).astype("object")
    out["patho_resection_status_carcinoma_in_situ"] = rcis
    log_feature(
        "patho_resection_status_carcinoma_in_situ",
        "resection_status_carcinoma_in_situ",
        "pathological",
        "kept",
        "categorical",
        int(rcis.isna().sum()),
        int((rcis == "not_applicable").sum()),
        "CIS margin status at surgery; 471 'CIS Absent' cases coded as 'not_applicable'.",
    )

    # 2.15 resection_status: CUP 'RX' (1) -> 'not_applicable'; non-CUP 'RX' (24) -> true NaN
    rstat = patho_raw["resection_status"].astype("object").copy()
    rstat = np.where(is_cup & (rstat == "RX"), "not_applicable", np.where(rstat == "RX", np.nan, rstat))
    out["patho_resection_status"] = pd.Series(rstat, dtype="object")
    log_feature(
        "patho_resection_status",
        "resection_status",
        "pathological",
        "kept",
        "categorical",
        int(out["patho_resection_status"].isna().sum()),
        int((out["patho_resection_status"] == "not_applicable").sum()),
        "Primary surgical resection margin status (R0/R1/R2) at time zero; 1 CUP 'RX' coded 'not_applicable'; 24 indeterminate non-CUP 'RX' kept as true NaN.",
    )

    # 2.16 closest_resection_margin_in_cm: '<0.1' parsed as 0.05 cm; 171 nulls kept as true NaN
    out["patho_closest_resection_margin_in_cm"] = patho_raw["closest_resection_margin_in_cm"].map(parse_margin_cm).astype("float64")
    log_feature(
        "patho_closest_resection_margin_in_cm",
        "closest_resection_margin_in_cm",
        "pathological",
        "kept",
        "numeric",
        int(out["patho_closest_resection_margin_in_cm"].isna().sum()),
        0,
        "Closest surgical margin distance (cm) at time zero ('<0.1' cm parsed as 0.05 cm; 171 unrecorded values kept as true NaN).",
    )

    # 2.17 infiltration_depth_in_mm
    out["patho_infiltration_depth_in_mm"] = patho_raw["infiltration_depth_in_mm"].astype("float64")
    log_feature(
        "patho_infiltration_depth_in_mm",
        "infiltration_depth_in_mm",
        "pathological",
        "kept",
        "numeric",
        int(out["patho_infiltration_depth_in_mm"].isna().sum()),
        0,
        "Tumor depth of invasion (mm) on surgical specimen at time zero; 137 unrecorded values kept as true NaN.",
    )

    # --- 3. PRE-TREATMENT BLOOD ANALYTES (38 analytes, all measured 0..14 days before surgery) ---
    for raw_a in analyte_names:
        bcol = analyte_col_map[raw_a]
        out[bcol] = blood_wide[bcol].astype("float64")
        log_feature(
            bcol,
            raw_a,
            "blood",
            "kept",
            "numeric",
            int(out[bcol].isna().sum()),
            0,
            "Pre-operative blood test measured 0 to 14 days before surgery (on or before time zero); unmeasured values kept as true NaN.",
        )

    log_feature(
        "blood_days_before_first_treatment",
        "days_before_first_treatment",
        "blood",
        "dropped",
        "dropped",
        0,
        0,
        "Long-format per-test collection offset (verified in [0, 14] days before surgery for all 22,634 rows), not a patient-level covariate.",
    )

    baseline_feature_cols = [r["feature_name"] for r in manifest_rows if r["status"] == "kept"]

    # --- 4. ENDPOINTS FROM TIME ZERO (SURGERY / FIRST TREATMENT) & SLIDE FLAGS ---
    os_map = {"living": 0, "deceased": 1}
    os_raw_days = (clin_raw["days_to_last_information"] - clin_raw["days_to_first_treatment"]).astype("float64")
    out["os_time_from_treatment_raw_days"] = os_raw_days
    out["os_time_days"] = np.maximum(os_raw_days, 0.5)
    out["os_event"] = clin_raw["survival_status"].map(os_map).astype("int64")
    out["os_cause_detail"] = clin_raw["survival_status_with_cause"].astype("object")

    rec_map = {"no": 0, "yes": 1}
    out["recurrence_event"] = clin_raw["recurrence"].map(rec_map).astype("int64")
    rec_raw_days = np.where(
        out["recurrence_event"] == 1,
        (clin_raw["days_to_recurrence"] - clin_raw["days_to_first_treatment"]).astype("float64"),
        os_raw_days,
    )
    out["recurrence_time_from_treatment_raw_days"] = rec_raw_days
    out["recurrence_time_days"] = np.maximum(rec_raw_days, 0.5)

    prim_wsi = wsi_manifest[wsi_manifest["modality"] == "primary_tumor_wsi"]
    prim_counts = prim_wsi.groupby("patient_id").size()
    out["n_primary_tumor_wsi"] = out["patient_id"].map(prim_counts).fillna(0).astype("int64")
    out["has_wsi"] = out["n_primary_tumor_wsi"] > 0

    manifest_df = pd.DataFrame(manifest_rows)

    cat_cols = [r["feature_name"] for r in manifest_rows if r["status"] == "kept" and r["feature_kind"] == "categorical"]
    num_cols = [r["feature_name"] for r in manifest_rows if r["status"] == "kept" and r["feature_kind"] == "numeric"]

    summary = {
        "time_zero_definition": "Date of surgery / first treatment (first_treatment_modality == 'local surgery' for all 763 patients)",
        "primary_endpoint": {
            "event_col": "os_event",
            "time_col": "os_time_days",
            "n_patients": int(len(out)),
            "n_deaths": int(out["os_event"].sum()),
            "time_days_min_median_max": [
                float(out["os_time_days"].min()),
                float(out["os_time_days"].median()),
                float(out["os_time_days"].max()),
            ],
            "n_same_day_zero_adjusted_to_0_5": int((os_raw_days == 0).sum()),
            "n_negative_raw_os_days": int((os_raw_days < 0).sum()),
        },
        "n_kept_features_total": len(baseline_feature_cols),
        "n_kept_categorical": len(cat_cols),
        "n_kept_numeric": len(num_cols),
        "n_dropped_fields": int((manifest_df["status"] == "dropped").sum()),
        "kept_categorical_features": cat_cols,
        "kept_numeric_features": num_cols,
        "kept_features_with_any_true_missing": int((manifest_df.loc[manifest_df["status"] == "kept", "n_true_missing"] > 0).sum()),
        "kept_features_with_not_applicable_category": manifest_df.loc[
            (manifest_df["status"] == "kept") & (manifest_df["n_not_applicable"] > 0), "feature_name"
        ].tolist(),
    }

    tables_dir = assert_writable_path((paths.data_root if use_default else (eval_root / "data")) / "tables")
    results_dir = assert_writable_path(paths.results_root if use_default else (eval_root / "results"))
    tables_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    out.to_parquet(tables_dir / "hancock_baseline_table.parquet", index=False)
    out.to_csv(tables_dir / "hancock_baseline_table.csv", index=False)
    manifest_df.to_csv(results_dir / "f3_feature_manifest.csv", index=False)
    (results_dir / "f3_baseline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return out, manifest_df, summary


def main() -> None:
    _, _, summary = build_baseline_table(EVAL_ROOT)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
