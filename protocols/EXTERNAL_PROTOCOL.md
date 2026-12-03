# External Cohort Evaluation Protocol: TCGA-HNSC (`EXTERNAL_PROTOCOL.md`)

**Status:** PRE-REGISTERED DRAFT (Written and Hashed Before Any TCGA-HNSC Data Is Downloaded or Used)
**Protocol Date:** 2026-11-24
**Working Directory:** `D:\Project\Code\Foundation-Model\MIL\PFN\survicmil_eval`
**External Cohort:** TCGA-HNSC (The Cancer Genome Atlas — Head and Neck Squamous Cell Carcinoma; diagnostic FFPE H&E primary-tumour WSIs + TCGA-CDR Overall Survival)
**Analysis Scope:** **Slide-only external validation** (no clinical secondary analyses; TCGA-HNSC lacks HANCOCK's 60-feature preoperative blood/pathology table).
**Survival Time Origin:** **Date of initial diagnosis** (`TCGA-CDR` `OS.time`, in days) — explicitly noting the difference from HANCOCK's time origin (**date of surgery / first treatment**).

> **Single-Execution, Freeze, Rule 12 & Full-Reporting Commitment:**
> No TCGA-HNSC slide, feature bag, or survival outcome has been downloaded, inspected, or used prior to this protocol. Following **Rule 12** (`LESSONS.md`), both the extraction/sanity-check script ([`evaluation/extract_tcga_hnsc_uni.py`](file:///D:/Project/Code/Foundation-Model/MIL/PFN/survicmil_eval/evaluation/extract_tcga_hnsc_uni.py)) and the final evaluation script ([`evaluation/run_external_tcga_hnsc.py`](file:///D:/Project/Code/Foundation-Model/MIL/PFN/survicmil_eval/evaluation/run_external_tcga_hnsc.py)) are written and SHA-256 hashed **before** approval. Once approved and features pass the pre-defined sanity check, the external evaluation will be run **exactly once**. If any crash occurs during execution, the run will **log and stop** for user approval before resuming. **No model, checkpoint, feature representation, hyperparameter grid, time-grid rule, seed, primary endpoint, or decision rule will change after execution, and all results—including negative ones—will be reported in full.**

---

## 1. Pre-Registered Primary Endpoint & Decision Rules (Identical to `PROTOCOL.md`)

### 1.1 Main Claim (Slide-Only External Generalization)
- **Evaluated method:** Frozen `SurvivalICMIL`, step-`4,000` checkpoint (`icmil_surv/workdir/phase4b_checkpoints/checkpoint_step_0004000.pt`, SHA-256 `6b6d526b909360f0ecc46692733e500c4a77d80426d1a2d607890c7a4b6a5e90`), using context-only `slide-PCA25` with `ens50x20` (`50` random `20`-patch subsets per slide, scalar risk and survival curves averaged across subsets; zero per-draw training).
- **Comparators (all 9 Part A / `PROTOCOL.md` slide-only baselines, each trained and inner-CV tuned strictly on the `C` TCGA-HNSC context patients of each draw):**
  `ridge_cox_c16`, `abmil_cox`, `clam_cox`, `dsmil_cox`, `transmil_cox`, `nnmil_cox`, `rsf_c16`, `sic_c16`, `survivalpfn_c16`.
- **Clinical secondary analyses:** **Not included (slide-only external validation).**

### 1.2 Single Primary Endpoint & Pre-Specified Decision Rules
- **Single primary endpoint:** Paired difference in **Uno IPCW C-index** (`SurvivalICMIL − ridge_cox_c16`), **averaged over context sizes `C ∈ {50, 100, 200}`** (`20` draws per size = `60` draws total, equal weight `1/3` per `C`), with a **`B = 2,000` patient-level bootstrap 95% confidence interval** resampling the TCGA-HNSC patients:
  $$\Delta_{\text{Uno}} = \frac{1}{3}\sum_{C \in \{50, 100, 200\}} \Big(\overline{\text{Uno C}}_{\text{SurvivalICMIL}}(C) - \overline{\text{Uno C}}_{\text{ridge\_cox\_c16}}(C)\Big)$$
- **Decision rules — Uno IPCW C-index (`SurvivalICMIL − ridge_cox_c16`):**
  - **Superior:** lower 95% CI limit **`> 0`**.
  - **Non-inferior:** lower 95% CI limit **`> -0.03`** (and `<= 0`).
  - **Inconclusive:** otherwise (lower 95% CI limit `<= -0.03`).
- **Decision rules — IBS (`SurvivalICMIL − ridge_cox_c16`, lower is better):**
  - **Superior:** upper 95% CI limit **`< 0`**.
  - **Non-inferior:** upper 95% CI limit **`< +0.01`** (and `>= 0`).
  - **Inconclusive:** otherwise (upper 95% CI limit `>= +0.01`).

### 1.3 Secondary Analyses & Exploratory Heatmap Plan (Reported in Full Whatever the Result)
All other comparisons are secondary and will be reported in full with `B = 2,000` patient-bootstrap 95% CIs:
1. **Per-context-size slide-only comparisons (`C = 50`, `C = 100`, `C = 200` separately) and pooled averages** for all 10 slide-only models and all 9 paired comparisons (`SurvivalICMIL − X`).
2. **Low-context regime (`C = 20` and `C = 30`, `20` event-stratified draws each):** Evaluates `SurvivalICMIL` versus `ridge_cox_c16`, `abmil_cox`, `sic_c16`, and `survivalpfn_c16` in the ultra-small-cohort regime (`draw_split_seed = 20279000 + C * 100 + d`, `draw_seed = 40000 + C * 100 + d`), testing whether frozen in-context MIL maintains calibration and discrimination against both supervised baselines and tabular survival PFNs when only `~8–14` events are available. *(Note: at `C = 20 < 26`, context-only `slide-PCA25` fits `k_eff = min(25, C - 1) = 19` context PCs and zero-pads the remaining `6` dimensions to `25`, using zero query statistics; for `C >= 30`, the exact `25`-PC `fit_context_slide_pca25_affine` transform is used.)*
3. **Stability across draws:** Report inter-draw standard deviation and interquartile range (IQR) of Uno C-index and IBS across the `20` draws per `C`, plus patient-level risk-rank stability (mean pairwise Spearman correlation across draws for patients appearing in multiple query sets).
4. **Calibration curves at `2` and `5` years (`730` and `1,825` days):** Compare predicted survival probabilities $S(t)$ (binned into deciles/quintiles) against Kaplan–Meier observed survival at $t = 730$ days and $t = 1,825$ days, reporting calibration slope, intercept-in-the-large, and ECE.
5. **Shuffle sanity checks:** `ctx_label_shuffle`, `query_bag_shuffle`, and `Spearman(risk_normal, risk_ctx_shuffled)` on every draw for `SurvivalICMIL`.
6. **Exploratory heatmap plan (post-hoc interpretability, clearly labeled exploratory):** Using the pre-saved `2,048`-px slide thumbnails (`thumbnails/<patient_id>_thumb.png`), binary tissue masks (`thumbnails/<patient_id>_mask.png`), level-0-to-thumbnail scale factors (`level0_to_thumb_scale_x/y`), and tile `coords` stored in each `.h5` bag, generate patch-level risk-contribution heatmaps for representative high-risk and low-risk TCGA-HNSC slides (via occlusion / leave-one-patch-out or patch-subset risk attribution under frozen `SurvivalICMIL`) overlaid on the H&E thumbnail inside the tissue mask for qualitative pathology inspection.

---

## 2. Extraction Pipeline (Exact Match to HANCOCK CLAM + UNI)

### 2.1 Published Feature Check
No published `UNI` v1 (`ViT-L/16`, `1024`-d) features for TCGA-HNSC matching HANCOCK's encoder and `~248 × 248 µm` FOV with a usable licence were found. Public Hugging Face datasets (`MahmoodLab/UNI2-h-features`, `sofieneb/uni2h_features`, `W8Yi/tcga-wsi-uni2h-features`) use **`UNI2-h` (`1536`-d ViT-H/14)** at `256 × 256` px / `20×` (`~128 µm`). Therefore, we extract `UNI` v1 ourselves via [`evaluation/extract_tcga_hnsc_uni.py`](file:///D:/Project/Code/Foundation-Model/MIL/PFN/survicmil_eval/evaluation/extract_tcga_hnsc_uni.py).

### 2.2 Parameter-by-Parameter Comparison: HANCOCK vs. TCGA-HNSC

> **Protocol Amendment (`2026-11-25`, before any outcome inspection):**
> An earlier draft of this section assumed HANCOCK slides were scanned at `0.1212 µm/px` (`2048 px = 248.2 µm`) and resized to `224 × 224` px at pyramid level `1`. Shard 1 under those assumed settings triggered the pre-registered sanity-check stop gate (`Pearson r = 0.4481 < 0.85`). Direct end-to-end verification on HANCOCK's own CUP slide (`PrimaryTumor_HE_484.svs` vs. published `PrimaryTumor_HE_484.h5`, image features + coordinates only, zero outcomes seen) revealed the true HANCOCK settings: `0.242591 µm/px` (`40×`), **`2,048 × 2,048` px at level `0` = `496.8 × 496.8 µm`**, resized `BILINEAR` to **`448 × 448` px** (`28 × 28` ViT tokens via `dynamic_img_size=True`), with CLAM contour bounding-box grid origin. Under these confirmed settings, our script reproduced **`784 / 894` (`87.70%`)** of HANCOCK's exact `(x, y)` coordinates with **median per-tile cosine `0.999925`** (`5th pct = 0.999573`, slide-mean Pearson `r = 0.999880`).
> *(Note on HANCOCK scan resolution: HANCOCK's `.h5` files have empty HDF5 attributes `hf.attrs = {}`. The monocentric Erlangen HANCOCK cohort was scanned on a 3DHISTECH Pannoramic 1000 at `40×` (`~0.2426 µm/px`); only `PrimaryTumor_HE_484.svs` has been directly inspected by OpenSlide on disk, so other HANCOCK slides are likely `0.2426 µm/px` from the same scanner.)*

| Pipeline Step | Status | HANCOCK (`WSI_UNI_encodings.zip`, CLAM + UNI) | TCGA-HNSC (`extract_tcga_hnsc_uni.py`) | Difference & Justification |
| :--- | :--- | :--- | :--- | :--- |
| **Tissue segmentation** | **ASSUMED (CLAM default; confirmed `87.7%` coord overlap on CUP)** | CLAM `create_patches_fp.py` default: HSV saturation on `downsample≈64` thumbnail, `mthresh=7`, `sthresh=8` (`use_otsu=False`), `close=4` | Identical: HSV saturation on `best_level_for_downsample(64)`, `mthresh=7`, `sthresh=8`, `close=4` | Exact match |
| **Contour area filtering** | **ASSUMED (CLAM default; physical-area matched)** | CLAM default `a_t=100`, `a_h=16`, `max_n_holes=8` (at `0.242591 µm/px` and `512`-px ref patch: `1.543 mm²` tissue, `0.247 mm²` hole) | Physical-area matched: `min_tissue_area = 1.543 mm²`, `min_hole_area = 0.247 mm²`, `max_n_holes = 8` | Scaled to physical `mm²` across TCGA MPP (`0.25`/`0.50`) |
| **Grid origin & tile filtering** | **CONFIRMED** (`PrimaryTumor_HE_484.h5`: `784 / 894` exact `(x, y)` matches) | CLAM contour bounding-box origin `(bx, by)`, non-overlapping stride, `four_pt` contour check + `isWhitePatch(5)` + `isBlackPatch(50)` | Identical | Exact match |
| **Physical FOV & tile size (level 0)** | **CONFIRMED** (`PrimaryTumor_HE_484.svs` `mpp=0.242591`, `coords` stride `2048` → `496.83 µm`, `med_cos=0.999925`) | `2,048 × 2,048` px at `0.242591 µm/px` (`496.8 × 496.8 µm`), non-overlapping | `tile_px_l0 = round(496.8 / mpp_l0)` from each slide's own header: **`1,987 × 1,987` px** at `0.25 µm/px` (`40×`), **`994 × 994` px** at `0.50 µm/px` (`20×`) | Adjusted in pixels strictly to preserve HANCOCK's `496.8 × 496.8 µm` physical FOV |
| **Pyramid level read** | **CONFIRMED** (`PrimaryTumor_HE_484.svs`: level `0` `med_cos=0.999925` vs. level `1` `0.94940`) | OpenSlide **level `0`** (`tile_px_l0 × tile_px_l0`) | OpenSlide **level `0`** (`tile_px_l0 × tile_px_l0`) | Exact match |
| **Resize method & input size** | **CONFIRMED** (`PrimaryTumor_HE_484.svs`: `Resize(448, BILINEAR)` `med_cos=0.999925` vs. `224` `0.56442`) | `transforms.Resize((448, 448), interpolation=InterpolationMode.BILINEAR)` | Identical (`448 × 448` px, `28 × 28` ViT tokens) | Exact match |
| **Colour / stain normalisation** | **CONFIRMED** (`PrimaryTumor_HE_484.svs`: raw H&E `med_cos=0.999925`) | **None** (raw H&E; no Macenko/Reinhard) | **None** (raw H&E) | Exact match |
| **UNI image transform** | **CONFIRMED** (`PrimaryTumor_HE_484.svs`: `med_cos=0.999925`) | `Resize((448, 448), BILINEAR) → ToTensor() → Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))` | Identical | Exact match |
| **UNI backbone & dim** | **CONFIRMED** (`PrimaryTumor_HE_484.h5`: `shape=(894, 1024)`, `med_cos=0.999925`) | `MahmoodLab/UNI` (`ViT-L/16`, `1024`-d, `init_values=1e-5`, `dynamic_img_size=True`) | Identical; `HF_TOKEN` read from `os.environ` or local HF cache (never written to any file or log) | Exact match |

---

## 3. Fixed Inclusion & Exclusion Rules (Before Download)

Applied strictly in order before any outcome inspection:

| Step | Fixed Rule | Expected Patient Count After Rule |
| :---: | :--- | :---: |
| 1 | GDC `TCGA-HNSC` diagnostic FFPE primary solid-tumour slides (`-01Z-00-DX*.svs`, `experimental_strategy == "Diagnostic Slide"`, `data_format == "SVS"`); frozen slides (`-TS*`, `-BS*`) excluded | `~472` unique patients (`~485–495` slides) |
| 2 | **One primary slide per patient:** deterministic lowest `DX#` (`DX1`, then `DX2`, ...; tie-break lexicographically by GDC `file_name`) | `~472` patients (`1` slide each) |
| 3 | **Valid scan resolution:** finite OpenSlide `mpp-x` and `mpp-y` in `[0.10, 1.00] µm/px` with aspect ratio `|mpp_x / mpp_y - 1| <= 0.05` | `~465–470` patients |
| 4 | **Minimum tissue tiles:** **`>= 20` tissue tiles** passing CLAM segmentation + white/black artifact filter (matches `SurvivalICMIL`'s `20`-instance bag size without replacement) | `~460–468` patients |
| 5 | **TCGA-CDR Overall Survival:** non-missing `OS ∈ {0, 1}` and `OS.time > 0` days (origin = initial diagnosis) | **`~445–460` patients** (typically **`~450`**, **`~185–200` deaths**, `~41–43%`) |

---

## 4. Download Tool, Sharded Disk Plan & Time Estimate

- **Download tool:** Official **GDC Data Transfer Tool (`gdc-client`)** with a deterministic GDC manifest (`gdc_manifest_tcga_hnsc.txt` queried from GDC REST API), split into **25-slide shard manifests** (`~19` shards) with built-in MD5 verification.
- **Disk budget on `D:` (`385.61 GB` free):** Total raw `.svs` size is `~270–380 GB`. Each 25-slide shard uses **`~21 GB`** peak (`< 30 GB`), leaving `> 350 GB` free. Each shard is extracted to `.h5` (`~2–4 GB` total persistent) and its 25 `.svs` files are immediately deleted before downloading the next shard.
- **Estimated wall-clock time:**
  - Download (`~270–380 GB` via `gdc-client`): **`~1.0–2.1 hours`** at `50–100 MB/s` (`~3.8–5.3 hours` at `20 MB/s`).
  - Feature extraction (RTX 3080 Ti, `bf16` batch `128`): **`~1.5–2.5 hours`**.
  - Total end-to-end extraction: **`~2.5–4.5 hours`** (at `50–100 MB/s`).

---

## 5. Post-Extraction Feature Sanity Check & Per-Shard Stop Gates

> **Protocol Amendment (`2026-11-25`, zero survival outcomes seen):**
> The initial draft included a cross-cohort global-mean correlation gate (`r >= 0.85` vs. HANCOCK dev) set without reference data. After same-slide verification on HANCOCK CUP (`PrimaryTumor_HE_484.svs`) passed at **`median cosine = 0.999925`** (`5th pct = 0.999573`), Shard 1 (`25` slides, `24` from single site `TCGA-BA`) showed per-feature std correlation `r = 0.9073` vs. HANCOCK dev while global-mean correlation was `0.5548` due to scanner/site mean shift (Aperio vs. Erlangen 3DHISTECH). Accordingly, the global-mean correlation gate is replaced by **CUP same-slide parity (passed: `median cosine = 0.999925`)** plus the automatic per-shard and whole-cohort checks below. No survival outcomes had been seen at the time of this amendment.

Run automatically after every shard (`shard_checks/shard_XX_sanity.json`) and on the full cohort before evaluation, comparing TCGA-HNSC extracted features against **HANCOCK dev (`565` slides, `1,650,520` patches)** reference statistics (`median = 2,917` tiles/slide, `median per-feature std = 1.1031`):
- **Reference-slide parity gate:** HANCOCK CUP `PrimaryTumor_HE_484.svs` vs. published `PrimaryTumor_HE_484.h5`: **PASSED (`median cosine = 0.999925 >= 0.999`, `5th pct = 0.999573`, `784 / 894` exact coords)**.
- **Per-shard & whole-cohort stop gates (amended `2026-11-26`, zero outcomes seen):**
  - *Evidence for `2026-11-26` amendment:* Shard 7 (`20` `TCGA-CV` + `5` `TCGA-CQ` slides, all `25/25 ok`) triggered the initial per-shard `0.85` floor at `std_r = 0.8362` vs. HANCOCK dev, while correlating at `r = 0.8627` against TCGA Shards 1–6 combined (vs. `0.9132–0.9533` among Shards 1–6). Per-slide inspection against HANCOCK dev (`TCGA-CV-5430`: `0.5844`, `TCGA-CV-5966`: `0.5942`, `TCGA-CV-5432`: `0.6306`; median `TCGA-CV-5435`: `0.7443`, `TCGA-CV-5444`: `0.7447`) and visual review of [`external_tcga_hnsc/shard7_inspection_panel.png`](file:///D:/Project/Code/Foundation-Model/MIL/PFN/survicmil_eval/external_tcga_hnsc/shard7_inspection_panel.png) confirmed clean FFPE tissue with site-related H&E stain variation and no extraction error. **`TCGA-CV-5966` (peripheral tissue fold at bottom-left edge) is explicitly kept with no exclusion**, since no tissue-fold exclusion rule was set in advance.
  - *Reference stats file (on `D:`, no `E:` needed during extraction):* `external_tcga_hnsc/reference_stats/hancock_dev_uni_ref_stats.npz` (`21,660` B, SHA-256 `a5c0544d78e0eb9b560b30a855cf9214dd6d3d2070bd84be4d5f94c2a7f6d3fb`, HANCOCK dev `565` slides per-feature mean/std/counts only).
  1. **Per-shard feature spread parity (gross-failure check):** Stop only if per-shard `std_r` vs. HANCOCK dev **`< 0.75`**.
  2. **Whole-cohort feature spread parity:** Report `std_r` vs. HANCOCK dev; **`< 0.85`** triggers user review (not an automatic exclusion).
  3. **Tile-count sanity:** Median tiles/slide within **`[100, 15,000]`**.
  4. **Numerical integrity:** **`0`** non-finite bags (`NaN`/`Inf`) and **`0`** zero-variance feature dimensions.
  5. **QC pass rate:** **`< 10%`** of slides failing QC (`qc_fail_rate < 0.10`).

---

## 6. Evaluation Design, Seeds & Cryptographic Hashes

- **Context/query draws:** `C ∈ {50, 100, 200}` × `20` event-stratified draws (`60` draws total) drawn from TCGA-HNSC itself; queries are the remaining `N - C` TCGA-HNSC patients. Identical time grid (`baselines/metrics.py`), PCA rules (`slide-PCA25 ens50x20`, `slide-PCA16`), baseline inner-CV grids (`PROTOCOL.md` Section 5), and `B = 2,000` patient-level bootstrap resampling the `N` TCGA-HNSC patients.
- **Frozen seeds:**
  - Split: `20279000 + C * 100 + d`; PCA/inner-CV: `40000 + C * 100 + d`; `ens50x20`: `base = 20278000 + C * 100 + d`, `p_seed = base * 10_007 + (crc32(pid) % 99_991) * 31 + p_idx`; Shuffles: `ctx_label = 950_000 + C * 100 + d`, `query_bag = 960_000 + C * 100 + d`; Bootstrap (`B = 2,000`): single `3_000_000 + model_idx * 1000 + C` (avg `C = 0`), paired `3_100_000 + pair_idx * 1000 + C` (avg `3_200_000 + pair_idx * 1000`).

### 6.1 Phase 5 Scripts & Curated Inputs (Hashed Before External Evaluation — Rule 12)
| Artifact | Size (B) | SHA-256 |
| :--- | ---: | :--- |
| `evaluation/extract_tcga_hnsc_uni.py` | `34,367` | `e1ed02bec3922ef13432c16a8c1f9f95c15eab206d0efc1c76dc75dbab57ebdb` |
| `evaluation/run_external_tcga_hnsc.py` | `53,551` | `3899d6e53ceeaca58dae47dc0332612d5356a565e6f04f4f6df060e7fa3f8891` |
| `external_tcga_hnsc/tcga_hnsc_curated_manifest.csv` | `106,840` | `8a4e514ce6114b50d61968b245799d749defb1f1ad7a8d52efdcd796c8950c82` |
| `external_tcga_hnsc/reference_stats/hancock_dev_uni_ref_stats.npz` | `21,660` | `a5c0544d78e0eb9b560b30a855cf9214dd6d3d2070bd84be4d5f94c2a7f6d3fb` |

### 6.2 Frozen Model Checkpoint & Core Code Hashes (Identical to `PROTOCOL.md`)
| Artifact | Size (B) | SHA-256 / Git Commit |
| :--- | ---: | :--- |
| `icmil_surv/workdir/phase4b_checkpoints/checkpoint_step_0004000.pt` | `100,849,067` | `6b6d526b909360f0ecc46692733e500c4a77d80426d1a2d607890c7a4b6a5e90` |
| `icmil_surv/icmil/survival_model.py` | `17,644` | `26539230c2b0790c4476dd8bd8901c7bd7ddb1e9e84d43bf4fb70c24553ad2d5` |
| `icmil_surv/icmil/train_surv.py` | `38,243` | `2d02905874918afc23d585b7d31b323c36486c174e722828028bcab4efe32f56` |
| `baselines/metrics.py` | `16,197` | `6173f0ab50618a701ae36abd41a1ff663be06ea605df904eddc3d7db02e4c5d9` |
| `baselines/preprocessing.py` | `15,514` | `4350d11eba813802f0f5ac0209a2d6582e5487c4ba245227f933b3cafd4a6c15` |
| `baselines/models.py` | `13,622` | `d5f7416e7c52eab884d1fd573e077d690f8c20891c62e7b13e9429c0aec76894` |
| `baselines/abmil.py` | `13,497` | `e67913b0dae8ae20500256298f03c9db92b6a02e3d312896643c31dd44405157` |
| `baselines/mil_cox_models.py` | `29,482` | `74b5698f21a1870f4ae8cd816627ff19b06df2d9298171e678b7bc60600d7948` |
| `diagnostics/run_phase4b_part1_slide_pca.py` | `35,830` | `9972f42e2ebab79a5c876c05d20480e61f5df226121c780554eb982ade66e7a6` |
| `icmil_orig` (`github.com/injurise/ICMIL`) | git HEAD | `0cc4c6084d27b86c29932d82c93cce6bf414dd91` |
| `nnmil_orig` (`github.com/Luoxd1996/nnMIL`) | git HEAD | `e92e8a0cf72dc1beb2a5915e27ca128af45fcb40` |

---

## 7. Execution & Governance Rules

1. **Pre-evaluation verification:** Verify all hashes above byte-for-byte, confirm `extract_tcga_hnsc_uni.py sanity-check` passes with zero serious-mismatch flags, and report exact curated TCGA-HNSC cohort counts (`n_patients`, `n_deaths`) before running predictions.
2. **Crash-stop rule (Rule 12):** If any crash occurs during execution, stop immediately, write `RUN_LOG.md`, and obtain explicit user approval before editing or resuming.
3. **Single execution & full reporting:** Run once; report the primary endpoint with its decision (`Superior` / `Non-inferior` / `Inconclusive`), all secondary comparisons, and both shuffle checks verbatim regardless of outcome.
