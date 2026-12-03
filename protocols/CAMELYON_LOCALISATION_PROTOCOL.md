# Pre-Registered Protocol: CAMELYON16 Subset-Attribution Localisation Check (`CAMELYON_LOCALISATION_PROTOCOL.md`)

**Status:** PHASE 1 DRAFT — PROTOCOL, SCRIPTS & SYNTHETIC DRY RUN COMPLETE (ZERO REAL DATA DOWNLOADED OR SCORED)  
**Protocol Date:** 2026-11-30  
**Working Directory:** `D:\Project\Code\Foundation-Model\MIL\PFN\survicmil_eval\camelyon16_localisation`  
**Objective:** Validate whether the subset-based patch contribution method (`mean P(tumour)` of subsets containing tile $i$ minus `mean P(tumour)` of subsets without tile $i$) accurately localises pathologist-annotated metastases on **CAMELYON16**, using the **original synthetic-only ICMIL classification checkpoint** (`icmil_orig/checkpoints/icmil-c5trd795.pt`, zero training on CAMELYON). This validates the **attribution method**, not the survival model.

> **Governance, Isolation & Full-Reporting Commitment:**  
> No real CAMELYON16 slide has been downloaded or scored in Phase 1. `icmil_orig/`, `icmil_surv/`, `SurvICMIL`, `nt-esmil`, and all frozen results (`results/final_protocol_run/`, `results/external_tcga_hnsc_run/`, `results/heatmaps/`) remain untouched. All slides and all metrics—including failures—will be reported verbatim with zero cherry-picking. If any crash occurs during Phase 2 execution, the run will log the failure in `camelyon16_localisation/RUN_LOG.md` and **STOP** for approval.

---

## 0. Novelty Check Against the ICMIL Paper & Official Repository

Checked full text of **Möllers, Sextro, Hense, Dernbach, & Müller (2026), *"In-Context Multiple Instance Learning"*, [`arXiv:2606.06458v2`](https://arxiv.org/abs/2606.06458v2) (08 Sep 2026)** and the official repository **`icmil_orig/`** (git commit `0cc4c6084d27b86c29932d82c93cce6bf414dd91`):

- **Does the ICMIL paper or repo report CAMELYON16 results?** **No** (`0` occurrences of `"camelyon"` in `arXiv:2606.06458v2` and `0` in `icmil_orig/`).
- **Does the ICMIL paper or repo report patch/instance attribution, localisation, or heatmaps?** **No** (`0` occurrences of `"localiz"`, `"localis"`, `"attribution"`, `"explainab"`, `"interpretab"`, `"saliency"` in `arXiv:2606.06458v2`; the single occurrence of `"heatmap"` is solely in Reference [3] — Ciernik et al., 2026, *Beyond attention heatmaps*, cited in §1).
- **Verbatim quotes from `arXiv:2606.06458v2`:**
  - **Section 4.1 (*Benchmarks*):**
    > *"We evaluate on twelve multiple-instance learning benchmarks. Six benchmarks expose a witness label rule (SMIL, Musk1, Musk2, Letters, HEPMASS, RSNA-ICH) and six rely on interactions across instances (Elephant, Fox, Tiger, TCGA, Adjacent Pairs, Pos/Neg). We subsample large benchmarks (e.g. RSNA-ICH, TCGA LUAD-LUSC) and use them to create tasks with approximately 100 bags that fall into the low-sample regime. We apply PCA to the benchmarks whose feature dimension exceeds 25."*
  - **Appendix E (*TCGA LUAD vs. LUSC* — the paper's only histopathology benchmark):**
    > *"A binary lung adenocarcinoma (LUAD) vs. lung squamous cell carcinoma (LUSC) task built from TCGA whole-slide embeddings. Each patient contributes one bag, sampled from a single slide with one tile per patient cohort to prevent slide-level leakage; instances are 1,536-dim UNI2 patch features. Class balance is intentionally imbalanced at 80 LUAD / 20 LUSC patients, and each bag is constructed by sampling K = 10 tiles uniformly without replacement from the chosen slide... Features are reduced to d = 25 with PCA fit per split on the training bags."*
  - Confirmed in `icmil_orig/icmil/reproduce.py:44–64` and `icmil_orig/icmil/artifacts.py:21–33`: the repo evaluates bag-level AUROC on those 12 tasks (+ TAD and scRNA-seq), with no CAMELYON16 dataset and no instance-attribution or heatmap module.

---

## 1. Fixed Cohort & Annotation Rules

- **Dataset:** Official **CAMELYON16 test set** (`test_001.tif` through `test_130.tif`).
  - Official organisers already removed duplicate **`test_049`** (leaving `129` `.tif` files on AWS Open Data).
  - Exclude **`test_114`** (incomplete annotation) per protocol.
  - **Final cohort:** **`128` slides** (`48` tumour-positive slides with ASAP XML annotations, `80` normal slides). Slide-level labels read strictly from `evaluation/reference.csv`.
- **Tumour masks from ASAP XML (`make_tile_labels.py`):**
  - Polygons in groups **`_0`** and **`_1`** (`PartOfGroup` in `{"_0", "_1", "tumor", "tumour", "metastases"}`) form the positive tumour union.
  - Polygons in group **`_2`** (`PartOfGroup` in `{"_2", "exclusion", "normal"}`) are subtracted as non-tumour cutouts (`unary_union(pos).difference(unary_union(cut))`).
- **Lesion-size strata (from annotation geometry only, before scoring):**
  - Connected tumour components are measured at level 0 (`largest_lesion_mm = max pairwise convex-hull vertex distance × mpp_l0 / 1000.0`).
  - Strata: **`gt_2mm`** (`largest_lesion_mm > 2.0 mm`, macrometastasis) vs. **`le_2mm`** (`largest_lesion_mm <= 2.0 mm`, micrometastasis / ITC).

---

## 2. Fixed Feature Extraction Settings (`extract_camelyon_uni.py`)

| Setting | Fixed Pre-Specified Value |
| :--- | :--- |
| **Backbone** | Frozen `MahmoodLab/UNI` v1 (`ViT-L/16`, `1024`-d, `init_values=1e-5`, `dynamic_img_size=False`) |
| **Target resolution & tile FOV** | `20×` (`0.50 µm/px`), `256 × 256` px at `0.50 µm/px` (`128.0 × 128.0 µm` FOV), non-overlapping |
| **Exact read level** | OpenSlide level closest to `0.50 µm/px`: `read_level = argmin_L |mpp_l0 * level_downsamples[L] - 0.50|` (level `1` on standard `40×` CAMELYON16 `.tif`); `tile_px_read = round(128.0 / mpp_read)` (`256` px at `0.50 µm/px`), `tile_px_l0 = round(tile_px_read * read_downsample)` |
| **Resize & transform** | `Resize((224, 224), InterpolationMode.BILINEAR) → ToTensor() → Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))` |
| **Tissue mask** | CLAM-style HSV saturation mask (`downsample ≈ 64`, `mthresh=7`, `sthresh=8`, `close=4`, `min_tissue_area = 0.386 mm²`, `min_hole_area = 0.062 mm²`, `max_n_holes = 8`, `four_pt` contour check + `isWhitePatch(5)` + `isBlackPatch(50)`) |
| **Per-tile artefact fields** | `tissue_fraction` (exact fraction inside binary tissue mask); `pen_ink_flag` (`>= 5%` tile pixels matching fixed HSV blue/green/black/red marker-pen thresholds) |
| **Persistent visual artifacts** | `2,048`-px thumbnail PNG (`<sid>_thumb.png`) and aligned binary tissue mask PNG (`<sid>_mask.png`) saved before deleting each raw `.tif` |
| **Same-slide parity gate** | Extract one CAMELYON16 slide twice independently (`--verify-same-slide`); require **median AND min per-tile cosine similarity `>= 0.999`** before batch extraction |

---

## 3. Fixed Patch Labels (`make_tile_labels.py`)

For every extracted tile $i$ (level-0 box `[x_i, x_i + tile_px_l0] × [y_i, y_i + tile_px_l0]`):
- **`label = 1` (tumour):** `tumour_area_fraction >= 0.50`
- **`label = 0` (normal):** `tumour_area_fraction == 0.0`
- **`label = -1` (excluded):** `0.0 < tumour_area_fraction < 0.50` — excluded from AUROC and Top-8 precision metrics.

---

## 4. Model Input, Context Draws & Patch Contribution (`run_localisation.py`)

- **Frozen model:** Official synthetic-only `icmil_orig` seed **`c5trd795`** (`icmil_orig/checkpoints/icmil-c5trd795.pt`, SHA-256 `4be2e171a8393148c531f2428c505ff20f2bd2c7abd4ab97bf92726a29947340`). Zero gradient updates on CAMELYON16.
- **Input representation (identical to SurvICMIL pipeline):**
  - Slide-level `PCA-25` fitted strictly on the `C = 64` context slides' mean `1024`-d UNI features (zero query statistics; standardized to zero mean and unit variance per context PC).
- **Context draws:**
  - **`5` stratified context draws of `C = 64` slides** (`StratifiedKFold(n_splits=2, shuffle=True, random_state=20261200 + d)` on the `128` slides: each draw splits into two complementary stratified halves of `64` slides preserving the exact `48:80` tumour:normal ratio; half A scores half B and half B scores half A, so **every slide is evaluated on exactly `5` stratified `C = 64` draws and is NEVER in its own context**).
- **Slide score:** Mean `P(tumour) = softmax(logits)[:, 1]` over random `20`-tile subsets, averaged across the `5` draws.
- **Patch contribution:**
  - Within each draw $d$, draw $S_{\text{draw}}(M_s)$ random `20`-tile subsets (without replacement per subset) for slide $s$ (with $M_s$ tiles), paired cyclically across `20` random `20`-tile context views.
  - Per-tile contribution: $\Delta P_i^{(d)} = \overline{P(\text{tumour})}(\text{subsets containing } i) - \overline{P(\text{tumour})}(\text{subsets not containing } i)$.
  - Final per-tile contribution: $\Delta P_i = \frac{1}{5}\sum_{d=0}^{4} \Delta P_i^{(d)}$.
- **Exact subset-count formula (guarantees median tile appearances `>= 200` across the 5 draws):**
  $$S_{\text{total}}(M_s) = \max\!\left(1{,}000,\; 100 \cdot \left\lceil \frac{1.10 \times 200 \times M_s}{20 \times 100} \right\rceil\right), \qquad S_{\text{draw}}(M_s) = \frac{S_{\text{total}}(M_s)}{5}$$
  *(Includes a `+10%` binomial sampling buffer so the empirical median tile appearance count is `>= 200` on 100% of slides; `S_draw` is always even, enabling exact per-slide split-half reliability `Half A` vs. `Half B` averaged across the 5 draws.)*

---

## 5. Fixed Pre-Specified Baselines (`baselines.py`)

| Baseline | Fixed Specification |
| :--- | :--- |
| **Random** | Seeded Gaussian noise `rng.standard_normal(M_s)` (`seed = 100_000 + slide_idx`) |
| **Linear** | L2 logistic regression on mean-pooled `1024`-d UNI features standardized strictly on the `C = 64` context slides of each draw; inner 5-fold stratified CV over `C ∈ {0.01, 0.1, 1.0, 10.0, 100.0}` (`l1_ratios=(0.0,)`, `scoring="roc_auc"`); per-tile score = `w · x_tile_std`, averaged across the `5` draws |
| **ABMIL Attention** | 5-fold stratified CV over the `128` test slides (`cv_seed = 500_000`; query slide NEVER in training); fixed `GatedABMILBinary` (`input_dim=1024`, `d_hidden=128`, `d_attn=64`, `dropout=0.25`, `BCEWithLogitsLoss` with positive class weight `n_neg / n_pos`, `AdamW(lr=5e-4, weight_decay=1e-2)`, `epochs=30`, `train_patch_cap=512`, patch standardization fitted strictly on training fold); per-tile score = full-bag out-of-fold softmax attention weight $a_i$ |

---

## 6. Primary & Secondary Endpoints (Pre-Specified)

All slide-level confidence intervals use **`B = 2,000` slide-level bootstrap resamples** (`BOOT_SEED = 20261201`).

- **Primary endpoint (tumour-positive slides only, `48` slides):**
  - Per-slide tile AUROC (`ΔP_i` vs. `tile_label ∈ {0, 1}`, excluding boundary tiles `-1`).
  - **Success criterion:** **median AUROC `>= 0.80` AND lower 95% CI bound of the mean AUROC `> 0.50`**.
- **Secondary endpoints (all reported in full, zero cherry-picking):**
  1. **Paired AUROC differences:** `ICMIL − Linear` and `ICMIL − ABMIL` with `B = 2,000` slide-bootstrap 95% CIs (`"better"` only if `mean_ci95_low > 0`).
  2. **Lesion-size strata:** `gt_2mm` (`> 2 mm`) vs. `le_2mm` (`<= 2 mm`) separately for ICMIL, Linear, and ABMIL.
  3. **Top-8 precision:** Fraction of the top-8 valid tiles inside the tumour mask vs. the slide's tumour tile fraction (chance level).
  4. **Artefact checks:** Per-slide Spearman correlation between contribution and `tissue_fraction`, and mean `pen_ink_flag` rate among the top-8 tiles.
  5. **Normal slides (`80` slides):** Distribution of `max(ΔP_i)` on normal vs. tumour slides, and slide-level AUROC of `max(ΔP_i)` discriminating tumour vs. normal slides.
  6. **Slide-level ICMIL AUROC:** Reported for transparency only (not a claim).
  7. **Per-slide split-half reliability:** Pearson `r` and Spearman `ρ` per slide.

---

## 7. Download Plan & Disk Space Budget (Phase 2 — NOT Executed Yet)

> **Inventory Note:** `results/camelyon_inventory/INVENTORY.md` was not found in `D:\Project\Code\Foundation-Model\MIL\PFN\survicmil_eval\results\` (nor elsewhere under `D:\Project`). Following Phase 1 rules, drive `E:` was **not** touched. The list below covers the complete `128`-slide CAMELYON16 test cohort from **AWS Open Data (`s3://camelyon-dataset/CAMELYON16/`, public anonymous HTTP/S3, no credentials required)**; if an inventory of pre-existing slides on `E:` is supplied before Phase 2, those slides will be subtracted from the download list and read directly from `E:`.

| Item | Source (`s3://camelyon-dataset/CAMELYON16/`) | Count | Total Download Size | Persistent Disk on `D:` |
| :--- | :--- | ---: | ---: | ---: |
| **Test slides (`.tif`)** | `images/test_001.tif`–`test_130.tif` (excl. `test_049` [absent] & `test_114`) | `128` | **`218.83 GB`** (`0.45`–`3.67 GB`/slide, median `1.66 GB`) | **`0 GB`** (deleted immediately after extraction & QC) |
| **Tumour XML annotations** | `annotations/test_*.xml` (excl. `test_114.xml`) | `48` | **`21.17 MB`** | **`21.17 MB`** (kept) |
| **Reference labels** | `evaluation/reference.csv` | `1` | **`12.2 KB`** | **`12.2 KB`** (kept) |
| **Extracted UNI `.h5` features** | Generated by `extract_camelyon_uni.py` (`~4,000` tiles/slide avg) | `128` | — | **`~2.0–3.0 GB`** (kept) |
| **Thumbnails & tissue masks** | Generated by `extract_camelyon_uni.py` (`2,048` px PNGs) | `256` | — | **`~0.4–0.6 GB`** (kept) |

- **Available disk space on `D:`:** **`273.71 GB` free**.
- **Peak disk usage plan (streamed delete-after-extract):** Download in small batches of **`1`–`5` slides (`~2–15 GB` peak)** into `camelyon16_localisation/tmp_raw/`, extract `.h5` features + `2,048`-px thumbnail + tissue mask, verify non-empty finite features, and **immediately delete each raw `.tif` slide** before downloading the next batch. Peak disk usage on `D:` stays **`< 20 GB`** (leaving `> 250 GB` free at all times), and final persistent storage is **`~3.0–3.6 GB`**.

---

## 8. Cryptographic Hashes (Phase 1 Freeze)

| File | Size (B) | SHA-256 |
| :--- | ---: | :--- |
| `camelyon16_localisation/extract_camelyon_uni.py` | `19,303` | `5bf798181e4b8925df94d495439f559a997ccafea9fa3d0320cb5d3b7c8f55f9` |
| `camelyon16_localisation/make_tile_labels.py` | `9,191` | `660cc8cd8a069b40fcf2d50a3874b023067a4cb395087af9fd5027ab75675d5a` |
| `camelyon16_localisation/baselines.py` | `10,002` | `46816e3a4ce92746e36cbb864e598456bb95f0c72183df9ad4dc0e0d4325bfac` |
| `camelyon16_localisation/run_localisation.py` | `34,202` | `0b727d8e8e03fbdcd3a670bdb3639b8e74f77ad742b1f501bc8608e88604d56d` |
| `icmil_orig/checkpoints/icmil-c5trd795.pt` *(frozen, untouched)* | `33,092,528` | `4be2e171a8393148c531f2428c505ff20f2bd2c7abd4ab97bf92726a29947340` |

*(The SHA-256 of `CAMELYON_LOCALISATION_PROTOCOL.md` itself is computed after finalising this document and recorded in `camelyon16_localisation/SHA256SUMS.txt` and `camelyon16_localisation/RUN_LOG.md`.)*
