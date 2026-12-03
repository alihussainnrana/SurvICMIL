# Pre-Specified Exploratory Protocol: Spatial Alignment of `SurvivalICMIL` & `ABMIL` Patch Attributions with AI-Derived TIL Maps (`HEATMAP_TIL_PROTOCOL.md`)

**Status:** AMENDED PRE-SPECIFIED EXPLORATORY PROTOCOL — LOCKED BEFORE ANY TIL MAP DOWNLOAD  
**Date:** 2026-11-30  
**Working Directory:** `D:\Project\Code\Foundation-Model\MIL\PFN\survicmil_eval`  
**Output Directory:** `D:\Project\Code\Foundation-Model\MIL\PFN\survicmil_eval\results\heatmap_til`  
**Cohort:** External `TCGA-HNSC` (`C = 200`, `draw = 0`, all `248` query slides; zero survival outcomes used in any TIL test)  
**Master Seed:** `20261201`  

> **EXPLORATORY & AI-DERIVED — NOT PATHOLOGIST GROUND TRUTH:**  
> This analysis is strictly **exploratory** (post-hoc interpretability under `EXTERNAL_PROTOCOL.md` Section 1.3.6) and does **not** alter any frozen survival model, primary endpoint, or evaluation output in `results/final_protocol_run/` or `results/external_tcga_hnsc_run/`. The spatial reference maps (`TCGA-SBU-TIL-Maps`, Stony Brook Inception-V4 2022) are **AI-derived** patch-level probability predictions, **not pathologist ground truth**. Definitive histological interpretation requires blinded pathologist review (prepared separately in `results/heatmaps/blinded_pathologist_review/`). All results—whether supporting, null, or contradicting the hypothesis—will be reported in full.

---

## 1. Reference TIL Dataset Coverage & Technical Specifications

Verified strictly from public NCI Imaging Data Commons (IDC) catalog metadata (`idc-index-data` release `25.0.5`, `2026-10-20`) and DataCite DOI metadata (`10.5281/zenodo.16966286` / `10.5281/zenodo.16966285`), **before downloading any TIL map file**:

| Property | Verified Specification |
| :--- | :--- |
| **Collection / Identifiers** | **`TCGA-SBU-TIL-Maps`** — NCI IDC `analysis_result_id = tcga_sbu_til_maps`; Zenodo concept DOI [`10.5281/zenodo.16966285`](https://doi.org/10.5281/zenodo.16966285) / version record [`10.5281/zenodo.16966286`](https://doi.org/10.5281/zenodo.16966286) |
| **Underlying Algorithm & Relation to TIL-Maps-23** | **`Stony Brook TIL Segmentation Inception-V4 2022`** (harmonized from **Abousamra et al., 2022, *Frontiers in Oncology*, TIL-Maps-23**, covering 23 TCGA cancer types including `tcga_hnsc`). |
| **Licence** | **CC BY 4.0** (`Creative Commons Attribution 4.0 International`, `https://creativecommons.org/licenses/by/4.0/`) |
| **File Format** | Standardized **DICOM Segmentation (`Modality = SEG`, `Explicit VR Little Endian`)**, two series per slide: (1) **`FRACTIONAL`** (`Stony Brook Inception-V4 Fractional TIL Map`, continuous TIL probability scaled `0..MaximumFractionalValue`, **primary**), and (2) **`BINARY`** (`Stony Brook Inception-V4 Binary TIL Map`, **sensitivity**). |
| **Patch Size & Coordinate System** | Uniform grid of **`50 × 50 µm`** patches (`100 × 100` px at `20×` / `0.50 µm/px`; DICOM `PixelSpacing ≈ [0.05, 0.05] mm`) encoded in the DICOM Whole Slide Microscopy `TotalPixelMatrix` / `SlideCoordinateSystem` (`ColumnPositionInTotalImagePixelMatrix`, `RowPositionInTotalImagePixelMatrix`, `PixelSpacing`). |
| **Exact Match to Target Evaluation Set (`C = 200`, Draw 0)** | **`248 / 248` (`100.0%`)** exact slide-barcode match (`ContainerIdentifier`, e.g., `TCGA-4P-AA8J-01Z-00-DX1`) for both `FRACTIONAL` (`~44.5 MB`) and `BINARY` (`~8.0 MB`), stored strictly on `D:` under `external_tcga_hnsc/til_maps_idc/` (`~53 MB` total; zero writes to `E:`). |

---

## 2. Target Slides, Model Attributions & Split-Half Reliability

- **Slides analysed:** All **`248` query slides** of TCGA-HNSC **`C = 200`, `draw = 0`** (`split_seed = 20279000 + 200 × 100 + 0 = 20299000`, `draw_seed = 40000 + 200 × 100 + 0 = 60000`, matching frozen `results/external_tcga_hnsc_run/draw_manifest.csv` byte-for-byte).
- **`SurvivalICMIL` tile contribution (`Δrisk_i`) and split-half reliability (`r_s`):**
  - Frozen `checkpoint_step_0004000.pt` (SHA-256 `6b6d526b909360f0ecc46692733e500c4a77d80426d1a2d607890c7a4b6a5e90`), exact `C = 200, draw = 0` context-only `slide-PCA25` affine projection and deterministic `ens50x20` context subsets (cycled uniformly `s % 50`).
  - **`50,000` random `20`-patch subsets per slide** (`1,000` random `20`-patch subsets per context subset across all `50` context subsets, deterministically seeded from master seed `20261201`).
  - For every tile $i \in \{1, \dots, M_s\}$ of slide $s$:
    $$\Delta\text{risk}_i = \overline{\text{risk}}(\text{subsets containing } i) - \overline{\text{risk}}(\text{subsets not containing } i)$$
    *(Negative $\Delta\text{risk}_i$ indicates lower predicted mortality risk; positive $\Delta\text{risk}_i$ indicates higher predicted mortality risk.)*
  - **Per-slide split-half reliability (`all 248 slides`):** The `50,000` subsets for each slide are split into two balanced, disjoint halves of `25,000` subsets each (`500` subsets per context subset per half: Half A = even replicate index within each context; Half B = odd replicate index within each context). Slide split-half reliability $r_s$ is the Pearson correlation between Half A and Half B tile contributions ($\text{Pearson}(\Delta\text{risk}^{(A)}, \Delta\text{risk}^{(B)})$ across all finite tiles of slide $s$). Spearman-Brown stepped-up reliability $r_{\text{SB}} = 2 r_s / (1 + r_s)$ and split-half Spearman $\rho$ are logged alongside raw $r_s$.
  - **Main vs. reliability sensitivity sets:**
    - **Main analysis:** All evaluable query slides (up to `248`).
    - **Reliability sensitivity analysis:** Restricted to slides with raw split-half Pearson **`r_s >= 0.70`**. Exact slide counts passing and failing `r_s >= 0.70` will be reported.
  - **Parity check:** Slide mean subset risk across `50,000` subsets will be checked against frozen `results/external_tcga_hnsc_run/cache/preds_survival_icmil_step4000.npz["risk_cs200_d0"]`.
- **`ABMIL` tile attention (`a_i`, descriptive comparator only):**
  - Exact `C = 200, draw = 0` `GatedABMILCox` model (`weight_decay = 0.01`, `epochs = 5`, `seed = 60000 × 31 + 999 = 1860999`), verified to `Pearson r >= 0.9999` (`max_abs_diff < 1e-4`) against frozen `results/external_tcga_hnsc_run/cache/preds_abmil_cox.npz["risk_cs200_d0"]`.
  - Per-tile softmax attention weight $a_i \in (0, 1)$ evaluated on 100% of patches per query slide.

---

## 3. Coordinate Alignment, Alignment Gate & Tile Filtering

### 3.1 Reconstruct Full-Slide TIL Map (`FRACTIONAL` Primary, `BINARY` Sensitivity)
- Parse each slide's DICOM-SEG file (`pydicom`), extracting `TotalPixelMatrixRows` ($H_{\text{seg}}$), `TotalPixelMatrixColumns` ($W_{\text{seg}}$), `PixelSpacing` = $(\Delta y_{\text{mm}}, \Delta x_{\text{mm}})$ (converted to microns: $\Delta y_{\mu\text{m}} = 1000\,\Delta y_{\text{mm}}$, $\Delta x_{\mu\text{m}} = 1000\,\Delta x_{\text{mm}}$, nominally `50 µm`), `MaximumFractionalValue` ($V_{\max}$, nominally `255`, or `1` for `BINARY`), `ImageOrientationSlide`, and per-frame `PlanePositionSlideSequence` (`ColumnPositionInTotalImagePixelMatrix`, `RowPositionInTotalImagePixelMatrix`, 1-based).
- Assemble the full `(H_seg, W_seg)` probability array $P_{\text{seg}}[r, c] \in [0, 1]$ (dividing by $V_{\max}$ for `FRACTIONAL`; `{0, 1}` for `BINARY`) together with a boolean scored-frame mask $M_{\text{seg}}[r, c]$ marking pixels belonging to encoded SEG frames.

### 3.2 Pre-Analysis Alignment Gate (Mandatory Stop Gate Before Running Correlations)
1. **Physical size check (all `248` slides):** For every slide (both `FRACTIONAL` and `BINARY`), compute the physical width and height of the DICOM-SEG matrix $(W_{\text{seg}} \cdot \Delta x_{\mu\text{m}}, H_{\text{seg}} \cdot \Delta y_{\mu\text{m}})$ and compare against our OpenSlide level-0 physical dimensions inferred from the saved HDF5 thumbnail scale $(W_{\text{thumb}} / s_x \cdot \text{mpp}_{L0},\; H_{\text{thumb}} / s_y \cdot \text{mpp}_{L0})$. Every slide must satisfy both width ratio and height ratio within **`[0.95, 1.05]` (`±5%`)**, with no axis transposition (`90°` swap).
2. **Visual orientation check (`3` slides saved as individual PNGs):** Generate `3` separate visual alignment verification PNGs (`results/heatmap_til/alignment_check_slide1_<pid>.png`, `..._slide2_<pid>.png`, `..._slide3_<pid>.png`) selected deterministically without inspecting correlations (first 3 non-square aspect-ratio query slides across the cohort so any transpose or flip is immediately obvious). Each PNG shows: (a) H&E thumbnail, (b) saved tissue mask, (c) reconstructed `FRACTIONAL` TIL map $P_{\text{seg}}$ scaled to the thumbnail frame, and (d) direct overlay of $P_{\text{seg}}$ and tissue mask contour on the H&E thumbnail, plus the spatial Dice/overlap between $P_{\text{seg}} > 0$ and the tissue mask in original vs. 180°-rotated / flipped orientations.
3. **Stop rule:** If the physical size gate (`±5%`) fails on any slide OR visual inspection shows flip, transposition, or misalignment, **STOP immediately**, log in `results/heatmap_til/RUN_LOG.md`, and do not run the analysis.

### 3.3 Area-Weighted Mapping onto `496.8 × 496.8 µm` UNI Tiles
- Each UNI tile $i$ in `features_h5/<pid>.h5` has level-0 top-left coordinate $(x_i, y_i)$ and level-0 side length $L_s = \texttt{tile\_px\_l0}$ (`round(496.8 / mpp_l0)`).
- Convert its bounding box to continuous DICOM-SEG pixel coordinates:
  $$c_0 = \frac{x_i \cdot \text{mpp}_{L0}}{\Delta x_{\mu\text{m}}}, \quad c_1 = \frac{(x_i + L_s) \cdot \text{mpp}_{L0}}{\Delta x_{\mu\text{m}}}, \quad r_0 = \frac{y_i \cdot \text{mpp}_{L0}}{\Delta y_{\mu\text{m}}}, \quad r_1 = \frac{(y_i + L_s) \cdot \text{mpp}_{L0}}{\Delta y_{\mu\text{m}}}$$
- Compute the **exact area-weighted mean TIL density** $\text{TIL\_prob}_i$ over all scored DICOM-SEG pixels $(r, c)$ intersecting $[r_0, r_1) \times [c_0, c_1)$:
  $$\text{TIL\_prob}_i = \frac{\sum_{r,c} w_{r,c}\, M_{\text{seg}}[r, c]\, P_{\text{seg}}[r, c]}{\sum_{r,c} w_{r,c}\, M_{\text{seg}}[r, c]}, \quad w_{r,c} = \max(0, \min(r_1, r+1) - \max(r_0, r)) \cdot \max(0, \min(c_1, c+1) - \max(c_0, c))$$
  and tile scored-area coverage $\text{til\_cov}_i = \frac{\sum_{r,c} w_{r,c}\, M_{\text{seg}}[r, c]}{(r_1 - r_0)(c_1 - c_0)}$.

### 3.4 Pre-Specified Tile Filter & Per-Slide Removal Reporting
Every tile $i$ is evaluated against our saved tissue mask (`<pid>_mask.png`) and RGB thumbnail (`<pid>_thumb.png`) using its continuous thumbnail bounding box $[x_i s_x,\; (x_i + L_s) s_x) \times [y_i s_y,\; (y_i + L_s) s_y)$:

1. **Tissue fraction filter:** Compute the exact area-weighted foreground fraction $\text{tissue\_frac}_i \in [0, 1]$ from `<pid>_mask.png > 0`. **Keep tile only if $\text{tissue\_frac}_i \ge 0.50$.**
2. **Pen/ink artefact filter:** Convert `<pid>_thumb.png` from RGB to OpenCV HSV (`H ∈ [0, 179]`, `S ∈ [0, 255]`, `V ∈ [0, 255]`). A pixel is flagged as pen/ink if it matches any of:
   - **Green / cyan / teal marker:** `35 <= H <= 95` AND `S >= 50` AND `V >= 20` AND `G - R >= 15`
   - **Blue marker (calibrated to exclude purple H&E hematoxylin):** `96 <= H <= 118` AND `S >= 110` AND `V >= 25` AND `B - R >= 50` AND `B - G >= 20`
   - **Black / charcoal marker:** `V <= 45`
   
   Compute the area-weighted pen/ink pixel fraction $\text{pen\_frac}_i \in [0, 1]$ within tile $i$. **Threshold:** a tile is flagged (`pen_ink_flag = True`) and **excluded** if **`pen_frac_i >= 0.05` (`5%` of tile area)**. *(Governance note: no prior heatmap artefact audit script existed on disk in `survicmil_eval/`; these exact HSV/RGB thresholds were calibrated strictly on local thumbnails with zero TIL data downloaded and are locked here prior to download.)*
3. **DICOM-SEG coverage & finiteness:** Keep tile only if `til_cov_i >= 0.50` and `Δrisk_i` is finite.
4. **Slide inclusion rule:** A slide $s$ is included in a correlation analysis if it has **`>= 20` kept tiles** and non-zero variance in both variables.
5. **Mandatory reporting:** Report per slide (`til_alignment_per_slide.csv`) and across the cohort (`til_alignment_summary.json`): `n_tiles_total`, `n_removed_tissue_frac`, `n_removed_pen_ink`, `n_removed_til_cov_or_nan`, `n_removed_total`, and `n_tiles_kept`.

---

## 4. Pre-Specified Hypotheses, Negative Controls & Statistical Analysis Plan

All bootstrap intervals use **`B = 10,000` slide-level resamples** with fixed master seed **`20261201`** (percentile 95% CI).

### 4.1 Co-Primary Exploratory Results (`SurvivalICMIL`, `FRACTIONAL` Primary)
- **Directional hypothesis:** Within each slide, tiles with negative `SurvivalICMIL` contribution ($\Delta\text{risk}_i < 0$, lower predicted risk) have higher AI-derived TIL density than tiles with positive contribution ($\Delta\text{risk}_i > 0$, higher predicted risk), i.e., negative within-slide correlation.
- **Co-primary 1 — Plain Spearman:** Per-slide $\rho_s^{\text{ICMIL}} = \text{Spearman}(\Delta\text{risk}_i, \text{TIL\_prob}_i)$ over kept tiles.
- **Co-primary 2 — Partial Spearman controlling for tissue fraction:** Per-slide $\rho_{s,\text{partial}}^{\text{ICMIL}} = \text{PartialSpearman}(\Delta\text{risk}_i, \text{TIL\_prob}_i \mid \text{tissue\_frac}_i)$ over kept tiles, defined as the Pearson correlation of OLS residuals after linearly regressing $\text{rank}(\Delta\text{risk}_i)$ and $\text{rank}(\text{TIL\_prob}_i)$ on $\text{rank}(\text{tissue\_frac}_i)$ (using average ranks for ties; if $\text{Var}(\text{tissue\_frac}_i) = 0$ on a slide's kept tiles, partial Spearman equals plain Spearman).
- **Summaries reported for BOTH co-primary metrics (across all evaluable slides, and in the `split-half r >= 0.70` sensitivity subset):**
  1. Median, mean, IQR (`Q25`–`Q75`), and **fraction of slides with $\rho < 0$**.
  2. Slide-level bootstrap 95% CI (`B = 10,000`, seed `20261201`) for both median and mean.
  3. Two-sided Wilcoxon signed-rank test against $H_0: \text{median}(\rho) = 0$.
  4. Supporting contrast: per-slide $\Delta\text{TIL}_s = \overline{\text{TIL\_prob}}(\Delta\text{risk}_i < 0) - \overline{\text{TIL\_prob}}(\Delta\text{risk}_i > 0)$ with median, mean, and bootstrap 95% CI.

### 4.2 Negative Controls (Null Distributions)
1. **180° within-slide rotation null:**
   - For each slide $s$, rotate the reconstructed DICOM-SEG TIL grid `(P_seg, M_seg)` by **`180°` within the slide frame** (`P_seg[::-1, ::-1]`, `M_seg[::-1, ::-1]`), recompute area-weighted tile $\text{TIL\_prob}_{i,\text{rot180}}$ and coverage on the exact same tile bounding boxes, apply the identical tile filter (`tissue_frac >= 0.50`, `not pen_ink_flag`, `til_cov_rot180 >= 0.50`, finite `Δrisk_i`, `>= 20` valid tiles, non-zero variance), recompute per-slide plain Spearman and partial Spearman (controlling for `tissue_frac`), and summarize identically (median, mean, IQR, fraction `< 0`, `B = 10,000` slide-bootstrap 95% CI, two-sided Wilcoxon `p`, and paired difference `real − rot180` on matched evaluable slides).
2. **Cross-slide rank-matched null (`100` permutations, seeded from `20261201`):**
   - Across the $N_{\text{eval}}$ evaluable slides, generate `100` deterministic derangements $\pi_p$ ($\pi_p(s) \neq s$ for every slide $s$, $p = 1, \dots, 100$).
   - For each slide $s$ and donor slide $s' = \pi_p(s)$, order each slide's kept tiles in their deterministic `(x, y)` coordinate rank order ($k = 0, \dots, n_s - 1$, fractional rank $u_k = (k + 0.5) / n_s$) and pair slide $s$'s tile $k$ with donor slide $s'$'s tile at matching fractional rank $j_k = \min(n_{s'} - 1, \lfloor u_k \cdot n_{s'} \rfloor)$.
   - For each permutation $p$, compute the per-slide plain and partial Spearman correlations (controlling for slide $s$'s `tissue_frac`) across all slides and record the cohort median $\tilde{\rho}_p^{\text{cross}}$.
   - Summarize the `100`-permutation null distribution of cohort medians (median, mean, SD, 2.5th–97.5th percentile, min–max) and report the real cohort median $\rho$ against both the 180° rotation null and the cross-slide null (including empirical permutation p-value `(1 + count(null <= real)) / 101` and two-sided `(1 + count(|null| >= |real|)) / 101`).

### 4.3 Reliability Sensitivity Analysis
- Repeat the co-primary plain Spearman, co-primary partial Spearman, and both negative controls on the subset of query slides with raw split-half Pearson **`r_s >= 0.70`**. Report exact slide counts (`N_ge_070 / N_total`) and full metrics.

### 4.4 Secondary Analyses (Zero Survival Outcomes Used)
1. **Slide-level `SurvivalICMIL` risk vs. slide-mean TIL density (expected direction: negative):**
   - Across all evaluable query slides (`N <= 248`), compute Spearman rank correlation between frozen slide-level `SurvivalICMIL` risk (`preds_survival_icmil_step4000.npz["risk_cs200_d0"]`) and slide-mean post-filter `TIL_prob` (`FRACTIONAL` primary; `BINARY` sensitivity), with a `B = 10,000` slide-bootstrap 95% CI (seed `20261201`) and two-sided p-value.
2. **`BINARY` DICOM-SEG sensitivity:**
   - Repeat the co-primary plain Spearman, co-primary partial Spearman, both negative controls, reliability sensitivity, and slide-level risk vs. TIL check using the `BINARY` DICOM-SEG maps.

### 4.5 `ABMIL` Attention (Two-Sided, Descriptive Only)
- On the exact same kept tiles and slides, compute per-slide plain Spearman $\rho_s^{\text{ABMIL}} = \text{Spearman}(a_i, \text{TIL\_prob}_i)$ and partial Spearman controlling for `tissue_frac`, summarized with median, mean, IQR, fraction `< 0`, `B = 10,000` slide-bootstrap 95% CI, and two-sided Wilcoxon signed-rank `p`.
- Also report descriptive stratification by `ABMIL` risk sign (`risk > 0` vs. `risk < 0`), `Spearman(|Δrisk_i|, TIL_prob_i)`, and descriptive slide-level Spearman of frozen `ABMIL` risk vs. slide-mean TIL.
- **Governance rule:** **`ABMIL` results are strictly two-sided and descriptive only. No `SurvivalICMIL`-vs-`ABMIL` superiority test or superiority claim will be drawn from this analysis.**

---

## 5. Dry Run, Cryptographic Lock & Execution Governance

1. **Part 2 — Synthetic Dry Run (before any download or lock):**
   - Run the full pipeline on `10` query slides using synthetic `50 × 50 µm` TIL maps:
     - **(a) Negatively correlated synthetic maps:** constructed on the exact slide grid to correlate negatively with each slide's `SurvivalICMIL` tile contributions; must yield strongly negative median plain and partial Spearman $\rho$, near-zero 180° rotation null, and near-zero cross-slide null.
     - **(b) Random synthetic maps:** independent uniform noise on the slide grid; must yield plain and partial Spearman $\rho \approx 0$ and nulls $\approx 0$.
   - Must exercise the exact tissue-fraction filter, pen/ink filter, partial Spearman, 180° rotation null, 100-permutation cross-slide null, split-half reliability, slide-level risk vs. TIL, ABMIL descriptive, and BINARY code paths.
2. **Part 3 — Cryptographic Lock (before any download):**
   - Compute SHA-256 hashes of every analysis script and write them in Section 5.1 below; then compute the final SHA-256 of this locked `HEATMAP_TIL_PROTOCOL.md` and every analysis script and record all hashes in `results/heatmap_til/RUN_LOG.md`.
3. **Part 4 — Download, Alignment Gate & Single Execution (only if Parts 1–3 pass):**
   - Download the `248` `FRACTIONAL` and `248` `BINARY` DICOM-SEG files to `external_tcga_hnsc/til_maps_idc/` (`D:` only).
   - Run the alignment gate (`±5%` physical size on all `248` slides + `3` visual orientation PNGs). If the gate fails, **STOP**.
   - Run the locked analysis **once** and save all outputs in `results/heatmap_til/`.
   - **Crash-stop rule:** If anything crashes at any stage, log the exact error and disk state in `results/heatmap_til/RUN_LOG.md` and **STOP**.

### 5.1 Locked Script & Reference Input SHA-256 Hashes
*(Locked in Part 3 after Part 2 Dry Run passed `11 / 11` checks and guard tests passed `13 / 13`, before downloading any TIL map file.)*

| Artifact | Size (B) | SHA-256 |
| :--- | ---: | :--- |
| `results/heatmap_til/download_idc_til_maps.py` | `10,879` | `17427b3de1b2d3cea1ac1f2e22c76ad6697acb1839d181b6a677442ee290aabc` |
| `results/heatmap_til/run_heatmap_til_analysis.py` | `81,072` | `bf3b368930a33a702c5281b5d9652ffae7957c3903d129d17f9ca894aa8a2d14` |
| `HEATMAP_TIL_PROTOCOL.md` *(pre-table hash; final locked hash recorded in `RUN_LOG.md`)* | `20,575` | `83d19c04ee79571bd174a856608ff67aa231117585edabcd2f399066337e8d23` |
| `external_tcga_hnsc/tcga_hnsc_curated_manifest.csv` | `106,840` | `8a4e514ce6114b50d61968b245799d749defb1f1ad7a8d52efdcd796c8950c82` |
| `icmil_surv/workdir/phase4b_checkpoints/checkpoint_step_0004000.pt` | `100,849,067` | `6b6d526b909360f0ecc46692733e500c4a77d80426d1a2d607890c7a4b6a5e90` |

*(Note: To avoid cryptographic hash self-reference, the final locked SHA-256 of this completed `HEATMAP_TIL_PROTOCOL.md` file is computed immediately after this edit and recorded in `results/heatmap_til/RUN_LOG.md` alongside the exact script hashes above.)*
