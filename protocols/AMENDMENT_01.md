# Protocol Amendment 01 — Final Locked Specification (`AMENDMENT_01.md`)

**Status:** **FINAL — LOCKED BEFORE ANY REAL-DATA SCORING**  
**Date:** 2026-11-30  
**Parent Protocol:** `CAMELYON_LOCALISATION_PROTOCOL.md` (untouched; SHA-256 `e58544a375094c9253861c6b1350dad0b682313496f76f0798f23d57746ad5c4`)  
**Scope:** Reuse verified existing `CONCH v1.5` (`768`-d, `512 px @ 20×`) features read-only in place for **CAMELYON16 (primary, `128` slides)** and **CAMELYON17 (secondary multi-centre, `215` slides / `50` annotated across `5` centres)**, resolve Gate 1 context-size compatibility with **`C = 96`**, and match all baselines to the exact same `C = 96` context folds.

---

## 1. Summary of Pre-Lock Gates

1. **Gate 1 — Training Range Compatibility (`icmil_orig` `PAPER_CONFIG`, `icmil/datagen/config.py:90–158`, `generate.py:113–114`):**
   - Training bag-size range: Stage 1 `[4, 15]`, Stage 2 `[6, 20]` (`ShapeConfig` `[2, 20]`) → **`K = 20` PASSES** (`20 ∈ [6, 20]`).
   - Training context-size range: `n_bags ∈ [90, 125]`, `train_ratio ∈ [0.80, 0.81]` → **`n_train ∈ [72, 101]`**.
   - Original `C = 64` **FAILED** (`64 < 72`) and triggered an immediate pre-scoring STOP. Resolved by amending context size to **`C = 96 ∈ [72, 101]`** (logged in `RUN_LOG.md`).
2. **Rule 13 Parity — CAMELYON16 (`test_065.tif`, `427.5 MB`, Centre 1):**
   - `TRIDENT HEST (seg_mag=10, holes_are_tissue=True) + 20× 512 px 0 ov + CONCH v1.5`: **`1,584 / 1,584` (`100.00%`)** coordinates reproduced; matched-tile cosine **`min = 0.99999990`, `median = 0.99999995`** (`PASS >= 0.999`); visual overlay verified (`max |diff|` vs existing `lesion_frac = 0.000000`); `.tif` deleted.
3. **Gate 2 — Rule 13 Parity — CAMELYON17 (`patient_089_node_3.tif`, `494.9 MB`, Centre 4 = LabPON Hengelo, Philips `0.2500 µm/px`, outside CAMELYON16's Radboudumc [C1] & UMCU [C2]):**
   - `TRIDENT HEST (seg_mag=5, holes_are_tissue=True) + 20× 512 px 0 ov + CONCH v1.5`: **`2,067 / 2,067` (`100.00%`)** coordinates reproduced; matched-tile cosine **`min = 1.00000000`, `median = 1.00000000`** (`max |diff| = 0.0`, `PASS >= 0.999`); visual overlay verified (`max |diff|` vs existing `lesion_frac = 0.000000`); `.tif` deleted.
4. **Pen/Ink Rule Check (`HEATMAP_TIL_PROTOCOL.md` §3.4 unchanged) on 10 CAMELYON16 thumbnails (`5` tumour, `5` normal):**
   - `0 / 10` slides exceeded `10%` flagged (`max = 0.09%` on `test_010`; `9 / 10` slides = `0.00%`) → **PASS**.

---

## 2. Final Amended Specifications (CAMELYON16 Primary & CAMELYON17 Secondary)

| Element | Locked Amended Specification |
| :--- | :--- |
| **1. Encoder & Features** | Existing **`CONCH v1.5` (`768`-d `float32`)**, `512 × 512` px at `20×`, `0` overlap, `patch_size_level0 = 1,024` px (`~232–256 µm` FOV), read **strictly read-only in place** from `D:\Project\Code\Foundation-Model\Vision_Language_Model\data\camelyon16_test_512px_20x\` (C16) and `camelyon17_b1_512px_20x\` (C17). Frozen `icmil_orig/checkpoints/icmil-c5trd795.pt` (`0` updates); context-only `slide-PCA25` on `768`-d slide means. |
| **2. Tile Labels (`make_tile_labels.py`)** | Computed independently from freshly downloaded official ASAP XMLs (`annotations/camelyon16/xml/`, `annotations/camelyon17/xml/`; groups `_0`/`_1`/`Tumor` minus `_2`/`Exclusion`/`Normal`) and cross-checked against existing `lesion_frac` (`max \|diff\| <= 1e-3`).<br>• **PRIMARY:** `tumour = (> 0% tile area inside tumour)`, `normal = (0%)` — evaluates **all `48/48`** CAMELYON16 tumour slides and **all `50/50`** CAMELYON17 annotated slides.<br>• **SECONDARY:** `tumour = (>= 50%)`, `normal = (0%)`, tiles in `(0%, 50%)` excluded — evaluates **`33/48`** CAMELYON16 slides and **`28/50`** CAMELYON17 slides.<br>• **Success rule (unchanged):** **median per-slide AUROC `>= 0.80` AND lower 95% bootstrap CI bound of the mean `> 0.50`** (`B = 2,000` slide-bootstrap resamples, `BOOT_SEED = 20261201`). |
| **3. Strata** | • Largest lesion diameter (`> 2.0 mm` [`gt_2mm`] vs. `<= 2.0 mm` [`le_2mm`]), using per-slide `mpp_l0` from `wsi_states/<sid>__*.json`.<br>• Official lesion class: `macro` / `micro` on CAMELYON16; **`macro` / `micro` / `ITC`** on CAMELYON17.<br>• Per-centre reporting (`Centre 0..4`) on CAMELYON17. |
| **4. Artefacts** | • **`tissue_fraction`:** Exact level-0 intersection area of each `1,024 × 1,024` tile box with existing `contours_geojson/<sid>.geojson` divided by `1,024²`.<br>• **`pen_ink_flag`:** Exact locked rule from **`HEATMAP_TIL_PROTOCOL.md` §3.4 unchanged** on existing `thumbnails/<sid>.jpg` (`green_ink \| blue_ink \| black_ink`, area-weighted `pen_frac >= 0.05`). |
| **5. CAMELYON16 Context Draws (`C = 96`)** | **`5` repeats of `StratifiedKFold(n_splits=4, shuffle=True, random_state=20261200 + d)`** (`d = 0..4`) over the `128` valid test slides (`reference.csv` filtered to `test_*`, excl. `test_049`, `test_114`). Every fold uses **`C = 96`** context slides (`36` tumour + `60` normal) and `32` query slides (`12` tumour + `20` normal). Each slide is queried once per repeat (`5` draws per slide), contributions are averaged over the `5` draws, and a slide is **never in its own context**. |
| **6. CAMELYON17 Secondary Set (`C = 96` LOCO)** | All `215` slides across `5` centres (`125` negative, `90` positive including all **`50` XML-annotated slides**, `10` per centre: `17` macro, `17` micro, `16` ITC). **Leave-One-Centre-Out (LOCO):** for each held-out centre $k \in \{0..4\}$, draw **`5` stratified context sets of `C = 96`** from the other `4` centres (`StratifiedShuffleSplit(train_size=96, random_state=20261300 + k*100 + d)`, `d = 0..4`); zero same-centre and zero same-patient slides in context (enforced by runtime assertions). Same primary `> 0%` and secondary `>= 50%` tile-label rules. |
| **7. Baselines on Exact Same Folds** | **Linear** (`L2` logistic regression on `768`-d context slide means, inner 5-fold CV over `C ∈ {0.01..100}`) and **ABMIL** (`GatedABMILBinary(input_dim=768, d_hidden=128, d_attn=64, dropout=0.25, lr=5e-4, wd=1e-2, epochs=30, train_patch_cap=512)`) are both trained on the **EXACT SAME `C = 96` context slides** of every fold/repeat (C16) and every LOCO draw (C17), scored on that fold's query slides, and averaged over the `5` draws (replacing the earlier 5-fold CV ABMIL plan). **Random** baseline unchanged. |
| **8. Subset Count Formula** | Unchanged: $S_{\text{total}}(M_s) = \max\!\left(1{,}000,\; 100 \cdot \left\lceil \frac{1.10 \times 200 \times M_s}{20 \times 100} \right\rceil\right)$, $S_{\text{draw}} = S_{\text{total}} / 5$, guaranteeing median tile appearances `>= 200` across the `5` draws (`K = 20`, `20` context views per fold). |
| **9. 6 Example Overlay PNGs (Pre-Specified, Zero Cherry-Picking)** | Deterministic geometry-based selection on CAMELYON16 (fixed before any scoring): **2 large (`gt_2mm`)** at 25th & 75th percentile of `largest_lesion_mm`; **2 small (`le_2mm`)** at 25th & 75th percentile of `largest_lesion_mm`; **2 normal** = first 2 normal slides by `slide_id` (`test_003`, `test_005`). Rendered as ICMIL contribution map (`RdBu_r`, centred at 0, clipped at p2/p98) over a **greyscale thumbnail** with the **XML tumour outline** drawn on top. |

---

## 3. Cryptographic Lock (Recorded in `SHA256SUMS.txt` & `RUN_LOG.md`)

All script edits were finalized and verified via Gate 3 (`768`-d synthetic dry run with `C = 96` `4`-fold × `5` repeats) and Gate 4 (runtime estimate `< 24 h`) before locking SHA-256 hashes in `SHA256SUMS.txt` and `RUN_LOG.md`. Zero modifications to protocol or scripts occur after the lock.
