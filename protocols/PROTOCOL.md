# Locked-Test Evaluation Protocol (`PROTOCOL.md`)

**Status:** FROZEN (Pre-Registered Before Any Locked-Test Access)
**Protocol Date:** 2026-11-23
**Working Directory:** `D:\Project\Code\Foundation-Model\MIL\PFN\survicmil_eval`
**Cohort:** HANCOCK (Head and Neck Cancer Multimodal Survival Cohort; UNI `1024`-d primary-tumour WSI patch features + time-zero clinical baseline table)

> **Single-Execution, Freeze & Full-Reporting Commitment:**
> The locked test split has **never been read, inspected, or used** for any model, hyperparameter, representation, or baseline decision prior to this protocol. Once approved, the locked test will be run **exactly once** under the exact frozen specification below. **No model, checkpoint, feature representation, hyperparameter grid, time-grid rule, seed, primary endpoint, decision rule, or claim will change after the locked test is run, and all results, including negative ones, will be reported in full.**

---

## 1. Pre-Registered Claims & Comparisons

### 1.1 Main Claim (Fixed — Slides Only)
- **Evaluated method:** Frozen `SurvivalICMIL`, step-`4,000` checkpoint (`icmil_surv/workdir/phase4b_checkpoints/checkpoint_step_0004000.pt`), using context-only `slide-PCA25` with `ens50x20` (`50` random `20`-patch subsets per slide, scalar risk and survival curves averaged across subsets; zero per-draw training or fine-tuning).
- **Comparators (all 9 Part A slide-only baselines, each fitted strictly on the context patients of each draw):**
  1. `ridge_cox_c16` — Penalized linear Cox PH on context-only `slide-PCA16` (`c_16`)
  2. `abmil_cox` — Gated ABMIL (Ilse et al., 2018) with Breslow Cox loss on full `1024`-d UNI patch bags
  3. `clam_cox` — CLAM-SB (Lu et al., 2021) with Breslow Cox + instance clustering loss on full `1024`-d UNI patch bags
  4. `dsmil_cox` — DSMIL (Li et al., 2021) with dual-stream Breslow Cox loss on full `1024`-d UNI patch bags
  5. `transmil_cox` — TransMIL (Shao et al., 2021) with PPEG + Transformer + Breslow Cox loss on full `1024`-d UNI patch bags
  6. `nnmil_cox` — Official `nnMIL` `SimpleMIL` (`github.com/Luoxd1996/nnMIL`, commit `e92e8a0`) with Breslow Cox loss on full `1024`-d UNI patch bags
  7. `rsf_c16` — Random Survival Forest on context-only `slide-PCA16` (`c_16`)
  8. `sic_c16` — Frozen tabular in-context survival PFN (`yayapa/sic`, `SuMoPP`) on context-only `slide-PCA16` (`c_16`)
  9. `survivalpfn_c16` — Frozen tabular in-context survival PFN (`shi-ang/SurvivalPFN v0.1`) on context-only `slide-PCA16` (`c_16`)

### 1.2 Single Primary Endpoint & Pre-Specified Decision Rules (Fixed)
- **Single primary endpoint:** The paired difference in **Uno IPCW C-index** between frozen `SurvivalICMIL` (`slide-PCA25 ens50x20`, step-`4,000` checkpoint) and `ridge_cox_c16`, **averaged over context sizes `C ∈ {50, 100, 200}`** (equal weight `1/3` per context size, `20` draws per size = `60` draws total):
  $$\Delta_{\text{Uno}} = \frac{1}{3}\sum_{C \in \{50, 100, 200\}} \Big(\overline{\text{Uno C}}_{\text{SurvivalICMIL}}(C) - \overline{\text{Uno C}}_{\text{ridge\_cox\_c16}}(C)\Big)$$
  with a **patient-bootstrap 95% confidence interval** (`B = 2,000` replicates resampling the locked-test patients once per replicate across all `60` draws).
- **Pre-specified decision rules for the primary endpoint (Uno C-index, `SurvivalICMIL − ridge_cox_c16`):**
  - **Superior:** lower 95% CI limit **`> 0`**.
  - **Non-inferior:** lower 95% CI limit **`> -0.03`** (and `<= 0`).
  - **Inconclusive:** otherwise (lower 95% CI limit `<= -0.03`).
- **Pre-specified decision rules for IBS (`SurvivalICMIL − ridge_cox_c16`, averaged over `C ∈ {50, 100, 200}`, lower is better):**
  - **Superior:** upper 95% CI limit **`< 0`**.
  - **Non-inferior:** upper 95% CI limit **`< +0.01`** (and `>= 0`).
  - **Inconclusive:** otherwise (upper 95% CI limit `>= +0.01`).

### 1.3 Secondary Analyses (Fixed — Reported in Full Whatever the Result)
**All other comparisons are pre-specified as secondary** and will be reported in full (point estimates and patient-bootstrap 95% CIs) regardless of outcome:
1. **Per-context-size slide-only comparisons (`C = 50`, `C = 100`, `C = 200` separately):** `SurvivalICMIL` vs. `ridge_cox_c16`, `abmil_cox`, `clam_cox`, `dsmil_cox`, `transmil_cox`, `nnmil_cox`, `rsf_c16`, `sic_c16`, and `survivalpfn_c16` (Uno IPCW C-index and IBS, plus averaged over `C ∈ {50, 100, 200}`).
2. **Clinical only:** `SIC` (`sic_clin`) versus `Ridge Cox` (`ridge_cox_clin`) on the **`60`-feature** time-zero baseline table (`a`: `5` clinical, `17` pathological, `38` blood; `16` categorical + `44` numeric, loaded from `results/f3_baseline_summary.json` / `results/f3_feature_manifest.csv`, strictly context-only preprocessing).
3. **Clinical plus slides (multimodal fusion):**
   - `SIC` and `Ridge Cox` on the `60`-feature baseline table + `16`-d context-only `slide-PCA16` (`d_16`: `sic_d16`, `ridge_cox_d16`).
   - `SIC` and `Ridge Cox` on the `60`-feature baseline table + the `1`-column leave-one-out `SurvivalICMIL` slide-risk feature (`sic_clin_icmil_risk`, `ridge_cox_clin_icmil_risk`) — **secondary analysis; on development data it showed no gain over the clinical table**.
   - **LOO slide-risk rule:** Inside each draw, each context patient's slide risk is predicted by frozen `SurvivalICMIL` using only the other `C - 1` context patients as context (strictly zero self-label leakage); each locked-test query patient's slide risk is predicted using all `C` context patients. The slide-risk column is standardized using context-only mean and standard deviation before fitting `Ridge Cox` or passing to `SIC`.

---

## 2. Locked-Test Experimental Design

### 2.1 Cohort Split & Sample Sets
- **Context pool:** The `565` development patients in `split_dev_80.csv` who have a primary-tumour WSI UNI feature bag (`n_events = 148`, event rate `26.19%`).
- **Context draws:** For each context size `C ∈ {50, 100, 200}`, draw **`20` event-stratified subsets** of size `C` from the `565` WSI-development patients (`60` draws total), matching the development event rate without replacement inside each draw.
- **Query set (fixed across all 60 draws):** **All locked-test patients** in `split_test_20.csv` who have a primary-tumour WSI UNI feature bag (loaded for the first and only time during the single locked-test execution).
- **Zero test-set leakage:** Every scaler, imputer, encoder, PCA projection, inner cross-validation fold, baseline weight, Breslow baseline hazard `H_0(t)`, and censoring distribution `G(t)` is fitted **strictly on the `C` context patients of that draw**. No locked-test patient statistics are ever used during fitting, tuning, or normalization.

### 2.2 Evaluation Metrics & Patient-Bootstrap Uncertainty
- **Primary metrics:**
  1. **Uno IPCW C-index** (`sksurv.metrics.concordance_index_ipcw`, higher is better)
  2. **Integrated Brier Score (IBS)** (`sksurv.metrics.integrated_brier_score`, lower is better)
- **Diagnostic sanity checks (logged for `SurvivalICMIL` on every draw):**
  - `ctx_label_shuffle` (context `(time, event)` pairs permuted together across the `C` context patients)
  - `query_bag_shuffle` (query bags permuted across locked-test patients)
  - `Spearman(risk_normal, risk_ctx_shuffled)`
- **Patient-level bootstrap (`B = 2,000`):**
  - Because all `20` draws at a given context size `C` evaluate on the exact same locked-test query cohort, naive across-draw `t`-intervals are invalid.
  - Uncertainty intervals and paired differences (`Model_A - Model_B`) are computed by resampling the **locked-test patients** with replacement (`B = 2,000` bootstrap replicates). In each replicate `b`, the same resampled locked-test patient multiset is scored across all `20` draws (preserving draw-specific context sets, `tau`, and `eval_grid`) and averaged across the `20` draws to form the bootstrap distribution; 95% CIs are the `[2.5%, 97.5%]` empirical percentiles.

---

## 3. Exact Time-Grid & Administrative Censoring Rule

Implemented verbatim in [`baselines/metrics.py`](file:///D:/Project/Code/Foundation-Model/MIL/PFN/survicmil_eval/baselines/metrics.py#L29-L113) (`compute_eval_horizon_and_grid` and `evaluate_survival_predictions`):

1. Fit the Kaplan–Meier censoring survival function `G(t)` (`CensoringDistributionEstimator`) strictly on the `C` context patients `(t_ctx, e_ctx)`.
2. Compute the upper horizon cap:
   $$\text{upper\_cap} = \min\!\big(\max(t_{\text{ctx}}[e_{\text{ctx}} = 1]),\; 0.98 \cdot \max(t_{\text{ctx}}),\; 0.98 \cdot \max(t_{\text{qry}})\big)$$
3. Evaluate `G(t)` on `400` evenly spaced candidate times in `[max(1.0, min(t_ctx)), upper_cap]`. Set `tau` to the largest candidate time where `G(t) >= 0.05` (fallback: largest with `G(t) > 1e-3`, else `0.90 * upper_cap`).
4. Set the lower grid bound:
   $$t_{\text{lo}} = \max\!\big(\min(t_{\text{ctx}}) + 10^{-3},\; \min(t_{\text{qry}}) + 10^{-3},\; Q_{0.05}(t_{\text{ctx}}[e_{\text{ctx}} = 1])\big)$$
   (fallback to `max(min(t_ctx), min(t_qry)) + 1e-3` if `t_lo >= 0.9 * tau`).
5. Set `t_hi = 0.98 * tau` and construct the `50`-point evaluation grid:
   $$\text{eval\_grid} = \operatorname{linspace}(t_{\text{lo}},\, t_{\text{hi}},\, 50) \in \mathbb{R}^{50}_{\text{float64}}$$
6. **Uno IPCW C-index:** `concordance_index_ipcw(y_ctx, y_qry, risk_scores, tau=tau)`.
7. **IBS administrative censoring rule:** To satisfy `sksurv`'s strict requirement `max(t_qry) < max(t_ctx)` without altering any Brier term on `eval_grid`, compute:
   $$\tau_{\text{admin}} = 0.5 \cdot \big(\text{eval\_grid}[-1] + \min(\max(t_{\text{ctx}}), \max(t_{\text{qry}}))\big)$$
   and administratively censor any query patient with `t_qry > tau_admin` to `(time = tau_admin, event = False)` before calling `integrated_brier_score(y_ctx, y_qry_ibs, surv_probs, eval_grid)`.

---

## 4. Exact PCA & Feature Preprocessing Rules

### 4.1 Slide-Level PCA-25 + `ens50x20` for Frozen `SurvivalICMIL`
Implemented in [`diagnostics/run_phase4b_part1_slide_pca.py`](file:///D:/Project/Code/Foundation-Model/MIL/PFN/survicmil_eval/diagnostics/run_phase4b_part1_slide_pca.py#L66-L114):
1. For each context patient `i ∈ {1, ..., C}`, compute the `1024`-d primary-tumour slide mean vector $u_i = \frac{1}{M_i} \sum_{m=1}^{M_i} x_{i,m}$ in `float64`.
2. Fit `StandardScaler()` strictly on `U_ctx` (`(C, 1024)`), yielding mean $\mu_u$ and scale $\sigma_u$.
3. Fit `PCA(n_components=25, svd_solver="full", random_state=draw_seed)` strictly on standardized `U_ctx_s = (U_ctx - mu_u) / sigma_u`, yielding projection matrix $W \in \mathbb{R}^{1024 \times 25}$ and mean $\mu_{\text{pca}}$.
4. Standardize the `25` context PC scores `Z_ctx` using their context-only mean $\mu_z$ and std $\sigma_z$ (clamped at `1e-8`).
5. Compose the exact affine patch map $T(x) = x A_z + b_z$ (`float32`), and project **every patch** of every context and locked-test query slide into this `25`-d space without touching any query statistics.
6. For each draw, run **`50` independent random `20`-patch subsets** per slide (sampled without replacement when $M_i \ge 20$, with replacement if $M_i < 20$, using the fixed deterministic seeds in Section 6). Run frozen `checkpoint_step_0004000.pt` in `eval()` `bf16` mode on each subset, and average the `50` scalar risk scores and `50` predicted survival curves (`S(t)` interpolated onto `eval_grid`).

### 4.2 Slide-Level PCA-16 (`c_16` / `d_16`) for Tabular Baselines
Implemented in [`baselines/preprocessing.py`](file:///D:/Project/Code/Foundation-Model/MIL/PFN/survicmil_eval/baselines/preprocessing.py#L54-L75) (`fit_transform_slide_pca(..., pca_dim=16, seed=draw_seed)`):
- Identical context-only `StandardScaler()` + `PCA(n_components=16, svd_solver="full", random_state=draw_seed)` + context-only PC z-scoring applied to context and query slide-mean vectors `U_ctx`, `U_qry`.

### 4.3 Patch-Level Standardization for Supervised Deep MIL Baselines
- For `abmil_cox`, `transmil_cox`, `dsmil_cox`, `clam_cox`, and `nnmil_cox`, fit patch-level mean and std strictly across all patches of the `C` context slides (`baselines/mil_cox_models.py`), and apply that exact transform to context and locked-test query bags.

### 4.4 Clinical Table Preprocessing (`a` / `d_16`)
- Time-zero (`t_0 = surgery`) **`60`-feature baseline table** (`5` clinical, `17` pathological, `38` blood; `16` categorical + `44` numeric; `27` post-`t_0` / non-baseline fields dropped), defined identically to Stage 4/5 (`baselines/run_stage4_baselines.py:57-59`, `baselines/run_stage5_slides.py:156-158`) and Phase 4C Part B (`diagnostics/run_phase4c_part_b.py:126-128`) via `results/f3_baseline_summary.json` and `results/f3_feature_manifest.csv` (built by `data/build_baseline_table.py:498-514`). The locked-test script **must** load `kept_categorical_features` (`16`) and `kept_numeric_features` (`44`) from `results/f3_baseline_summary.json` and verify the manifest SHA-256 in Section 7.3.
- **Exact `60`-feature list:**
  - **Clinical (`5`):** `clin_age_at_initial_diagnosis`, `clin_sex`, `clin_smoking_status`, `clin_primarily_metastasis`, `clin_days_to_first_treatment`.
  - **Pathological (`17`):** `patho_primary_tumor_site`, `patho_histologic_type`, `patho_pT_stage`, `patho_pN_stage`, `patho_grading`, `patho_hpv_association_p16`, `patho_number_of_resected_lymph_nodes`, `patho_number_of_positive_lymph_nodes`, `patho_perinodal_invasion`, `patho_lymphovascular_invasion_L`, `patho_vascular_invasion_V`, `patho_perineural_invasion_Pn`, `patho_carcinoma_in_situ`, `patho_resection_status_carcinoma_in_situ`, `patho_resection_status`, `patho_closest_resection_margin_in_cm`, `patho_infiltration_depth_in_mm`.
  - **Blood (`38`, all numeric):** `blood_basophils`, `blood_basophils_pct`, `blood_crp`, `blood_calcium`, `blood_chloride`, `blood_creatinine`, `blood_eosinophils`, `blood_eosinophils_pct`, `blood_erythrocytes`, `blood_glomerular_filtration_rate`, `blood_glucose`, `blood_granulocytes`, `blood_granulocytes_pct`, `blood_hematocrit`, `blood_hemoglobin`, `blood_inr`, `blood_immature_granulocytyes`, `blood_leukocytes`, `blood_lymphocytes`, `blood_lymphocytes_pct`, `blood_mch`, `blood_mcv`, `blood_mhch`, `blood_mpv`, `blood_magnesium`, `blood_monocytes`, `blood_monocytes_pct`, `blood_normoblasts`, `blood_pdw`, `blood_plcr`, `blood_pt`, `blood_platelets`, `blood_potassium`, `blood_rdw`, `blood_sodium`, `blood_thrombin_time`, `blood_urea`, `blood_appt`.
- Structural `"not_applicable"` is preserved as a distinct category and true missingness as `NaN`; preprocessing is fitted strictly on context patients (`encode_for_linear_or_tree` for `Ridge Cox` and `encode_for_pfn_capped100` for `SIC` in `baselines/preprocessing.py`).

---

## 5. Exact Hyperparameter Search Table (Identical to Part A & Part B)

Every baseline is trained and tuned **only on the `C` context patients of each draw** using the exact grid recorded in [`results/phase4c_part_a_hyperparams.csv`](file:///D:/Project/Code/Foundation-Model/MIL/PFN/survicmil_eval/results/phase4c_part_a_hyperparams.csv):

| Model Key | Family | Input Representation | Inner CV | Hyperparameter Grid | Selection Criterion | Fixed Settings |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `survival_icmil_step4000` | In-Context MIL (Frozen) | Context-only `slide-PCA25`, `ens50x20` (`50 × 20` patches, risk/curve averaged) | None (zero per-draw training) | None (frozen `checkpoint_step_0004000.pt`) | N/A | `in_features=25, embedding_size=256, heads=4, col_row_iters=6, num_bins=64, bf16` |
| `abmil_cox` | Supervised MIL + Cox | Full `1024`-d UNI bags (ctx-only patch z-score) | `3`-fold StratifiedKFold on `e_ctx` | `weight_decay ∈ {1e-2, 1e-1} × epoch ∈ {5, 10, 15, 20, 25, 30}` (`12` configs) | Verweij–van Houwelingen CV Breslow PLL | `GatedABMILCox`: `d_hidden=128, d_attn=64, dropout=0.25, lr=5e-4, AdamW, train_patch_cap=256`, full-bag eval, Breslow `H_0(t)` |
| `transmil_cox` | Supervised MIL + Cox | Full `1024`-d UNI bags (ctx-only patch z-score) | `3`-fold StratifiedKFold on `e_ctx` | `weight_decay ∈ {1e-2, 1e-1} × epoch ∈ {5, 10, 15, 20, 25, 30}` (`12` configs) | Verweij–van Houwelingen CV Breslow PLL | `TransMIL`: `d_model=256, heads=4, 2` SDPA layers + PPEG (`7×7, 5×5, 3×3`), `dropout=0.25, lr=5e-4, AdamW, train_patch_cap=256`, full-bag Flash SDPA eval |
| `dsmil_cox` | Supervised MIL + Cox | Full `1024`-d UNI bags (ctx-only patch z-score) | `3`-fold StratifiedKFold on `e_ctx` | `weight_decay ∈ {1e-2, 1e-1} × epoch ∈ {5, 10, 15, 20, 25, 30}` (`12` configs) | Verweij–van Houwelingen CV Breslow PLL | `DSMIL`: `d_hidden=256, d_q=128, dropout=0.25, loss=0.5*L_bag+0.5*L_max, risk=0.5*(s_bag+s_max), lr=5e-4, AdamW, train_patch_cap=256`, full-bag eval |
| `clam_cox` | Supervised MIL + Cox | Full `1024`-d UNI bags (ctx-only patch z-score) | `3`-fold StratifiedKFold on `e_ctx` | `weight_decay ∈ {1e-2, 1e-1} × epoch ∈ {5, 10, 15, 20, 25, 30}` (`12` configs) | Verweij–van Houwelingen CV Breslow PLL | `CLAM-SB`: `d_hidden=256, d_attn=128, dropout=0.25, k_sample=8, loss=0.7*L_cox+0.3*L_inst, lr=5e-4, AdamW, train_patch_cap=256`, full-bag eval |
| `nnmil_cox` | Supervised MIL + Cox (Public Repo) | Full `1024`-d UNI bags (ctx-only patch z-score) | `3`-fold StratifiedKFold on `e_ctx` | `weight_decay ∈ {1e-2, 1e-1} × epoch ∈ {5, 10, 15, 20, 25, 30}` (`12` configs) | Verweij–van Houwelingen CV Breslow PLL | Official `nnMIL SimpleMIL` (`e92e8a0`): `input_dim=1024, hidden_dim=256, softmax, dropout=0.25, 256`-dim subspace train, `logsumexp` eval (`stride_divisor=4`), `lr=5e-4, AdamW, train_patch_cap=256` |
| `rsf_c16` | Random Survival Forest | Context-only `slide-PCA16` (`c_16`) | `3`-fold StratifiedKFold on `e_ctx` | `min_samples_leaf ∈ {3, 6, 10}` (`C=50`) or `{3, 6, 12}` (`C>=100`) `× max_features ∈ {"sqrt", 0.5}` (`6` configs) | Inner-CV Harrell C-index | `sksurv RandomSurvivalForest`: `n_estimators_cv=100, n_estimators_final=200, min_samples_split=max(6, 2*min_samples_leaf)` |
| `sic_c16` / `sic_clin` / `sic_d16` / `sic_clin_icmil_risk` | Tabular In-Context Survival (Frozen) | `c_16` / clinical `a` / `d_16` / clinical + LOO slide risk | None (frozen PFN) | None (default released `yayapa/sic`) | N/A | `survival_head="SuMoPP", standardize=False` (or `True` for raw clinical), `n_estimators=1, random_state=42` |
| `survivalpfn_c16` | Tabular In-Context Survival (Frozen) | Context-only `slide-PCA16` (`c_16`) | None (frozen PFN) | None (default released `shi-ang/SurvivalPFN v0.1`) | N/A | `calibrate=False, max_feature_size=99`, negative RMST risk |
| `ridge_cox_c16` / `ridge_cox_clin` / `ridge_cox_d16` / `ridge_cox_clin_icmil_risk` | Penalized Linear Cox | `c_16` / clinical `a` / `d_16` / clinical + LOO slide risk | `min(5, max(2, n_events // 2))`-fold StratifiedKFold on `e_ctx` | `alpha ∈ C * logspace(-1.5, 4.0, 14)` (`14` L2 penalties) | Verweij–van Houwelingen CV Breslow PLL | `sksurv CoxPHSurvivalAnalysis`: `ties="breslow", n_iter=300, tol=1e-7`, Breslow `H_0(t)` |

---

## 6. Frozen Random Seeds

All locked-test stochastic operations are deterministically pinned before execution (`C ∈ {50, 100, 200}`, draw index `d ∈ {0, 1, ..., 19}`):

| Component | Exact Deterministic Seed Formula |
| :--- | :--- |
| Event-stratified context draw selection (from `565` WSI-dev patients) | `draw_split_seed(C, d) = 20269000 + C * 100 + d` |
| PCA fitting (`slide-PCA25`, `slide-PCA16`) & baseline inner-CV / training | `draw_seed(C, d) = 30000 + C * 100 + d` |
| `SurvivalICMIL` `ens50x20` patch-subset sampling (`50` subsets per patient) | `base_seed = 20268000 + C * 100 + d`; per-patient `p_seed = base_seed * 10_007 + int(pid) * 31 + p_idx` |
| `SurvivalICMIL` `ctx_label_shuffle` sanity check | `850_000 + C * 100 + d` |
| `SurvivalICMIL` `query_bag_shuffle` sanity check | `750_000 + C * 100 + d` |
| Patient-level bootstrap (`B = 2,000`, resampling locked-test patients) — single model (per `C`) | `2_000_000 + model_idx * 1000 + C` |
| Patient-level bootstrap (`B = 2,000`, resampling locked-test patients) — paired difference (per `C`) | `2_100_000 + pair_idx * 1000 + C` |
| Patient-level bootstrap (`B = 2,000`, resampling locked-test patients) — averaged across `C ∈ {50, 100, 200}` (primary endpoint & pooled secondary pairs) | `2_200_000 + pair_idx * 1000` |

---

## 7. Cryptographic Hashes & Version Pinning

### 7.1 Frozen Model Checkpoint
- **Path:** `icmil_surv/workdir/phase4b_checkpoints/checkpoint_step_0004000.pt`
- **Size:** `100,849,067` bytes
- **SHA-256:** `6b6d526b909360f0ecc46692733e500c4a77d80426d1a2d607890c7a4b6a5e90`

### 7.2 Upstream Public Reference Repositories (Read-Only Clones)
| Local Directory | Upstream URL | Frozen Git Commit SHA |
| :--- | :--- | :--- |
| `survicmil_eval/icmil_orig` | `https://github.com/injurise/ICMIL` | `0cc4c6084d27b86c29932d82c93cce6bf414dd91` |
| `survicmil_eval/nnmil_orig` | `https://github.com/Luoxd1996/nnMIL` | `e92e8a0cf72dc1beb2a5915e27ca128af45fcb40` |

### 7.3 Core Code File SHA-256 Hashes (`survicmil_eval/`)
| File | Size (Bytes) | SHA-256 |
| :--- | ---: | :--- |
| `icmil_surv/icmil/survival_model.py` | `17,644` | `26539230c2b0790c4476dd8bd8901c7bd7ddb1e9e84d43bf4fb70c24553ad2d5` |
| `icmil_surv/icmil/train_surv.py` | `38,243` | `2d02905874918afc23d585b7d31b323c36486c174e722828028bcab4efe32f56` |
| `baselines/metrics.py` | `16,197` | `6173f0ab50618a701ae36abd41a1ff663be06ea605df904eddc3d7db02e4c5d9` |
| `baselines/preprocessing.py` | `15,514` | `4350d11eba813802f0f5ac0209a2d6582e5487c4ba245227f933b3cafd4a6c15` |
| `baselines/models.py` | `13,622` | `d5f7416e7c52eab884d1fd573e077d690f8c20891c62e7b13e9429c0aec76894` |
| `baselines/abmil.py` | `13,497` | `e67913b0dae8ae20500256298f03c9db92b6a02e3d312896643c31dd44405157` |
| `baselines/mil_cox_models.py` | `29,482` | `74b5698f21a1870f4ae8cd816627ff19b06df2d9298171e678b7bc60600d7948` |
| `diagnostics/run_phase4b_part1_slide_pca.py` | `35,830` | `9972f42e2ebab79a5c876c05d20480e61f5df226121c780554eb982ade66e7a6` |
| `diagnostics/run_phase4c_part_a.py` | `22,140` | `de3744680d1110520cfff637f681e3acea89927257b17755dad60acbcedc08b2` |
| `diagnostics/run_phase4c_part_b.py` | `19,921` | `eb2b48d585f60722c72896c172cb7fddd1ea65f0fc93ca67cebd8539fd2c828b` |
| `configs/paths_config.py` | `6,919` | `47bfa209107f2926c50ec30c48cc8501b73bca43ffd26af9a59f9dacd8a8a84d` |
| `data/split_io.py` | `2,986` | `2601ff7694199140cdb95a6f079345d4aa191624f1b72e8677a66dd71e87fa61` |
| `features/dev_bag_loader.py` | `10,600` | `d2a5bf76c1eab2832ad96ef4e1744fc92416ee2261cc05212477ecefd3644a42` |
| `results/f3_feature_manifest.csv` | `15,819` | `dcf6c2fafa6c9c96960561337314b149008812b8c79b2e8ac7f5b01ea02df841` |
| `results/f3_baseline_summary.json` | `2,644` | `36f2c6b875aed07b30c599941f81519e62dfb73a8ae6475693b9f12bb0687347` |

---

## 8. Execution & Reporting Governance

1. **Before execution — hash verification:** Verify that the SHA-256 of `checkpoint_step_0004000.pt` and all core code files above match this document byte-for-byte.
2. **Before running predictions — cohort-count check only:** Report **only** two locked-test cohort counts (with zero outcomes linked to any model prediction):
   - the number of locked-test patients with a primary-tumour slide, and
   - the number of deaths among them.
3. **Single execution:** Run the locked test **once** upon explicit user approval of this protocol. Save all per-draw predictions, per-draw metrics, patient-bootstrap intervals, paired differences, shuffle sanity checks, and runtime logs atomically to a dedicated locked-test results archive.
4. **Post-execution freeze & full reporting commitment:** After the locked test completes, **no choice changes**. **All results, including negative ones, will be reported in full**—covering the single primary endpoint and its pre-specified decision rule (`Superior` / `Non-inferior` / `Inconclusive`), every secondary comparison (all baselines, every context size, clinical-only, and clinical + slides including the LOO slide-risk secondary analysis), and all shuffle sanity checks verbatim regardless of outcome.
