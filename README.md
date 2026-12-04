# In-Context Multiple-Instance Survival Prediction from Whole-Slide Images with a Model Trained Only on Synthetic Data

**Authors:** Ali Hussain (National Cancer Center, Republic of Korea), Sikandar Ali (King Fahd University of Petroleum and Minerals, Saudi Arabia), and Ali Athar (Seoul St. Mary's Hospital, The Catholic University of Korea, Republic of Korea)

**SurvICMIL** (Python class `SurvivalICMIL`) extends Prior-Data Fitted Networks and In-Context Multiple Instance Learning to right-censored whole-slide image (WSI) survival prediction and spatial attribution using weights trained **only on shortcut-free synthetic survival bag tasks**. Given frozen pathology foundation-model patch embeddings from `C` labeled context slides and an unlabeled query slide, SurvICMIL fits an affine 25-component principal component map on context slide means (`slide-PCA25`), scores `50` random `20`-tile subsets (`ens50x20`) through a context-scaled `64`-bin discrete-time hazard head in one forward pass without cohort weight updates, and estimates signed tile contributions via batched subset marginal differences with split-half reliability checks (`r_SH`). Architectural projection, subset ensembling, and checkpoint selection (`step 4,000`) were chosen on the disjoint HANCOCK development split (`n = 565`), with zero locked-test or external patients accessed before evaluation. Extended appendices and supplementary tables are provided in [`docs/appendices.pdf`](docs/appendices.pdf).

![SurvICMIL Overview](figures/fig1_method_stripped.png)

---

## System Requirements

- **Operating System:** Windows 10/11 or Linux (x86_64).
- **Python:** `3.11+` (`3.11.0` used for all paper experiments).
- **CPU / RAM:** `>= 4` CPU cores and `16 GB` RAM for the synthetic CPU demo, unit tests, and figure/table regeneration (`32 GB` RAM recommended for full-cohort evaluation).
- **GPU (for full cohort reproduction):** NVIDIA GPU with `>= 12 GB` VRAM (all paper runs used a single **NVIDIA RTX 3080 Ti, 12 GB VRAM**, CUDA 12.6, `bfloat16` autocast).

---

## Installation

```bash
git clone https://github.com/alihussainnrana/SurvICMIL.git
cd SurvICMIL

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

*(Alternatively with Conda: `conda env create -f environment.yml && conda activate survival-icmil-v1 && pip install -e .`)*

### Quick Verification (< 1 min on CPU, no external data needed)

```bash
pytest
python checkpoints/download_checkpoint.py
python demo/run_synthetic_demo.py
python figures/generate_paper_figures_and_tables.py --out-dir figures/output
```

---

## Frozen Checkpoint & Pre-Registration Checksums

- **Frozen SurvICMIL Checkpoint:** `checkpoints/checkpoint_step_0004000.pt` (`96.18 MiB`)
  - **SHA-256:** `6b6d526b909360f0ecc46692733e500c4a77d80426d1a2d607890c7a4b6a5e90`
  - Available as a release asset in the GitHub repository (`https://github.com/alihussainnrana/SurvICMIL/releases`); download and verify against `checkpoints/SHA256SUMS.txt` via:
    ```bash
    python checkpoints/download_checkpoint.py
    ```
- **Frozen Pre-Registration Protocols (`protocols/SHA256SUMS.txt`):**
  - `PROTOCOL.md`: `beaa9fa4ee08ffba3a54958df8b656b06bf93d96b5e21bf7b8b4dbc87d1d1483`
  - `EXTERNAL_PROTOCOL.md`: `fe37df61529cb40eb259db61acd5fd75d116113ac41f35c94966a5d76f678301`
  - `HEATMAP_TIL_PROTOCOL.md`: `9d9e4a3250f393458a9d7c6ceb60f66d303055b863dd113102b81fa9c2fd2b7b`
  - `CAMELYON_LOCALISATION_PROTOCOL.md`: `e58544a375094c9253861c6b1350dad0b682313496f76f0798f23d57746ad5c4`
  - `AMENDMENT_01.md`: `b3322b2777a912a8785077ce47227de7d66c6d75f7b2354f2ba3e4ec134b1fe3`

---

## Data and Foundation Model Access

No patient-level clinical outcomes, raw whole-slide images, or foundation-model patch features are redistributed in this repository (see [`DATA_LICENSES.md`](DATA_LICENSES.md)). Users must obtain access directly from each source:

1. **HANCOCK Cohort (CC BY 4.0):** Download structured clinical JSONs, primary-tumour WSIs, and published `WSI_UNI_encodings.zip` from `https://hancock.research.fau.eu/download`.
2. **TCGA-HNSC WSIs & Curated TCGA-CDR Survival:** Obtain diagnostic FFPE slides (`tcga_hnsc`) via NCI Imaging Data Commons (`https://portal.imaging.datacommons.cancer.gov/explore/filters/?collection_id=tcga_hnsc`) or NCI GDC (`https://portal.gdc.cancer.gov/`), and Table S1 of Liu et al. (*Cell* 2018).
3. **TCGA-SBU-TIL-Maps (CC BY 4.0):** Obtain DICOM-SEG TIL probability maps (`tcga_sbu_til_maps`) via NCI Imaging Data Commons (`https://portal.imaging.datacommons.cancer.gov/explore/filters/?analysis_results_id=TCGA-SBU-TIL-Maps`).
4. **CAMELYON16 & CAMELYON17 (CC0 1.0):** Download WSIs and XML annotations from `https://camelyon17.grand-challenge.org/Data/` or AWS Open Data (`s3://camelyon-dataset/`).
5. **MahmoodLab/UNI (`1024`-d) & CONCH v1.5 (`768`-d) (CC-BY-NC-ND 4.0):** Request gated academic access with an institutional email at `https://huggingface.co/MahmoodLab/UNI` and `https://huggingface.co/MahmoodLab/TITAN` (`conch_v1_5`), then set `export HF_TOKEN=<your_readonly_token>` locally in your shell environment (never commit tokens to files).
6. **ICMIL Classification Checkpoint (`c5trd795`, MIT):** Obtain `icmil-c5trd795.pt` from the upstream ICMIL repository (`https://github.com/injurise/ICMIL`, `arXiv:2606.06458`).

Copy `configs/paths.example.yaml` to `configs/paths.yaml` and point `DATA_ROOT`, `FEATURES_ROOT`, `RESULTS_ROOT`, and `CHECKPOINT_ROOT` to your local directories. Patient/slide split IDs are provided in `splits/`.

---

## Step-by-Step Full Reproduction Commands & Expected Runtimes

Run times below were measured on a single NVIDIA RTX 3080 Ti (12 GB VRAM):

1. **Extract / Prepare Patch Features** (`~15 min` HANCOCK archive unpack; `~3.5 h` TCGA-HNSC 450-slide `496.8 um -> 448 px` UNI extraction):
   ```bash
   python pipeline/download_hancock_uni.py
   python pipeline/hancock_table.py
   python pipeline/extract_tcga_hnsc_uni.py
   ```
2. **Run Locked Internal HANCOCK Survival Evaluation (`n = 136`, `60` draws across `C in {50, 100, 200}`)** (`~1.1 h` across all 10 slide-only + 6 multimodal baselines; `0.86 s/draw` for SurvICMIL):
   ```bash
   python pipeline/run_hancock_locked_eval.py
   ```
3. **Run Locked External TCGA-HNSC Survival Evaluation (`n = 448`, `100` draws across `C in {20, 30, 50, 100, 200}`)** (`~71 min` across all 10 models; `1.52 s/draw` for SurvICMIL):
   ```bash
   python pipeline/run_tcga_hnsc_external_eval.py
   ```
4. **Run Shortcut Gate, Artefact Audit, and TCGA-HNSC TIL Alignment (`n = 247`)** (`~2.1 h` total):
   ```bash
   python analyses/run_shortcut_gate_300tasks.py
   python analyses/run_artefact_audit.py
   python analyses/download_idc_til_maps.py
   python analyses/run_heatmap_til_analysis.py
   python analyses/run_posthoc_til_checks.py
   ```
5. **Run CAMELYON16 (`n = 48` tumour) & CAMELYON17 (`n = 50` XML) Localisation (Locked `1x` + Post-Hoc `4x`)** (`~38 min` locked `1x`; `~2.4 h` post-hoc `4x`):
   ```bash
   python analyses/camelyon_make_tile_labels.py
   python analyses/run_camelyon_localisation.py
   python analyses/run_camelyon_posthoc_4x.py
   ```
6. **Copy Authored Fig. 1 and Regenerate Paper Figures 2–5 and Summary Tables from `results/`** (`~12 s` on CPU):
   ```bash
   python figures/generate_paper_figures_and_tables.py --out-dir figures/output
   ```

---

## Expected Output Numbers (Verified in `paper/CLAIMS_LEDGER.csv`)

| Benchmark / Endpoint | Metric | Expected Value (`[95% CI]`) | Result File in `results/` |
| :--- | :--- | :--- | :--- |
| **Synthetic Shortcut Gate (`300` unseen tasks)** | Context-free `166`-feature Cox Uno C | `0.4952 [0.4838, 0.5066]` (`<= 0.53` pass) | `development_and_audits/phase4b_part2_shortcut_300tasks.json` |
| **HANCOCK Locked Test (`n = 136`, pooled `C=50,100,200`)** | SurvICMIL Uno C / IBS | `0.5633 [0.4858, 0.6408]` / `0.1910 [0.1562, 0.2270]` | `final_protocol_run/final_summary.json` |
| **HANCOCK Co-Primary Non-Inferiority vs. `ridge_cox_c16`** | `Delta Uno C` (`>-0.03`) / `Delta IBS` (`<+0.01`) | `-0.0043 [-0.0260, +0.0191]` / `-0.0049 [-0.0107, +0.0005]` | `final_protocol_run/final_summary.json` |
| **TCGA-HNSC External (`n = 448`, pooled `C=50,100,200`)** | SurvICMIL Uno C / IBS | `0.5509 [0.5257, 0.5771]` / `0.2184 [0.1884, 0.2489]` | `external_tcga_hnsc_run/external_summary.json` |
| **TCGA-HNSC Co-Primary Non-Inferiority vs. `ridge_cox_c16`** | `Delta Uno C` (`>-0.03`) / `Delta IBS` (`<+0.01`) | `+0.0026 [-0.0067, +0.0126]` / `-0.0003 [-0.0033, +0.0028]` | `external_tcga_hnsc_run/external_summary.json` |
| **Context-Label Permutation Control** | Pooled Uno C (HANCOCK / TCGA-HNSC) | `0.4961` / `0.4978` | `final_summary.json` & `external_summary.json` |
| **TCGA-HNSC TIL Alignment (`n = 247`)** | Slide-level Spearman `rho` / Within-slide `Real - rot180` | `-0.1936 (p = 0.0022)` / `-0.0181 (p = 0.9837, null)` | `heatmap_til/til_alignment_summary.json` |
| **CAMELYON16 Semi-Synthetic Survival (`n = 48`)** | SurvICMIL median tile AUROC (`beta = 1.0` / `beta = 0`) | `0.8260 [0.7851, 0.8751]` / did not exceed chance (`median 0.45; per-seed medians 0.28-0.74`) | `SEMISYNTH_PROTOCOL.md` (Appendix E Table S5) |
| **CAMELYON16 Tile Localisation (`n = 48`)** | Classification ICMIL median AUROC (locked `1x` / `4x+edge`) | `0.8448 [0.8052, 0.8833]` / `0.8761 [0.8429, 0.9034]` | `camelyon_localisation/results_camelyon16/localisation_summary.json` |
| **CAMELYON17 5-Centre LOCO (`n = 50`)** | Classification ICMIL median AUROC (locked `1x` / `4x+edge`) | `0.8093 [0.7023, 0.8651]` / `0.8572 [0.7462, 0.8989]` | `camelyon_localisation/results_camelyon17/localisation_summary.json` |

---

## Limitations

1. Histology-only survival concordance in HNSCC is modest across all evaluated methods (`Uno C = 0.5509–0.5885`), and locked tests establish **non-inferiority** rather than superiority over `ridge_cox_c16` or `abmil_cox`.
2. Clinical survival validation is currently limited to head and neck squamous cell carcinoma (HNSCC).
3. Context sizes `C in {20, 30, 50}` lie below the synthetic survival training interval `[72, 199]` and `C = 200` lies one bag above `199`.
4. Within-slide HNSCC survival risk maps did not spatially co-localise with AI-derived TIL coordinates; on pre-registered semi-synthetic Weibull outcomes in `CAMELYON16`, SurvICMIL localised risk-driving tumour tiles at `beta = 1.0` (`median 0.83`) and did not exceed chance when outcomes were independent of tumour at `beta = 0` (`median 0.45; per-seed medians 0.28-0.74`), whereas pixel-level ground truth for real clinical prognosis remains unavailable.
5. Under five-centre `CAMELYON17` leave-one-centre-out shift, synthetic-only attribution trailed supervised baselines on sub-millimetre ITC lesions and Centres 0 and 3.

---

## License & Third-Party Notices

- **Repository License:** All original SurvICMIL code, synthetic survival priors, attribution estimators, and evaluation scripts are released under the **MIT License** ([`LICENSE`](LICENSE)), **except** the isolated optional baseline package [`third_party/transmil_gpl/`](third_party/transmil_gpl/), which is adapted from TransMIL (`https://github.com/szc19990412/TransMIL`) and licensed under **GNU GPLv3** ([`third_party/transmil_gpl/LICENSE`](third_party/transmil_gpl/LICENSE)). `pipeline/mil_cox_models.py` imports `third_party.transmil_gpl` optionally; removing that directory leaves the remainder of the repository under MIT / Apache-2.0 / BSD-3-Clause terms.
- **Third-Party Components:** See [`NOTICE`](NOTICE) for complete attributions covering MIT-licensed ICMIL (`https://github.com/injurise/ICMIL`, [`third_party/icmil/`](third_party/icmil/)), Apache-2.0 `LowerPrecisionLayerNorm` from TabPFN ([`third_party/tabpfn_apache2/`](third_party/tabpfn_apache2/)), BSD-3-Clause `TransformerEncoderLayer` adapted from PyTorch ([`third_party/pytorch_bsd3/`](third_party/pytorch_bsd3/)), and external non-redistributed `nnMIL` (`https://github.com/Luoxd1996/nnMIL`, which has no license and must be cloned separately by the user if running `nnmil_cox`).

---

## Citation & Contact

If you use SurvICMIL in your research, please cite (`CITATION.cff` is also provided):

```bibtex
@article{hussain2026survicmil,
  title   = {In-Context Multiple-Instance Survival Prediction from Whole-Slide Images with a Model Trained Only on Synthetic Data},
  author  = {Hussain, Ali and Ali, Sikandar and Athar, Ali},
  journal = {arXiv preprint arXiv:[arXiv ID to fill]},
  year    = {2026},
  url     = {https://github.com/alihussainnrana/SurvICMIL}
}
```

- **Corresponding Author:** Ali Hussain (Department of Public Health and AI, Graduate School of Cancer Science and Policy, National Cancer Center, Goyang-si 10408, Republic of Korea; `alihussainnrana@ncc.re.kr`)
