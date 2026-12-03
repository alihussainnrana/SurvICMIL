# Reproducibility Guide, Hardware, Seeds, and Deviation Audit (`REPRODUCIBILITY.md`)

## 1. Hardware and Software Environment Used for Paper Results

- **Workstation GPU:** Single NVIDIA GeForce **RTX 3080 Ti (12 GB VRAM)** (`bfloat16` CUDA autocast enabled for SurvICMIL backbone layers).
- **OS & Python:** Windows 10/11 (x86_64), Python `3.11.0`, PyTorch `2.14.1+cu126`, `scikit-survival==0.28.0`, `scikit-learn==1.9.1`, `scipy==1.17.1` (exact pinned versions in `requirements.txt` and `environment.yml`).
- **Measured Wall-Clock Runtimes (RTX 3080 Ti 12 GB):**
  - Synthetic pretraining continuation (`steps 2,000 -> 4,000` on `256,000` zero-reuse widened tasks, `K=20`, `n_ctx in [72, 199]`): ~`3.4 h` offline once.
  - Locked HANCOCK internal evaluation (`60` draws across `C in {50, 100, 200}`, `10` slide-only + `6` clinical/multimodal models + `B=2,000` bootstrap): `0.86 s/draw` for SurvICMIL (`58.96 s` final bootstrap aggregation after draw caching; `~62 s/draw` for `nnmil_cox`).
  - Locked TCGA-HNSC external evaluation (`100` draws across `C in {20, 30, 50, 100, 200}`, `10` slide-only models + `B=2,000` bootstrap + calibration): single uninterrupted `4,278.84 s` (`71.3 min`) run (`1.52 s/draw` for SurvICMIL).
  - Locked TCGA-HNSC spatial & slide-level TIL analysis (`248` query slides, `50,000` subsets/slide): `~1.9 h`.
  - CAMELYON16 (`128` slides, `5 x 4`-fold CV, `C=96`) & CAMELYON17 (`215` slides, `5`-centre LOCO, `C=96`) locked `1x` classification localisation: `~38 min` combined; post-hoc `4x` (`~881` median appearances/tile): `~2.4 h`; pre-registered CAMELYON16 semi-synthetic Weibull survival attribution (`4x`, `20` outcome series across `beta in {0, 0.5, 1, 2}`): `171.04 min`.

---

## 2. Deterministic Seeds

- **HANCOCK 80/20 Dev vs. Locked Test Split:** `seed = 20261112` (`StratifiedShuffleSplit` on `os_event`).
- **SurvICMIL Pretraining (`train_surv.py`):** `seed = 20261119` (warm-started from `icmil-c5trd795`).
- **Context Draw & Subset Sampling (`ens50x20`):** Deterministic per-`(C, draw)` seeds recorded in `results/final_protocol_run/draw_manifest.csv` and `results/external_tcga_hnsc_run/draw_manifest.csv`.
- **Patient-Cluster Bootstrap (`B = 2,000`):**
  - Per-`C` single-model CIs: `2_000_000 + model_idx * 1000 + C`
  - Pooled (`C in {50, 100, 200}`) single-model CIs: `2_000_000 + model_idx * 1000`
  - Pooled paired-difference CIs (`SurvICMIL - baseline`): `2_200_000 + pair_idx * 1000`
- **CAMELYON16 (`5 x 4` StratifiedKFold) & CAMELYON17 (`5` LOCO draws):** Fixed seeds documented in `protocols/AMENDMENT_01.md` and `analyses/run_camelyon_localisation.py`.

---

## 3. Operational Disclosure: Locked HANCOCK Script Restarts

As reported in Section IV-C and Appendix A of the manuscript, `pipeline/run_hancock_locked_eval.py` required four script restarts during locked HANCOCK execution before bootstrap aggregation completed (`58.96 s` in Run 4):
1. **Run 1:** Startup `ImportError` prior to model execution.
2. **Run 2:** NTFS `WinError 32` (`PermissionError`) while releasing temporary `np.memmap` buffers after per-draw predictions were cached.
3. **Run 3:** Summary JSON `KeyError` after all per-draw `.npz` files were cached.
4. **Run 4:** Summary-key fix followed by clean `B = 2,000` patient-cluster bootstrap completion (`58.96 s`).

All `16` SHA-256-protected files (checkpoint, split tables, `PROTOCOL.md`, and evaluation modules) matched byte-for-byte before Run 1 and after Run 4, and no test metrics were inspected beforehand. External TCGA-HNSC (`run_tcga_hnsc_external_eval.py`) ran in one uninterrupted pass (`4,278.84 s`).

---

## 4. Code-vs-Protocol Deviation Audit Pointer

To keep the five frozen pre-registration markdown files in `protocols/` byte-identical to their locked SHA-256 checksums (`protocols/SHA256SUMS.txt`), minor implementation details where executed scripts differed from early protocol prose are catalogued in **Appendix A (Table S1)** of the companion manuscript (`arxiv/main.pdf` and Zenodo `appendices.pdf` / `tables/protocol_deviations_14items.csv`). Key source locations in this repository:
- Context PC standard-deviation floors (`1e-12`, `1e-8` at `C = 20`, `1e-6` in CAMELYON): `pipeline/slide_pca_ensemble.py`, `pipeline/run_tcga_hnsc_external_eval.py`, `analyses/run_camelyon_localisation.py`.
- Clinical SIC pre-standardization (`standardize=False`): `pipeline/models.py`.
- Pooled single-model bootstrap seed (`2_000_000 + m_idx * 1000`) and quintile calibration (`quintile_ece`, WLS `quintile_slope`, `CITL`): `pipeline/run_hancock_locked_eval.py`, `pipeline/run_tcga_hnsc_external_eval.py`.
- TransMIL attention block dropout (`0.1` inside `_TransLayerSDPA`, `0.25` on `_fc1`): `third_party/transmil_gpl/transmil_cox.py`.
- Paired RNG streams for 50,000-subset TIL split-halves and full-frame DICOM-SEG integration: `analyses/run_heatmap_til_analysis.py`.
- Pre-lock `AMENDMENT_01.md` (`C = 96`, CONCH v1.5 512 px), exclusive `np.random.randint` upper bounds (`[72, 100]` and `[72, 199]`), HANCOCK dev event count (`155` true deaths vs. `148` prose typo), and `496.8 um -> 448 px` UNI parity (`0.9999`): `protocols/AMENDMENT_01.md` and `results/development_and_audits/`.
