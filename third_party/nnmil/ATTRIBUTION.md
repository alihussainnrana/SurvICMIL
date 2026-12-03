# nnMIL & Baseline Aggregator Attribution

- **nnMIL** (`pipeline/mil_cox_models.py`): Upstream `https://github.com/Luoxd1996/nnMIL` (commit
  `e92e8a0cf72dc1beb2a5915e27ca128af45fcb40`; Luo, Xiang, Ji, and Li, *Nature Biomedical Engineering*,
  2026, `doi:10.1038/s41551-026-01767-8`) carries **no open-source license** and is **not redistributed**
  in this repository. To run the `nnmil_cox` comparator, users must supply their own local clone at
  `nnmil_orig/`, which `pipeline/mil_cox_models.py` loads dynamically via `importlib`.
- **TransMIL-Cox** (`third_party/transmil_gpl/`): Adapted from `https://github.com/szc19990412/TransMIL`
  (Shao et al., NeurIPS 2021) under the **GNU General Public License v3.0** (`third_party/transmil_gpl/LICENSE`)
  and loaded as an optional module by `pipeline/mil_cox_models.py`.
- **ABMIL** (Ilse et al., ICML 2018), **CLAM** (Lu et al., *Nat. Biomed. Eng.* 2021), and
  **DSMIL** (Li et al., CVPR 2021) aggregators in `pipeline/abmil.py`, `pipeline/mil_cox_models.py`,
  and `analyses/camelyon_baselines.py` are clean-room PyTorch implementations from the published papers.
- **TabICL** (`tabicl`, Qu et al., ICML 2025, BSD-3-Clause / Apache-2.0) is imported as an external
  package for causal MLP/tree sampling inside `survicmil/datagen/`.
