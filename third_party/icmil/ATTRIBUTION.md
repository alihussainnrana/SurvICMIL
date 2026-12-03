# ICMIL Attribution

`survicmil/` (`icmil/`) builds on the Perceiver-style instance and asymmetric inter-bag
backbone and three-arm structural causal MIL prior of **In-Context Multiple Instance Learning (ICMIL)**
(Alexander Möllers, Marvin Sextro, Julius Hense, Gabriel Dernbach, and Klaus-Robert Müller,
`arXiv:2606.06458`; `https://github.com/injurise/ICMIL`, commit `0cc4c608`), distributed under
the MIT License (`third_party/icmil/LICENSE`).

`models/attention.py` (`LowerPrecisionLayerNorm`) also incorporates Apache-2.0 code from TabPFN v2.6
(`third_party/tabpfn_apache2/`), and `models/blocks.py` (`TransformerEncoderLayer`) adapts BSD-3-Clause
code from PyTorch (`third_party/pytorch_bsd3/`).
