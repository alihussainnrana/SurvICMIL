"""Unit & CPU smoke tests for slide-PCA25, IPCW metrics, attribution, protocol hashes, splits, and frozen checkpoint."""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from attribution.subset_attribution import (
    batched_survival_subset_attribution,
    compute_split_half_reliability,
    compute_subset_marginal_attribution,
)
from checkpoints.download_checkpoint import read_expected_sha256, verify_checkpoint_sha256
from pipeline.metrics import compute_eval_horizon_and_grid, evaluate_survival_predictions
from pipeline.slide_pca_ensemble import fit_context_slide_pca25_affine
from survicmil import SURVIVAL_ICMIL_ARCH, build_survival_icmil

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def test_context_slide_pca25_exact_affine_linearity_and_no_query_leakage() -> None:
    rng = np.random.default_rng(42)
    ctx_bags = [rng.standard_normal((rng.integers(25, 60), 128)).astype(np.float32) for _ in range(40)]
    qry_bag = rng.standard_normal((50, 128)).astype(np.float32)

    ctx_means = np.stack([b.mean(axis=0, dtype=np.float64) for b in ctx_bags], axis=0)
    pca_out = fit_context_slide_pca25_affine(ctx_means, pca_dim=25, seed=7)
    A_z, b_z = pca_out["A_z"], pca_out["b_z"]
    assert A_z.shape == (128, 25) and b_z.shape == (25,)

    # Mean of projected tiles equals projected slide mean
    proj_tiles = qry_bag @ A_z + b_z
    proj_mean = qry_bag.mean(axis=0) @ A_z + b_z
    assert np.allclose(proj_tiles.mean(axis=0), proj_mean, atol=1e-4)


def test_subset_attribution_and_ipcw_metrics() -> None:
    rng = np.random.default_rng(9)
    sub_idx = np.stack([rng.choice(30, size=10, replace=False) for _ in range(400)], axis=0)
    # Plant linear effect on tile 0
    scores = np.array([1.5 if (0 in s) else 0.0 for s in sub_idx], dtype=np.float64) + rng.normal(0, 0.05, size=400)
    c = compute_subset_marginal_attribution(sub_idx, scores, 30)
    rel = compute_split_half_reliability(sub_idx, scores, 30)
    assert int(np.argmax(c)) == 0
    assert rel["pearson_r"] > 0.85

    t_ctx = rng.uniform(20, 500, size=60)
    e_ctx = (rng.uniform(size=60) > 0.35)
    t_qry = rng.uniform(30, 450, size=30)
    e_qry = (rng.uniform(size=30) > 0.35)
    risk = -t_qry + rng.normal(0, 10, size=30)
    tau, grid = compute_eval_horizon_and_grid(t_ctx, e_ctx, t_qry)
    surv_mat = np.exp(-np.outer(np.exp((risk - risk.mean()) / 200.0), grid / 400.0))
    res = evaluate_survival_predictions(t_ctx, e_ctx, t_qry, e_qry, risk, surv_mat, tau=tau, eval_grid=grid)
    assert res["uno_c_index"] > 0.70 and 0.0 <= res["ibs"] <= 0.50


def test_protocols_sha256_and_split_disjointness() -> None:
    sums_txt = (REPO_ROOT / "protocols" / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(sums_txt) == 5
    for line in sums_txt:
        expected_hash, fname = line.split()
        assert _sha256(REPO_ROOT / "protocols" / fname) == expected_hash

    dev_ids = set(pd.read_csv(REPO_ROOT / "splits/hancock/dev_pool_all_610_ids.csv")["patient_id"])
    test_ids = set(pd.read_csv(REPO_ROOT / "splits/hancock/locked_test_all_153_ids.csv")["patient_id"])
    assert len(dev_ids) == 610 and len(test_ids) == 153
    assert len(dev_ids & test_ids) == 0


def test_checkpoint_manifest_and_downloader_verification(tmp_path: Path) -> None:
    expected = read_expected_sha256()
    assert expected == "6b6d526b909360f0ecc46692733e500c4a77d80426d1a2d607890c7a4b6a5e90"
    dummy = tmp_path / "dummy.pt"
    dummy.write_bytes(b"survicmil-test")
    dummy_sha = _sha256(dummy)
    assert verify_checkpoint_sha256(dummy, dummy_sha) == dummy_sha
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_checkpoint_sha256(dummy, "0" * 64)


def test_cpu_checkpoint_smoke_inference_and_attribution() -> None:
    ckpt_path = REPO_ROOT / "checkpoints" / "checkpoint_step_0004000.pt"
    if not ckpt_path.is_file():
        pytest.skip("checkpoint_step_0004000.pt not downloaded; run `python checkpoints/download_checkpoint.py`.")
    assert _sha256(ckpt_path) == "6b6d526b909360f0ecc46692733e500c4a77d80426d1a2d607890c7a4b6a5e90"

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = dict(ckpt.get("arch", SURVIVAL_ICMIL_ARCH))
    arch["gradient_checkpointing"] = False
    model = build_survival_icmil(arch)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    torch.manual_seed(0)
    X_ctx = torch.randn(1, 24, 20, 25)
    t_ctx = torch.rand(1, 24).clamp_min(1.0) * 100.0
    e_ctx = (torch.rand(1, 24) > 0.4).float()
    X_qry = torch.randn(1, 4, 20, 25)

    with torch.no_grad():
        out = model(X_ctx, t_ctx, e_ctx, X_qry)
    assert out["survival"].shape == (1, 4, 64)
    assert out["risk"].shape == (1, 4)
    assert torch.isfinite(out["risk"]).all()

    bag_30 = np.random.default_rng(0).standard_normal((30, 25)).astype(np.float32)
    attr = batched_survival_subset_attribution(model, X_ctx, t_ctx, e_ctx, bag_30, n_subsets=40, subset_size=20, batch_query_chunk=40, seed=0)
    assert attr["contributions"].shape == (30,)
    assert np.isfinite(attr["contributions"]).sum() >= 25


def test_transmil_optional_gpl_module_and_byte_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    import pipeline.mil_cox_models as mcm

    assert mcm.TransMILCox is not None
    torch.manual_seed(20261203)
    m = mcm._build_mil_model("transmil_cox")
    m.eval()
    torch.manual_seed(99)
    x1 = torch.randn(2, 20, 1024)
    mask1 = torch.ones(2, 20, dtype=torch.bool)
    mask1[1, 15:] = False
    x2 = torch.randn(1, 25, 1024)
    with torch.no_grad():
        y1 = m(x1, valid_mask=mask1)
        y2 = m(x2, valid_mask=None)
    assert hashlib.sha256(y1.numpy().tobytes()).hexdigest() == (
        "1ab94f527812c0b535ee2c457d16b99ebe1ea4a07f14504c68bcd19e9c8c5b94"
    )
    assert hashlib.sha256(y2.numpy().tobytes()).hexdigest() == (
        "4c3d7f5d0569f6ebd3908b5139298d51b16c874b52add4e99044dd9b38541c20"
    )

    monkeypatch.setattr(mcm, "TransMILCox", None)
    assert mcm._build_mil_model("abmil_cox") is not None
    with pytest.raises(ImportError, match="third_party.transmil_gpl"):
        mcm._build_mil_model("transmil_cox")


def test_authored_fig1_integrity_and_figure_generator_parity(tmp_path: Path) -> None:
    from PIL import Image
    from figures.generate_paper_figures_and_tables import (
        EXPECTED_FIG1_SHA256,
        copy_authored_fig1,
        generate_fig2_forest,
        generate_fig3_calibration_scaling,
        generate_fig4_checks_til,
    )

    src_fig1 = REPO_ROOT / "figures" / "fig1_method_stripped.png"
    assert src_fig1.is_file()
    raw_bytes = src_fig1.read_bytes()
    assert b"mxfile" not in raw_bytes
    with Image.open(src_fig1) as im:
        assert im.size == (7992, 2817)
        assert im.size[0] >= 2148
        assert "mxfile" not in im.info
    src_sha = _sha256(src_fig1)
    assert src_sha == EXPECTED_FIG1_SHA256

    copied = copy_authored_fig1(tmp_path)
    assert copied == tmp_path / "fig1_method_stripped.png"
    assert _sha256(copied) == EXPECTED_FIG1_SHA256
    assert not (tmp_path / "fig1_method.pdf").exists()

    for fn in (generate_fig2_forest, generate_fig3_calibration_scaling, generate_fig4_checks_til):
        p = fn(tmp_path)
        assert p.is_file() and p.stat().st_size > 5000
