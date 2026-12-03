"""Unit tests for SurvivalICMIL architecture, discrete-time survival loss, and shortcut-free prior."""
from __future__ import annotations

import inspect
import numpy as np
import torch

from icmil.datagen.priors.survival import finalize_survival_task
from survicmil import (
    SURVIVAL_ICMIL_ARCH,
    SurvivalICMIL,
    build_survival_icmil,
    discrete_time_survival_loss,
)


def test_survival_icmil_forward_contract_and_loss() -> None:
    assert list(inspect.signature(SurvivalICMIL.forward).parameters) == [
        "self", "X_train", "t_train", "e_train", "X_test",
    ]
    arch = dict(SURVIVAL_ICMIL_ARCH)
    arch["gradient_checkpointing"] = False
    model = build_survival_icmil(arch)
    model.eval()

    X_tr = torch.randn(2, 12, 6, 25)
    t_tr = torch.rand(2, 12).clamp_min(0.1) * 10.0
    e_tr = (torch.rand(2, 12) > 0.4).float()
    X_te = torch.randn(2, 5, 6, 25)
    t_te = torch.rand(2, 5).clamp_min(0.1) * 10.0
    e_te = (torch.rand(2, 5) > 0.4).float()

    with torch.no_grad():
        out = model(X_tr, t_tr, e_tr, X_te)
        # Verify zero query-to-query leakage: perturbing query bag 1..4 must not alter query bag 0
        X_te_mod = X_te.clone()
        X_te_mod[:, 1:] = torch.randn_like(X_te_mod[:, 1:]) * 50.0
        out_mod = model(X_tr, t_tr, e_tr, X_te_mod)

    surv = out["survival"]
    assert surv.shape == (2, 5, 64)
    assert torch.isfinite(surv).all()
    assert (surv >= 0.0).all() and (surv <= 1.0).all()
    assert (surv[:, :, 1:] <= surv[:, :, :-1] + 1e-6).all()
    assert torch.allclose(out["risk"][:, 0], out_mod["risk"][:, 0], atol=1e-5)

    loss = discrete_time_survival_loss(out["hazard_logits"], out["time_scale"], t_te, e_te)
    assert torch.isfinite(loss)


def test_shortcut_free_prior_finalizer() -> None:
    torch.manual_seed(1234)
    X_all = torch.randn(164, 20, 25)
    raw_all = torch.randn(164, 3) * 5.0

    X_task, y_surv = finalize_survival_task(
        X_all=X_all, raw_risk_all=raw_all,
        n_bags=100, n_train=80, censoring_range=(0.20, 0.80),
    )
    assert X_task.shape == (100, 20, 25)
    assert y_surv.shape == (100, 3)
    assert torch.all(y_surv[:, 0] > 0)
    assert set(y_surv[:, 1].tolist()).issubset({0.0, 1.0})
