"""Step B: Supervised Attention-Based Multiple Instance Learning (ABMIL; Ilse et al., 2018)
with exact Breslow Cox partial log-likelihood loss on primary-tumour UNI patch bags.

Uses disk-backed float32 memory-mapped bags + in-place mini-batch standardization so peak
resident RAM stays under 500 MB while evaluating 100% of patches on every slide.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import gc
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch import Tensor, nn

from pipeline.models import _neg_breslow_pll, breslow_survival_curves
from pipeline.dev_bag_loader import DevBagMemmapStore


@dataclass
class ABMILFoldResult:
    risk_scores_val: np.ndarray
    surv_probs_val: np.ndarray
    std_risk_oof_train: np.ndarray
    std_risk_val: np.ndarray
    extra_info: dict[str, Any]


def compute_bag_patch_stats_fast(
    store: DevBagMemmapStore,
    indices: np.ndarray | list[int],
) -> tuple[Tensor, Tensor]:
    """Compute exact per-coordinate mean and inverse std across all patches of ``indices``
    using precomputed float64 per-bag sufficient statistics.
    """
    idx_arr = np.asarray(indices, dtype=np.int64)
    n_tot = float(np.maximum(store.bag_counts[idx_arr].sum(), 1))
    mean = store.bag_sums[idx_arr].sum(axis=0) / n_tot
    var = np.maximum(store.bag_sq_sums[idx_arr].sum(axis=0) / n_tot - np.square(mean), 1e-12)
    inv_std = 1.0 / np.sqrt(var)
    return (
        torch.from_numpy(mean.astype(np.float32))[None, :],
        torch.from_numpy(inv_std.astype(np.float32))[None, :],
    )


def pack_bags_inplace(
    store: DevBagMemmapStore,
    indices: np.ndarray | list[int],
    *,
    mean_t: Tensor,
    inv_std_t: Tensor,
    max_patches: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[Tensor, Tensor, int]:
    """Pack bags for ``indices`` directly into a single preallocated float32 Tensor and
    standardize in-place to avoid temporary multi-GB copies.
    """
    idx_list = [int(i) for i in indices]
    counts: list[int] = []
    selections: list[np.ndarray | None] = []

    for idx in idx_list:
        m = int(store.bag_counts[idx])
        if max_patches is not None and m > max_patches:
            if rng is None:
                raise ValueError("rng required when max_patches is set.")
            sel = np.sort(rng.choice(m, size=max_patches, replace=False))
            selections.append(sel)
            counts.append(max_patches)
        else:
            selections.append(None)
            counts.append(m)

    total_p = int(sum(counts))
    X_out = torch.empty((total_p, 1024), dtype=torch.float32)
    out_np = X_out.numpy()

    cursor = 0
    for idx, sel, cnt in zip(idx_list, selections, counts):
        bag = store.get_bag(idx)
        if sel is None:
            out_np[cursor : cursor + cnt] = bag
        else:
            out_np[cursor : cursor + cnt] = bag[sel]
        cursor += cnt

    X_out.sub_(mean_t).mul_(inv_std_t)
    bag_idx_np = np.repeat(np.arange(len(idx_list), dtype=np.int64), counts)
    return X_out, torch.from_numpy(bag_idx_np), len(idx_list)


def predict_full_bags_chunked(
    model: nn.Module,
    store: DevBagMemmapStore,
    indices: np.ndarray,
    *,
    mean_t: Tensor,
    inv_std_t: Tensor,
    bag_chunk_size: int = 24,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Predict exact full-slide log-risk scores on 100% of patches per patient in chunks
    of ``bag_chunk_size`` patients (~250 MB peak RAM).
    """
    dev = torch.device(device)
    model.eval()
    n = len(indices)
    preds = np.empty(n, dtype=np.float64)
    with torch.inference_mode():
        for start in range(0, n, bag_chunk_size):
            end = min(start + bag_chunk_size, n)
            X_ch, b_ch, n_ch = pack_bags_inplace(
                store,
                indices[start:end],
                mean_t=mean_t,
                inv_std_t=inv_std_t,
                max_patches=None,
            )
            X_ch_d = X_ch.to(dev, non_blocking=True)
            b_ch_d = b_ch.to(dev, non_blocking=True)
            preds[start:end] = model(X_ch_d, b_ch_d, n_ch).detach().cpu().numpy().astype(np.float64)
            del X_ch, b_ch, X_ch_d, b_ch_d
    return preds


class GatedABMILCox(nn.Module):
    """Ilse et al. (2018) Gated Attention MIL network with a linear Cox log-hazard head."""

    def __init__(
        self,
        input_dim: int = 1024,
        d_hidden: int = 128,
        d_attn: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.d_hidden = int(d_hidden)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.attn_V = nn.Linear(d_hidden, d_attn)
        self.attn_U = nn.Linear(d_hidden, d_attn)
        self.attn_drop = nn.Dropout(dropout)
        self.attn_w = nn.Linear(d_attn, 1, bias=False)
        self.head_drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_hidden, 1, bias=False)

    def forward(self, X_flat: Tensor, bag_idx: Tensor, n_bags: int) -> Tensor:
        h = self.encoder(X_flat)
        gate = torch.tanh(self.attn_V(h)) * torch.sigmoid(self.attn_U(h))
        logits = self.attn_w(self.attn_drop(gate)).squeeze(-1)

        max_per_bag = torch.full((n_bags,), -torch.inf, dtype=logits.dtype, device=logits.device)
        max_per_bag.scatter_reduce_(0, bag_idx, logits, reduce="amax", include_self=True)
        exp_w = torch.exp(logits - max_per_bag[bag_idx])

        sum_per_bag = torch.zeros(n_bags, dtype=logits.dtype, device=logits.device)
        sum_per_bag.index_add_(0, bag_idx, exp_w)
        attn = exp_w / torch.clamp(sum_per_bag[bag_idx], min=1e-12)

        bag_emb = torch.zeros((n_bags, self.d_hidden), dtype=h.dtype, device=h.device)
        bag_emb.index_add_(0, bag_idx, attn.unsqueeze(-1) * h)
        eta = self.head(self.head_drop(bag_emb)).squeeze(-1)
        return eta


def _build_cox_risk_masks(t: np.ndarray, e: np.ndarray) -> tuple[Tensor, Tensor]:
    ev_idx = np.where(e == 1)[0]
    if len(ev_idx) == 0:
        raise ValueError("Cannot train Cox loss on fold with zero events.")
    risk_mask = t[None, :] >= t[ev_idx, None]
    return (
        torch.from_numpy(ev_idx.astype(np.int64)),
        torch.from_numpy(risk_mask),
    )


def cox_breslow_loss_torch(eta: Tensor, ev_idx: Tensor, risk_mask: Tensor) -> Tensor:
    """Exact Breslow negative partial log-likelihood averaged over events."""
    eta_c = torch.clamp(eta, -20.0, 20.0)
    neg_inf = torch.full(risk_mask.shape, -torch.inf, dtype=eta_c.dtype, device=eta_c.device)
    masked = torch.where(risk_mask, eta_c.unsqueeze(0), neg_inf)
    log_denom = torch.logsumexp(masked, dim=1)
    return torch.mean(log_denom - eta_c[ev_idx])


def _train_abmil_trajectory(
    store: DevBagMemmapStore,
    train_indices: np.ndarray,
    t_train: np.ndarray,
    e_train: np.ndarray,
    eval_indices: np.ndarray,
    *,
    eval_also_train: bool = False,
    checkpoint_epochs: tuple[int, ...],
    train_patch_cap: int = 256,
    lr: float = 5e-4,
    weight_decay: float = 1e-2,
    seed: int = 42,
    device: torch.device | str | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Train GatedABMILCox up to ``max(checkpoint_epochs)`` on ``train_indices`` and
    evaluate exact full-bag predictions at each checkpoint epoch.
    """
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    mean_t, inv_std_t = compute_bag_patch_stats_fast(store, train_indices)
    ev_idx_t, risk_mask_t = _build_cox_risk_masks(t_train, e_train)
    ev_idx_d = ev_idx_t.to(dev)
    risk_mask_d = risk_mask_t.to(dev)

    model = GatedABMILCox(input_dim=1024, d_hidden=128, d_attn=64, dropout=0.25).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    max_ep = max(checkpoint_epochs)
    ckpt_set = set(checkpoint_epochs)
    preds_tr_by_ep: dict[int, np.ndarray] = {}
    preds_ev_by_ep: dict[int, np.ndarray] = {}

    for ep in range(1, max_ep + 1):
        model.train()
        X_ep, bag_ep, n_ep = pack_bags_inplace(
            store,
            train_indices,
            mean_t=mean_t,
            inv_std_t=inv_std_t,
            max_patches=train_patch_cap,
            rng=rng,
        )
        X_ep_d = X_ep.to(dev, non_blocking=True)
        bag_ep_d = bag_ep.to(dev, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        eta_ep = model(X_ep_d, bag_ep_d, n_ep)
        loss = cox_breslow_loss_torch(eta_ep, ev_idx_d, risk_mask_d)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        del X_ep, bag_ep, X_ep_d, bag_ep_d

        if ep in ckpt_set:
            preds_ev_by_ep[ep] = predict_full_bags_chunked(
                model,
                store,
                eval_indices,
                mean_t=mean_t,
                inv_std_t=inv_std_t,
                bag_chunk_size=32,
                device=dev,
            )
            if eval_also_train:
                preds_tr_by_ep[ep] = predict_full_bags_chunked(
                    model,
                    store,
                    train_indices,
                    mean_t=mean_t,
                    inv_std_t=inv_std_t,
                    bag_chunk_size=32,
                    device=dev,
                )

    del model, optimizer, ev_idx_d, risk_mask_d
    gc.collect()
    return preds_tr_by_ep, preds_ev_by_ep


def fit_predict_abmil_cox_fold(
    store: DevBagMemmapStore,
    tr_idx: np.ndarray,
    t_tr: np.ndarray,
    e_tr: np.ndarray,
    va_idx: np.ndarray,
    eval_grid: np.ndarray,
    *,
    checkpoint_epochs: tuple[int, ...] = (5, 10, 15, 20, 25, 30),
    inner_folds: int = 3,
    train_patch_cap: int = 256,
    lr: float = 5e-4,
    weight_decay: float = 1e-2,
    seed: int = 42,
) -> ABMILFoldResult:
    """Fit ABMIL+Cox on outer training fold ``tr_idx`` with stratified inner CV epoch
    selection (Verweij-van Houwelingen cross-validated Breslow PLL), collect leak-free
    out-of-fold standardized risk scores on ``tr_idx`` for Step B2 clinical+ABMIL fusion,
    and refit on all ``tr_idx`` for ``best_epoch`` epochs to predict ``va_idx`` on full bags.
    """
    skf = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
    vvh_by_ep = {ep: 0.0 for ep in checkpoint_epochs}
    oof_std_by_ep = {ep: np.zeros(len(tr_idx), dtype=np.float64) for ep in checkpoint_epochs}

    for fold_k, (in_tr_local, in_va_local) in enumerate(skf.split(np.zeros(len(tr_idx)), e_tr.astype(int))):
        in_tr_global = tr_idx[in_tr_local]
        # Note: tr_idx contains both in_tr_local and in_va_local, so evaluating on tr_idx
        # once gives BOTH eta_all and eta_in = eta_all[in_tr_local] without double work!
        _, preds_all_tr = _train_abmil_trajectory(
            store,
            in_tr_global,
            t_tr[in_tr_local],
            e_tr[in_tr_local],
            tr_idx,
            eval_also_train=False,
            checkpoint_epochs=checkpoint_epochs,
            train_patch_cap=train_patch_cap,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed * 10 + fold_k + 1,
        )
        for ep in checkpoint_epochs:
            eta_all = preds_all_tr[ep]
            eta_in = eta_all[in_tr_local]
            fold_vvh = _neg_breslow_pll(eta_all, t_tr, e_tr) - _neg_breslow_pll(
                eta_in, t_tr[in_tr_local], e_tr[in_tr_local]
            )
            vvh_by_ep[ep] += fold_vvh

            mu = float(np.mean(eta_in))
            sd = float(np.std(eta_in))
            sd_safe = sd if sd > 1e-8 else 1.0
            oof_std_by_ep[ep][in_va_local] = (eta_all[in_va_local] - mu) / sd_safe

    best_epoch = min(checkpoint_epochs, key=lambda ep: vvh_by_ep[ep])
    best_vvh = float(vvh_by_ep[best_epoch])
    std_risk_oof_train = oof_std_by_ep[best_epoch]

    # Refit on 100% of outer training fold up to best_epoch and evaluate on full val bags
    preds_tr_final, preds_va_final = _train_abmil_trajectory(
        store,
        tr_idx,
        t_tr,
        e_tr,
        va_idx,
        eval_also_train=True,
        checkpoint_epochs=(best_epoch,),
        train_patch_cap=train_patch_cap,
        lr=lr,
        weight_decay=weight_decay,
        seed=seed * 10 + 99,
    )
    eta_tr_full = preds_tr_final[best_epoch]
    eta_va_full = preds_va_final[best_epoch]

    mu_tr = float(np.mean(eta_tr_full))
    sd_tr = float(np.std(eta_tr_full))
    sd_tr_safe = sd_tr if sd_tr > 1e-8 else 1.0
    std_risk_val = (eta_va_full - mu_tr) / sd_tr_safe

    surv_probs_val = breslow_survival_curves(eta_tr_full, t_tr, e_tr, eta_va_full, eval_grid)
    return ABMILFoldResult(
        risk_scores_val=eta_va_full,
        surv_probs_val=surv_probs_val,
        std_risk_oof_train=std_risk_oof_train,
        std_risk_val=std_risk_val,
        extra_info={
            "selected_epoch": int(best_epoch),
            "inner_cv_vvh_nll": round(best_vvh, 4),
            "vvh_by_epoch": {str(k): round(float(v), 4) for k, v in vvh_by_ep.items()},
        },
    )
