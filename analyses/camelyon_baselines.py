"""Baselines for CAMELYON16 / CAMELYON17 Patch Attribution Localisation (AMENDMENT_01).

Fixed pre-specified baselines trained on the EXACT SAME C = 96 context slides per fold/draw as ICMIL:
1. Random baseline: seeded Gaussian noise per tile (seed = 100_000 + slide_idx).
2. Linear baseline: L2 logistic regression on standardized mean-pooled 768-d CONCH v1.5 features
   (inner 5-fold stratified CV over C in {0.01, 0.1, 1.0, 10.0, 100.0} on the 96 context slides
   of the same fold/draw); tile score = w . x_tile_std, averaged across the 5 draws.
3. ABMIL attention baseline: GatedABMILBinary (Ilse et al., 2018; input_dim inferred from features
   [768 for CONCH v1.5], d_hidden=128, d_attn=64, dropout=0.25, BCEWithLogitsLoss with pos_weight,
   AdamW(lr=5e-4, weight_decay=1e-2), epochs=30, train_patch_cap=512, patch standardization fitted
   strictly on the 96 context slides of the same fold/draw). Tile score = full-bag softmax attention
   weight a_i on that fold's query slides, averaged across the 5 draws.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
import torch
from torch import Tensor, nn

LINEAR_C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
ABMIL_CONFIG: dict[str, Any] = {
    "input_dim": 768,
    "d_hidden": 128,
    "d_attn": 64,
    "dropout": 0.25,
    "lr": 5e-4,
    "weight_decay": 1e-2,
    "epochs": 30,
    "train_patch_cap": 512,
}


def compute_random_tile_scores(n_tiles_per_slide: list[int], base_seed: int = 100_000) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for idx, n_t in enumerate(n_tiles_per_slide):
        rng = np.random.default_rng(base_seed + idx)
        out.append(rng.standard_normal(n_t).astype(np.float64))
    return out


def compute_linear_tile_scores_for_draw(
    bags: list[np.ndarray],
    slide_means: np.ndarray,
    slide_labels: np.ndarray,
    ctx_idx: np.ndarray,
    qry_idx: np.ndarray,
    seed: int,
) -> tuple[dict[int, np.ndarray], dict[int, float]]:
    """Fit L2 logistic regression on mean-pooled features of ctx_idx (standardized on ctx_idx)
    and score every tile of qry_idx by w . x_tile_std.
    """
    X_ctx = slide_means[ctx_idx].astype(np.float64)
    y_ctx = slide_labels[ctx_idx].astype(np.int64)
    mu = X_ctx.mean(axis=0, keepdims=True)
    sd = np.maximum(X_ctx.std(axis=0, keepdims=True), 1e-6)
    X_ctx_std = (X_ctx - mu) / sd

    n_pos = int(np.sum(y_ctx == 1))
    n_neg = int(np.sum(y_ctx == 0))
    n_cv = min(5, n_pos, n_neg)
    if n_cv >= 2:
        clf = LogisticRegressionCV(
            Cs=list(LINEAR_C_GRID),
            cv=StratifiedKFold(n_splits=n_cv, shuffle=True, random_state=seed),
            l1_ratios=(0.0,),
            scoring="roc_auc",
            solver="lbfgs",
            max_iter=1000,
            random_state=seed,
            use_legacy_attributes=True,
        )
        clf.fit(X_ctx_std, y_ctx)
    else:
        clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=seed)
        clf.fit(X_ctx_std, y_ctx)

    w = clf.coef_.reshape(-1).astype(np.float64)
    mu_1d = mu.reshape(-1)
    sd_1d = sd.reshape(-1)

    tile_scores: dict[int, np.ndarray] = {}
    slide_probs: dict[int, float] = {}
    for qi in qry_idx:
        qi_i = int(qi)
        x_tiles_std = (bags[qi_i].astype(np.float64) - mu_1d) / sd_1d
        tile_scores[qi_i] = x_tiles_std @ w
        x_m_std = (slide_means[qi_i : qi_i + 1].astype(np.float64) - mu) / sd
        slide_probs[qi_i] = float(clf.predict_proba(x_m_std)[0, 1])

    return tile_scores, slide_probs


class GatedABMILBinary(nn.Module):
    """Ilse et al. (2018) Gated Attention MIL for binary classification."""

    def __init__(
        self,
        input_dim: int = 768,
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
        self.head = nn.Linear(d_hidden, 1)

    def forward_flat(self, X_flat: Tensor, bag_idx: Tensor, n_bags: int) -> Tensor:
        h = self.encoder(X_flat)
        gate = torch.tanh(self.attn_V(h)) * torch.sigmoid(self.attn_U(h))
        logits = self.attn_w(self.attn_drop(gate)).squeeze(-1)

        max_b = torch.full((n_bags,), -torch.inf, dtype=logits.dtype, device=logits.device)
        max_b.scatter_reduce_(0, bag_idx, logits, reduce="amax", include_self=True)
        exp_w = torch.exp(logits - max_b[bag_idx])
        sum_b = torch.zeros(n_bags, dtype=logits.dtype, device=logits.device)
        sum_b.index_add_(0, bag_idx, exp_w)
        attn = exp_w / torch.clamp(sum_b[bag_idx], min=1e-12)

        bag_emb = torch.zeros((n_bags, self.d_hidden), dtype=h.dtype, device=h.device)
        bag_emb.index_add_(0, bag_idx, attn.unsqueeze(-1) * h)
        return self.head(self.head_drop(bag_emb)).squeeze(-1)

    @torch.no_grad()
    def predict_single_bag_with_attention(self, x_bag: Tensor) -> tuple[float, np.ndarray]:
        h = self.encoder(x_bag)
        gate = torch.tanh(self.attn_V(h)) * torch.sigmoid(self.attn_U(h))
        logits = self.attn_w(gate).squeeze(-1)
        attn = torch.softmax(logits, dim=0)
        bag_emb = torch.sum(attn.unsqueeze(-1) * h, dim=0, keepdim=True)
        prob = float(torch.sigmoid(self.head(bag_emb).squeeze()).item())
        return prob, attn.detach().cpu().numpy().astype(np.float64)


def compute_abmil_tile_scores_for_draw(
    bags: list[np.ndarray],
    slide_labels: np.ndarray,
    ctx_idx: np.ndarray,
    qry_idx: np.ndarray,
    seed: int,
    device: torch.device,
    *,
    config: dict[str, Any] | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, float]]:
    """Train GatedABMILBinary strictly on ctx_idx (the exact 96 context slides of this fold/draw)
    and return full-bag softmax attention weights & slide probabilities on qry_idx.
    """
    cfg = dict(ABMIL_CONFIG)
    if config:
        cfg.update(config)

    feat_dim = int(bags[int(ctx_idx[0])].shape[1])
    y_all = slide_labels.astype(np.int64)

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    # Patch-level standardization fitted strictly on ctx_idx
    s_sum = np.zeros(feat_dim, dtype=np.float64)
    s_sq = np.zeros(feat_dim, dtype=np.float64)
    n_tot = 0
    for ti in ctx_idx:
        arr = bags[int(ti)].astype(np.float64)
        s_sum += arr.sum(axis=0)
        s_sq += np.square(arr).sum(axis=0)
        n_tot += len(arr)
    mu = s_sum / max(n_tot, 1)
    inv_sd = 1.0 / np.sqrt(np.maximum(s_sq / max(n_tot, 1) - np.square(mu), 1e-12))
    mu_t = torch.from_numpy(mu.astype(np.float32)).to(device).unsqueeze(0)
    inv_sd_t = torch.from_numpy(inv_sd.astype(np.float32)).to(device).unsqueeze(0)

    model = GatedABMILBinary(
        input_dim=feat_dim,
        d_hidden=int(cfg["d_hidden"]),
        d_attn=int(cfg["d_attn"]),
        dropout=float(cfg["dropout"]),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    y_tr_t = torch.from_numpy(y_all[ctx_idx].astype(np.float32)).to(device)
    n_pos_tr = float(np.sum(y_all[ctx_idx] == 1))
    n_neg_tr = float(np.sum(y_all[ctx_idx] == 0))
    pos_weight = torch.tensor([max(n_neg_tr / max(n_pos_tr, 1.0), 1.0)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    cap = int(cfg["train_patch_cap"])
    for _ep in range(int(cfg["epochs"])):
        model.train()
        parts: list[np.ndarray] = []
        b_ids: list[np.ndarray] = []
        for bi, ti in enumerate(ctx_idx):
            bag = bags[int(ti)]
            m = len(bag)
            if m > cap:
                sel = rng.choice(m, size=cap, replace=False)
                sub = bag[sel]
            else:
                sub = bag
            parts.append(sub.astype(np.float32, copy=False))
            b_ids.append(np.full(len(sub), bi, dtype=np.int64))
        X_ep = torch.from_numpy(np.concatenate(parts, axis=0)).to(device)
        X_ep = (X_ep - mu_t) * inv_sd_t
        bag_ep = torch.from_numpy(np.concatenate(b_ids, axis=0)).to(device)
        opt.zero_grad(set_to_none=True)
        logits_ep = model.forward_flat(X_ep, bag_ep, len(ctx_idx))
        loss = criterion(logits_ep, y_tr_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        opt.step()

    model.eval()
    attn_out: dict[int, np.ndarray] = {}
    prob_out: dict[int, float] = {}
    for qi in qry_idx:
        qi_i = int(qi)
        x_q = torch.from_numpy(bags[qi_i].astype(np.float32, copy=True)).to(device)
        x_q = (x_q - mu_t) * inv_sd_t
        prob_q, attn_q = model.predict_single_bag_with_attention(x_q)
        prob_out[qi_i] = prob_q
        attn_out[qi_i] = attn_q

    return attn_out, prob_out
