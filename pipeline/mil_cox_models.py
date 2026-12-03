"""Phase 4C Part A: Supervised MIL + Cox baselines on UNI patch bags and RSF on slide-PCA16.

Implements five supervised MIL survival baselines trained strictly on the context patients
of each draw with inner stratified cross-validation inside the context set:
  1. abmil_cox    : Gated ABMIL (Ilse et al., 2018) with Breslow Cox loss
  2. transmil_cox : TransMIL (Shao et al., NeurIPS 2021) with PPEG + 2 SDPA Transformer layers + Cox loss
  3. dsmil_cox    : DSMIL (Li et al., CVPR 2021) dual-stream max-pool + critical-instance attention + Cox loss
  4. clam_cox     : CLAM-SB (Lu et al., Nature BME 2021) gated attention + top/bottom-k instance clustering + Cox loss
  5. nnmil_cox    : Official public nnMIL SimpleMIL (https://github.com/Luoxd1996/nnMIL,
                    commit e92e8a0cf72dc1beb2a5915e27ca128af45fcb40) with Breslow Cox loss

Plus:
  6. rsf_c16      : Random Survival Forest (sksurv) on context-only slide-PCA16 with inner-CV tuning.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import gc
import importlib.util
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored
import torch
from torch import Tensor, nn
import torch.nn.functional as F

EVAL_ROOT = Path(__file__).resolve().parents[1]
NNMIL_ORIG_ROOT = EVAL_ROOT / "nnmil_orig"
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from pipeline.abmil import (
    GatedABMILCox,
    _build_cox_risk_masks,
    compute_bag_patch_stats_fast,
    cox_breslow_loss_torch,
)
from pipeline.metrics import make_sksurv_y
from pipeline.models import ModelPrediction, _neg_breslow_pll, breslow_survival_curves
from pipeline.dev_bag_loader import DevBagMemmapStore


_CACHED_NNMIL_CLS = None


def _get_official_nnmil_simple_mil():
    global _CACHED_NNMIL_CLS
    if _CACHED_NNMIL_CLS is not None:
        return _CACHED_NNMIL_CLS
    mod_path = NNMIL_ORIG_ROOT / "network_architecture" / "models" / "simple_mil.py"
    if not mod_path.is_file():
        raise FileNotFoundError(
            f"Official nnMIL SimpleMIL not found at {mod_path}. "
            "Clone https://github.com/Luoxd1996/nnMIL (commit e92e8a0cf72dc1beb2a5915e27ca128af45fcb40) "
            "into nnmil_orig/ to run the nnmil_cox baseline (see NOTICE and third_party/nnmil/ATTRIBUTION.md)."
        )
    spec = importlib.util.spec_from_file_location("_nnmil_orig_simple_mil", str(mod_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _CACHED_NNMIL_CLS = mod.SimpleMIL
    return _CACHED_NNMIL_CLS


# --------------------------------------------------------------------------- #
# GPU-resident context bag helpers (eliminates CPU->GPU copy & sync overhead)
# --------------------------------------------------------------------------- #
def _load_raw_bags_to_gpu_f16(
    store: DevBagMemmapStore,
    indices: np.ndarray,
    device: torch.device,
    ram_bags_f16: list[np.ndarray] | None = None,
) -> dict[int, Tensor]:
    """Copy raw float16 patch bags for ``indices`` onto ``device`` once (~0.3-1.1 GB VRAM)."""
    out: dict[int, Tensor] = {}
    for idx_np in indices:
        idx = int(idx_np)
        arr = ram_bags_f16[idx] if ram_bags_f16 is not None else np.array(store.get_bag(idx), dtype=np.float16, copy=True)
        out[idx] = torch.from_numpy(arr).to(device=device, dtype=torch.float16, non_blocking=True)
    return out


def _sample_standardized_padded_gpu(
    raw_gpu_bags: dict[int, Tensor],
    indices: np.ndarray,
    mean_d: Tensor,
    inv_std_d: Tensor,
    *,
    max_patches: int,
    gen: torch.Generator,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Sample up to ``max_patches`` per bag on GPU and standardize in float32 -> (B, N_max, 1024), mask (B, N_max)."""
    b_size = len(indices)
    sampled: list[Tensor] = []
    counts: list[int] = []
    for idx_np in indices:
        bag = raw_gpu_bags[int(idx_np)]
        m = bag.shape[0]
        if m > max_patches:
            sel = torch.randint(0, m, (max_patches,), generator=gen, device=device)
            sub = bag.index_select(0, sel)
        else:
            sub = bag
        sampled.append(sub)
        counts.append(sub.shape[0])

    n_max = max(counts)
    X_pad = torch.zeros((b_size, n_max, 1024), dtype=torch.float32, device=device)
    mask = torch.zeros((b_size, n_max), dtype=torch.bool, device=device)
    for bi, (sub, cnt) in enumerate(zip(sampled, counts)):
        X_pad[bi, :cnt] = (sub.float() - mean_d) * inv_std_d
        mask[bi, :cnt] = True
    return X_pad, mask


def _sample_standardized_flat_gpu(
    raw_gpu_bags: dict[int, Tensor],
    indices: np.ndarray,
    mean_d: Tensor,
    inv_std_d: Tensor,
    *,
    max_patches: int,
    gen: torch.Generator,
    device: torch.device,
) -> tuple[Tensor, Tensor, int]:
    """Sample up to ``max_patches`` per bag on GPU and pack flat (P_tot, 1024), bag_idx (P_tot,)."""
    parts: list[Tensor] = []
    bag_ids: list[Tensor] = []
    for bi, idx_np in enumerate(indices):
        bag = raw_gpu_bags[int(idx_np)]
        m = bag.shape[0]
        if m > max_patches:
            sel = torch.randint(0, m, (max_patches,), generator=gen, device=device)
            sub = bag.index_select(0, sel)
        else:
            sub = bag
        parts.append((sub.float() - mean_d) * inv_std_d)
        bag_ids.append(torch.full((sub.shape[0],), bi, dtype=torch.long, device=device))
    return torch.cat(parts, dim=0), torch.cat(bag_ids, dim=0), len(indices)


# --------------------------------------------------------------------------- #
# 2. TransMIL + Cox (Optional GPLv3 Module in third_party/transmil_gpl/)
# --------------------------------------------------------------------------- #
try:
    from third_party.transmil_gpl.transmil_cox import TransMILCox, _PPEG, _TransLayerSDPA
except ImportError:
    TransMILCox = None  # type: ignore[assignment,misc]
    _PPEG = None  # type: ignore[assignment,misc]
    _TransLayerSDPA = None  # type: ignore[assignment,misc]


# --------------------------------------------------------------------------- #
# 3. DSMIL + Cox (Li et al., CVPR 2021)
# --------------------------------------------------------------------------- #
class DSMILCox(nn.Module):
    """Dual-Stream MIL (Li et al., CVPR 2021) adapted to Cox survival."""

    def __init__(self, input_dim: int = 1024, d_hidden: int = 256, d_q: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.d_hidden = d_hidden
        self.d_q = d_q
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.inst_head = nn.Linear(d_hidden, 1, bias=False)
        self.q_proj = nn.Linear(d_hidden, d_q)
        self.v_proj = nn.Sequential(nn.Linear(d_hidden, d_hidden), nn.GELU(), nn.Dropout(dropout))
        self.bag_head = nn.Linear(d_hidden, 1, bias=False)

    def forward(self, x: Tensor, valid_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        h = self.encoder(x)
        inst_scores = self.inst_head(h).squeeze(-1)
        if valid_mask is not None:
            inst_scores_masked = inst_scores.masked_fill(~valid_mask, -1e9)
        else:
            inst_scores_masked = inst_scores

        max_scores, crit_idx = inst_scores_masked.max(dim=1)
        q = self.q_proj(h)
        v = self.v_proj(h)
        q_crit = q.gather(1, crit_idx[:, None, None].expand(-1, 1, self.d_q))
        sim = torch.bmm(q, q_crit.transpose(1, 2)).squeeze(-1) / math.sqrt(float(self.d_q))
        if valid_mask is not None:
            sim = sim.masked_fill(~valid_mask, -1e9)
        attn = F.softmax(sim, dim=1)
        bag_emb = torch.bmm(attn.unsqueeze(1), v).squeeze(1)
        bag_scores = self.bag_head(bag_emb).squeeze(-1)
        return bag_scores, max_scores


# --------------------------------------------------------------------------- #
# 4. CLAM-SB + Cox (Lu et al., Nature BME 2021) — Vectorized GPU instance loss
# --------------------------------------------------------------------------- #
class CLAMSB_Cox(nn.Module):
    """CLAM Single-Branch (Lu et al., Nature BME 2021) with gated attention + vectorized
    top/bottom-k instance clustering regularizer adapted to Cox survival.
    """

    def __init__(
        self,
        input_dim: int = 1024,
        d_hidden: int = 256,
        d_attn: int = 128,
        dropout: float = 0.25,
        k_sample: int = 8,
    ) -> None:
        super().__init__()
        self.k_sample = int(k_sample)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, d_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.attn_V = nn.Linear(d_hidden, d_attn)
        self.attn_U = nn.Linear(d_hidden, d_attn)
        self.attn_drop = nn.Dropout(dropout)
        self.attn_w = nn.Linear(d_attn, 1, bias=False)
        self.bag_head = nn.Linear(d_hidden, 1, bias=False)
        self.inst_classifier = nn.Linear(d_hidden, 2)

    def forward(self, x: Tensor, valid_mask: Tensor | None = None, return_inst_loss: bool = False) -> tuple[Tensor, Tensor]:
        h = self.encoder(x)
        gate = torch.tanh(self.attn_V(h)) * torch.sigmoid(self.attn_U(h))
        a_raw = self.attn_w(self.attn_drop(gate)).squeeze(-1)
        if valid_mask is not None:
            a_masked = a_raw.masked_fill(~valid_mask, -1e9)
        else:
            a_masked = a_raw
        attn = F.softmax(a_masked, dim=1)
        bag_emb = torch.bmm(attn.unsqueeze(1), h).squeeze(1)
        eta = self.bag_head(bag_emb).squeeze(-1)

        inst_loss = torch.zeros((), device=x.device, dtype=x.dtype)
        if return_inst_loss:
            b_size, n_len, d_h = h.shape
            k_eff = min(self.k_sample, max(1, n_len // 2))
            if valid_mask is not None:
                a_top = a_raw.masked_fill(~valid_mask, -1e9)
                a_bot = a_raw.masked_fill(~valid_mask, 1e9)
            else:
                a_top = a_raw
                a_bot = a_raw
            top_idx = torch.topk(a_top, k=k_eff, dim=1, largest=True).indices  # (B, k)
            bot_idx = torch.topk(a_bot, k=k_eff, dim=1, largest=False).indices  # (B, k)
            h_top = h.gather(1, top_idx.unsqueeze(-1).expand(-1, -1, d_h))
            h_bot = h.gather(1, bot_idx.unsqueeze(-1).expand(-1, -1, d_h))
            h_sel = torch.cat([h_top, h_bot], dim=1).reshape(b_size * 2 * k_eff, d_h)
            y_sel = torch.cat(
                [
                    torch.ones((b_size, k_eff), dtype=torch.long, device=x.device),
                    torch.zeros((b_size, k_eff), dtype=torch.long, device=x.device),
                ],
                dim=1,
            ).reshape(-1)
            inst_loss = F.cross_entropy(self.inst_classifier(h_sel), y_sel)
        return eta, inst_loss


# --------------------------------------------------------------------------- #
# Unified MIL + Cox Trainer with Context-Only Inner Stratified CV
# --------------------------------------------------------------------------- #
def _build_mil_model(model_name: str) -> nn.Module:
    if model_name == "abmil_cox":
        return GatedABMILCox(input_dim=1024, d_hidden=128, d_attn=64, dropout=0.25)
    if model_name == "transmil_cox":
        if TransMILCox is None:
            raise ImportError(
                "Optional GPLv3 module 'third_party.transmil_gpl' is not available. "
                "Ensure third_party/transmil_gpl/ is present to run the transmil_cox baseline."
            )
        return TransMILCox(input_dim=1024, d_model=256, num_heads=4, dropout=0.25)
    if model_name == "dsmil_cox":
        return DSMILCox(input_dim=1024, d_hidden=256, d_q=128, dropout=0.25)
    if model_name == "clam_cox":
        return CLAMSB_Cox(input_dim=1024, d_hidden=256, d_attn=128, dropout=0.25, k_sample=8)
    if model_name == "nnmil_cox":
        return _get_official_nnmil_simple_mil()(
            input_dim=1024, hidden_dim=256, pred_num=1, activation="softmax", dropout=True
        )
    raise ValueError(f"Unknown MIL model_name={model_name!r}")


@torch.no_grad()
def _predict_mil_full_bags_gpu(
    model_name: str,
    model: nn.Module,
    store: DevBagMemmapStore,
    indices: np.ndarray,
    *,
    mean_d: Tensor,
    inv_std_d: Tensor,
    device: torch.device,
    raw_gpu_bags: dict[int, Tensor] | None = None,
    ram_bags_f16: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Predict full-slide log-risk scores on 100% of patches for each slide in ``indices``."""
    model.eval()
    n = len(indices)
    preds = np.empty(n, dtype=np.float64)
    use_bf16 = (device.type == "cuda") and (model_name == "transmil_cox")

    def _get_bag_std(idx: int) -> Tensor:
        if raw_gpu_bags is not None and idx in raw_gpu_bags:
            bag_d = raw_gpu_bags[idx]
        else:
            arr = ram_bags_f16[idx] if ram_bags_f16 is not None else np.array(store.get_bag(idx), dtype=np.float16, copy=True)
            bag_d = torch.from_numpy(arr).to(device=device, dtype=torch.float16, non_blocking=True)
        return (bag_d.float() - mean_d) * inv_std_d

    if model_name == "abmil_cox":
        chunk = 32
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            parts = []
            bids = []
            for bi, idx_np in enumerate(indices[s:e]):
                b_std = _get_bag_std(int(idx_np))
                parts.append(b_std)
                bids.append(torch.full((b_std.shape[0],), bi, dtype=torch.long, device=device))
            out = model(torch.cat(parts, dim=0), torch.cat(bids, dim=0), e - s)
            preds[s:e] = out.float().cpu().numpy().astype(np.float64)
        return preds

    # Single-slide full-bag inference: ZERO padding waste AND enables true FlashAttention (attn_mask=None) for TransMIL!
    for i_pos, idx_np in enumerate(indices):
        x_single = _get_bag_std(int(idx_np)).unsqueeze(0)  # (1, M_i, 1024)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if model_name == "transmil_cox":
                eta = model(x_single, valid_mask=None)
            elif model_name == "dsmil_cox":
                s_bag, s_max = model(x_single, valid_mask=None)
                eta = 0.5 * (s_bag + s_max)
            elif model_name == "clam_cox":
                eta, _ = model(x_single, valid_mask=None, return_inst_loss=False)
            elif model_name == "nnmil_cox":
                out_d = model(x_single, is_cox=True, stride_divisor=4, valid_mask=None)
                eta = out_d["logits"].reshape(-1)
            else:
                raise ValueError(model_name)
        preds[i_pos] = float(eta.float().item())
    return preds


def _train_mil_trajectory(
    model_name: str,
    store: DevBagMemmapStore,
    train_indices: np.ndarray,
    t_train: np.ndarray,
    e_train: np.ndarray,
    eval_indices: np.ndarray,
    *,
    eval_also_train: bool = False,
    checkpoint_epochs: tuple[int, ...] = (5, 10, 15, 20, 25, 30),
    train_patch_cap: int = 256,
    lr: float = 5e-4,
    weight_decay: float = 1e-2,
    seed: int = 42,
    device: torch.device,
    raw_gpu_ctx: dict[int, Tensor],
    ram_bags_f16: list[np.ndarray] | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    mean_t, inv_std_t = compute_bag_patch_stats_fast(store, train_indices)
    mean_d = mean_t.to(device=device, dtype=torch.float32)  # (1, 1024)
    inv_std_d = inv_std_t.to(device=device, dtype=torch.float32)  # (1, 1024)

    ev_idx_t, risk_mask_t = _build_cox_risk_masks(t_train, e_train)
    ev_idx_d = ev_idx_t.to(device)
    risk_mask_d = risk_mask_t.to(device)

    model = _build_mil_model(model_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    max_ep = max(checkpoint_epochs)
    ckpt_set = set(checkpoint_epochs)
    preds_tr_by_ep: dict[int, np.ndarray] = {}
    preds_ev_by_ep: dict[int, np.ndarray] = {}
    use_bf16 = (device.type == "cuda") and (model_name == "transmil_cox")

    for ep in range(1, max_ep + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        if model_name == "abmil_cox":
            X_ep, b_ep, n_ep = _sample_standardized_flat_gpu(
                raw_gpu_ctx, train_indices, mean_d, inv_std_d, max_patches=train_patch_cap, gen=gen, device=device
            )
            eta_ep = model(X_ep, b_ep, n_ep)
            loss = cox_breslow_loss_torch(eta_ep.float(), ev_idx_d, risk_mask_d)
        else:
            X_d, m_d = _sample_standardized_padded_gpu(
                raw_gpu_ctx, train_indices, mean_d, inv_std_d, max_patches=train_patch_cap, gen=gen, device=device
            )
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                if model_name == "transmil_cox":
                    eta_ep = model(X_d, valid_mask=m_d)
                    loss = cox_breslow_loss_torch(eta_ep.float(), ev_idx_d, risk_mask_d)
                elif model_name == "dsmil_cox":
                    s_bag, s_max = model(X_d, valid_mask=m_d)
                    loss = 0.5 * cox_breslow_loss_torch(s_bag.float(), ev_idx_d, risk_mask_d) + 0.5 * cox_breslow_loss_torch(
                        s_max.float(), ev_idx_d, risk_mask_d
                    )
                elif model_name == "clam_cox":
                    eta_ep, inst_loss = model(X_d, valid_mask=m_d, return_inst_loss=True)
                    loss = 0.7 * cox_breslow_loss_torch(eta_ep.float(), ev_idx_d, risk_mask_d) + 0.3 * inst_loss.float()
                elif model_name == "nnmil_cox":
                    out_d = model(X_d, is_cox=True, valid_mask=m_d)
                    eta_ep = out_d["logits"].reshape(-1)
                    loss = cox_breslow_loss_torch(eta_ep.float(), ev_idx_d, risk_mask_d)
                else:
                    raise ValueError(model_name)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        if ep in ckpt_set:
            preds_ev_by_ep[ep] = _predict_mil_full_bags_gpu(
                model_name,
                model,
                store,
                eval_indices,
                mean_d=mean_d,
                inv_std_d=inv_std_d,
                device=device,
                raw_gpu_bags=raw_gpu_ctx,
                ram_bags_f16=ram_bags_f16,
            )
            if eval_also_train:
                preds_tr_by_ep[ep] = _predict_mil_full_bags_gpu(
                    model_name,
                    model,
                    store,
                    train_indices,
                    mean_d=mean_d,
                    inv_std_d=inv_std_d,
                    device=device,
                    raw_gpu_bags=raw_gpu_ctx,
                    ram_bags_f16=ram_bags_f16,
                )

    del model, optimizer, ev_idx_d, risk_mask_d
    return preds_tr_by_ep, preds_ev_by_ep


def fit_predict_mil_cox_draw(
    model_name: str,
    store: DevBagMemmapStore,
    ctx_idx: np.ndarray,
    t_ctx: np.ndarray,
    e_ctx: np.ndarray,
    qry_idx: np.ndarray,
    eval_grid: np.ndarray,
    *,
    weight_decays: tuple[float, ...] = (1e-2, 1e-1),
    checkpoint_epochs: tuple[int, ...] = (5, 10, 15, 20, 25, 30),
    inner_folds: int = 3,
    train_patch_cap: int = 256,
    lr: float = 5e-4,
    seed: int = 42,
    device: torch.device | str | None = None,
    ram_bags_f16: list[np.ndarray] | None = None,
) -> ModelPrediction:
    """Train a supervised MIL + Cox model strictly on ``ctx_idx`` with inner stratified CV
    selecting ``(weight_decay, epoch)`` by Verweij-van Houwelingen CV Breslow PLL, then
    refit on all ``ctx_idx`` and predict full-slide risks & Breslow survival curves on ``qry_idx``.
    """
    t0 = time.perf_counter()
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))

    # Copy context bags to GPU once for this draw (~0.3 - 1.1 GB float16 VRAM)
    raw_gpu_ctx = _load_raw_bags_to_gpu_f16(store, ctx_idx, device=dev, ram_bags_f16=ram_bags_f16)

    n_events = int(np.sum(e_ctx == 1))
    n_splits = min(inner_folds, max(2, n_events // 2))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(skf.split(np.zeros(len(ctx_idx)), e_ctx.astype(int)))

    vvh_grid: dict[tuple[float, int], float] = {(wd, ep): 0.0 for wd in weight_decays for ep in checkpoint_epochs}

    for wd_i, wd in enumerate(weight_decays):
        for fold_k, (in_tr_local, _in_va_local) in enumerate(folds):
            if int(np.sum(e_ctx[in_tr_local] == 1)) < 2:
                continue
            in_tr_global = ctx_idx[in_tr_local]
            _, preds_all_ctx = _train_mil_trajectory(
                model_name,
                store,
                in_tr_global,
                t_ctx[in_tr_local],
                e_ctx[in_tr_local],
                ctx_idx,
                eval_also_train=False,
                checkpoint_epochs=checkpoint_epochs,
                train_patch_cap=train_patch_cap,
                lr=lr,
                weight_decay=wd,
                seed=seed * 31 + wd_i * 7 + fold_k + 1,
                device=dev,
                raw_gpu_ctx=raw_gpu_ctx,
                ram_bags_f16=ram_bags_f16,
            )
            for ep in checkpoint_epochs:
                eta_all = preds_all_ctx[ep]
                eta_in = eta_all[in_tr_local]
                fold_vvh = _neg_breslow_pll(eta_all, t_ctx, e_ctx) - _neg_breslow_pll(
                    eta_in, t_ctx[in_tr_local], e_ctx[in_tr_local]
                )
                vvh_grid[(wd, ep)] += fold_vvh

    best_wd, best_ep = min(vvh_grid.keys(), key=lambda k: vvh_grid[k])
    best_vvh = float(vvh_grid[(best_wd, best_ep)])

    preds_ctx_final, preds_qry_final = _train_mil_trajectory(
        model_name,
        store,
        ctx_idx,
        t_ctx,
        e_ctx,
        qry_idx,
        eval_also_train=True,
        checkpoint_epochs=(best_ep,),
        train_patch_cap=train_patch_cap,
        lr=lr,
        weight_decay=best_wd,
        seed=seed * 31 + 999,
        device=dev,
        raw_gpu_ctx=raw_gpu_ctx,
        ram_bags_f16=ram_bags_f16,
    )
    del raw_gpu_ctx
    eta_ctx = preds_ctx_final[best_ep]
    eta_qry = preds_qry_final[best_ep]
    surv_qry = breslow_survival_curves(eta_ctx, t_ctx, e_ctx, eta_qry, eval_grid)
    train_wall_s = float(time.perf_counter() - t0)

    return ModelPrediction(
        risk_scores=eta_qry,
        surv_probs=surv_qry,
        extra_info={
            "selected_weight_decay": float(best_wd),
            "selected_epoch": int(best_ep),
            "inner_cv_vvh_nll": round(best_vvh, 4),
            "train_time_sec": round(train_wall_s, 4),
        },
    )


# --------------------------------------------------------------------------- #
# 6. Random Survival Forest on slide-PCA16 (c_16) with Inner Stratified CV
# --------------------------------------------------------------------------- #
def fit_predict_rsf_c16(
    X_ctx: np.ndarray,
    t_ctx: np.ndarray,
    e_ctx: np.ndarray,
    X_qry: np.ndarray,
    eval_grid: np.ndarray,
    *,
    seed: int = 42,
    n_estimators_cv: int = 100,
    n_estimators_final: int = 200,
    n_jobs: int = 4,
) -> ModelPrediction:
    """Fit RandomSurvivalForest strictly on context slide-PCA16 with inner 3-fold CV
    selecting (min_samples_leaf, max_features), then refit on all context patients.
    """
    t0 = time.perf_counter()
    y_ctx = make_sksurv_y(t_ctx, e_ctx)
    n_ctx = X_ctx.shape[0]
    n_events = int(np.sum(e_ctx == 1))
    n_splits = min(3, max(2, n_events // 2))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(skf.split(np.zeros(n_ctx), e_ctx.astype(int)))

    leaf_grid = [3, 6, 12] if n_ctx >= 80 else [3, 6, 10]
    feat_grid: list[str | float] = ["sqrt", 0.5]

    best_cfg = (leaf_grid[1], "sqrt")
    best_cv_c = -1.0

    for min_leaf in leaf_grid:
        for max_feat in feat_grid:
            fold_cs: list[float] = []
            for f_k, (tr_i, va_i) in enumerate(folds):
                if int(np.sum(e_ctx[tr_i] == 1)) < 2 or int(np.sum(e_ctx[va_i] == 1)) < 1:
                    continue
                rsf_cv = RandomSurvivalForest(
                    n_estimators=n_estimators_cv,
                    min_samples_split=max(6, 2 * min_leaf),
                    min_samples_leaf=min_leaf,
                    max_features=max_feat,
                    n_jobs=n_jobs,
                    random_state=seed + f_k,
                )
                rsf_cv.fit(X_ctx[tr_i], y_ctx[tr_i])
                r_va = rsf_cv.predict(X_ctx[va_i])
                try:
                    c_va = float(concordance_index_censored(e_ctx[va_i].astype(bool), t_ctx[va_i], r_va)[0])
                    if np.isfinite(c_va):
                        fold_cs.append(c_va)
                except Exception:
                    continue
            if fold_cs:
                mean_c = float(np.mean(fold_cs))
                if mean_c > best_cv_c:
                    best_cv_c = mean_c
                    best_cfg = (min_leaf, max_feat)

    best_leaf, best_feat = best_cfg
    rsf_final = RandomSurvivalForest(
        n_estimators=n_estimators_final,
        min_samples_split=max(6, 2 * best_leaf),
        min_samples_leaf=best_leaf,
        max_features=best_feat,
        n_jobs=n_jobs,
        random_state=seed + 99,
    )
    rsf_final.fit(X_ctx, y_ctx)
    risk_qry = np.asarray(rsf_final.predict(X_qry), dtype=np.float64)

    surv_funcs = rsf_final.predict_survival_function(X_qry)
    surv_probs = np.empty((len(X_qry), len(eval_grid)), dtype=np.float64)
    for i, fn in enumerate(surv_funcs):
        t_min, t_max = float(fn.domain[0]), float(fn.domain[1])
        g_clamped = np.clip(eval_grid, t_min, t_max)
        s_i = fn(g_clamped)
        s_i = np.where(eval_grid < t_min, 1.0, s_i)
        surv_probs[i] = np.clip(s_i, 0.0, 1.0)

    train_wall_s = float(time.perf_counter() - t0)
    return ModelPrediction(
        risk_scores=risk_qry,
        surv_probs=surv_probs,
        extra_info={
            "selected_min_samples_leaf": int(best_leaf),
            "selected_max_features": str(best_feat),
            "inner_cv_harrell_c": round(best_cv_c, 4),
            "train_time_sec": round(train_wall_s, 4),
        },
    )
