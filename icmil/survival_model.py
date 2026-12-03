"""Survival-ICMIL: In-Context Multiple-Instance Survival Model.

Reuses ICMIL's exact latent Perceiver + 2D column-row attention backbone
(``in_features=25, embedding_size=256, mlp_hidden_size=1054, num_attention_heads=4,
num_column_row_iterations=6, feature_group_size=1, final_norm=True``), replacing:
  1. ``BagTargetEmbedder`` (scalar class label) with ``SurvivalBagTargetEmbedder``,
     which embeds strictly context survival pairs ``(t_train, e_train)`` normalized
     against context follow-up times and pads query bag slots with the context-mean
     label representation (query labels never enter the model).
  2. ``Decoder`` (2-class logits) with ``DiscreteTimeSurvivalHead`` (64 discrete-time
     conditional hazard bins scaled to context follow-up ``1.10 * Q_0.95(t_train)``),
     producing valid survival curves ``S(t_k) = prod_{j<=k} (1 - h_j)`` and trained
     with exact right-censored discrete-time negative log-likelihood.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
import warnings

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from icmil.artifacts import resolve_checkpoint
from icmil.models.architecture import InstanceAggregationBlock, InterBagAttentionBlock
from icmil.models.attention import LowerPrecisionLayerNorm
from icmil.models.blocks import BagFeatureEmbedder

SURVIVAL_ICMIL_ARCH: dict[str, int | bool] = {
    "in_features": 25,
    "embedding_size": 256,
    "mlp_hidden_size": 1054,
    "num_attention_heads": 4,
    "num_column_row_iterations": 6,
    "num_final_col_row_layers": 0,
    "num_bins": 64,
    "feature_group_size": 1,
    "bag_chunk_size": 32,
    "gradient_checkpointing": False,
    "final_norm": True,
}


def compute_context_time_scale(
    t_train: Tensor,
    quantile: float = 0.95,
    multiplier: float = 1.10,
) -> Tensor:
    """Compute per-task discrete-time horizon strictly from context follow-up times.

    Args:
        t_train: Context follow-up times of shape ``(B, n_train)``.
        quantile: Context time quantile defining the interior follow-up span.
        multiplier: Margin factor above ``Q_quantile(t_train)``.

    Returns:
        ``time_scale`` of shape ``(B,)`` in ``float32``, invariant to query times.
    """
    with torch.autocast(device_type=t_train.device.type, enabled=False):
        t_pos = t_train.float().clamp_min(1e-6)
        q_val = torch.quantile(t_pos, quantile, dim=1)
        return (multiplier * q_val).clamp_min(1e-5)


class SurvivalBagTargetEmbedder(nn.Module):
    """Embed context survival outcomes ``(t_train, e_train)`` and pad query slots.

    Mirrors ``icmil.models.blocks.BagTargetEmbedder``: context bags receive embeddings
    of their observed ``(time, event)`` normalized strictly by context statistics, while
    query bags receive the per-task context-mean embedding plus a learnable query offset.
    Query labels are never accepted.
    """

    in_dim: int = 5

    def __init__(self, embedding_size: int = 256) -> None:
        super().__init__()
        self.embedding_size = embedding_size
        self.mlp = nn.Sequential(
            nn.Linear(self.in_dim, embedding_size),
            nn.GELU(),
            nn.Linear(embedding_size, embedding_size),
        )
        self.query_token_offset = nn.Parameter(torch.zeros(1, 1, embedding_size))

    def forward(
        self,
        t_train: Tensor,
        e_train: Tensor,
        num_bags: int,
        time_scale: Tensor,
    ) -> Tensor:
        """Return label token embeddings of shape ``(B, num_bags, 1, E)``."""
        B, n_train = t_train.shape
        n_query = num_bags - n_train
        if n_query < 0:
            raise ValueError(f"num_bags={num_bags} must be >= n_train={n_train}")

        with torch.autocast(device_type=t_train.device.type, enabled=False):
            t_pos = t_train.float().clamp_min(1e-6)
            ev = e_train.float().clamp(0.0, 1.0)
            u_ctx = (t_pos / time_scale.unsqueeze(-1)).clamp(0.0, 2.0)

            log_t = torch.log(t_pos)
            lt_mean = log_t.mean(dim=1, keepdim=True)
            lt_std = log_t.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
            z_log_t = ((log_t - lt_mean) / lt_std).clamp(-5.0, 5.0)

            feats = torch.stack(
                [
                    u_ctx,
                    z_log_t,
                    ev,
                    ev * (-z_log_t),
                    (1.0 - ev) * u_ctx,
                ],
                dim=-1,
            )  # (B, n_train, 5) float32

        ctx_emb = self.mlp(feats)  # (B, n_train, E)
        ctx_mean = ctx_emb.mean(dim=1, keepdim=True)
        if n_query > 0:
            qry_pad = (ctx_mean + self.query_token_offset.to(ctx_emb.dtype)).expand(B, n_query, -1)
            full_emb = torch.cat([ctx_emb, qry_pad], dim=1)
        else:
            full_emb = ctx_emb
        return full_emb.unsqueeze(2)  # (B, num_bags, 1, E)


class DiscreteTimeSurvivalHead(nn.Module):
    """64-bin discrete-time conditional hazard head scaled to context follow-up."""

    def __init__(
        self,
        embedding_size: int = 256,
        mlp_hidden_size: int = 1054,
        num_bins: int = 64,
    ) -> None:
        super().__init__()
        self.num_bins = int(num_bins)
        self.linear1 = nn.Linear(embedding_size, mlp_hidden_size)
        self.linear2 = nn.Linear(mlp_hidden_size, self.num_bins)
        self._reset_output_layer()

    def _reset_output_layer(self) -> None:
        nn.init.normal_(self.linear2.weight, mean=0.0, std=0.01)
        init_h = 1.0 / float(self.num_bins)
        init_logit = math.log(init_h / (1.0 - init_h))
        nn.init.constant_(self.linear2.bias, init_logit)

    def forward(self, label_tokens: Tensor, time_scale: Tensor) -> dict[str, Tensor]:
        """Decode bag label tokens ``(B, Q, E)`` into discrete-time hazards & survival curves."""
        hazard_logits = self.linear2(F.gelu(self.linear1(label_tokens)))  # (B, Q, K)

        with torch.autocast(device_type=hazard_logits.device.type, enabled=False):
            logits_f32 = hazard_logits.float()
            hazards = torch.sigmoid(logits_f32)
            log_one_minus_h = F.logsigmoid(-logits_f32)  # <= 0
            log_survival = torch.cumsum(log_one_minus_h, dim=-1)
            survival = torch.exp(log_survival).clamp(0.0, 1.0)
            # Scalar concordance risk = negative normalized RMST over the 64 context-scaled bins
            risk = -survival.mean(dim=-1)
            unit_grid = torch.linspace(
                0.0, 1.0, self.num_bins + 1, device=hazard_logits.device, dtype=torch.float32
            )
            bin_edges = time_scale.float().unsqueeze(-1) * unit_grid.unsqueeze(0)  # (B, K+1)

        return {
            "hazard_logits": logits_f32,
            "hazards": hazards,
            "survival": survival,
            "risk": risk,
            "time_scale": time_scale.float(),
            "bin_edges": bin_edges,
        }


def discrete_time_survival_loss(
    hazard_logits: Tensor,
    time_scale: Tensor,
    t_query: Tensor,
    e_query: Tensor,
) -> Tensor:
    """Exact right-censored discrete-time negative log-likelihood in float32.

    Bins ``0 .. K-1`` partition ``[0, time_scale_b]`` equally with width
    ``delta_b = time_scale_b / K``:
      - Uncensored event inside ``[0, time_scale_b)`` at bin ``k``:
          ``-sum_{j < k} log(1 - h_j) - log(h_k)``
      - Right-censored at fractional bin position ``s = t / delta_b`` (or any observation
        surviving beyond ``time_scale_b``, administratively right-censored at ``K``):
          ``-sum_{j < k} log(1 - h_j) - frac * log(1 - h_k)``
    """
    with torch.autocast(device_type=hazard_logits.device.type, enabled=False):
        logits = hazard_logits.float()  # (B, Q, K)
        B, Q, K = logits.shape
        t_q = t_query.float().clamp_min(1e-6)
        e_q = (e_query.float() > 0.5).float()
        scale = time_scale.float().clamp_min(1e-5).unsqueeze(-1)  # (B, 1)

        delta = scale / float(K)  # (B, 1)
        beyond_grid = t_q >= scale
        # Observations past the grid horizon survived all K bins (administratively censored at K)
        eff_event = e_q * (~beyond_grid).float()

        scaled_pos = (t_q / delta).clamp(0.0, float(K))  # (B, Q) in [0, K]
        bin_idx = torch.clamp(torch.floor(scaled_pos).long(), min=0, max=K - 1)  # (B, Q)
        frac_in_bin = torch.where(
            beyond_grid,
            torch.ones_like(scaled_pos),
            (scaled_pos - bin_idx.float()).clamp(0.0, 1.0),
        )

        j_grid = torch.arange(K, device=logits.device).view(1, 1, K)
        k_exp = bin_idx.unsqueeze(-1)  # (B, Q, 1)

        prior_bins_mask = (j_grid < k_exp).float()
        curr_bin_mask = (j_grid == k_exp).float()
        surv_weights = prior_bins_mask + curr_bin_mask * (1.0 - eff_event.unsqueeze(-1)) * frac_in_bin.unsqueeze(-1)

        # -log(1 - sigmoid(z)) == softplus(z); -log(sigmoid(z)) == softplus(-z)
        neg_log_one_minus_h = F.softplus(logits)
        surv_term = (surv_weights * neg_log_one_minus_h).sum(dim=-1)  # (B, Q)

        logit_at_k = logits.gather(dim=-1, index=k_exp).squeeze(-1)  # (B, Q)
        event_term = eff_event * F.softplus(-logit_at_k)

        nll = surv_term + event_term
        return nll.mean()


class SurvivalICMIL(nn.Module):
    """Survival version of ICMIL preserving the exact 25-feature Perceiver + 2D attention backbone."""

    def __init__(
        self,
        in_features: int = 25,
        embedding_size: int = 256,
        num_attention_heads: int = 4,
        mlp_hidden_size: int = 1054,
        num_column_row_iterations: int = 6,
        num_bins: int = 64,
        feature_group_size: int = 1,
        num_final_col_row_layers: int = 0,
        gradient_checkpointing: bool = False,
        bag_chunk_size: int = 32,
        final_norm: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_bins = num_bins
        self.feature_group_size = feature_group_size
        self.gradient_checkpointing = gradient_checkpointing
        num_groups = math.ceil(in_features / feature_group_size)

        # Exact ICMIL backbone attribute names for 1-to-1 pretrained checkpoint loading
        self.bag_encoder = BagFeatureEmbedder(
            embedding_size=embedding_size, normalize_only=False, group_size=feature_group_size
        )
        self.bag_latent_init = nn.Parameter(torch.randn(num_groups, embedding_size) * 0.02)
        self.cross_attn_blocks = nn.ModuleList(
            [
                InstanceAggregationBlock(embedding_size, num_attention_heads, bag_chunk_size=bag_chunk_size)
                for _ in range(num_column_row_iterations)
            ]
        )
        self.col_row_blocks = nn.ModuleList(
            [
                InterBagAttentionBlock(embedding_size, num_attention_heads, mlp_hidden_size)
                for _ in range(num_column_row_iterations)
            ]
        )
        self.final_col_row_blocks = nn.ModuleList(
            [
                InterBagAttentionBlock(embedding_size, num_attention_heads, mlp_hidden_size)
                for _ in range(num_final_col_row_layers)
            ]
        )
        self.final_norm = LowerPrecisionLayerNorm(embedding_size) if final_norm else nn.Identity()

        # Survival-specific label input and 64-bin discrete-time survival head
        self.target_encoder = SurvivalBagTargetEmbedder(embedding_size=embedding_size)
        self.survival_head = DiscreteTimeSurvivalHead(
            embedding_size=embedding_size,
            mlp_hidden_size=mlp_hidden_size,
            num_bins=num_bins,
        )

    def forward(
        self,
        X_train: Tensor,
        t_train: Tensor,
        e_train: Tensor,
        X_test: Tensor,
    ) -> dict[str, Tensor]:
        """In-context survival forward pass. Query labels never enter the model."""
        eval_bag_position = X_train.shape[1]
        if t_train.shape != (X_train.shape[0], eval_bag_position) or e_train.shape != (
            X_train.shape[0],
            eval_bag_position,
        ):
            raise ValueError(
                f"Expected t_train and e_train of shape {(X_train.shape[0], eval_bag_position)}, "
                f"got {tuple(t_train.shape)} and {tuple(e_train.shape)}"
            )

        X = torch.cat([X_train, X_test], dim=1)  # (B, NB, N, F)
        feat_dim = X.shape[-1]
        if self.in_features < feat_dim:
            warnings.warn(
                f"Input has {feat_dim} features but this model takes {self.in_features}; "
                f"only the first {self.in_features} are used.",
                stacklevel=2,
            )
            X = X[..., : self.in_features]
        elif self.in_features > feat_dim:
            X = F.pad(X, (0, self.in_features - feat_dim))
        B, NB, _, _ = X.shape

        instances = self.bag_encoder(X, eval_bag_position)  # (B, NB, N, G, E)
        G = instances.shape[3]
        instances_grouped = instances.permute(0, 1, 3, 2, 4).contiguous()  # (B, NB, G, N, E)

        time_scale = compute_context_time_scale(t_train)  # (B,)
        label_token = self.target_encoder(t_train, e_train, NB, time_scale)  # (B, NB, 1, E)

        feature_latents = self.bag_latent_init[:G].unsqueeze(0).unsqueeze(0).expand(B, NB, -1, -1).clone()
        latents = torch.cat([feature_latents, label_token], dim=2)  # (B, NB, G+1, E)

        for cross_block, col_row_block in zip(self.cross_attn_blocks, self.col_row_blocks, strict=False):
            if self.gradient_checkpointing and torch.is_grad_enabled():
                latents = grad_checkpoint(cross_block, latents, instances_grouped, use_reentrant=False)
                latents = grad_checkpoint(col_row_block, latents, eval_bag_position, use_reentrant=False)
            else:
                latents = cross_block(latents, instances_grouped)
                latents = col_row_block(latents, eval_bag_position)

        for col_row_block in self.final_col_row_blocks:
            if self.gradient_checkpointing and torch.is_grad_enabled():
                latents = grad_checkpoint(col_row_block, latents, eval_bag_position, use_reentrant=False)
            else:
                latents = col_row_block(latents, eval_bag_position)

        query_label_tokens = self.final_norm(latents[:, eval_bag_position:, -1, :])  # (B, Q, E)
        return self.survival_head(query_label_tokens, time_scale)


def build_survival_icmil(arch: dict[str, Any] | None = None) -> SurvivalICMIL:
    """Construct an uninitialized SurvivalICMIL model."""
    cfg = dict(SURVIVAL_ICMIL_ARCH if arch is None else arch)
    cfg.pop("num_outputs", None)
    return SurvivalICMIL(**cfg)


def load_pretrained_icmil_into_survival(
    model: SurvivalICMIL,
    seed: str = "c5trd795",
    source: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load released 25-feature ICMIL weights into every layer except the survival head
    and the survival label input.

    Verifies 100% key and shape correspondence across all non-head, non-label-input layers.
    """
    src = Path(source) if source is not None else None
    ckpt_path = src if (src is not None and src.is_file()) else resolve_checkpoint(seed, source=source)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    if "model_state_dict" not in state:
        raise KeyError(f"{ckpt_path} has no 'model_state_dict' key; found {sorted(state)}")

    ckpt_sd: dict[str, Tensor] = state["model_state_dict"]
    skipped_label_input = sorted(k for k in ckpt_sd if k.startswith("target_encoder."))
    skipped_head = sorted(k for k in ckpt_sd if k.startswith("decoder."))
    backbone_ckpt = {
        k: v for k, v in ckpt_sd.items() if not k.startswith("target_encoder.") and not k.startswith("decoder.")
    }

    model_sd = model.state_dict()
    expected_backbone_keys = {
        k
        for k in model_sd
        if not k.startswith("target_encoder.") and not k.startswith("survival_head.")
    }

    missing_in_ckpt = sorted(expected_backbone_keys - set(backbone_ckpt))
    unexpected_in_ckpt = sorted(set(backbone_ckpt) - expected_backbone_keys)
    if missing_in_ckpt or unexpected_in_ckpt:
        raise RuntimeError(
            f"Backbone key mismatch when loading {ckpt_path}: "
            f"missing={missing_in_ckpt}, unexpected={unexpected_in_ckpt}"
        )

    shape_mismatches = [
        f"{k}: ckpt {tuple(v.shape)} != model {tuple(model_sd[k].shape)}"
        for k, v in backbone_ckpt.items()
        if tuple(v.shape) != tuple(model_sd[k].shape)
    ]
    if shape_mismatches:
        raise RuntimeError("Backbone tensor shape mismatch:\n" + "\n".join(shape_mismatches))

    incompatible = model.load_state_dict(backbone_ckpt, strict=False)
    bad_missing = [
        k
        for k in incompatible.missing_keys
        if not k.startswith("target_encoder.") and not k.startswith("survival_head.")
    ]
    if bad_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Unexpected load_state_dict result: missing={bad_missing}, unexpected={incompatible.unexpected_keys}"
        )

    return {
        "checkpoint_path": str(ckpt_path),
        "seed": seed,
        "total_ckpt_tensors": len(ckpt_sd),
        "loaded_backbone_count": len(backbone_ckpt),
        "loaded_backbone_keys": sorted(backbone_ckpt.keys()),
        "skipped_label_input_keys": skipped_label_input,
        "skipped_head_keys": skipped_head,
    }
