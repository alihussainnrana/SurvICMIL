"""Optional GPLv3 TransMIL + Cox survival baseline module.

Adapted from TransMIL (Shao et al., NeurIPS 2021; https://github.com/szc19990412/TransMIL)
and distributed under the GNU General Public License v3.0 (see LICENSE and NOTICE in this directory).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class _PPEG(nn.Module):
    """Pyramid Position Encoding Generator (7x7, 5x5, 3x3 depthwise convs)."""

    def __init__(self, dim: int = 256) -> None:
        super().__init__()
        self.proj = nn.Conv2d(dim, dim, 7, 1, 7 // 2, groups=dim)
        self.proj1 = nn.Conv2d(dim, dim, 5, 1, 5 // 2, groups=dim)
        self.proj2 = nn.Conv2d(dim, dim, 3, 1, 3 // 2, groups=dim)

    def forward(self, x: Tensor, h_grid: int, w_grid: int) -> Tensor:
        b, _n, c = x.shape
        cls_tok, feat_tok = x[:, 0:1], x[:, 1:]
        cnn_feat = feat_tok.transpose(1, 2).reshape(b, c, h_grid, w_grid)
        x_conv = self.proj(cnn_feat) + cnn_feat + self.proj1(cnn_feat) + self.proj2(cnn_feat)
        x_flat = x_conv.flatten(2).transpose(1, 2)
        return torch.cat([cls_tok, x_flat], dim=1)


class _TransLayerSDPA(nn.Module):
    """Pre-LN multi-head self-attention block using PyTorch Flash/Memory-Efficient SDPA."""

    def __init__(self, dim: int = 256, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        b, n, c = x.shape
        h_in = self.norm(x)
        qkv = self.qkv(h_in).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.drop.p if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(b, n, c)
        return x + self.drop(self.proj(out))


class TransMILCox(nn.Module):
    """TransMIL (Shao et al., NeurIPS 2021) adapted to Cox survival (1 log-hazard output)."""

    def __init__(self, input_dim: int = 1024, d_model: int = 256, num_heads: int = 4, dropout: float = 0.25) -> None:
        super().__init__()
        self.d_model = d_model
        self._fc1 = nn.Sequential(nn.Linear(input_dim, d_model), nn.ReLU(), nn.Dropout(dropout))
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.layer1 = _TransLayerSDPA(dim=d_model, num_heads=num_heads, dropout=0.1)
        self.pos_layer = _PPEG(dim=d_model)
        self.layer2 = _TransLayerSDPA(dim=d_model, num_heads=num_heads, dropout=0.1)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1, bias=False)

    def forward(self, x: Tensor, valid_mask: Tensor | None = None) -> Tensor:
        b, n, _ = x.shape
        h = self._fc1(x)  # (B, N, D)

        h_grid = int(math.ceil(math.sqrt(n)))
        add_len = h_grid * h_grid - n
        if add_len > 0:
            h = torch.cat([h, h[:, :add_len, :]], dim=1)
            if valid_mask is not None:
                valid_mask = torch.cat([valid_mask, valid_mask[:, :add_len]], dim=1)

        cls_toks = self.cls_token.expand(b, -1, -1)
        h = torch.cat([cls_toks, h], dim=1)

        attn_mask = None
        if valid_mask is not None and not bool(valid_mask.all()):
            cls_valid = torch.ones((b, 1), dtype=torch.bool, device=x.device)
            full_valid = torch.cat([cls_valid, valid_mask], dim=1)
            attn_mask = full_valid[:, None, None, :]

        h = self.layer1(h, attn_mask=attn_mask)
        h = self.pos_layer(h, h_grid, h_grid)
        h = self.layer2(h, attn_mask=attn_mask)
        cls_out = self.norm(h[:, 0])
        return self.head(cls_out).squeeze(-1)
