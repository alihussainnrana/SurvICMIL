"""Model-agnostic batched subset marginal attribution and split-half reliability."""
from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch

def compute_subset_marginal_attribution(
    subset_indices: np.ndarray,
    subset_scores: np.ndarray,
    n_instances: int,
) -> np.ndarray:
    """Compute Delta y_i = mean_{s: i in S_s}(y_s) - mean_{s: i not in S_s}(y_s)."""
    idx = np.asarray(subset_indices, dtype=np.int64)
    ys = np.asarray(subset_scores, dtype=np.float64)
    n_sub = len(ys)
    if n_sub == 0:
        return np.full(n_instances, np.nan, dtype=np.float64)
    sum_all = float(np.sum(ys))
    sum_in = np.zeros(n_instances, dtype=np.float64)
    cnt_in = np.zeros(n_instances, dtype=np.int64)
    flat_tiles = idx.reshape(-1)
    flat_scores = np.repeat(ys, idx.shape[1])
    np.add.at(sum_in, flat_tiles, flat_scores)
    np.add.at(cnt_in, flat_tiles, 1)
    cnt_out = n_sub - cnt_in
    sum_out = sum_all - sum_in
    contrib = np.full(n_instances, np.nan, dtype=np.float64)
    valid = (cnt_in >= 1) & (cnt_out >= 1)
    contrib[valid] = (sum_in[valid] / cnt_in[valid]) - (sum_out[valid] / cnt_out[valid])
    return contrib

def compute_split_half_reliability(
    subset_indices: np.ndarray,
    subset_scores: np.ndarray,
    n_instances: int,
) -> dict[str, float]:
    """Partition subsets into disjoint Half A and Half B and compute Pearson/Spearman."""
    half = len(subset_scores) // 2
    c_a = compute_subset_marginal_attribution(subset_indices[:half], subset_scores[:half], n_instances)
    c_b = compute_subset_marginal_attribution(subset_indices[half:2 * half], subset_scores[half:2 * half], n_instances)
    ok = np.isfinite(c_a) & np.isfinite(c_b)
    if int(np.sum(ok)) < 3:
        return {'pearson_r': float('nan'), 'spearman_rho': float('nan'), 'spearman_brown_r': float('nan')}
    r = float(pearsonr(c_a[ok], c_b[ok]).statistic)
    rho = float(spearmanr(c_a[ok], c_b[ok]).statistic)
    sb = float(2.0 * r / (1.0 + r)) if (1.0 + r) > 1e-8 else float('nan')
    return {'pearson_r': r, 'spearman_rho': rho, 'spearman_brown_r': sb}

@torch.no_grad()
def batched_survival_subset_attribution(
    model: torch.nn.Module,
    x_context: torch.Tensor,
    t_context: torch.Tensor,
    e_context: torch.Tensor,
    query_bag_25d: np.ndarray,
    n_subsets: int = 400,
    subset_size: int = 20,
    batch_query_chunk: int = 200,
    seed: int = 42,
) -> dict[str, object]:
    """Score random K=subset_size subsets of a query bag against fixed context in batched forward passes."""
    rng = np.random.default_rng(seed)
    m_tiles = int(query_bag_25d.shape[0])
    replace = m_tiles < subset_size
    sub_idx = np.stack([rng.choice(m_tiles, size=subset_size, replace=replace) for _ in range(n_subsets)], axis=0)
    device = x_context.device
    c_bags = x_context.shape[1]
    scores_all = []
    for s0 in range(0, n_subsets, batch_query_chunk):
        s1 = min(n_subsets, s0 + batch_query_chunk)
        q_sub = torch.as_tensor(query_bag_25d[sub_idx[s0:s1]], dtype=torch.float32, device=device).unsqueeze(0)
        out = model(x_context, t_context, e_context, q_sub)
        scores_all.append(out['risk'].squeeze(0).detach().cpu().numpy())
    ys = np.concatenate(scores_all, axis=0)
    contrib = compute_subset_marginal_attribution(sub_idx, ys, m_tiles)
    rel = compute_split_half_reliability(sub_idx, ys, m_tiles)
    return {'contributions': contrib, 'subset_indices': sub_idx, 'subset_scores': ys, 'reliability': rel}
