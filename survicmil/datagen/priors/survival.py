"""Task-resampled survival label and feature-transform generator for Survival-ICMIL.

Implements Phase 2 Step 3 requirements on top of ICMIL's bag generators:
  3a. Bag-level continuous SCM/lookup output becomes a continuous log-risk score eta.
  3b. Bag-to-risk mapping is resampled fresh per task (zero shared prototypes/seeds/projections).
  3c. Risk sign is flipped with exact 50% probability per task.
  3d. Instance features receive a fresh Haar-random orthogonal rotation and random
      per-feature scaling per task.
  3e. Event times are drawn from a proportional-hazards survival model with a fresh
      per-task baseline hazard (Weibull PH or 4-interval piecewise-exponential PH).
  3f. Independent right-censoring calibrated on task-local reference bags to hit a
      per-task target censoring rate in [0.20, 0.80].
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


def sample_haar_orthogonal(d: int, device: torch.device | str = "cpu") -> Tensor:
    """Sample a Haar-uniform orthogonal matrix Q in O(d) via sign-corrected QR."""
    z = torch.randn(d, d, device=device, dtype=torch.float32)
    q, r = torch.linalg.qr(z)
    diag_sign = torch.sign(torch.diagonal(r))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    return q * diag_sign.unsqueeze(0)


def apply_task_feature_transform(X_task: Tensor) -> Tensor:
    """Apply per-task coordinate standardization, random Haar orthogonal rotation,
    and random log-uniform per-feature scaling + shift to active instance features.

    Args:
        X_task: (n_bags, bag_size, d) float tensor for ONE synthetic task.

    Returns:
        Transformed tensor of shape (n_bags, bag_size, d).
    """
    n_bags, bag_size, d = X_task.shape
    flat = X_task.reshape(n_bags * bag_size, d).float()

    # Remove any marginal scale disparity across SCM nodes before isotropic rotation
    mu = flat.mean(dim=0, keepdim=True)
    sd = flat.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-5)
    flat_std = ((flat - mu) / sd).clamp(-6.0, 6.0)

    # Fresh Haar-random orthogonal rotation Q_t in O(d)
    q_mat = sample_haar_orthogonal(d, device=flat.device)
    rotated = flat_std @ q_mat.T

    # Fresh random per-feature positive scale in [exp(-1), exp(+1)] and random shift
    log_scale = torch.empty(1, d, device=flat.device).uniform_(-1.0, 1.0)
    scale = torch.exp(log_scale)
    shift = torch.randn(1, d, device=flat.device) * 0.5
    transformed = rotated * scale + shift
    return transformed.reshape(n_bags, bag_size, d)


def _sample_baseline_event_times(
    eta: Tensor,
    *,
    family: str,
    weibull_shape: float,
    time_scale: float,
    pw_breaks: Tensor | None,
    pw_base_hazards: Tensor | None,
) -> Tensor:
    """Sample event times T_event > 0 from H(t | eta) = H_0(t) * exp(eta)."""
    u = torch.rand(eta.shape, device=eta.device, dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6)
    rel_hazard = torch.exp(eta.clamp(-10.0, 10.0))
    # Target cumulative baseline hazard H_0(T) = -log(U) / exp(eta)
    target_h0 = -torch.log(u) / rel_hazard

    if family == "weibull_ph":
        t_ev = time_scale * torch.pow(target_h0.clamp_min(1e-12), 1.0 / weibull_shape)
        return t_ev.clamp(1e-5, 1e6)

    assert pw_breaks is not None and pw_base_hazards is not None
    # 4-interval piecewise-exponential PH on [0, b1, b2, b3, inf) scaled by time_scale
    rem = target_h0.clone()
    t_out = torch.zeros_like(eta, dtype=torch.float32)
    unresolved = torch.ones_like(eta, dtype=torch.bool)
    n_int = pw_base_hazards.numel()

    for j in range(n_int - 1):
        t0 = pw_breaks[j]
        t1 = pw_breaks[j + 1]
        width = t1 - t0
        h_j = pw_base_hazards[j]
        cap_h = h_j * width
        hit = unresolved & (rem <= cap_h)
        t_out = torch.where(hit, t0 + rem / h_j.clamp_min(1e-12), t_out)
        rem = torch.where(unresolved, rem - cap_h, rem)
        unresolved = unresolved & (~hit)

    if unresolved.any():
        t_last = pw_breaks[n_int - 1]
        h_last = pw_base_hazards[n_int - 1]
        t_out = torch.where(unresolved, t_last + rem / h_last.clamp_min(1e-12), t_out)

    return (time_scale * t_out).clamp(1e-5, 1e6)


def _calibrate_independent_censoring_param(
    t_ref: Tensor,
    target_censor_rate: float,
    censor_family: str,
) -> float:
    """Solve deterministically on reference event times for the independent censoring
    scale parameter theta > 0 achieving P(C < T_ref) == target_censor_rate.
    Runs on a 64-element CPU float64 copy to avoid 40 CUDA stream syncs per task.
    """
    t_r = np.maximum(t_ref.detach().cpu().numpy().astype(np.float64), 1e-7)
    t_min = float(t_r.min())
    t_max = float(t_r.max())

    # Both Exponential(mean=theta) and Uniform(0, theta) have P(C < T) strictly decreasing in theta
    lo = max(t_min * 1e-4, 1e-8)
    hi = max(t_max * 200.0, 1.0)

    def _censor_prob(theta: float) -> float:
        if censor_family == "exponential":
            return float(np.mean(1.0 - np.exp(-t_r / theta)))
        return float(np.mean(np.clip(t_r / theta, 0.0, 1.0)))

    for _ in range(40):
        mid = math.sqrt(lo * hi) if (lo > 0 and hi / lo > 100.0) else 0.5 * (lo + hi)
        if _censor_prob(mid) > target_censor_rate:
            # Too much censoring -> increase theta (longer censoring times)
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def finalize_survival_task(
    X_all: Tensor,
    raw_risk_all: Tensor,
    *,
    n_bags: int,
    n_train: int,
    censoring_range: tuple[float, float] = (0.20, 0.80),
) -> tuple[Tensor, Tensor]:
    """Convert raw bag features + continuous bag latent outputs for ONE task into:
      - X_task: (n_bags, bag_size, n_features) after per-task random rotation & scaling
      - y_surv: (n_bags, 3) float32 tensor with columns [observed_time, event, oracle_log_risk]

    Why unit-sphere latent projection is essential (Jensen / cosh shortcut fix):
      In proportional-hazards models ``h(t | eta) = h_0(t) * exp(eta)``, a scalar
      50% sign flip ``eta = +/- z`` leaves ``|eta|`` larger for high-dispersion outlier
      bags than for centroid bags; since ``0.5 * (exp(z) + exp(-z)) = cosh(z) > 1``,
      outlier bags retain higher marginal hazard across tasks (fixed ridge_cox Uno C ~ 0.53).
      Projecting standardized multi-output bag latents ``z in R^K`` onto the unit sphere
      ``z_hat = z / ||z||_2 in S^{K-1}`` and dotting with a fresh Haar-uniform task
      direction ``u_t ~ Uniform(S^{K-1})`` (plus an explicit 50% sign flip) guarantees
      by Householder reflection symmetry ``H z_hat_1 = z_hat_2`` that ``(eta_1, eta_2) | X``
      is strictly exchangeable across any two bags without context: population Uno C = 0.5000
      for EVERY context-free model.
    """
    dev = X_all.device
    X_task_raw = X_all[:n_bags]

    if raw_risk_all.ndim == 1:
        # 1D fallback: embed onto S^1 via reference-CDF angle so ||z_hat||_2 == 1 for every bag
        r1 = raw_risk_all.float()
        r_ref_1d = r1[n_bags:] if r1.shape[0] > n_bags else r1[:n_bags]
        sorted_ref, _ = torch.sort(r_ref_1d)
        ranks = torch.searchsorted(sorted_ref, r1).float() / float(max(1, sorted_ref.numel()))
        angles = 2.0 * math.pi * ranks
        r_mat = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
    else:
        r_mat = raw_risk_all.reshape(raw_risk_all.shape[0], -1).float()

    k_lat = r_mat.shape[1]
    r_task = r_mat[:n_bags]
    r_ref = r_mat[n_bags:] if r_mat.shape[0] > n_bags else r_task
    if float(r_ref.std(dim=0, unbiased=False).max().item()) < 1e-6:
        r_ref = r_task

    # Rank-Gaussianize each latent coordinate against r_ref (removes ReLU/SiLU 80/20 skewness)
    # and whiten across the k_lat coordinates on r_ref before projecting onto S^{k_lat - 1}.
    n_ref = r_ref.shape[0]
    g_task_cols: list[Tensor] = []
    g_ref_cols: list[Tensor] = []
    for col_j in range(k_lat):
        sorted_ref_j, _ = torch.sort(r_ref[:, col_j].contiguous())
        u_task_j = (torch.searchsorted(sorted_ref_j, r_task[:, col_j].contiguous()).float() + 0.5) / float(n_ref + 1)
        u_ref_j = (torch.searchsorted(sorted_ref_j, r_ref[:, col_j].contiguous()).float() + 0.5) / float(n_ref + 1)
        u_task_j = u_task_j.clamp(1e-3, 1.0 - 1e-3)
        u_ref_j = u_ref_j.clamp(1e-3, 1.0 - 1e-3)
        g_task_cols.append(math.sqrt(2.0) * torch.erfinv(2.0 * u_task_j - 1.0))
        g_ref_cols.append(math.sqrt(2.0) * torch.erfinv(2.0 * u_ref_j - 1.0))

    g_task = torch.stack(g_task_cols, dim=-1)
    g_ref = torch.stack(g_ref_cols, dim=-1)
    g_mu = g_ref.mean(dim=0, keepdim=True)
    g_ref_c = g_ref - g_mu
    g_task_c = g_task - g_mu

    cov = (g_ref_c.T @ g_ref_c) / float(max(1, n_ref - 1))
    cov = cov + 1e-2 * torch.eye(k_lat, device=dev, dtype=torch.float32)
    eigvals_c, eigvecs_c = torch.linalg.eigh(cov)
    whiten = eigvecs_c @ torch.diag(torch.rsqrt(eigvals_c.clamp_min(1e-4))) @ eigvecs_c.T
    z_task = g_task_c @ whiten
    z_ref = g_ref_c @ whiten

    # Project onto S^{k_lat - 1} so every bag has identical latent norm 1 and isotropic direction
    z_task_norm = torch.linalg.norm(z_task, dim=-1, keepdim=True)
    z_ref_norm = torch.linalg.norm(z_ref, dim=-1, keepdim=True)
    rand_task_unit = F.normalize(torch.randn_like(z_task), dim=-1)
    rand_ref_unit = F.normalize(torch.randn_like(z_ref), dim=-1)
    z_task_unit = torch.where(z_task_norm > 1e-5, z_task / z_task_norm.clamp_min(1e-5), rand_task_unit)
    z_ref_unit = torch.where(z_ref_norm > 1e-5, z_ref / z_ref_norm.clamp_min(1e-5), rand_ref_unit)

    # 3b & 3c: Fresh per-task Haar risk direction u_t in S^{k_lat - 1}, amplitude, and 50% sign flip
    u_dir = F.normalize(torch.randn(k_lat, device=dev, dtype=torch.float32), dim=0)
    risk_scale = float(np.random.uniform(1.2, 2.4))
    sign_flip = 1.0 if float(torch.rand((), device=dev).item()) < 0.5 else -1.0
    proj_scale = sign_flip * risk_scale * math.sqrt(float(k_lat))
    eta_task = proj_scale * (z_task_unit @ u_dir)
    eta_ref_unsigned = risk_scale * math.sqrt(float(k_lat)) * (z_ref_unit @ u_dir)
    eta_ref = torch.cat([eta_ref_unsigned, -eta_ref_unsigned], dim=0)

    # 3d: Fresh per-task Haar orthogonal rotation + random per-feature scaling
    X_task = apply_task_feature_transform(X_task_raw)

    # 3e: Fresh per-task baseline hazard parameters
    family = "weibull_ph" if float(np.random.random()) < 0.75 else "piecewise_ph"
    weibull_shape = float(math.exp(np.random.uniform(math.log(0.5), math.log(3.0))))
    time_scale = float(math.exp(np.random.uniform(math.log(0.5), math.log(50.0))))
    pw_breaks = torch.tensor([0.0, 0.4, 1.0, 2.2], device=dev, dtype=torch.float32)
    pw_hazards = torch.exp(torch.randn(4, device=dev, dtype=torch.float32) * 0.5)

    t_ref = _sample_baseline_event_times(
        eta_ref,
        family=family,
        weibull_shape=weibull_shape,
        time_scale=time_scale,
        pw_breaks=pw_breaks,
        pw_base_hazards=pw_hazards,
    )

    # 3f: Independent censoring calibrated on reference bags to hit U(0.20, 0.80)
    lo_c, hi_c = censoring_range
    target_censor = float(np.random.uniform(lo_c, hi_c))
    censor_family = "exponential" if float(np.random.random()) < 0.5 else "uniform"
    theta_c = _calibrate_independent_censoring_param(t_ref, target_censor, censor_family)

    min_ctx_events = min(2, max(1, n_train // 4))
    min_qry_events = 1

    obs_time = torch.ones(n_bags, device=dev, dtype=torch.float32)
    event = torch.ones(n_bags, device=dev, dtype=torch.float32)

    for _attempt in range(20):
        t_ev = _sample_baseline_event_times(
            eta_task,
            family=family,
            weibull_shape=weibull_shape,
            time_scale=time_scale,
            pw_breaks=pw_breaks,
            pw_base_hazards=pw_hazards,
        )
        u_c = torch.rand(n_bags, device=dev, dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6)
        if censor_family == "exponential":
            c_time = -theta_c * torch.log(u_c)
        else:
            c_time = theta_c * u_c

        obs_time = torch.minimum(t_ev, c_time).clamp_min(1e-5)
        event = (t_ev <= c_time).float()

        ctx_ev_mask = event[:n_train] > 0.5
        qry_ev_mask = event[n_train:] > 0.5
        if int(ctx_ev_mask.sum().item()) >= min_ctx_events and int(qry_ev_mask.sum().item()) >= min_qry_events:
            min_ctx_ev_t = float(obs_time[:n_train][ctx_ev_mask].min().item())
            max_ctx_t = float(obs_time[:n_train].max().item())
            min_qry_ev_t = float(obs_time[n_train:][qry_ev_mask].min().item())
            max_qry_t = float(obs_time[n_train:].max().item())
            if min_ctx_ev_t < max_ctx_t and min_qry_ev_t < max_qry_t:
                break

    y_surv = torch.stack([obs_time, event, eta_task], dim=-1)  # (n_bags, 3)
    return X_task, y_surv
