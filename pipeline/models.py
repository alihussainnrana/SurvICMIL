"""Stage 4 & Stage 5 survival baseline models:
  1. ridge_cox: L2-penalized Cox proportional hazards with penalty chosen by inner CV
  2. gbdt_survival: LightGBM gradient-boosted Cox survival with native missing-value routing
     and inner-CV boosting-round selection + Breslow baseline survival estimator
  3. sic: SIC (SuMoPP head, released HuggingFace checkpoint yayapa/sic)
  4. survivalpfn: SurvivalPFN (released HuggingFace checkpoint shi-ang/SurvivalPFN)
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

try:
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass

import warnings
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from sksurv.metrics import concordance_index_censored
from sksurv.linear_model import CoxPHSurvivalAnalysis

from pipeline.metrics import make_sksurv_y


@dataclass
class ModelPrediction:
    risk_scores: np.ndarray
    surv_probs: np.ndarray
    extra_info: dict[str, Any]


# --------------------------------------------------------------------------- #
# Shared Breslow baseline cumulative hazard -> survival curve helper
# --------------------------------------------------------------------------- #
def breslow_survival_curves(
    eta_ctx: np.ndarray,
    t_ctx: np.ndarray,
    e_ctx: np.ndarray,
    eta_qry: np.ndarray,
    eval_grid: np.ndarray,
) -> np.ndarray:
    """Compute S(t | x_qry) = exp(-H_0(t) * exp(eta_qry)) at ``eval_grid`` using
    the Breslow estimator of H_0(t) fitted on ``(eta_ctx, t_ctx, e_ctx)``.
    """
    eta_c = np.clip(np.asarray(eta_ctx, dtype=np.float64), -12.0, 12.0)
    eta_q = np.clip(np.asarray(eta_qry, dtype=np.float64), -12.0, 12.0)
    center = float(np.mean(eta_c))
    w_c = np.exp(eta_c - center)
    w_q = np.exp(eta_q - center)

    ev_times = np.unique(np.sort(t_ctx[e_ctx == 1]))
    if len(ev_times) == 0:
        return np.ones((len(eta_q), len(eval_grid)), dtype=np.float64)

    h0_increments = np.empty(len(ev_times), dtype=np.float64)
    for k, tk in enumerate(ev_times):
        d_k = float(np.sum((t_ctx == tk) & (e_ctx == 1)))
        r_k = float(np.sum(w_c[t_ctx >= tk]))
        h0_increments[k] = d_k / max(r_k, 1e-12)
    cum_h0 = np.cumsum(h0_increments)

    idx = np.searchsorted(ev_times, eval_grid, side="right") - 1
    h0_grid = np.where(idx >= 0, cum_h0[np.maximum(idx, 0)], 0.0)
    surv = np.exp(-np.outer(w_q, h0_grid))
    return np.clip(surv, 0.0, 1.0)


def _neg_breslow_pll(eta: np.ndarray, t: np.ndarray, e: np.ndarray) -> float:
    """Exact Breslow negative partial log-likelihood sum_i e_i (-eta_i + log sum_{j: t_j >= t_i} exp(eta_j))."""
    eta_c = np.clip(np.asarray(eta, dtype=np.float64), -30.0, 30.0)
    ev_idx = np.where(e == 1)[0]
    if len(ev_idx) == 0:
        return 0.0
    shift = float(np.max(eta_c))
    w = np.exp(eta_c - shift)
    loss = 0.0
    for i in ev_idx:
        r_sum = float(np.sum(w[t >= t[i]]))
        loss += -(eta_c[i] - shift) + np.log(max(r_sum, 1e-30))
    return float(loss)


# --------------------------------------------------------------------------- #
# 1. Ridge Cox with inner CV penalty selection (Verweij-van Houwelingen CV PLL)
# --------------------------------------------------------------------------- #
def fit_predict_ridge_cox(
    X_ctx: np.ndarray,
    t_ctx: np.ndarray,
    e_ctx: np.ndarray,
    X_qry: np.ndarray,
    eval_grid: np.ndarray,
    seed: int = 42,
) -> ModelPrediction:
    y_ctx = make_sksurv_y(t_ctx, e_ctx)
    n_ctx = X_ctx.shape[0]
    n_events = int(np.sum(e_ctx == 1))
    n_splits = min(5, max(2, n_events // 2))

    # Sample-size-scaled L2 grid spanning weak to strong shrinkage (glmnet convention)
    alphas = float(n_ctx) * np.logspace(-1.5, 4.0, 14)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    best_alpha = float(alphas[len(alphas) // 2])
    best_vvh_deviance = np.inf

    for alpha in alphas:
        vvh_loss = 0.0
        n_valid_folds = 0
        valid_alpha = True
        for tr_i, _ in skf.split(X_ctx, e_ctx.astype(int)):
            if int(np.sum(e_ctx[tr_i] == 1)) < 2:
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    est = CoxPHSurvivalAnalysis(alpha=float(alpha), ties="breslow", n_iter=200, tol=1e-6)
                    est.fit(X_ctx[tr_i], y_ctx[tr_i])
                    eta_all = est.predict(X_ctx)
                if not np.all(np.isfinite(eta_all)):
                    valid_alpha = False
                    break
                # Verweij & van Houwelingen (1993) cross-validated partial log-likelihood loss
                fold_vvh = _neg_breslow_pll(eta_all, t_ctx, e_ctx) - _neg_breslow_pll(
                    eta_all[tr_i], t_ctx[tr_i], e_ctx[tr_i]
                )
                vvh_loss += fold_vvh
                n_valid_folds += 1
            except Exception:
                valid_alpha = False
                break
        if valid_alpha and n_valid_folds > 0:
            if vvh_loss < best_vvh_deviance:
                best_vvh_deviance = vvh_loss
                best_alpha = float(alpha)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final_model = CoxPHSurvivalAnalysis(alpha=best_alpha, ties="breslow", n_iter=300, tol=1e-7)
        final_model.fit(X_ctx, y_ctx)
        eta_ctx = final_model.predict(X_ctx)
        eta_qry = final_model.predict(X_qry)

    surv_probs = breslow_survival_curves(eta_ctx, t_ctx, e_ctx, eta_qry, eval_grid)
    return ModelPrediction(
        risk_scores=np.asarray(eta_qry, dtype=np.float64),
        surv_probs=surv_probs,
        extra_info={"selected_alpha": best_alpha, "inner_cv_vvh_nll": best_vvh_deviance},
    )


# --------------------------------------------------------------------------- #
# 2. Gradient Boosting Survival (LightGBM Cox with native missing-value routing)
# --------------------------------------------------------------------------- #
def _cox_breslow_lgb_obj(preds: np.ndarray, train_data: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
    t = train_data._surv_time
    e = train_data._surv_event
    eta = np.clip(preds, -15.0, 15.0)
    exp_eta = np.exp(eta)

    order = np.argsort(-t, kind="mergesort")
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(t))

    t_s = t[order]
    e_s = e[order]
    w_s = exp_eta[order]

    uniq_neg_t, first_idx, counts = np.unique(-t_s, return_index=True, return_counts=True)
    last_idx = first_idx + counts - 1
    block_id = np.repeat(np.arange(len(uniq_neg_t)), counts)

    cum_w = np.cumsum(w_s)
    risk_sum = cum_w[last_idx]
    events_per_block = np.bincount(block_id, weights=e_s)

    h_inc = events_per_block / np.maximum(risk_sum, 1e-12)
    h2_inc = events_per_block / np.maximum(risk_sum ** 2, 1e-24)

    cum_h_suffix = np.cumsum(h_inc[::-1])[::-1]
    cum_h2_suffix = np.cumsum(h2_inc[::-1])[::-1]

    H_j = cum_h_suffix[block_id]
    H2_j = cum_h2_suffix[block_id]

    grad_s = w_s * H_j - e_s
    hess_s = np.maximum(w_s * H_j - (w_s ** 2) * H2_j, 1e-6)
    return grad_s[inv_order], hess_s[inv_order]


def fit_predict_gbdt_survival(
    X_ctx: np.ndarray,
    t_ctx: np.ndarray,
    e_ctx: np.ndarray,
    X_qry: np.ndarray,
    eval_grid: np.ndarray,
    seed: int = 42,
) -> ModelPrediction:
    n_ctx = X_ctx.shape[0]
    n_events = int(np.sum(e_ctx == 1))
    n_splits = min(5, max(2, n_events // 2))
    min_leaf = max(5, n_ctx // 12)

    params = {
        "boosting_type": "gbdt",
        "objective": _cox_breslow_lgb_obj,
        "learning_rate": 0.05,
        "num_leaves": 4,
        "max_depth": 2,
        "min_data_in_leaf": min_leaf,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 5.0,
        "min_gain_to_split": 1e-3,
        "use_missing": True,
        "zero_as_missing": False,
        "deterministic": True,
        "seed": seed,
        "num_threads": 4,
        "verbose": -1,
    }

    candidate_rounds = [5, 10, 20, 40, 60, 80]
    max_rounds = max(candidate_rounds)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    round_vvh_losses: dict[int, float] = {r: 0.0 for r in candidate_rounds}
    n_valid = 0

    for tr_i, _ in skf.split(np.zeros(n_ctx), e_ctx.astype(int)):
        if int(np.sum(e_ctx[tr_i] == 1)) < 2:
            continue
        dtrain = lgb.Dataset(X_ctx[tr_i], free_raw_data=False)
        dtrain._surv_time = t_ctx[tr_i].astype(np.float64)
        dtrain._surv_event = e_ctx[tr_i].astype(np.float64)

        bst_cv = lgb.train(
            params=params,
            train_set=dtrain,
            num_boost_round=max_rounds,
        )
        n_valid += 1
        for r in candidate_rounds:
            eta_all = bst_cv.predict(X_ctx, num_iteration=r)
            vvh_r = _neg_breslow_pll(eta_all, t_ctx, e_ctx) - _neg_breslow_pll(
                eta_all[tr_i], t_ctx[tr_i], e_ctx[tr_i]
            )
            round_vvh_losses[r] += vvh_r

    best_rounds = 20
    best_vvh = np.inf
    if n_valid > 0:
        for r in candidate_rounds:
            if round_vvh_losses[r] < best_vvh:
                best_vvh = round_vvh_losses[r]
                best_rounds = r

    d_full = lgb.Dataset(X_ctx, free_raw_data=False)
    d_full._surv_time = t_ctx.astype(np.float64)
    d_full._surv_event = e_ctx.astype(np.float64)
    bst_full = lgb.train(
        params=params,
        train_set=d_full,
        num_boost_round=best_rounds,
    )

    eta_ctx = bst_full.predict(X_ctx, num_iteration=best_rounds)
    eta_qry = bst_full.predict(X_qry, num_iteration=best_rounds)
    surv_probs = breslow_survival_curves(eta_ctx, t_ctx, e_ctx, eta_qry, eval_grid)
    return ModelPrediction(
        risk_scores=np.asarray(eta_qry, dtype=np.float64),
        surv_probs=surv_probs,
        extra_info={"selected_boost_rounds": best_rounds, "inner_cv_vvh_nll": best_vvh},
    )


# --------------------------------------------------------------------------- #
# 3. SIC (yayapa/sic, SuMoPP continuous-time head)
# --------------------------------------------------------------------------- #
class SICRunner:
    def __init__(self, survival_head: str = "SuMoPP", device: str = "cpu") -> None:
        from sic import SIC

        self.model = SIC(
            survival_head=survival_head,
            device=device,
            standardize=False,
            n_estimators=1,
            random_state=42,
        )
        self.model._ensure_model()

    def fit_predict(
        self,
        X_ctx: np.ndarray,
        t_ctx: np.ndarray,
        e_ctx: np.ndarray,
        X_qry: np.ndarray,
        eval_grid: np.ndarray,
    ) -> ModelPrediction:
        assert X_ctx.shape[1] <= 100, f"PFN feature count {X_ctx.shape[1]} exceeds 100!"
        surv_df = self.model.fit_predict_surv(
            X_ctx.astype(np.float32),
            (t_ctx.astype(np.float64), e_ctx.astype(int)),
            X_qry.astype(np.float32),
            eval_times=eval_grid,
        )
        # surv_df has shape (len(eval_grid), N_qry) -> transpose to (N_qry, len(eval_grid))
        surv_probs = np.clip(surv_df.to_numpy(dtype=np.float64).T, 0.0, 1.0)
        # Negative restricted mean survival time over eval_grid -> higher risk = lower survival
        risk_scores = -np.trapezoid(surv_probs, eval_grid, axis=1)
        return ModelPrediction(
            risk_scores=risk_scores,
            surv_probs=surv_probs,
            extra_info={"survival_head": self.model.survival_head},
        )


# --------------------------------------------------------------------------- #
# 4. SurvivalPFN (shi-ang/SurvivalPFN, survivalpfn_v0.1.pt)
# --------------------------------------------------------------------------- #
class SurvivalPFNRunner:
    def __init__(self, device: str = "cpu") -> None:
        from survivalpfn import SurvivalEstimator

        loader = SurvivalEstimator(device=device)
        loader.load_model()
        self.icl_model = loader.icl_model
        self.max_feature_size = loader.max_feature_size
        self.device = device
        self._estimator_cls = SurvivalEstimator

    def fit_predict(
        self,
        X_ctx: np.ndarray,
        t_ctx: np.ndarray,
        e_ctx: np.ndarray,
        X_qry: np.ndarray,
        eval_grid: np.ndarray,
    ) -> ModelPrediction:
        assert X_ctx.shape[1] <= 100, f"PFN feature count {X_ctx.shape[1]} exceeds 100!"
        assert X_ctx.shape[1] <= int(self.max_feature_size), (
            f"Feature count {X_ctx.shape[1]} exceeds SurvivalPFN max_feature_size={self.max_feature_size}"
        )
        est = self._estimator_cls(
            device=self.device,
            model_path=None,
            icl_model=self.icl_model,
            calibrate=False,
        )
        est.fit(
            X_ctx.astype(np.float32),
            e_ctx.astype(np.float32),
            t_ctx.astype(np.float32),
        )
        dist = est.predict_event_distribution(X_qry.astype(np.float32))
        t_tensor = torch.from_numpy(eval_grid.astype(np.float32)).to(self.device)
        surv_probs = np.clip(dist.survival_function(t_tensor).detach().cpu().numpy(), 0.0, 1.0)
        rmst = dist.rmst().detach().cpu().numpy().astype(np.float64)
        risk_scores = -rmst
        return ModelPrediction(
            risk_scores=risk_scores,
            surv_probs=surv_probs,
            extra_info={"max_feature_size": self.max_feature_size},
        )
