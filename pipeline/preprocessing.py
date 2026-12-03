"""Context-only preprocessing for clinical baseline features and UNI slide embeddings.

All encoders, imputers, scalers, and PCA projections are fitted strictly on
context (or inner CV training) rows inside each draw/fold and applied to query rows.

For PFN models (SIC and SurvivalPFN), encoded feature dimensionality is strictly
capped at <= 99 (<= 100, matching SurvivalPFN's native max_feature_size=99 without
triggering internal SVD overrides) using context-only transformations.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


PFN_MAX_FEATURES = 99


@dataclass
class EncodedDrawData:
    X_ctx: np.ndarray
    X_qry: np.ndarray
    n_features: int
    encoding_note: str


def _safe_zscore_fit_transform(X_ctx: np.ndarray, X_qry: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(X_ctx, axis=0, keepdims=True)
    std = np.std(X_ctx, axis=0, keepdims=True)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.where(np.isfinite(std) & (std > 1e-12), std, 1.0)
    return ((X_ctx - mean) / std).astype(np.float64), ((X_qry - mean) / std).astype(np.float64)


def _safe_context_mean_impute(X_ctx: np.ndarray, X_qry: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    imp = SimpleImputer(strategy="mean", keep_empty_features=True)
    X_ctx_i = imp.fit_transform(X_ctx)
    X_qry_i = imp.transform(X_qry)
    X_ctx_i = np.nan_to_num(X_ctx_i, nan=0.0, posinf=0.0, neginf=0.0)
    X_qry_i = np.nan_to_num(X_qry_i, nan=0.0, posinf=0.0, neginf=0.0)
    return X_ctx_i, X_qry_i


def fit_transform_slide_pca(
    U_ctx: np.ndarray,
    U_qry: np.ndarray,
    pca_dim: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Standardize 1024-d pooled slide features on context, fit PCA on context,
    and standardize resulting principal components on context.
    """
    scaler_in = StandardScaler()
    U_ctx_s = scaler_in.fit_transform(U_ctx)
    U_qry_s = scaler_in.transform(U_qry)
    U_ctx_s = np.nan_to_num(U_ctx_s, nan=0.0)
    U_qry_s = np.nan_to_num(U_qry_s, nan=0.0)

    k_eff = min(int(pca_dim), U_ctx_s.shape[0] - 1, U_ctx_s.shape[1])
    pca = PCA(n_components=k_eff, svd_solver="full", random_state=seed)
    Z_ctx = pca.fit_transform(U_ctx_s)
    Z_qry = pca.transform(U_qry_s)
    Z_ctx_z, Z_qry_z = _safe_zscore_fit_transform(Z_ctx, Z_qry)
    return Z_ctx_z, Z_qry_z, int(k_eff)


def _encode_ohe_with_nan_preserved(
    df_ctx: pd.DataFrame,
    df_qry: pd.DataFrame,
    cat_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """One-hot encode categorical columns using context-observed non-missing levels,
    setting dummy entries to NaN where the original categorical feature was NaN so
    subsequent context-mean imputation assigns empirical context category frequencies.
    """
    ctx_blocks: list[np.ndarray] = []
    qry_blocks: list[np.ndarray] = []

    for col in cat_cols:
        s_ctx = df_ctx[col]
        s_qry = df_qry[col]
        ctx_na = s_ctx.isna().to_numpy()
        qry_na = s_qry.isna().to_numpy()

        non_na_vals = sorted(s_ctx.dropna().astype(str).unique().tolist())
        if len(non_na_vals) == 0:
            b_ctx = np.full((len(df_ctx), 1), np.nan, dtype=np.float64)
            b_qry = np.full((len(df_qry), 1), np.nan, dtype=np.float64)
            ctx_blocks.append(b_ctx)
            qry_blocks.append(b_qry)
            continue

        drop_arg = "if_binary" if len(non_na_vals) == 2 else None
        ohe = OneHotEncoder(
            categories=[non_na_vals],
            drop=drop_arg,
            handle_unknown="ignore",
            sparse_output=False,
            dtype=np.float64,
        )
        fill_tok = non_na_vals[0]
        ctx_filled = s_ctx.fillna(fill_tok).astype(str).to_numpy().reshape(-1, 1)
        qry_filled = s_qry.fillna(fill_tok).astype(str).to_numpy().reshape(-1, 1)

        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            b_ctx = ohe.fit_transform(ctx_filled)
            b_qry = ohe.transform(qry_filled)
        b_ctx[ctx_na, :] = np.nan
        b_qry[qry_na, :] = np.nan
        ctx_blocks.append(b_ctx)
        qry_blocks.append(b_qry)

    return np.hstack(ctx_blocks), np.hstack(qry_blocks)


def encode_for_linear_or_tree(
    df_ctx: pd.DataFrame,
    df_qry: pd.DataFrame,
    cat_cols: list[str],
    num_cols: list[str],
    input_variant: str,
    U_ctx: np.ndarray | None = None,
    U_qry: np.ndarray | None = None,
    pca_dim: int | None = None,
    standardize: bool = True,
    seed: int = 42,
) -> EncodedDrawData:
    """Context-only encoder for Ridge Cox (standardize=True) and GBDT (standardize=False).

    Supported input_variant values:
      - 'a': baseline features with context-mean imputation
      - 'a_native': baseline features with raw NaNs preserved (for native missingness GBDT check)
      - 'b': baseline features with context-mean imputation + 1 missing indicator per baseline feature (+60 cols)
      - 'c_16', 'c_32', 'c_64': slide PCA features only
      - 'd_16', 'd_32', 'd_64': baseline ('a') + slide PCA features
    """
    all_base_cols = cat_cols + num_cols

    if input_variant.startswith("c_"):
        assert U_ctx is not None and U_qry is not None and pca_dim is not None
        Z_ctx, Z_qry, k_eff = fit_transform_slide_pca(U_ctx, U_qry, pca_dim=pca_dim, seed=seed)
        return EncodedDrawData(
            X_ctx=Z_ctx,
            X_qry=Z_qry,
            n_features=k_eff,
            encoding_note=f"slide_pca_{pca_dim} (effective_rank={k_eff})",
        )

    ohe_ctx, ohe_qry = _encode_ohe_with_nan_preserved(df_ctx, df_qry, cat_cols)
    num_ctx = df_ctx[num_cols].to_numpy(dtype=np.float64)
    num_qry = df_qry[num_cols].to_numpy(dtype=np.float64)

    raw_ctx = np.hstack([ohe_ctx, num_ctx])
    raw_qry = np.hstack([ohe_qry, num_qry])

    if input_variant == "a_native":
        return EncodedDrawData(
            X_ctx=raw_ctx,
            X_qry=raw_qry,
            n_features=raw_ctx.shape[1],
            encoding_note=f"ohe_cat+num_raw_nan ({raw_ctx.shape[1]} cols)",
        )

    imp_ctx, imp_qry = _safe_context_mean_impute(raw_ctx, raw_qry)
    if standardize:
        base_ctx, base_qry = _safe_zscore_fit_transform(imp_ctx, imp_qry)
    else:
        base_ctx, base_qry = imp_ctx, imp_qry

    if input_variant == "a":
        return EncodedDrawData(
            X_ctx=base_ctx,
            X_qry=base_qry,
            n_features=base_ctx.shape[1],
            encoding_note=f"ohe_cat+num_ctx_mean_imp ({base_ctx.shape[1]} cols)",
        )

    if input_variant == "b":
        ind_ctx = df_ctx[all_base_cols].isna().to_numpy(dtype=np.float64)
        ind_qry = df_qry[all_base_cols].isna().to_numpy(dtype=np.float64)
        if standardize:
            ind_ctx_s, ind_qry_s = _safe_zscore_fit_transform(ind_ctx, ind_qry)
            # Keep constant zero-variance indicators strictly 0.0 so L2 penalty ignores them
            zero_var = np.std(ind_ctx, axis=0) <= 1e-12
            ind_ctx_s[:, zero_var] = 0.0
            ind_qry_s[:, zero_var] = 0.0
        else:
            ind_ctx_s, ind_qry_s = ind_ctx, ind_qry
        X_ctx_b = np.hstack([base_ctx, ind_ctx_s])
        X_qry_b = np.hstack([base_qry, ind_qry_s])
        return EncodedDrawData(
            X_ctx=X_ctx_b,
            X_qry=X_qry_b,
            n_features=X_ctx_b.shape[1],
            encoding_note=f"ohe_cat+num_ctx_mean_imp+{ind_ctx.shape[1]}_indicators ({X_ctx_b.shape[1]} cols)",
        )

    if input_variant.startswith("d_"):
        assert U_ctx is not None and U_qry is not None and pca_dim is not None
        Z_ctx, Z_qry, k_eff = fit_transform_slide_pca(U_ctx, U_qry, pca_dim=pca_dim, seed=seed)
        X_ctx_d = np.hstack([base_ctx, Z_ctx])
        X_qry_d = np.hstack([base_qry, Z_qry])
        return EncodedDrawData(
            X_ctx=X_ctx_d,
            X_qry=X_qry_d,
            n_features=X_ctx_d.shape[1],
            encoding_note=f"ohe_cat+num_ctx_mean_imp+slide_pca_{pca_dim}(eff={k_eff}) ({X_ctx_d.shape[1]} cols)",
        )

    raise ValueError(f"Unknown input_variant={input_variant!r}")


def _deduplicate_context_indicators(
    ind_ctx: np.ndarray,
    ind_qry: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop all-zero (non-missing in context) indicator columns and collapse
    byte-identical co-missingness indicator columns on context (e.g. analytes from
    the same blood tube), averaging within each context-identical group on query.
    """
    non_const = np.std(ind_ctx, axis=0) > 1e-12
    c_sub = ind_ctx[:, non_const]
    q_sub = ind_qry[:, non_const]
    if c_sub.shape[1] == 0:
        return np.zeros((ind_ctx.shape[0], 0)), np.zeros((ind_qry.shape[0], 0))

    groups: dict[bytes, list[int]] = {}
    for j in range(c_sub.shape[1]):
        key = c_sub[:, j].astype(np.uint8).tobytes()
        groups.setdefault(key, []).append(j)

    c_cols = [c_sub[:, idxs[0]] for idxs in groups.values()]
    q_cols = [q_sub[:, idxs].mean(axis=1) for idxs in groups.values()]
    return np.column_stack(c_cols), np.column_stack(q_cols)


def encode_for_pfn_capped100(
    df_ctx: pd.DataFrame,
    df_qry: pd.DataFrame,
    cat_cols: list[str],
    num_cols: list[str],
    input_variant: str,
    U_ctx: np.ndarray | None = None,
    U_qry: np.ndarray | None = None,
    pca_dim: int | None = None,
    max_features: int = PFN_MAX_FEATURES,
    seed: int = 42,
) -> EncodedDrawData:
    """Context-only encoder for PFN models (SIC and SurvivalPFN) keeping encoded
    feature count strictly <= ``max_features`` (99 <= 100):
      1. Categorical features (16) are ordinal-encoded on context (1 col/feature),
         preserving NaN prior to context-mean imputation -> 60 baseline cols in (a).
      2. In (b), constant context-zero missing indicators are dropped and identical
         co-missingness blood-tube indicators are grouped on context (~26-32 unique
         indicator columns), giving ~86-92 cols (<= 99) with zero baseline compression.
      3. In (c), slide PCA gives 16, 32, or 64 cols (49 at ctx=50 for pca=64), all <= 99.
      4. In (d), pca_16 (76 cols) and pca_32 (92 cols) need zero compression; only
         when 60 + k_slide > 99 (pca_64) are the 38 collinear blood analytes reduced
         via context-fitted PCA to (99 - 22 - k_slide) components so total cols == 99 <= 100.
    """
    if input_variant.startswith("c_"):
        assert U_ctx is not None and U_qry is not None and pca_dim is not None
        Z_ctx, Z_qry, k_eff = fit_transform_slide_pca(U_ctx, U_qry, pca_dim=pca_dim, seed=seed)
        assert Z_ctx.shape[1] <= max_features
        return EncodedDrawData(
            X_ctx=Z_ctx,
            X_qry=Z_qry,
            n_features=k_eff,
            encoding_note=f"pfn_slide_pca_{pca_dim} (effective_rank={k_eff})",
        )

    non_blood_num = [c for c in num_cols if not c.startswith("blood_")]
    blood_num = [c for c in num_cols if c.startswith("blood_")]
    all_base_cols = cat_cols + non_blood_num + blood_num

    ord_enc = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        encoded_missing_value=np.nan,
        dtype=np.float64,
    )
    cat_ctx = ord_enc.fit_transform(df_ctx[cat_cols])
    cat_qry = ord_enc.transform(df_qry[cat_cols])

    nb_ctx = df_ctx[non_blood_num].to_numpy(dtype=np.float64)
    nb_qry = df_qry[non_blood_num].to_numpy(dtype=np.float64)

    bl_ctx = df_ctx[blood_num].to_numpy(dtype=np.float64)
    bl_qry = df_qry[blood_num].to_numpy(dtype=np.float64)

    clinpath_ctx, clinpath_qry = _safe_context_mean_impute(
        np.hstack([cat_ctx, nb_ctx]), np.hstack([cat_qry, nb_qry])
    )
    clinpath_ctx, clinpath_qry = _safe_zscore_fit_transform(clinpath_ctx, clinpath_qry)

    blood_ctx, blood_qry = _safe_context_mean_impute(bl_ctx, bl_qry)
    blood_ctx, blood_qry = _safe_zscore_fit_transform(blood_ctx, blood_qry)

    base_ctx = np.hstack([clinpath_ctx, blood_ctx])
    base_qry = np.hstack([clinpath_qry, blood_qry])

    if input_variant == "a":
        assert base_ctx.shape[1] <= max_features
        return EncodedDrawData(
            X_ctx=base_ctx,
            X_qry=base_qry,
            n_features=base_ctx.shape[1],
            encoding_note=f"pfn_ordinal_cat+num_ctx_mean_imp ({base_ctx.shape[1]} cols)",
        )

    if input_variant == "b":
        ind_raw_ctx = df_ctx[all_base_cols].isna().to_numpy(dtype=np.float64)
        ind_raw_qry = df_qry[all_base_cols].isna().to_numpy(dtype=np.float64)
        ind_ctx, ind_qry = _deduplicate_context_indicators(ind_raw_ctx, ind_raw_qry)
        if ind_ctx.shape[1] > 0:
            ind_ctx, ind_qry = _safe_zscore_fit_transform(ind_ctx, ind_qry)

        if base_ctx.shape[1] + ind_ctx.shape[1] <= max_features:
            X_ctx_b = np.hstack([base_ctx, ind_ctx])
            X_qry_b = np.hstack([base_qry, ind_qry])
            note = f"pfn_60_base+{ind_ctx.shape[1]}_unique_ctx_indicators ({X_ctx_b.shape[1]} cols)"
        else:
            k_blood = max(1, max_features - clinpath_ctx.shape[1] - ind_ctx.shape[1])
            k_blood = min(k_blood, blood_ctx.shape[0] - 1, blood_ctx.shape[1])
            pca_b = PCA(n_components=k_blood, svd_solver="full", random_state=seed)
            b_pca_ctx, b_pca_qry = _safe_zscore_fit_transform(
                pca_b.fit_transform(blood_ctx), pca_b.transform(blood_qry)
            )
            X_ctx_b = np.hstack([clinpath_ctx, b_pca_ctx, ind_ctx])
            X_qry_b = np.hstack([clinpath_qry, b_pca_qry, ind_qry])
            note = f"pfn_22_clinpath+{k_blood}_blood_pca+{ind_ctx.shape[1]}_ind ({X_ctx_b.shape[1]} cols)"

        assert X_ctx_b.shape[1] <= max_features
        return EncodedDrawData(
            X_ctx=X_ctx_b,
            X_qry=X_qry_b,
            n_features=X_ctx_b.shape[1],
            encoding_note=note,
        )

    if input_variant.startswith("d_"):
        assert U_ctx is not None and U_qry is not None and pca_dim is not None
        Z_ctx, Z_qry, k_eff = fit_transform_slide_pca(U_ctx, U_qry, pca_dim=pca_dim, seed=seed)
        if base_ctx.shape[1] + k_eff <= max_features:
            X_ctx_d = np.hstack([base_ctx, Z_ctx])
            X_qry_d = np.hstack([base_qry, Z_qry])
            note = f"pfn_60_base+slide_pca_{pca_dim}(eff={k_eff}) ({X_ctx_d.shape[1]} cols)"
        else:
            k_blood = max_features - clinpath_ctx.shape[1] - k_eff
            k_blood = min(k_blood, blood_ctx.shape[0] - 1, blood_ctx.shape[1])
            pca_b = PCA(n_components=k_blood, svd_solver="full", random_state=seed)
            b_pca_ctx, b_pca_qry = _safe_zscore_fit_transform(
                pca_b.fit_transform(blood_ctx), pca_b.transform(blood_qry)
            )
            X_ctx_d = np.hstack([clinpath_ctx, b_pca_ctx, Z_ctx])
            X_qry_d = np.hstack([clinpath_qry, b_pca_qry, Z_qry])
            note = f"pfn_22_clinpath+{k_blood}_blood_pca+slide_pca_{pca_dim}(eff={k_eff}) ({X_ctx_d.shape[1]} cols)"

        assert X_ctx_d.shape[1] <= max_features
        return EncodedDrawData(
            X_ctx=X_ctx_d,
            X_qry=X_qry_d,
            n_features=X_ctx_d.shape[1],
            encoding_note=note,
        )

    raise ValueError(f"Unknown input_variant={input_variant!r}")
