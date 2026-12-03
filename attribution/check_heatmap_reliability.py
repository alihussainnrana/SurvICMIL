"""Split-half reliability check for exploratory SurvivalICMIL patch-contribution heatmaps.

Evaluates the exact 12 TCGA-HNSC (C = 200, draw = 0) risk-selected query slides using
two independent random halves (A and B) of K in {500, 2000, 5000, 10000} random 20-patch subsets.
Exploits zero query-to-query attention in SurvivalICMIL (verified numerically before running)
to batch many query subsets per context forward pass.

Read-only with respect to results/external_tcga_hnsc_run/.
Saves reliability tables and per-slide timing to results/heatmaps/.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import StratifiedShuffleSplit
import torch

EVAL_ROOT = Path(__file__).resolve().parents[2]
ICMIL_SURV_ROOT = EVAL_ROOT / "icmil_surv"
for p in (str(EVAL_ROOT), str(ICMIL_SURV_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from pipeline.run_tcga_hnsc_external_eval import fit_context_slide_pca25_affine_safe, load_external_bags
from icmil.survival_model import build_survival_icmil

MANIFEST_CSV = EVAL_ROOT / "external_tcga_hnsc" / "tcga_hnsc_curated_manifest.csv"
H5_DIR = EVAL_ROOT / "external_tcga_hnsc" / "features_h5"
EXT_RUN_DIR = EVAL_ROOT / "results" / "external_tcga_hnsc_run"
OUT_DIR = EVAL_ROOT / "results" / "heatmaps"
CKPT_4K = ICMIL_SURV_ROOT / "workdir" / "phase4b_checkpoints" / "checkpoint_step_0004000.pt"

CONTEXT_SIZE = 200
DRAW_IDX = 0
PATCHES_PER_SUBSET = 20
SUBSET_COUNTS = (500, 2000, 5000, 10000, 20000, 50000)
MAX_K = max(SUBSET_COUNTS)


def compute_contrib_from_subsets(idx_mat: np.ndarray, risks: np.ndarray, m_i: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized patch contribution: mean(risk | patch in subset) - mean(risk | patch not in subset)."""
    n_sub = len(risks)
    # Accumulate via bincount / add.at to avoid allocating huge (10000, 1544) boolean matrices repeatedly
    flat_idx = idx_mat.reshape(-1)
    flat_r = np.repeat(risks, idx_mat.shape[1])
    cnt_in = np.bincount(flat_idx, minlength=m_i).astype(np.int64)
    sum_in = np.bincount(flat_idx, weights=flat_r, minlength=m_i).astype(np.float64)
    # Note: since sampling is without replacement per subset (for m_i >= 20), each patch appears at most once per subset.
    cnt_out = n_sub - cnt_in
    tot_sum = float(risks.sum())
    contrib = np.full(m_i, np.nan, dtype=np.float64)
    valid = (cnt_in >= 1) & (cnt_out >= 1)
    contrib[valid] = (sum_in[valid] / cnt_in[valid]) - ((tot_sum - sum_in[valid]) / cnt_out[valid])
    return contrib, cnt_in


@torch.no_grad()
def eval_subsets_batched_by_context(
    model: torch.nn.Module,
    ens_ctx_50: np.ndarray,
    t_ctx_d: torch.Tensor,
    e_ctx_d: torch.Tensor,
    proj_by_sel: list[np.ndarray],
    idx_mats: list[np.ndarray],  # list of length 12, each (K, 20)
    device: torch.device,
    q_chunk: int = 480,
) -> tuple[np.ndarray, float]:
    """Evaluate K subsets for all 12 slides where subset s uses context subset (s % 50).
    Returns risks of shape (K, 12) and wall-clock GPU inference time in seconds.
    """
    n_sel = len(proj_by_sel)
    k_tot = idx_mats[0].shape[0]
    assert k_tot % 50 == 0
    reps_per_ctx = k_tot // 50  # e.g., 200 for K=10000

    risks_out = np.empty((k_tot, n_sel), dtype=np.float64)
    use_bf16 = device.type == "cuda"

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    t_c = t_ctx_d.unsqueeze(0)  # (1, 200)
    e_c = e_ctx_d.unsqueeze(0)  # (1, 200)

    for c_id in range(50):
        # Subset indices that pair with context c_id: c_id, c_id+50, c_id+100, ...
        s_indices = np.arange(c_id, k_tot, 50, dtype=np.int64)  # length reps_per_ctx
        # Gather query bags for all 12 slides x reps_per_ctx -> (12 * reps_per_ctx, 20, 25)
        q_bags_list = [proj_by_sel[si][idx_mats[si][s_indices]] for si in range(n_sel)]
        q_all = np.concatenate(q_bags_list, axis=0)  # (n_sel * reps_per_ctx, 20, 25)
        n_q_tot = q_all.shape[0]

        X_c = torch.from_numpy(np.ascontiguousarray(ens_ctx_50[c_id : c_id + 1], dtype=np.float32)).to(device)
        preds_flat = np.empty(n_q_tot, dtype=np.float64)

        for q0 in range(0, n_q_tot, q_chunk):
            q1 = min(q0 + q_chunk, n_q_tot)
            X_q = torch.from_numpy(np.ascontiguousarray(q_all[q0:q1], dtype=np.float32)).unsqueeze(0).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(X_c, t_c, e_c, X_q)
            preds_flat[q0:q1] = out["risk"][0].float().cpu().numpy().astype(np.float64)

        # Unpack back to (reps_per_ctx, n_sel)
        preds_2d = preds_flat.reshape(n_sel, reps_per_ctx).T  # (reps_per_ctx, n_sel)
        risks_out[s_indices] = preds_2d

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = float(time.perf_counter() - t0)
    return risks_out, elapsed


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    man = pd.read_csv(MANIFEST_CSV)
    man["patient_id"] = man["patient_id"].astype(str)
    man = man.sort_values("patient_id").reset_index(drop=True)
    t_all = man["os_time_days"].to_numpy(dtype=np.float64)
    e_all = man["os_event"].to_numpy(dtype=np.int64)

    split_seed = 20279000 + CONTEXT_SIZE * 100 + DRAW_IDX
    sss = StratifiedShuffleSplit(n_splits=1, train_size=CONTEXT_SIZE, random_state=split_seed)
    ctx_idx, qry_idx = next(sss.split(np.zeros(len(man)), e_all))
    ctx_idx = np.sort(ctx_idx.astype(np.int64))
    qry_idx = np.sort(qry_idx.astype(np.int64))

    frozen_icmil = np.asarray(
        np.load(EXT_RUN_DIR / "cache" / "preds_survival_icmil_step4000.npz")["risk_cs200_d0"], dtype=np.float64
    )
    order = np.argsort(frozen_icmil)
    mid_start = (len(order) - 4) // 2
    sel_specs: list[tuple[str, str, int]] = []
    for k, qp in enumerate(list(order[-4:][::-1]), 1):
        sel_specs.append((f"High-{k}", "HIGH", int(qp)))
    for k, qp in enumerate(list(order[mid_start : mid_start + 4]), 1):
        sel_specs.append((f"Mid-{k}", "MIDDLE", int(qp)))
    for k, qp in enumerate(list(order[:4]), 1):
        sel_specs.append((f"Low-{k}", "LOW", int(qp)))

    print("[Reliability] Loading 448 verified 448-px UNI bags...", flush=True)
    store = load_external_bags(man, H5_DIR)
    u_all = store.bag_sums / np.maximum(store.bag_counts[:, None], 1).astype(np.float64)

    draw_seed = 40000 + CONTEXT_SIZE * 100 + DRAW_IDX
    base_seed = 20278000 + CONTEXT_SIZE * 100 + DRAW_IDX
    A_z, b_z = fit_context_slide_pca25_affine_safe(u_all[ctx_idx], seed=draw_seed)
    A_t = torch.from_numpy(A_z.astype(np.float32)).to(device)
    b_t = torch.from_numpy(b_z.astype(np.float32)).to(device)

    # Exact deterministic 50 context subsets
    ens_ctx_50 = np.empty((50, len(ctx_idx), PATCHES_PER_SUBSET, 25), dtype=np.float32)
    for c_pos, p_idx in enumerate(ctx_idx):
        bag_np = store.get_bag(int(p_idx))
        bag_t = torch.from_numpy(bag_np).to(device=device, dtype=torch.float32)
        proj = (bag_t @ A_t + b_t).cpu().numpy()
        m_i = bag_np.shape[0]
        pid_crc = int(zlib.crc32(store.pids[int(p_idx)].encode("utf-8")) & 0xFFFFFFFF)
        p_seed = base_seed * 10_007 + (pid_crc % 99_991) * 31 + int(p_idx)
        rng_sub = np.random.default_rng(p_seed)
        for s_idx in range(50):
            sel = rng_sub.choice(m_i, size=PATCHES_PER_SUBSET, replace=(m_i < PATCHES_PER_SUBSET))
            ens_ctx_50[s_idx, c_pos] = proj[sel]

    # Project all 12 selected query slides & generate two independent 10,000-subset index sets (A and B)
    proj_by_sel: list[np.ndarray] = []
    idx_A: list[np.ndarray] = []
    idx_B: list[np.ndarray] = []
    m_by_sel: list[int] = []
    pids_sel: list[str] = []

    for sel_i, (_rl, _gl, q_pos) in enumerate(sel_specs):
        p_idx = int(qry_idx[q_pos])
        pid = str(man.loc[p_idx, "patient_id"])
        pids_sel.append(pid)
        bag_np = store.get_bag(p_idx)
        bag_t = torch.from_numpy(bag_np).to(device=device, dtype=torch.float32)
        proj = (bag_t @ A_t + b_t).cpu().numpy()
        proj_by_sel.append(proj)
        m_i = bag_np.shape[0]
        m_by_sel.append(m_i)

        # Half A: exact Part 1 seed family; Half B: completely independent seed family
        rng_a = np.random.default_rng(20261130 + p_idx * 97 + sel_i)
        rng_b = np.random.default_rng(90261130 + p_idx * 97 + sel_i)
        mat_a = np.empty((MAX_K, PATCHES_PER_SUBSET), dtype=np.int64)
        mat_b = np.empty((MAX_K, PATCHES_PER_SUBSET), dtype=np.int64)
        for s_idx in range(MAX_K):
            mat_a[s_idx] = rng_a.choice(m_i, size=PATCHES_PER_SUBSET, replace=(m_i < PATCHES_PER_SUBSET))
            mat_b[s_idx] = rng_b.choice(m_i, size=PATCHES_PER_SUBSET, replace=(m_i < PATCHES_PER_SUBSET))
        idx_A.append(mat_a)
        idx_B.append(mat_b)

    # Load frozen SurvivalICMIL
    st4 = torch.load(CKPT_4K, map_location=device, weights_only=True)
    model_4k = build_survival_icmil(st4["arch"]).to(device)
    model_4k.load_state_dict(st4["model_state_dict"], strict=True)
    model_4k.eval()

    t_ctx_d = torch.from_numpy(np.ascontiguousarray(t_all[ctx_idx], dtype=np.float32)).to(device)
    e_ctx_d = torch.from_numpy(np.ascontiguousarray(e_all[ctx_idx], dtype=np.float32)).to(device)

    # Verify Q-batching parity against standard Q=12 on context 0
    with torch.no_grad():
        X_c0 = torch.from_numpy(np.ascontiguousarray(ens_ctx_50[0:1], dtype=np.float32)).to(device)
        X_q12 = torch.from_numpy(
            np.stack([proj_by_sel[i][idx_A[i][0]] for i in range(12)], axis=0)
        ).unsqueeze(0).to(device)
        X_q480 = torch.from_numpy(
            np.concatenate([proj_by_sel[i][idx_A[i][0:2000:50]] for i in range(12)], axis=0)
        ).unsqueeze(0).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            r_12 = model_4k(X_c0, t_ctx_d.unsqueeze(0), e_ctx_d.unsqueeze(0), X_q12)["risk"][0].float().cpu().numpy()
            r_480 = model_4k(X_c0, t_ctx_d.unsqueeze(0), e_ctx_d.unsqueeze(0), X_q480)["risk"][0].float().cpu().numpy()
        r_480_first = r_480.reshape(12, 40)[:, 0]
        parity_diff = float(np.max(np.abs(r_12 - r_480_first)))
        print(f"[Q-Batching Parity] max_abs_diff(Q=12 vs Q=480) = {parity_diff:.6e}", flush=True)
        assert parity_diff < 2e-3, f"Q-batching mismatch: {parity_diff}"

    # Evaluate both full 50,000-subset halves and directly time each K in {500, 2000, 5000, 10000, 20000}
    print(f"[Reliability] Evaluating Half A ({MAX_K:,} subsets x 12 slides)...", flush=True)
    risks_A, time_A_max = eval_subsets_batched_by_context(model_4k, ens_ctx_50, t_ctx_d, e_ctx_d, proj_by_sel, idx_A, device)
    print(f"  Half A ({MAX_K:,} subsets) done in {time_A_max:.2f}s ({time_A_max / 12.0:.3f} s/slide)", flush=True)

    print(f"[Reliability] Evaluating Half B ({MAX_K:,} subsets x 12 slides)...", flush=True)
    risks_B, time_B_max = eval_subsets_batched_by_context(model_4k, ens_ctx_50, t_ctx_d, e_ctx_d, proj_by_sel, idx_B, device)
    print(f"  Half B ({MAX_K:,} subsets) done in {time_B_max:.2f}s ({time_B_max / 12.0:.3f} s/slide)", flush=True)

    # Direct wall-clock timing for each K < MAX_K (one pass of 12 slides each)
    time_per_slide_by_k: dict[int, float] = {MAX_K: round(0.5 * (time_A_max + time_B_max) / 12.0, 4)}
    for k_t in (500, 2000, 5000, 10000, 20000):
        _, dt_k = eval_subsets_batched_by_context(
            model_4k, ens_ctx_50, t_ctx_d, e_ctx_d, proj_by_sel, [m[:k_t] for m in idx_A], device
        )
        time_per_slide_by_k[k_t] = round(dt_k / 12.0, 4)
        print(f"  Direct timing K={k_t:5d}: total={dt_k:.2f}s ({dt_k / 12.0:.3f} s/slide)", flush=True)

    # Also test context-centered residuals (r_s - mean_r_for_ctx(s%50)) as a diagnostic comparison,
    # while primary reliability uses the exact raw risk formula from Part 1.
    rows: list[dict[str, Any]] = []
    summary_by_k: dict[str, Any] = {}

    for k_sub in SUBSET_COUNTS:
        r_pear_list = []
        r_spear_list = []
        r_pear_ctxcent_list = []
        for sel_i, (rank_label, grp_label, _qp) in enumerate(sel_specs):
            m_i = m_by_sel[sel_i]
            pid = pids_sel[sel_i]
            ca, cnt_a = compute_contrib_from_subsets(idx_A[sel_i][:k_sub], risks_A[:k_sub, sel_i], m_i)
            cb, cnt_b = compute_contrib_from_subsets(idx_B[sel_i][:k_sub], risks_B[:k_sub, sel_i], m_i)
            valid = np.isfinite(ca) & np.isfinite(cb)
            rp = float(pearsonr(ca[valid], cb[valid]).statistic)
            rs = float(spearmanr(ca[valid], cb[valid]).statistic)

            # Diagnostic: subtracting per-context-subset mean risk (removes ctx_0..49 baseline jitter)
            ra_sub = risks_A[:k_sub, sel_i].reshape(-1, 50)
            rb_sub = risks_B[:k_sub, sel_i].reshape(-1, 50)
            ra_c = (ra_sub - ra_sub.mean(axis=0, keepdims=True)).reshape(-1)
            rb_c = (rb_sub - rb_sub.mean(axis=0, keepdims=True)).reshape(-1)
            ca_c, _ = compute_contrib_from_subsets(idx_A[sel_i][:k_sub], ra_c, m_i)
            cb_c, _ = compute_contrib_from_subsets(idx_B[sel_i][:k_sub], rb_c, m_i)
            rp_c = float(pearsonr(ca_c[valid], cb_c[valid]).statistic)

            r_pear_list.append(rp)
            r_spear_list.append(rs)
            r_pear_ctxcent_list.append(rp_c)
            rows.append(
                {
                    "n_subsets": k_sub,
                    "rank_label": rank_label,
                    "risk_group": grp_label,
                    "patient_id": pid,
                    "n_patches": m_i,
                    "n_patches_both_halves": int(valid.sum()),
                    "median_appearances_per_half": float(np.median(cnt_a)),
                    "split_half_pearson_r": round(rp, 4),
                    "split_half_spearman_rho": round(rs, 4),
                    "split_half_pearson_ctx_centered": round(rp_c, 4),
                    "time_sec_per_slide": time_per_slide_by_k[k_sub],
                }
            )
        summary_by_k[str(k_sub)] = {
            "n_subsets": k_sub,
            "pearson_r_median": round(float(np.median(r_pear_list)), 4),
            "pearson_r_min": round(float(np.min(r_pear_list)), 4),
            "pearson_r_max": round(float(np.max(r_pear_list)), 4),
            "spearman_rho_median": round(float(np.median(r_spear_list)), 4),
            "spearman_rho_min": round(float(np.min(r_spear_list)), 4),
            "spearman_rho_max": round(float(np.max(r_spear_list)), 4),
            "pearson_ctx_centered_median": round(float(np.median(r_pear_ctxcent_list)), 4),
            "time_sec_per_slide": time_per_slide_by_k[k_sub],
        }

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "heatmap_reliability_by_subset_count.csv", index=False)
    (OUT_DIR / "heatmap_reliability_summary.json").write_text(json.dumps(summary_by_k, indent=2), encoding="utf-8")

    # Save the 10,000-subset Half A & B risks + index matrices in a lightweight cache for instant re-rendering if needed
    np.savez_compressed(
        OUT_DIR / "_reliability_cache.npz",
        risks_A=risks_A,
        risks_B=risks_B,
        **{f"idx_A_{i}": idx_A[i] for i in range(12)},
        **{f"idx_B_{i}": idx_B[i] for i in range(12)},
    )

    print("\n=== SPLIT-HALF RELIABILITY SUMMARY (12 SLIDES) ===")
    for k_sub in SUBSET_COUNTS:
        sk = summary_by_k[str(k_sub)]
        print(
            f"K={k_sub:5d} | Pearson r: med={sk['pearson_r_median']:.4f} [{sk['pearson_r_min']:.4f}, {sk['pearson_r_max']:.4f}] | "
            f"Spearman ρ: med={sk['spearman_rho_median']:.4f} [{sk['spearman_rho_min']:.4f}, {sk['spearman_rho_max']:.4f}] | "
            f"ctx-centered r med={sk['pearson_ctx_centered_median']:.4f} | time={sk['time_sec_per_slide']:.3f} s/slide"
        )

    print("\n=== PER-PATIENT RELIABILITY TABLE (PEARSON r / SPEARMAN ρ) ===")
    piv_r = df.pivot(index=["rank_label", "patient_id", "n_patches"], columns="n_subsets", values="split_half_pearson_r")
    piv_s = df.pivot(index=["rank_label", "patient_id", "n_patches"], columns="n_subsets", values="split_half_spearman_rho")
    print("Pearson r:")
    print(piv_r.to_string())
    print("\nSpearman rho:")
    print(piv_s.to_string())


if __name__ == "__main__":
    main()
