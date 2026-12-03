"""CPU Demo (< 1 min): Load frozen SurvivalICMIL checkpoint, predict survival curves on synthetic MIL bags, and compute subset attribution.

Usage:
    python demo/run_synthetic_demo.py
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sksurv.metrics import concordance_index_ipcw
from sksurv.util import Surv
import torch

from attribution.subset_attribution import batched_survival_subset_attribution
from icmil.datagen.config import CONFIGS
from icmil.datagen.priors.dataset import BaggedPriorDataset
from survicmil import SURVIVAL_ICMIL_ARCH, build_survival_icmil

EXPECTED_CKPT_SHA256 = "6b6d526b909360f0ecc46692733e500c4a77d80426d1a2d607890c7a4b6a5e90"


def verify_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def make_synthetic_demo_task(seed: int = 11) -> dict[str, np.ndarray]:
    """Sample one unseen synthetic MIL survival task (C = 100 context + Q = 48 query bags, K = 20, d = 25)
    from the shortcut-free joint SCM bag prior used in the paper."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cfg = CONFIGS["survival_paper"]
    arm = cfg.arms[0]
    prior_kwargs = {**asdict(cfg.shape), "device": "cpu", **arm.prior_kwargs}
    prior_kwargs["batch_size"] = 1

    dataset = BaggedPriorDataset(**prior_kwargs)
    params = dataset.sample_params()
    c_bags, q_bags = 100, 48
    params.n_bags = c_bags + q_bags
    params.bag_size = 20
    params.n_train = c_bags
    params.n_features = 25

    X, y, _d, _nb, _bs, _nt = dataset.get_batch(params=params)
    X_np = X[0, : c_bags + q_bags, :20, :25].cpu().numpy().astype(np.float32)
    y_np = y[0, : c_bags + q_bags].cpu().numpy().astype(np.float32)
    return {
        "X_ctx": X_np[:c_bags],
        "t_ctx": y_np[:c_bags, 0],
        "e_ctx": y_np[:c_bags, 1],
        "X_qry": X_np[c_bags:],
        "t_qry": y_np[c_bags:, 0],
        "e_qry": y_np[c_bags:, 1],
    }


def main() -> None:
    t0 = time.perf_counter()
    ckpt_path = REPO_ROOT / "checkpoints" / "checkpoint_step_0004000.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Missing checkpoint at {ckpt_path}; run 'python checkpoints/download_checkpoint.py' first."
        )

    sha = verify_sha256(ckpt_path)
    assert sha == EXPECTED_CKPT_SHA256, f"SHA-256 mismatch: {sha} != {EXPECTED_CKPT_SHA256}"
    print(f"[1/4] Verified checkpoint SHA-256: {sha[:16]}...")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = dict(ckpt.get("arch", SURVIVAL_ICMIL_ARCH))
    arch["gradient_checkpointing"] = False
    model = build_survival_icmil(arch)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    print(f"[2/4] Loaded frozen SurvivalICMIL step-{ckpt.get('step')} checkpoint on CPU.")

    task = make_synthetic_demo_task(seed=11)
    X_ctx = torch.from_numpy(task["X_ctx"]).unsqueeze(0)
    t_ctx = torch.from_numpy(task["t_ctx"]).unsqueeze(0)
    e_ctx = torch.from_numpy(task["e_ctx"]).unsqueeze(0)
    X_qry = torch.from_numpy(task["X_qry"]).unsqueeze(0)

    with torch.no_grad():
        out_norm = model(X_ctx, t_ctx, e_ctx, X_qry)
        perm = torch.randperm(t_ctx.shape[1], generator=torch.Generator().manual_seed(99))
        out_shuf = model(X_ctx, t_ctx[:, perm], e_ctx[:, perm], X_qry)

    risk_norm = out_norm["risk"].squeeze(0).numpy()
    risk_shuf = out_shuf["risk"].squeeze(0).numpy()
    surv_curves = out_norm["survival"].squeeze(0).numpy()
    t_scale = float(out_norm["time_scale"].squeeze(0).item())
    num_bins = surv_curves.shape[-1]
    bin_grid = (np.arange(1, num_bins + 1, dtype=np.float64) / float(num_bins)) * t_scale

    y_ctx_st = Surv.from_arrays(event=task["e_ctx"].astype(bool), time=task["t_ctx"])
    y_qry_st = Surv.from_arrays(event=task["e_qry"].astype(bool), time=task["t_qry"])
    tau = float(min(task["t_ctx"][task["e_ctx"] == 1].max(), task["t_qry"].max()) * 0.90)
    uno_norm = float(concordance_index_ipcw(y_ctx_st, y_qry_st, risk_norm, tau=tau)[0])
    uno_shuf = float(concordance_index_ipcw(y_ctx_st, y_qry_st, risk_shuf, tau=tau)[0])
    print(f"[3/4] Predicted {len(risk_norm)} query survival curves: Uno C = {uno_norm:.4f} (context-shuffled control = {uno_shuf:.4f}).")

    # Build a 60-instance query bag by combining 10 instances from the highest-risk bag with 50 from the lowest-risk bag
    hi_idx = int(np.argmax(risk_norm))
    lo_idx = int(np.argmin(risk_norm))
    bag_60 = np.vstack([
        task["X_qry"][hi_idx, :10],
        task["X_qry"][lo_idx, :20],
        task["X_qry"][lo_idx, :20],
        task["X_qry"][lo_idx, :10],
    ]).astype(np.float32)

    att = batched_survival_subset_attribution(
        model=model,
        x_context=X_ctx,
        t_context=t_ctx,
        e_context=e_ctx,
        query_bag_25d=bag_60,
        n_subsets=300,
        subset_size=20,
        batch_query_chunk=50,
        seed=1234,
    )
    sh_r = float(att["reliability"]["pearson_r"])
    contrib_60 = np.asarray(att["contributions"], dtype=np.float64)
    print(f"[4/4] Computed 60-instance subset attribution (N_sub=300): split-half Pearson r = {sh_r:.4f}.")

    out_dir = REPO_ROOT / "demo" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.2))
    order = np.argsort(risk_norm)
    for idx, lbl, col in [(order[0], "Lowest risk", "#1d4ed8"), (order[len(order) // 2], "Median risk", "#059669"), (order[-1], "Highest risk", "#dc2626")]:
        ax1.plot(np.concatenate([[0.0], bin_grid]), np.concatenate([[1.0], surv_curves[idx]]), label=f"{lbl} (r={risk_norm[idx]:.2f})", color=col, lw=1.6)
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Predicted survival S(t)")
    ax1.set_ylim(0.0, 1.03)
    ax1.set_title(f"Synthetic Query Curves (Uno C = {uno_norm:.3f})")
    ax1.legend(fontsize=8)

    colors = ["#dc2626" if i < 10 else "#64748b" for i in range(60)]
    ax2.bar(np.arange(60), contrib_60, color=colors, width=0.8)
    ax2.axhline(0.0, color="#0f172a", lw=0.8)
    ax2.set_xlabel("Instance index (0..9 from high-risk bag)")
    ax2.set_ylabel("Subset contribution")
    ax2.set_title(f"Subset Attribution (split-half r = {sh_r:.3f})")
    fig.tight_layout()
    fig.savefig(out_dir / "demo_survival_and_attribution.png", dpi=200)
    plt.close(fig)

    elapsed = time.perf_counter() - t0
    summary = {
        "checkpoint_sha256": sha,
        "checkpoint_step": int(ckpt.get("step", 4000)),
        "n_context_bags": int(task["X_ctx"].shape[0]),
        "n_query_bags": int(task["X_qry"].shape[0]),
        "uno_c_normal": round(uno_norm, 4),
        "uno_c_context_label_shuffled": round(uno_shuf, 4),
        "attribution_split_half_r": round(float(sh_r), 4),
        "high_risk_instances_mean_contrib": round(float(np.mean(contrib_60[:10])), 5),
        "low_risk_instances_mean_contrib": round(float(np.mean(contrib_60[10:])), 5),
        "runtime_seconds": round(elapsed, 2),
    }
    out_json = out_dir / "demo_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Demo finished in {elapsed:.2f} s -> {out_json}")


if __name__ == "__main__":
    main()
