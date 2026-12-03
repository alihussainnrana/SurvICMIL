"""Train Survival-ICMIL on the synthetic survival prior corpus with periodic shuffle checks.

Default architecture matches released 25-feature ICMIL (``SURVIVAL_ICMIL_ARCH``),
loads released 25-feature ICMIL weights into every layer except ``target_encoder`` and
``survival_head``, accumulates gradients across ``--micro-batch-size`` chunks up to the
prior's effective batch size (``128``), and evaluates on a fixed 200-task synthetic
validation set every ``--eval-every`` steps (default ``500``), logging:
  - ``uno_c_normal``
  - ``uno_c_ctx_label_shuffle``
  - ``uno_c_qry_bag_shuffle``
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import schedulefree
from scipy import stats
from sksurv.metrics import concordance_index_censored, concordance_index_ipcw
from sksurv.nonparametric import CensoringDistributionEstimator
import torch
from torch import nn

from icmil.datagen.config import PAPER_TRAIN_WEIGHTS, SURVIVAL_PAPER_CONFIG
from icmil.datagen.h5_dataset import BaggedPriorH5Dataset, MultiPriorH5Dataset
from icmil.datagen.h5_writer import BaggedPriorH5Writer
from icmil.datagen.priors.dataset import BaggedPriorDataset
from icmil.survival_model import (
    SURVIVAL_ICMIL_ARCH,
    SurvivalICMIL,
    build_survival_icmil,
    discrete_time_survival_loss,
    load_pretrained_icmil_into_survival,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("icmil.train_surv")

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VAL_H5 = _REPO_ROOT / "datasets" / "val_survival_200tasks.h5"
DEFAULT_HIGHCTX_VAL_H5 = _REPO_ROOT / "datasets" / "val_survival_highctx_150_200.h5"
_PATH_ARGS = frozenset(
    {"data_dir", "out", "ckpt_dir", "resume", "val_h5", "extra_val_h5", "val_log_csv", "ckpt_source"}
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_sksurv_struct(times: np.ndarray, events: np.ndarray) -> np.ndarray:
    out = np.empty(times.shape[0], dtype=[("event", "?"), ("time", "<f8")])
    out["event"] = np.asarray(events, dtype=bool)
    out["time"] = np.asarray(times, dtype=np.float64)
    return out


def compute_uno_ipcw_c(
    t_ctx: np.ndarray,
    e_ctx: np.ndarray,
    t_qry: np.ndarray,
    e_qry: np.ndarray,
    risk_qry: np.ndarray,
    min_censor_surv: float = 0.05,
) -> float:
    """Scale-invariant Uno IPCW C-index using context censoring distribution."""
    scale = max(float(np.median(t_ctx)), 1e-8)
    tc = np.asarray(t_ctx, dtype=np.float64) / scale
    tq = np.asarray(t_qry, dtype=np.float64) / scale
    ec = np.asarray(e_ctx, dtype=bool)
    eq = np.asarray(e_qry, dtype=bool)
    r = np.nan_to_num(np.asarray(risk_qry, dtype=np.float64), nan=0.0, posinf=1e6, neginf=-1e6)

    if int(eq.sum()) == 0:
        return 0.5
    if int(ec.sum()) == 0:
        return float(concordance_index_censored(eq, tq, r)[0])

    y_ctx = _make_sksurv_struct(tc, ec)
    y_qry = _make_sksurv_struct(tq, eq)
    cens_est = CensoringDistributionEstimator().fit(y_ctx)
    max_ctx_ev = float(np.max(tc[ec]))
    upper_cap = min(max_ctx_ev, float(np.max(tc)) * 0.99, float(np.max(tq)) * 0.99)
    lo = float(np.min(tc))
    if upper_cap <= lo:
        upper_cap = max_ctx_ev

    cand = np.linspace(lo, upper_cap, 200)
    g_vals = cens_est.predict_proba(cand)
    valid = g_vals >= min_censor_surv
    if np.any(valid):
        tau_scaled = float(cand[valid][-1])
    else:
        pos = g_vals > 1e-4
        tau_scaled = float(cand[pos][-1]) if np.any(pos) else upper_cap * 0.95

    for tau_try in (tau_scaled, max_ctx_ev * 0.999, None):
        try:
            uno = float(concordance_index_ipcw(y_ctx, y_qry, r, tau=tau_try)[0])
            if np.isfinite(uno):
                return uno
        except Exception:
            continue
    try:
        return float(concordance_index_censored(eq, tq, r)[0])
    except Exception:
        return 0.5


def build_fixed_validation_h5(
    out_path: Path = DEFAULT_VAL_H5,
    num_tasks: int = 200,
    seed: int = 20261119,
) -> Path:
    """Create the fixed 200-task synthetic survival validation H5 corpus if not present."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    rng = np.random.default_rng(seed)

    arm_map = {arm.name: arm for arm in SURVIVAL_PAPER_CONFIG.arms}
    arm_names = list(PAPER_TRAIN_WEIGHTS.keys())
    weights = np.array([PAPER_TRAIN_WEIGHTS[k] for k in arm_names], dtype=np.float64)
    weights = weights / weights.sum()

    exact_counts = [int(round(num_tasks * w)) for w in weights]
    exact_counts[0] += num_tasks - sum(exact_counts)
    arm_schedule: list[str] = []
    for name, count in zip(arm_names, exact_counts, strict=True):
        arm_schedule.extend([name] * count)
    rng.shuffle(arm_schedule)

    shape = SURVIVAL_PAPER_CONFIG.shape
    gen_dev = "cuda" if torch.cuda.is_available() else "cpu"
    generators: dict[str, BaggedPriorDataset] = {}
    for name in arm_names:
        arm = arm_map[name]
        generators[name] = BaggedPriorDataset(
            batch_size=1,
            min_features=shape.min_features,
            max_features=shape.max_features,
            min_classes=shape.min_classes,
            max_classes=shape.max_classes,
            min_bag_size=6,
            max_bag_size=20,
            min_n_bags=shape.min_n_bags,
            max_n_bags=shape.max_n_bags,
            min_train_size=shape.min_train_size,
            max_train_size=shape.max_train_size,
            device=gen_dev,
            **arm.prior_kwargs,
        )

    with BaggedPriorH5Writer(
        str(out_path),
        batch_size=1,
        max_n_bags=shape.max_n_bags,
        max_bag_size=20,
        max_features=shape.max_features,
        max_classes=20,
        survival_mode=True,
    ) as writer:
        writer.write_metadata(
            {
                "prior_configs_json": [
                    {"name": "val_survival_200tasks", "seed": seed, "num_tasks": num_tasks}
                ],
                "curriculum_schedule": json.dumps([{"fixed_validation_order": True}]),
            }
        )
        for task_idx, arm_name in enumerate(arm_schedule):
            ds = generators[arm_name]
            params = ds.sample_params()
            params.bag_size = int(rng.integers(6, 21))
            params.max_instance_classes = int(rng.integers(2, 21))
            train_ratio = float(rng.uniform(shape.min_train_size, shape.max_train_size))
            params.n_train = max(1, min(int(params.n_bags * train_ratio), params.n_bags - 1))

            X, y, d, n_bags_t, bag_sizes_t, n_train_t = ds.get_batch(batch_size=1, params=params)
            writer.start_batch(task_idx, n_bags=params.n_bags, bag_size=params.bag_size)
            writer.append_batch(X, y, d, n_bags_t, bag_sizes_t, n_train_t)
        writer.finalize()

    logger.info("Built fixed %d-task survival validation set at %s", num_tasks, out_path)
    return out_path


def build_highctx_validation_h5(
    out_path: Path = DEFAULT_HIGHCTX_VAL_H5,
    num_tasks: int = 200,
    min_n_bags: int = 188,
    max_n_bags: int = 250,
    bag_size: int = 20,
    seed: int = 20264200,
) -> Path:
    """Create a fixed synthetic survival validation H5 corpus with 150 to 200 context bags
    (80% context on n_bags in [188, 250], bag_size = 20).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    rng = np.random.default_rng(seed)

    arm_map = {arm.name: arm for arm in SURVIVAL_PAPER_CONFIG.arms}
    arm_names = list(PAPER_TRAIN_WEIGHTS.keys())
    weights = np.array([PAPER_TRAIN_WEIGHTS[k] for k in arm_names], dtype=np.float64)
    weights = weights / weights.sum()

    exact_counts = [int(round(num_tasks * w)) for w in weights]
    exact_counts[0] += num_tasks - sum(exact_counts)
    arm_schedule: list[str] = []
    for name, count in zip(arm_names, exact_counts, strict=True):
        arm_schedule.extend([name] * count)
    rng.shuffle(arm_schedule)

    shape = SURVIVAL_PAPER_CONFIG.shape
    gen_dev = "cuda" if torch.cuda.is_available() else "cpu"
    generators: dict[str, BaggedPriorDataset] = {}
    for name in arm_names:
        arm = arm_map[name]
        generators[name] = BaggedPriorDataset(
            batch_size=1,
            min_features=shape.min_features,
            max_features=shape.max_features,
            min_classes=shape.min_classes,
            max_classes=shape.max_classes,
            min_bag_size=bag_size,
            max_bag_size=bag_size,
            min_n_bags=min_n_bags,
            max_n_bags=max_n_bags,
            min_train_size=0.800001,
            max_train_size=0.800002,
            device=gen_dev,
            **arm.prior_kwargs,
        )

    with BaggedPriorH5Writer(
        str(out_path),
        batch_size=1,
        max_n_bags=max_n_bags,
        max_bag_size=bag_size,
        max_features=shape.max_features,
        max_classes=20,
        survival_mode=True,
    ) as writer:
        writer.write_metadata(
            {
                "prior_configs_json": [
                    {
                        "name": "val_survival_highctx_150_200",
                        "seed": seed,
                        "num_tasks": num_tasks,
                        "min_n_bags": min_n_bags,
                        "max_n_bags": max_n_bags,
                        "bag_size": bag_size,
                    }
                ],
                "curriculum_schedule": json.dumps([{"fixed_validation_order": True}]),
            }
        )
        for task_idx, arm_name in enumerate(arm_schedule):
            ds = generators[arm_name]
            params = ds.sample_params()
            params.n_bags = int(rng.integers(min_n_bags, max_n_bags + 1))
            params.bag_size = bag_size
            params.max_instance_classes = int(rng.integers(2, 21))
            params.n_train = max(150, min(int(params.n_bags * 0.800001), 200))

            X, y, d, n_bags_t, bag_sizes_t, n_train_t = ds.get_batch(batch_size=1, params=params)
            writer.start_batch(task_idx, n_bags=params.n_bags, bag_size=params.bag_size)
            writer.append_batch(X, y, d, n_bags_t, bag_sizes_t, n_train_t)
        writer.finalize()

    logger.info("Built fixed %d-task high-context (150..200) validation set at %s", num_tasks, out_path)
    return out_path


@torch.no_grad()
def evaluate_survival_validation(
    model: SurvivalICMIL,
    val_h5_path: str | Path,
    device: torch.device,
    autocast_enabled: bool = True,
    shuffle_seed: int = 20269999,
) -> dict[str, float]:
    """Evaluate SurvivalICMIL on the 200-task validation set under three conditions:
    normal, context-label shuffle, and query-bag shuffle.
    """
    t0 = time.perf_counter()
    was_training = model.training
    model.eval()

    val_ds = BaggedPriorH5Dataset(str(val_h5_path))
    uno_norm_list: list[float] = []
    uno_ctx_shuf_list: list[float] = []
    uno_qry_shuf_list: list[float] = []
    uno_oracle_list: list[float] = []
    nll_list: list[float] = []
    spearman_list: list[float] = []
    rank_shift_list: list[float] = []

    use_bf16 = autocast_enabled and device.type == "cuda"

    for idx in range(len(val_ds)):
        X, y, _d, _nb, _bs, n_train_bags = val_ds[idx]
        n_train = int(n_train_bags[0].item())
        X_dev = X.to(device, non_blocking=True)
        y_dev = y.to(device, non_blocking=True)

        X_ctx, X_qry = X_dev[:, :n_train], X_dev[:, n_train:]
        t_ctx, e_ctx = y_dev[:, :n_train, 0], y_dev[:, :n_train, 1]
        t_qry, e_qry = y_dev[:, n_train:, 0], y_dev[:, n_train:, 1]

        n_qry = X_qry.shape[1]
        rng_c = np.random.default_rng(shuffle_seed + 2 * idx)
        perm_c = torch.from_numpy(rng_c.permutation(n_train)).long().to(device)
        t_ctx_shuf = t_ctx[:, perm_c]
        e_ctx_shuf = e_ctx[:, perm_c]

        rng_q = np.random.default_rng(shuffle_seed + 2 * idx + 1)
        perm_q = torch.from_numpy(rng_q.permutation(n_qry)).long().to(device)
        X_qry_shuf = X_qry[:, perm_q]

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out_norm = model(X_ctx, t_ctx, e_ctx, X_qry)
            out_ctx_shuf = model(X_ctx, t_ctx_shuf, e_ctx_shuf, X_qry)
            out_qry_shuf = model(X_ctx, t_ctx, e_ctx, X_qry_shuf)
            nll = discrete_time_survival_loss(out_norm["hazard_logits"], out_norm["time_scale"], t_qry, e_qry)

        nll_list.append(float(nll.item()))
        r_norm = out_norm["risk"][0].detach().cpu().numpy()
        r_ctx = out_ctx_shuf["risk"][0].detach().cpu().numpy()
        r_qry = out_qry_shuf["risk"][0].detach().cpu().numpy()

        y_np = y[0].numpy()
        t_ctx_np, e_ctx_np = y_np[:n_train, 0], y_np[:n_train, 1] > 0.5
        t_qry_np, e_qry_np = y_np[n_train:, 0], y_np[n_train:, 1] > 0.5
        eta_qry_np = y_np[n_train:, 2]

        uno_norm_list.append(compute_uno_ipcw_c(t_ctx_np, e_ctx_np, t_qry_np, e_qry_np, r_norm))
        uno_ctx_shuf_list.append(compute_uno_ipcw_c(t_ctx_np, e_ctx_np, t_qry_np, e_qry_np, r_ctx))
        uno_qry_shuf_list.append(compute_uno_ipcw_c(t_ctx_np, e_ctx_np, t_qry_np, e_qry_np, r_qry))
        uno_oracle_list.append(compute_uno_ipcw_c(t_ctx_np, e_ctx_np, t_qry_np, e_qry_np, eta_qry_np))

        if np.std(r_norm) < 1e-12 or np.std(r_ctx) < 1e-12:
            rho = 1.0 if np.allclose(r_norm, r_ctx) else 0.0
        else:
            rho_val = stats.spearmanr(r_norm, r_ctx).statistic
            rho = float(rho_val) if np.isfinite(rho_val) else 0.0
        spearman_list.append(rho)

        ranks_norm = stats.rankdata(r_norm)
        ranks_ctx = stats.rankdata(r_ctx)
        rank_shift_list.append(float(np.mean(np.abs(ranks_norm - ranks_ctx)) / max(1, n_qry)))

    if was_training:
        model.train()

    return {
        "num_val_tasks": float(len(val_ds)),
        "val_nll": float(np.mean(nll_list)),
        "uno_c_normal": float(np.mean(uno_norm_list)),
        "uno_c_ctx_label_shuffle": float(np.mean(uno_ctx_shuf_list)),
        "uno_c_qry_bag_shuffle": float(np.mean(uno_qry_shuf_list)),
        "uno_c_oracle": float(np.mean(uno_oracle_list)),
        "spearman_normal_vs_ctx_shuffle": float(np.mean(spearman_list)),
        "mean_abs_rank_shift_frac": float(np.mean(rank_shift_list)),
        "eval_elapsed_s": float(time.perf_counter() - t0),
    }


def _append_val_csv(csv_path: Path, step: int, metrics: dict[str, float]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "step",
        "val_nll",
        "uno_c_normal",
        "uno_c_ctx_label_shuffle",
        "uno_c_qry_bag_shuffle",
        "uno_c_oracle",
        "spearman_normal_vs_ctx_shuffle",
        "mean_abs_rank_shift_frac",
        "eval_elapsed_s",
    ]
    if "highctx_val_nll" in metrics:
        fieldnames.extend(
            [
                "highctx_val_nll",
                "highctx_uno_c_normal",
                "highctx_uno_c_ctx_label_shuffle",
                "highctx_uno_c_qry_bag_shuffle",
                "highctx_uno_c_oracle",
                "highctx_spearman_normal_vs_ctx_shuffle",
                "highctx_mean_abs_rank_shift_frac",
                "highctx_eval_elapsed_s",
            ]
        )
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        row = {"step": step}
        for k in fieldnames[1:]:
            row[k] = round(float(metrics[k]), 6)
        writer.writerow(row)


def save_survival_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Any,
    step: int,
    arch: dict[str, Any],
    train_args: dict[str, Any],
    *,
    epoch: int = 0,
    prior_epoch_counters: list[int] | None = None,
    cumulative_train_wall_s: float = 0.0,
) -> None:
    model.eval()
    optimizer.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "step": step,
            "epoch": epoch,
            "prior_epoch_counters": list(prior_epoch_counters) if prior_epoch_counters is not None else None,
            "cumulative_train_wall_s": float(cumulative_train_wall_s),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "arch": dict(arch),
            "train_args": {k: v for k, v in train_args.items() if k not in _PATH_ARGS},
        },
        tmp_path,
    )
    tmp_path.replace(path)


def _parse_weights(raw: str | None) -> dict[str, float] | None:
    if not raw:
        return None
    out: dict[str, float] = {}
    for part in raw.split(","):
        if "=" not in part:
            raise SystemExit(f"--prior-weights entries must look like name=weight; got {part!r}")
        name, _, weight = part.partition("=")
        out[name.strip()] = float(weight)
    return out


def train_survival(args: argparse.Namespace) -> dict[str, Any]:
    """Run Survival-ICMIL training and periodic 500-step shuffle validation."""
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and args.vram_fraction > 0.0:
        torch.cuda.set_per_process_memory_fraction(min(float(args.vram_fraction), 0.95), device.index or 0)
    seed_everything(args.seed)

    val_h5 = Path(args.val_h5)
    if not val_h5.is_file():
        build_fixed_validation_h5(val_h5, num_tasks=200, seed=20261119)

    weights = _parse_weights(args.prior_weights)
    dataset = MultiPriorH5Dataset(prior_dir=args.data_dir, weights=weights)
    if dataset.batch_size != args.effective_batch_size:
        raise ValueError(
            f"Prior H5 batch_size={dataset.batch_size} does not match --effective-batch-size={args.effective_batch_size}"
        )
    logger.info("Loaded survival priors: %s", dataset)

    arch = {k: getattr(args, k) for k in SURVIVAL_ICMIL_ARCH}
    model = build_survival_icmil(arch).to(device)

    load_report: dict[str, Any] | None = None
    if not args.from_scratch and not args.resume:
        load_report = load_pretrained_icmil_into_survival(
            model,
            seed=args.pretrained_seed,
            source=args.ckpt_source,
            device=device,
        )
        logger.info(
            "Loaded %d/%d pretrained ICMIL tensors from %s (skipped label_input=%s, head=%s)",
            load_report["loaded_backbone_count"],
            load_report["total_ckpt_tensors"],
            load_report["seed"],
            load_report["skipped_label_input_keys"],
            load_report["skipped_head_keys"],
        )

    new_params: list[nn.Parameter] = []
    backbone_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("target_encoder.") or name.startswith("survival_head."):
            new_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = schedulefree.AdamWScheduleFree(
        [
            {"params": new_params, "lr": args.head_lr},
            {"params": backbone_params, "lr": args.backbone_lr},
        ],
        lr=args.head_lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        eps=args.adam_eps,
    )

    global_step = 0
    epoch = 0
    cumulative_train_wall_s = 0.0
    initial_resumed_step = 0
    extra_val_h5 = Path(args.extra_val_h5) if getattr(args, "extra_val_h5", "") else None

    if args.resume:
        resume_path = Path(args.resume)
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        model.eval()
        optimizer.eval()
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        global_step = int(ckpt["step"])
        initial_resumed_step = global_step
        epoch = int(ckpt.get("epoch", 0))
        saved_counters = ckpt.get("prior_epoch_counters")
        if getattr(args, "reset_prior_counters_at_step", -1) == global_step:
            dataset._prior_epoch_counters = [0] * len(dataset.datasets)
            logger.info("Reset prior_epoch_counters to zeros at step %d for fresh corpus.", global_step)
        elif saved_counters is not None and len(saved_counters) == len(dataset._prior_epoch_counters):
            dataset._prior_epoch_counters = [int(c) for c in saved_counters]
        cumulative_train_wall_s = float(ckpt.get("cumulative_train_wall_s", 0.0))
        seed_everything(args.seed + global_step)
        logger.info("Resumed from %s at step %d (epoch %d)", resume_path, global_step, epoch)

    val_csv = Path(args.val_log_csv) if args.val_log_csv else None
    val_history: list[dict[str, Any]] = []
    if val_csv is not None:
        if global_step == 0 and val_csv.exists():
            val_csv.unlink()
        elif global_step > 0 and val_csv.exists():
            with val_csv.open("r", newline="", encoding="utf-8") as fh:
                kept_rows = [r for r in csv.DictReader(fh) if int(r["step"]) <= global_step]
            val_csv.unlink()
            for r in kept_rows:
                st_i = int(r["step"])
                m_i = {k: float(v) for k, v in r.items() if k != "step"}
                _append_val_csv(val_csv, st_i, m_i)
                val_history.append({"step": st_i, **m_i})

    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else None

    def _save_periodic_ckpt(curr_step: int) -> None:
        if ckpt_dir is None:
            return
        step_ckpt = ckpt_dir / f"checkpoint_step_{curr_step:07d}.pt"
        latest_ckpt = ckpt_dir / "latest.pt"
        save_survival_checkpoint(
            step_ckpt,
            model,
            optimizer,
            curr_step,
            arch,
            vars(args),
            epoch=epoch,
            prior_epoch_counters=dataset._prior_epoch_counters,
            cumulative_train_wall_s=cumulative_train_wall_s,
        )
        save_survival_checkpoint(
            latest_ckpt,
            model,
            optimizer,
            curr_step,
            arch,
            vars(args),
            epoch=epoch,
            prior_epoch_counters=dataset._prior_epoch_counters,
            cumulative_train_wall_s=cumulative_train_wall_s,
        )
        logger.info("Saved checkpoint %s", step_ckpt)

    def _run_val(curr_step: int, enforce_gate: bool = False) -> dict[str, float]:
        model.eval()
        optimizer.eval()
        metrics = evaluate_survival_validation(
            model=model,
            val_h5_path=val_h5,
            device=device,
            autocast_enabled=not args.no_autocast,
        )
        logger.info(
            "[val step %d] nll=%.4f | Uno C normal=%.4f | ctx_label_shuffle=%.4f | qry_bag_shuffle=%.4f "
            "| spearman(norm,ctx_shuf)=%.4f (%.1fs)",
            curr_step,
            metrics["val_nll"],
            metrics["uno_c_normal"],
            metrics["uno_c_ctx_label_shuffle"],
            metrics["uno_c_qry_bag_shuffle"],
            metrics["spearman_normal_vs_ctx_shuffle"],
            metrics["eval_elapsed_s"],
        )
        if extra_val_h5 is not None and extra_val_h5.is_file():
            hc_m = evaluate_survival_validation(
                model=model,
                val_h5_path=extra_val_h5,
                device=device,
                autocast_enabled=not args.no_autocast,
                shuffle_seed=20279999,
            )
            metrics.update(
                {
                    "highctx_val_nll": hc_m["val_nll"],
                    "highctx_uno_c_normal": hc_m["uno_c_normal"],
                    "highctx_uno_c_ctx_label_shuffle": hc_m["uno_c_ctx_label_shuffle"],
                    "highctx_uno_c_qry_bag_shuffle": hc_m["uno_c_qry_bag_shuffle"],
                    "highctx_uno_c_oracle": hc_m["uno_c_oracle"],
                    "highctx_spearman_normal_vs_ctx_shuffle": hc_m["spearman_normal_vs_ctx_shuffle"],
                    "highctx_mean_abs_rank_shift_frac": hc_m["mean_abs_rank_shift_frac"],
                    "highctx_eval_elapsed_s": hc_m["eval_elapsed_s"],
                }
            )
            logger.info(
                "[highctx 150-200 val step %d] nll=%.4f | Uno C normal=%.4f | ctx_label_shuffle=%.4f "
                "| qry_bag_shuffle=%.4f | spearman(norm,ctx_shuf)=%.4f (%.1fs)",
                curr_step,
                hc_m["val_nll"],
                hc_m["uno_c_normal"],
                hc_m["uno_c_ctx_label_shuffle"],
                hc_m["uno_c_qry_bag_shuffle"],
                hc_m["spearman_normal_vs_ctx_shuffle"],
                hc_m["eval_elapsed_s"],
            )

        if val_csv is not None:
            _append_val_csv(val_csv, curr_step, metrics)
        val_history.append({"step": curr_step, **metrics})

        min_drop = float(getattr(args, "ctx_shuffle_gate_min_drop", 0.0))
        if enforce_gate and min_drop > 0.0:
            drop_std = float(metrics["uno_c_normal"] - metrics["uno_c_ctx_label_shuffle"])
            if drop_std < min_drop:
                raise RuntimeError(
                    f"Context-shuffle gate FAILED at step {curr_step}: "
                    f"uno_c_normal ({metrics['uno_c_normal']:.4f}) - "
                    f"uno_c_ctx_label_shuffle ({metrics['uno_c_ctx_label_shuffle']:.4f}) = {drop_std:.4f} < {min_drop}"
                )
            if "highctx_uno_c_normal" in metrics:
                drop_hc = float(metrics["highctx_uno_c_normal"] - metrics["highctx_uno_c_ctx_label_shuffle"])
                if drop_hc < min_drop:
                    raise RuntimeError(
                        f"High-context (150-200) shuffle gate FAILED at step {curr_step}: "
                        f"uno_c_normal ({metrics['highctx_uno_c_normal']:.4f}) - "
                        f"uno_c_ctx_label_shuffle ({metrics['highctx_uno_c_ctx_label_shuffle']:.4f}) = {drop_hc:.4f} < {min_drop}"
                    )
        return metrics

    if args.eval_step_zero and global_step == 0:
        _run_val(0, enforce_gate=False)
    elif getattr(args, "eval_on_resume", False) and global_step > 0:
        if not any(int(r["step"]) == global_step for r in val_history):
            _run_val(global_step, enforce_gate=False)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    step_losses: list[float] = []
    step_wall_times_s: list[float] = []
    use_bf16 = (not args.no_autocast) and device.type == "cuda"

    model.train()
    optimizer.train()

    while global_step < args.max_steps:
        steps_this_epoch = min(args.steps_per_epoch, args.max_steps - global_step)
        loader = dataset.get_loader_for_epoch(
            epoch=epoch,
            steps_per_epoch=steps_this_epoch,
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
            pin_memory=device.type == "cuda",
        )
        epoch += 1

        for X, y, _d, _n_bags, _bag_sizes, n_train_bags in loader:
            if global_step >= args.max_steps:
                break

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_step0 = time.perf_counter()

            model.train()
            optimizer.train()

            X = X.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            n_train = int(n_train_bags[0].item())

            if not args.no_bag_instance_perm:
                bsz, nb_tot, n_inst, n_feat = X.shape
                perm_inst = torch.rand(bsz, nb_tot, n_inst, device=device).argsort(dim=-1)
                X = X.gather(2, perm_inst.unsqueeze(-1).expand(bsz, nb_tot, n_inst, n_feat))
                perm_ctx = torch.rand(bsz, n_train, device=device).argsort(dim=-1)
                X_ctx_p = X[:, :n_train].gather(1, perm_ctx[:, :, None, None].expand(bsz, n_train, n_inst, n_feat))
                y_ctx_p = y[:, :n_train].gather(1, perm_ctx[:, :, None].expand(bsz, n_train, y.shape[-1]))
                X_train, X_test = X_ctx_p, X[:, n_train:]
                t_train, e_train = y_ctx_p[:, :, 0], y_ctx_p[:, :, 1]
            else:
                X_train, X_test = X[:, :n_train], X[:, n_train:]
                t_train, e_train = y[:, :n_train, 0], y[:, :n_train, 1]
            t_test, e_test = y[:, n_train:, 0], y[:, n_train:, 1]

            batch = X.shape[0]
            micro = args.micro_batch_size or batch
            if batch % micro != 0:
                raise ValueError(f"--micro-batch-size {micro} must divide effective batch size {batch}")
            num_micros = batch // micro

            optimizer.zero_grad(set_to_none=True)
            step_loss_val = 0.0

            for start in range(0, batch, micro):
                end = start + micro
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(
                        X_train[start:end],
                        t_train[start:end],
                        e_train[start:end],
                        X_test[start:end],
                    )
                    loss = (
                        discrete_time_survival_loss(
                            out["hazard_logits"],
                            out["time_scale"],
                            t_test[start:end],
                            e_test[start:end],
                        )
                        / num_micros
                    )
                loss.backward()
                step_loss_val += float(loss.detach().item())

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            if torch.isfinite(grad_norm):
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_step = time.perf_counter() - t_step0

            global_step += 1
            cumulative_train_wall_s += dt_step
            step_losses.append(step_loss_val)
            step_wall_times_s.append(dt_step)

            if global_step % args.log_every == 0 or global_step == 1 or global_step == args.max_steps:
                logger.info(
                    "step %d/%d  loss=%.4f  step_time=%.3fs",
                    global_step,
                    args.max_steps,
                    step_loss_val,
                    dt_step,
                )

            if args.save_every > 0 and global_step % args.save_every == 0:
                _save_periodic_ckpt(global_step)

            if args.eval_every > 0 and global_step % args.eval_every == 0:
                _run_val(global_step, enforce_gate=(global_step > initial_resumed_step))

    if args.eval_final and (not val_history or val_history[-1]["step"] != global_step):
        _run_val(global_step, enforce_gate=(global_step > initial_resumed_step))

    peak_alloc_bytes = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    peak_reserved_bytes = int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0

    if args.out:
        save_survival_checkpoint(
            Path(args.out),
            model,
            optimizer,
            global_step,
            arch,
            vars(args),
            epoch=epoch,
            prior_epoch_counters=dataset._prior_epoch_counters,
            cumulative_train_wall_s=cumulative_train_wall_s,
        )
        logger.info("Saved checkpoint to %s", args.out)

    steady_times = step_wall_times_s[min(5, len(step_wall_times_s) - 1) :] if step_wall_times_s else []
    mean_step_s = float(np.mean(steady_times)) if steady_times else 0.0

    return {
        "steps_completed": global_step,
        "cumulative_train_wall_s": cumulative_train_wall_s,
        "effective_batch_size": args.effective_batch_size,
        "micro_batch_size": args.micro_batch_size,
        "num_grad_accum_micros": args.effective_batch_size // (args.micro_batch_size or args.effective_batch_size),
        "initial_step_loss": float(step_losses[0]) if step_losses else float("nan"),
        "final_step_loss": float(step_losses[-1]) if step_losses else float("nan"),
        "mean_last20_loss": float(np.mean(step_losses[-20:])) if step_losses else float("nan"),
        "mean_step_time_s": mean_step_s,
        "median_step_time_s": float(np.median(steady_times)) if steady_times else 0.0,
        "time_per_1000_steps_s": mean_step_s * 1000.0,
        "time_per_1000_steps_min": (mean_step_s * 1000.0) / 60.0,
        "peak_gpu_allocated_mb": peak_alloc_bytes / (1024.0**2),
        "peak_gpu_reserved_mb": peak_reserved_bytes / (1024.0**2),
        "peak_gpu_allocated_gb": peak_alloc_bytes / (1024.0**3),
        "peak_gpu_reserved_gb": peak_reserved_bytes / (1024.0**3),
        "pretrained_load_report": load_report,
        "val_history": val_history,
    }


def build_parser() -> argparse.ArgumentParser:
    default_weights = ",".join(f"{k}={v}" for k, v in PAPER_TRAIN_WEIGHTS.items())
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    p.add_argument("--data-dir", required=True, help="Directory of per-arm survival prior .h5 files")
    p.add_argument("--prior-weights", default=default_weights, help="Mixing weights, name=w,name=w")
    p.add_argument("--val-h5", default=str(DEFAULT_VAL_H5), help="Fixed 200-task synthetic validation .h5")
    p.add_argument("--extra-val-h5", default="", help="Optional high-context (150..200) synthetic validation .h5")
    p.add_argument("--val-log-csv", default="", help="Optional CSV path logging validation metrics")
    p.add_argument("--out", default="checkpoints/icmil-surv.pt", help="Where to write the final checkpoint")
    p.add_argument("--ckpt-dir", default="", help="Optional directory to save periodic checkpoint_step_XXXXXXX.pt")
    p.add_argument("--save-every", type=int, default=500, help="Save periodic checkpoint every N steps when --ckpt-dir is set")
    p.add_argument("--resume", default="", help="Resume training from a saved checkpoint")
    p.add_argument(
        "--reset-prior-counters-at-step",
        type=int,
        default=-1,
        help="Reset MultiPriorH5Dataset epoch counters to 0 when resuming directly at this step",
    )
    p.add_argument("--pretrained-seed", default="c5trd795", help="Released 25-feature ICMIL seed for backbone init")
    p.add_argument("--ckpt-source", default=None, help="Optional directory containing released ICMIL checkpoints")
    p.add_argument("--from-scratch", action="store_true", help="Skip loading pretrained ICMIL backbone weights")
    p.add_argument("--no-bag-instance-perm", action="store_true", help="Disable per-step context-bag and instance permutations")

    opt = p.add_argument_group("optimization")
    opt.add_argument("--max-steps", type=int, default=40000, help="Total optimizer steps")
    opt.add_argument("--steps-per-epoch", type=int, default=5, help="Batches drawn per weighted prior selection")
    opt.add_argument("--effective-batch-size", type=int, default=128)
    opt.add_argument("--micro-batch-size", type=int, default=8, help="Gradient-accumulation micro-batch size")
    opt.add_argument("--head-lr", type=float, default=1e-3, help="LR for survival target_encoder and survival_head")
    opt.add_argument("--backbone-lr", type=float, default=2e-4, help="LR for pretrained ICMIL backbone")
    opt.add_argument("--weight-decay", type=float, default=0.0)
    opt.add_argument("--adam-eps", type=float, default=1e-6)
    opt.add_argument("--warmup-steps", type=int, default=500)
    opt.add_argument("--max-grad-norm", type=float, default=1.0)
    opt.add_argument("--seed", type=int, default=0)

    run = p.add_argument_group("runtime & validation")
    run.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    run.add_argument(
        "--vram-fraction",
        type=float,
        default=0.82,
        help="Cap PyTorch CUDA allocator below physical VRAM to prevent Windows WDDM host-RAM paging",
    )
    run.add_argument("--no-autocast", action="store_true", help="Disable bf16 autocast")
    run.add_argument("--num-workers", type=int, default=0)
    run.add_argument("--prefetch-factor", type=int, default=2)
    run.add_argument("--log-every", type=int, default=25)
    run.add_argument(
        "--eval-every",
        type=int,
        default=500,
        help="Validate on the 200-task synthetic set (normal, ctx_label_shuffle, qry_bag_shuffle) every N steps",
    )
    run.add_argument("--eval-step-zero", action="store_true", help="Also run validation before step 1")
    run.add_argument("--eval-on-resume", action="store_true", help="Also run validation at resumed step if unlogged")
    run.add_argument("--eval-final", action="store_true", help="Also run validation at max_steps")
    run.add_argument(
        "--ctx-shuffle-gate-min-drop",
        type=float,
        default=0.0,
        help="Minimum Uno C drop (normal - ctx_label_shuffle) required at validation checkpoints",
    )

    arch = p.add_argument_group("architecture (defaults match released 25-feature ICMIL)")
    for key, value in SURVIVAL_ICMIL_ARCH.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                arch.add_argument(f"--no-{key.replace('_', '-')}", dest=key, action="store_false", default=True)
            else:
                arch.add_argument(flag, dest=key, action="store_true", default=False)
        else:
            arch.add_argument(flag, dest=key, type=int, default=value)
    return p


def main() -> None:
    train_survival(build_parser().parse_args())


if __name__ == "__main__":
    main()
