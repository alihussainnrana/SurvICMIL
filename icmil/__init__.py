"""ICMIL: In-Context Multiple-Instance Learning.

Public entry points for loading the trained ICMIL model and reproducing the
benchmark table. See ``icmil.reproduce`` for the single-command CLI.
"""

from icmil.artifacts import SEEDS, resolve_checkpoint, resolve_dataset
from icmil.model import ICMIL_ARCH, ICMILInference, build_icmil, load_icmil
from icmil.survival_model import (
    SURVIVAL_ICMIL_ARCH,
    DiscreteTimeSurvivalHead,
    SurvivalBagTargetEmbedder,
    SurvivalICMIL,
    build_survival_icmil,
    compute_context_time_scale,
    discrete_time_survival_loss,
    load_pretrained_icmil_into_survival,
)

__all__ = [
    "ICMIL_ARCH",
    "SURVIVAL_ICMIL_ARCH",
    "SEEDS",
    "ICMILInference",
    "SurvivalBagTargetEmbedder",
    "DiscreteTimeSurvivalHead",
    "SurvivalICMIL",
    "build_icmil",
    "build_survival_icmil",
    "compute_context_time_scale",
    "discrete_time_survival_loss",
    "load_icmil",
    "load_pretrained_icmil_into_survival",
    "resolve_checkpoint",
    "resolve_dataset",
]
