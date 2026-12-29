"""Optimizers and learning-rate schedules package."""

from polyglot.optim.muon import (
    POLAR_EXPRESS_32,
    HybridMuonAdamW,
    Muon,
    ParameterRouting,
    apply_subspace_torch_batched,
    compute_muon_lr_scale,
    compute_polar_express_schedule,
    get_polar_express_schedule,
    partition_parameters,
    zeropower_via_newtonschulz5,
    zeropower_via_polar_express,
)
from polyglot.optim.scheduler import LRSchedule

__all__ = [
    "HybridMuonAdamW",
    "LRSchedule",
    "Muon",
    "POLAR_EXPRESS_32",
    "ParameterRouting",
    "apply_subspace_torch_batched",
    "compute_muon_lr_scale",
    "compute_polar_express_schedule",
    "get_polar_express_schedule",
    "partition_parameters",
    "zeropower_via_newtonschulz5",
    "zeropower_via_polar_express",
]
