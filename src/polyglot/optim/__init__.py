"""Optimizers and learning-rate schedules package."""

from polyglot.optim.muon import (
    HybridMuonAdamW,
    Muon,
    ParameterRouting,
    compute_muon_lr_scale,
    partition_parameters,
    zeropower_via_newtonschulz5,
)
from polyglot.optim.scheduler import LRSchedule

__all__ = [
    "HybridMuonAdamW",
    "LRSchedule",
    "Muon",
    "ParameterRouting",
    "compute_muon_lr_scale",
    "partition_parameters",
    "zeropower_via_newtonschulz5",
]
