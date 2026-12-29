"""Training loop and evaluation metrics package."""

from polyglot.training.focus_sampling import (
    FocusSamplingStats,
    compute_focus_blend_rho,
    compute_knife_edge_focus_weights,
    forward_split_readout_loss,
)
from polyglot.training.metrics import (
    compute_corpus_metrics,
    compute_paired_significance,
    loss_to_perplexity,
)
from polyglot.training.trainer import Trainer

__all__ = [
    "FocusSamplingStats",
    "Trainer",
    "compute_corpus_metrics",
    "compute_focus_blend_rho",
    "compute_knife_edge_focus_weights",
    "compute_paired_significance",
    "forward_split_readout_loss",
    "loss_to_perplexity",
]
