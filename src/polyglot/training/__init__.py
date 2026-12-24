"""Training loop and evaluation metrics package."""

from polyglot.training.metrics import (
    compute_corpus_metrics,
    compute_paired_significance,
    loss_to_perplexity,
)
from polyglot.training.trainer import Trainer

__all__ = [
    "Trainer",
    "compute_corpus_metrics",
    "compute_paired_significance",
    "loss_to_perplexity",
]
