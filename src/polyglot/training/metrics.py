"""Machine Translation evaluation metrics (SacreBLEU, chrF2++, Perplexity)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import sacrebleu


def compute_corpus_metrics(
    hypotheses: Sequence[str],
    references: Sequence[str],
) -> dict[str, float]:
    """Compute standardized corpus-level SacreBLEU and chrF2++ scores (`0..100` scale).

    `chrF2++` (character 6-grams + word bigrams) is particularly informative for Danish
    because Danish forms single-word compounds (e.g. *sundhedsvæsenet*, *blåbærgrød*)
    where word-level BLEU alone can under-credit near-exact morphological matches.
    """
    if not hypotheses or not references:
        return {"bleu": 0.0, "chrf2pp": 0.0}

    hyps = list(hypotheses)
    refs = [list(references)]
    bleu = sacrebleu.corpus_bleu(hyps, refs)
    chrf = sacrebleu.corpus_chrf(hyps, refs, word_order=2)
    return {
        "bleu": round(float(bleu.score), 2),
        "chrf2pp": round(float(chrf.score), 2),
    }


def loss_to_perplexity(nll_loss: float) -> float:
    """Convert natural-log cross-entropy loss (without label smoothing) to perplexity."""
    return math.exp(min(20.0, max(0.0, nll_loss)))
