"""Machine Translation evaluation metrics & paired significance tests (SacreBLEU, chrF2++, Perplexity)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import sacrebleu
from sacrebleu.metrics import BLEU, CHRF
from sacrebleu.significance import PairedTest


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


def compute_paired_significance(
    hyps_a: Sequence[str],
    hyps_b: Sequence[str],
    references: Sequence[str],
    *,
    n_bootstrap: int = 1000,
    n_ar: int = 10000,
    seed: int = 12345,
) -> dict[str, dict[str, Any]]:
    """Compute paired bootstrap (`Koehn 2004`) and approximate randomization (`Riezler & Maxwell 2005`) tests.

    Compares candidate `hyps_b` against baseline `hyps_a` on `references` for both SacreBLEU and
    chrF2++, returning corpus scores, delta (`B - A`), 95% paired-delta bootstrap confidence
    intervals (`delta_ci95_low`, `delta_ci95_high`), bootstrap `p_bs`, and approximate-randomization
    `p_ar`.
    """
    a_list = list(hyps_a)
    b_list = list(hyps_b)
    r_list = list(references)
    if not a_list or not b_list or not r_list or len(a_list) != len(b_list) or len(a_list) != len(r_list):
        return {}

    refs_nested = [r_list]
    metrics_map = {"bleu": BLEU(), "chrf2pp": CHRF(word_order=2)}
    named = [("A", a_list), ("B", b_list)]

    pt_bs = PairedTest(
        named_systems=named,
        metrics=metrics_map,
        references=refs_nested,
        test_type="bs",
        n_samples=max(100, n_bootstrap),
    )
    _, res_bs = pt_bs()

    res_ar: dict[str, Any] = {}
    if n_ar > 0:
        pt_ar = PairedTest(
            named_systems=named,
            metrics=metrics_map,
            references=refs_nested,
            test_type="ar",
            n_samples=max(100, n_ar),
            n_ar_confidence=-1,
        )
        _, res_ar = pt_ar()

    # Also compute direct 95% bootstrap percentile CI on the paired difference (score_B - score_A)
    rng = np.random.default_rng(seed)
    n_sent = len(r_list)
    n_rep = max(100, n_bootstrap)
    idx_mat = rng.integers(0, n_sent, size=(n_rep, n_sent))

    out: dict[str, dict[str, Any]] = {}
    for mkey, metric_obj in metrics_map.items():
        stats_a = np.asarray(metric_obj._extract_corpus_statistics(a_list, refs_nested))
        stats_b = np.asarray(metric_obj._extract_corpus_statistics(b_list, refs_nested))
        score_a = float(metric_obj._aggregate_and_compute(stats_a.tolist()).score)
        score_b = float(metric_obj._aggregate_and_compute(stats_b.tolist()).score)

        deltas = np.empty(n_rep, dtype=np.float64)
        for rep_i in range(n_rep):
            sample_idx = idx_mat[rep_i]
            sa = float(metric_obj._aggregate_and_compute(stats_a[sample_idx].tolist()).score)
            sb = float(metric_obj._aggregate_and_compute(stats_b[sample_idx].tolist()).score)
            deltas[rep_i] = sb - sa

        ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
        sacre_name = "BLEU" if mkey == "bleu" else next(
            (k for k in res_bs if k != "System" and k != "BLEU"),
            "chrF2++",
        )
        bs_pair = res_bs.get(sacre_name, [])
        ar_pair = res_ar.get(sacre_name, [])
        p_bs = float(bs_pair[1].p_value) if len(bs_pair) > 1 and bs_pair[1].p_value is not None else None
        p_ar = float(ar_pair[1].p_value) if len(ar_pair) > 1 and ar_pair[1].p_value is not None else None
        ci_a = float(bs_pair[0].ci) if len(bs_pair) > 0 and bs_pair[0].ci is not None else None
        ci_b = float(bs_pair[1].ci) if len(bs_pair) > 1 and bs_pair[1].ci is not None else None

        out[mkey] = {
            "score_a": round(score_a, 2),
            "score_b": round(score_b, 2),
            "delta": round(score_b - score_a, 2),
            "ci95_a": round(ci_a, 2) if ci_a is not None else None,
            "ci95_b": round(ci_b, 2) if ci_b is not None else None,
            "delta_ci95_low": round(float(ci_low), 2),
            "delta_ci95_high": round(float(ci_high), 2),
            "p_bootstrap": round(p_bs, 4) if p_bs is not None else None,
            "p_approx_rand": round(p_ar, 4) if p_ar is not None else None,
            "n_bootstrap": n_rep,
            "n_approx_rand": max(100, n_ar) if n_ar > 0 else 0,
        }
    return out


def loss_to_perplexity(nll_loss: float) -> float:
    """Convert natural-log cross-entropy loss (without label smoothing) to perplexity."""
    return math.exp(min(20.0, max(0.0, nll_loss)))
