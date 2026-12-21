"""Data loading, cleaning, CSR caching, and dynamic length-bucketed batching package."""

from polyglot.data.collator import (
    BidirectionalSeq2SeqDataset,
    LengthBucketBatchSampler,
    PreBatchedSeq2SeqDataset,
    Seq2SeqBatch,
    Seq2SeqCollator,
)
from polyglot.data.coverage import (
    DEFAULT_DIAGNOSTIC_TERMS,
    CorpusCoverageIndex,
    TermCoverageResult,
    classify_frequency_regime,
    extract_sentence_probe_terms,
)
from polyglot.data.datasets import (
    DATASET_PRESETS,
    ParallelPair,
    PreparedDataArtifacts,
    TokenizedCorpus,
    clean_parallel_pairs,
    load_clean_splits,
    load_jsonl_pairs,
    prepare_data,
)

__all__ = [
    "BidirectionalSeq2SeqDataset",
    "CorpusCoverageIndex",
    "DATASET_PRESETS",
    "DEFAULT_DIAGNOSTIC_TERMS",
    "LengthBucketBatchSampler",
    "ParallelPair",
    "PreBatchedSeq2SeqDataset",
    "PreparedDataArtifacts",
    "Seq2SeqBatch",
    "Seq2SeqCollator",
    "TermCoverageResult",
    "TokenizedCorpus",
    "classify_frequency_regime",
    "clean_parallel_pairs",
    "extract_sentence_probe_terms",
    "load_clean_splits",
    "load_jsonl_pairs",
    "prepare_data",
]
