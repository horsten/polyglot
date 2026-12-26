"""Unified Decoder-Only Causal LLM package for Polyglot."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from polyglot.llm.checkpoint import (
        load_llm_checkpoint,
        save_llm_checkpoint,
        unwrap_causal_model,
    )
    from polyglot.llm.config import (
        LLMDataConfig,
        LLMModelConfig,
        LLMTrainingConfig,
        PolyglotLLMConfig,
        default_llm_canaries,
        load_llm_config,
        resolve_llm_canaries,
    )
    from polyglot.llm.data import (
        BOSBestFitStream,
        CLIMBMIX_BASE_URL,
        CLIMBMIX_VAL_SHARD_INDEX,
        build_fixed_eval_batches,
        discover_climbmix_shards,
        download_climbmix_shards,
    )
    from polyglot.llm.epistemic import EpistemicScoreboard
    from polyglot.llm.eval import (
        CoreEvalResult,
        LossBPBResult,
        evaluate_canary_completions,
        evaluate_core_benchmark,
        evaluate_nll_and_bpb,
    )
    from polyglot.llm.reporting import (
        build_llm_comparison_bundle,
        generate_llm_reports,
        render_llm_html_report,
        render_llm_markdown_report,
    )
    from polyglot.llm.tokenizer import LLMTokenizer, SPECIAL_TOKENS
    from polyglot.llm.trainer import LLMTrainer

_LAZY_SUBMODULES: dict[str, str] = {
    "load_llm_checkpoint": "polyglot.llm.checkpoint",
    "save_llm_checkpoint": "polyglot.llm.checkpoint",
    "unwrap_causal_model": "polyglot.llm.checkpoint",
    "LLMDataConfig": "polyglot.llm.config",
    "LLMModelConfig": "polyglot.llm.config",
    "LLMTrainingConfig": "polyglot.llm.config",
    "PolyglotLLMConfig": "polyglot.llm.config",
    "default_llm_canaries": "polyglot.llm.config",
    "load_llm_config": "polyglot.llm.config",
    "resolve_llm_canaries": "polyglot.llm.config",
    "BOSBestFitStream": "polyglot.llm.data",
    "CLIMBMIX_BASE_URL": "polyglot.llm.data",
    "CLIMBMIX_VAL_SHARD_INDEX": "polyglot.llm.data",
    "build_fixed_eval_batches": "polyglot.llm.data",
    "discover_climbmix_shards": "polyglot.llm.data",
    "download_climbmix_shards": "polyglot.llm.data",
    "EpistemicScoreboard": "polyglot.llm.epistemic",
    "CoreEvalResult": "polyglot.llm.eval",
    "LossBPBResult": "polyglot.llm.eval",
    "evaluate_canary_completions": "polyglot.llm.eval",
    "evaluate_core_benchmark": "polyglot.llm.eval",
    "evaluate_nll_and_bpb": "polyglot.llm.eval",
    "build_llm_comparison_bundle": "polyglot.llm.reporting",
    "generate_llm_reports": "polyglot.llm.reporting",
    "render_llm_html_report": "polyglot.llm.reporting",
    "render_llm_markdown_report": "polyglot.llm.reporting",
    "LLMTokenizer": "polyglot.llm.tokenizer",
    "SPECIAL_TOKENS": "polyglot.llm.tokenizer",
    "LLMTrainer": "polyglot.llm.trainer",
}

__all__ = sorted(_LAZY_SUBMODULES.keys())


def __getattr__(name: str) -> Any:
    mod_name = _LAZY_SUBMODULES.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_name)
    val = getattr(mod, name)
    globals()[name] = val
    return val
