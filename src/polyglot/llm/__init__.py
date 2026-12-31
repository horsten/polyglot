"""Unified Decoder-Only Causal LLM package for Polyglot."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from polyglot.llm.chat import (
        CHATCORE_ALL_TASKS,
        CHATCORE_BASELINES,
        CHATCORE_CATEGORICAL_TASKS,
        ChatCoreEvalResult,
        LLMChatEngine,
        evaluate_chatcore,
        format_model_arch_summary,
        run_categorical_eval,
        run_generative_eval,
        use_calculator,
    )
    from polyglot.llm.chat_train import (
        ChatOnlineTrainer,
        compute_carnot_multipliers,
    )
    from polyglot.llm.chat_web import (
        CHAT_WEB_HTML,
        ChatHTTPServer,
        create_chat_http_server,
        serve_chat_web,
    )
    from polyglot.llm.checkpoint import (
        load_llm_checkpoint,
        save_llm_checkpoint,
        unwrap_causal_model,
    )
    from polyglot.llm.config import (
        LLMDataConfig,
        LLMModelConfig,
        LLMPretrainDataConfig,
        LLMPretrainTrainingConfig,
        LLMSFTDataPhaseConfig,
        LLMSFTTrainingPhaseConfig,
        LLMTrainingConfig,
        PolyglotLLMConfig,
        default_llm_canaries,
        default_sft_sample_prompts,
        load_llm_config,
        resolve_llm_canaries,
        resolve_sft_output_dir,
    )
    from polyglot.llm.data import (
        BOSBestFitStream,
        BaseBestFitTokenStream,
        CLIMBMIX_BASE_URL,
        CLIMBMIX_VAL_SHARD_INDEX,
        build_fixed_eval_batches,
        discover_climbmix_shards,
        download_climbmix_shards,
    )
    from polyglot.storage import (
        StorageConfig,
        default_climbmix_cache_dir,
        default_hf_cache_dir,
        default_llm_archive_dir,
        default_seq2seq_archive_dir,
        default_sft_cache_dir,
        download_file_atomic,
        fetch_hf_parquet_split,
        list_parquet_files,
        resolve_hf_dataset_file_url,
        resolve_library_dir,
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
    from polyglot.llm.sft import (
        ARC,
        BOSBestFitPadSFTStream,
        CustomJSON,
        GSM8K,
        HubDataset,
        HumanEval,
        MMLU,
        SimpleSpelling,
        SmolTalk,
        SpellingBee,
        Task,
        TaskMixture,
        build_default_sft_mixture,
        build_sft_mixture_from_specs,
        build_sft_task_from_spec,
        generate_polyglot_identity_conversations,
        load_hub_dataset,
        render_mc,
    )
    from polyglot.llm.sft_trainer import (
        LLMSFTConfig,
        LLMSFTDataConfig,
        LLMSFTOptimConfig,
        LLMSFTTrainer,
        LLMSFTTrainingConfig,
        load_llm_sft_config,
        resolve_sft_output_dir,
    )
    from polyglot.llm.tokenizer import LLMTokenizer, SPECIAL_TOKENS
    from polyglot.llm.trainer import LLMTrainer

_LAZY_SUBMODULES: dict[str, str] = {
    "CHATCORE_ALL_TASKS": "polyglot.llm.chat",
    "CHATCORE_BASELINES": "polyglot.llm.chat",
    "CHATCORE_CATEGORICAL_TASKS": "polyglot.llm.chat",
    "ChatCoreEvalResult": "polyglot.llm.chat",
    "LLMChatEngine": "polyglot.llm.chat",
    "evaluate_chatcore": "polyglot.llm.chat",
    "format_model_arch_summary": "polyglot.llm.chat",
    "run_categorical_eval": "polyglot.llm.chat",
    "run_generative_eval": "polyglot.llm.chat",
    "use_calculator": "polyglot.llm.chat",
    "ChatOnlineTrainer": "polyglot.llm.chat_train",
    "compute_carnot_multipliers": "polyglot.llm.chat_train",
    "CHAT_WEB_HTML": "polyglot.llm.chat_web",
    "ChatHTTPServer": "polyglot.llm.chat_web",
    "create_chat_http_server": "polyglot.llm.chat_web",
    "serve_chat_web": "polyglot.llm.chat_web",
    "load_llm_checkpoint": "polyglot.llm.checkpoint",
    "save_llm_checkpoint": "polyglot.llm.checkpoint",
    "unwrap_causal_model": "polyglot.llm.checkpoint",
    "LLMDataConfig": "polyglot.llm.config",
    "LLMModelConfig": "polyglot.llm.config",
    "LLMPretrainDataConfig": "polyglot.llm.config",
    "LLMPretrainTrainingConfig": "polyglot.llm.config",
    "LLMSFTDataPhaseConfig": "polyglot.llm.config",
    "LLMSFTTrainingPhaseConfig": "polyglot.llm.config",
    "LLMTrainingConfig": "polyglot.llm.config",
    "PolyglotLLMConfig": "polyglot.llm.config",
    "default_llm_canaries": "polyglot.llm.config",
    "default_sft_sample_prompts": "polyglot.llm.config",
    "load_llm_config": "polyglot.llm.config",
    "resolve_llm_canaries": "polyglot.llm.config",
    "resolve_sft_output_dir": "polyglot.llm.config",
    "BOSBestFitStream": "polyglot.llm.data",
    "BaseBestFitTokenStream": "polyglot.llm.data",
    "CLIMBMIX_BASE_URL": "polyglot.llm.data",
    "CLIMBMIX_VAL_SHARD_INDEX": "polyglot.llm.data",
    "build_fixed_eval_batches": "polyglot.llm.data",
    "discover_climbmix_shards": "polyglot.llm.data",
    "download_climbmix_shards": "polyglot.llm.data",
    "StorageConfig": "polyglot.storage",
    "default_climbmix_cache_dir": "polyglot.storage",
    "default_hf_cache_dir": "polyglot.storage",
    "default_llm_archive_dir": "polyglot.storage",
    "default_seq2seq_archive_dir": "polyglot.storage",
    "default_sft_cache_dir": "polyglot.storage",
    "download_file_atomic": "polyglot.storage",
    "fetch_hf_parquet_split": "polyglot.storage",
    "list_parquet_files": "polyglot.storage",
    "resolve_hf_dataset_file_url": "polyglot.storage",
    "resolve_library_dir": "polyglot.storage",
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
    "ARC": "polyglot.llm.sft",
    "BOSBestFitPadSFTStream": "polyglot.llm.sft",
    "CustomJSON": "polyglot.llm.sft",
    "GSM8K": "polyglot.llm.sft",
    "HubDataset": "polyglot.llm.sft",
    "HumanEval": "polyglot.llm.sft",
    "MMLU": "polyglot.llm.sft",
    "SimpleSpelling": "polyglot.llm.sft",
    "SmolTalk": "polyglot.llm.sft",
    "SpellingBee": "polyglot.llm.sft",
    "Task": "polyglot.llm.sft",
    "TaskMixture": "polyglot.llm.sft",
    "build_default_sft_mixture": "polyglot.llm.sft",
    "build_sft_mixture_from_specs": "polyglot.llm.sft",
    "build_sft_task_from_spec": "polyglot.llm.sft",
    "generate_polyglot_identity_conversations": "polyglot.llm.sft",
    "load_hub_dataset": "polyglot.llm.sft",
    "render_mc": "polyglot.llm.sft",
    "LLMSFTConfig": "polyglot.llm.sft_trainer",
    "LLMSFTDataConfig": "polyglot.llm.sft_trainer",
    "LLMSFTOptimConfig": "polyglot.llm.sft_trainer",
    "LLMSFTTrainer": "polyglot.llm.sft_trainer",
    "LLMSFTTrainingConfig": "polyglot.llm.sft_trainer",
    "load_llm_sft_config": "polyglot.llm.sft_trainer",
    "resolve_sft_output_dir": "polyglot.llm.sft_trainer",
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
