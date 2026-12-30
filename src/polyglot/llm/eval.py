"""Proper-scoring NLL & tokenizer-agnostic Bits-Per-Byte (`bpb`), DCLM 22-task `CORE`, and Canaries.

Provides:
  - `evaluate_nll_and_bpb`: exact FP32 token-level unsmoothed cross-entropy (`T = 1.0`),
    tokenizer-invariant bits-per-byte (`total_counted_nats / (ln(2) * total_bytes)` excluding
    special/masked tokens), and optional `Law 8b` post-hoc inverse-temperature calibration
    (`T* in [0.70, 1.50]`) via golden-section search.
  - `evaluate_core_benchmark`: 100% GPT-2 / `nanochat`-compatible DCLM 22-task In-Context
    Learning (`CORE`) benchmark (`multiple_choice`, `schema`, `language_modeling`) with safe
    left-cropping for small-context models.
  - `evaluate_canary_completions`: greedy base-model completion probe runner over
    `configs/llm_canaries.yaml`.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Sequence
import contextlib
import csv
from dataclasses import dataclass, field
import inspect
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any

from jinja2 import Template
import torch
import torch.nn as nn
import torch.nn.functional as F

from polyglot.llm.config import resolve_llm_canaries
from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.model.causal import CausalTransformer

__all__ = [
    "LossBPBResult",
    "evaluate_nll_and_bpb",
    "CoreEvalResult",
    "PreparedCoreTask",
    "PreparedCoreBenchmark",
    "prepare_core_benchmark",
    "clear_core_benchmark_cache",
    "evaluate_core_benchmark",
    "evaluate_canary_completions",
]

_LN2 = math.log(2.0)
_GOLDEN_INV_PHI = (math.sqrt(5.0) - 1.0) / 2.0

_MC_TEMPLATE = Template(
    """{%- for example in fewshot_examples -%}
{{ example.query }}{{ continuation_delimiter }}{{ example.choices[example.gold] }}

{% endfor -%}
{{ item.query }}{{ continuation_delimiter }}{{ choice }}"""
)

_SCHEMA_TEMPLATE = Template(
    """{%- for example in fewshot_examples -%}
{{ example.context_options[example.gold] }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ context }}{{ continuation_delimiter }}{{ item.continuation }}"""
)

_LM_TEMPLATE = Template(
    """{%- for example in fewshot_examples -%}
{{ example.context | trim }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ item.context | trim }}{{ continuation_delimiter }}{% if include_continuation %}{{ item.continuation }}{% endif %}"""
)


@dataclass
class LossBPBResult:
    """Proper-scoring validation summary in nats/token (`nll`) and bits/byte (`bpb`)."""

    nll: float
    bpb: float
    perplexity: float
    total_tokens: int
    total_bytes: int
    t_star: float | None = None
    nll_at_t_star: float | None = None
    bpb_at_t_star: float | None = None


@dataclass
class CoreEvalResult:
    """DCLM 22-task `CORE` In-Context Learning benchmark summary (`COREnc` + `COREv2`)."""

    core_metric: float
    results: dict[str, float]
    centered_results: dict[str, float]
    random_baselines: dict[str, float]
    elapsed_sec: float
    max_per_task: int
    core_nc_metric: float | None = None
    core_v2_metric: float | None = None
    v2_results: dict[str, float] = field(default_factory=dict)
    v2_centered_results: dict[str, float] = field(default_factory=dict)
    v2_random_baselines: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.core_nc_metric is None:
            self.core_nc_metric = float(self.core_metric)
        if not self.v2_results and self.results:
            self.v2_results = dict(self.results)
        if not self.v2_centered_results and self.centered_results:
            self.v2_centered_results = dict(self.centered_results)
        if not self.v2_random_baselines and self.random_baselines:
            self.v2_random_baselines = dict(self.random_baselines)
        if self.core_v2_metric is None:
            self.core_v2_metric = (
                float(
                    sum(self.v2_centered_results.values())
                    / len(self.v2_centered_results)
                )
                if self.v2_centered_results
                else float(self.core_metric)
            )


@dataclass(frozen=True)
class PreparedCoreTask:
    """Immutable per-task metadata and global item bounds inside `PreparedCoreBenchmark`."""

    label: str
    task_type: str
    num_items: int
    random_baseline: float
    item_start: int
    item_end: int
    v2_target_label: str | None = None


@dataclass(frozen=True)
class PreparedCoreBenchmark:
    """Immutable pre-tokenized, length-sorted execution plan for DCLM 22-task `CORE`."""

    bundle_dir: Path
    bos_token_id: int
    max_per_task: int
    max_seq_len: int | None
    task_filter: frozenset[str] | None
    file_signature: tuple[int, int, int, int, int, int]
    tasks: tuple[PreparedCoreTask, ...]
    item_gold: tuple[int, ...]
    item_orig_cand_start: tuple[int, ...]
    item_orig_cand_end: tuple[int, ...]
    num_candidates: int
    max_token_len: int
    sorted_to_orig_cid: tuple[int, ...]
    sorted_is_lm: tuple[bool, ...]
    sorted_seq_lens: tuple[int, ...]
    sorted_starts: tuple[int, ...]
    sorted_ends: tuple[int, ...]
    sorted_token_offsets: tuple[int, ...]
    sorted_seq_tensors: tuple[torch.Tensor, ...]
    token_pool: torch.Tensor
    cand_cont_offsets: tuple[int, ...]
    cont_cand_indices: torch.Tensor
    cont_col_indices: torch.Tensor
    cont_targets: torch.Tensor
    _grouped_cache: dict[str, Any] = field(
        default_factory=dict,
        repr=False,
        compare=False,
        hash=False,
    )

    def cropped_to(self, target_max_seq_len: int) -> PreparedCoreBenchmark:
        """Return a left-cropped copy for `target_max_seq_len` with zero disk or BPE work."""
        raw_candidates: list[tuple[int, bool, list[int], int, int]] = []
        for k in range(self.num_candidates):
            orig_cid = self.sorted_to_orig_cid[k]
            is_lm = self.sorted_is_lm[k]
            seq_list = self.sorted_seq_tensors[k].tolist()
            si = self.sorted_starts[k]
            ei = self.sorted_ends[k]
            cropped_toks, cropped_s, cropped_e = _crop_to_max_seq_len(
                [seq_list],
                [si],
                [ei],
                target_max_seq_len,
                bos_token_id=self.bos_token_id,
            )
            c_seq = cropped_toks[0]
            c_si = cropped_s[0]
            c_ei = cropped_e[0]
            if len(c_seq) < c_ei:
                c_seq = [*c_seq, *([self.bos_token_id] * (c_ei - len(c_seq)))]
            raw_candidates.append((orig_cid, is_lm, c_seq, c_si, c_ei))

        return _assemble_prepared_core_benchmark(
            bundle_dir=self.bundle_dir,
            bos_token_id=self.bos_token_id,
            max_per_task=self.max_per_task,
            max_seq_len=target_max_seq_len,
            task_filter=self.task_filter,
            file_signature=self.file_signature,
            tasks=self.tasks,
            item_gold=self.item_gold,
            item_orig_cand_start=self.item_orig_cand_start,
            item_orig_cand_end=self.item_orig_cand_end,
            raw_candidates=raw_candidates,
        )


def _autocast_context(
    device: torch.device,
    precision: str,
    *,
    model: Any = None,
) -> contextlib.AbstractContextManager[Any]:
    if model is not None:
        raw_m = getattr(model, "_orig_mod", model)
        if getattr(raw_m, "compute_dtype", None) is not None:
            return contextlib.nullcontext()
        params_fn = getattr(raw_m, "parameters", None)
        if precision == "bf16" and callable(params_fn):
            first_p = next(iter(params_fn()), None)
            if isinstance(first_p, torch.Tensor) and first_p.dtype == torch.bfloat16:
                return contextlib.nullcontext()
    if device.type == "cuda":
        if precision == "bf16":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if precision == "fp16":
            return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def _extract_logits(model: Any, input_ids: torch.Tensor) -> torch.Tensor:
    out = model(input_ids)
    if isinstance(out, torch.Tensor):
        return out
    logits = getattr(out, "logits", None)
    if isinstance(logits, torch.Tensor):
        return logits
    if isinstance(out, tuple) and len(out) > 0 and isinstance(out[0], torch.Tensor):
        return out[0]
    raise TypeError(
        f"Expected model(input_ids) to return a logits Tensor or an object with .logits, "
        f"got {type(out).__name__}."
    )


def _resolve_model_max_seq_len(model: Any) -> int | None:
    for candidate in (model, getattr(model, "_orig_mod", None)):
        if candidate is None:
            continue
        for cfg_attr in ("cfg", "config"):
            cfg_obj = getattr(candidate, cfg_attr, None)
            val = getattr(cfg_obj, "max_seq_len", None)
            if isinstance(val, int) and val > 0:
                return val
        val = getattr(candidate, "max_seq_len", None)
        if isinstance(val, int) and val > 0:
            return val
    return None


@torch.no_grad()
def _fit_posthoc_temperature(
    sampled_logits: torch.Tensor,
    sampled_targets: torch.Tensor,
    sampled_bytes: torch.Tensor,
    *,
    full_nll: float,
    full_bpb: float,
    eval_device: torch.device | None = None,
    t_min: float = 0.70,
    t_max: float = 1.50,
    num_iters: int = 28,
    chunk_rows: int = 2048,
) -> tuple[float, float, float]:
    """Find `T* in [t_min, t_max]` minimizing `NLL(T)` via golden-section search (`Law 8b`)."""
    n_rows = int(sampled_targets.numel())
    if n_rows == 0:
        return 1.0, full_nll, full_bpb
    work_dev = eval_device if eval_device is not None else sampled_logits.device

    def _eval_temp(temp: float) -> tuple[float, float]:
        inv_t = 1.0 / float(temp)
        valid_nats = 0.0
        counted_nats = 0.0
        counted_bytes = int(sampled_bytes.sum().item())
        for start in range(0, n_rows, chunk_rows):
            end = min(n_rows, start + chunk_rows)
            logits_chunk = sampled_logits[start:end].to(device=work_dev, dtype=torch.float32)
            if temp != 1.0:
                logits_chunk = logits_chunk * inv_t
            y_chunk = sampled_targets[start:end].to(device=work_dev)
            b_chunk = sampled_bytes[start:end].to(device=work_dev)
            losses = F.cross_entropy(logits_chunk, y_chunk, reduction="none")
            valid_nats += float(losses.sum().item())
            counted_nats += float(losses[b_chunk > 0].sum().item())
        sub_nll = valid_nats / n_rows
        sub_bpb = (
            counted_nats / (_LN2 * counted_bytes)
            if counted_bytes > 0
            else (float("inf") if counted_nats > 0.0 else 0.0)
        )
        return sub_nll, sub_bpb

    a = float(t_min)
    b = float(t_max)
    c = b - _GOLDEN_INV_PHI * (b - a)
    d = a + _GOLDEN_INV_PHI * (b - a)
    fc, _ = _eval_temp(c)
    fd, _ = _eval_temp(d)

    for _ in range(num_iters):
        if fc <= fd:
            b = d
            d = c
            fd = fc
            c = b - _GOLDEN_INV_PHI * (b - a)
            fc, _ = _eval_temp(c)
        else:
            a = c
            c = d
            fc = fd
            d = a + _GOLDEN_INV_PHI * (b - a)
            fd, _ = _eval_temp(d)

    t_cand = 0.5 * (a + b)
    nll_sub_1, bpb_sub_1 = _eval_temp(1.0)
    nll_sub_t, bpb_sub_t = _eval_temp(t_cand)

    if nll_sub_1 <= nll_sub_t:
        return 1.0, full_nll, full_bpb

    # Paired control-variate shift: exact on unsampled evaluations (`nll_sub_1 == full_nll`)
    # and strictly variance-reduced + monotone (`nll_at_t_star <= full_nll`) when subsampled.
    delta_nll = max(0.0, nll_sub_1 - nll_sub_t)
    nll_star = max(0.0, full_nll - delta_nll)
    if math.isfinite(full_bpb) and math.isfinite(bpb_sub_1) and math.isfinite(bpb_sub_t):
        delta_bpb = bpb_sub_1 - bpb_sub_t
        bpb_star = max(0.0, full_bpb - delta_bpb)
    else:
        bpb_star = bpb_sub_t
    return float(t_cand), float(nll_star), float(bpb_star)


@torch.no_grad()
def evaluate_nll_and_bpb(
    model: nn.Module,
    batches: Iterable[tuple[torch.Tensor, ...]],
    token_bytes: torch.Tensor,
    *,
    device: torch.device | str,
    precision: str = "bf16",
    max_batches: int | None = None,
    fit_temperature: bool = False,
    max_temperature_tokens: int = 32_768,
) -> LossBPBResult:
    """Evaluate exact FP32 token cross-entropy (`nll`), tokenizer-invariant `bpb`, and optional `T*`."""
    dev = torch.device(device)
    was_training = model.training
    if was_training:
        model.eval()

    try:
        tb_dev = token_bytes.to(device=dev, dtype=torch.int64)
        vocab_limit = int(tb_dev.numel())

        total_valid_nats = 0.0
        total_tokens = 0
        total_counted_nats = 0.0
        total_bytes = 0

        sampled_logits_chunks: list[torch.Tensor] = []
        sampled_targets_chunks: list[torch.Tensor] = []
        sampled_bytes_chunks: list[torch.Tensor] = []
        sampled_count = 0

        raw_m = getattr(model, "_orig_mod", model)
        use_chunked_causal_ce = (
            not fit_temperature and isinstance(raw_m, CausalTransformer)
        )
        amp_ctx = _autocast_context(dev, precision, model=model)
        for batch_idx, batch in enumerate(batches):
            if max_batches is not None and batch_idx >= max_batches:
                break
            x_raw, y_raw = batch[0], batch[1]
            x = x_raw.to(device=dev, dtype=torch.long, non_blocking=(dev.type == "cuda"))
            y = y_raw.to(device=dev, dtype=torch.long, non_blocking=(dev.type == "cuda"))

            flat_y = y.reshape(-1)
            valid_mask = flat_y >= 0
            num_valid = int(valid_mask.sum().item())
            if num_valid == 0:
                continue

            if use_chunked_causal_ce:
                with amp_ctx:
                    out = model(
                        x,
                        labels=y,
                        ignore_index=-1,
                        loss_reduction="none",
                        return_logits=False,
                        loss_chunk_tokens=2048,
                    )
                assert out.loss is not None
                token_losses = out.loss.reshape(-1)
                flat_logits_fp32: torch.Tensor | None = None
                vocab_size = int(raw_m.cfg.vocab_size)
            else:
                with amp_ctx:
                    logits = _extract_logits(model, x)
                vocab_size = int(logits.size(-1))
                flat_logits_fp32 = logits.float().reshape(-1, vocab_size)
                token_losses = F.cross_entropy(
                    flat_logits_fp32,
                    flat_y,
                    ignore_index=-1,
                    reduction="none",
                )
            valid_losses = token_losses[valid_mask]
            valid_y = flat_y[valid_mask]
            if int(valid_y.max().item()) >= vocab_limit:
                raise ValueError(
                    f"Target token ID {int(valid_y.max().item())} exceeds token_bytes length "
                    f"({vocab_limit})."
                )
            valid_byte_lens = tb_dev[valid_y]
            counted_mask = valid_byte_lens > 0

            total_valid_nats += float(valid_losses.sum().item())
            total_tokens += num_valid
            total_counted_nats += float(valid_losses[counted_mask].sum().item())
            total_bytes += int(valid_byte_lens.sum().item())

            if fit_temperature and flat_logits_fp32 is not None and sampled_count < max_temperature_tokens:
                need = max_temperature_tokens - sampled_count
                valid_logits = flat_logits_fp32[valid_mask]
                if num_valid > need:
                    stride = max(1, num_valid // need)
                    sel = torch.arange(0, num_valid, stride, device=dev)[:need]
                    valid_logits = valid_logits[sel]
                    valid_y = valid_y[sel]
                    valid_byte_lens = valid_byte_lens[sel]

                # Store compactly in bf16 on CPU when vocabulary is large (>4096), fp32 otherwise.
                store_dtype = torch.bfloat16 if vocab_size > 4096 else torch.float32
                sampled_logits_chunks.append(valid_logits.to(device="cpu", dtype=store_dtype))
                sampled_targets_chunks.append(valid_y.to(device="cpu", dtype=torch.long))
                sampled_bytes_chunks.append(valid_byte_lens.to(device="cpu", dtype=torch.int64))
                sampled_count += int(valid_y.numel())

        if total_tokens == 0:
            return LossBPBResult(
                nll=0.0,
                bpb=0.0,
                perplexity=1.0,
                total_tokens=0,
                total_bytes=0,
                t_star=1.0 if fit_temperature else None,
                nll_at_t_star=0.0 if fit_temperature else None,
                bpb_at_t_star=0.0 if fit_temperature else None,
            )

        nll = total_valid_nats / total_tokens
        if total_bytes > 0:
            bpb = total_counted_nats / (_LN2 * total_bytes)
        else:
            bpb = float("inf") if total_counted_nats > 0.0 else 0.0
        perplexity = math.exp(min(20.0, nll))

        t_star: float | None = None
        nll_at_t_star: float | None = None
        bpb_at_t_star: float | None = None
        if fit_temperature and sampled_logits_chunks:
            cat_logits = torch.cat(sampled_logits_chunks, dim=0)
            cat_targets = torch.cat(sampled_targets_chunks, dim=0)
            cat_bytes = torch.cat(sampled_bytes_chunks, dim=0)
            t_star, nll_at_t_star, bpb_at_t_star = _fit_posthoc_temperature(
                cat_logits,
                cat_targets,
                cat_bytes,
                full_nll=nll,
                full_bpb=bpb,
                eval_device=dev,
            )

        return LossBPBResult(
            nll=float(nll),
            bpb=float(bpb),
            perplexity=float(perplexity),
            total_tokens=int(total_tokens),
            total_bytes=int(total_bytes),
            t_star=t_star,
            nll_at_t_star=nll_at_t_star,
            bpb_at_t_star=bpb_at_t_star,
        )
    finally:
        if was_training:
            model.train()


def _render_prompts_mc(
    item: dict[str, Any],
    continuation_delimiter: str,
    fewshot_examples: list[dict[str, Any]],
) -> list[str]:
    ctx = {
        "fewshot_examples": fewshot_examples,
        "continuation_delimiter": continuation_delimiter,
        "item": item,
    }
    return [_MC_TEMPLATE.render(choice=choice, **ctx) for choice in item["choices"]]


def _render_prompts_schema(
    item: dict[str, Any],
    continuation_delimiter: str,
    fewshot_examples: list[dict[str, Any]],
) -> list[str]:
    ctx = {
        "fewshot_examples": fewshot_examples,
        "continuation_delimiter": continuation_delimiter,
        "item": item,
    }
    return [
        _SCHEMA_TEMPLATE.render(context=context_option, **ctx)
        for context_option in item["context_options"]
    ]


def _render_prompts_lm(
    item: dict[str, Any],
    continuation_delimiter: str,
    fewshot_examples: list[dict[str, Any]],
) -> list[str]:
    ctx = {
        "fewshot_examples": fewshot_examples,
        "continuation_delimiter": continuation_delimiter,
        "item": item,
    }
    prompt_without = _LM_TEMPLATE.render(include_continuation=False, **ctx).strip()
    prompt_with = _LM_TEMPLATE.render(include_continuation=True, **ctx)
    return [prompt_without, prompt_with]


def _find_common_length(token_sequences: Sequence[Sequence[int]], *, direction: str) -> int:
    min_len = min(len(seq) for seq in token_sequences)
    indices = range(min_len) if direction == "left" else range(-1, -min_len - 1, -1)
    first = token_sequences[0]
    for count, idx in enumerate(indices):
        tok = first[idx]
        if not all(seq[idx] == tok for seq in token_sequences):
            return count
    return min_len


def _stack_sequences(tokens: Sequence[Sequence[int]], pad_token_id: int) -> torch.Tensor:
    bsz = len(tokens)
    seq_len = max(len(x) for x in tokens)
    input_ids = torch.full((bsz, seq_len), pad_token_id, dtype=torch.long)
    for idx, seq in enumerate(tokens):
        input_ids[idx, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return input_ids


def _batch_sequences_mc(
    tokenizer: LLMTokenizer,
    prompts: list[str],
) -> tuple[list[list[int]], list[int], list[int]]:
    tokens: list[list[int]] = tokenizer.encode(prompts, prepend_bos=True)
    answer_start = _find_common_length(tokens, direction="left")
    start_indices = [answer_start] * len(prompts)
    end_indices = [len(x) for x in tokens]
    return tokens, start_indices, end_indices


def _batch_sequences_schema(
    tokenizer: LLMTokenizer,
    prompts: list[str],
) -> tuple[list[list[int]], list[int], list[int]]:
    tokens: list[list[int]] = tokenizer.encode(prompts, prepend_bos=True)
    suffix_len = _find_common_length(tokens, direction="right")
    end_indices = [len(x) for x in tokens]
    start_indices = [ei - suffix_len for ei in end_indices]
    return tokens, start_indices, end_indices


def _batch_sequences_lm(
    tokenizer: LLMTokenizer,
    prompts: list[str],
) -> tuple[list[list[int]], list[int], list[int]]:
    tokens: list[list[int]] = tokenizer.encode(prompts, prepend_bos=True)
    tokens_without, tokens_with = tokens[0], tokens[1]
    if (
        len(tokens_without) < len(tokens_with)
        and tokens_without == tokens_with[: len(tokens_without)]
    ):
        start_idx = len(tokens_without)
    else:
        common = _find_common_length([tokens_without, tokens_with], direction="left")
        start_idx = max(1, min(common, len(tokens_with) - 1))
    end_idx = len(tokens_with)
    return [tokens_with], [start_idx], [end_idx]


def _crop_to_max_seq_len(
    tokens: list[list[int]],
    start_idxs: list[int],
    end_idxs: list[int],
    max_seq_len: int | None,
    bos_token_id: int | None = None,
) -> tuple[list[list[int]], list[int], list[int]]:
    """Left-crop sequences exceeding `max_seq_len` while preserving leading `<|bos|>` attention sink."""
    new_tokens: list[list[int]] = []
    new_starts: list[int] = []
    new_ends: list[int] = []

    for seq, s_idx, e_idx in zip(tokens, start_idxs, end_idxs):
        if max_seq_len is not None and max_seq_len >= 3 and len(seq) > max_seq_len:
            preserve_bos = bos_token_id is not None and len(seq) > 0 and seq[0] == bos_token_id
            if preserve_bos:
                keep_tail = max_seq_len - 1
                cropped_seq = [bos_token_id] + seq[-keep_tail:]
                shift = len(seq) - max_seq_len
            else:
                cropped_seq = seq[-max_seq_len:]
                shift = len(seq) - max_seq_len
            shifted_end = max(2, min(len(cropped_seq), e_idx - shift))
            shifted_start = max(1, min(s_idx - shift, shifted_end - 1))
            new_tokens.append(cropped_seq)
            new_starts.append(shifted_start)
            new_ends.append(shifted_end)
        else:
            clamped_end = max(2, min(len(seq), e_idx))
            clamped_start = max(1, min(s_idx, clamped_end - 1))
            new_tokens.append(seq)
            new_starts.append(clamped_start)
            new_ends.append(clamped_end)

    return new_tokens, new_starts, new_ends


_SEMANTIC_ABCD_QUERY_RE = re.compile(
    r"^(.*?)(?:\nChoices:)?\nA\.\)?\s*(.*?)\nB\.\)?\s*(.*?)\nC\.\)?\s*(.*?)\nD\.\)?\s*(.*?)\nAnswer:\s*$",
    re.S,
)
_CORE_BENCHMARK_CACHE_MAX_ENTRIES = 8
_CORE_BENCHMARK_CACHE: OrderedDict[
    tuple[str, int, int, int, int, int | None, frozenset[str] | None],
    tuple[Any, PreparedCoreBenchmark],
] = OrderedDict()


def clear_core_benchmark_cache() -> None:
    """Clear the in-memory `PreparedCoreBenchmark` LRU cache."""
    _CORE_BENCHMARK_CACHE.clear()


def _supports_sparse_lm_head(model: Any) -> bool:
    """Return True when `model` supports `return_pre_norm_hidden=True` + `final_norm` + `lm_head`."""
    final_norm = getattr(model, "final_norm", None)
    lm_head = getattr(model, "lm_head", None)
    forward_fn = getattr(model, "forward", None)
    if not (callable(final_norm) and callable(lm_head) and callable(forward_fn)):
        return False
    try:
        params = inspect.signature(forward_fn).parameters
    except (TypeError, ValueError):
        return False
    return "return_pre_norm_hidden" in params


def _compute_core_bundle_signature(
    core_yaml_path: Path,
    meta_csv_path: Path,
) -> tuple[int, int, int, int, int, int]:
    core_st = core_yaml_path.stat()
    meta_st = meta_csv_path.stat()
    return (
        int(core_st.st_ino),
        int(core_st.st_mtime_ns),
        int(core_st.st_size),
        int(meta_st.st_ino),
        int(meta_st.st_mtime_ns),
        int(meta_st.st_size),
    )


def _extract_semantic_abcd_item(item: dict[str, Any]) -> dict[str, Any] | None:
    """Extract semantic `(query, [optA, optB, optC, optD], gold)` from `['A','B','C','D']` QA rows.

    Handles all 3 upstream DCLM letter-truncated 4-choice formats (`commonsense_qa` with
    `Choices:\\nA. ...`, `bigbench_language_identification` with `A. ...` and no `Choices:`,
    and `agi_eval_lsat_ar` with `Choices:\\nA.) ...`).
    """
    if item.get("choices") != ["A", "B", "C", "D"]:
        return None
    raw_query = item.get("query")
    if not isinstance(raw_query, str):
        return None
    m = _SEMANTIC_ABCD_QUERY_RE.match(raw_query)
    if m is None:
        return None
    stem = m.group(1).strip()
    choices = [
        m.group(2).strip(),
        m.group(3).strip(),
        m.group(4).strip(),
        m.group(5).strip(),
    ]
    if not stem or any(not c for c in choices):
        return None
    return {
        "query": stem,
        "choices": choices,
        "gold": int(item["gold"]),
    }


def _try_convert_semantic_abcd_rows(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]] | None:
    """Convert a task's rows from `['A','B','C','D']` letter targets to semantic 4-choice rows."""
    if not rows:
        return None
    converted: list[dict[str, Any]] = []
    for row in rows:
        fixed = _extract_semantic_abcd_item(row)
        if fixed is None:
            return None
        converted.append(fixed)
    return converted


def _spans_from_encoded_tokens(
    task_type: str,
    tokens: list[list[int]],
) -> tuple[list[list[int]], list[int], list[int]]:
    if task_type == "multiple_choice":
        answer_start = _find_common_length(tokens, direction="left")
        start_indices = [answer_start] * len(tokens)
        end_indices = [len(x) for x in tokens]
        return tokens, start_indices, end_indices
    if task_type == "schema":
        suffix_len = _find_common_length(tokens, direction="right")
        end_indices = [len(x) for x in tokens]
        start_indices = [ei - suffix_len for ei in end_indices]
        return tokens, start_indices, end_indices
    if task_type == "language_modeling":
        tokens_without, tokens_with = tokens[0], tokens[1]
        if (
            len(tokens_without) < len(tokens_with)
            and tokens_without == tokens_with[: len(tokens_without)]
        ):
            start_idx = len(tokens_without)
        else:
            common = _find_common_length([tokens_without, tokens_with], direction="left")
            start_idx = max(1, min(common, len(tokens_with) - 1))
        end_idx = len(tokens_with)
        return [tokens_with], [start_idx], [end_idx]
    raise ValueError(f"Unsupported CORE task_type: {task_type!r}")


def _tokenize_core_task_items(
    *,
    tokenizer: LLMTokenizer,
    eval_data: list[dict[str, Any]],
    fewshot_pool: list[dict[str, Any]],
    max_seq_len: int | None,
    task_type: str,
    num_fewshot: int,
    continuation_delimiter: str,
) -> list[tuple[list[list[int]], list[int], list[int]]]:
    if task_type not in ("multiple_choice", "schema", "language_modeling"):
        raise ValueError(f"Unsupported CORE task_type: {task_type!r}")
    if not eval_data:
        return []

    all_prompts: list[str] = []
    prompt_ranges: list[tuple[int, int]] = []
    pool_len = len(fewshot_pool)

    for idx, item in enumerate(eval_data):
        fewshot_examples: list[dict[str, Any]] = []
        if num_fewshot > 0 and pool_len > 1:
            rng = random.Random(1234 + idx)
            available = [i for i in range(pool_len) if i != idx]
            k = min(num_fewshot, len(available))
            fewshot_indices = rng.sample(available, k)
            fewshot_examples = [fewshot_pool[i] for i in fewshot_indices]

        if task_type == "multiple_choice":
            prompts = _render_prompts_mc(item, continuation_delimiter, fewshot_examples)
        elif task_type == "schema":
            prompts = _render_prompts_schema(item, continuation_delimiter, fewshot_examples)
        else:
            prompts = _render_prompts_lm(item, continuation_delimiter, fewshot_examples)

        p_start = len(all_prompts)
        all_prompts.extend(prompts)
        prompt_ranges.append((p_start, len(all_prompts)))

    encoded_all: list[list[int]] = tokenizer.encode(all_prompts, prepend_bos=True)
    bos_id = tokenizer.bos_token_id
    out: list[tuple[list[list[int]], list[int], list[int]]] = []
    for p_start, p_end in prompt_ranges:
        raw_toks = encoded_all[p_start:p_end]
        toks, s_idxs, e_idxs = _spans_from_encoded_tokens(task_type, raw_toks)
        toks, s_idxs, e_idxs = _crop_to_max_seq_len(
            toks,
            s_idxs,
            e_idxs,
            max_seq_len,
            bos_token_id=bos_id,
        )
        out.append((toks, s_idxs, e_idxs))
    return out


def _assemble_prepared_core_benchmark(
    *,
    bundle_dir: Path,
    bos_token_id: int,
    max_per_task: int,
    max_seq_len: int | None,
    task_filter: frozenset[str] | None,
    file_signature: tuple[int, int, int, int, int, int],
    tasks: tuple[PreparedCoreTask, ...],
    item_gold: tuple[int, ...],
    item_orig_cand_start: tuple[int, ...],
    item_orig_cand_end: tuple[int, ...],
    raw_candidates: list[tuple[int, bool, list[int], int, int]],
) -> PreparedCoreBenchmark:
    if not raw_candidates:
        empty_long = torch.empty((0,), dtype=torch.long)
        return PreparedCoreBenchmark(
            bundle_dir=bundle_dir,
            bos_token_id=bos_token_id,
            max_per_task=max_per_task,
            max_seq_len=max_seq_len,
            task_filter=task_filter,
            file_signature=file_signature,
            tasks=tasks,
            item_gold=item_gold,
            item_orig_cand_start=item_orig_cand_start,
            item_orig_cand_end=item_orig_cand_end,
            num_candidates=0,
            max_token_len=0,
            sorted_to_orig_cid=(),
            sorted_is_lm=(),
            sorted_seq_lens=(),
            sorted_starts=(),
            sorted_ends=(),
            sorted_token_offsets=(0,),
            sorted_seq_tensors=(),
            token_pool=empty_long,
            cand_cont_offsets=(0,),
            cont_cand_indices=empty_long,
            cont_col_indices=empty_long,
            cont_targets=empty_long,
        )

    sorted_cands = sorted(raw_candidates, key=lambda row: (len(row[2]), row[0]))
    num_cands = len(sorted_cands)

    sorted_to_orig: list[int] = []
    sorted_is_lm: list[bool] = []
    sorted_lens: list[int] = []
    sorted_starts: list[int] = []
    sorted_ends: list[int] = []
    tok_offsets: list[int] = [0]
    flat_tokens: list[int] = []

    cand_cont_offsets: list[int] = [0]
    flat_cont_cands: list[int] = []
    flat_cont_cols: list[int] = []
    flat_cont_targets: list[int] = []

    for sorted_idx, (orig_cid, is_lm, seq, si, ei) in enumerate(sorted_cands):
        seq_len = len(seq)
        sorted_to_orig.append(orig_cid)
        sorted_is_lm.append(is_lm)
        sorted_lens.append(seq_len)
        sorted_starts.append(si)
        sorted_ends.append(ei)
        flat_tokens.extend(seq)
        tok_offsets.append(len(flat_tokens))

        cont_len = ei - si
        flat_cont_cands.extend([sorted_idx] * cont_len)
        flat_cont_cols.extend(range(si - 1, ei - 1))
        flat_cont_targets.extend(seq[si:ei])
        cand_cont_offsets.append(len(flat_cont_targets))

    token_pool = torch.tensor(flat_tokens, dtype=torch.long)
    sorted_seq_tensors = tuple(
        token_pool[tok_offsets[k] : tok_offsets[k + 1]] for k in range(num_cands)
    )
    cont_cand_indices = torch.tensor(flat_cont_cands, dtype=torch.long)
    cont_col_indices = torch.tensor(flat_cont_cols, dtype=torch.long)
    cont_targets = torch.tensor(flat_cont_targets, dtype=torch.long)

    return PreparedCoreBenchmark(
        bundle_dir=bundle_dir,
        bos_token_id=bos_token_id,
        max_per_task=max_per_task,
        max_seq_len=max_seq_len,
        task_filter=task_filter,
        file_signature=file_signature,
        tasks=tasks,
        item_gold=item_gold,
        item_orig_cand_start=item_orig_cand_start,
        item_orig_cand_end=item_orig_cand_end,
        num_candidates=num_cands,
        max_token_len=sorted_lens[-1],
        sorted_to_orig_cid=tuple(sorted_to_orig),
        sorted_is_lm=tuple(sorted_is_lm),
        sorted_seq_lens=tuple(sorted_lens),
        sorted_starts=tuple(sorted_starts),
        sorted_ends=tuple(sorted_ends),
        sorted_token_offsets=tuple(tok_offsets),
        sorted_seq_tensors=sorted_seq_tensors,
        token_pool=token_pool,
        cand_cont_offsets=tuple(cand_cont_offsets),
        cont_cand_indices=cont_cand_indices,
        cont_col_indices=cont_col_indices,
        cont_targets=cont_targets,
    )


def prepare_core_benchmark(
    tokenizer: LLMTokenizer,
    eval_bundle_dir: str | Path,
    *,
    max_per_task: int = 100,
    max_seq_len: int | None = None,
    task_filter: set[str] | None = None,
) -> PreparedCoreBenchmark:
    """Pre-tokenize and length-sort all DCLM `CORE` tasks for both `COREnc` and `COREv2`."""
    import yaml

    bundle_dir = Path(eval_bundle_dir)
    core_yaml_path = bundle_dir / "core.yaml"
    meta_csv_path = bundle_dir / "eval_meta_data.csv"
    data_base_dir = bundle_dir / "eval_data"

    if not core_yaml_path.is_file():
        raise FileNotFoundError(f"CORE config not found at {core_yaml_path}")
    if not meta_csv_path.is_file():
        raise FileNotFoundError(f"CORE metadata CSV not found at {meta_csv_path}")

    file_sig = _compute_core_bundle_signature(core_yaml_path, meta_csv_path)
    frozen_filter = (
        frozenset(str(x) for x in task_filter) if task_filter is not None else None
    )

    raw_cfg = yaml.safe_load(core_yaml_path.read_text(encoding="utf-8")) or {}
    all_tasks: list[dict[str, Any]] = list(raw_cfg.get("icl_tasks", []))
    if frozen_filter is not None:
        tasks = [t for t in all_tasks if str(t.get("label")) in frozen_filter]
        if not tasks:
            raise ValueError(
                f"task_filter {sorted(frozen_filter)} matched zero tasks in {core_yaml_path}."
            )
    else:
        tasks = all_tasks

    if not tasks:
        raise ValueError(f"No ICL tasks defined in {core_yaml_path}.")

    random_baselines_all: dict[str, float] = {}
    with meta_csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            task_name = str(row["Eval Task"]).strip()
            random_baselines_all[task_name] = float(row["Random baseline"])

    bos_id = int(tokenizer.bos_token_id)
    prepared_tasks: list[PreparedCoreTask] = []
    item_gold: list[int] = []
    item_orig_cand_start: list[int] = []
    item_orig_cand_end: list[int] = []
    raw_candidates: list[tuple[int, bool, list[int], int, int]] = []

    def _append_task_slice(
        *,
        slice_label: str,
        slice_type: str,
        eval_rows: list[dict[str, Any]],
        pool_rows: list[dict[str, Any]],
        n_fewshot: int,
        delim: str,
        baseline_pct: float,
        v2_target_label: str | None = None,
    ) -> None:
        tokenized_items = _tokenize_core_task_items(
            tokenizer=tokenizer,
            eval_data=eval_rows,
            fewshot_pool=pool_rows,
            max_seq_len=max_seq_len,
            task_type=slice_type,
            num_fewshot=n_fewshot,
            continuation_delimiter=delim,
        )
        is_lm = slice_type == "language_modeling"
        item_start = len(item_gold)
        for item, (toks, s_idxs, e_idxs) in zip(eval_rows, tokenized_items):
            gold = 0 if is_lm else int(item["gold"])
            c_start = len(raw_candidates)
            for seq, si, ei in zip(toks, s_idxs, e_idxs):
                if len(seq) < ei:
                    seq = [*seq, *([bos_id] * (ei - len(seq)))]
                orig_cid = len(raw_candidates)
                raw_candidates.append((orig_cid, is_lm, seq, si, ei))
            c_end = len(raw_candidates)
            item_gold.append(gold)
            item_orig_cand_start.append(c_start)
            item_orig_cand_end.append(c_end)
        item_end = len(item_gold)
        prepared_tasks.append(
            PreparedCoreTask(
                label=slice_label,
                task_type=slice_type,
                num_items=len(eval_rows),
                random_baseline=float(baseline_pct),
                item_start=item_start,
                item_end=item_end,
                v2_target_label=v2_target_label,
            )
        )

    for task in tasks:
        label = str(task["label"])
        task_type = str(task["icl_task_type"])
        raw_fewshot = task["num_fewshot"]
        num_fewshot = int(raw_fewshot[0] if isinstance(raw_fewshot, list) else raw_fewshot)
        continuation_delimiter = str(task.get("continuation_delimiter", " "))
        data_path = data_base_dir / str(task["dataset_uri"])

        with data_path.open("r", encoding="utf-8") as f:
            full_data = [json.loads(line) for line in f if line.strip()]

        shuffle_rng = random.Random(1337)
        shuffle_rng.shuffle(full_data)

        eval_data = full_data[:max_per_task] if max_per_task > 0 else full_data
        # Preserve exact nanochat subsampled pool when len(eval_data) > num_fewshot,
        # while falling back to full_data when max_per_task <= num_fewshot (e.g. smoke tests).
        fewshot_pool = eval_data if len(eval_data) > num_fewshot else full_data
        baseline_pct = random_baselines_all.get(label, 0.0)

        _append_task_slice(
            slice_label=label,
            slice_type=task_type,
            eval_rows=eval_data,
            pool_rows=fewshot_pool,
            n_fewshot=num_fewshot,
            delim=continuation_delimiter,
            baseline_pct=baseline_pct,
            v2_target_label=None,
        )

        if task_type == "multiple_choice" and eval_data:
            v2_full_data = _try_convert_semantic_abcd_rows(full_data)
            if v2_full_data is not None:
                v2_eval_data = (
                    v2_full_data[:max_per_task]
                    if max_per_task > 0
                    else v2_full_data
                )
                v2_fewshot_pool = (
                    v2_eval_data
                    if len(v2_eval_data) > num_fewshot
                    else v2_full_data
                )
                v2_num_choices = len(v2_eval_data[0]["choices"])
                v2_baseline_pct = 100.0 / float(v2_num_choices)
                _append_task_slice(
                    slice_label=f"__core_v2__:{label}",
                    slice_type="multiple_choice",
                    eval_rows=v2_eval_data,
                    pool_rows=v2_fewshot_pool,
                    n_fewshot=num_fewshot,
                    delim="\nAnswer: ",
                    baseline_pct=v2_baseline_pct,
                    v2_target_label=label,
                )

    return _assemble_prepared_core_benchmark(
        bundle_dir=bundle_dir,
        bos_token_id=bos_id,
        max_per_task=int(max_per_task),
        max_seq_len=max_seq_len,
        task_filter=frozen_filter,
        file_signature=file_sig,
        tasks=tuple(prepared_tasks),
        item_gold=tuple(item_gold),
        item_orig_cand_start=tuple(item_orig_cand_start),
        item_orig_cand_end=tuple(item_orig_cand_end),
        raw_candidates=raw_candidates,
    )


def _get_or_prepare_core_benchmark(
    tokenizer: LLMTokenizer,
    eval_bundle_dir: str | Path,
    *,
    max_per_task: int,
    max_seq_len: int | None,
    task_filter: set[str] | None,
) -> PreparedCoreBenchmark:
    bundle_dir = Path(eval_bundle_dir)
    core_yaml_path = bundle_dir / "core.yaml"
    meta_csv_path = bundle_dir / "eval_meta_data.csv"
    if not core_yaml_path.is_file():
        raise FileNotFoundError(f"CORE config not found at {core_yaml_path}")
    if not meta_csv_path.is_file():
        raise FileNotFoundError(f"CORE metadata CSV not found at {meta_csv_path}")

    file_sig = _compute_core_bundle_signature(core_yaml_path, meta_csv_path)
    frozen_filter = (
        frozenset(str(x) for x in task_filter) if task_filter is not None else None
    )
    tok_anchor = getattr(tokenizer, "enc", tokenizer)
    cache_key = (
        str(bundle_dir.resolve()),
        id(tok_anchor),
        int(getattr(tokenizer, "vocab_size", -1)),
        int(tokenizer.bos_token_id),
        int(max_per_task),
        max_seq_len,
        frozen_filter,
    )

    cached = _CORE_BENCHMARK_CACHE.get(cache_key)
    if cached is not None:
        _, cached_prep = cached
        if cached_prep.file_signature == file_sig:
            _CORE_BENCHMARK_CACHE.move_to_end(cache_key)
            return cached_prep
        del _CORE_BENCHMARK_CACHE[cache_key]

    prepared = prepare_core_benchmark(
        tokenizer,
        bundle_dir,
        max_per_task=max_per_task,
        max_seq_len=max_seq_len,
        task_filter=task_filter,
    )
    _CORE_BENCHMARK_CACHE[cache_key] = (tok_anchor, prepared)
    _CORE_BENCHMARK_CACHE.move_to_end(cache_key)
    while len(_CORE_BENCHMARK_CACHE) > _CORE_BENCHMARK_CACHE_MAX_ENTRIES:
        _CORE_BENCHMARK_CACHE.popitem(last=False)
    return prepared


@torch.no_grad()
def _evaluate_core_example(
    idx: int,
    *,
    model: nn.Module,
    tokenizer: LLMTokenizer,
    eval_data: list[dict[str, Any]],
    fewshot_pool: list[dict[str, Any]],
    device: torch.device,
    amp_ctx: contextlib.AbstractContextManager[Any],
    max_seq_len: int | None,
    task_type: str,
    num_fewshot: int,
    continuation_delimiter: str,
) -> bool:
    item = eval_data[idx]

    fewshot_examples: list[dict[str, Any]] = []
    if num_fewshot > 0 and len(fewshot_pool) > 1:
        rng = random.Random(1234 + idx)
        available = [i for i in range(len(fewshot_pool)) if i != idx]
        k = min(num_fewshot, len(available))
        fewshot_indices = rng.sample(available, k)
        fewshot_examples = [fewshot_pool[i] for i in fewshot_indices]

    if task_type == "multiple_choice":
        prompts = _render_prompts_mc(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = _batch_sequences_mc(tokenizer, prompts)
    elif task_type == "schema":
        prompts = _render_prompts_schema(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = _batch_sequences_schema(tokenizer, prompts)
    elif task_type == "language_modeling":
        prompts = _render_prompts_lm(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = _batch_sequences_lm(tokenizer, prompts)
    else:
        raise ValueError(f"Unsupported CORE task_type: {task_type!r}")

    tokens, start_idxs, end_idxs = _crop_to_max_seq_len(
        tokens,
        start_idxs,
        end_idxs,
        max_seq_len,
        bos_token_id=tokenizer.bos_token_id,
    )

    input_ids = _stack_sequences(tokens, tokenizer.bos_token_id).to(
        device=device,
        non_blocking=(device.type == "cuda"),
    )
    bsz, seq_len = input_ids.shape

    with amp_ctx:
        logits = _extract_logits(model, input_ids)

    if task_type == "language_modeling":
        si, ei = start_idxs[0], end_idxs[0]
        predictions = logits[0, si - 1 : ei - 1].argmax(dim=-1)
        actual = input_ids[0, si:ei]
        return bool(torch.all(predictions == actual).item())

    target_ids = torch.roll(input_ids, shifts=-1, dims=1)
    losses = F.cross_entropy(
        logits.float().reshape(bsz * seq_len, -1),
        target_ids.reshape(bsz * seq_len),
        reduction="none",
    ).view(bsz, seq_len)
    losses[:, -1] = float("nan")

    mean_losses = [
        float(losses[row_i, si - 1 : ei - 1].mean().item())
        for row_i, (si, ei) in enumerate(zip(start_idxs, end_idxs))
    ]
    pred_idx = mean_losses.index(min(mean_losses))
    return pred_idx == int(item["gold"])


def _build_grouped_prefix_plan(plan: PreparedCoreBenchmark) -> dict[str, Any]:
    """Partition `PreparedCoreBenchmark` into prefix-collapsed MC and item-grouped schema/LM buckets.

    Preserves within-item common-mode batch geometry (choices of an item are never split across
    different batches, and `COREv2` override slices are batched separately from `COREnc` slices)
    while collapsing shared 10-shot `multiple_choice` stems:
      1. `one_tok_passes`: 1-token shared-prefix MC items (`C` choices scored from 1 prefix pass).
      2. `multi_tok_passes`: multi-token shared-prefix MC items (`1` batched prefix KV prefill +
         short continuation branches with per-row `position_ids` & prefix-pad mask).
      3. `full_item_passes`: `schema`, `language_modeling`, and rare diff-cropped MC items with
         all choices of each item kept together in the same batch.
    """
    cached = plan._grouped_cache.get("v1")
    if cached is not None:
        return cached

    by_orig: dict[int, tuple[torch.Tensor, int, int]] = {}
    for k in range(plan.num_candidates):
        oc = plan.sorted_to_orig_cid[k]
        by_orig[oc] = (
            plan.sorted_seq_tensors[k],
            plan.sorted_starts[k],
            plan.sorted_ends[k],
        )

    passes: list[dict[str, Any]] = []
    for is_v2_pass in (False, True):
        one_tok_items: list[tuple[int, torch.Tensor, list[tuple[int, int]]]] = []
        multi_tok_items: list[
            tuple[int, torch.Tensor, list[tuple[int, torch.Tensor, int]]]
        ] = []
        full_item_groups: list[
            tuple[int, bool, list[tuple[int, torch.Tensor, int, int]]]
        ] = []

        for task in plan.tasks:
            if (task.v2_target_label is not None) != is_v2_pass:
                continue
            is_lm = task.task_type == "language_modeling"
            for gi in range(task.item_start, task.item_end):
                cs = plan.item_orig_cand_start[gi]
                ce = plan.item_orig_cand_end[gi]
                cands = [(cid, *by_orig[cid]) for cid in range(cs, ce)]
                if not cands:
                    continue
                if task.task_type == "multiple_choice" and len(cands) > 1:
                    p0 = cands[0][2]
                    same_pref = p0 >= 2 and all(
                        c[2] == p0 and torch.equal(c[1][:p0], cands[0][1][:p0])
                        for c in cands[1:]
                    )
                    if same_pref and all(c[3] - c[2] == 1 for c in cands):
                        one_tok_items.append(
                            (
                                p0,
                                cands[0][1][:p0],
                                [(c[0], int(c[1][p0].item())) for c in cands],
                            )
                        )
                        continue
                    if same_pref:
                        pm1 = p0 - 1
                        branches = [
                            (c[0], c[1][pm1 : c[3]], c[3] - p0) for c in cands
                        ]
                        multi_tok_items.append((pm1, cands[0][1][:pm1], branches))
                        continue

                max_l = max(int(c[1].numel()) for c in cands)
                full_item_groups.append((max_l, is_lm, cands))

        one_tok_items.sort(key=lambda row: row[0])
        multi_tok_items.sort(key=lambda row: row[0])
        full_item_groups.sort(key=lambda row: row[0])
        passes.append(
            {
                "one_tok": one_tok_items,
                "multi_tok": multi_tok_items,
                "full_groups": full_item_groups,
            }
        )

    built = {"passes": passes}
    plan._grouped_cache["v1"] = built
    return built


def _ensure_causal_pos_capacity(model: CausalTransformer, needed_len: int) -> None:
    if model.rope is not None:
        model.rope.ensure_capacity(needed_len)
    if model.input_pos is not None and hasattr(model.input_pos, "pe"):
        pe = getattr(model.input_pos, "pe")
        if isinstance(pe, torch.Tensor) and needed_len > pe.size(1):
            make_tbl = getattr(model.input_pos, "_make_table", None)
            if callable(make_tbl):
                model.input_pos.pe = make_tbl(  # type: ignore[assignment]
                    max(needed_len, pe.size(1) * 2),
                    model.cfg.d_model,
                    pe.device,
                )


def _get_causal_hidden_runner(
    model: CausalTransformer,
    *,
    use_compile: bool,
) -> Any:
    if not use_compile:
        return lambda ids: model(ids, return_pre_norm_hidden=True)
    cached = getattr(model, "_compiled_core_hidden_fn", None)
    if cached is None:
        def _fn(ids: torch.Tensor) -> torch.Tensor:
            return model(ids, return_pre_norm_hidden=True)

        cached = torch.compile(_fn, dynamic=True)
        setattr(model, "_compiled_core_hidden_fn", cached)
    return cached


def _evaluate_core_causal_prefix_branched(
    eval_model: CausalTransformer,
    plan: PreparedCoreBenchmark,
    *,
    dev: torch.device,
    amp_ctx: contextlib.AbstractContextManager[Any],
    eff_batch_size: int,
    eff_max_batch_tokens: int,
    compile_eval: bool | None,
    cand_losses: list[float],
    cand_lm_ok: list[bool],
) -> None:
    grouped = _build_grouped_prefix_plan(plan)
    pad_id = plan.bos_token_id
    non_blocking = dev.type == "cuda"
    pad_align = 32 if dev.type == "cuda" else 1
    pos_cap_limit = int(eval_model.cfg.max_seq_len)
    _ensure_causal_pos_capacity(
        eval_model,
        max(pos_cap_limit, plan.max_token_len + pad_align + 8),
    )

    n_kv_layers = int(eval_model.cfg.effective_layers)
    kv_bytes_per_tok = max(
        1,
        2
        * max(1, n_kv_layers)
        * int(eval_model.cfg.effective_kv_heads)
        * int(eval_model.cfg.head_dim)
        * 2,
    )
    kv_budget_bytes = 512 * 1024 * 1024
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            free_b, total_b = torch.cuda.mem_get_info(dev)
            kv_budget_bytes = max(
                96 * 1024 * 1024,
                min(768 * 1024 * 1024, int(free_b * 0.22)),
            )
            if free_b < 6 * (1024**3):
                eff_batch_size = min(eff_batch_size, 16)
                eff_max_batch_tokens = min(eff_max_batch_tokens, 8_192)
            elif total_b <= 26 * (1024**3):
                eff_batch_size = min(eff_batch_size, 32)
                eff_max_batch_tokens = min(eff_max_batch_tokens, 16_384)
        except Exception:
            pass

    use_compile = bool(compile_eval) and dev.type == "cuda"
    compiled_runner = (
        _get_causal_hidden_runner(eval_model, use_compile=True)
        if use_compile
        else None
    )

    def hidden_fn(ids: torch.Tensor) -> torch.Tensor:
        nonlocal compiled_runner
        if compiled_runner is not None:
            try:
                return compiled_runner(ids)
            except Exception:
                compiled_runner = None
        return eval_model(ids, return_pre_norm_hidden=True)

    def _pad_batch(seqs: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(seqs) == 1:
            padded = seqs[0].unsqueeze(0)
        else:
            padded = torch.nn.utils.rnn.pad_sequence(
                list(seqs),
                batch_first=True,
                padding_value=pad_id,
            )
        if pad_align > 1:
            max_cap = eval_model.cfg.max_seq_len
            cur_t = padded.size(1)
            rem = (-cur_t) % pad_align
            if rem > 0 and (
                eval_model.cfg.pos_encoding == "rope" or cur_t + rem <= max_cap
            ):
                padded = F.pad(padded, (0, rem), value=pad_id)
        return padded

    for p_slice in grouped["passes"]:
        # 1. Single-token shared-prefix MC: 1 forward pass scores all C choices at position P - 1
        one_tok_items = p_slice["one_tok"]
        idx = 0
        n_one = len(one_tok_items)
        while idx < n_one:
            end = idx + 1
            lim = min(n_one, idx + eff_batch_size)
            while (
                end < lim
                and (end + 1 - idx) * one_tok_items[end][0] <= eff_max_batch_tokens
            ):
                end += 1
            inp = _pad_batch([one_tok_items[k][1] for k in range(idx, end)]).to(
                device=dev,
                non_blocking=non_blocking,
            )
            cols_idx = torch.tensor(
                [one_tok_items[k][0] - 1 for k in range(idx, end)],
                dtype=torch.long,
                device=dev,
            )
            rows_idx = torch.arange(end - idx, dtype=torch.long, device=dev)
            with amp_ctx:
                hidden = hidden_fn(inp)
                h_last = hidden[rows_idx, cols_idx]
                logits_last = eval_model.lm_head(eval_model.final_norm(h_last))
            nll_rows = -F.log_softmax(logits_last.float(), dim=-1).cpu()
            for row_k, item_k in enumerate(range(idx, end)):
                row_nll = nll_rows[row_k]
                for cid, tgt_tok in one_tok_items[item_k][2]:
                    cand_losses[cid] = float(row_nll[tgt_tok].item())
            idx = end

        # 2. Multi-token shared-prefix MC: batched prefix KV prefill + per-row position_ids branching
        multi_tok_items = p_slice["multi_tok"]
        idx = 0
        n_multi = len(multi_tok_items)
        max_pref_batch = max(1, min(16, eff_batch_size // 4 if eff_batch_size >= 4 else eff_batch_size))
        while idx < n_multi:
            end = idx
            total_branches = 0
            max_pm1 = 0
            while end < min(n_multi, idx + max_pref_batch):
                cand_pm1, _, cand_br = multi_tok_items[end]
                next_branches = total_branches + len(cand_br)
                next_pm1 = max(max_pm1, cand_pm1)
                if end > idx and (
                    next_branches > eff_batch_size
                    or (end + 1 - idx) * next_pm1 > eff_max_batch_tokens
                    or next_branches * max(1, next_pm1) * kv_bytes_per_tok > kv_budget_bytes
                ):
                    break
                total_branches = next_branches
                max_pm1 = next_pm1
                end += 1

            sub_items = multi_tok_items[idx:end]
            pref_cpu = (
                sub_items[0][1].unsqueeze(0)
                if len(sub_items) == 1
                else torch.nn.utils.rnn.pad_sequence(
                    [it[1] for it in sub_items],
                    batch_first=True,
                    padding_value=pad_id,
                )
            )
            pref_inp = pref_cpu.to(device=dev, non_blocking=non_blocking)
            actual_max_pm1 = int(pref_inp.size(1))

            rep_parents: list[int] = []
            parent_pm1_list: list[int] = []
            branch_seqs: list[torch.Tensor] = []
            branch_meta: list[tuple[int, int]] = []
            for p_i, (pm1_val, _, branches) in enumerate(sub_items):
                for cid, b_seq, c_len in branches:
                    rep_parents.append(p_i)
                    parent_pm1_list.append(pm1_val)
                    branch_seqs.append(b_seq)
                    branch_meta.append((cid, c_len))

            br_cpu = (
                branch_seqs[0].unsqueeze(0)
                if len(branch_seqs) == 1
                else torch.nn.utils.rnn.pad_sequence(
                    branch_seqs,
                    batch_first=True,
                    padding_value=pad_id,
                )
            )
            br_inp = br_cpu.to(device=dev, non_blocking=non_blocking)
            m_br, max_bl = int(br_inp.size(0)), int(br_inp.size(1))
            rep_idx_t = torch.tensor(rep_parents, dtype=torch.long, device=dev)
            pm1_vec = torch.tensor(parent_pm1_list, dtype=torch.long, device=dev)

            pos_ids = pm1_vec[:, None] + torch.arange(max_bl, dtype=torch.long, device=dev)[None, :]
            if eval_model.cfg.pos_encoding != "rope":
                pos_ids = pos_ids.clamp_max(pos_cap_limit - 1)

            pref_valid = (
                torch.arange(actual_max_pm1, device=dev)[None, :] < pm1_vec[:, None]
            ).unsqueeze(1).expand(m_br, max_bl, actual_max_pm1)
            br_causal = (
                torch.tril(torch.ones((max_bl, max_bl), dtype=torch.bool, device=dev))
                .unsqueeze(0)
                .expand(m_br, max_bl, max_bl)
            )
            mask_ov = torch.cat([pref_valid, br_causal], dim=-1).unsqueeze(1)

            with amp_ctx:
                pref_out = eval_model(pref_inp, use_cache=True, return_logits=False)
                assert pref_out.cache is not None
                pref_cache = pref_out.cache
                del pref_out

            max_br_chunk = max(
                1,
                min(
                    m_br,
                    kv_budget_bytes // max(1, actual_max_pm1 * kv_bytes_per_tok),
                ),
            )
            for br_s in range(0, m_br, max_br_chunk):
                br_e = min(m_br, br_s + max_br_chunk)
                with amp_ctx:
                    br_cache = pref_cache.reorder_beams(rep_idx_t[br_s:br_e])
                    h_br = eval_model(
                        br_inp[br_s:br_e],
                        cache=br_cache,
                        use_cache=False,
                        return_pre_norm_hidden=True,
                        position_ids=pos_ids[br_s:br_e],
                        attn_mask_override=mask_ov[br_s:br_e],
                    )
                    del br_cache
                    logits_br = eval_model.lm_head(eval_model.final_norm(h_br[:, :-1, :]))
                    del h_br

                ce_br = (
                    F.cross_entropy(
                        logits_br.float().reshape(-1, logits_br.size(-1)),
                        br_inp[br_s:br_e, 1:].reshape(-1),
                        reduction="none",
                    )
                    .view(br_e - br_s, max_bl - 1)
                    .cpu()
                )
                del logits_br
                for local_i, r_i in enumerate(range(br_s, br_e)):
                    cid, c_len = branch_meta[r_i]
                    if c_len == 1:
                        cand_losses[cid] = float(ce_br[local_i, 0].item())
                    else:
                        cand_losses[cid] = float(ce_br[local_i, :c_len].mean().item())
            del pref_cache
            idx = end

        # 3. Item-grouped schema, language_modeling, and diff-cropped MC (choices stay together)
        full_groups = p_slice["full_groups"]
        idx = 0
        n_full = len(full_groups)
        while idx < n_full:
            batch_cands: list[tuple[bool, int, torch.Tensor, int, int]] = []
            max_l = 0
            end = idx
            while end < n_full:
                g_len, g_lm, g_cands = full_groups[end]
                next_cnt = len(batch_cands) + len(g_cands)
                next_max = max(max_l, g_len)
                if batch_cands and (
                    next_cnt > eff_batch_size
                    or next_cnt * next_max > eff_max_batch_tokens
                ):
                    break
                for cid, seq_t, si, ei in g_cands:
                    batch_cands.append((g_lm, cid, seq_t, si, ei))
                max_l = next_max
                end += 1

            inp = _pad_batch([c[2] for c in batch_cands]).to(
                device=dev,
                non_blocking=non_blocking,
            )
            padded_l = int(inp.size(1))
            flat_pos_list: list[int] = []
            flat_tgt_list: list[int] = []
            spans: list[tuple[bool, int, int, int]] = []
            has_lm = False
            has_mc = False
            for r_i, (g_lm, cid, seq_t, si, ei) in enumerate(batch_cands):
                if g_lm:
                    has_lm = True
                else:
                    has_mc = True
                s0 = len(flat_pos_list)
                base_off = r_i * padded_l
                flat_pos_list.extend(range(base_off + si - 1, base_off + ei - 1))
                flat_tgt_list.extend(seq_t[si:ei].tolist())
                spans.append((g_lm, cid, s0, len(flat_pos_list)))

            flat_pos = torch.tensor(flat_pos_list, dtype=torch.long, device=dev)
            flat_targets = torch.tensor(flat_tgt_list, dtype=torch.long, device=dev)
            with amp_ctx:
                hidden = hidden_fn(inp)
                flat_h = hidden.reshape(-1, hidden.size(-1)).index_select(0, flat_pos)
                logits_cont = eval_model.lm_head(eval_model.final_norm(flat_h))

            matches_list: list[bool] | None = None
            if has_lm:
                matches_list = (logits_cont.argmax(dim=-1) == flat_targets).tolist()
            losses_cpu: torch.Tensor | None = None
            losses_list: list[float] | None = None
            if has_mc:
                losses_cpu = F.cross_entropy(
                    logits_cont.float(),
                    flat_targets,
                    reduction="none",
                ).cpu()
                losses_list = losses_cpu.tolist()

            for g_lm, cid, s0, s1 in spans:
                if g_lm:
                    assert matches_list is not None
                    cand_lm_ok[cid] = all(matches_list[s0:s1])
                else:
                    assert losses_cpu is not None and losses_list is not None
                    if s1 - s0 == 1:
                        cand_losses[cid] = float(losses_list[s0])
                    else:
                        cand_losses[cid] = float(losses_cpu[s0:s1].mean().item())
            idx = end


@torch.no_grad()
def evaluate_core_benchmark(
    model: nn.Module,
    tokenizer: LLMTokenizer,
    eval_bundle_dir: str | Path,
    *,
    device: torch.device | str,
    precision: str = "bf16",
    max_per_task: int = 100,
    task_filter: set[str] | None = None,
    batch_size: int | None = None,
    max_batch_tokens: int = 32_768,
    prepared: PreparedCoreBenchmark | None = None,
    compile_eval: bool | None = None,
) -> CoreEvalResult:
    """Evaluate the 22-task DCLM `CORE` ICL benchmark with GPT-2 / `nanochat` prompt parity."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    max_seq_len = _resolve_model_max_seq_len(model)

    eff_batch_size = (
        int(batch_size)
        if batch_size is not None
        else (64 if dev.type == "cuda" else 32)
    )
    if eff_batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {eff_batch_size}")
    eff_max_batch_tokens = max(1, int(max_batch_tokens))

    if prepared is None:
        plan = _get_or_prepare_core_benchmark(
            tokenizer,
            eval_bundle_dir,
            max_per_task=max_per_task,
            max_seq_len=max_seq_len,
            task_filter=task_filter,
        )
    else:
        requested_filter = (
            frozenset(str(x) for x in task_filter)
            if task_filter is not None
            else None
        )
        if requested_filter is not None and prepared.task_filter != requested_filter:
            plan = _get_or_prepare_core_benchmark(
                tokenizer,
                eval_bundle_dir,
                max_per_task=max_per_task,
                max_seq_len=max_seq_len,
                task_filter=task_filter,
            )
        elif (
            max_seq_len is not None
            and max_seq_len >= 3
            and (prepared.max_seq_len is None or prepared.max_seq_len > max_seq_len)
            and prepared.max_token_len > max_seq_len
        ):
            plan = prepared.cropped_to(max_seq_len)
        else:
            plan = prepared

    # Unwrap compiled model if present to avoid dynamic-shape recompilation across 22 tasks.
    eval_model: nn.Module = getattr(model, "_orig_mod", model)
    was_training = bool(getattr(eval_model, "training", False))
    if was_training and callable(getattr(eval_model, "eval", None)):
        eval_model.eval()

    amp_ctx = _autocast_context(dev, precision, model=eval_model)
    use_sparse_head = _supports_sparse_lm_head(eval_model)
    non_blocking = dev.type == "cuda"

    num_cands = plan.num_candidates
    cand_losses: list[float] = [0.0] * num_cands
    cand_lm_ok: list[bool] = [False] * num_cands

    seq_lens = plan.sorted_seq_lens
    tok_offsets = plan.sorted_token_offsets
    seq_tensors = plan.sorted_seq_tensors
    token_pool = plan.token_pool
    pad_id = plan.bos_token_id
    cont_offsets = plan.cand_cont_offsets
    cont_cands = plan.cont_cand_indices
    cont_cols = plan.cont_col_indices
    cont_targets = plan.cont_targets
    sorted_is_lm = plan.sorted_is_lm
    sorted_to_orig = plan.sorted_to_orig_cid

    try:
        if isinstance(eval_model, CausalTransformer):
            _evaluate_core_causal_prefix_branched(
                eval_model,
                plan,
                dev=dev,
                amp_ctx=amp_ctx,
                eff_batch_size=eff_batch_size,
                eff_max_batch_tokens=eff_max_batch_tokens,
                compile_eval=compile_eval,
                cand_losses=cand_losses,
                cand_lm_ok=cand_lm_ok,
            )
        else:
            b_start = 0
            while b_start < num_cands:
                limit = min(num_cands, b_start + eff_batch_size)
                b_end = b_start + 1
                while b_end < limit:
                    if (b_end + 1 - b_start) * seq_lens[b_end] > eff_max_batch_tokens:
                        break
                    b_end += 1

                bsz = b_end - b_start
                max_len = seq_lens[b_end - 1]
                if bsz == 1:
                    batch_cpu = seq_tensors[b_start].unsqueeze(0)
                elif seq_lens[b_start] == max_len:
                    batch_cpu = token_pool[tok_offsets[b_start] : tok_offsets[b_end]].view(
                        bsz, max_len
                    )
                else:
                    batch_cpu = torch.nn.utils.rnn.pad_sequence(
                        seq_tensors[b_start:b_end],
                        batch_first=True,
                        padding_value=pad_id,
                    )
                input_ids = batch_cpu.to(device=dev, non_blocking=non_blocking)

                c_off0 = cont_offsets[b_start]
                c_off1 = cont_offsets[b_end]
                batch_rows = cont_cands[c_off0:c_off1] - b_start
                batch_cols = cont_cols[c_off0:c_off1]
                flat_pos = (batch_rows * max_len + batch_cols).to(
                    device=dev, non_blocking=non_blocking
                )
                flat_targets = cont_targets[c_off0:c_off1].to(
                    device=dev, non_blocking=non_blocking
                )

                with amp_ctx:
                    if use_sparse_head:
                        hidden = eval_model(input_ids, return_pre_norm_hidden=True)
                        flat_h = hidden.reshape(-1, hidden.size(-1)).index_select(
                            0, flat_pos
                        )
                        logits_cont = eval_model.lm_head(eval_model.final_norm(flat_h))
                    else:
                        full_logits = _extract_logits(eval_model, input_ids)
                        logits_cont = full_logits.reshape(
                            -1, full_logits.size(-1)
                        ).index_select(0, flat_pos)

                has_lm = False
                has_mc = False
                for k in range(b_start, b_end):
                    if sorted_is_lm[k]:
                        has_lm = True
                    else:
                        has_mc = True
                    if has_lm and has_mc:
                        break

                matches_list: list[bool] | None = None
                if has_lm:
                    matches_list = (logits_cont.argmax(dim=-1) == flat_targets).tolist()

                token_losses_cpu: torch.Tensor | None = None
                token_losses_list: list[float] | None = None
                if has_mc:
                    token_losses_cpu = F.cross_entropy(
                        logits_cont.float(),
                        flat_targets,
                        reduction="none",
                    ).cpu()
                    token_losses_list = token_losses_cpu.tolist()

                for k in range(b_start, b_end):
                    orig_cid = sorted_to_orig[k]
                    rel_s = cont_offsets[k] - c_off0
                    rel_e = cont_offsets[k + 1] - c_off0
                    if sorted_is_lm[k]:
                        assert matches_list is not None
                        cand_lm_ok[orig_cid] = all(matches_list[rel_s:rel_e])
                    else:
                        assert token_losses_cpu is not None and token_losses_list is not None
                        if rel_e - rel_s == 1:
                            cand_losses[orig_cid] = float(token_losses_list[rel_s])
                        else:
                            cand_losses[cid_k := orig_cid] = float(
                                token_losses_cpu[rel_s:rel_e].mean().item()
                            )

                b_start = b_end

        results: dict[str, float] = {}
        centered_results: dict[str, float] = {}
        used_baselines: dict[str, float] = {}
        v2_overrides: dict[str, tuple[float, float, float]] = {}

        item_gold = plan.item_gold
        item_c_start = plan.item_orig_cand_start
        item_c_end = plan.item_orig_cand_end

        for task in plan.tasks:
            if task.num_items == 0:
                accuracy = 0.0
            elif task.task_type == "language_modeling":
                correct = sum(
                    1
                    for g_item in range(task.item_start, task.item_end)
                    if cand_lm_ok[item_c_start[g_item]]
                )
                accuracy = correct / task.num_items
            else:
                correct = 0
                for g_item in range(task.item_start, task.item_end):
                    mean_losses = cand_losses[item_c_start[g_item] : item_c_end[g_item]]
                    pred_idx = mean_losses.index(min(mean_losses))
                    if pred_idx == item_gold[g_item]:
                        correct += 1
                accuracy = correct / task.num_items

            baseline_pct = task.random_baseline
            denom = 1.0 - 0.01 * baseline_pct
            centered = (accuracy - 0.01 * baseline_pct) / denom if denom > 0.0 else 0.0

            if task.v2_target_label is not None:
                v2_overrides[task.v2_target_label] = (
                    float(accuracy),
                    float(centered),
                    float(baseline_pct),
                )
                continue

            results[task.label] = float(accuracy)
            centered_results[task.label] = float(centered)
            used_baselines[task.label] = float(baseline_pct)

        v2_results = dict(results)
        v2_centered_results = dict(centered_results)
        v2_random_baselines = dict(used_baselines)
        for target_label, (v2_acc, v2_cent, v2_base) in v2_overrides.items():
            if target_label in v2_results:
                v2_results[target_label] = v2_acc
                v2_centered_results[target_label] = v2_cent
                v2_random_baselines[target_label] = v2_base

        core_nc_metric = float(sum(centered_results.values()) / len(centered_results))
        core_v2_metric = float(
            sum(v2_centered_results.values()) / len(v2_centered_results)
        )

        elapsed_sec = time.perf_counter() - t0
        return CoreEvalResult(
            core_metric=core_nc_metric,
            results=results,
            centered_results=centered_results,
            random_baselines=used_baselines,
            elapsed_sec=float(elapsed_sec),
            max_per_task=int(plan.max_per_task),
            core_nc_metric=core_nc_metric,
            core_v2_metric=core_v2_metric,
            v2_results=v2_results,
            v2_centered_results=v2_centered_results,
            v2_random_baselines=v2_random_baselines,
        )
    finally:
        if was_training and callable(getattr(eval_model, "train", None)):
            eval_model.train()


def _greedy_generate_batch(
    model: Any,
    prompt_ids_list: list[list[int]],
    *,
    max_new_tokens: int,
    eos_id: int,
    max_seq_len: int | None,
    device: torch.device,
    amp_ctx: contextlib.AbstractContextManager[Any],
) -> list[list[int]]:
    """Generate greedy continuations via `model.generate_batch`, `model.generate`, or forward loop."""
    if not prompt_ids_list or max_new_tokens <= 0:
        return [list(p) for p in prompt_ids_list]

    target_model = getattr(model, "_orig_mod", model)

    eff_prompts: list[list[int]] = []
    for p in prompt_ids_list:
        if max_seq_len is not None and len(p) + max_new_tokens > max_seq_len:
            keep = max(1, max_seq_len - max_new_tokens)
            eff_prompts.append(p[-keep:])
        else:
            eff_prompts.append(list(p))

    gen_batch_fn = getattr(target_model, "generate_batch", None)
    if callable(gen_batch_fn):
        sig = inspect.signature(gen_batch_fn)
        params = sig.parameters
        accepts_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        kwargs: dict[str, Any] = {}
        if "max_new_tokens" in params or accepts_kwargs:
            kwargs["max_new_tokens"] = max_new_tokens
        elif "max_tokens" in params:
            kwargs["max_tokens"] = max_new_tokens
        if "temperature" in params or accepts_kwargs:
            kwargs["temperature"] = 0.0
        if "eos_id" in params:
            kwargs["eos_id"] = eos_id
        with amp_ctx:
            raw_out = gen_batch_fn(eff_prompts, **kwargs)
        if isinstance(raw_out, tuple):
            raw_out = raw_out[0]
        return [
            [int(tok) for tok in (seq.tolist() if isinstance(seq, torch.Tensor) else seq)]
            for seq in raw_out
        ]

    gen_fn = getattr(target_model, "generate", None)
    if callable(gen_fn):
        sig = inspect.signature(gen_fn)
        params = sig.parameters
        accepts_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        kwargs = {}
        if "max_new_tokens" in params or accepts_kwargs:
            kwargs["max_new_tokens"] = max_new_tokens
        elif "max_tokens" in params:
            kwargs["max_tokens"] = max_new_tokens
        if "temperature" in params or accepts_kwargs:
            kwargs["temperature"] = 0.0
        if "eos_id" in params:
            kwargs["eos_id"] = eos_id

        outputs: list[list[int]] = []
        for p in eff_prompts:
            with amp_ctx:
                try:
                    seq_out = gen_fn(p, **kwargs)
                except TypeError:
                    inp_t = torch.tensor([p], dtype=torch.long, device=device)
                    seq_out = gen_fn(inp_t, **kwargs)
            if isinstance(seq_out, torch.Tensor):
                flat = seq_out[0].tolist() if seq_out.ndim == 2 else seq_out.tolist()
                outputs.append([int(x) for x in flat])
            else:
                outputs.append([int(x) for x in seq_out])
        return outputs

    # Pure forward-pass greedy fallback for minimal test/custom nn.Modules without .generate().
    outputs = []
    for p in eff_prompts:
        seq = list(p)
        for _ in range(max_new_tokens):
            window = seq[-max_seq_len:] if (max_seq_len is not None and len(seq) > max_seq_len) else seq
            inp = torch.tensor([window], dtype=torch.long, device=device)
            with amp_ctx:
                logits = _extract_logits(target_model, inp)
            next_id = int(logits[0, -1, :].argmax(dim=-1).item())
            if next_id == eos_id:
                break
            seq.append(next_id)
        outputs.append(seq)
    return outputs


@torch.no_grad()
def evaluate_canary_completions(
    model: Any,
    tokenizer: LLMTokenizer,
    canary_prompts: list[dict[str, Any]],
    *,
    max_new_tokens: int = 24,
    device: torch.device | str,
    precision: str = "bf16",
) -> dict[str, Any]:
    """Run greedy base-model completion probes and compute overall + per-category mastery %."""
    specs = resolve_llm_canaries(canary_prompts)
    if not specs:
        return {
            "samples": [],
            "passed_count": 0,
            "total_count": 0,
            "mastery_pct": 0.0,
            "category_scores": {},
        }

    dev = torch.device(device)
    target_model = getattr(model, "_orig_mod", model)
    was_training = bool(getattr(target_model, "training", False))
    if was_training and hasattr(target_model, "eval"):
        target_model.eval()

    try:
        max_seq_len = _resolve_model_max_seq_len(model)
        amp_ctx = _autocast_context(dev, precision, model=target_model)
        bos_id = tokenizer.bos_token_id

        prompt_texts = [str(s["prompt"]) for s in specs]
        prompt_ids_list: list[list[int]] = tokenizer.encode(prompt_texts, prepend_bos=True)

        # Track the exact cropped prompt passed into generation so prefix stripping stays exact.
        effective_prompts: list[list[int]] = []
        for p in prompt_ids_list:
            if max_seq_len is not None and len(p) + max_new_tokens > max_seq_len:
                keep = max(1, max_seq_len - max_new_tokens)
                effective_prompts.append(p[-keep:])
            else:
                effective_prompts.append(list(p))

        generated_seqs = _greedy_generate_batch(
            model,
            prompt_ids_list,
            max_new_tokens=int(max_new_tokens),
            eos_id=bos_id,
            max_seq_len=max_seq_len,
            device=dev,
            amp_ctx=amp_ctx,
        )

        samples: list[dict[str, Any]] = []
        cat_totals: dict[str, int] = {}
        cat_passed: dict[str, int] = {}
        passed_count = 0

        for spec, orig_prompt_ids, eff_prompt_ids, gen_seq in zip(
            specs, prompt_ids_list, effective_prompts, generated_seqs
        ):
            if len(gen_seq) >= len(eff_prompt_ids) and gen_seq[: len(eff_prompt_ids)] == eff_prompt_ids:
                cont_ids = gen_seq[len(eff_prompt_ids) :]
            elif len(gen_seq) >= len(orig_prompt_ids) and gen_seq[: len(orig_prompt_ids)] == orig_prompt_ids:
                cont_ids = gen_seq[len(orig_prompt_ids) :]
            else:
                cont_ids = list(gen_seq)

            if bos_id in cont_ids:
                cont_ids = cont_ids[: cont_ids.index(bos_id)]

            raw_continuation = tokenizer.decode(cont_ids)
            completion = raw_continuation.strip()
            prompt_str = str(spec["prompt"])
            # Decode full sequence without leading <|bos|>
            non_bos_prompt_ids = orig_prompt_ids[1:] if (orig_prompt_ids and orig_prompt_ids[0] == bos_id) else orig_prompt_ids
            full_text = tokenizer.decode([*non_bos_prompt_ids, *cont_ids]).strip()

            expected_list = [str(x) for x in spec.get("expected", [])]
            if expected_list or spec.get("pattern"):
                from polyglot.llm.reporting import score_canary_spec

                passed = score_canary_spec(raw_continuation, spec)
            else:
                passed = bool(completion)

            if passed:
                passed_count += 1
            cat = str(spec.get("category", "General"))
            cat_totals[cat] = cat_totals.get(cat, 0) + 1
            cat_passed[cat] = cat_passed.get(cat, 0) + (1 if passed else 0)

            samples.append(
                {
                    "id": str(spec["id"]),
                    "category": cat,
                    "prompt": prompt_str,
                    "completion": completion,
                    "full_text": full_text,
                    "passed": bool(passed),
                    "expected": expected_list,
                }
            )

        total_count = len(samples)
        mastery_pct = round(100.0 * passed_count / total_count, 2) if total_count > 0 else 0.0
        category_scores = {
            cat: round(100.0 * cat_passed[cat] / total, 2)
            for cat, total in cat_totals.items()
            if total > 0
        }

        return {
            "samples": samples,
            "passed_count": int(passed_count),
            "total_count": int(total_count),
            "mastery_pct": float(mastery_pct),
            "category_scores": category_scores,
        }
    finally:
        if was_training and hasattr(target_model, "train"):
            target_model.train()
