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

from collections.abc import Iterable, Sequence
import contextlib
import csv
from dataclasses import dataclass
import inspect
import json
import math
from pathlib import Path
import random
import time
from typing import Any

from jinja2 import Template
import torch
import torch.nn as nn
import torch.nn.functional as F

from polyglot.llm.config import resolve_llm_canaries
from polyglot.llm.tokenizer import LLMTokenizer

__all__ = [
    "LossBPBResult",
    "evaluate_nll_and_bpb",
    "CoreEvalResult",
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
    """DCLM 22-task `CORE` In-Context Learning benchmark summary."""

    core_metric: float
    results: dict[str, float]
    centered_results: dict[str, float]
    random_baselines: dict[str, float]
    elapsed_sec: float
    max_per_task: int


def _autocast_context(device: torch.device, precision: str) -> contextlib.AbstractContextManager[Any]:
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

        amp_ctx = _autocast_context(dev, precision)
        for batch_idx, batch in enumerate(batches):
            if max_batches is not None and batch_idx >= max_batches:
                break
            x_raw, y_raw = batch[0], batch[1]
            x = x_raw.to(device=dev, dtype=torch.long, non_blocking=(dev.type == "cuda"))
            y = y_raw.to(device=dev, dtype=torch.long, non_blocking=(dev.type == "cuda"))

            with amp_ctx:
                logits = _extract_logits(model, x)

            vocab_size = int(logits.size(-1))
            flat_logits_fp32 = logits.float().reshape(-1, vocab_size)
            flat_y = y.reshape(-1)
            valid_mask = flat_y >= 0
            num_valid = int(valid_mask.sum().item())
            if num_valid == 0:
                continue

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

            if fit_temperature and sampled_count < max_temperature_tokens:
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
) -> CoreEvalResult:
    """Evaluate the 22-task DCLM `CORE` ICL benchmark with GPT-2 / `nanochat` prompt parity."""
    import yaml

    t0 = time.perf_counter()
    dev = torch.device(device)
    bundle_dir = Path(eval_bundle_dir)
    core_yaml_path = bundle_dir / "core.yaml"
    meta_csv_path = bundle_dir / "eval_meta_data.csv"
    data_base_dir = bundle_dir / "eval_data"

    if not core_yaml_path.is_file():
        raise FileNotFoundError(f"CORE config not found at {core_yaml_path}")
    if not meta_csv_path.is_file():
        raise FileNotFoundError(f"CORE metadata CSV not found at {meta_csv_path}")

    raw_cfg = yaml.safe_load(core_yaml_path.read_text(encoding="utf-8")) or {}
    all_tasks: list[dict[str, Any]] = list(raw_cfg.get("icl_tasks", []))
    if task_filter is not None:
        tasks = [t for t in all_tasks if str(t.get("label")) in task_filter]
        if not tasks:
            raise ValueError(
                f"task_filter {sorted(task_filter)} matched zero tasks in {core_yaml_path}."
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

    # Unwrap compiled model if present to avoid dynamic-shape recompilation across 22 tasks.
    eval_model: nn.Module = getattr(model, "_orig_mod", model)
    was_training = eval_model.training
    if was_training:
        eval_model.eval()

    max_seq_len = _resolve_model_max_seq_len(model)
    amp_ctx = _autocast_context(dev, precision)

    results: dict[str, float] = {}
    centered_results: dict[str, float] = {}
    used_baselines: dict[str, float] = {}

    try:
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

            if max_per_task > 0:
                eval_data = full_data[:max_per_task]
            else:
                eval_data = full_data

            # Preserve exact nanochat subsampled pool when len(eval_data) > num_fewshot,
            # while falling back to full_data when max_per_task <= num_fewshot (e.g. smoke tests).
            fewshot_pool = eval_data if len(eval_data) > num_fewshot else full_data

            if not eval_data:
                accuracy = 0.0
            else:
                correct = sum(
                    1
                    for idx in range(len(eval_data))
                    if _evaluate_core_example(
                        idx,
                        model=eval_model,
                        tokenizer=tokenizer,
                        eval_data=eval_data,
                        fewshot_pool=fewshot_pool,
                        device=dev,
                        amp_ctx=amp_ctx,
                        max_seq_len=max_seq_len,
                        task_type=task_type,
                        num_fewshot=num_fewshot,
                        continuation_delimiter=continuation_delimiter,
                    )
                )
                accuracy = correct / len(eval_data)

            baseline_pct = random_baselines_all.get(label, 0.0)
            denom = 1.0 - 0.01 * baseline_pct
            centered = (accuracy - 0.01 * baseline_pct) / denom if denom > 0.0 else 0.0

            results[label] = float(accuracy)
            centered_results[label] = float(centered)
            used_baselines[label] = float(baseline_pct)

        core_metric = sum(centered_results.values()) / len(centered_results)
        elapsed_sec = time.perf_counter() - t0
        return CoreEvalResult(
            core_metric=float(core_metric),
            results=results,
            centered_results=centered_results,
            random_baselines=used_baselines,
            elapsed_sec=float(elapsed_sec),
            max_per_task=int(max_per_task),
        )
    finally:
        if was_training:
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
        amp_ctx = _autocast_context(dev, precision)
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
