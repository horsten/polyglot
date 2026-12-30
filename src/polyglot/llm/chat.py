"""KV-cached streaming chat engine, AST-safe Python calculator tool, and `ChatCORE` benchmark.

Provides:
  - `use_calculator`: thread-safe, AST-whitelisted, deadline-bounded arithmetic & string `.count()`
    evaluator (`<= 2.0s`, zero `eval()`/`signal.alarm`, safe inside HTTP background worker threads).
  - `LLMChatEngine`: KV-cached autoregressive generator and UTF-8-safe incremental streamer over
    `CausalTransformer` (including `n_loops >= 2` Picard-looped models) with live
    `<|python_start|>...<|python_end|><|output_start|>...<|output_end|>` tool injection and
    BOS-preserving context-window overflow truncation.
  - `evaluate_chatcore`: `1:1` `nanochat`-comparable `ChatCORE` benchmark evaluating categorical
    (`ARC-Easy`, `ARC-Challenge`, `MMLU`) and generative (`GSM8K`, `SpellingBee`, `HumanEval`)
    tasks with centered accuracy scoring.
"""

from __future__ import annotations

import ast
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
import inspect
import math
from pathlib import Path
import re
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from polyglot.config import PrecisionType
from polyglot.hardware import get_autocast_context, resolve_device
from polyglot.llm.config import LLMModelConfig
from polyglot.llm.sft import (
    ARC,
    GSM8K,
    HumanEval,
    MMLU,
    SpellingBee,
    Task,
)
from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.model.causal import CausalCache, CausalTransformer
from polyglot.storage import default_sft_cache_dir

__all__ = [
    "CHATCORE_ALL_TASKS",
    "CHATCORE_CATEGORICAL_TASKS",
    "CHATCORE_BASELINES",
    "ChatCoreEvalResult",
    "build_default_chatcore_task",
    "format_model_arch_summary",
    "use_calculator",
    "LLMChatEngine",
    "run_categorical_eval",
    "run_generative_eval",
    "evaluate_chatcore",
]

CHATCORE_ALL_TASKS: tuple[str, ...] = (
    "ARC-Easy",
    "ARC-Challenge",
    "MMLU",
    "GSM8K",
    "HumanEval",
    "SpellingBee",
)
CHATCORE_CATEGORICAL_TASKS: frozenset[str] = frozenset(
    {"ARC-Easy", "ARC-Challenge", "MMLU"}
)
CHATCORE_BASELINES: dict[str, float] = {
    "ARC-Easy": 0.25,
    "ARC-Challenge": 0.25,
    "MMLU": 0.25,
    "GSM8K": 0.0,
    "HumanEval": 0.0,
    "SpellingBee": 0.0,
}

_DIGIT_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")
_MAX_AST_NODES = 128
_MAX_INT_LITERAL = 10**18
_MAX_NUMERIC_RESULT = 10**30


class _UnsafeCalculatorExpr(Exception):
    """Raised internally when an expression violates calculator AST or bound constraints."""


def _eval_calc_ast(
    node: ast.AST,
    *,
    deadline: float,
    max_str_len: int,
) -> int | float:
    if time.monotonic() > deadline:
        raise _UnsafeCalculatorExpr("Calculator deadline exceeded.")

    if isinstance(node, ast.Expression):
        return _eval_calc_ast(node.body, deadline=deadline, max_str_len=max_str_len)

    if isinstance(node, ast.Constant):
        val = node.value
        # Reject bool explicitly because isinstance(True, int) is True in Python.
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise _UnsafeCalculatorExpr(f"Unsupported constant type: {type(val).__name__}")
        if isinstance(val, int) and abs(val) > _MAX_INT_LITERAL:
            raise _UnsafeCalculatorExpr("Integer literal exceeds safety bound.")
        if isinstance(val, float) and not math.isfinite(val):
            raise _UnsafeCalculatorExpr("Non-finite float literal.")
        return val

    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            raise _UnsafeCalculatorExpr(f"Unsupported unary operator: {type(node.op).__name__}")
        operand = _eval_calc_ast(node.operand, deadline=deadline, max_str_len=max_str_len)
        res = +operand if isinstance(node.op, ast.UAdd) else -operand
        if isinstance(res, int) and abs(res) > _MAX_NUMERIC_RESULT:
            raise _UnsafeCalculatorExpr("Integer overflow.")
        if isinstance(res, float) and not math.isfinite(res):
            raise _UnsafeCalculatorExpr("Non-finite unary result.")
        return res

    if isinstance(node, ast.BinOp):
        if not isinstance(
            node.op,
            (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod),
        ):
            raise _UnsafeCalculatorExpr(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _eval_calc_ast(node.left, deadline=deadline, max_str_len=max_str_len)
        right = _eval_calc_ast(node.right, deadline=deadline, max_str_len=max_str_len)
        if isinstance(node.op, ast.Add):
            res = left + right
        elif isinstance(node.op, ast.Sub):
            res = left - right
        elif isinstance(node.op, ast.Mult):
            res = left * right
        elif isinstance(node.op, ast.Div):
            if right == 0:
                raise _UnsafeCalculatorExpr("Division by zero.")
            res = left / right
        elif isinstance(node.op, ast.FloorDiv):
            if right == 0:
                raise _UnsafeCalculatorExpr("Floor division by zero.")
            res = left // right
        else:
            if right == 0:
                raise _UnsafeCalculatorExpr("Modulo by zero.")
            res = left % right

        if isinstance(res, int) and abs(res) > _MAX_NUMERIC_RESULT:
            raise _UnsafeCalculatorExpr("Integer result exceeds safety bound.")
        if isinstance(res, float) and (not math.isfinite(res) or abs(res) > float(_MAX_NUMERIC_RESULT)):
            raise _UnsafeCalculatorExpr("Float result exceeds safety bound.")
        return res

    if isinstance(node, ast.Call):
        # Strictly allow only `'literal'.count('sub')` with bounded literal lengths <= max_str_len.
        if node.keywords or len(node.args) != 1:
            raise _UnsafeCalculatorExpr("Only 1-arg .count(sub) calls without keywords are allowed.")
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr != "count":
            raise _UnsafeCalculatorExpr("Only .count() method is allowed.")
        target_node = func.value
        arg_node = node.args[0]
        if not (isinstance(target_node, ast.Constant) and isinstance(target_node.value, str)):
            raise _UnsafeCalculatorExpr("Receiver of .count() must be a string literal.")
        if not (isinstance(arg_node, ast.Constant) and isinstance(arg_node.value, str)):
            raise _UnsafeCalculatorExpr("Argument of .count() must be a string literal.")
        if len(target_node.value) > max_str_len or len(arg_node.value) > max_str_len:
            raise _UnsafeCalculatorExpr("String literal exceeds max_str_len.")
        return int(target_node.value.count(arg_node.value))

    raise _UnsafeCalculatorExpr(f"Disallowed AST node: {type(node).__name__}")


def use_calculator(
    expr: str,
    *,
    timeout_sec: float = 2.0,
    max_str_len: int = 512,
) -> str | None:
    """Safely evaluate an arithmetic expression or `'str'.count('sub')` via AST validation.

    Thread-safe (uses monotonic deadline checks + strict AST node whitelist instead of
    `signal.alarm` or `eval()`), disallowing `**`, arbitrary calls, names, indexing,
    and attribute traversal.
    """
    if not isinstance(expr, str):
        return None
    stripped = expr.strip()
    if not stripped or len(stripped) > max_str_len * 2 + 64:
        return None

    # Normalize thousands separators (e.g. "1,200 + 350") only when no string quotes appear.
    if "'" not in stripped and '"' not in stripped:
        normalized = _DIGIT_COMMA_RE.sub("", stripped)
    else:
        normalized = stripped

    deadline = time.monotonic() + max(0.01, float(timeout_sec))
    try:
        tree = ast.parse(normalized, mode="eval")
        node_count = 0
        for _ in ast.walk(tree):
            node_count += 1
            if node_count > _MAX_AST_NODES or time.monotonic() > deadline:
                return None
        val = _eval_calc_ast(tree, deadline=deadline, max_str_len=max_str_len)
    except (_UnsafeCalculatorExpr, SyntaxError, ValueError, ZeroDivisionError, OverflowError, RecursionError, MemoryError):
        return None

    if isinstance(val, float) and val == 0.0:
        val = 0.0
    return str(val)


def format_model_arch_summary(
    cfg: LLMModelConfig,
    *,
    total_params: int | None = None,
) -> str:
    """Format a compact architecture badge (e.g. `234.94M | Looped 16L×2 → 30L_eff (relu_sq)`)."""
    parts: list[str] = []
    if total_params is not None and total_params > 0:
        parts.append(f"{total_params / 1e6:.2f}M")
    if cfg.n_loops > 1 and cfg.ffn_extra_loops > 0:
        parts.append(
            f"Looped {cfg.n_layers}L×{cfg.n_loops}+{cfg.ffn_extra_loops}FFN → "
            f"{cfg.effective_layers}L_attn/{cfg.effective_ffn_layers}L_ffn ({cfg.ffn_type})"
        )
    elif cfg.n_loops > 1:
        parts.append(
            f"Looped {cfg.n_layers}L×{cfg.n_loops} → {cfg.effective_layers}L_eff ({cfg.ffn_type})"
        )
    elif cfg.ffn_extra_loops > 0:
        parts.append(
            f"{cfg.n_layers}L+{cfg.ffn_extra_loops}FFN → {cfg.effective_ffn_layers}L_ffn ({cfg.ffn_type})"
        )
    else:
        parts.append(f"{cfg.n_layers}L ({cfg.ffn_type})")
    return " | ".join(parts)


@torch.inference_mode()
def _sample_next_tokens(
    logits: torch.Tensor,
    *,
    rng: torch.Generator | None,
    temperature: float,
    top_k: int | None,
) -> list[int]:
    """Sample `(B,)` next token IDs in FP32 from `(B, vocab_size)` logits."""
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")
    if temperature == 0.0 or top_k == 1:
        return [int(x) for x in logits.argmax(dim=-1).tolist()]

    logits_fp32 = logits.float()
    if top_k is not None and top_k > 0:
        k = min(int(top_k), logits_fp32.size(-1))
        vals, idx = torch.topk(logits_fp32, k, dim=-1)
        probs = F.softmax(vals / float(temperature), dim=-1)
        choice = torch.multinomial(probs, num_samples=1, generator=rng)
        sampled = idx.gather(1, choice).squeeze(1)
    else:
        probs = F.softmax(logits_fp32 / float(temperature), dim=-1)
        sampled = torch.multinomial(probs, num_samples=1, generator=rng).squeeze(1)
    return [int(x) for x in sampled.tolist()]


def _model_uses_explicit_dtype(model: Any, precision: str) -> bool:
    raw_m = getattr(model, "_orig_mod", model)
    if getattr(raw_m, "compute_dtype", None) is not None:
        return True
    params_fn = getattr(raw_m, "parameters", None)
    if precision == "bf16" and callable(params_fn):
        first_p = next(iter(params_fn()), None)
        if isinstance(first_p, torch.Tensor) and first_p.dtype == torch.bfloat16:
            return True
    return False


class _RowGenerationState:
    """Per-sample state machine tracking forced tool-output tokens and `<|python_start|>` spans."""

    __slots__ = (
        "forced_tokens",
        "in_python_block",
        "python_expr_tokens",
        "num_generated",
        "completed",
    )

    def __init__(self) -> None:
        self.forced_tokens: deque[int] = deque()
        self.in_python_block: bool = False
        self.python_expr_tokens: list[int] = []
        self.num_generated: int = 0
        self.completed: bool = False


class LLMChatEngine:
    """Unified KV-cached single-prompt streaming and multi-prompt batched generation engine."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: LLMTokenizer,
        *,
        device: str | torch.device | None = None,
        precision: PrecisionType | None = None,
        compile_decode: bool | None = None,
    ) -> None:
        self.model: Any = getattr(model, "_orig_mod", model)
        self.tokenizer: LLMTokenizer = tokenizer
        if device is not None:
            self.device = resolve_device(device) if isinstance(device, str) else torch.device(device)
        else:
            try:
                self.device = next(self.model.parameters()).device
            except StopIteration:
                self.device = torch.device("cpu")

        if self.device.type == "cpu":
            self.precision: PrecisionType = "fp32"
        else:
            self.precision = precision if precision is not None else "bf16"

        # Enable static-shape `T = 1` compiled decode only on un-overridden `CausalTransformer`
        # instances (preserving custom subclass `forward()` overrides in unit-test stubs).
        self._can_static_decode: bool = (
            isinstance(self.model, CausalTransformer)
            and type(self.model).forward is CausalTransformer.forward
        )
        want_compile = (
            (self.device.type == "cuda")
            if compile_decode is None
            else bool(compile_decode)
        )
        self.compile_decode: bool = want_compile and self._can_static_decode

        try:
            sig = inspect.signature(self.model.forward)
            self._supports_kv_capacity: bool = (
                "kv_cache_capacity" in sig.parameters
                or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )
            )
        except (TypeError, ValueError):
            self._supports_kv_capacity = False

        self.bos_id: int = tokenizer.bos_token_id
        specials = tokenizer.special_tokens_set
        self.assistant_end_id: int | None = (
            tokenizer.encode_special("<|assistant_end|>")
            if "<|assistant_end|>" in specials
            else None
        )
        self.python_start_id: int | None = (
            tokenizer.encode_special("<|python_start|>")
            if "<|python_start|>" in specials
            else None
        )
        self.python_end_id: int | None = (
            tokenizer.encode_special("<|python_end|>")
            if "<|python_end|>" in specials
            else None
        )
        self.output_start_id: int | None = (
            tokenizer.encode_special("<|output_start|>")
            if "<|output_start|>" in specials
            else None
        )
        self.output_end_id: int | None = (
            tokenizer.encode_special("<|output_end|>")
            if "<|output_end|>" in specials
            else None
        )

    @property
    def max_seq_len(self) -> int:
        cfg = getattr(self.model, "cfg", None)
        val = getattr(cfg, "max_seq_len", None)
        if isinstance(val, int) and val > 0:
            return val
        val_direct = getattr(self.model, "max_seq_len", None)
        if isinstance(val_direct, int) and val_direct > 0:
            return val_direct
        return 1024

    def prepare_prompt_tokens(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_new_tokens: int = 512,
    ) -> list[int]:
        """Left-truncate prompt history when `len(prompt) + max_new_tokens > max_seq_len`, preserving BOS."""
        tokens = [int(t) for t in prompt_tokens]
        if not tokens:
            raise ValueError("prompt_tokens must be non-empty.")

        limit = self.max_seq_len
        if limit < 4:
            return tokens[-limit:]

        # Reserve generation room while always keeping at least half the context (min 2 tokens) for prompt.
        requested_new = max(1, int(max_new_tokens))
        if len(tokens) + requested_new <= limit:
            return tokens

        reserve_new = min(requested_new, max(1, limit // 2))
        max_prompt_len = max(2, limit - reserve_new)
        if len(tokens) <= max_prompt_len:
            return tokens

        if tokens[0] == self.bos_id:
            return [self.bos_id, *tokens[-(max_prompt_len - 1) :]]
        return tokens[-max_prompt_len:]

    def _prefill_model(
        self,
        prefill_inp: torch.Tensor,
        *,
        amp_ctx: Any,
        kv_capacity: int,
    ) -> tuple[torch.Tensor, Any]:
        with amp_ctx:
            if self._supports_kv_capacity:
                out = self.model(
                    prefill_inp,
                    use_cache=True,
                    kv_cache_capacity=kv_capacity,
                )
            else:
                out = self.model(prefill_inp, use_cache=True)
        logits_3d = out.logits if hasattr(out, "logits") else out
        assert isinstance(logits_3d, torch.Tensor)
        cache = getattr(out, "cache", None)
        return logits_3d[:, -1, :], cache

    def _step_model(
        self,
        step_inp: torch.Tensor,
        *,
        cache: Any,
        amp_ctx: Any,
        pos_vec: torch.Tensor | None,
        arange_cap: torch.Tensor | None,
    ) -> tuple[torch.Tensor, Any]:
        if (
            self.compile_decode
            and isinstance(cache, CausalCache)
            and cache.has_static_buffers
            and pos_vec is not None
            and arange_cap is not None
        ):
            with amp_ctx:
                logits_2d = self.model.decode_one_token(
                    step_inp,
                    cache,
                    pos_vec=pos_vec,
                    arange_cap=arange_cap,
                    compile_step=True,
                )
            return logits_2d, cache

        with amp_ctx:
            out = self.model(step_inp, cache=cache, use_cache=True)
        logits_3d = out.logits if hasattr(out, "logits") else out
        assert isinstance(logits_3d, torch.Tensor)
        return logits_3d[:, -1, :], getattr(out, "cache", None)

    def _consume_generated_token(
        self,
        st: _RowGenerationState,
        sampled_tok: int,
    ) -> tuple[int, int, bool]:
        """Advance a single row's calculator/terminal state and return `(tok, mask_val, is_terminal)`."""
        is_forced = len(st.forced_tokens) > 0
        mask_val = 0 if is_forced else 1
        next_tok = st.forced_tokens.popleft() if is_forced else sampled_tok
        st.num_generated += 1

        if next_tok == self.bos_id or (
            self.assistant_end_id is not None and next_tok == self.assistant_end_id
        ):
            st.completed = True
            st.in_python_block = False
            st.python_expr_tokens.clear()
            return next_tok, mask_val, True

        if self.python_start_id is not None and next_tok == self.python_start_id:
            st.in_python_block = True
            st.python_expr_tokens.clear()
        elif (
            self.python_end_id is not None
            and next_tok == self.python_end_id
            and st.in_python_block
        ):
            st.in_python_block = False
            if st.python_expr_tokens:
                expr = self.tokenizer.decode(st.python_expr_tokens)
                calc_res = use_calculator(expr)
                if (
                    calc_res is not None
                    and self.output_start_id is not None
                    and self.output_end_id is not None
                ):
                    res_ids = self.tokenizer.encode(calc_res)
                    st.forced_tokens.append(self.output_start_id)
                    st.forced_tokens.extend(res_ids)
                    st.forced_tokens.append(self.output_end_id)
            st.python_expr_tokens.clear()
        elif st.in_python_block:
            st.python_expr_tokens.append(next_tok)

        return next_tok, mask_val, False

    @torch.inference_mode()
    def generate(
        self,
        prompt_tokens: Sequence[int],
        *,
        num_samples: int = 1,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_k: int | None = 50,
        seed: int | None = 42,
    ) -> Iterator[tuple[list[int], list[int]]]:
        """Prefill `prompt_tokens` once (`B=1`), expand KV cache to `num_samples`, and yield `(tokens, masks)`."""
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}")
        if temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {temperature}")
        if max_new_tokens <= 0:
            return

        eff_prompt = self.prepare_prompt_tokens(
            prompt_tokens,
            max_new_tokens=max_new_tokens,
        )
        seq_limit = self.max_seq_len
        kv_cap = (
            seq_limit
            if self.compile_decode
            else min(seq_limit, len(eff_prompt) + max_new_tokens)
        )

        was_training = bool(getattr(self.model, "training", False))
        if was_training:
            self.model.eval()

        rng: torch.Generator | None = None
        if seed is not None:
            rng = torch.Generator(device=self.device)
            rng.manual_seed(int(seed))

        pos_vec = (
            torch.zeros(1, dtype=torch.long, device=self.device)
            if self.compile_decode
            else None
        )
        arange_cap = (
            torch.arange(kv_cap, dtype=torch.long, device=self.device)
            if self.compile_decode
            else None
        )

        amp_ctx = get_autocast_context(
            self.device,
            self.precision,
            enabled=not _model_uses_explicit_dtype(self.model, self.precision),
        )
        try:
            prefill_inp = torch.tensor([eff_prompt], dtype=torch.long, device=self.device)
            logits, cache = self._prefill_model(
                prefill_inp,
                amp_ctx=amp_ctx,
                kv_capacity=kv_cap,
            )

            if num_samples > 1:
                logits = logits.expand(num_samples, -1).contiguous()
                if cache is not None and hasattr(cache, "reorder_beams"):
                    beam_idx = torch.zeros(num_samples, dtype=torch.long, device=self.device)
                    cache = cache.reorder_beams(beam_idx)

            row_states = [_RowGenerationState() for _ in range(num_samples)]
            num_generated = 0

            while num_generated < max_new_tokens:
                if all(st.completed for st in row_states):
                    break

                sampled_tokens = _sample_next_tokens(
                    logits,
                    rng=rng,
                    temperature=temperature,
                    top_k=top_k,
                )

                token_column: list[int] = []
                token_masks: list[int] = []

                for row_i, st in enumerate(row_states):
                    if st.completed:
                        token_column.append(self.bos_id)
                        token_masks.append(0)
                        continue
                    next_tok, mask_val, _ = self._consume_generated_token(
                        st,
                        sampled_tokens[row_i],
                    )
                    token_column.append(next_tok)
                    token_masks.append(mask_val)

                yield token_column, token_masks
                num_generated += 1

                if num_generated >= max_new_tokens or all(st.completed for st in row_states):
                    break
                if cache is not None and int(getattr(cache, "seq_len", 0)) >= seq_limit:
                    break

                step_inp = torch.tensor(
                    token_column, dtype=torch.long, device=self.device
                ).unsqueeze(1)
                logits, cache = self._step_model(
                    step_inp,
                    cache=cache,
                    amp_ctx=amp_ctx,
                    pos_vec=pos_vec,
                    arange_cap=arange_cap,
                )
        finally:
            if was_training:
                self.model.train()

    @torch.inference_mode()
    def generate_prompts(
        self,
        prompt_tokens_list: Sequence[Sequence[int]],
        *,
        num_samples: int = 1,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_k: int | None = 50,
        seed: int | None = 42,
        batch_size: int = 32,
    ) -> tuple[list[list[list[int]]], list[list[list[int]]]]:
        """Decode multiple variable-length prompts in prefix-aligned KV-cached batches with active-row compaction.

        Preserves exact causal token positions (`0 .. L_r - 1`) without left-padding RoPE shifts:
        prefills `(B, L_min)` in one parallel pass, advances longer prompts through `eff_prompt[r][pos]`
        while shorter prompts begin generating immediately, supports live per-row calculator tool
        injection (`<|python_start|>...<|python_end|>` -> `<|output_start|>...<|output_end|>`), and
        compacts finished rows out of the active batch (`cache.reorder_beams`).
        """
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {temperature}")
        if not prompt_tokens_list:
            return [], []

        base_prompts: list[list[int]] = [[int(t) for t in p] for p in prompt_tokens_list]
        if any(len(bp) == 0 for bp in base_prompts):
            raise ValueError("Every prompt in `prompt_tokens_list` must be non-empty.")

        num_prompts = len(base_prompts)
        if max_new_tokens <= 0:
            empty_seqs = [
                [list(bp) for _ in range(num_samples)] for bp in base_prompts
            ]
            empty_masks = [
                [[0] * len(bp) for _ in range(num_samples)] for bp in base_prompts
            ]
            return empty_seqs, empty_masks

        eff_per_prompt = [
            self.prepare_prompt_tokens(bp, max_new_tokens=max_new_tokens)
            for bp in base_prompts
        ]
        seq_limit = self.max_seq_len

        flat_jobs: list[tuple[int, int]] = [
            (p_idx, s_idx)
            for p_idx in range(num_prompts)
            for s_idx in range(num_samples)
        ]
        total_rows = len(flat_jobs)
        eff_bsz = int(batch_size)

        # Length-bucket only when splitting across multiple mini-batches so single-batch calls
        # preserve natural row order while multi-batch runs maximize parallel `L_min` prefill.
        if total_rows <= eff_bsz:
            ordered_flat = list(range(total_rows))
        else:
            ordered_flat = sorted(
                range(total_rows),
                key=lambda flat_i: len(eff_per_prompt[flat_jobs[flat_i][0]]),
            )

        all_sequences: list[list[list[int]]] = [
            [[] for _ in range(num_samples)] for _ in range(num_prompts)
        ]
        all_masks: list[list[list[int]]] = [
            [[] for _ in range(num_samples)] for _ in range(num_prompts)
        ]

        was_training = bool(getattr(self.model, "training", False))
        if was_training:
            self.model.eval()

        rng: torch.Generator | None = None
        if seed is not None:
            rng = torch.Generator(device=self.device)
            rng.manual_seed(int(seed))

        pos_vec = (
            torch.zeros(1, dtype=torch.long, device=self.device)
            if self.compile_decode
            else None
        )
        shared_arange = (
            torch.arange(seq_limit, dtype=torch.long, device=self.device)
            if self.compile_decode
            else None
        )

        amp_ctx = get_autocast_context(
            self.device,
            self.precision,
            enabled=not _model_uses_explicit_dtype(self.model, self.precision),
        )
        try:
            for chunk_start in range(0, total_rows, eff_bsz):
                chunk_indices = ordered_flat[chunk_start : chunk_start + eff_bsz]
                chunk_bsz = len(chunk_indices)

                eff_prompts: list[list[int]] = []
                chunk_seqs: list[list[int]] = []
                chunk_masks: list[list[int]] = []
                lengths: list[int] = []
                row_max_new: list[int] = []

                for flat_i in chunk_indices:
                    p_idx, _ = flat_jobs[flat_i]
                    bp = base_prompts[p_idx]
                    ep = eff_per_prompt[p_idx]
                    l_ep = len(ep)
                    eff_prompts.append(ep)
                    chunk_seqs.append(list(bp))
                    chunk_masks.append([0] * len(bp))
                    lengths.append(l_ep)
                    row_max_new.append(
                        min(int(max_new_tokens), max(1, seq_limit - l_ep + 1))
                    )

                l_min = min(lengths)
                max_total_pos = max(
                    l_r + max_n for l_r, max_n in zip(lengths, row_max_new, strict=True)
                )
                kv_cap = (
                    seq_limit
                    if self.compile_decode
                    else min(seq_limit, max_total_pos)
                )

                prefill_inp = torch.tensor(
                    [ep[:l_min] for ep in eff_prompts],
                    dtype=torch.long,
                    device=self.device,
                )
                logits, cache = self._prefill_model(
                    prefill_inp,
                    amp_ctx=amp_ctx,
                    kv_capacity=kv_cap,
                )

                row_states = [_RowGenerationState() for _ in range(chunk_bsz)]
                slot_map: list[int | None] = list(range(chunk_bsz))
                cur_tensor_bsz = chunk_bsz
                can_reorder = cache is None or hasattr(cache, "reorder_beams")

                for pos in range(l_min, max_total_pos):
                    any_needs_sample = False
                    for r in slot_map:
                        if (
                            r is not None
                            and pos >= lengths[r]
                            and len(row_states[r].forced_tokens) == 0
                        ):
                            any_needs_sample = True
                            break

                    sampled_tokens = (
                        _sample_next_tokens(
                            logits,
                            rng=rng,
                            temperature=temperature,
                            top_k=top_k,
                        )
                        if any_needs_sample
                        else None
                    )

                    step_col = [self.bos_id] * cur_tensor_bsz
                    for slot_i in range(cur_tensor_bsz):
                        r = slot_map[slot_i]
                        if r is None:
                            continue
                        if pos < lengths[r]:
                            step_col[slot_i] = eff_prompts[r][pos]
                            continue

                        st = row_states[r]
                        samp_tok = (
                            sampled_tokens[slot_i]
                            if sampled_tokens is not None
                            else 0
                        )
                        next_tok, mask_val, is_terminal = self._consume_generated_token(
                            st,
                            samp_tok,
                        )
                        if is_terminal:
                            slot_map[slot_i] = None
                            continue

                        chunk_seqs[r].append(next_tok)
                        chunk_masks[r].append(mask_val)
                        if st.num_generated >= row_max_new[r]:
                            st.completed = True
                            slot_map[slot_i] = None
                        else:
                            step_col[slot_i] = next_tok

                    live_slots = [
                        s for s, r in enumerate(slot_map) if r is not None
                    ]
                    if not live_slots or pos >= seq_limit or (pos + 1 >= max_total_pos):
                        break

                    n_live = len(live_slots)
                    if can_reorder and n_live < cur_tensor_bsz:
                        if not self.compile_decode:
                            keep_idx = torch.tensor(
                                live_slots,
                                dtype=torch.long,
                                device=self.device,
                            )
                            if cache is not None:
                                cache = cache.reorder_beams(keep_idx)
                            slot_map = [slot_map[s] for s in live_slots]
                            step_col = [step_col[s] for s in live_slots]
                            cur_tensor_bsz = n_live
                        else:
                            pow2_live = 1 << (n_live - 1).bit_length()
                            if pow2_live <= cur_tensor_bsz // 4:
                                pad_n = pow2_live - n_live
                                select_slots = live_slots + [live_slots[0]] * pad_n
                                keep_idx = torch.tensor(
                                    select_slots,
                                    dtype=torch.long,
                                    device=self.device,
                                )
                                if cache is not None:
                                    cache = cache.reorder_beams(keep_idx)
                                slot_map = [slot_map[s] for s in live_slots] + [None] * pad_n
                                step_col = (
                                    [step_col[s] for s in live_slots]
                                    + [self.bos_id] * pad_n
                                )
                                cur_tensor_bsz = pow2_live

                    step_inp = torch.tensor(
                        step_col, dtype=torch.long, device=self.device
                    ).unsqueeze(1)
                    logits, cache = self._step_model(
                        step_inp,
                        cache=cache,
                        amp_ctx=amp_ctx,
                        pos_vec=pos_vec,
                        arange_cap=shared_arange,
                    )
                    can_reorder = cache is None or hasattr(cache, "reorder_beams")

                for r, flat_i in enumerate(chunk_indices):
                    p_idx, s_idx = flat_jobs[flat_i]
                    all_sequences[p_idx][s_idx] = chunk_seqs[r]
                    all_masks[p_idx][s_idx] = chunk_masks[r]
        finally:
            if was_training:
                self.model.train()

        return all_sequences, all_masks

    def format_reply_tokens(
        self,
        generated_ids: Sequence[int],
        *,
        calc_inline: bool = True,
    ) -> str:
        """Format generated assistant token IDs into display text (with optional `[calc: expr = out]` tags)."""
        mode = "text"
        pending_text_ids: list[int] = []
        py_ids: list[int] = []
        out_ids: list[int] = []
        chunks: list[str] = []

        def _flush_text() -> None:
            if pending_text_ids:
                chunks.append(self.tokenizer.decode(pending_text_ids))
                pending_text_ids.clear()

        for raw_tok in generated_ids:
            tok = int(raw_tok)
            if tok == self.bos_id or (
                self.assistant_end_id is not None and tok == self.assistant_end_id
            ):
                break
            if self.python_start_id is not None and tok == self.python_start_id:
                _flush_text()
                mode = "python"
                py_ids.clear()
                continue
            if (
                self.python_end_id is not None
                and tok == self.python_end_id
                and mode == "python"
            ):
                expr_str = self.tokenizer.decode(py_ids)
                py_ids.clear()
                mode = "text"
                if calc_inline:
                    chunks.append(f" [calc: {expr_str}")
                continue
            if self.output_start_id is not None and tok == self.output_start_id:
                _flush_text()
                mode = "output"
                out_ids.clear()
                continue
            if (
                self.output_end_id is not None
                and tok == self.output_end_id
                and mode == "output"
            ):
                out_str = self.tokenizer.decode(out_ids)
                out_ids.clear()
                mode = "text"
                if calc_inline:
                    chunks.append(f" = {out_str}] ")
                continue

            if mode == "python":
                py_ids.append(tok)
            elif mode == "output":
                out_ids.append(tok)
            else:
                pending_text_ids.append(tok)
                piece = self.tokenizer.decode(pending_text_ids)
                if not piece.endswith("\ufffd"):
                    pending_text_ids.clear()
                    chunks.append(piece)

        _flush_text()
        return "".join(chunks)

    def generate_batch(
        self,
        prompt_tokens: Sequence[int],
        *,
        num_samples: int = 1,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_k: int | None = 50,
        seed: int | None = 42,
    ) -> tuple[list[list[int]], list[list[int]]]:
        """Return `(sequences, masks)` across `num_samples`, stripping terminal `<|assistant_end|>`/`<|bos|>`."""
        base_tokens = [int(t) for t in prompt_tokens]
        results = [list(base_tokens) for _ in range(num_samples)]
        masks = [[0] * len(base_tokens) for _ in range(num_samples)]
        completed = [False] * num_samples

        for token_column, token_masks in self.generate(
            base_tokens,
            num_samples=num_samples,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            seed=seed,
        ):
            for idx, (tok, m_val) in enumerate(zip(token_column, token_masks)):
                if completed[idx]:
                    continue
                if tok == self.bos_id or (
                    self.assistant_end_id is not None and tok == self.assistant_end_id
                ):
                    completed[idx] = True
                else:
                    results[idx].append(tok)
                    masks[idx].append(m_val)
            if all(completed):
                break
        return results, masks

    def stream_reply(
        self,
        messages: Sequence[dict[str, Any]] | dict[str, Any],
        *,
        temperature: float = 0.6,
        top_k: int | None = 50,
        max_new_tokens: int = 512,
        seed: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream structured UTF-8-safe reply events (`text`, `python_expr`, `python_output`, `done`)."""
        conv = (
            messages
            if isinstance(messages, dict)
            else {"messages": [dict(m) for m in messages]}
        )
        raw_prompt_ids = self.tokenizer.render_for_completion(conv)
        eff_prompt_ids = self.prepare_prompt_tokens(
            raw_prompt_ids,
            max_new_tokens=max_new_tokens,
        )
        prompt_token_count = len(eff_prompt_ids)

        t0 = time.perf_counter()
        mode = "text"  # "text" | "python" | "output"
        pending_text_ids: list[int] = []
        py_ids: list[int] = []
        out_ids: list[int] = []

        text_Buffer: list[str] = []
        structured_parts: list[dict[str, str]] = []
        generated_tokens = 0

        def _append_part(part_type: str, part_text: str) -> None:
            if not part_text and part_type == "text":
                return
            if (
                part_type == "text"
                and structured_parts
                and structured_parts[-1]["type"] == "text"
            ):
                structured_parts[-1]["text"] += part_text
            else:
                structured_parts.append({"type": part_type, "text": part_text})

        def _stats() -> tuple[float, float]:
            elapsed = max(1e-9, time.perf_counter() - t0)
            return elapsed, generated_tokens / elapsed

        def _flush_pending_text() -> dict[str, Any] | None:
            if not pending_text_ids:
                return None
            piece = self.tokenizer.decode(pending_text_ids)
            pending_text_ids.clear()
            text_Buffer.append(piece)
            _append_part("text", piece)
            elapsed, tps = _stats()
            return {
                "kind": "text",
                "text": piece,
                "tokens": generated_tokens,
                "elapsed_sec": elapsed,
                "tok_per_sec": tps,
            }

        eff_top_k = top_k if (top_k is not None and top_k > 0) else None
        for token_col, _ in self.generate(
            eff_prompt_ids,
            num_samples=1,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=eff_top_k,
            seed=seed,
        ):
            tok = token_col[0]
            if tok == self.bos_id or (
                self.assistant_end_id is not None and tok == self.assistant_end_id
            ):
                break

            generated_tokens += 1

            if self.python_start_id is not None and tok == self.python_start_id:
                flushed = _flush_pending_text()
                if flushed is not None:
                    yield flushed
                mode = "python"
                py_ids.clear()
                continue

            if (
                self.python_end_id is not None
                and tok == self.python_end_id
                and mode == "python"
            ):
                expr_str = self.tokenizer.decode(py_ids)
                py_ids.clear()
                mode = "text"
                _append_part("python", expr_str)
                elapsed, tps = _stats()
                yield {
                    "kind": "python_expr",
                    "text": expr_str,
                    "tokens": generated_tokens,
                    "elapsed_sec": elapsed,
                    "tok_per_sec": tps,
                }
                continue

            if self.output_start_id is not None and tok == self.output_start_id:
                flushed = _flush_pending_text()
                if flushed is not None:
                    yield flushed
                mode = "output"
                out_ids.clear()
                continue

            if (
                self.output_end_id is not None
                and tok == self.output_end_id
                and mode == "output"
            ):
                out_str = self.tokenizer.decode(out_ids)
                out_ids.clear()
                mode = "text"
                _append_part("python_output", out_str)
                elapsed, tps = _stats()
                yield {
                    "kind": "python_output",
                    "text": out_str,
                    "tokens": generated_tokens,
                    "elapsed_sec": elapsed,
                    "tok_per_sec": tps,
                }
                continue

            if mode == "python":
                py_ids.append(tok)
            elif mode == "output":
                out_ids.append(tok)
            else:
                pending_text_ids.append(tok)
                piece = self.tokenizer.decode(pending_text_ids)
                if not piece.endswith("\ufffd"):
                    pending_text_ids.clear()
                    text_Buffer.append(piece)
                    _append_part("text", piece)
                    elapsed, tps = _stats()
                    yield {
                        "kind": "text",
                        "text": piece,
                        "tokens": generated_tokens,
                        "elapsed_sec": elapsed,
                        "tok_per_sec": tps,
                    }

        flushed = _flush_pending_text()
        if flushed is not None:
            yield flushed

        elapsed, tps = _stats()
        yield {
            "kind": "done",
            "text": "".join(text_Buffer),
            "parts": structured_parts,
            "tokens": generated_tokens,
            "prompt_tokens": prompt_token_count,
            "context_tokens": prompt_token_count + generated_tokens,
            "elapsed_sec": elapsed,
            "tok_per_sec": tps,
        }


@dataclass
class ChatCoreEvalResult:
    """`nanochat`-compatible 6-task `ChatCORE` benchmark summary."""

    chatcore: float
    chatcore_cat: float | None
    results: dict[str, float]
    centered_results: dict[str, float]
    counts: dict[str, tuple[int, int]]
    baselines: dict[str, float]
    elapsed_sec: float
    full_suite: bool


@torch.inference_mode()
def run_categorical_eval(
    task_object: Task,
    tokenizer: LLMTokenizer,
    model: nn.Module,
    *,
    batch_size: int = 16,
    max_problems: int | None = None,
    device: str | torch.device | None = None,
    precision: PrecisionType = "bf16",
) -> tuple[float, int, int]:
    """Evaluate a Multiple-Choice task (`ARC`, `MMLU`) via batched logit argmax at `<|assistant_start|>`."""
    eval_model: Any = getattr(model, "_orig_mod", model)
    if device is not None:
        dev = resolve_device(device) if isinstance(device, str) else torch.device(device)
    else:
        try:
            dev = next(eval_model.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")

    eff_prec: PrecisionType = "fp32" if dev.type == "cpu" else precision
    max_seq_len = getattr(getattr(eval_model, "cfg", None), "max_seq_len", None)
    if not isinstance(max_seq_len, int) or max_seq_len <= 0:
        max_seq_len = getattr(eval_model, "max_seq_len", 1024)

    bos = tokenizer.bos_token_id
    total_available = len(task_object)
    num_problems = (
        total_available
        if (max_problems is None or max_problems < 0)
        else min(total_available, int(max_problems))
    )
    if num_problems <= 0:
        return 0.0, 0, 0

    eff_bsz = max(1, int(batch_size))
    num_batches = (num_problems + eff_bsz - 1) // eff_bsz
    letter_to_id_cache: dict[str, int] = {}
    num_passed = 0
    total = 0

    was_training = bool(getattr(eval_model, "training", False))
    if was_training:
        eval_model.eval()

    amp_ctx = get_autocast_context(
        dev,
        eff_prec,
        enabled=not _model_uses_explicit_dtype(eval_model, eff_prec),
    )
    try:
        for batch_i in range(num_batches):
            i0 = batch_i * eff_bsz
            i1 = min((batch_i + 1) * eff_bsz, num_problems)
            conversations = [task_object[idx] for idx in range(i0, i1)]
            prompt_ids = [
                tokenizer.render_for_completion(conv, max_tokens=max_seq_len)
                for conv in conversations
            ]
            max_len = max(len(ids) for ids in prompt_ids)
            answer_positions = [len(ids) - 1 for ids in prompt_ids]
            padded = [ids + [bos] * (max_len - len(ids)) for ids in prompt_ids]
            inp = torch.tensor(padded, dtype=torch.long, device=dev)

            with amp_ctx:
                out = eval_model(inp)
            logits = out.logits if hasattr(out, "logits") else out
            assert isinstance(logits, torch.Tensor)

            for row_idx, conv in enumerate(conversations):
                letters: Sequence[str] = conv["letters"]
                letter_ids: list[int] = []
                for letter in letters:
                    if letter not in letter_to_id_cache:
                        enc_ids = tokenizer.encode(letter)
                        if not enc_ids:
                            raise ValueError(f"Choice letter {letter!r} encoded to empty token list.")
                        letter_to_id_cache[letter] = int(enc_ids[0])
                    letter_ids.append(letter_to_id_cache[letter])

                ans_pos = answer_positions[row_idx]
                focus_logits = logits[row_idx, ans_pos, letter_ids]
                pred_idx = int(focus_logits.argmax(dim=-1).item())
                predicted_letter = str(letters[pred_idx])
                num_passed += int(bool(task_object.evaluate(conv, predicted_letter)))
                total += 1
    finally:
        if was_training:
            eval_model.train()

    return (num_passed / total if total > 0 else 0.0), num_passed, total


@torch.inference_mode()
def run_generative_eval(
    task_object: Task,
    tokenizer: LLMTokenizer,
    engine: LLMChatEngine,
    *,
    num_samples: int = 1,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    top_k: int | None = 50,
    max_problems: int | None = None,
    seed: int = 42,
    batch_size: int = 32,
) -> tuple[float, int, int]:
    """Evaluate a generative chat task (`GSM8K`, `SpellingBee`, `HumanEval`) via batched `LLMChatEngine`."""
    total_available = len(task_object)
    num_problems = (
        total_available
        if (max_problems is None or max_problems < 0)
        else min(total_available, int(max_problems))
    )
    if num_problems <= 0:
        return 0.0, 0, 0

    conversations = [task_object[idx] for idx in range(num_problems)]
    encoded_prompts = [tokenizer.render_for_completion(conv) for conv in conversations]
    all_sequences, _ = engine.generate_prompts(
        encoded_prompts,
        num_samples=num_samples,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
        batch_size=max(1, int(batch_size)),
    )

    num_passed = 0
    for conv, encoded_prompt, sequences in zip(
        conversations, encoded_prompts, all_sequences, strict=True
    ):
        prefix_len = len(encoded_prompt)
        completions = [tokenizer.decode(seq[prefix_len:]) for seq in sequences]
        passed = any(bool(task_object.evaluate(conv, comp)) for comp in completions)
        num_passed += int(passed)

    total = num_problems
    return (num_passed / total if total > 0 else 0.0), num_passed, total


def build_default_chatcore_task(
    task_name: str,
    *,
    sft_cache_dir: str | Path,
) -> Task:
    """Instantiate a canonical `ChatCORE` benchmark `Task` from cached Parquet/Arrow shards."""
    builders: dict[str, Callable[[], Task]] = {
        "ARC-Easy": partial(ARC, subset="ARC-Easy", split="test", cache_dir=sft_cache_dir),
        "ARC-Challenge": partial(
            ARC, subset="ARC-Challenge", split="test", cache_dir=sft_cache_dir
        ),
        "MMLU": partial(MMLU, subset="all", split="test", cache_dir=sft_cache_dir),
        "GSM8K": partial(GSM8K, subset="main", split="test", cache_dir=sft_cache_dir),
        "SpellingBee": partial(
            SpellingBee, size=256, split="test", cache_dir=sft_cache_dir
        ),
        "HumanEval": partial(HumanEval, split="test", cache_dir=sft_cache_dir),
    }
    if task_name not in builders:
        raise ValueError(
            f"Unknown ChatCORE task {task_name!r}. Valid tasks: {', '.join(CHATCORE_ALL_TASKS)}"
        )
    return builders[task_name]()


_build_default_chatcore_task = build_default_chatcore_task


def evaluate_chatcore(
    model: nn.Module,
    tokenizer: LLMTokenizer,
    *,
    tasks: Sequence[str] | None = None,
    device: str | torch.device | None = None,
    precision: PrecisionType = "bf16",
    batch_size: int = 16,
    gen_batch_size: int | None = None,
    max_cat: int = -1,
    max_gen: int = 64,
    num_samples: int = 1,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    top_k: int | None = 50,
    sft_cache_dir: str | Path | None = None,
    task_overrides: Mapping[str, Task] | None = None,
    progress_callback: Callable[[str, float, int, int], None] | None = None,
    compile_decode: bool | None = None,
) -> ChatCoreEvalResult:
    """Evaluate `ChatCORE` across categorical and generative tasks with `nanochat` centered scoring."""
    t0 = time.perf_counter()
    eff_sft_cache_dir = (
        sft_cache_dir if sft_cache_dir is not None else default_sft_cache_dir()
    )
    selected_tasks = list(CHATCORE_ALL_TASKS if tasks is None else tasks)
    if not selected_tasks:
        raise ValueError("evaluate_chatcore requires at least one task.")

    engine = LLMChatEngine(
        model,
        tokenizer,
        device=device,
        precision=precision,
        compile_decode=compile_decode,
    )
    eff_gen_bsz = (
        max(32, int(batch_size))
        if gen_batch_size is None
        else max(1, int(gen_batch_size))
    )

    raw_results: dict[str, float] = {}
    centered_results: dict[str, float] = {}
    counts: dict[str, tuple[int, int]] = {}
    used_baselines: dict[str, float] = {}

    for task_name in selected_tasks:
        task_obj = (
            task_overrides[task_name]
            if (task_overrides is not None and task_name in task_overrides)
            else build_default_chatcore_task(
                task_name, sft_cache_dir=eff_sft_cache_dir
            )
        )
        if task_obj.eval_type == "categorical":
            limit = None if max_cat < 0 else int(max_cat)
            acc, n_pass, n_tot = run_categorical_eval(
                task_obj,
                tokenizer,
                engine.model,
                batch_size=batch_size,
                max_problems=limit,
                device=engine.device,
                precision=engine.precision,
            )
        elif task_obj.eval_type == "generative":
            limit = None if max_gen < 0 else int(max_gen)
            acc, n_pass, n_tot = run_generative_eval(
                task_obj,
                tokenizer,
                engine,
                num_samples=num_samples,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                max_problems=limit,
                batch_size=eff_gen_bsz,
            )
        else:
            raise ValueError(
                f"Unsupported eval_type {task_obj.eval_type!r} for task {task_name!r}."
            )

        baseline = CHATCORE_BASELINES.get(task_name, 0.0)
        centered = (acc - baseline) / (1.0 - baseline) if baseline < 1.0 else 0.0
        raw_results[task_name] = float(acc)
        centered_results[task_name] = float(centered)
        counts[task_name] = (int(n_pass), int(n_tot))
        used_baselines[task_name] = float(baseline)

        if progress_callback is not None:
            progress_callback(task_name, acc, n_pass, n_tot)

    cat_present = [t for t in selected_tasks if t in CHATCORE_CATEGORICAL_TASKS]
    chatcore_cat = (
        sum(centered_results[t] for t in cat_present) / len(cat_present)
        if cat_present
        else None
    )
    chatcore = sum(centered_results.values()) / len(centered_results)
    full_suite = all(t in raw_results for t in CHATCORE_ALL_TASKS)

    return ChatCoreEvalResult(
        chatcore=float(chatcore),
        chatcore_cat=float(chatcore_cat) if chatcore_cat is not None else None,
        results=raw_results,
        centered_results=centered_results,
        counts=counts,
        baselines=used_baselines,
        elapsed_sec=float(time.perf_counter() - t0),
        full_suite=full_suite,
    )
