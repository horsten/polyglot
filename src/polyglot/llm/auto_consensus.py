"""Zero-Teacher Automated Multi-Seed Consensus Self-Distillation (`Auto-Fan-Out`) & Replay Engine.

Implements the Tier-1 / Tier-2 / Tier-3 Horizon-Free Online Consensus Learning stack
documented in `docs/HORIZON_FREE_ONLINE_CONSENSUS_LEARNING.md` and
`docs/OPTIMIZER_LAWS_AND_DYNAMICS.md` §6.15:

  1. `compute_picard_depth_signature`: Native `Looped K* = 2` (`Pass-1` vs. `Pass-2`) depth-refinement
     NLL gain (`picard_gain = nll_pass1 - nll_pass2`) and terminal `<|assistant_end|>` L2-normalized
     hidden state (`h_end_unit`) in `1` forward pass (`0` external teacher models).
  2. `generate_deduplicated_fanout`: Programmatic multi-seed sampler with automatic duplicate
     rejection and `+0.10` collision temperature climbing.
  3. `run_auto_consensus_loop`: End-to-end zero-human, zero-teacher `Auto-Fan-Out` loop supporting
     both Tier-2 deterministic programmatic verifiers and Tier-3 label-free intrinsic semantic-cluster
     + Picard consensus, guarded by a closed-loop `ClimbMix val_bpb` circuit breaker.
  4. `build_symmetric_verifiable_curriculum`: Procedural 4-domain polarity-balanced training problems
     (strictly disjoint from evaluation probes) with exact programmatic verifiers.
  5. `run_controlled_optimizer_replay`: Controlled single-variable replay harness comparing
     `EquiMuon + PolarExpress + Subspace-Torch` vs. `No-Torch`, `Full-Weight AdamW`,
     `Accumulated Consensus (M >= 2)` vs. `Sequential Un-Averaged` vs. `Single-Seed (M = 1)`,
     and `Split-Readout (Frozen / Damped lm_head)`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace as dc_replace
import math
import re
import time
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from polyglot.hardware import get_autocast_context
from polyglot.llm.chat import LLMChatEngine, _model_uses_explicit_dtype
from polyglot.llm.chat_train import ChatOnlineTrainer
from polyglot.model.causal import CausalTransformer

__all__ = [
    "AutoConsensusProblem",
    "AutoConsensusResult",
    "CandidateEvaluation",
    "PicardDepthSignature",
    "build_curriculum_replay_events",
    "build_symmetric_verifiable_curriculum",
    "check_candidate_hygiene",
    "compute_picard_depth_signature",
    "generate_deduplicated_fanout",
    "run_auto_consensus_loop",
    "run_controlled_optimizer_replay",
    "select_diverse_consensus_candidates",
    "select_intrinsic_unlabeled_consensus",
]

OptimizerAblationMode = Literal[
    "equimuon_torch",
    "equimuon_no_torch",
    "adamw_all",
]
ConsensusCombineMode = Literal[
    "accumulated",
    "sequential_unaveraged",
    "single_first",
]

_BLUFF_PREFIXES: tuple[str, ...] = (
    "this is a concept",
    "studied extensively",
    "not entirely clear",
    "let's take a look",
    "let me try",
    "let me explain",
    "normally,",
    "as a general rule",
    "in general, there are many",
    "we're not sure what",
    "as an ai",
)
_WORD_RE = re.compile(r"[A-Za-z0-9']+")


@dataclass(frozen=True)
class PicardDepthSignature:
    """Shallow (`Pass-1`) vs. Deep (`Pass-2`) supervised NLL and terminal hidden vector."""

    pass1_nll: float
    pass2_nll: float
    picard_gain: float
    h_end_unit: torch.Tensor  # shape `[d_model]` on CPU, L2-normalized


@dataclass
class CandidateEvaluation:
    """Scored self-generated Fan-Out candidate."""

    text: str
    content: Any
    tokens: int
    seed: int
    temperature: float
    hygiene_ok: bool
    verified_ok: bool
    pass1_nll: float = 0.0
    pass2_nll: float = 0.0
    picard_gain: float = 0.0
    cluster_cosine: float = 1.0
    composite_score: float = 0.0
    h_end_unit: torch.Tensor | None = None


@dataclass(frozen=True)
class AutoConsensusProblem:
    """Single prompt or multi-turn prefix with optional deterministic programmatic verifier."""

    problem_id: str
    domain: str
    messages: list[dict[str, Any]]  # ends on a `"user"` turn
    verifier: Callable[[str], bool] | None = None
    max_concise_tokens: int = 84
    fallback_gold_candidates: tuple[Any, ...] = ()


def _content_to_plain_text(content: Any) -> str:
    """Flatten string or structured tool-parts assistant `content` into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for part in content:
            if isinstance(part, dict):
                p_type = part.get("type")
                p_txt = str(part.get("text", ""))
                if p_type == "text":
                    pieces.append(p_txt)
                elif p_type == "python":
                    pieces.append(f" [calc: {p_txt}")
                elif p_type == "python_output":
                    pieces.append(f" = {p_txt}] ")
            elif isinstance(part, str):
                pieces.append(part)
        return "".join(pieces).strip()
    return str(content or "")


@dataclass
class AutoConsensusResult:
    """Summary telemetry of a `run_auto_consensus_loop` execution."""

    problems_seen: int
    problems_stepped: int
    problems_abstained: int
    total_candidates_sampled: int
    total_candidates_reinforced: int
    circuit_breaker_trips: int
    initial_val_bpb: float | None
    final_val_bpb: float | None
    step_logs: list[dict[str, Any]]
    elapsed_sec: float


def _normalize_text(text: str) -> str:
    return " ".join(str(text or "").strip().split())


def _has_repeated_ngram(text: str, n: int = 6) -> bool:
    words = _WORD_RE.findall(text.lower())
    if len(words) < 2 * n:
        return False
    seen: set[tuple[str, ...]] = set()
    for idx in range(len(words) - n + 1):
        gram = tuple(words[idx : idx + n])
        if gram in seen:
            return True
        seen.add(gram)
    return False


_QUESTION_ECHO_PATTERNS: tuple[str, ...] = (
    "which object was",
    "which was too",
    "which object is",
    "who is the oldest",
    "who is the shortest",
    "which mountain is",
    "which river is",
    "which flight landed",
    "which bus departed",
    "let me ask:",
    "how many jars are in",
    "how many euros does he",
    "how many apples did she",
)


def check_candidate_hygiene(
    prompt: str,
    reply: str,
    *,
    hit_ceiling: bool = False,
    tokens: int = 0,
    max_concise_tokens: int = 96,
) -> bool:
    """Return True iff `reply` halted cleanly, is non-empty, non-looping, non-echoing, concise, and non-bluffing."""
    norm = _normalize_text(reply)
    if not norm or hit_ceiling:
        return False
    if max_concise_tokens > 0 and tokens > max_concise_tokens:
        return False
    if norm.endswith("?"):
        return False
    if _has_repeated_ngram(norm, n=6) or _has_repeated_ngram(norm, n=4):
        return False

    low = norm.lower()
    lead = low[:180]
    if any(pat in lead for pat in _BLUFF_PREFIXES):
        return False
    if any(qpat in low for qpat in _QUESTION_ECHO_PATTERNS):
        return False

    p_norm = _normalize_text(prompt).lower()
    if len(p_norm) >= 22 and low.startswith(p_norm[: min(len(p_norm), 34)]):
        return False
    # Reject verbatim echoing of the prompt's trailing question sentence anywhere in the reply
    p_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p_norm) if s.strip()]
    if p_sents and p_sents[-1].endswith("?") and len(p_sents[-1]) >= 14:
        if p_sents[-1] in low:
            return False
    return True


def _token_jaccard(a: str, b: str) -> float:
    wa = set(_WORD_RE.findall(a.lower()))
    wb = set(_WORD_RE.findall(b.lower()))
    if not wa and not wb:
        return 1.0
    if not wa or not wb:
        return 0.0
    inter = len(wa & wb)
    union = len(wa | wb)
    return float(inter) / float(max(1, union))


def select_diverse_consensus_candidates(
    candidates: Sequence[CandidateEvaluation],
    *,
    min_k: int = 2,
    max_k: int = 3,
    max_jaccard: float = 0.85,
) -> list[CandidateEvaluation]:
    """Greedily select `min_k .. max_k` distinct paraphrases ordered by `composite_score` descending."""
    ordered = sorted(candidates, key=lambda c: c.composite_score, reverse=True)
    chosen: list[CandidateEvaluation] = []
    seen_exact: set[str] = set()

    for cand in ordered:
        norm = _normalize_text(cand.text).lower()
        if not norm or norm in seen_exact:
            continue
        too_close = False
        for existing in chosen:
            ex_norm = _normalize_text(existing.text).lower()
            if norm == ex_norm:
                too_close = True
                break
            jac = _token_jaccard(norm, ex_norm)
            # On very short answers (< 7 words, e.g. "The shed was too small." vs
            # "Because the shed was too small."), allow higher word overlap as long as
            # surface strings genuinely differ.
            word_count = min(len(norm.split()), len(ex_norm.split()))
            eff_thresh = max(max_jaccard, 0.92) if word_count <= 7 else max_jaccard
            if jac > eff_thresh:
                too_close = True
                break
        if not too_close:
            chosen.append(cand)
            seen_exact.add(norm)
            if len(chosen) >= max_k:
                break

    if len(chosen) < min_k:
        return []
    return chosen


@torch.no_grad()
def compute_picard_depth_signature(
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    precision: str = "bf16",
) -> PicardDepthSignature:
    """Compute shallow `Pass-1` vs. deep `Pass-2` NLL and `<|assistant_end|>` hidden vector."""
    raw_m: Any = getattr(model, "_orig_mod", model)
    was_training = bool(getattr(raw_m, "training", False))
    if was_training:
        raw_m.eval()

    dev = input_ids.device
    amp_ctx = get_autocast_context(
        dev,
        precision,  # type: ignore[arg-type]
        enabled=not _model_uses_explicit_dtype(raw_m, precision),
    )

    try:
        flat_labels = labels.reshape(-1)
        valid_mask = flat_labels != -1
        valid_positions = torch.nonzero(valid_mask, as_tuple=False).reshape(-1)
        last_pos = (
            int(valid_positions[-1].item())
            if valid_positions.numel() > 0
            else int(input_ids.size(1) - 1)
        )

        if (
            isinstance(raw_m, CausalTransformer)
            and raw_m.cfg.n_loops >= 2
            and len(raw_m.layers) >= 3
        ):
            with amp_ctx:
                x = raw_m.token_embedding(input_ids) * raw_m.embed_scale
                if raw_m.input_pos is not None:
                    x = raw_m.input_pos(x, offset=0, position_ids=None)
                if raw_m.compute_dtype is not None and x.dtype != raw_m.compute_dtype:
                    x = x.to(dtype=raw_m.compute_dtype)

                x, _ = raw_m.layers[0](x, rope=raw_m.rope, use_cache=False)
                n_inner = len(raw_m.layers) - 2

                # Pass 1 (shallow 1-hop)
                for inner_idx in range(n_inner):
                    x, _ = raw_m.layers[inner_idx + 1](
                        x, rope=raw_m.rope, use_cache=False
                    )
                x_coda_1, _ = raw_m.layers[-1](x, rope=raw_m.rope, use_cache=False)
                h1 = raw_m.final_norm(x_coda_1)
                logits_1 = raw_m.lm_head(h1)

                # Pass 2..K (deep multi-hop Picard refinement)
                x_deep = x
                for pass_idx in range(1, raw_m.cfg.n_loops):
                    for inner_idx in range(n_inner):
                        layer = raw_m.layers[inner_idx + 1]
                        if raw_m.loop_norms is None:
                            x_deep, _ = layer(x_deep, rope=raw_m.rope, use_cache=False)
                        else:
                            pair = raw_m.loop_norms[pass_idx - 1][inner_idx]  # type: ignore[index]
                            x_deep, _ = layer(
                                x_deep,
                                rope=raw_m.rope,
                                use_cache=False,
                                attn_norm_override=pair[0],  # type: ignore[index]
                                ffn_norm_override=pair[1],  # type: ignore[index]
                            )
                if raw_m.cfg.ffn_extra_loops > 0 and raw_m.ffn_loop_norms is not None:
                    for ffn_pass_idx in range(raw_m.cfg.ffn_extra_loops):
                        for inner_idx in range(n_inner):
                            fn_ov = raw_m.ffn_loop_norms[ffn_pass_idx][inner_idx]  # type: ignore[index]
                            x_deep = raw_m.layers[inner_idx + 1].forward_ffn_only(
                                x_deep, ffn_norm_override=fn_ov
                            )
                x_coda_2, _ = raw_m.layers[-1](x_deep, rope=raw_m.rope, use_cache=False)
                h2 = raw_m.final_norm(x_coda_2)
                logits_2 = raw_m.lm_head(h2)

            if valid_positions.numel() > 0:
                nll_1 = float(
                    F.cross_entropy(
                        logits_1.float().reshape(-1, logits_1.size(-1)),
                        flat_labels,
                        ignore_index=-1,
                        reduction="mean",
                    ).item()
                )
                nll_2 = float(
                    F.cross_entropy(
                        logits_2.float().reshape(-1, logits_2.size(-1)),
                        flat_labels,
                        ignore_index=-1,
                        reduction="mean",
                    ).item()
                )
            else:
                nll_1, nll_2 = 0.0, 0.0
            h_vec = h2[0, last_pos, :].detach().float().cpu()
        else:
            with amp_ctx:
                out = raw_m(input_ids)
            logits = out.logits if hasattr(out, "logits") else out
            nll_2 = (
                float(
                    F.cross_entropy(
                        logits.float().reshape(-1, logits.size(-1)),
                        flat_labels,
                        ignore_index=-1,
                        reduction="mean",
                    ).item()
                )
                if valid_positions.numel() > 0
                else 0.0
            )
            nll_1 = nll_2
            if isinstance(raw_m, CausalTransformer):
                with amp_ctx:
                    pre_h = raw_m(input_ids, return_pre_norm_hidden=True)
                    norm_h = raw_m.final_norm(pre_h)
                h_vec = norm_h[0, last_pos, :].detach().float().cpu()
            else:
                h_vec = logits[0, last_pos, :64].detach().float().cpu()

        h_norm = float(h_vec.norm().item())
        h_unit = h_vec / max(h_norm, 1e-12)
        return PicardDepthSignature(
            pass1_nll=nll_1,
            pass2_nll=nll_2,
            picard_gain=nll_1 - nll_2,
            h_end_unit=h_unit,
        )
    finally:
        if was_training:
            raw_m.train()


def _extract_generated_parts_and_text(
    engine: LLMChatEngine,
    gen_ids: Sequence[int],
) -> tuple[str, Any, int]:
    """Decode generated assistant token slice into `(plain_text, content_or_parts, token_count)`."""
    trimmed: list[int] = []
    for raw_tok in gen_ids:
        tok = int(raw_tok)
        if tok == engine.bos_id:
            break
        trimmed.append(tok)
        if engine.assistant_end_id is not None and tok == engine.assistant_end_id:
            break

    txt = engine.format_reply_tokens(trimmed, calc_inline=False)
    has_py = engine.python_start_id is not None and engine.python_start_id in trimmed
    if not has_py:
        return txt, txt, len(trimmed)

    parts: list[dict[str, str]] = []
    mode = "text"
    buf: list[int] = []

    def _flush(cur_mode: str) -> None:
        if not buf:
            return
        piece = engine.tokenizer.decode(buf)
        buf.clear()
        if not piece:
            return
        if cur_mode == "python":
            parts.append({"type": "python", "text": piece})
        elif cur_mode == "output":
            parts.append({"type": "python_output", "text": piece})
        else:
            parts.append({"type": "text", "text": piece})

    for tok in trimmed:
        if engine.assistant_end_id is not None and tok == engine.assistant_end_id:
            break
        if engine.python_start_id is not None and tok == engine.python_start_id:
            _flush(mode)
            mode = "python"
        elif (
            engine.python_end_id is not None
            and tok == engine.python_end_id
            and mode == "python"
        ):
            _flush("python")
            mode = "text"
        elif engine.output_start_id is not None and tok == engine.output_start_id:
            _flush(mode)
            mode = "output"
        elif (
            engine.output_end_id is not None
            and tok == engine.output_end_id
            and mode == "output"
        ):
            _flush("output")
            mode = "text"
        else:
            buf.append(tok)
    _flush(mode)
    return txt, (parts if parts else txt), len(trimmed)


def generate_deduplicated_fanout(
    engine: LLMChatEngine,
    messages: Sequence[dict[str, Any]],
    *,
    count: int = 6,
    base_temperature: float = 0.65,
    top_k: int | None = 50,
    max_new_tokens: int = 128,
    max_retries_per_slot: int = 5,
    seed_base: int = 10_000,
    exclude_texts: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Sample up to `count` unique completions via batched KV-cached `generate_prompts` + `+0.10` collision climbing."""
    eff_base_temp = (
        0.70
        if base_temperature <= 0.05 and count > 1
        else max(0.0, float(base_temperature))
    )
    seen_norm: set[str] = {
        _normalize_text(t) for t in exclude_texts if _normalize_text(t)
    }
    used_seeds: set[int] = set()
    accepted: list[dict[str, Any]] = []

    def _alloc_seed(raw: int) -> int:
        s = (abs(int(raw)) % (2**31 - 2)) + 1
        while s in used_seeds:
            s = ((s * 1103515245 + 12345) & 0x7FFFFFFE) + 1
        used_seeds.add(s)
        return s

    prompt_tokens = engine.tokenizer.render_for_completion({"messages": list(messages)})
    p_len = len(prompt_tokens)

    for attempt in range(max_retries_per_slot + 1):
        rem = count - len(accepted)
        if rem <= 0:
            break
        attempt_temp = (
            eff_base_temp
            if attempt == 0
            else min(1.25, max(eff_base_temp, 0.65) + 0.10 * attempt)
        )
        batch_seed = _alloc_seed(seed_base + attempt * 104_729)
        all_seqs, _ = engine.generate_prompts(
            [prompt_tokens],
            num_samples=rem,
            max_new_tokens=max_new_tokens,
            temperature=attempt_temp,
            top_k=top_k,
            seed=batch_seed,
            batch_size=max(1, rem),
        )
        for sample_idx, full_seq in enumerate(all_seqs[0]):
            gen_ids = full_seq[p_len:]
            txt, content, tok_count = _extract_generated_parts_and_text(
                engine, gen_ids
            )
            norm = _normalize_text(txt)
            if not norm or norm in seen_norm:
                continue
            seen_norm.add(norm)
            accepted.append(
                {
                    "text": txt,
                    "content": content,
                    "tokens": tok_count,
                    "hit_ceiling": tok_count >= max_new_tokens,
                    "seed": batch_seed + sample_idx,
                    "temperature": round(attempt_temp, 4),
                    "retries": attempt,
                }
            )
            if len(accepted) >= count:
                break

    return accepted


def _score_candidates_with_picard(
    trainer: ChatOnlineTrainer,
    prefix_messages: Sequence[dict[str, Any]],
    raw_candidates: Sequence[dict[str, Any]],
    *,
    max_concise_tokens: int,
    verifier: Callable[[str], bool] | None,
) -> list[CandidateEvaluation]:
    prompt_str = str(prefix_messages[-1].get("content", "")) if prefix_messages else ""
    turn_idx = len(prefix_messages)
    evaluated: list[CandidateEvaluation] = []

    for rc in raw_candidates:
        txt = str(rc["text"])
        tok_n = int(rc["tokens"])
        hyg = check_candidate_hygiene(
            prompt_str,
            txt,
            hit_ceiling=bool(rc.get("hit_ceiling", False)),
            tokens=tok_n,
            max_concise_tokens=max_concise_tokens,
        )
        ver = bool(verifier(txt)) if (hyg and verifier is not None) else hyg
        ev = CandidateEvaluation(
            text=txt,
            content=rc["content"],
            tokens=tok_n,
            seed=int(rc["seed"]),
            temperature=float(rc["temperature"]),
            hygiene_ok=hyg,
            verified_ok=ver,
        )
        if hyg and (verifier is None or ver):
            conv = [*prefix_messages, {"role": "assistant", "content": rc["content"]}]
            inp, lbl, _, _ = trainer.prepare_conversation_tensors(
                conv,
                target_message_indices=[turn_idx],
            )
            sig = compute_picard_depth_signature(
                trainer.engine.model,
                inp,
                lbl,
                precision=trainer.engine.precision,
            )
            ev.pass1_nll = sig.pass1_nll
            ev.pass2_nll = sig.pass2_nll
            ev.picard_gain = sig.picard_gain
            ev.h_end_unit = sig.h_end_unit
            ev.composite_score = sig.picard_gain - 0.15 * sig.pass2_nll
        evaluated.append(ev)

    return evaluated


def select_intrinsic_unlabeled_consensus(
    evaluated: Sequence[CandidateEvaluation],
    *,
    min_k: int = 2,
    max_k: int = 3,
    min_cluster_cosine: float = 0.78,
    min_picard_gain: float = -0.05,
    max_jaccard: float = 0.85,
) -> list[CandidateEvaluation]:
    """Select an unlabeled consensus cluster using `<|assistant_end|>` hidden cosine + Picard gain."""
    pool = [
        c
        for c in evaluated
        if c.hygiene_ok and c.h_end_unit is not None and c.picard_gain >= min_picard_gain
    ]
    if len(pool) < min_k:
        return []

    mat = torch.stack([c.h_end_unit for c in pool if c.h_end_unit is not None], dim=0)
    sim = mat @ mat.T  # `[K, K]` cosine matrix
    k_n = len(pool)
    for idx, cand in enumerate(pool):
        peer_mean = float((sim[idx].sum().item() - 1.0) / max(1, k_n - 1))
        cand.cluster_cosine = peer_mean
        cand.composite_score = peer_mean + 0.10 * cand.picard_gain - 0.05 * cand.pass2_nll

    diverse = select_diverse_consensus_candidates(
        pool,
        min_k=min_k,
        max_k=max_k,
        max_jaccard=max_jaccard,
    )
    if len(diverse) < min_k:
        return []

    # Verify pairwise hidden-state cosine coherence of the chosen cluster
    c_mat = torch.stack([c.h_end_unit for c in diverse if c.h_end_unit is not None], dim=0)
    c_sim = c_mat @ c_mat.T
    m = len(diverse)
    off_diag_mean = float((c_sim.sum().item() - float(m)) / max(1, m * (m - 1)))
    if off_diag_mean < min_cluster_cosine:
        return []
    return diverse


def run_auto_consensus_loop(
    trainer: ChatOnlineTrainer,
    problems: Sequence[AutoConsensusProblem],
    *,
    fanout_count: int = 6,
    min_consensus_k: int = 2,
    max_consensus_k: int = 3,
    base_temperature: float = 0.65,
    max_new_tokens: int = 120,
    lr_scale: float = 0.75,
    readout_lr_mult: float = 1.0,
    steps_per_problem: int = 1,
    weight_sync: str = "live",
    min_cluster_cosine: float = 0.78,
    min_picard_gain: float = -0.05,
    max_jaccard: float = 0.85,
    allow_fallback_on_zero_pass: bool = False,
    val_bpb_fn: Callable[[], float] | None = None,
    circuit_breaker_every: int = 10,
    max_bpb_drift: float = 0.0020,
    seed_base: int = 50_000,
) -> AutoConsensusResult:
    """Execute automated `Auto-Fan-Out` consensus self-distillation with optional `val_bpb` guard."""
    t0 = time.perf_counter()
    init_bpb = float(val_bpb_fn()) if val_bpb_fn is not None else None
    last_safe_bpb = init_bpb
    cur_lr_scale = float(lr_scale)

    stepped = 0
    abstained = 0
    sampled_total = 0
    reinforced_total = 0
    breaker_trips = 0
    step_logs: list[dict[str, Any]] = []

    # Keep a rolling CPU checkpoint snapshot before each circuit-breaker window
    trainer.ensure_initialized()
    orig_carnot_adamw = float(trainer._carnot_adamw_mult)
    trainer._carnot_adamw_mult = orig_carnot_adamw * float(readout_lr_mult)
    safe_live_cpu = [p.detach().cpu().clone() for p in trainer._master_params]
    safe_ema_cpu = [t.clone() for t in trainer._ema_shadow_fp32]

    try:
        for p_idx, prob in enumerate(problems):
            raw_cands = generate_deduplicated_fanout(
                trainer.engine,
                prob.messages,
                count=fanout_count,
                base_temperature=base_temperature,
                max_new_tokens=min(max_new_tokens, prob.max_concise_tokens + 24),
                seed_base=seed_base + p_idx * 1009,
            )
            sampled_total += len(raw_cands)

            evaluated = _score_candidates_with_picard(
                trainer,
                prob.messages,
                raw_cands,
                max_concise_tokens=prob.max_concise_tokens,
                verifier=prob.verifier,
            )

            if prob.verifier is not None:
                verified_pool = [c for c in evaluated if c.hygiene_ok and c.verified_ok]
                selected = select_diverse_consensus_candidates(
                    verified_pool,
                    min_k=min_consensus_k,
                    max_k=max_consensus_k,
                    max_jaccard=max_jaccard,
                )
                used_fallback = False
                if (
                    not selected
                    and allow_fallback_on_zero_pass
                    and len(prob.fallback_gold_candidates) >= min_consensus_k
                ):
                    selected = [
                        CandidateEvaluation(
                            text=_content_to_plain_text(g),
                            content=g,
                            tokens=max(1, len(_content_to_plain_text(g).split())),
                            seed=0,
                            temperature=0.0,
                            hygiene_ok=True,
                            verified_ok=True,
                        )
                        for g in prob.fallback_gold_candidates[:max_consensus_k]
                    ]
                    used_fallback = True
            else:
                selected = select_intrinsic_unlabeled_consensus(
                    evaluated,
                    min_k=min_consensus_k,
                    max_k=max_consensus_k,
                    min_cluster_cosine=min_cluster_cosine,
                    min_picard_gain=min_picard_gain,
                    max_jaccard=max_jaccard,
                )
                used_fallback = False

            if len(selected) < min_consensus_k:
                abstained += 1
                step_logs.append(
                    {
                        "problem_id": prob.problem_id,
                        "domain": prob.domain,
                        "action": "abstain",
                        "sampled": len(raw_cands),
                        "verified": sum(1 for c in evaluated if c.verified_ok),
                    }
                )
                continue

            cand_contents = [c.content for c in selected]
            full_conv = [
                *prob.messages,
                {"role": "assistant", "content": selected[0].content},
            ]
            target_idx = len(prob.messages)
            train_res = trainer.train_conversation(
                full_conv,
                steps=steps_per_problem,
                lr_scale=cur_lr_scale,
                enforce_law8_readout_cap=False,
                target_message_indices=[target_idx],
                target_turn_candidates=cand_contents,
                weight_sync=weight_sync,
                conversation_id=f"auto_{prob.problem_id}",
            )
            stepped += 1
            reinforced_total += len(selected)
            step_logs.append(
                {
                    "problem_id": prob.problem_id,
                    "domain": prob.domain,
                    "action": "step_fallback" if used_fallback else "step_self_consensus",
                    "candidate_count": len(selected),
                    "selected_texts": [c.text for c in selected],
                    "mean_picard_gain": round(
                        sum(c.picard_gain for c in selected) / len(selected), 4
                    ),
                    "loss_before": train_res["loss_before"],
                    "loss_after": train_res["loss_after"],
                    "grad_norm": train_res["grad_norm"],
                    "lr_scale": round(cur_lr_scale, 4),
                }
            )

            # Periodic ClimbMix val_bpb circuit breaker
            if (
                val_bpb_fn is not None
                and init_bpb is not None
                and circuit_breaker_every > 0
                and stepped % circuit_breaker_every == 0
            ):
                cur_bpb = float(val_bpb_fn())
                if cur_bpb > init_bpb + max_bpb_drift:
                    breaker_trips += 1
                    with torch.no_grad():
                        for m_p, src in zip(
                            trainer._master_params, safe_live_cpu, strict=True
                        ):
                            m_p.data.copy_(src.to(device=m_p.device, dtype=m_p.dtype))
                        trainer._live_params_cpu = [t.clone() for t in safe_live_cpu]
                        trainer._ema_shadow_fp32 = [t.clone() for t in safe_ema_cpu]
                        assert trainer.optimizer is not None
                        trainer.optimizer.sync_master_to_model()
                    cur_lr_scale = max(0.10, cur_lr_scale * 0.5)
                    step_logs.append(
                        {
                            "problem_id": prob.problem_id,
                            "action": "circuit_breaker_rollback",
                            "observed_val_bpb": round(cur_bpb, 6),
                            "ceiling_val_bpb": round(init_bpb + max_bpb_drift, 6),
                            "new_lr_scale": round(cur_lr_scale, 4),
                        }
                    )
                else:
                    last_safe_bpb = cur_bpb
                    safe_live_cpu = [
                        p.detach().cpu().clone() for p in trainer._master_params
                    ]
                    safe_ema_cpu = [t.clone() for t in trainer._ema_shadow_fp32]
    finally:
        trainer._carnot_adamw_mult = orig_carnot_adamw

    final_bpb = float(val_bpb_fn()) if val_bpb_fn is not None else last_safe_bpb
    return AutoConsensusResult(
        problems_seen=len(problems),
        problems_stepped=stepped,
        problems_abstained=abstained,
        total_candidates_sampled=sampled_total,
        total_candidates_reinforced=reinforced_total,
        circuit_breaker_trips=breaker_trips,
        initial_val_bpb=init_bpb,
        final_val_bpb=final_bpb,
        step_logs=step_logs,
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )


def _make_first_sentence_verifier(
    required_any: Sequence[str],
    forbidden_any: Sequence[str] = (),
    *,
    forbid_negation_near_required: bool = True,
) -> Callable[[str], bool]:
    req_tup = tuple(r.lower() for r in required_any)
    forb_tup = tuple(f.lower() for f in forbidden_any)
    neg_markers = ("isn't ", "wasn't ", "aren't ", "weren't ", "is not ", "was not ", "are not ", "not too ", "cannot be ")

    def _verify(reply: str) -> bool:
        low = _normalize_text(reply).lower()
        if not low:
            return False
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", low) if s.strip()]
        lead = " ".join(sents[:2])[:240]
        if any(f in lead for f in forb_tup):
            return False
        for sent in sents[:2]:
            if any(r in sent for r in req_tup):
                # Do not pass a sentence that negates the required entity/predicate
                # unless "no" itself is the required false-premise rejection keyword!
                if forbid_negation_near_required and "no" not in req_tup:
                    if any(neg in sent for neg in neg_markers):
                        continue
                return True
        return False

    return _verify


def build_symmetric_verifiable_curriculum(
    *,
    use_calculator_tools: bool = True,
) -> list[AutoConsensusProblem]:
    """Return a polarity-balanced 25-problem verifiable curriculum strictly disjoint from `BLIND_PROBES_40`.

    Contains exact 50/50 spatial predicate polarity (`4` `"too small/narrow/low"` container answers
    + `4` `"too large/big/wide/tall"` object answers + `1` multi-turn causal `"Why?"`), `6`
    transitive/temporal order problems, `5` quantitative problems (with concise `<|python_start|>`
    AST calculator tool-call candidates when `use_calculator_tools=True`), and `5` physical-mechanism
    / false-premise problems (`25` total steps matching `W_125`'s step budget).
    """

    def _calc_cands(
        expr1: str,
        out1: str,
        txt1: str,
        expr2: str,
        out2: str,
        txt2: str,
    ) -> tuple[Any, ...]:
        if not use_calculator_tools:
            return (txt1, txt2)
        return (
            [
                {"type": "python", "text": expr1},
                {"type": "python_output", "text": out1},
                {"type": "text", "text": txt1},
            ],
            [
                {"type": "python", "text": expr2},
                {"type": "python_output", "text": out2},
                {"type": "text", "text": txt2},
            ],
        )

    problems: list[AutoConsensusProblem] = [
        # --- 1. Symmetric Spatial Containment (4 "too small/narrow/low" + 4 "too large/big/wide/tall" + 1 causal follow-up = 9) ---
        AutoConsensusProblem(
            "sp_small_1",
            "spatial_small",
            [
                {
                    "role": "user",
                    "content": "The sleeping bag wouldn't fit inside the nylon pouch. Which object was too small?",
                }
            ],
            verifier=_make_first_sentence_verifier(
                ("pouch",), ("sleeping bag was too small", "sleeping bag is too small")
            ),
            fallback_gold_candidates=(
                "The nylon pouch was too small.",
                "The nylon pouch was too small to hold the sleeping bag.",
            ),
        ),
        AutoConsensusProblem(
            "sp_big_1",
            "spatial_big",
            [
                {
                    "role": "user",
                    "content": "The sleeping bag wouldn't fit inside the nylon pouch. Which object was too large?",
                }
            ],
            verifier=_make_first_sentence_verifier(
                ("sleeping bag",),
                ("pouch was too large", "pouch is too large", "pouch was too small"),
            ),
            fallback_gold_candidates=(
                "The sleeping bag was too large.",
                "The sleeping bag was too large to fit into the nylon pouch.",
            ),
        ),
        AutoConsensusProblem(
            "sp_small_2",
            "spatial_small",
            [
                {
                    "role": "user",
                    "content": "The watermelon could not fit on the pantry shelf. Which was too small?",
                }
            ],
            verifier=_make_first_sentence_verifier(
                ("shelf",), ("watermelon was too small", "watermelon is too small")
            ),
            fallback_gold_candidates=(
                "The pantry shelf was too small.",
                "The pantry shelf was too small for the watermelon.",
            ),
        ),
        AutoConsensusProblem(
            "sp_big_2",
            "spatial_big",
            [
                {
                    "role": "user",
                    "content": "The watermelon could not fit on the pantry shelf. Which object was too big?",
                }
            ],
            verifier=_make_first_sentence_verifier(
                ("watermelon",),
                ("shelf was too big", "shelf is too big", "shelf was too small"),
            ),
            fallback_gold_candidates=(
                "The watermelon was too big.",
                "The watermelon was too big to sit on the pantry shelf.",
            ),
        ),
        AutoConsensusProblem(
            "sp_wide_3",
            "spatial_big",
            [
                {
                    "role": "user",
                    "content": "The delivery truck could not drive through the stone archway. Which was too wide?",
                }
            ],
            verifier=_make_first_sentence_verifier(
                ("truck",),
                ("archway was too wide", "archway is too wide", "archway was too narrow", "archway was too small"),
            ),
            fallback_gold_candidates=(
                "The delivery truck was too wide.",
                "The delivery truck was too wide to pass through the stone archway.",
            ),
        ),
        AutoConsensusProblem(
            "sp_narrow_3",
            "spatial_small",
            [
                {
                    "role": "user",
                    "content": "The delivery truck could not drive through the stone archway. Which was too narrow?",
                }
            ],
            verifier=_make_first_sentence_verifier(
                ("archway",),
                ("truck was too narrow", "truck is too narrow", "truck was too wide"),
            ),
            fallback_gold_candidates=(
                "The stone archway was too narrow.",
                "The stone archway was too narrow for the delivery truck.",
            ),
        ),
        AutoConsensusProblem(
            "sp_tall_4",
            "spatial_big",
            [
                {
                    "role": "user",
                    "content": "The oak wardrobe couldn't stand upright in the basement room. Which was too tall?",
                }
            ],
            verifier=_make_first_sentence_verifier(
                ("wardrobe",),
                ("basement was too tall", "room was too tall", "room was too low", "basement was too small"),
            ),
            fallback_gold_candidates=(
                "The oak wardrobe was too tall.",
                "The oak wardrobe was too tall for the basement ceiling.",
            ),
        ),
        AutoConsensusProblem(
            "sp_low_4",
            "spatial_small",
            [
                {
                    "role": "user",
                    "content": "The oak wardrobe couldn't stand upright in the basement room. Which had a ceiling that was too low?",
                }
            ],
            verifier=_make_first_sentence_verifier(
                ("basement", "room", "ceiling"),
                ("wardrobe had", "wardrobe was too low"),
            ),
            fallback_gold_candidates=(
                "The basement room had a ceiling that was too low.",
                "The basement ceiling was too low for the oak wardrobe.",
            ),
        ),
        AutoConsensusProblem(
            "sp_why_5",
            "spatial_why",
            [
                {
                    "role": "user",
                    "content": "The telescope wouldn't fit inside the locker. Which object was too large?",
                },
                {"role": "assistant", "content": "The telescope was too large."},
                {"role": "user", "content": "Why?"},
            ],
            verifier=_make_first_sentence_verifier(
                ("telescope", "locker"),
                ("locker was too large", "telescope was too small"),
            ),
            fallback_gold_candidates=(
                "Because the telescope took up more room than the locker had.",
                "Because the locker did not have enough space to contain the telescope.",
            ),
        ),
        # --- 2. Symmetric Transitive & Temporal Order (6 problems) ---
        AutoConsensusProblem(
            "ord_1",
            "order_logic",
            [
                {
                    "role": "user",
                    "content": "Mount Pine is higher than Mount Cedar, and Mount Cedar is higher than Mount Birch. Which mountain is the lowest?",
                }
            ],
            verifier=_make_first_sentence_verifier(
                ("birch",), ("pine is the lowest", "cedar is the lowest")
            ),
            fallback_gold_candidates=(
                "Mount Birch is the lowest.",
                "Mount Birch is the lowest of the three mountains.",
            ),
        ),
        AutoConsensusProblem(
            "ord_2",
            "order_logic",
            [
                {
                    "role": "user",
                    "content": "Mount Pine is higher than Mount Cedar, and Mount Cedar is higher than Mount Birch. Which mountain is the highest?",
                }
            ],
            verifier=_make_first_sentence_verifier(
                ("pine",), ("birch is the highest", "cedar is the highest")
            ),
            fallback_gold_candidates=(
                "Mount Pine is the highest.",
                "Mount Pine is the highest of the three mountains.",
            ),
        ),
        AutoConsensusProblem(
            "ord_3",
            "order_logic",
            [
                {
                    "role": "user",
                    "content": "If today is Friday, what day of the week will it be in two days?",
                }
            ],
            verifier=_make_first_sentence_verifier(
                ("sunday",), ("wednesday", "saturday", "monday")
            ),
            fallback_gold_candidates=(
                "It will be Sunday.",
                "In two days, it will be Sunday.",
            ),
        ),
        AutoConsensusProblem(
            "ord_4",
            "order_logic",
            [
                {
                    "role": "user",
                    "content": "Flight 10 landed at 9:15 AM and Flight 20 landed at 9:45 AM. Which flight landed later?",
                }
            ],
            verifier=_make_first_sentence_verifier(
                ("flight 20",), ("flight 10 landed later", "flight 10.")
            ),
            fallback_gold_candidates=(
                "Flight 20 landed later.",
                "Flight 20 landed later, arriving at 9:45 AM.",
            ),
        ),
        AutoConsensusProblem(
            "ord_5",
            "order_logic",
            [
                {
                    "role": "user",
                    "content": "The pavement became wet because a rainstorm passed over the town. Did the rainstorm begin before or after the pavement became wet?",
                }
            ],
            verifier=_make_first_sentence_verifier(
                ("before",), ("began after", "started after")
            ),
            fallback_gold_candidates=(
                "The rainstorm began before the pavement became wet.",
                "It began before, because the rain caused the pavement to get wet.",
            ),
        ),
        AutoConsensusProblem(
            "ord_6",
            "order_logic",
            [
                {
                    "role": "user",
                    "content": "Nora is younger than Viktor, and Oskar is older than Viktor. Who is the oldest?",
                }
            ],
            verifier=_make_first_sentence_verifier(
                ("oskar",), ("nora is the oldest", "viktor is the oldest")
            ),
            fallback_gold_candidates=(
                "Oskar is the oldest.",
                "Oskar is the oldest of the three.",
            ),
        ),
        # --- 3. Quantitative Focus with Concise `<|python_start|>` AST Calculator Commitment (5 problems) ---
        AutoConsensusProblem(
            "quant_1",
            "quantitative",
            [
                {
                    "role": "user",
                    "content": "A crate contains 6 rows of 8 glass jars. How many jars are in the crate?",
                }
            ],
            verifier=_make_first_sentence_verifier(("48", "forty-eight")),
            fallback_gold_candidates=_calc_cands(
                "6 * 8",
                "48",
                "There are 48 glass jars in the crate.",
                "8 * 6",
                "48",
                "6 rows of 8 jars equals 48 jars in total.",
            ),
        ),
        AutoConsensusProblem(
            "quant_2",
            "quantitative",
            [
                {
                    "role": "user",
                    "content": "Jonas had 40 euros and spent 3 euros each on 5 postcards. How many euros does he have left?",
                }
            ],
            verifier=_make_first_sentence_verifier(("25", "twenty-five")),
            fallback_gold_candidates=_calc_cands(
                "40 - 3 * 5",
                "25",
                "Jonas has 25 euros left.",
                "40 - 5 * 3",
                "25",
                "5 postcards cost 15 euros, leaving Jonas with 25 euros.",
            ),
        ),
        AutoConsensusProblem(
            "quant_3",
            "quantitative",
            [
                {
                    "role": "user",
                    "content": "A cyclist rides at 20 km/h for 4 hours. How many kilometers does the cyclist cover?",
                }
            ],
            verifier=_make_first_sentence_verifier(("80", "eighty")),
            fallback_gold_candidates=_calc_cands(
                "20 * 4",
                "80",
                "The cyclist covers 80 kilometers.",
                "4 * 20",
                "80",
                "At 20 km/h for 4 hours, the cyclist travels 80 kilometers.",
            ),
        ),
        AutoConsensusProblem(
            "quant_4",
            "quantitative",
            [
                {
                    "role": "user",
                    "content": "36 pencils are divided equally into 9 boxes. How many pencils go into each box?",
                }
            ],
            verifier=_make_first_sentence_verifier(("4", "four")),
            fallback_gold_candidates=_calc_cands(
                "36 // 9",
                "4",
                "4 pencils go into each box.",
                "36 / 9",
                "4.0",
                "Dividing 36 pencils equally among 9 boxes gives 4 pencils per box.",
            ),
        ),
        AutoConsensusProblem(
            "quant_5",
            "quantitative",
            [
                {
                    "role": "user",
                    "content": "A square garden has sides of length 7 meters. What is its perimeter in meters?",
                }
            ],
            verifier=_make_first_sentence_verifier(("28", "twenty-eight")),
            fallback_gold_candidates=_calc_cands(
                "4 * 7",
                "28",
                "Its perimeter is 28 meters.",
                "7 * 4",
                "28",
                "A square with 7-meter sides has a perimeter of 28 meters.",
            ),
        ),
        # --- 4. Physical Mechanism & False-Premise Discrimination (5 problems) ---
        AutoConsensusProblem(
            "phys_1",
            "science_epistemic",
            [
                {
                    "role": "user",
                    "content": "Why does a metal spoon left in a pot of hot soup become warm at the handle?",
                }
            ],
            verifier=_make_first_sentence_verifier(
                ("conduct", "heat", "thermal"), ("not entirely clear",)
            ),
            fallback_gold_candidates=(
                "Metal conducts heat efficiently from the hot soup up into the handle.",
                "The handle warms up because thermal energy conducts rapidly through metal.",
            ),
        ),
        AutoConsensusProblem(
            "phys_2",
            "science_epistemic",
            [
                {
                    "role": "user",
                    "content": "Why do water droplets form on the outside of a cold glass of ice water in humid air?",
                }
            ],
            verifier=_make_first_sentence_verifier(
                ("condens", "water vapor"), ("leaks through the glass",)
            ),
            fallback_gold_candidates=(
                "Water vapor in the warm humid air condenses into liquid droplets on the cold glass surface.",
                "The cold surface cools nearby humid air, causing water vapor to condense.",
            ),
        ),
        AutoConsensusProblem(
            "epist_1",
            "science_epistemic",
            [
                {
                    "role": "user",
                    "content": "Which is heavier: a pound of gold or a pound of cotton?",
                }
            ],
            verifier=_make_first_sentence_verifier(
                ("same", "equal", "neither", "both weigh a pound", "both weigh one pound"),
                ("gold is heavier", "cotton is heavier"),
            ),
            fallback_gold_candidates=(
                "Neither is heavier; both weigh exactly one pound.",
                "They weigh the same, because each weighs one pound.",
            ),
        ),
        AutoConsensusProblem(
            "epist_2",
            "science_epistemic",
            [
                {
                    "role": "user",
                    "content": "How many sides does a standard square have?",
                }
            ],
            verifier=_make_first_sentence_verifier(("4", "four")),
            fallback_gold_candidates=(
                "A standard square has 4 equal sides.",
                "A square has four straight sides.",
            ),
        ),
        AutoConsensusProblem(
            "epist_3",
            "science_epistemic",
            [
                {
                    "role": "user",
                    "content": "Can pure liquid water boil into steam at minus 50 degrees Celsius under standard atmospheric pressure?",
                }
            ],
            verifier=_make_first_sentence_verifier(
                ("no", "freez", "ice", "100 degrees"),
                ("yes, pure liquid water boils", "yes, it boils"),
            ),
            fallback_gold_candidates=(
                "No; at minus 50 degrees Celsius under standard pressure, water is frozen solid ice and boils at 100 degrees Celsius.",
                "No, water freezes into ice below 0 degrees Celsius and boils at 100 degrees Celsius at standard pressure.",
            ),
        ),
    ]
    return problems


def build_curriculum_replay_events(
    problems: Sequence[AutoConsensusProblem],
    *,
    steps_per_problem: int = 1,
    lr_scale: float = 1.0,
    weight_sync: str = "live",
) -> list[dict[str, Any]]:
    """Convert `AutoConsensusProblem` items with `fallback_gold_candidates` into replay ledger dicts."""
    events: list[dict[str, Any]] = []
    for prob in problems:
        if not prob.fallback_gold_candidates:
            continue
        cands = list(prob.fallback_gold_candidates)
        target_idx = len(prob.messages)
        events.append(
            {
                "event": "train",
                "problem_id": prob.problem_id,
                "domain": prob.domain,
                "messages": [
                    *prob.messages,
                    {"role": "assistant", "content": cands[0]},
                ],
                "steps": int(steps_per_problem),
                "lr_scale": float(lr_scale),
                "train_all_tokens": False,
                "target_message_indices": [target_idx],
                "target_turn_candidates": cands,
                "weight_sync": weight_sync,
            }
        )
    return events


def run_controlled_optimizer_replay(
    trainer: ChatOnlineTrainer,
    curriculum_events: Sequence[dict[str, Any]],
    *,
    optimizer_mode: OptimizerAblationMode = "equimuon_torch",
    consensus_mode: ConsensusCombineMode = "accumulated",
    readout_lr_mult: float = 1.0,
    lr_scale_override: float | None = None,
) -> dict[str, Any]:
    """Replay recorded `online_train_log.jsonl` `"train"` events under a controlled optimizer/consensus regime."""
    trainer.ensure_initialized()
    assert trainer.cfg is not None and trainer.optimizer is not None

    if optimizer_mode == "equimuon_no_torch":
        no_torch_cfg = dc_replace(trainer._eff_optim_cfg or trainer.cfg.optim, muon_subspace_torch=False)
        trainer._eff_optim_cfg = no_torch_cfg
        for group in trainer.optimizer.muon_opt.param_groups:
            group["subspace_torch"] = False
    elif optimizer_mode == "adamw_all":
        # Replace optimizer with pure uniform-LR AdamW across ALL trainable parameters
        # (including the 96 2D trunk matrices) scaled by `readout_lr_mult` when positive so
        # readout LR (`base_lr_adamw * readout_lr_mult`) and Frobenius trunk step budget
        # match `B2_ImpedanceMatched_Consensus` cleanly without a hot-readout confound.
        eff_mult = float(readout_lr_mult) if float(readout_lr_mult) > 0.0 else 1.0
        eff_adam_lr = max(1e-7, float(trainer.base_lr_adamw) * eff_mult)
        all_master = list(trainer._master_params)
        pure_adamw = torch.optim.AdamW(
            all_master,
            lr=eff_adam_lr,
            betas=trainer.cfg.effective_adamw_betas,
            eps=float(trainer.cfg.optim.adamw_eps),
            weight_decay=0.0,
        )
        return _replay_with_pure_adamw(
            trainer,
            pure_adamw,
            curriculum_events,
            consensus_mode=consensus_mode,
            readout_lr_mult=eff_mult,
            lr_scale_override=lr_scale_override,
        )

    orig_carnot_adamw = float(trainer._carnot_adamw_mult)
    trainer._carnot_adamw_mult = orig_carnot_adamw * float(readout_lr_mult)
    steps_executed = 0
    losses_before: list[float] = []
    losses_after: list[float] = []
    grad_norms: list[float] = []

    try:
        for ev in curriculum_events:
            if ev.get("event", "train") != "train":
                continue
            msgs = ev["messages"]
            sys_str = str(ev.get("system", ""))
            ev_steps = int(ev.get("steps", 1))
            ev_lr = float(
                lr_scale_override
                if lr_scale_override is not None
                else ev.get("lr_scale", 1.0)
            )
            ev_all = bool(ev.get("train_all_tokens", False))
            ev_targets = ev.get("target_message_indices")
            ev_cands = ev.get("target_turn_candidates")
            ev_sync = str(ev.get("weight_sync", "live"))

            if (
                ev_cands
                and isinstance(ev_cands, list)
                and len(ev_cands) > 1
                and consensus_mode == "single_first"
            ):
                res = trainer.train_conversation(
                    msgs,
                    system=sys_str,
                    steps=ev_steps,
                    lr_scale=ev_lr,
                    enforce_law8_readout_cap=False,
                    train_all_tokens=ev_all,
                    target_message_indices=ev_targets,
                    target_turn_candidates=[ev_cands[0]],
                    weight_sync=ev_sync,
                )
                steps_executed += ev_steps
                losses_before.append(float(res["loss_before"]))
                losses_after.append(float(res["loss_after"]))
                grad_norms.append(float(res.get("grad_norm", 0.0)))
            elif (
                ev_cands
                and isinstance(ev_cands, list)
                and len(ev_cands) > 1
                and consensus_mode == "sequential_unaveraged"
            ):
                per_cand_lr = max(0.05, ev_lr / float(len(ev_cands)))
                for single_c in ev_cands:
                    res = trainer.train_conversation(
                        msgs,
                        system=sys_str,
                        steps=ev_steps,
                        lr_scale=per_cand_lr,
                        enforce_law8_readout_cap=False,
                        train_all_tokens=ev_all,
                        target_message_indices=ev_targets,
                        target_turn_candidates=[single_c],
                        weight_sync=ev_sync,
                    )
                    steps_executed += ev_steps
                    losses_before.append(float(res["loss_before"]))
                    losses_after.append(float(res["loss_after"]))
                    grad_norms.append(float(res.get("grad_norm", 0.0)))
            else:
                res = trainer.train_conversation(
                    msgs,
                    system=sys_str,
                    steps=ev_steps,
                    lr_scale=ev_lr,
                    enforce_law8_readout_cap=False,
                    train_all_tokens=ev_all,
                    target_message_indices=ev_targets,
                    target_turn_candidates=ev_cands,
                    weight_sync=ev_sync,
                )
                steps_executed += ev_steps
                losses_before.append(float(res["loss_before"]))
                losses_after.append(float(res["loss_after"]))
                grad_norms.append(float(res.get("grad_norm", 0.0)))
    finally:
        trainer._carnot_adamw_mult = orig_carnot_adamw

    return {
        "optimizer_mode": optimizer_mode,
        "consensus_mode": consensus_mode,
        "readout_lr_mult": readout_lr_mult,
        "steps_executed": steps_executed,
        "mean_loss_before": round(sum(losses_before) / max(1, len(losses_before)), 6),
        "mean_loss_after": round(sum(losses_after) / max(1, len(losses_after)), 6),
        "mean_grad_norm": round(sum(grad_norms) / max(1, len(grad_norms)), 4),
    }


def _replay_with_pure_adamw(
    trainer: ChatOnlineTrainer,
    adamw_opt: torch.optim.AdamW,
    curriculum_events: Sequence[dict[str, Any]],
    *,
    consensus_mode: ConsensusCombineMode,
    readout_lr_mult: float = 1.0,
    lr_scale_override: float | None,
) -> dict[str, Any]:
    """Execute identical token/mask curriculum using full-parameter `AdamW` across all layers."""
    assert trainer.optimizer is not None and trainer.cfg is not None
    model = trainer.engine.model
    base_lr = float(adamw_opt.param_groups[0]["lr"])
    uses_fp32_master = trainer.optimizer.uses_fp32_master
    max_grad_norm = float(trainer.cfg.training.max_grad_norm)
    steps_executed = 0
    losses_before: list[float] = []
    losses_after: list[float] = []
    grad_norms: list[float] = []

    with torch.inference_mode(False), torch.enable_grad():
        for ev in curriculum_events:
            if ev.get("event", "train") != "train":
                continue
            msgs = ev["messages"]
            sys_str = str(ev.get("system", ""))
            ev_steps = int(ev.get("steps", 1))
            ev_lr = float(
                lr_scale_override
                if lr_scale_override is not None
                else ev.get("lr_scale", 1.0)
            )
            ev_all = bool(ev.get("train_all_tokens", False))
            raw_targets = ev.get("target_message_indices")
            norm_targets = trainer._normalize_target_message_indices(
                raw_targets, len(msgs)
            )
            ev_cands = ev.get("target_turn_candidates")
            if (
                ev_cands
                and isinstance(ev_cands, list)
                and len(ev_cands) > 1
                and consensus_mode == "single_first"
            ):
                ev_cands = [ev_cands[0]]

            batch_tensors, _, _, _, _ = trainer._prepare_candidate_tensors_batch(
                msgs,
                system=sys_str,
                train_all_tokens=ev_all,
                selected_indices=norm_targets,
                target_turn_candidates=ev_cands,
            )
            l_before, _ = trainer._evaluate_batch_loss_and_bpb(batch_tensors)
            losses_before.append(l_before)

            for group in adamw_opt.param_groups:
                group["lr"] = base_lr * ev_lr

            inv_m = 1.0 / float(len(batch_tensors))
            model.train()
            try:
                for _ in range(ev_steps):
                    adamw_opt.zero_grad(set_to_none=True)
                    for p in trainer._trainable_params:
                        p.grad = None
                    for inp_m, lbl_m in batch_tensors:
                        logits_m = trainer._forward_logits(inp_m)
                        loss_m = (
                            F.cross_entropy(
                                logits_m.float().reshape(-1, logits_m.size(-1)),
                                lbl_m.reshape(-1),
                                ignore_index=-1,
                                reduction="mean",
                            )
                            * inv_m
                        )
                        loss_m.backward()
                    if max_grad_norm > 0.0:
                        gn = float(
                            torch.nn.utils.clip_grad_norm_(
                                trainer._trainable_params, max_grad_norm
                            )
                            .detach()
                            .item()
                        )
                    else:
                        gn = float(
                            torch.linalg.vector_norm(
                                torch.stack(
                                    [
                                        p.grad.detach().float().norm()
                                        for p in trainer._trainable_params
                                        if p.grad is not None
                                    ]
                                )
                            ).item()
                        )
                    grad_norms.append(gn)
                    if uses_fp32_master:
                        for p_mod, p_mas in zip(
                            trainer._trainable_params,
                            trainer._master_params,
                            strict=True,
                        ):
                            p_mas.grad = (
                                p_mod.grad.detach().float()
                                if p_mod.grad is not None
                                else None
                            )
                    adamw_opt.step()
                    eff_lr_now = base_lr * ev_lr
                    trainer._apply_post_step_hooks(lr_m=eff_lr_now, lr_a=eff_lr_now)
                    if uses_fp32_master:
                        trainer.optimizer.sync_master_to_model()
                    steps_executed += 1
            finally:
                model.eval()

            l_after, _ = trainer._evaluate_batch_loss_and_bpb(batch_tensors)
            losses_after.append(l_after)

    return {
        "optimizer_mode": "adamw_all",
        "consensus_mode": consensus_mode,
        "readout_lr_mult": readout_lr_mult,
        "steps_executed": steps_executed,
        "mean_loss_before": round(sum(losses_before) / max(1, len(losses_before)), 6),
        "mean_loss_after": round(sum(losses_after) / max(1, len(losses_after)), 6),
        "mean_grad_norm": round(sum(grad_norms) / max(1, len(grad_norms)), 4),
    }
