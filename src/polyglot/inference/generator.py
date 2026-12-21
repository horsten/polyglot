"""KV-cached Autoregressive Decoding: Greedy, Top-p Sampling, and Length-Penalized Beam Search."""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

from polyglot.checkpoint import unwrap_model
from polyglot.config import InferenceConfig, PrecisionType
from polyglot.hardware import get_autocast_context
from polyglot.model import Seq2SeqTransformer
from polyglot.tokenizer import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    TO_DA_ID,
    TO_EN_ID,
    UNK_ID,
    PolyglotTokenizer,
    TargetLang,
)

_DANISH_CHARS = frozenset("æøåÆØÅ")
_DANISH_STOPWORDS = frozenset(
    {
        "og", "i", "jeg", "det", "at", "en", "den", "til", "er", "som",
        "på", "de", "med", "han", "af", "ikke", "der", "var", "mig", "sig",
        "men", "et", "har", "om", "vi", "min", "havde", "ham", "hun", "nu",
        "hvad", "hvordan", "hvorfor", "dansk", "danmark", "københavn", "hej", "tak",
    }
)
_ENGLISH_STOPWORDS = frozenset(
    {
        "the", "and", "to", "of", "a", "in", "that", "is", "was", "he",
        "for", "it", "with", "as", "his", "on", "be", "at", "by", "this",
        "have", "from", "or", "one", "had", "not", "but", "what", "all", "were",
        "we", "when", "your", "can", "there", "use", "each", "which", "she", "how",
        "hello", "world", "thanks", "please", "english",
    }
)
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def detect_source_language(text: str) -> Literal["da", "en"]:
    """Fast heuristic language detector for Danish vs. English interactive prompts."""
    if any(ch in _DANISH_CHARS for ch in text):
        return "da"
    words = [w.casefold() for w in _WORD_RE.findall(text)]
    da_hits = sum(1 for w in words if w in _DANISH_STOPWORDS)
    en_hits = sum(1 for w in words if w in _ENGLISH_STOPWORDS)
    return "da" if da_hits > en_hits else "en"


def infer_target_language(text: str, target_lang: str | None = None) -> TargetLang:
    """Determine target language (`'en'` or `'da'`), auto-detecting source if omitted."""
    if target_lang in ("en", "da"):
        return target_lang  # type: ignore[return-value]
    if target_lang is not None and target_lang != "auto":
        raise ValueError(f"Expected target_lang in ('en', 'da', 'auto'), got {target_lang!r}.")
    src_lang = detect_source_language(text)
    return "en" if src_lang == "da" else "da"


def _gnmt_length_penalty(length: int, alpha: float) -> float:
    """Google NMT length normalization factor `((5 + len) / 6) ** alpha` (Wu et al., 2016)."""
    if alpha <= 0.0:
        return 1.0
    return ((5.0 + float(length)) / 6.0) ** alpha


@dataclass
class TranslationResult:
    """Decoded translation output along with timing and token statistics."""

    translations: list[str]
    target_lang: TargetLang
    generated_tokens: int
    elapsed_sec: float

    @property
    def tokens_per_sec(self) -> float:
        return self.generated_tokens / max(1e-6, self.elapsed_sec)


class Translator:
    """High-level KV-cached translator supporting greedy, nucleus sampling, and beam search."""

    _FORBIDDEN_IDS = (PAD_ID, UNK_ID, BOS_ID, TO_EN_ID, TO_DA_ID)

    def __init__(
        self,
        model: Seq2SeqTransformer,
        tokenizer: PolyglotTokenizer,
        *,
        device: torch.device | None = None,
        precision: PrecisionType = "bf16",
    ) -> None:
        self.model = unwrap_model(model)
        self.tokenizer = tokenizer
        self.device = device or next(self.model.parameters()).device
        self.precision: PrecisionType = precision

    @torch.inference_mode()
    def translate_batch(
        self,
        texts: Sequence[str],
        *,
        target_lang: TargetLang = "en",
        cfg: InferenceConfig | None = None,
    ) -> TranslationResult:
        """Translate a sequence of source strings into `target_lang`."""
        icfg = cfg or InferenceConfig()
        if not texts:
            return TranslationResult([], target_lang=target_lang, generated_tokens=0, elapsed_sec=0.0)

        was_training = self.model.training
        self.model.eval()

        t0 = time.perf_counter()
        all_outputs: list[str] = []
        total_gen_tokens = 0
        max_src_len = self.model.cfg.max_seq_len

        try:
            for start in range(0, len(texts), icfg.batch_size):
                chunk = texts[start : start + icfg.batch_size]
                encoded = self.tokenizer.encode_source_batch(
                    chunk, target_lang=target_lang, max_seq_len=max_src_len
                )
                src_len = max(len(seq) for seq in encoded)
                src_ids = torch.full(
                    (len(chunk), src_len), PAD_ID, dtype=torch.long, device=self.device
                )
                for row, seq in enumerate(encoded):
                    src_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)
                src_mask = src_ids.ne(PAD_ID)

                with get_autocast_context(self.device, self.precision):
                    if icfg.num_beams > 1 and not icfg.do_sample:
                        token_seqs = self._beam_search_decode(
                            src_ids,
                            src_mask,
                            num_beams=icfg.num_beams,
                            max_new_tokens=icfg.max_new_tokens,
                            length_penalty=icfg.length_penalty,
                        )
                    else:
                        token_seqs = self._greedy_or_sample_decode(
                            src_ids,
                            src_mask,
                            max_new_tokens=icfg.max_new_tokens,
                            do_sample=icfg.do_sample,
                            temperature=icfg.temperature,
                            top_p=icfg.top_p,
                        )

                total_gen_tokens += sum(len(s) for s in token_seqs)
                all_outputs.extend(self.tokenizer.decode_batch(token_seqs, skip_special_tokens=True))
        finally:
            if was_training:
                self.model.train()

        elapsed = time.perf_counter() - t0
        return TranslationResult(
            translations=all_outputs,
            target_lang=target_lang,
            generated_tokens=total_gen_tokens,
            elapsed_sec=elapsed,
        )

    def translate(
        self,
        text: str,
        *,
        target_lang: str | None = None,
        cfg: InferenceConfig | None = None,
    ) -> TranslationResult:
        """Translate a single string (auto-detecting Da->En vs En->Da if `target_lang` omitted)."""
        resolved_target = infer_target_language(text, target_lang)
        return self.translate_batch([text], target_lang=resolved_target, cfg=cfg)

    def _greedy_or_sample_decode(
        self,
        src_ids: torch.Tensor,
        src_mask: torch.Tensor,
        *,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
    ) -> list[list[int]]:
        bsz = src_ids.size(0)
        encoder_out = self.model.encode(src_ids, src_mask=src_mask)

        cur_tokens = torch.full((bsz, 1), BOS_ID, dtype=torch.long, device=self.device)
        finished = torch.zeros(bsz, dtype=torch.bool, device=self.device)
        generated: list[torch.Tensor] = []
        cache = None

        for step in range(max_new_tokens):
            logits, cache = self.model.decode(
                cur_tokens,
                encoder_out=encoder_out,
                src_mask=src_mask,
                cache=cache,
                use_cache=True,
            )
            next_logits = logits[:, -1, :].float()
            next_logits[:, self._FORBIDDEN_IDS] = float("-inf")
            if step == 0:
                next_logits[:, EOS_ID] = float("-inf")

            if do_sample and temperature > 0.0:
                scaled = next_logits / temperature
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                    probs = F.softmax(sorted_logits, dim=-1)
                    cumprobs = torch.cumsum(probs, dim=-1)
                    cutoff = cumprobs - probs > top_p
                    sorted_logits[cutoff] = float("-inf")
                    scaled = torch.zeros_like(scaled).scatter(1, sorted_idx, sorted_logits)
                next_tok = torch.multinomial(F.softmax(scaled, dim=-1), num_samples=1).squeeze(-1)
            else:
                next_tok = next_logits.argmax(dim=-1)

            next_tok = torch.where(finished, torch.full_like(next_tok, EOS_ID), next_tok)
            generated.append(next_tok)
            finished = finished | next_tok.eq(EOS_ID)
            if bool(finished.all()):
                break
            cur_tokens = next_tok.unsqueeze(1)

        if not generated:
            return [[] for _ in range(bsz)]
        stacked = torch.stack(generated, dim=1).tolist()
        return [
            seq[: seq.index(EOS_ID)] if EOS_ID in seq else seq
            for seq in stacked
        ]

    def _beam_search_decode(
        self,
        src_ids: torch.Tensor,
        src_mask: torch.Tensor,
        *,
        num_beams: int,
        max_new_tokens: int,
        length_penalty: float,
    ) -> list[list[int]]:
        bsz = src_ids.size(0)
        vocab_size = self.model.cfg.vocab_size
        encoder_out = self.model.encode(src_ids, src_mask=src_mask)

        # Tile encoder representations across `num_beams` per batch example
        enc_tiled = encoder_out.repeat_interleave(num_beams, dim=0)
        mask_tiled = src_mask.repeat_interleave(num_beams, dim=0)

        cur_tokens = torch.full(
            (bsz * num_beams, 1), BOS_ID, dtype=torch.long, device=self.device
        )
        # Only beam 0 is active on step 0 so initial expansion picks `num_beams` distinct tokens
        beam_scores = torch.full((bsz, num_beams), -1e9, dtype=torch.float32, device=self.device)
        beam_scores[:, 0] = 0.0

        sequences: list[list[int]] = [[] for _ in range(bsz * num_beams)]
        finished_hyps: list[list[tuple[float, list[int]]]] = [[] for _ in range(bsz)]
        cache = None

        for step in range(max_new_tokens):
            logits, cache = self.model.decode(
                cur_tokens,
                encoder_out=enc_tiled,
                src_mask=mask_tiled,
                cache=cache,
                use_cache=True,
            )
            log_probs = F.log_softmax(logits[:, -1, :].float(), dim=-1)
            log_probs[:, self._FORBIDDEN_IDS] = -1e9
            if step == 0:
                log_probs[:, EOS_ID] = -1e9

            total_scores = (beam_scores.view(bsz * num_beams, 1) + log_probs).view(
                bsz, num_beams * vocab_size
            )
            top_scores, top_indices = torch.topk(total_scores, k=2 * num_beams, dim=-1)

            next_beam_scores = torch.empty_like(beam_scores)
            next_flat_indices: list[int] = []
            next_tokens_list: list[int] = []
            next_sequences: list[list[int]] = []
            all_done = True

            norm_factor = _gnmt_length_penalty(step + 1, length_penalty)

            for b in range(bsz):
                active_filled = 0
                scores_row = top_scores[b].tolist()
                indices_row = top_indices[b].tolist()

                for rank, (cand_score, cand_idx) in enumerate(
                    zip(scores_row, indices_row, strict=True)
                ):
                    beam_offset = cand_idx // vocab_size
                    tok_id = cand_idx % vocab_size
                    flat_src_beam = b * num_beams + beam_offset

                    if tok_id == EOS_ID:
                        # Only record high-ranking EOS transitions inside top `num_beams`
                        if rank < num_beams:
                            penalized = cand_score / norm_factor
                            finished_hyps[b].append((penalized, list(sequences[flat_src_beam])))
                        continue

                    if active_filled < num_beams:
                        next_beam_scores[b, active_filled] = cand_score
                        next_flat_indices.append(flat_src_beam)
                        next_tokens_list.append(tok_id)
                        next_sequences.append([*sequences[flat_src_beam], tok_id])
                        active_filled += 1
                        if active_filled == num_beams and rank >= num_beams:
                            break

                # Fallback guard if fewer than `num_beams` non-EOS tokens survived
                while active_filled < num_beams:
                    fallback_flat = b * num_beams
                    next_beam_scores[b, active_filled] = -1e9
                    next_flat_indices.append(fallback_flat)
                    next_tokens_list.append(EOS_ID)
                    next_sequences.append(list(sequences[fallback_flat]))
                    active_filled += 1

                # Check whether active beams can still beat the best finished hypothesis
                if len(finished_hyps[b]) < num_beams:
                    all_done = False
                else:
                    best_finished = max(score for score, _ in finished_hyps[b])
                    best_possible = float(next_beam_scores[b, 0].item()) / _gnmt_length_penalty(
                        max_new_tokens, length_penalty
                    )
                    if best_possible > best_finished:
                        all_done = False

            if all_done:
                break

            beam_idx_tensor = torch.tensor(
                next_flat_indices, dtype=torch.long, device=self.device
            )
            if cache is not None:
                cache = cache.reorder_beams(beam_idx_tensor)
            beam_scores = next_beam_scores
            sequences = next_sequences
            cur_tokens = torch.tensor(
                next_tokens_list, dtype=torch.long, device=self.device
            ).unsqueeze(1)

        results: list[list[int]] = []
        final_norm = _gnmt_length_penalty(max_new_tokens, length_penalty)
        for b in range(bsz):
            if finished_hyps[b]:
                best_seq = max(finished_hyps[b], key=lambda item: item[0])[1]
            else:
                # Use highest-scoring active beam if max_new_tokens reached before EOS
                fallback_candidates = [
                    (float(beam_scores[b, k].item()) / final_norm, sequences[b * num_beams + k])
                    for k in range(num_beams)
                ]
                best_seq = max(fallback_candidates, key=lambda item: item[0])[1]
            results.append(best_seq)
        return results
