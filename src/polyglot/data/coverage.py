"""Fast BPE-inverted training corpus lookup to distinguish OOV guessing vs. reasoning.

Given a prepared `TokenizedCorpus` (`train.pt`) and its `PolyglotTokenizer`,
`CorpusCoverageIndex` locates exact occurrences of words or multi-word expressions across
millions of CSR-packed parallel sentences in tens of milliseconds—without keeping plain-text
copies of the corpus on disk—and classifies each term into:
  - `ABSENT`   (`0` pairs)    : Zero training exposure — model is forced to guess from subwords.
  - `RARE`     (`1..9` pairs) : Memorization boundary — sensitive to exact phrasing & epochs.
  - `ATTESTED` (`10..99`)     : Solid lexical attestation across multiple contexts.
  - `COMMON`   (`100+` pairs) : Well-attested — errors reflect syntactic/pragmatic reasoning.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import torch

from polyglot.data.datasets import ParallelPair, TokenizedCorpus
from polyglot.tokenizer import SPECIAL_TOKENS, PolyglotTokenizer

DEFAULT_DIAGNOSTIC_TERMS: list[tuple[str, str, str]] = [
    ("da", "rødgrød", "Canary #3: classic Danish berry dessert (OOV test)"),
    ("da", "med fløde", "Canary #3: 'with cream' collocation"),
    ("da", "smørrebrød", "Danish open-faced rye sandwich"),
    ("da", "æbleskiver", "Traditional Danish Christmas pancake puffs"),
    ("da", "Det Ægæiske Hav", "Test[0]: 'the Aegean Sea' proper-noun geography"),
    ("da", "Aarhus", "Canary #4: Denmark's second-largest city"),
    ("da", "Folketinget", "The Danish Parliament"),
    ("da", "hen til", "Canary #0 ('secret word'): directional particle 'hen til'"),
    ("da", "få fat i", "Idiomatic 'get hold of' (emerged in Polar Express @ s=11k)"),
    ("da", "nødt til", "Modal obligation 'er nødt til at' ('have to')"),
    ("da", "over til", "Canary #2: spatial particle 'over til stationen'"),
    ("da", "hvis vejret", "Canary #4: weather conditional"),
    ("da", "tillader", "Canary #4: 'allows / permits'"),
    ("da", "desværre", "Canary #1: 'unfortunately' adverb placement"),
]

_WORD_RE = re.compile(r"[\wæøåÆØÅ]+", flags=re.UNICODE)


@dataclass
class TermCoverageResult:
    """Corpus attestation report for a single word or multi-word expression."""

    term: str
    lang: str  # "da" or "en"
    count: int
    subwords: list[str]
    regime: str
    examples: list[ParallelPair] = field(default_factory=list)


def classify_frequency_regime(count: int) -> str:
    """Map raw training-pair occurrence count to an interpretable diagnostic label."""
    if count <= 0:
        return "ABSENT (forced guess)"
    if count < 10:
        return "RARE (<10 pairs)"
    if count < 100:
        return "ATTESTED (10-99)"
    return "COMMON (100+ -> reasoning)"


def extract_sentence_probe_terms(sentence: str) -> list[str]:
    """Break a query sentence into unique words (plus full phrase if short) for coverage audit."""
    cleaned = sentence.strip()
    words = _WORD_RE.findall(cleaned)
    out: list[str] = []
    seen: set[str] = set()

    if 1 < len(words) <= 5:
        out.append(cleaned)
        seen.add(cleaned.casefold())

    for w in words:
        if len(w) < 2:
            continue
        low = w.casefold()
        if low not in seen:
            seen.add(low)
            out.append(w)
    return out


class CorpusCoverageIndex:
    """Zero-disk-overhead BPE-inverted search over a CSR `TokenizedCorpus`."""

    def __init__(self, corpus: TokenizedCorpus, tokenizer: PolyglotTokenizer) -> None:
        self.corpus = corpus
        self.tokenizer = tokenizer
        raw_backend = tokenizer._tokenizer
        n_special = len(SPECIAL_TOKENS)
        self._vocab_raw: list[str] = [
            "" if i < n_special else raw_backend.decode([i], skip_special_tokens=False)
            for i in range(tokenizer.vocab_size)
        ]
        self._vocab_low: list[str] = [s.casefold() for s in self._vocab_raw]

    def format_subwords(self, term: str) -> list[str]:
        """Show how the BPE tokenizer segments `" " + term` in natural running text."""
        probe = term if term.startswith(" ") else f" {term}"
        ids = self.tokenizer.encode(probe)
        pieces = [self._vocab_raw[i].replace(" ", "·") for i in ids]
        return pieces

    def _candidate_sentence_indices(
        self,
        flat_tokens: torch.Tensor,
        offsets: torch.Tensor,
        anchor_word: str,
        *,
        whole_word: bool = True,
    ) -> torch.Tensor:
        """Use single-token and adjacent-token BPE boundary matching for ~100% recall."""
        if flat_tokens.numel() == 0:
            return torch.empty(0, dtype=torch.int64)

        anchor_low = anchor_word.casefold()
        n_special = len(SPECIAL_TOKENS)

        # 1. Any single vocabulary token containing `anchor_low` (respecting word boundaries if whole_word)
        if whole_word:
            tok_pat = re.compile(r"(?<!\w)" + re.escape(anchor_low) + r"(?!\w)", flags=re.UNICODE)
            single_ids = [
                tid
                for tid in range(n_special, len(self._vocab_low))
                if tok_pat.search(self._vocab_low[tid]) is not None
            ]
        else:
            single_ids = [
                tid
                for tid in range(n_special, len(self._vocab_low))
                if anchor_low in self._vocab_low[tid]
            ]

        # 2. Adjacent BPE piece pairs `(p0, p1)` across casing & leading-space variants
        adj_pairs: set[tuple[str, str]] = set()
        variants = {
            anchor_low,
            f" {anchor_low}",
            anchor_word.capitalize(),
            f" {anchor_word.capitalize()}",
            anchor_word.upper(),
            f" {anchor_word.upper()}",
        }
        for var in variants:
            ids = self.tokenizer.encode(var)
            if len(ids) >= 2:
                p0 = self._vocab_low[ids[0]].lstrip()
                p1 = self._vocab_low[ids[1]]
                if p0 and p1:
                    adj_pairs.add((p0, p1))

        pos_chunks: list[torch.Tensor] = []
        if single_ids:
            s_tensor = torch.tensor(single_ids, dtype=torch.int32)
            hits = torch.nonzero(torch.isin(flat_tokens, s_tensor), as_tuple=False).squeeze(-1)
            if hits.numel() > 0:
                pos_chunks.append(hits)

        if adj_pairs and flat_tokens.numel() >= 2:
            for p0, p1 in adj_pairs:
                left_ids = [
                    tid
                    for tid in range(n_special, len(self._vocab_low))
                    if self._vocab_low[tid].endswith(p0)
                ]
                right_ids = [
                    tid
                    for tid in range(n_special, len(self._vocab_low))
                    if self._vocab_low[tid].startswith(p1)
                ]
                if not left_ids or not right_ids:
                    continue
                l_tensor = torch.tensor(left_ids, dtype=torch.int32)
                r_tensor = torch.tensor(right_ids, dtype=torch.int32)
                mask = torch.isin(flat_tokens[:-1], l_tensor) & torch.isin(
                    flat_tokens[1:], r_tensor
                )
                hits = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                if hits.numel() > 0:
                    pos_chunks.append(hits)

        if not pos_chunks:
            return torch.empty(0, dtype=torch.int64)

        all_pos = torch.cat(pos_chunks)
        sent_indices = torch.searchsorted(offsets, all_pos, right=True) - 1
        sent_indices = sent_indices.clamp(min=0, max=max(0, offsets.numel() - 2))
        return torch.unique(sent_indices)

    def lookup(
        self,
        term: str,
        *,
        lang: str = "da",
        whole_word: bool = True,
        max_examples: int = 3,
    ) -> TermCoverageResult:
        """Count exact training-corpus occurrences of `term` and fetch sample `(da, en)` pairs."""
        cleaned = term.strip()
        subwords = self.format_subwords(cleaned)
        if not cleaned or len(self.corpus) == 0:
            return TermCoverageResult(
                term=cleaned,
                lang=lang,
                count=0,
                subwords=subwords,
                regime=classify_frequency_regime(0),
            )

        words = _WORD_RE.findall(cleaned)
        anchor = max(words, key=len) if words else cleaned

        if lang == "da":
            flat_tokens = self.corpus.da_tokens
            offsets = self.corpus.da_offsets
        elif lang == "en":
            flat_tokens = self.corpus.en_tokens
            offsets = self.corpus.en_offsets
        else:
            raise ValueError(f"Unsupported language {lang!r}; expected 'da' or 'en'.")

        cand_idx = self._candidate_sentence_indices(
            flat_tokens,
            offsets,
            anchor,
            whole_word=whole_word,
        )
        if cand_idx.numel() == 0:
            return TermCoverageResult(
                term=cleaned,
                lang=lang,
                count=0,
                subwords=subwords,
                regime=classify_frequency_regime(0),
            )

        if whole_word and words:
            escaped_parts = [re.escape(part) for part in cleaned.split()]
            pattern = re.compile(
                r"(?<!\w)" + r"\s+".join(escaped_parts) + r"(?!\w)",
                flags=re.IGNORECASE | re.UNICODE,
            )
        else:
            pattern = re.compile(re.escape(cleaned), flags=re.IGNORECASE | re.UNICODE)

        count = 0
        matched_indices: list[int] = []
        idx_list = cand_idx.tolist()
        chunk_size = 8_192

        for start in range(0, len(idx_list), chunk_size):
            batch_indices = idx_list[start : start + chunk_size]
            seqs = [
                flat_tokens[int(offsets[i]) : int(offsets[i + 1])].tolist()
                for i in batch_indices
            ]
            texts = self.tokenizer.decode_batch(seqs)
            for row_i, txt in zip(batch_indices, texts, strict=True):
                if pattern.search(txt):
                    count += 1
                    if len(matched_indices) < max_examples:
                        matched_indices.append(row_i)

        examples: list[ParallelPair] = []
        for row_i in matched_indices:
            da_ids, en_ids = self.corpus.get_pair_ids(row_i)
            examples.append(
                (
                    self.tokenizer.decode(da_ids.tolist()),
                    self.tokenizer.decode(en_ids.tolist()),
                )
            )

        return TermCoverageResult(
            term=cleaned,
            lang=lang,
            count=count,
            subwords=subwords,
            regime=classify_frequency_regime(count),
            examples=examples,
        )
