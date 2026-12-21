"""Shared Danish-English Byte-Level BPE Tokenizer.

Uses Hugging Face `tokenizers` (Rust backend) with Unicode NFC normalization and a full
256-byte base alphabet so every Danish character (`æ`, `ø`, `å`, `Æ`, `Ø`, `Å`), symbol,
and punctuation mark encodes and decodes losslessly without ever emitting `<unk>`.

Special token layout (fixed IDs `0..5`):
    0: `<pad>`  — Batch right-padding token (ignored in attention masks and loss)
    1: `<unk>`  — Reserved unknown token (unused in practice due to byte-level fallback)
    2: `<bos>`  — Decoder start-of-sequence token
    3: `<eos>`  — End-of-sequence token appended to both source and target
    4: `<2en>`  — Source prefix instructing translation *into* English (`da -> en`)
    5: `<2da>`  — Source prefix instructing translation *into* Danish (`en -> da`)
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

TargetLang = Literal["en", "da"]

SPECIAL_TOKENS: tuple[str, ...] = (
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    "<2en>",
    "<2da>",
)

PAD_ID: int = 0
UNK_ID: int = 1
BOS_ID: int = 2
EOS_ID: int = 3
TO_EN_ID: int = 4
TO_DA_ID: int = 5


class PolyglotTokenizer:
    """Clean wrapper around a shared Da+En Byte-Level BPE `Tokenizer`."""

    pad_id: int = PAD_ID
    unk_id: int = UNK_ID
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID
    to_en_id: int = TO_EN_ID
    to_da_id: int = TO_DA_ID

    def __init__(self, backend: Tokenizer) -> None:
        self._tokenizer = backend
        self._verify_special_ids()

    def _verify_special_ids(self) -> None:
        for expected_id, tok in enumerate(SPECIAL_TOKENS):
            actual_id = self._tokenizer.token_to_id(tok)
            if actual_id != expected_id:
                raise ValueError(
                    f"Tokenizer special token {tok!r} has ID {actual_id}, expected {expected_id}."
                )

    @property
    def vocab_size(self) -> int:
        return int(self._tokenizer.get_vocab_size())

    def direction_token_id(self, target_lang: TargetLang) -> int:
        if target_lang == "en":
            return self.to_en_id
        if target_lang == "da":
            return self.to_da_id
        raise ValueError(f"Unsupported target language {target_lang!r}; expected 'en' or 'da'.")

    @classmethod
    def train_from_iterator(
        cls,
        texts: Iterable[str],
        vocab_size: int = 16_384,
        min_frequency: int = 2,
    ) -> PolyglotTokenizer:
        """Fit a shared Byte-Level BPE vocabulary over an iterator of Danish & English sentences."""
        base_min_vocab = len(SPECIAL_TOKENS) + len(pre_tokenizers.ByteLevel.alphabet())
        if vocab_size < base_min_vocab:
            raise ValueError(
                f"Byte-level BPE requires vocab_size >= {base_min_vocab}, got {vocab_size}."
            )

        tok = Tokenizer(models.BPE(unk_token="<unk>"))
        tok.normalizer = normalizers.NFC()
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=list(SPECIAL_TOKENS),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(tok)

    def encode(self, text: str, max_tokens: int | None = None) -> list[int]:
        """Encode plain text into subword IDs without special prefix/suffix tokens."""
        ids: list[int] = self._tokenizer.encode(text, add_special_tokens=False).ids
        if max_tokens is not None:
            return ids[:max_tokens]
        return ids

    def encode_batch(
        self,
        texts: Sequence[str],
        max_tokens: int | None = None,
    ) -> list[list[int]]:
        """Parallel Rust-multithreaded batch encoding without special tokens."""
        encodings = self._tokenizer.encode_batch(list(texts), add_special_tokens=False)
        if max_tokens is None:
            return [e.ids for e in encodings]
        return [e.ids[:max_tokens] for e in encodings]

    def encode_source(
        self,
        text: str,
        target_lang: TargetLang,
        max_seq_len: int = 256,
    ) -> list[int]:
        """Format an encoder input sequence: `[<2en>|<2da>, *subwords, <eos>]`."""
        dir_id = self.direction_token_id(target_lang)
        body = self.encode(text, max_tokens=max(1, max_seq_len - 2))
        return [dir_id, *body, self.eos_id]

    def encode_source_batch(
        self,
        texts: Sequence[str],
        target_lang: TargetLang,
        max_seq_len: int = 256,
    ) -> list[list[int]]:
        """Batch-encode source texts with target-language tag and `<eos>`."""
        dir_id = self.direction_token_id(target_lang)
        bodies = self.encode_batch(texts, max_tokens=max(1, max_seq_len - 2))
        return [[dir_id, *body, self.eos_id] for body in bodies]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs back into clean UTF-8 text (stopping at `<eos>` if skipping specials)."""
        cleaned: list[int] = []
        for tok_id in ids:
            t = int(tok_id)
            if skip_special_tokens:
                if t == self.eos_id:
                    break
                if t < len(SPECIAL_TOKENS):
                    continue
            cleaned.append(t)
        return self._tokenizer.decode(cleaned, skip_special_tokens=skip_special_tokens).strip()

    def decode_batch(
        self,
        batch_ids: Sequence[Sequence[int]],
        skip_special_tokens: bool = True,
    ) -> list[str]:
        return [self.decode(seq, skip_special_tokens=skip_special_tokens) for seq in batch_ids]

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._tokenizer.save(str(target))

    @classmethod
    def load(cls, path: str | Path) -> PolyglotTokenizer:
        return cls(Tokenizer.from_file(str(path)))

    def to_json_str(self) -> str:
        """Serialize full tokenizer state to JSON string (embedded directly in checkpoints)."""
        return str(self._tokenizer.to_str(pretty=False))

    @classmethod
    def from_json_str(cls, payload: str) -> PolyglotTokenizer:
        return cls(Tokenizer.from_str(payload))
