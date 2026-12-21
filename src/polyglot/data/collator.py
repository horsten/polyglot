"""Bidirectional Seq2Seq Dataset, Length-Bucketed Token Sampler, and Dynamic Collator.

Hardware optimization notes (RTX 5090 + `torch.compile`):
    1. **Length-bucketed token batching (`LengthBucketBatchSampler`)**: Sentences in
       translation corpora vary from 4 tokens to 200+ tokens. Grouping similarly sized
       examples within shuffled pools up to `max_tokens_per_batch` (e.g. 16,384 tokens)
       packs 3-5x more real tokens into each GPU step by eliminating ~80% of `<pad>` waste.
    2. **Shape quantization (`pad_to_multiple_of=16`)**: Dynamic batch lengths normally
       create thousands of unique `(src_len, tgt_len)` shape pairs, causing `torch.compile`
       to recompile repeatedly. Rounding each batch's padded length up to a multiple of 16
       caps distinct sequence lengths at `256 / 16 = 16` buckets and aligns GEMM dimensions
       with Tensor Core tiles.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset, Sampler

from polyglot.config import DirectionType
from polyglot.data.datasets import TokenizedCorpus
from polyglot.tokenizer import BOS_ID, EOS_ID, PAD_ID, TO_DA_ID, TO_EN_ID


@dataclass
class Seq2SeqBatch:
    """Device-transferable training/evaluation batch of padded source & target tensors."""

    src_ids: torch.Tensor   # (batch, src_len), padded with PAD_ID
    src_mask: torch.Tensor  # (batch, src_len), bool: True = valid token, False = pad
    tgt_ids: torch.Tensor   # (batch, tgt_len), starts with BOS_ID, padded with PAD_ID
    labels: torch.Tensor    # (batch, tgt_len), ends with EOS_ID, padded with PAD_ID
    ntokens: int            # Count of non-pad target label tokens in this batch

    def to(self, device: torch.device, non_blocking: bool = True) -> Seq2SeqBatch:
        return Seq2SeqBatch(
            src_ids=self.src_ids.to(device, non_blocking=non_blocking),
            src_mask=self.src_mask.to(device, non_blocking=non_blocking),
            tgt_ids=self.tgt_ids.to(device, non_blocking=non_blocking),
            labels=self.labels.to(device, non_blocking=non_blocking),
            ntokens=self.ntokens,
        )


class BidirectionalSeq2SeqDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Presents a `TokenizedCorpus` as `da->en`, `en->da`, or `both` directed examples."""

    def __init__(
        self,
        corpus: TokenizedCorpus,
        direction: DirectionType = "both",
    ) -> None:
        self.corpus = corpus
        self.direction = direction

        da_len = corpus.da_lengths
        en_len = corpus.en_lengths
        # Source adds 2 tokens (<2xx> and <eos>); target adds 1 token (<bos> or <eos>)
        da2en_cost = torch.maximum(da_len + 2, en_len + 1)
        en2da_cost = torch.maximum(en_len + 2, da_len + 1)

        if direction == "da-en":
            self.lengths = da2en_cost.tolist()
        elif direction == "en-da":
            self.lengths = en2da_cost.tolist()
        elif direction == "both":
            interleaved = torch.stack((da2en_cost, en2da_cost), dim=1).reshape(-1)
            self.lengths = interleaved.tolist()
        else:
            raise ValueError(f"Unknown direction: {direction!r}")

    def __len__(self) -> int:
        if self.direction == "both":
            return 2 * len(self.corpus)
        return len(self.corpus)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.direction == "both":
            pair_idx = index // 2
            to_english = (index % 2) == 0
        else:
            pair_idx = index
            to_english = self.direction == "da-en"

        da_ids, en_ids = self.corpus.get_pair_ids(pair_idx)
        if to_english:
            src_body, tgt_body, prefix_id = da_ids, en_ids, TO_EN_ID
        else:
            src_body, tgt_body, prefix_id = en_ids, da_ids, TO_DA_ID

        src = torch.empty(src_body.numel() + 2, dtype=torch.long)
        src[0] = prefix_id
        src[1:-1] = src_body.to(torch.long)
        src[-1] = EOS_ID

        tgt = torch.empty(tgt_body.numel() + 1, dtype=torch.long)
        tgt[0] = BOS_ID
        tgt[1:] = tgt_body.to(torch.long)

        labels = torch.empty(tgt_body.numel() + 1, dtype=torch.long)
        labels[:-1] = tgt_body.to(torch.long)
        labels[-1] = EOS_ID

        return src, tgt, labels


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Packs similarly sized sequences up to `max_tokens_per_batch` (or fixed `batch_size`)."""

    def __init__(
        self,
        lengths: list[int],
        *,
        max_tokens_per_batch: int = 16_384,
        batch_size: int | None = None,
        pool_multiplier: int = 32,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        self.lengths = lengths
        self.max_tokens = max(64, max_tokens_per_batch)
        self.batch_size = batch_size
        self.pool_multiplier = max(1, pool_multiplier)
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self._cached_batches: list[list[int]] | None = None
        self._cached_epoch: int | None = None

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self._cached_batches = None

    def _build_batches(self) -> list[list[int]]:
        if self._cached_batches is not None and self._cached_epoch == self.epoch:
            return self._cached_batches

        n = len(self.lengths)
        indices = list(range(n))
        rng = random.Random(self.seed + self.epoch)

        if self.shuffle:
            rng.shuffle(indices)

        approx_bsz = self.batch_size or max(16, self.max_tokens // 48)
        pool_size = approx_bsz * self.pool_multiplier
        batches: list[list[int]] = []

        for pool_start in range(0, n, pool_size):
            pool = indices[pool_start : pool_start + pool_size]
            pool.sort(key=self.lengths.__getitem__)

            if self.batch_size is not None:
                for i in range(0, len(pool), self.batch_size):
                    batches.append(pool[i : i + self.batch_size])
            else:
                current: list[int] = []
                max_len_in_batch = 0
                for idx in pool:
                    seq_cost = max(1, self.lengths[idx])
                    candidate_max = max(max_len_in_batch, seq_cost)
                    # Count both source and target token footprint (~2 * candidate_max)
                    projected_tokens = (len(current) + 1) * (2 * candidate_max)
                    if current and projected_tokens > self.max_tokens:
                        batches.append(current)
                        current = [idx]
                        max_len_in_batch = seq_cost
                    else:
                        current.append(idx)
                        max_len_in_batch = candidate_max
                if current:
                    batches.append(current)

        if self.shuffle:
            rng.shuffle(batches)

        self._cached_batches = batches
        self._cached_epoch = self.epoch
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._build_batches()

    def __len__(self) -> int:
        return len(self._build_batches())


class Seq2SeqCollator:
    """Dynamic right-padding collator with optional sequence-length rounding for `torch.compile`."""

    def __init__(
        self,
        pad_id: int = PAD_ID,
        max_seq_len: int = 256,
        pad_to_multiple_of: int = 16,
    ) -> None:
        self.pad_id = pad_id
        self.max_seq_len = max_seq_len
        self.pad_to_multiple_of = max(1, pad_to_multiple_of)

    def _round_len(self, length: int) -> int:
        if self.pad_to_multiple_of <= 1:
            return length
        rounded = int(math.ceil(length / self.pad_to_multiple_of) * self.pad_to_multiple_of)
        return min(max(length, rounded), self.max_seq_len)

    def __call__(
        self,
        items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> Seq2SeqBatch:
        bsz = len(items)
        src_len = self._round_len(max(int(s.numel()) for s, _, _ in items))
        tgt_len = self._round_len(max(int(t.numel()) for _, t, _ in items))

        src_ids = torch.full((bsz, src_len), self.pad_id, dtype=torch.long)
        tgt_ids = torch.full((bsz, tgt_len), self.pad_id, dtype=torch.long)
        labels = torch.full((bsz, tgt_len), self.pad_id, dtype=torch.long)

        ntokens = 0
        for row, (s, t, lbl) in enumerate(items):
            sl = s.numel()
            tl = t.numel()
            src_ids[row, :sl] = s
            tgt_ids[row, :tl] = t
            labels[row, :tl] = lbl
            ntokens += tl

        src_mask = src_ids.ne(self.pad_id)
        return Seq2SeqBatch(
            src_ids=src_ids,
            src_mask=src_mask,
            tgt_ids=tgt_ids,
            labels=labels,
            ntokens=ntokens,
        )
