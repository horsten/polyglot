"""ClimbMix-400B parquet shard discovery, atomic downloading, and BOS-aligned Best-Fit packing.

Implements:
  - Multi-root shard discovery (`discover_climbmix_shards`) deduplicating across NVMe + archive
    roots while pinning `shard_06542.parquet` (or the last shard) strictly as `VAL`.
  - Atomic multi-worker ClimbMix shard downloading (`download_climbmix_shards`) via `.tmp` files.
  - `BOSBestFitStream`: 100%-utilization BOS-aligned Best-Fit document packing with zero padding,
    pinned CPU staging + single `non_blocking=True` H2D copy on CUDA, and `{pq_idx, rg_idx, epoch}`
    checkpointable state resumption.
  - `build_fixed_eval_batches`: deterministic pre-tokenized CPU batches for zero-leakage inline
    validation (`seed=0`) and uniform cross-shard `carnot_monitor` sets (`seed > 0`).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import random
import threading
import time
import urllib.error
import urllib.request
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from polyglot.llm.tokenizer import LLMTokenizer

CLIMBMIX_BASE_URL = "https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle/resolve/main"
CLIMBMIX_VAL_SHARD_INDEX = 6542


def _shard_filename(index: int) -> str:
    return f"shard_{int(index):05d}.parquet"


def discover_climbmix_shards(
    data_dir: str | Path,
    extra_data_dirs: list[str] | Sequence[str | Path] | None = None,
) -> tuple[list[Path], Path]:
    """Scan `data_dir` and `extra_data_dirs` for `*.parquet`, deduplicating by filename.

    Prefers `data_dir` first, then `extra_data_dirs` in order, ignores any `*.tmp` partial files,
    sorts ascending by filename, requires at least 2 shards, and returns `(train_shards, val_shard)`
    where `val_shard` is `shard_06542.parquet` when present (otherwise `shards[-1]`).
    """
    search_dirs: list[Path] = [Path(data_dir)]
    if extra_data_dirs:
        search_dirs.extend(Path(d) for d in extra_data_dirs)

    by_name: dict[str, Path] = {}
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for entry in sorted(directory.iterdir(), key=lambda p: p.name):
            if (
                entry.is_file()
                and entry.name.endswith(".parquet")
                and not entry.name.endswith(".tmp")
                and ".tmp" not in entry.suffixes
            ):
                by_name.setdefault(entry.name, entry)

    if not by_name:
        searched_str = ", ".join(str(d) for d in search_dirs)
        raise FileNotFoundError(
            f"No ClimbMix parquet shards (*.parquet) found across: {searched_str}"
        )
    if len(by_name) < 2:
        raise ValueError(
            f"At least 2 parquet shards are required (1+ train and 1 val), "
            f"found only {len(by_name)}: {sorted(by_name)}"
        )

    sorted_shards = [by_name[name] for name in sorted(by_name)]
    val_name = _shard_filename(CLIMBMIX_VAL_SHARD_INDEX)
    if val_name in by_name:
        val_shard = by_name[val_name]
        train_shards = [p for p in sorted_shards if p.name != val_name]
    else:
        val_shard = sorted_shards[-1]
        train_shards = sorted_shards[:-1]

    return train_shards, val_shard


def _download_one_shard(
    index: int,
    target_dir: Path,
    *,
    base_url: str = CLIMBMIX_BASE_URL,
    max_attempts: int = 5,
    timeout_sec: float = 60.0,
) -> Path:
    filename = _shard_filename(index)
    final_path = target_dir / filename
    if final_path.is_file() and final_path.stat().st_size > 0:
        return final_path

    url = f"{base_url.rstrip('/')}/{filename}"
    tmp_path = target_dir / f"{filename}.{os.getpid()}.{threading.get_ident()}.tmp"

    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "polyglot-llm/0.1"})
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp, tmp_path.open("wb") as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, final_path)
            return final_path
        except (urllib.error.URLError, OSError) as exc:
            last_err = exc
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if attempt < max_attempts:
                time.sleep(min(16.0, float(2 ** (attempt - 1))))

    raise RuntimeError(
        f"Failed to download ClimbMix shard {filename} from {url} after {max_attempts} attempts: "
        f"{last_err}"
    )


def download_climbmix_shards(
    num_train_shards: int,
    target_dir: str | Path,
    *,
    existing_dirs: list[str | Path] | Sequence[str | Path] | None = None,
    include_val_shard: bool = True,
    num_workers: int = 4,
) -> list[Path]:
    """Download missing `shard_{idx:05d}.parquet` files (`0..num_train_shards-1` + `6542`).

    Skips any shard already present in `target_dir` or `existing_dirs`, and writes newly
    downloaded shards atomically via `.tmp` files with exponential-backoff retries.
    """
    if num_train_shards < 0:
        raise ValueError(f"num_train_shards must be >= 0, got {num_train_shards}")

    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)

    check_dirs: list[Path] = [target]
    if existing_dirs:
        check_dirs.extend(Path(d) for d in existing_dirs)

    capped_train = min(int(num_train_shards), CLIMBMIX_VAL_SHARD_INDEX)
    wanted_indices = list(range(capped_train))
    if include_val_shard and CLIMBMIX_VAL_SHARD_INDEX not in wanted_indices:
        wanted_indices.append(CLIMBMIX_VAL_SHARD_INDEX)

    resolved: dict[int, Path] = {}
    missing_indices: list[int] = []
    for idx in wanted_indices:
        fname = _shard_filename(idx)
        found: Path | None = None
        for d in check_dirs:
            candidate = d / fname
            if candidate.is_file() and candidate.stat().st_size > 0:
                found = candidate
                break
        if found is not None:
            resolved[idx] = found
        else:
            missing_indices.append(idx)

    if missing_indices:
        workers = max(1, min(int(num_workers), len(missing_indices)))
        if workers == 1:
            for idx in missing_indices:
                resolved[idx] = _download_one_shard(idx, target)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {idx: pool.submit(_download_one_shard, idx, target) for idx in missing_indices}
                for idx, fut in futures.items():
                    resolved[idx] = fut.result()

    return [resolved[idx] for idx in wanted_indices]


def _pack_bestfit_row(
    row_out: torch.Tensor,
    doc_buffer: list[list[int]],
    refill_fn: callable,
    *,
    row_capacity: int,
    buffer_size: int,
) -> None:
    """Fill `row_out` (length `row_capacity`) in-place using BOS-aligned Best-Fit packing."""
    pos = 0
    while pos < row_capacity:
        while len(doc_buffer) < buffer_size:
            refill_fn()

        remaining = row_capacity - pos
        best_idx = -1
        best_len = 0
        for i, doc in enumerate(doc_buffer):
            doc_len = len(doc)
            if best_len < doc_len <= remaining:
                best_idx = i
                best_len = doc_len
                if best_len == remaining:
                    break

        if best_idx >= 0:
            doc = doc_buffer.pop(best_idx)
            doc_len = len(doc)
            row_out[pos : pos + doc_len] = torch.tensor(doc, dtype=torch.long)
            pos += doc_len
        else:
            shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
            doc = doc_buffer.pop(shortest_idx)
            row_out[pos : pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.long)
            pos += remaining


class BOSBestFitStream(Iterator[tuple[torch.Tensor, torch.Tensor, dict[str, Any]]]):
    """Infinite BOS-aligned Best-Fit pretraining stream with bit-exact checkpointable state."""

    def __init__(
        self,
        shards: Sequence[str | Path],
        tokenizer: LLMTokenizer,
        *,
        batch_size: int,
        seq_len: int,
        device: str | torch.device = "cpu",
        buffer_size: int = 1000,
        tokenizer_threads: int = 4,
        tokenizer_batch_size: int = 128,
        resume_state: dict[str, Any] | None = None,
    ) -> None:
        if not shards:
            raise ValueError("BOSBestFitStream requires at least 1 parquet shard.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if buffer_size < 1:
            raise ValueError(f"buffer_size must be >= 1, got {buffer_size}")

        self.shards: list[Path] = [Path(s) for s in shards]
        self.tokenizer: LLMTokenizer = tokenizer
        self.batch_size: int = int(batch_size)
        self.seq_len: int = int(seq_len)
        self.device: torch.device = torch.device(device)
        self.buffer_size: int = int(buffer_size)
        self.tokenizer_threads: int = max(1, int(tokenizer_threads))
        self.tokenizer_batch_size: int = max(1, int(tokenizer_batch_size))

        self._row_capacity: int = self.seq_len + 1
        self._doc_buffer: list[list[int]] = []

        init_pq = int(resume_state.get("pq_idx", 0)) if resume_state else 0
        init_rg = int(resume_state.get("rg_idx", 0)) if resume_state else 0
        init_off = int(resume_state.get("text_offset", 0)) if resume_state else 0
        init_epoch = max(1, int(resume_state.get("epoch", 1))) if resume_state else 1
        if init_pq < 0:
            init_pq = 0
        if init_rg < 0:
            init_rg = 0
        if init_off < 0:
            init_off = 0

        num_shards = len(self.shards)
        if init_pq >= num_shards:
            init_epoch += init_pq // num_shards
            init_pq = init_pq % num_shards
            init_rg = 0
            init_off = 0

        self._pq_idx: int = init_pq
        self._rg_idx: int = init_rg
        self._text_offset: int = init_off
        self._epoch: int = init_epoch
        self._cached_rg_key: tuple[int, int] | None = None
        self._cached_rg_texts: list[str] = []
        self._cached_num_rgs: dict[int, int] = {}

        if resume_state:
            lens_b = resume_state.get("doc_buffer_lens")
            toks_b = resume_state.get("doc_buffer_toks")
            if isinstance(lens_b, (bytes, bytearray)) and isinstance(
                toks_b, (bytes, bytearray)
            ):
                lens = np.frombuffer(lens_b, dtype=np.int32).tolist()
                toks = np.frombuffer(toks_b, dtype=np.int32).tolist()
                restored: list[list[int]] = []
                pos = 0
                for ln in lens:
                    nxt = pos + int(ln)
                    restored.append(toks[pos:nxt])
                    pos = nxt
                self._doc_buffer = restored

        self._use_pinned_cuda: bool = (
            self.device.type == "cuda" and torch.cuda.is_available()
        )
        self._row_buffer: torch.Tensor = torch.empty(
            (self.batch_size, self._row_capacity),
            dtype=torch.long,
        )
        self._staging_ring_size: int = 4
        self._staging_ring_idx: int = 0
        self._cpu_staging_ring: list[torch.Tensor] | None = (
            [
                torch.empty(
                    (2, self.batch_size, self.seq_len),
                    dtype=torch.long,
                    pin_memory=True,
                )
                for _ in range(self._staging_ring_size)
            ]
            if self._use_pinned_cuda
            else None
        )
        self._staging_events: list[torch.cuda.Event] | None = (
            [torch.cuda.Event() for _ in range(self._staging_ring_size)]
            if self._use_pinned_cuda
            else None
        )

    def _load_rg_texts(self, pq_idx: int, rg_idx: int) -> tuple[list[str], int]:
        if self._cached_rg_key == (pq_idx, rg_idx):
            return self._cached_rg_texts, self._cached_num_rgs[pq_idx]
        pf = pq.ParquetFile(self.shards[pq_idx])
        if pf.schema_arrow.get_field_index("text") < 0:
            raise ValueError(
                f"Parquet shard {self.shards[pq_idx]} does not contain a 'text' column "
                f"(columns: {pf.schema_arrow.names})."
            )
        num_rgs = pf.num_row_groups
        self._cached_num_rgs[pq_idx] = num_rgs
        if rg_idx >= num_rgs:
            return [], num_rgs
        rg_table = pf.read_row_group(rg_idx, columns=["text"])
        raw_texts = rg_table.column("text").to_pylist()
        texts = [t for t in raw_texts if isinstance(t, str)]
        self._cached_rg_key = (pq_idx, rg_idx)
        self._cached_rg_texts = texts
        return texts, num_rgs

    def _next_text_chunk(self) -> list[str]:
        num_shards = len(self.shards)
        empty_wraps = 0
        while True:
            if self._pq_idx >= num_shards:
                self._pq_idx = 0
                self._rg_idx = 0
                self._text_offset = 0
                self._epoch += 1
                empty_wraps += 1
                if empty_wraps > 2:
                    raise ValueError(
                        f"Parquet shards contain zero valid text rows: {self.shards}"
                    )

            texts, num_rgs = self._load_rg_texts(self._pq_idx, self._rg_idx)
            if self._rg_idx >= num_rgs:
                self._pq_idx += 1
                self._rg_idx = 0
                self._text_offset = 0
                continue

            if self._text_offset >= len(texts):
                self._rg_idx += 1
                self._text_offset = 0
                if self._rg_idx >= num_rgs:
                    self._pq_idx += 1
                    self._rg_idx = 0
                    if self._pq_idx >= num_shards:
                        self._pq_idx = 0
                        self._epoch += 1
                continue

            end = min(len(texts), self._text_offset + self.tokenizer_batch_size)
            chunk = texts[self._text_offset : end]
            self._text_offset = end
            if self._text_offset >= len(texts):
                self._rg_idx += 1
                self._text_offset = 0
                if self._rg_idx >= num_rgs:
                    self._pq_idx += 1
                    self._rg_idx = 0
                    if self._pq_idx >= num_shards:
                        self._pq_idx = 0
                        self._epoch += 1
            return chunk

    def _refill_once(self) -> None:
        text_batch = self._next_text_chunk()
        encoded = self.tokenizer.encode(
            text_batch,
            prepend_bos=True,
            num_threads=self.tokenizer_threads,
        )
        self._doc_buffer.extend(encoded)

    def state_dict(self, *, include_buffer: bool = True) -> dict[str, Any]:
        st: dict[str, Any] = {
            "pq_idx": int(self._pq_idx),
            "rg_idx": int(self._rg_idx),
            "epoch": int(self._epoch),
        }
        if include_buffer:
            st["text_offset"] = int(self._text_offset)
            lens_arr = np.fromiter(
                (len(d) for d in self._doc_buffer),
                dtype=np.int32,
                count=len(self._doc_buffer),
            )
            flat_toks: list[int] = []
            for d in self._doc_buffer:
                flat_toks.extend(d)
            toks_arr = np.asarray(flat_toks, dtype=np.int32)
            st["doc_buffer_lens"] = lens_arr.tobytes()
            st["doc_buffer_toks"] = toks_arr.tobytes()
        return st

    def __iter__(self) -> BOSBestFitStream:
        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        for row_idx in range(self.batch_size):
            _pack_bestfit_row(
                self._row_buffer[row_idx],
                self._doc_buffer,
                self._refill_once,
                row_capacity=self._row_capacity,
                buffer_size=self.buffer_size,
            )

        state = self.state_dict(include_buffer=False)

        if self._cpu_staging_ring is not None and self._staging_events is not None:
            slot = self._staging_ring_idx
            self._staging_ring_idx = (slot + 1) % self._staging_ring_size
            # Wait for any prior async H2D DMA from this ring slot to complete before overwriting
            self._staging_events[slot].synchronize()
            staging = self._cpu_staging_ring[slot]
            staging[0].copy_(self._row_buffer[:, :-1])
            staging[1].copy_(self._row_buffer[:, 1:])
            gpu_pair = staging.to(device=self.device, non_blocking=True)
            self._staging_events[slot].record(torch.cuda.current_stream(self.device))
            return gpu_pair[0], gpu_pair[1], state

        inputs = self._row_buffer[:, :-1].clone()
        targets = self._row_buffer[:, 1:].clone()
        if self.device.type != "cpu":
            inputs = inputs.to(device=self.device)
            targets = targets.to(device=self.device)
        return inputs, targets, state


def build_fixed_eval_batches(
    shards: list[Path] | Sequence[str | Path],
    tokenizer: LLMTokenizer,
    *,
    num_sequences: int,
    seq_len: int,
    batch_size: int,
    seed: int = 0,
    row_group_offset: int = 0,
    buffer_size: int = 1000,
    tokenizer_threads: int = 4,
    tokenizer_batch_size: int = 128,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Deterministically pre-pack `num_sequences` BOS-aligned CPU sequences of length `seq_len`.

    When `seed > 0`, row groups `(shard_path, rg_idx)` across all provided `shards` are
    deterministically permuted with `random.Random(seed)` so monitor sets (`carnot_monitor`)
    sample uniformly across train shards without touching `VAL`.
    """
    if num_sequences <= 0:
        return []
    if not shards:
        raise ValueError("build_fixed_eval_batches requires at least 1 parquet shard.")
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    shard_paths = [Path(s) for s in shards]
    row_groups: list[tuple[Path, int]] = []
    for sp in shard_paths:
        pf = pq.ParquetFile(sp)
        if pf.schema_arrow.get_field_index("text") < 0:
            raise ValueError(f"Parquet shard {sp} does not contain a 'text' column.")
        for rg_idx in range(pf.num_row_groups):
            row_groups.append((sp, rg_idx))

    if not row_groups:
        raise ValueError(f"Parquet shards contain zero row groups: {shard_paths}")

    if seed > 0:
        rng = random.Random(int(seed))
        rng.shuffle(row_groups)

    if row_group_offset != 0:
        off = int(row_group_offset) % len(row_groups)
        row_groups = row_groups[off:] + row_groups[:off]

    eff_buffer_size = max(1, int(buffer_size))
    tok_batch_size = max(1, int(tokenizer_batch_size))
    tok_threads = max(1, int(tokenizer_threads))

    def _iter_rg_chunks() -> Iterator[list[str]]:
        pf_cache: dict[Path, pq.ParquetFile] = {}
        while True:
            yielded = False
            for sp, rg_idx in row_groups:
                pf = pf_cache.get(sp)
                if pf is None:
                    pf = pq.ParquetFile(sp)
                    pf_cache[sp] = pf
                raw_texts = pf.read_row_group(rg_idx, columns=["text"]).column("text").to_pylist()
                texts = [t for t in raw_texts if isinstance(t, str)]
                if not texts:
                    continue
                yielded = True
                for i in range(0, len(texts), tok_batch_size):
                    yield texts[i : i + tok_batch_size]
            if not yielded:
                raise ValueError(f"Parquet shards contain zero valid text rows: {shard_paths}")

    chunk_iter = _iter_rg_chunks()
    doc_buffer: list[list[int]] = []

    def refill() -> None:
        chunk = next(chunk_iter)
        doc_buffer.extend(
            tokenizer.encode(chunk, prepend_bos=True, num_threads=tok_threads)
        )

    row_capacity = int(seq_len) + 1
    packed = torch.empty((int(num_sequences), row_capacity), dtype=torch.long)
    for row_i in range(int(num_sequences)):
        _pack_bestfit_row(
            packed[row_i],
            doc_buffer,
            refill,
            row_capacity=row_capacity,
            buffer_size=eff_buffer_size,
        )

    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    bsz = int(batch_size)
    for start in range(0, int(num_sequences), bsz):
        sub = packed[start : start + bsz]
        batches.append((sub[:, :-1].contiguous(), sub[:, 1:].contiguous()))
    return batches
