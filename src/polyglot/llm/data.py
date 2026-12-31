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

import array
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import random
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.storage import (
    CLIMBMIX_REPO_ID,
    StorageConfig,
    download_file_atomic,
    list_parquet_files,
    resolve_hf_dataset_file_url,
)

CLIMBMIX_BASE_URL = resolve_hf_dataset_file_url(CLIMBMIX_REPO_ID, "")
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
        for entry in list_parquet_files(directory):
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
    base_url: str | None = None,
    max_attempts: int = 5,
    timeout_sec: float = 60.0,
    storage: StorageConfig | None = None,
) -> Path:
    filename = _shard_filename(index)
    final_path = Path(target_dir) / filename
    url = (
        f"{base_url.rstrip('/')}/{filename}"
        if base_url is not None
        else resolve_hf_dataset_file_url(CLIMBMIX_REPO_ID, filename, storage=storage)
    )
    return download_file_atomic(
        url,
        final_path,
        max_attempts=max_attempts,
        timeout_sec=timeout_sec,
        storage=storage,
    )


def download_climbmix_shards(
    num_train_shards: int,
    target_dir: str | Path,
    *,
    existing_dirs: list[str | Path] | Sequence[str | Path] | None = None,
    include_val_shard: bool = True,
    num_workers: int = 4,
    storage: StorageConfig | None = None,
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
                resolved[idx] = _download_one_shard(idx, target, storage=storage)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    idx: pool.submit(_download_one_shard, idx, target, storage=storage)
                    for idx in missing_indices
                }
                for idx, fut in futures.items():
                    resolved[idx] = fut.result()

    return [resolved[idx] for idx in wanted_indices]


class _BestFitDocBuffer:
    """Fast C/NumPy document buffer for bit-exact BOS-aligned Best-Fit row packing."""

    def __init__(self, initial_capacity: int = 2048) -> None:
        cap = max(64, int(initial_capacity))
        self.docs: list[np.ndarray] = []
        self._lens: np.ndarray = np.empty(cap, dtype=np.int32)
        self._scratch: np.ndarray = np.empty(cap, dtype=np.int32)
        self._mask: np.ndarray = np.empty(cap, dtype=np.bool_)

    def __len__(self) -> int:
        return len(self.docs)

    def _ensure_capacity(self, needed: int) -> None:
        cur_cap = int(self._lens.shape[0])
        if needed <= cur_cap:
            return
        new_cap = max(needed, cur_cap * 2)
        new_lens = np.empty(new_cap, dtype=np.int32)
        n = len(self.docs)
        if n > 0:
            new_lens[:n] = self._lens[:n]
        self._lens = new_lens
        self._scratch = np.empty(new_cap, dtype=np.int32)
        self._mask = np.empty(new_cap, dtype=np.bool_)

    def extend(self, encoded_docs: Sequence[Sequence[int] | np.ndarray]) -> None:
        m = len(encoded_docs)
        if m == 0:
            return
        n = len(self.docs)
        self._ensure_capacity(n + m)
        docs = self.docs
        lens = self._lens
        frombuf = np.frombuffer
        arr_cls = array.array
        i32 = np.int32
        for idx, doc in enumerate(encoded_docs):
            if isinstance(doc, np.ndarray):
                arr = np.ascontiguousarray(doc, dtype=i32).reshape(-1)
            else:
                arr = frombuf(arr_cls("i", doc), dtype=i32)
            docs.append(arr)
            lens[n + idx] = arr.shape[0]

    def restore_from_bytes(
        self,
        lens_b: bytes | bytearray,
        toks_b: bytes | bytearray,
    ) -> None:
        lens = np.frombuffer(lens_b, dtype=np.int32)
        toks = np.frombuffer(toks_b, dtype=np.int32).copy()
        m = int(lens.shape[0])
        self.docs = []
        self._ensure_capacity(max(64, m))
        if m == 0:
            return
        self._lens[:m] = lens
        docs = self.docs
        pos = 0
        for ln in lens.tolist():
            nxt = pos + int(ln)
            docs.append(toks[pos:nxt])
            pos = nxt

    def to_state_bytes(self) -> tuple[bytes, bytes]:
        n = len(self.docs)
        if n == 0:
            return b"", b""
        lens_bytes = self._lens[:n].astype(np.int32, copy=False).tobytes()
        toks_bytes = np.concatenate(self.docs).astype(np.int32, copy=False).tobytes()
        return lens_bytes, toks_bytes

    def pop_at(self, idx: int) -> np.ndarray:
        n = len(self.docs)
        doc = self.docs.pop(idx)
        if idx < n - 1:
            self._lens[idx : n - 1] = self._lens[idx + 1 : n]
        return doc

    def pack_row_into(
        self,
        row_out_np: np.ndarray,
        refill_fn: Callable[[], None],
        *,
        row_capacity: int,
        buffer_size: int,
    ) -> None:
        pos = 0
        docs = self.docs
        while pos < row_capacity:
            while len(docs) < buffer_size:
                refill_fn()

            n = len(docs)
            lens = self._lens[:n]
            remaining = row_capacity - pos

            mask = self._mask[:n]
            scratch = self._scratch[:n]
            np.less_equal(lens, remaining, out=mask)
            np.multiply(lens, mask, out=scratch)
            best_idx = int(scratch.argmax())
            best_len = int(scratch[best_idx])

            if best_len > 0:
                doc = self.pop_at(best_idx)
                row_out_np[pos : pos + best_len] = doc
                pos += best_len
            else:
                shortest_idx = int(lens.argmin())
                doc = self.pop_at(shortest_idx)
                row_out_np[pos : pos + remaining] = doc[:remaining]
                pos += remaining


def _read_parquet_row_group(shard_path: Path, rg_idx: int) -> tuple[list[str], int]:
    """Read `(valid_texts, num_row_groups)` from `(shard_path, rg_idx)` without shared state."""
    pf = pq.ParquetFile(shard_path)
    if pf.schema_arrow.get_field_index("text") < 0:
        raise ValueError(
            f"Parquet shard {shard_path} does not contain a 'text' column "
            f"(columns: {pf.schema_arrow.names})."
        )
    num_rgs = pf.num_row_groups
    if rg_idx >= num_rgs:
        return [], num_rgs
    rg_table = pf.read_row_group(rg_idx, columns=["text"])
    raw_texts = rg_table.column("text").to_pylist()
    texts = [t for t in raw_texts if isinstance(t, str)]
    del rg_table, raw_texts, pf
    try:
        pa.default_memory_pool().release_unused()
    except Exception:
        pass
    return texts, num_rgs


def _pack_bestfit_row(
    row_out: torch.Tensor,
    doc_buffer: _BestFitDocBuffer | list[list[int]] | list[np.ndarray],
    refill_fn: Callable[[], None],
    *,
    row_capacity: int,
    buffer_size: int,
) -> None:
    """Fill `row_out` (length `row_capacity`) in-place using BOS-aligned Best-Fit packing."""
    if isinstance(doc_buffer, _BestFitDocBuffer):
        doc_buffer.pack_row_into(
            row_out.numpy(),
            refill_fn,
            row_capacity=row_capacity,
            buffer_size=buffer_size,
        )
        return

    row_out_np = row_out.numpy()
    pos = 0
    while pos < row_capacity:
        while len(doc_buffer) < buffer_size:
            refill_fn()

        remaining = row_capacity - pos
        best_idx = BaseBestFitTokenStream.find_best_fit_index(
            [len(d) for d in doc_buffer],
            remaining,
        )
        if best_idx >= 0:
            doc = doc_buffer.pop(best_idx)
            doc_len = len(doc)
            row_out_np[pos : pos + doc_len] = doc
            pos += doc_len
        else:
            shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
            doc = doc_buffer.pop(shortest_idx)
            row_out_np[pos : pos + remaining] = doc[:remaining]
            pos += remaining


class BaseBestFitTokenStream(Iterator[tuple[torch.Tensor, torch.Tensor, dict[str, Any]]]):
    """Shared `[B, T]` Best-Fit token-packing stream base with pinned CUDA H2D ring staging."""

    def __init__(
        self,
        *,
        batch_size: int,
        seq_len: int,
        device: str | torch.device = "cpu",
        buffer_size: int = 1000,
        init_epoch: int = 1,
        staging_ring_size: int = 4,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if buffer_size < 1:
            raise ValueError(f"buffer_size must be >= 1, got {buffer_size}")

        self.batch_size: int = int(batch_size)
        self.device_batch_size: int = self.batch_size
        self.seq_len: int = int(seq_len)
        self.device: torch.device = torch.device(device)
        self.buffer_size: int = int(buffer_size)
        self._row_capacity: int = self.seq_len + 1
        self._epoch: int = max(1, int(init_epoch))

        self._use_pinned_cuda: bool = (
            self.device.type == "cuda" and torch.cuda.is_available()
        )
        self._staging_ring_size: int = max(2, int(staging_ring_size))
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

    @property
    def epoch(self) -> int:
        return self._epoch

    @staticmethod
    def find_best_fit_index(
        buffer_lengths: Sequence[int] | np.ndarray,
        needed: int,
    ) -> int:
        """Return index of longest buffered item with `0 < length <= needed`, or `-1`."""
        if needed <= 0 or len(buffer_lengths) == 0:
            return -1
        if isinstance(buffer_lengths, np.ndarray):
            mask = buffer_lengths <= needed
            if not bool(mask.any()):
                return -1
            masked = np.where(mask, buffer_lengths, 0)
            best_idx = int(masked.argmax())
            return best_idx if int(masked[best_idx]) > 0 else -1
        best_idx = -1
        best_len = 0
        for idx, length in enumerate(buffer_lengths):
            if best_len < length <= needed:
                best_idx = idx
                best_len = length
                if best_len == needed:
                    break
        return best_idx

    def yield_staged_batch(
        self,
        rows_inp: torch.Tensor,
        rows_lbl: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage `[B, T]` `(input_ids, labels)` via pinned ring + single `non_blocking=True` H2D copy."""
        if self._cpu_staging_ring is not None and self._staging_events is not None:
            slot = self._staging_ring_idx
            self._staging_ring_idx = (slot + 1) % self._staging_ring_size
            self._staging_events[slot].synchronize()
            staging = self._cpu_staging_ring[slot]
            staging[0].copy_(rows_inp)
            staging[1].copy_(rows_lbl)
            gpu_pair = staging.to(device=self.device, non_blocking=True)
            self._staging_events[slot].record(torch.cuda.current_stream(self.device))
            return gpu_pair[0], gpu_pair[1]

        inputs = rows_inp.clone()
        targets = rows_lbl.clone()
        if self.device.type != "cpu":
            inputs = inputs.to(device=self.device)
            targets = targets.to(device=self.device)
        return inputs, targets

    def state_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        raise NotImplementedError

    def __iter__(self) -> BaseBestFitTokenStream:
        return self


class BOSBestFitStream(BaseBestFitTokenStream):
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
        excluded_row_groups: set[tuple[Path, int]] | None = None,
    ) -> None:
        if not shards:
            raise ValueError("BOSBestFitStream requires at least 1 parquet shard.")
        super().__init__(
            batch_size=batch_size,
            seq_len=seq_len,
            device=device,
            buffer_size=buffer_size,
        )

        self.shards: list[Path] = [Path(s) for s in shards]
        self._resolved_shards: list[Path] = [s.resolve() for s in self.shards]
        self._excluded_row_groups: frozenset[tuple[Path, int]] = (
            frozenset((Path(p).resolve(), int(rg)) for p, rg in excluded_row_groups)
            if excluded_row_groups
            else frozenset()
        )
        self.tokenizer: LLMTokenizer = tokenizer
        self.tokenizer_threads: int = max(1, int(tokenizer_threads))
        self.tokenizer_batch_size: int = max(1, int(tokenizer_batch_size))

        self._doc_buffer: _BestFitDocBuffer = _BestFitDocBuffer(
            max(2048, self.buffer_size + self.tokenizer_batch_size * 2)
        )
        self._closed: bool = False
        self._prefetch_pool: ThreadPoolExecutor | None = None
        self._prefetch_key: tuple[int, int] | None = None
        self._prefetch_future: Future[tuple[list[str], int]] | None = None

        self._pq_idx: int = 0
        self._rg_idx: int = 0
        self._text_offset: int = 0
        self._cached_rg_key: tuple[int, int] | None = None
        self._cached_rg_texts: list[str] = []
        self._cached_num_rgs: dict[int, int] = {}

        if self._excluded_row_groups:
            has_unexcluded = False
            for pq_i, sp in enumerate(self.shards):
                pf = pq.ParquetFile(sp)
                if pf.schema_arrow.get_field_index("text") < 0:
                    raise ValueError(
                        f"Parquet shard {sp} does not contain a 'text' column "
                        f"(columns: {pf.schema_arrow.names})."
                    )
                n_rgs = pf.num_row_groups
                self._cached_num_rgs[pq_i] = n_rgs
                for rg_i in range(n_rgs):
                    if not self._is_rg_excluded(pq_i, rg_i):
                        has_unexcluded = True
                        break
                if has_unexcluded:
                    break
            if not has_unexcluded:
                raise ValueError(
                    "All row groups across all training shards are excluded by excluded_row_groups."
                )

        if resume_state:
            self._apply_resume_state(resume_state)

        self._row_buffer: torch.Tensor = torch.empty(
            (self.batch_size, self._row_capacity),
            dtype=torch.long,
        )
        self._row_buffer_np: np.ndarray = self._row_buffer.numpy()

        self._prefetch_pool = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="llm-rg-prefetch",
        )
        self._schedule_prefetch(self._pq_idx, self._rg_idx)

    def _apply_resume_state(self, resume_state: Mapping[str, Any]) -> None:
        init_pq = max(0, int(resume_state.get("pq_idx", 0)))
        init_rg = max(0, int(resume_state.get("rg_idx", 0)))
        init_off = max(0, int(resume_state.get("text_offset", 0)))
        init_epoch = max(1, int(resume_state.get("epoch", 1)))

        num_shards = len(self.shards)
        if init_pq >= num_shards:
            init_epoch += init_pq // num_shards
            init_pq = init_pq % num_shards
            init_rg = 0
            init_off = 0

        self._pq_idx = init_pq
        self._rg_idx = init_rg
        self._text_offset = init_off
        self._epoch = init_epoch
        self._cached_rg_key = None
        self._cached_rg_texts = []

        lens_b = resume_state.get("doc_buffer_lens")
        toks_b = resume_state.get("doc_buffer_toks")
        if isinstance(lens_b, (bytes, bytearray)) and isinstance(
            toks_b, (bytes, bytearray)
        ):
            self._doc_buffer.restore_from_bytes(lens_b, toks_b)
        else:
            self._doc_buffer.restore_from_bytes(b"", b"")

    @staticmethod
    def _consume_unused_future_exception(
        fut: Future[tuple[list[str], int]] | None,
    ) -> None:
        if fut is not None and fut.done() and not fut.cancelled():
            try:
                _ = fut.exception()
            except Exception:
                pass

    def _shutdown_prefetch(self, *, wait: bool) -> None:
        self._closed = True
        fut = getattr(self, "_prefetch_future", None)
        self._prefetch_future = None
        self._prefetch_key = None
        pool = getattr(self, "_prefetch_pool", None)
        self._prefetch_pool = None
        if pool is not None:
            pool.shutdown(wait=wait, cancel_futures=True)
        self._consume_unused_future_exception(fut)

    def close(self) -> None:
        """Cleanly shut down the background row-group prefetch executor."""
        self._shutdown_prefetch(wait=True)

    def __del__(self) -> None:
        try:
            self._shutdown_prefetch(wait=False)
        except Exception:
            pass

    def _is_rg_excluded(self, pq_idx: int, rg_idx: int) -> bool:
        if not self._excluded_row_groups:
            return False
        return (self._resolved_shards[pq_idx], int(rg_idx)) in self._excluded_row_groups

    def _next_rg_coordinates(
        self,
        pq_idx: int,
        rg_idx: int,
        num_rgs: int,
    ) -> tuple[int, int]:
        if rg_idx + 1 < num_rgs:
            return pq_idx, rg_idx + 1
        return (pq_idx + 1) % len(self.shards), 0

    def _schedule_prefetch(self, pq_idx: int, rg_idx: int) -> None:
        if self._closed or self._prefetch_pool is None:
            return
        if not (0 <= pq_idx < len(self.shards)):
            return
        if self._excluded_row_groups:
            steps_checked = 0
            max_checks = max(1, len(self.shards) * 64)
            while self._is_rg_excluded(pq_idx, rg_idx) and steps_checked < max_checks:
                n_rgs = self._cached_num_rgs.get(pq_idx)
                if n_rgs is None:
                    return
                pq_idx, rg_idx = self._next_rg_coordinates(pq_idx, rg_idx, n_rgs)
                steps_checked += 1
            if self._is_rg_excluded(pq_idx, rg_idx):
                return
        key = (pq_idx, rg_idx)
        if self._cached_rg_key == key or self._prefetch_key == key:
            return
        cached_n = self._cached_num_rgs.get(pq_idx)
        if cached_n is not None and rg_idx >= cached_n:
            return
        old_fut = self._prefetch_future
        if old_fut is not None and not old_fut.done():
            old_fut.cancel()
        self._consume_unused_future_exception(old_fut)
        try:
            self._prefetch_future = self._prefetch_pool.submit(
                _read_parquet_row_group,
                self.shards[pq_idx],
                rg_idx,
            )
            self._prefetch_key = key
        except RuntimeError:
            self._prefetch_future = None
            self._prefetch_key = None

    def _load_rg_texts(self, pq_idx: int, rg_idx: int) -> tuple[list[str], int]:
        key = (pq_idx, rg_idx)
        if self._cached_rg_key == key:
            return self._cached_rg_texts, self._cached_num_rgs[pq_idx]

        cached_n = self._cached_num_rgs.get(pq_idx)
        if cached_n is not None and rg_idx >= cached_n:
            self._schedule_prefetch((pq_idx + 1) % len(self.shards), 0)
            return [], cached_n

        if self._prefetch_key == key and self._prefetch_future is not None:
            fut = self._prefetch_future
            self._prefetch_future = None
            self._prefetch_key = None
            texts, num_rgs = fut.result()
        else:
            texts, num_rgs = _read_parquet_row_group(self.shards[pq_idx], rg_idx)

        self._cached_num_rgs[pq_idx] = num_rgs
        if rg_idx >= num_rgs:
            self._schedule_prefetch((pq_idx + 1) % len(self.shards), 0)
            return [], num_rgs

        self._cached_rg_key = key
        self._cached_rg_texts = texts
        next_pq, next_rg = self._next_rg_coordinates(pq_idx, rg_idx, num_rgs)
        self._schedule_prefetch(next_pq, next_rg)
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

            if self._is_rg_excluded(self._pq_idx, self._rg_idx):
                num_rgs = self._cached_num_rgs.get(self._pq_idx)
                if num_rgs is None:
                    pf = pq.ParquetFile(self.shards[self._pq_idx])
                    if pf.schema_arrow.get_field_index("text") < 0:
                        raise ValueError(
                            f"Parquet shard {self.shards[self._pq_idx]} does not contain a 'text' column "
                            f"(columns: {pf.schema_arrow.names})."
                        )
                    num_rgs = pf.num_row_groups
                    self._cached_num_rgs[self._pq_idx] = num_rgs
                self._rg_idx += 1
                self._text_offset = 0
                if self._rg_idx >= num_rgs:
                    self._pq_idx += 1
                    self._rg_idx = 0
                continue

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
            lens_b, toks_b = self._doc_buffer.to_state_bytes()
            st["doc_buffer_lens"] = lens_b
            st["doc_buffer_toks"] = toks_b
        return st

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._apply_resume_state(state)
        self._schedule_prefetch(self._pq_idx, self._rg_idx)

    def __iter__(self) -> BOSBestFitStream:
        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        row_buf_np = self._row_buffer_np
        doc_buf = self._doc_buffer
        refill_fn = self._refill_once
        row_cap = self._row_capacity
        buf_sz = self.buffer_size
        for row_idx in range(self.batch_size):
            doc_buf.pack_row_into(
                row_buf_np[row_idx],
                refill_fn,
                row_capacity=row_cap,
                buffer_size=buf_sz,
            )

        state = self.state_dict(include_buffer=False)
        inputs, targets = self.yield_staged_batch(
            self._row_buffer[:, :-1],
            self._row_buffer[:, 1:],
        )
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
    consumed_row_groups: set[tuple[Path, int]] | None = None,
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
        resolved_cache: dict[Path, Path] = {}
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
                if consumed_row_groups is not None:
                    rsp = resolved_cache.get(sp)
                    if rsp is None:
                        rsp = sp.resolve()
                        resolved_cache[sp] = rsp
                    consumed_row_groups.add((rsp, int(rg_idx)))
                yielded = True
                for i in range(0, len(texts), tok_batch_size):
                    yield texts[i : i + tok_batch_size]
            if not yielded:
                raise ValueError(f"Parquet shards contain zero valid text rows: {shard_paths}")

    chunk_iter = _iter_rg_chunks()
    doc_buffer = _BestFitDocBuffer(max(2048, eff_buffer_size + tok_batch_size * 2))

    def refill() -> None:
        chunk = next(chunk_iter)
        doc_buffer.extend(
            tokenizer.encode(chunk, prepend_bos=True, num_threads=tok_threads)
        )

    row_capacity = int(seq_len) + 1
    packed = torch.empty((int(num_sequences), row_capacity), dtype=torch.long)
    packed_np = packed.numpy()
    for row_i in range(int(num_sequences)):
        doc_buffer.pack_row_into(
            packed_np[row_i],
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
