"""Self-contained atomic checkpoint serialization.

Every Polyglot `.pt` checkpoint bundles:
    1. `config` — Full `PolyglotConfig` dictionary (architecture, data, optimizer)
    2. `tokenizer_json` — Serialized shared Byte-Level BPE tokenizer
    3. `model_state_dict` — Unwrapped model weights (`_orig_mod.` stripped if `torch.compile`d)
    4. `optimizer_state_dict` — Muon + AdamW momentum/variance buffers (for resuming)
    5. `step`, `epoch`, `best_val_loss`, and `metrics`

Because both the config and BPE vocabulary live inside the `.pt` file, inference requires
only `--checkpoint path/to/best.pt` with zero external metadata files.
"""

from __future__ import annotations

from collections.abc import Callable
import datetime as dt
import functools
import io
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Protocol, cast

import torch
import torch._weights_only_unpickler as _weights_only_unpickler
import torch.nn as nn

from polyglot.config import PolyglotConfig
from polyglot.hardware import resolve_device
from polyglot.model import Seq2SeqTransformer
from polyglot.quantize import (
    QUANTIZED_FORMAT_V1,
    QuantizeMode,
    parse_quantize_mode,
    quantize_seq2seq_model,
    reconstruct_edge_seq2seq_model,
)
from polyglot.tokenizer import PolyglotTokenizer


class _ZipRecordReader(Protocol):
    """Runtime interface of `torch._C.PyTorchFileReader` (whose `.pyi` omits `has_record`)."""

    def has_record(self, name: str) -> bool: ...
    def get_record(self, name: str) -> bytes: ...
    def get_storage_from_record(self, name: str, numel: int, storage_type: Any) -> Any: ...


def unwrap_model(model: nn.Module) -> Seq2SeqTransformer:
    """Unwrap a `torch.compile` OptimizedModule back to the underlying `Seq2SeqTransformer`."""
    raw = getattr(model, "_orig_mod", model)
    if not isinstance(raw, Seq2SeqTransformer):
        raise TypeError(f"Expected Seq2SeqTransformer, got {type(raw).__name__}")
    return raw


@functools.lru_cache(maxsize=4)
def get_git_provenance(repo_dir: Path | None = None) -> dict[str, Any]:
    """Return cached `(git_sha, git_dirty)` for `repo_dir` (safe fallback if outside git)."""
    cwd = repo_dir or Path(__file__).resolve().parents[2]
    sha = "unknown"
    dirty = False
    try:
        res_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if res_sha.returncode == 0 and res_sha.stdout.strip():
            sha = res_sha.stdout.strip()
        res_st = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if res_st.returncode == 0:
            dirty = bool(res_st.stdout.strip())
    except Exception:
        pass
    return {"git_sha": sha, "git_dirty": dirty}


def clean_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip any `_orig_mod.` prefix from state-dict keys."""
    prefix = "_orig_mod."
    return {
        (k[len(prefix) :] if k.startswith(prefix) else k): v.detach().cpu()
        for k, v in state_dict.items()
    }


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    tokenizer: PolyglotTokenizer,
    cfg: PolyglotConfig,
    optimizer: Any | None = None,
    step: int = 0,
    epoch: int = 0,
    best_val_loss: float = float("inf"),
    metrics: dict[str, Any] | None = None,
    before_replace: Callable[[Path], None] | None = None,
) -> Path:
    """Atomically write a self-describing Polyglot checkpoint to `path`.

    `path` is never unlinked or modified while `.tmp.pt` is being written; `before_replace`
    (if provided) runs only after `.tmp.pt` is completely written and immediately before
    the atomic POSIX `replace()` onto `path`. Any partial `.tmp.pt` is unlinked on error.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw_model = unwrap_model(model)

    now_ts = round(time.time(), 3)
    iso_utc = dt.datetime.fromtimestamp(now_ts, tz=dt.timezone.utc).isoformat()
    prov = get_git_provenance()
    payload: dict[str, Any] = {
        "config": cfg.to_dict(),
        "tokenizer_json": tokenizer.to_json_str(),
        "model_state_dict": clean_state_dict(raw_model.state_dict()),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "step": step,
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "metrics": metrics or {},
        "wall_time": now_ts,
        "timestamp_utc": iso_utc,
        "git_sha": prov["git_sha"],
        "git_dirty": prov["git_dirty"],
    }

    tmp = target.with_suffix(".tmp.pt")
    try:
        torch.save(payload, tmp)
        if before_replace is not None:
            before_replace(target)
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target


def _load_checkpoint_payload(
    path: str | Path,
    *,
    include_optimizer: bool,
) -> dict[str, Any]:
    """Load checkpoint dict on CPU without `weights_only=False` `_pickle.Unpickler` leaks.

    Note on PyTorch 2.16 + Python 3.13 memory leak:
        `torch.load(..., weights_only=False)` subclasses C `_pickle.Unpickler` inside `_load`
        and binds `unpickler.persistent_load = persistent_load`, creating an uncollectable
        C-level reference cycle retaining `loaded_storages` (~590 MB of `UntypedStorage` per
        checkpoint) across `gc.collect()`. Using `_weights_only_unpickler` (`weights_only=True`)
        eliminates the leak completely (`0` retained storages).

    Fast selective load (`include_optimizer=False`):
        Unpickles `data.pkl` (~35 KB) against `meta` storage stubs first, drops
        `optimizer_state_dict`, and reads ONLY the `model_state_dict` zip records (~241 MB),
        skipping ~376 MB (61%) of optimizer buffers on external USB magnetic disks.
    """
    if include_optimizer:
        with torch.serialization.safe_globals([bytes]):
            payload_full: dict[str, Any] = torch.load(
                path, map_location="cpu", weights_only=True
            )
        return payload_full

    fspath = os.fspath(path)
    try:
        reader: _ZipRecordReader = cast(Any, torch._C.PyTorchFileReader(fspath))
        byteorder_needs_swap = False
        if reader.has_record("byteorder"):
            bo = reader.get_record("byteorder")
            if bo in (b"little", b"big") and bo.decode() != sys.byteorder:
                byteorder_needs_swap = True

        meta_map: dict[str, tuple[Any, torch.dtype, int]] = {}

        def _persistent_load_meta(pid: Any) -> Any:
            if not isinstance(pid, tuple) or len(pid) < 5:
                raise RuntimeError("Unexpected checkpoint storage tuple")
            storage_type, key, _location, numel = pid[1], pid[2], pid[3], pid[4]
            dtype: torch.dtype = (
                torch.uint8 if storage_type is torch.UntypedStorage else storage_type.dtype
            )
            entry = meta_map.get(key)
            if entry is None:
                nbytes = int(numel) * int(dtype.itemsize)
                meta_u = torch.UntypedStorage(nbytes, device="meta")
                ts = torch.storage.TypedStorage(wrap_storage=meta_u, dtype=dtype, _internal=True)
                meta_map[key] = (ts, dtype, nbytes)
                return ts
            return entry[0]

        with torch.serialization.safe_globals([bytes]):
            unpickler: Any = _weights_only_unpickler.Unpickler(
                io.BytesIO(reader.get_record("data.pkl"))
            )
            unpickler.persistent_load = _persistent_load_meta
            try:
                payload: dict[str, Any] = unpickler.load()
            finally:
                unpickler.persistent_load = None
        del unpickler

        payload.pop("optimizer_state_dict", None)
        payload.pop("live_model_state_dict", None)
        payload.pop("ema_shadow_fp32", None)
        payload.pop("trainer_state", None)
        payload.pop("epistemic_state", None)
        meta_cdata_to_spec = {
            ts._untyped_storage._cdata: (key, dtype, nbytes)
            for key, (ts, dtype, nbytes) in meta_map.items()
        }

        raw_msd: dict[str, torch.Tensor] = payload["model_state_dict"]
        loaded_real: dict[str, torch.UntypedStorage] = {}
        real_msd: dict[str, torch.Tensor] = {}
        for name, meta_t in raw_msd.items():
            key, dtype, nbytes = meta_cdata_to_spec[meta_t.untyped_storage()._cdata]
            real_u = loaded_real.get(key)
            if real_u is None:
                real_u = (
                    reader.get_storage_from_record(f"data/{key}", nbytes, torch.UntypedStorage)
                    ._typed_storage()
                    ._untyped_storage
                )
                if byteorder_needs_swap:
                    real_u.byteswap(dtype)
                loaded_real[key] = real_u
            real_t = torch.empty((0,), dtype=meta_t.dtype, device="cpu").set_(
                real_u,
                meta_t.storage_offset(),
                meta_t.size(),
                meta_t.stride(),
            )
            real_msd[name] = real_t

        payload["model_state_dict"] = real_msd
        del raw_msd, loaded_real, meta_cdata_to_spec, meta_map, reader
        return payload
    except Exception:
        fallback: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
        fallback.pop("optimizer_state_dict", None)
        fallback.pop("live_model_state_dict", None)
        fallback.pop("ema_shadow_fp32", None)
        fallback.pop("trainer_state", None)
        fallback.pop("epistemic_state", None)
        return fallback


def load_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "auto",
    include_optimizer: bool = True,
    quantize: QuantizeMode = "none",
) -> tuple[Seq2SeqTransformer, PolyglotTokenizer, PolyglotConfig, dict[str, Any]]:
    """Load `(model, tokenizer, config, metadata)` from a standard or `polyglot_edge_v1` checkpoint."""
    parsed_quantize = parse_quantize_mode(quantize)
    resolved_device = resolve_device(device) if isinstance(device, str) else device
    payload = _load_checkpoint_payload(path, include_optimizer=include_optimizer)

    cfg = PolyglotConfig.from_dict(payload["config"])
    tokenizer = PolyglotTokenizer.from_json_str(payload["tokenizer_json"])
    raw_sd = payload.pop("model_state_dict")
    cleaned_sd = clean_state_dict(raw_sd)
    del raw_sd

    q_format = payload.get("quantized_format")
    raw_bits = payload.get("bits")
    raw_group_size = payload.get("group_size")
    edge_group_size = int(raw_group_size) if raw_group_size is not None else 64

    if q_format == QUANTIZED_FORMAT_V1:
        if raw_bits is None:
            raise ValueError("polyglot_edge_v1 checkpoint is missing required 'bits' field.")
        model = reconstruct_edge_seq2seq_model(
            cfg,
            pad_id=tokenizer.pad_id,
            state_dict=cleaned_sd,
            bits=int(raw_bits),
            group_size=edge_group_size,
        )
    elif q_format is not None:
        raise ValueError(f"Unsupported checkpoint quantized_format: {q_format!r}")
    else:
        model = Seq2SeqTransformer(cfg.model, pad_id=tokenizer.pad_id, _skip_init=True)
        model.load_state_dict(cleaned_sd, strict=True)
    del cleaned_sd

    if parsed_quantize != "none":
        model = quantize_seq2seq_model(
            model,
            parsed_quantize,
            device=resolved_device,
            group_size=edge_group_size,
            inplace=True,
        )
    else:
        model.to(resolved_device)
        model.eval()

    metadata = {
        "step": int(payload.get("step", 0)),
        "epoch": int(payload.get("epoch", 0)),
        "best_val_loss": float(payload.get("best_val_loss", float("inf"))),
        "metrics": payload.get("metrics", {}),
        "wall_time": payload.get("wall_time"),
        "timestamp_utc": payload.get("timestamp_utc"),
        "git_sha": payload.get("git_sha"),
        "git_dirty": payload.get("git_dirty"),
        "quantized_format": q_format,
        "bits": int(raw_bits) if raw_bits is not None else None,
        "group_size": int(raw_group_size) if raw_group_size is not None else None,
        "optimizer_state_dict": payload.pop("optimizer_state_dict", None) if include_optimizer else None,
    }
    del payload
    return model, tokenizer, cfg, metadata
