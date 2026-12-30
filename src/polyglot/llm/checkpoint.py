"""Atomic checkpoint serialization & leak-free selective loading for Polyglot Causal LLMs.

Reuses `polyglot.checkpoint._load_checkpoint_payload` (`_weights_only_unpickler` + meta-stub
selective zip record loading) so `include_optimizer=False` skips reading optimizer buffers
from disk without triggering PyTorch 2.16 + Python 3.13 `UntypedStorage` reference-cycle leaks.
"""

from __future__ import annotations

from collections.abc import Callable
import datetime as dt
import os
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn as nn

from polyglot.checkpoint import (
    _load_checkpoint_payload,
    clean_state_dict,
    get_git_provenance,
)
from polyglot.hardware import resolve_device
from polyglot.llm.config import PolyglotLLMConfig
from polyglot.model.causal import CausalTransformer

__all__ = [
    "unwrap_causal_model",
    "save_llm_checkpoint",
    "load_llm_checkpoint",
]


def unwrap_causal_model(model: nn.Module) -> CausalTransformer:
    """Unwrap a `torch.compile` OptimizedModule (or wrapper) back to `CausalTransformer`."""
    raw: Any = getattr(model, "_orig_mod", model)
    if not isinstance(raw, CausalTransformer) and hasattr(raw, "module"):
        raw = getattr(raw, "module")
        raw = getattr(raw, "_orig_mod", raw)
    if not isinstance(raw, CausalTransformer):
        raise TypeError(f"Expected CausalTransformer, got {type(raw).__name__}")
    return raw


def _sanitize_for_weights_only(obj: Any) -> Any:
    """Normalize metadata containers to primitives + CPU tensors safe for `weights_only=True`."""
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return obj
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, Path):
        return os.fspath(obj)
    if isinstance(obj, dict):
        return {
            _sanitize_for_weights_only(k): _sanitize_for_weights_only(v)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_sanitize_for_weights_only(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_sanitize_for_weights_only(v) for v in obj)
    item_fn = getattr(obj, "item", None)
    if callable(item_fn):
        return item_fn()
    return str(obj)


def save_llm_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    cfg: PolyglotLLMConfig,
    tokenizer_meta: dict[str, Any] | None = None,
    optimizer: Any | None = None,
    dataloader_state: dict[str, Any] | None = None,
    live_model_state_dict: dict[str, torch.Tensor] | None = None,
    ema_shadow_fp32: list[torch.Tensor] | None = None,
    trainer_state: dict[str, Any] | None = None,
    step: int = 0,
    epoch: int = 1,
    tokens_seen: int = 0,
    best_val_loss: float = float("inf"),
    best_val_bpb: float = float("inf"),
    best_core_metric: float = 0.0,
    metrics: dict[str, Any] | None = None,
    before_replace: Callable[[Path], None] | None = None,
) -> Path:
    """Atomically write a self-describing Polyglot Causal LLM checkpoint to `path`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw_model = unwrap_causal_model(model)

    export_fp32_fn = getattr(optimizer, "export_fp32_state_dict", None)
    if callable(export_fp32_fn) and bool(getattr(optimizer, "uses_fp32_master", False)):
        try:
            saved_model_sd: dict[str, torch.Tensor] = export_fp32_fn(raw_model, cpu=True)
        except TypeError:
            saved_model_sd = export_fp32_fn(raw_model)
    else:
        saved_model_sd = clean_state_dict(raw_model.state_dict())

    opt_sd: Any = None
    if optimizer is not None:
        try:
            opt_sd = optimizer.state_dict(cpu=True)
        except TypeError:
            opt_sd = optimizer.state_dict()

    now_ts = round(time.time(), 3)
    iso_utc = dt.datetime.fromtimestamp(now_ts, tz=dt.timezone.utc).isoformat()
    prov = get_git_provenance()
    payload: dict[str, Any] = {
        "format": "polyglot_llm_v1",
        "config": cfg.to_dict(),
        "tokenizer_meta": _sanitize_for_weights_only(tokenizer_meta or {}),
        "model_state_dict": saved_model_sd,
        "live_model_state_dict": (
            clean_state_dict(live_model_state_dict)
            if live_model_state_dict is not None
            else None
        ),
        "ema_shadow_fp32": (
            [t.detach().cpu().to(dtype=torch.float32).clone() for t in ema_shadow_fp32]
            if ema_shadow_fp32 is not None
            else None
        ),
        "trainer_state": (
            _sanitize_for_weights_only(trainer_state)
            if trainer_state is not None
            else None
        ),
        "optimizer_state_dict": opt_sd,
        "dataloader_state": (
            _sanitize_for_weights_only(dataloader_state)
            if dataloader_state is not None
            else None
        ),
        "step": int(step),
        "epoch": int(epoch),
        "tokens_seen": int(tokens_seen),
        "best_val_loss": float(best_val_loss),
        "best_val_bpb": float(best_val_bpb),
        "best_core_metric": float(best_core_metric),
        "metrics": _sanitize_for_weights_only(metrics or {}),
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


def load_llm_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "auto",
    include_optimizer: bool = True,
) -> tuple[CausalTransformer, PolyglotLLMConfig, dict[str, Any]]:
    """Load `(model, config, metadata)` from a Polyglot Causal LLM checkpoint."""
    resolved_device = resolve_device(device) if isinstance(device, str) else device
    payload = _load_checkpoint_payload(path, include_optimizer=include_optimizer)

    cfg = PolyglotLLMConfig.from_dict(payload["config"])
    model = CausalTransformer(cfg.model, _skip_init=True)
    raw_sd = payload.pop("model_state_dict")
    cleaned_sd = clean_state_dict(raw_sd)
    del raw_sd
    model.load_state_dict(cleaned_sd, strict=True)
    del cleaned_sd
    model.to(resolved_device)
    model.eval()

    metadata: dict[str, Any] = {
        "format": payload.get("format", "polyglot_llm_v1"),
        "tokenizer_meta": payload.get("tokenizer_meta", {}),
        "dataloader_state": payload.get("dataloader_state"),
        "step": int(payload.get("step", 0)),
        "epoch": int(payload.get("epoch", 1)),
        "tokens_seen": int(payload.get("tokens_seen", 0)),
        "best_val_loss": float(payload.get("best_val_loss", float("inf"))),
        "best_val_bpb": float(payload.get("best_val_bpb", float("inf"))),
        "best_core_metric": float(payload.get("best_core_metric", 0.0)),
        "metrics": payload.get("metrics", {}),
        "wall_time": payload.get("wall_time"),
        "timestamp_utc": payload.get("timestamp_utc"),
        "git_sha": payload.get("git_sha"),
        "git_dirty": payload.get("git_dirty"),
        "optimizer_state_dict": (
            payload.pop("optimizer_state_dict", None) if include_optimizer else None
        ),
        "live_model_state_dict": (
            payload.pop("live_model_state_dict", None) if include_optimizer else None
        ),
        "ema_shadow_fp32": (
            payload.pop("ema_shadow_fp32", None) if include_optimizer else None
        ),
        "trainer_state": (
            payload.pop("trainer_state", None) if include_optimizer else None
        ),
    }
    del payload
    return model, cfg, metadata
