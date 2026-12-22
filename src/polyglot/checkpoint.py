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
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from polyglot.config import PolyglotConfig
from polyglot.hardware import resolve_device
from polyglot.model import Seq2SeqTransformer
from polyglot.tokenizer import PolyglotTokenizer


def unwrap_model(model: nn.Module) -> Seq2SeqTransformer:
    """Unwrap a `torch.compile` OptimizedModule back to the underlying `Seq2SeqTransformer`."""
    raw = getattr(model, "_orig_mod", model)
    if not isinstance(raw, Seq2SeqTransformer):
        raise TypeError(f"Expected Seq2SeqTransformer, got {type(raw).__name__}")
    return raw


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

    payload: dict[str, Any] = {
        "config": cfg.to_dict(),
        "tokenizer_json": tokenizer.to_json_str(),
        "model_state_dict": clean_state_dict(raw_model.state_dict()),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "step": step,
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "metrics": metrics or {},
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


def load_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "auto",
    include_optimizer: bool = True,
) -> tuple[Seq2SeqTransformer, PolyglotTokenizer, PolyglotConfig, dict[str, Any]]:
    """Load `(model, tokenizer, config, metadata)` from a single checkpoint file."""
    resolved_device = resolve_device(device) if isinstance(device, str) else device
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not include_optimizer:
        payload.pop("optimizer_state_dict", None)

    cfg = PolyglotConfig.from_dict(payload["config"])
    tokenizer = PolyglotTokenizer.from_json_str(payload["tokenizer_json"])
    model = Seq2SeqTransformer(cfg.model, pad_id=tokenizer.pad_id)
    raw_sd = payload.pop("model_state_dict")
    model.load_state_dict(clean_state_dict(raw_sd), strict=True)
    del raw_sd
    model.to(resolved_device)
    model.eval()

    metadata = {
        "step": int(payload.get("step", 0)),
        "epoch": int(payload.get("epoch", 0)),
        "best_val_loss": float(payload.get("best_val_loss", float("inf"))),
        "metrics": payload.get("metrics", {}),
        "optimizer_state_dict": payload.pop("optimizer_state_dict", None) if include_optimizer else None,
    }
    del payload
    return model, tokenizer, cfg, metadata
