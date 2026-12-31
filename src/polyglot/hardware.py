"""Hardware discovery, smart GPU selection (auto-targeting RTX 5090), and AMP helpers."""

from __future__ import annotations

import os
import random
from contextlib import AbstractContextManager, nullcontext
from typing import Any

# Configure Triton, Inductor cache routing & CUDA allocator defaults before importing torch:
# - Route TORCHINDUCTOR_CACHE_DIR & TRITON_CACHE_DIR to `<library_dir>/compiler_cache/` when
#   `storage.library_dir` is set in `config.yaml` so multi-GB `max-autotune` caches never fill `/tmp` (`tmpfs`)
# - TRITON_DEFAULT_FP_FUSION=1 silences Triton 3.9+ deprecation warnings while keeping FP fusion
# - expandable_segments:True prevents CUDA allocator fragmentation across dynamic batch shapes
from polyglot.storage import configure_compiler_cache_env

configure_compiler_cache_env()
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from polyglot.config import PrecisionType


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (CPU & CUDA) RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(spec: str = "auto") -> torch.device:
    """Resolve a device specification, ranking multi-GPU systems by capability & VRAM.

    On multi-GPU workstations (e.g. RTX 4090 at `cuda:0` + RTX 5090 at `cuda:1`),
    `spec="auto"` selects the GPU with the highest `(compute_capability, total_memory)`
    so training automatically lands on the Blackwell RTX 5090. You can also pass a
    substring like `"5090"` or `"4090"`, or explicit `"cuda:0"`, `"cuda:1"`, `"cpu"`.
    """
    cleaned = spec.strip().lower()
    if cleaned == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")

    n_gpus = torch.cuda.device_count()
    if cleaned == "auto":
        best_idx = max(
            range(n_gpus),
            key=lambda i: (
                torch.cuda.get_device_capability(i),
                torch.cuda.get_device_properties(i).total_memory,
            ),
        )
        return torch.device(f"cuda:{best_idx}")

    # Allow friendly GPU name substring matching such as `--device 5090`
    if not cleaned.startswith("cuda"):
        for idx in range(n_gpus):
            if cleaned in torch.cuda.get_device_name(idx).lower():
                return torch.device(f"cuda:{idx}")

    return torch.device(spec)


def describe_devices(selected: torch.device | None = None) -> list[dict[str, Any]]:
    """Return structured metadata for all visible CUDA GPUs (or CPU fallback)."""
    if not torch.cuda.is_available():
        return [
            {
                "device": "cpu",
                "name": "CPU",
                "capability": "-",
                "memory_gib": 0.0,
                "bf16": True,
                "selected": selected is None or selected.type == "cpu",
            }
        ]

    target = selected or resolve_device("auto")
    target_idx = target.index if target.type == "cuda" and target.index is not None else 0
    rows: list[dict[str, Any]] = []
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        major, minor = torch.cuda.get_device_capability(idx)
        rows.append(
            {
                "device": f"cuda:{idx}",
                "name": props.name,
                "capability": f"sm_{major}{minor} ({major}.{minor})",
                "memory_gib": round(props.total_memory / (1024**3), 1),
                "bf16": major >= 8,
                "selected": target.type == "cuda" and idx == target_idx,
            }
        )
    return rows


def configure_cuda_performance(
    device: torch.device,
    *,
    deterministic: bool = False,
) -> None:
    """Bind current CUDA device (avoiding stray contexts on idle GPUs) and configure TF32 / determinism."""
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True, warn_only=False)
        else:
            torch.backends.cudnn.deterministic = False
            torch.use_deterministic_algorithms(False)
    elif deterministic:
        torch.use_deterministic_algorithms(True, warn_only=False)
    else:
        torch.use_deterministic_algorithms(False)


def get_autocast_context(
    device: torch.device,
    precision: PrecisionType,
    *,
    enabled: bool = True,
) -> AbstractContextManager[Any]:
    """Return the appropriate `torch.amp.autocast` context manager (or `nullcontext` when disabled)."""
    if not enabled:
        return nullcontext()
    if device.type == "cuda":
        if precision == "bf16":
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if precision == "fp16":
            return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()
