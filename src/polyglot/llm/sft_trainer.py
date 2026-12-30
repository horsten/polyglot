"""Supervised Fine-Tuning (`LLMSFTTrainer`) for Polyglot Causal LLMs with `HybridMuonAdamW` & `ChatCORE`.

Features:
  - Decoupled `--base` pretrained checkpoint (`47M` / `110M` / `235M`) + reusable declarative SFT
    YAML presets (`data.train_tasks`, `data.val_tasks`, auto-derived non-colliding `output_dir`).
  - Proper-scoring token-weighted gradient accumulation (`sum(loss_sum) / sum(valid_tokens)`) across
    `grad_accum_steps` with `O(device_batch_size)` peak activation memory.
  - Supports both:
      1. `nanochat`-style fixed-horizon `WSD` SFT (`training.seamless: false`, default — 100%
         unchanged control behavior), and
      2. Horizon-Free Continuous Seamless SFT (`training.seamless: true`), which restores full
         pretraining state (`W_live`, FP32 `W_EMA` with continuous `base_step + step` counter and
         `ema_elastic_pull`, `optimizer_state_dict` including `EquiMuon` momentum, `NorMuon`
         variance & `torch_drift_buf`, `Law-12` Homeostatic Sphere-Cap WD without cap inflation,
         and closed-loop `Carnot` thermal-gap control on a deterministic gradient-excluded SFT
         monitor carveout with `0` WSD warmup and `0` WSD warmdown).
  - Inline SFT `val_loss` / `val_bpb`, 4 live multi-turn/calculator/identity/Danish sample probes,
    and periodic + final `ChatCORE` evaluation logged to `metrics.jsonl`.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any

from rich.console import Console
from rich.table import Table
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from polyglot.checkpoint import clean_state_dict, get_git_provenance
from polyglot.config import MuonOrthoType, PrecisionType, _parse_override_value
from polyglot.hardware import (
    configure_cuda_performance,
    get_autocast_context,
    resolve_device,
    seed_everything,
)
from polyglot.llm.chat import (
    CHATCORE_ALL_TASKS,
    ChatCoreEvalResult,
    LLMChatEngine,
    build_default_chatcore_task,
    evaluate_chatcore,
    format_model_arch_summary,
)
from polyglot.llm.checkpoint import load_llm_checkpoint, save_llm_checkpoint
from polyglot.llm.config import PolyglotLLMConfig
from polyglot.llm.eval import evaluate_nll_and_bpb
from polyglot.llm.sft import (
    _DEFAULT_SFT_CACHE_DIR,
    BOSBestFitPadSFTStream,
    HubDataset,
    Task,
    TaskMixture,
    build_default_sft_mixture,
    build_sft_mixture_from_specs,
)
from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.llm.trainer import (
    _compute_group_frob_norm,
    _compute_group_frob_norm_tensor,
    lookup_device_bf16_peak_flops,
    resolve_llm_tokenizer,
)
from polyglot.model.causal import CausalTransformer
from polyglot.optim import HybridMuonAdamW
from polyglot.optim.muon import compute_muon_lr_scale

__all__ = [
    "LLMSFTDataConfig",
    "LLMSFTOptimConfig",
    "LLMSFTTrainingConfig",
    "LLMSFTConfig",
    "default_sft_sample_prompts",
    "resolve_sft_output_dir",
    "load_llm_sft_config",
    "carve_out_sft_carnot_monitor",
    "LLMSFTTrainer",
]


def default_sft_sample_prompts() -> list[dict[str, Any]]:
    """Four live diagnostic chat prompts (identity, math calculator, multi-turn, Danish) logged at evals."""
    return [
        {
            "id": "identity",
            "messages": [
                {
                    "role": "user",
                    "content": "Who are you, and are you ChatGPT or trained from scratch?",
                }
            ],
        },
        {
            "id": "math_calc",
            "messages": [
                {
                    "role": "user",
                    "content": "A train carries 16 cars with 48 passengers each, and 125 more board at Aarhus. How many passengers are on the train?",
                }
            ],
        },
        {
            "id": "spelling_tool",
            "messages": [
                {
                    "role": "user",
                    "content": "How many 'r' are in the word 'strawberry'?",
                }
            ],
        },
        {
            "id": "bilingual_multiturn",
            "messages": [
                {"role": "user", "content": "Hej Polyglot! Kan du tale dansk?"},
                {
                    "role": "assistant",
                    "content": "Ja! Jeg kan hjælpe på både dansk og engelsk.",
                },
                {
                    "role": "user",
                    "content": "Oversæt kort til engelsk: 'Vi tager toget til København i aften.'",
                },
            ],
        },
    ]


def resolve_sft_output_dir(
    base_checkpoint: str | Path,
    output_dir: str | None = None,
    *,
    preset_path: str | Path | None = None,
) -> Path:
    """Resolve explicit, templated (`{base_name}`), or auto-derived `checkpoints_llm/sft_<base>_<preset>` dir."""
    base_p = Path(base_checkpoint)
    parent_name = base_p.parent.name
    if parent_name and parent_name not in (".", "..", "checkpoints_llm", "checkpoints"):
        base_name = parent_name
    else:
        base_name = base_p.stem or "model"

    raw_preset_stem = Path(preset_path).stem if preset_path is not None else "default"
    clean_preset = (
        raw_preset_stem[4:]
        if raw_preset_stem.startswith("sft_") and len(raw_preset_stem) > 4
        else raw_preset_stem
    )

    if output_dir is None or not str(output_dir).strip():
        return Path("checkpoints_llm") / f"sft_{base_name}_{clean_preset}"

    out_str = str(output_dir).strip()
    if "{" in out_str and "}" in out_str:
        out_str = out_str.format(
            base_name=base_name,
            preset_stem=clean_preset,
            preset_file_stem=raw_preset_stem,
        )
    return Path(out_str)


def _conversation_fingerprint(conv: Mapping[str, Any]) -> str:
    """Canonical JSON fingerprint of `conv['messages']` for zero-leakage monitor exclusion."""
    return json.dumps(conv.get("messages", []), sort_keys=True, ensure_ascii=False)


class _IndexedTaskView(Task):
    """Lightweight index-subset `Task` view with optional content-level monitor exclusion guard."""

    def __init__(
        self,
        base_task: Task,
        indices: Sequence[int],
        *,
        forbidden_fingerprints: frozenset[str] = frozenset(),
    ) -> None:
        super().__init__(start=0, stop=None, step=1)
        self._base: Task = base_task
        self._indices: list[int] = [int(i) for i in indices]
        self._forbidden_fingerprints: frozenset[str] = forbidden_fingerprints

    @property
    def eval_type(self) -> str:
        return self._base.eval_type

    def num_examples(self) -> int:
        return len(self._indices)

    def get_example(self, index: int) -> dict[str, Any]:
        n = len(self._indices)
        if not (0 <= index < n):
            raise IndexError(f"Task view index {index} out of range for length {n}.")
        conv = self._base[self._indices[index]]
        if not self._forbidden_fingerprints:
            return conv
        if _conversation_fingerprint(conv) not in self._forbidden_fingerprints:
            return conv
        for offset in range(1, n):
            cand = self._base[self._indices[(index + offset) % n]]
            if _conversation_fingerprint(cand) not in self._forbidden_fingerprints:
                return cand
        raise RuntimeError(
            "All remaining training conversations collided with Carnot monitor fingerprints."
        )


def carve_out_sft_carnot_monitor(
    dataset: Task,
    num_monitor_convs: int,
    *,
    seed: int = 42,
) -> tuple[Task | None, Task, frozenset[str]]:
    """Deterministically split `dataset` into disjoint `(monitor_task, train_task, monitor_fingerprints)`.

    Guarantees zero Stroke-1 gradient leakage even when `TaskMixture` oversamples subtasks via
    `repeat > 1` (e.g. `Identity x 2`, `MMLU x 3`, `GSM8K x 4`) or contains duplicate messages.
    """
    total_n = len(dataset)
    if num_monitor_convs <= 0 or total_n < 2:
        return None, dataset, frozenset()

    target_k = min(int(num_monitor_convs), max(1, total_n // 2))
    is_raw_mixture = (
        isinstance(dataset, TaskMixture)
        and dataset.start == 0
        and dataset.stop is None
        and dataset.step == 1
    )

    scan_order = list(range(total_n))
    random.Random(int(seed) + 7919).shuffle(scan_order)

    mon_indices: list[int] = []
    mon_fingerprints: set[str] = set()
    mon_subtask_keys: set[tuple[int, int]] = set()

    for idx in scan_order:
        if len(mon_indices) >= target_k:
            break
        if is_raw_mixture:
            assert isinstance(dataset, TaskMixture)
            t_idx, loc_idx = dataset.index_map[idx]
            sub_key = (id(dataset.tasks[t_idx]), int(loc_idx))
            if sub_key in mon_subtask_keys:
                continue
        else:
            sub_key = None

        conv = dataset[idx]
        fp = _conversation_fingerprint(conv)
        if fp in mon_fingerprints:
            continue

        mon_indices.append(idx)
        mon_fingerprints.add(fp)
        if sub_key is not None:
            mon_subtask_keys.add(sub_key)

    if not mon_indices:
        return None, dataset, frozenset()

    mon_index_set = set(mon_indices)
    eager_fp_filter = total_n <= 10_000
    train_indices: list[int] = []
    for idx in range(total_n):
        if idx in mon_index_set:
            continue
        if is_raw_mixture:
            assert isinstance(dataset, TaskMixture)
            t_idx, loc_idx = dataset.index_map[idx]
            if (id(dataset.tasks[t_idx]), int(loc_idx)) in mon_subtask_keys:
                continue
        if eager_fp_filter and _conversation_fingerprint(dataset[idx]) in mon_fingerprints:
            continue
        train_indices.append(idx)

    if not train_indices:
        return None, dataset, frozenset()

    frozen_fps = frozenset(mon_fingerprints)
    monitor_task = _IndexedTaskView(dataset, mon_indices)
    train_task = _IndexedTaskView(
        dataset,
        train_indices,
        forbidden_fingerprints=frozen_fps,
    )
    return monitor_task, train_task, frozen_fps


@dataclass
class LLMSFTDataConfig:
    """Declarative SFT mixture tasks, sequence packing, and local cache settings."""

    sft_cache_dir: str | None = None
    seq_len: int | None = None  # None = inherit base checkpoint's data.seq_len (e.g. 1024)
    buffer_size: int = 100
    seed: int = 42
    train_tasks: list[dict[str, Any]] | None = None
    val_tasks: list[dict[str, Any]] | None = None

    # Fallback mixture counts used when declarative `train_tasks` / `val_tasks` are None:
    identity_filepath: str | None = None
    identity_count: int = 1000
    identity_epochs: int = 2
    mmlu_epochs: int = 3
    gsm8k_epochs: int = 4
    simple_spelling_size: int = 200_000
    spelling_bee_size: int = 80_000
    mmlu_val_stop: int = 5200
    gsm8k_val_stop: int = 420

    def __post_init__(self) -> None:
        if self.seq_len is not None and int(self.seq_len) < 8:
            raise ValueError(f"data.seq_len must be >= 8 or None, got {self.seq_len}")
        if self.buffer_size < 1:
            raise ValueError(f"data.buffer_size must be >= 1, got {self.buffer_size}")


@dataclass
class LLMSFTOptimConfig:
    """SFT `HybridMuonAdamW` scaling, physics overrides, and progress-driven WSD schedule."""

    warmstart_optimizer: bool = False
    init_lr_frac: float = 0.25
    muon_lr: float | None = None  # Explicit override; None => base * init_lr_frac (WSD) or base (seamless)
    adamw_lr: float | None = None  # Explicit override; None => base * init_lr_frac (WSD) or base (seamless)
    muon_weight_decay: float = 0.0
    adamw_weight_decay: float = 0.0
    muon_ortho: MuonOrthoType | None = None
    muon_ns_steps: int | None = None
    muon_pe_l0: str | None = None
    muon_normuon: bool | None = None
    muon_equipartition: bool | None = None  # None => inherit base checkpoint's muon_equipartition
    muon_subspace_torch: bool | None = None  # None => False (WSD) or inherit base checkpoint (seamless)
    muon_torch_beta: float | None = None
    muon_torch_trace_norm: bool | None = None
    muon_torch_alpha: float | None = None
    muon_torch_normalize_rms: bool | None = None
    muon_torch_carnot_coupled: bool | None = None
    warmup_ratio: float = 0.03
    warmdown_ratio: float = 0.50
    final_lr_frac: float = 0.0

    def __post_init__(self) -> None:
        if self.init_lr_frac <= 0.0:
            raise ValueError(f"optim.init_lr_frac must be > 0, got {self.init_lr_frac}")
        if not (0.0 <= self.warmup_ratio < 1.0):
            raise ValueError(f"optim.warmup_ratio must be in [0, 1), got {self.warmup_ratio}")
        if not (0.0 <= self.warmdown_ratio <= 1.0):
            raise ValueError(f"optim.warmdown_ratio must be in [0, 1], got {self.warmdown_ratio}")
        if self.warmup_ratio + self.warmdown_ratio > 1.0 + 1e-9:
            raise ValueError(
                f"warmup_ratio ({self.warmup_ratio}) + warmdown_ratio ({self.warmdown_ratio}) cannot exceed 1.0."
            )
        if not (0.0 <= self.final_lr_frac <= 1.0):
            raise ValueError(f"optim.final_lr_frac must be in [0, 1], got {self.final_lr_frac}")
        if self.muon_ortho is not None and self.muon_ortho not in (
            "newton_schulz",
            "polar_express",
        ):
            raise ValueError(f"Unsupported optim.muon_ortho: {self.muon_ortho!r}")
        if self.muon_ns_steps is not None and int(self.muon_ns_steps) < 1:
            raise ValueError(f"optim.muon_ns_steps must be >= 1, got {self.muon_ns_steps}")
        if self.muon_torch_beta is not None and not (0.0 < float(self.muon_torch_beta) < 1.0):
            raise ValueError(
                f"optim.muon_torch_beta must lie in (0, 1), got {self.muon_torch_beta}"
            )
        if self.muon_torch_alpha is not None and not (0.0 <= float(self.muon_torch_alpha) < 1.0):
            raise ValueError(
                f"optim.muon_torch_alpha must lie in [0, 1), got {self.muon_torch_alpha}"
            )


@dataclass
class LLMSFTTrainingConfig:
    """SFT execution loop, seamless substrate handoff, EMA crystal, validation, and `ChatCORE`."""

    seamless: bool = False
    carnot_monitor_convs: int = 256
    base_checkpoint: str | None = None
    output_dir: str | None = None
    archive_dir: str | None = "/run/media/th/Library/scratch/polyglot/checkpoints_llm"
    seed: int = 42
    device: str = "auto"
    precision: PrecisionType = "bf16"
    compile: bool = True
    deterministic: bool = True
    max_steps: int = -1  # -1 = 1 full epoch over train TaskMixture (`consumed >= len(train_dataset)`)
    device_batch_size: int = 8
    grad_accum_steps: int = 4
    max_grad_norm: float = 0.0
    ema_shadow_decay: float | None = None  # None => 0.995 (WSD) or inherit base checkpoint (seamless)
    ema_elastic_pull: float | None = None  # None => 0.0 (WSD) or inherit base checkpoint (seamless)
    log_every: int = 20
    eval_every: int = 200
    save_every: int = 400
    val_batches: int = 64
    chatcore_every: int = 400
    chatcore_tasks: str = ",".join(CHATCORE_ALL_TASKS)
    chatcore_max_cat: int = 500
    chatcore_max_gen: int = 32
    final_chatcore: bool = True
    final_chatcore_max_cat: int = -1
    final_chatcore_max_gen: int = 64
    sample_max_new_tokens: int = 160
    sample_prompts: list[dict[str, Any]] = field(default_factory=default_sft_sample_prompts)

    def __post_init__(self) -> None:
        if not isinstance(self.seamless, bool):
            raise ValueError(f"training.seamless must be a bool, got {self.seamless!r}")
        if (
            isinstance(self.carnot_monitor_convs, bool)
            or not isinstance(self.carnot_monitor_convs, int)
            or self.carnot_monitor_convs < 0
        ):
            raise ValueError(
                f"training.carnot_monitor_convs must be an int >= 0, got {self.carnot_monitor_convs!r}"
            )
        if self.precision not in ("bf16", "fp16", "fp32"):
            raise ValueError(f"Unsupported precision: {self.precision!r}")
        if self.device_batch_size < 1:
            raise ValueError(f"device_batch_size must be >= 1, got {self.device_batch_size}")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}")
        if self.ema_shadow_decay is not None and not (0.0 <= float(self.ema_shadow_decay) < 1.0):
            raise ValueError(
                f"ema_shadow_decay must be in [0, 1) or None, got {self.ema_shadow_decay}"
            )
        if self.seamless and self.ema_shadow_decay is not None and float(self.ema_shadow_decay) <= 0.0:
            raise ValueError(
                "training.seamless=True requires training.ema_shadow_decay > 0 for Neocortex EMA & Carnot thermal-gap control."
            )
        if self.ema_elastic_pull is not None and float(self.ema_elastic_pull) < 0.0:
            raise ValueError(
                f"ema_elastic_pull must be >= 0 or None, got {self.ema_elastic_pull}"
            )
        if self.val_batches < 1:
            raise ValueError(f"val_batches must be >= 1, got {self.val_batches}")


_DATA_FIELD_NAMES = frozenset(f.name for f in fields(LLMSFTDataConfig))
_OPTIM_FIELD_NAMES = frozenset(f.name for f in fields(LLMSFTOptimConfig))
_TRAINING_FIELD_NAMES = frozenset(f.name for f in fields(LLMSFTTrainingConfig))


@dataclass
class LLMSFTConfig:
    """Top-level typed SFT configuration supporting both nested (`data`/`optim`/`training`) and flat keys."""

    data: LLMSFTDataConfig = field(default_factory=LLMSFTDataConfig)
    optim: LLMSFTOptimConfig = field(default_factory=LLMSFTOptimConfig)
    training: LLMSFTTrainingConfig = field(default_factory=LLMSFTTrainingConfig)
    preset_path: str | None = field(default=None, repr=False)

    @property
    def base_checkpoint(self) -> str | None:
        return self.training.base_checkpoint

    @base_checkpoint.setter
    def base_checkpoint(self, value: str | None) -> None:
        self.training.base_checkpoint = value

    @property
    def output_dir(self) -> str | None:
        return self.training.output_dir

    @output_dir.setter
    def output_dir(self, value: str | None) -> None:
        self.training.output_dir = value

    def to_dict(self) -> dict[str, Any]:
        return {
            "data": asdict(self.data),
            "optim": asdict(self.optim),
            "training": asdict(self.training),
        }

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    def save_yaml(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_yaml(), encoding="utf-8")

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        preset_path: str | Path | None = None,
    ) -> LLMSFTConfig:
        data_dict: dict[str, Any] = dict(raw.get("data") or {})
        optim_dict: dict[str, Any] = dict(raw.get("optim") or {})
        training_dict: dict[str, Any] = dict(raw.get("training") or {})
        if isinstance(raw.get("sft"), Mapping):
            for k, v in raw["sft"].items():
                cls._route_flat_field(k, v, data_dict, optim_dict, training_dict)

        for key, val in raw.items():
            if key in ("data", "optim", "training", "sft"):
                continue
            cls._route_flat_field(key, val, data_dict, optim_dict, training_dict)

        return cls(
            data=LLMSFTDataConfig(**data_dict),
            optim=LLMSFTOptimConfig(**optim_dict),
            training=LLMSFTTrainingConfig(**training_dict),
            preset_path=str(preset_path) if preset_path is not None else None,
        )

    @staticmethod
    def _route_flat_field(
        key: str,
        val: Any,
        data_dict: dict[str, Any],
        optim_dict: dict[str, Any],
        training_dict: dict[str, Any],
    ) -> None:
        if key == "seed":
            data_dict.setdefault("seed", val)
            training_dict["seed"] = val
            return
        if key in _TRAINING_FIELD_NAMES:
            training_dict[key] = val
        elif key in _OPTIM_FIELD_NAMES:
            optim_dict[key] = val
        elif key in _DATA_FIELD_NAMES:
            data_dict[key] = val
        else:
            raise KeyError(f"Unknown SFT config field: {key!r}")

    @classmethod
    def from_yaml(cls, path: str | Path) -> LLMSFTConfig:
        yaml_path = Path(path)
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected mapping at root of {yaml_path}, got {type(raw).__name__}.")
        return cls.from_dict(raw, preset_path=yaml_path)

    def apply_overrides(self, overrides: Sequence[str]) -> LLMSFTConfig:
        if not overrides:
            return self
        payload = self.to_dict()
        for item in overrides:
            if "=" not in item:
                raise ValueError(
                    f"Invalid override {item!r}: expected 'section.key=value' or 'key=value'."
                )
            key_path, raw_val = item.split("=", 1)
            parsed_val = _parse_override_value(raw_val)
            parts = key_path.strip().split(".")
            if len(parts) == 1:
                self._route_flat_field(
                    parts[0],
                    parsed_val,
                    payload["data"],
                    payload["optim"],
                    payload["training"],
                )
            elif len(parts) == 2:
                sec, fname = parts
                if sec == "sft":
                    self._route_flat_field(
                        fname,
                        parsed_val,
                        payload["data"],
                        payload["optim"],
                        payload["training"],
                    )
                elif sec in payload:
                    valid = (
                        _DATA_FIELD_NAMES
                        if sec == "data"
                        else (_OPTIM_FIELD_NAMES if sec == "optim" else _TRAINING_FIELD_NAMES)
                    )
                    if fname not in valid:
                        raise KeyError(
                            f"Unknown field {fname!r} in section {sec!r} "
                            f"(valid: {', '.join(sorted(valid))})."
                        )
                    payload[sec][fname] = parsed_val
                else:
                    raise KeyError(
                        f"Unknown SFT config section {sec!r} (valid: data, optim, training)."
                    )
            else:
                raise ValueError(
                    f"Invalid override path {key_path!r}: expected 'section.field' or 'field'."
                )
        return LLMSFTConfig.from_dict(payload, preset_path=self.preset_path)


def load_llm_sft_config(
    config_path: str | Path | None = None,
    overrides: Sequence[str] | None = None,
) -> LLMSFTConfig:
    """Load an `LLMSFTConfig` from YAML (or defaults) and apply CLI `--set` overrides."""
    cfg = LLMSFTConfig.from_yaml(config_path) if config_path is not None else LLMSFTConfig()
    if overrides:
        cfg = cfg.apply_overrides(overrides)
    return cfg


class LLMSFTTrainer:
    """Supervised Fine-Tuning trainer for `CausalTransformer` checkpoints (`WSD` & `Seamless`)."""

    def __init__(
        self,
        cfg: LLMSFTConfig,
        *,
        overwrite: bool = False,
        tokenizer: LLMTokenizer | None = None,
        train_dataset: Task | None = None,
        val_dataset: Task | None = None,
        dataset_overrides: Mapping[str, HubDataset] | None = None,
        words_override: Sequence[str] | None = None,
        chatcore_task_overrides: Mapping[str, Task] | None = None,
        console: Console | None = None,
    ) -> None:
        self.cfg = cfg
        self.console = console or Console()
        self.chatcore_task_overrides = chatcore_task_overrides
        self._cached_chatcore_tasks: dict[str, Task] = (
            dict(chatcore_task_overrides) if chatcore_task_overrides is not None else {}
        )
        self.seamless: bool = bool(self.cfg.training.seamless)

        if not self.cfg.training.base_checkpoint:
            raise ValueError(
                "SFT requires a pretrained base checkpoint: pass `--base / -b <path/to/best.pt>` "
                "or set `training.base_checkpoint` in YAML."
            )
        self.base_checkpoint_path = Path(self.cfg.training.base_checkpoint)
        if not self.base_checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Base pretrained checkpoint not found: {self.base_checkpoint_path}"
            )

        self.output_dir = resolve_sft_output_dir(
            self.base_checkpoint_path,
            self.cfg.training.output_dir,
            preset_path=self.cfg.preset_path,
        )
        self.cfg.training.output_dir = str(self.output_dir)

        # 1. Accidental overwrite protection
        existing_files = [
            name
            for name in ("latest.pt", "best.pt", "metrics.jsonl")
            if (self.output_dir / name).exists()
            and (
                name != "metrics.jsonl"
                or (self.output_dir / name).stat().st_size > 0
            )
        ]
        if existing_files and not overwrite:
            raise FileExistsError(
                f"SFT output directory '{self.output_dir}' already exists "
                f"({', '.join(existing_files)}). Pass `--output-dir` for a new run or `--overwrite`."
            )
        if existing_files and overwrite:
            for stale_name in (
                "latest.pt",
                "best.pt",
                "metrics.jsonl",
                "config.yaml",
                "sft_config.yaml",
            ):
                (self.output_dir / stale_name).unlink(missing_ok=True)

        seed_everything(self.cfg.training.seed)
        self.device = resolve_device(self.cfg.training.device)
        configure_cuda_performance(
            self.device,
            deterministic=bool(self.cfg.training.deterministic),
        )
        self.precision: PrecisionType = (
            "fp32" if self.device.type == "cpu" else self.cfg.training.precision
        )
        self.peak_device_flops = lookup_device_bf16_peak_flops(self.device)

        # 2. Load pretrained base checkpoint (`include_optimizer=True` in seamless mode so
        #    `live_model_state_dict`, `ema_shadow_fp32`, `optimizer_state_dict`, and `trainer_state` load!)
        want_opt = bool(self.seamless or self.cfg.optim.warmstart_optimizer)
        loaded_model, base_llm_cfg, base_meta = load_llm_checkpoint(
            self.base_checkpoint_path,
            device=self.device,
            include_optimizer=want_opt,
        )
        self.base_llm_cfg: PolyglotLLMConfig = base_llm_cfg
        self.base_step = int(base_meta.get("step", 0))
        self.tokenizer = (
            tokenizer
            if tokenizer is not None
            else resolve_llm_tokenizer(base_llm_cfg, base_meta)
        )
        self.token_bytes = self.tokenizer.compute_token_bytes(self.device)

        # Snapshot smooth `model_state_dict` (`W_EMA`) in exact `[p for p in parameters() if p.requires_grad]`
        # order BEFORE overwriting `loaded_model` with `live_model_state_dict` (`W_live`).
        ema_from_smooth_model: list[torch.Tensor] = []
        if self.seamless:
            ema_from_smooth_model = [
                p.detach().to(device=self.device, dtype=torch.float32).clone()
                for p in loaded_model.parameters()
                if p.requires_grad
            ]

        self.restored_live_weights = False
        if self.seamless:
            raw_live_sd = base_meta.get("live_model_state_dict")
            if isinstance(raw_live_sd, dict) and raw_live_sd:
                loaded_model.load_state_dict(clean_state_dict(raw_live_sd), strict=True)
                self.restored_live_weights = True

        # 3. Build self-describing PolyglotLLMConfig for saved SFT checkpoints
        self.llm_cfg = PolyglotLLMConfig.from_dict(base_llm_cfg.to_dict())
        eff_seq_len = (
            int(self.cfg.data.seq_len)
            if self.cfg.data.seq_len is not None
            else int(self.llm_cfg.data.seq_len)
        )
        if eff_seq_len > self.llm_cfg.model.max_seq_len:
            raise ValueError(
                f"SFT seq_len ({eff_seq_len}) exceeds base model max_seq_len "
                f"({self.llm_cfg.model.max_seq_len})."
            )
        self.seq_len = eff_seq_len
        self.llm_cfg.data.seq_len = eff_seq_len

        eff_cache_dir = (
            self.cfg.data.sft_cache_dir
            or self.llm_cfg.data.sft_cache_dir
            or _DEFAULT_SFT_CACHE_DIR
        )
        self.sft_cache_dir = Path(eff_cache_dir)
        self.llm_cfg.data.sft_cache_dir = str(self.sft_cache_dir)

        if self.seamless:
            eff_muon_lr = (
                float(self.cfg.optim.muon_lr)
                if self.cfg.optim.muon_lr is not None
                else float(base_llm_cfg.optim.muon_lr)
            )
            eff_adamw_lr = (
                float(self.cfg.optim.adamw_lr)
                if self.cfg.optim.adamw_lr is not None
                else float(base_llm_cfg.optim.adamw_lr)
            )
        else:
            eff_muon_lr = (
                float(self.cfg.optim.muon_lr)
                if self.cfg.optim.muon_lr is not None
                else float(base_llm_cfg.optim.muon_lr) * float(self.cfg.optim.init_lr_frac)
            )
            eff_adamw_lr = (
                float(self.cfg.optim.adamw_lr)
                if self.cfg.optim.adamw_lr is not None
                else float(base_llm_cfg.optim.adamw_lr) * float(self.cfg.optim.init_lr_frac)
            )

        self.llm_cfg.optim.muon_lr = eff_muon_lr
        self.llm_cfg.optim.adamw_lr = eff_adamw_lr
        self.llm_cfg.optim.muon_weight_decay = float(self.cfg.optim.muon_weight_decay)
        self.llm_cfg.optim.adamw_weight_decay = float(self.cfg.optim.adamw_weight_decay)

        # Apply optional optimizer physics overrides; when None in seamless mode, inherit `base_llm_cfg.optim`!
        for opt_attr in (
            "muon_ortho",
            "muon_ns_steps",
            "muon_pe_l0",
            "muon_normuon",
            "muon_equipartition",
            "muon_torch_beta",
            "muon_torch_trace_norm",
            "muon_torch_alpha",
            "muon_torch_normalize_rms",
            "muon_torch_carnot_coupled",
        ):
            ov_val = getattr(self.cfg.optim, opt_attr)
            if ov_val is not None:
                setattr(self.llm_cfg.optim, opt_attr, ov_val)

        if self.cfg.optim.muon_subspace_torch is not None:
            self.llm_cfg.optim.muon_subspace_torch = bool(self.cfg.optim.muon_subspace_torch)
        elif not self.seamless:
            self.llm_cfg.optim.muon_subspace_torch = False

        if self.seamless:
            base_ema_decay = float(base_llm_cfg.training.ema_shadow_decay)
            self.ema_shadow_decay: float = (
                float(self.cfg.training.ema_shadow_decay)
                if self.cfg.training.ema_shadow_decay is not None
                else (base_ema_decay if base_ema_decay > 0.0 else 0.995)
            )
            self.ema_elastic_pull: float = (
                float(self.cfg.training.ema_elastic_pull)
                if self.cfg.training.ema_elastic_pull is not None
                else float(base_llm_cfg.training.ema_elastic_pull)
            )
        else:
            self.ema_shadow_decay = (
                float(self.cfg.training.ema_shadow_decay)
                if self.cfg.training.ema_shadow_decay is not None
                else 0.995
            )
            self.ema_elastic_pull = (
                float(self.cfg.training.ema_elastic_pull)
                if self.cfg.training.ema_elastic_pull is not None
                else 0.0
            )

        self.cfg.training.ema_shadow_decay = self.ema_shadow_decay
        self.cfg.training.ema_elastic_pull = self.ema_elastic_pull

        self.llm_cfg.training.output_dir = str(self.output_dir)
        self.llm_cfg.training.archive_dir = self.cfg.training.archive_dir
        self.llm_cfg.training.device = self.cfg.training.device
        self.llm_cfg.training.precision = self.cfg.training.precision
        self.llm_cfg.training.compile = self.cfg.training.compile
        self.llm_cfg.training.deterministic = self.cfg.training.deterministic
        self.llm_cfg.training.device_batch_size = self.cfg.training.device_batch_size
        self.llm_cfg.training.grad_accum_steps = self.cfg.training.grad_accum_steps
        self.llm_cfg.training.max_grad_norm = self.cfg.training.max_grad_norm
        self.llm_cfg.training.ema_shadow_decay = self.ema_shadow_decay
        self.llm_cfg.training.ema_elastic_pull = self.ema_elastic_pull
        if self.seamless and self.ema_shadow_decay > 0.0:
            self.llm_cfg.training.carnot_control = True

        self.raw_model: CausalTransformer = loaded_model
        self.raw_model.train()

        # 4. Optimizer & state warm-start (`EquiMuon` momentum, `NorMuon` variance, `torch_drift_buf`)
        self.use_compile = bool(
            self.cfg.training.compile and self.device.type == "cuda"
        )
        self.optimizer = HybridMuonAdamW(
            self.raw_model,
            self.llm_cfg.optim,
            compile_muon=self.use_compile,
        )
        self.warmstarted_optimizer = False
        if want_opt and isinstance(base_meta.get("optimizer_state_dict"), dict):
            self.optimizer.load_state_dict(base_meta["optimizer_state_dict"])
            self.warmstarted_optimizer = True

        self.grad_scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(self.device.type == "cuda" and self.precision == "fp16"),
        )

        # 5. Law-12 Homeostatic Sphere-Cap WD & Horizon-Free Continuous Carnot Initialization
        raw_ts = base_meta.get("trainer_state")
        ts: dict[str, Any] = dict(raw_ts) if isinstance(raw_ts, dict) else {}
        raw_metrics = base_meta.get("metrics")
        base_metrics: dict[str, Any] = (
            dict(raw_metrics) if isinstance(raw_metrics, dict) else {}
        )

        self.muon_shape_u0s: list[float] = [
            compute_muon_lr_scale(p.shape, self.llm_cfg.optim.muon_lr_scale)
            * math.sqrt(min(int(p.shape[0]), int(p.shape[1])))
            for p in self.optimizer.routing.muon_params
        ]
        self.init_muon_frob: float = _compute_group_frob_norm(
            self.optimizer.routing.muon_params
        )
        self.init_adamw_frob: float = _compute_group_frob_norm(
            self.optimizer.routing.adamw_decay_params
        )
        self.homeo_muon_cap: float = 0.0
        self.homeo_adamw_cap: float = 0.0
        self._homeo_wd_gain: float = float(base_llm_cfg.training.homeostatic_wd_gain)
        self._homeo_per_matrix: bool = bool(base_llm_cfg.training.homeostatic_per_matrix)
        self._homeo_muon_param_caps: list[float] | None = None
        self._homeo_muon_caps_t: torch.Tensor | None = None
        self._homeo_muon_wd_vec_t: torch.Tensor | None = None
        self._homeo_muon_wd_eff: float = 0.0
        self._homeo_adamw_wd_eff: float = 0.0
        self._last_muon_frob: float = self.init_muon_frob
        self._last_adamw_frob: float = self.init_adamw_frob
        self._last_muon_frob_t: torch.Tensor = torch.tensor(
            self.init_muon_frob, device=self.device, dtype=torch.float32
        )
        self._last_adamw_frob_t: torch.Tensor = torch.tensor(
            self.init_adamw_frob, device=self.device, dtype=torch.float32
        )
        self._homeo_muon_wd_t: torch.Tensor = torch.zeros(
            (), device=self.device, dtype=torch.float64
        )
        self._homeo_adamw_wd_t: torch.Tensor = torch.zeros(
            (), device=self.device, dtype=torch.float64
        )
        self._homeo_scalars_dirty: bool = False

        self._carnot_c: float = 0.0
        self._carnot_muon_mult: float = 1.0
        self._carnot_adamw_mult: float = 1.0
        self._carnot_mon_history: list[tuple[int, float]] = []

        if self.seamless:
            # Restore exact pretraining Law-12 caps without double-inflating against post-pretrain ||W_60k||_F!
            if ts.get("homeo_muon_cap") is not None:
                self.homeo_muon_cap = max(0.0, float(ts["homeo_muon_cap"]))
            elif float(base_llm_cfg.training.homeostatic_muon_norm) > 0.0:
                self.homeo_muon_cap = float(base_llm_cfg.training.homeostatic_muon_norm)
            elif float(base_llm_cfg.training.homeostatic_muon_norm) < 0.0:
                ref_m = ts.get("init_muon_frob", ts.get("init_muon_norm"))
                base_m_frob = float(ref_m) if ref_m is not None else self.init_muon_frob
                self.homeo_muon_cap = round(
                    abs(float(base_llm_cfg.training.homeostatic_muon_norm)) * base_m_frob,
                    6,
                )

            if ts.get("homeo_adamw_cap") is not None:
                self.homeo_adamw_cap = max(0.0, float(ts["homeo_adamw_cap"]))
            elif float(base_llm_cfg.training.homeostatic_adamw_norm) > 0.0:
                self.homeo_adamw_cap = float(base_llm_cfg.training.homeostatic_adamw_norm)
            elif float(base_llm_cfg.training.homeostatic_adamw_norm) < 0.0:
                ref_a = ts.get("init_adamw_frob", ts.get("init_adamw_norm"))
                base_a_frob = float(ref_a) if ref_a is not None else self.init_adamw_frob
                self.homeo_adamw_cap = round(
                    abs(float(base_llm_cfg.training.homeostatic_adamw_norm)) * base_a_frob,
                    6,
                )

            self.llm_cfg.training.homeostatic_muon_norm = self.homeo_muon_cap
            self.llm_cfg.training.homeostatic_adamw_norm = self.homeo_adamw_cap

            if self._homeo_per_matrix and self.optimizer.routing.muon_params:
                saved_caps = ts.get("homeo_muon_param_caps")
                if (
                    isinstance(saved_caps, list)
                    and len(saved_caps) == len(self.muon_shape_u0s)
                ):
                    param_caps = [max(1e-6, float(x)) for x in saved_caps]
                else:
                    u0_tot = math.sqrt(sum(u * u for u in self.muon_shape_u0s))
                    scale_u = (
                        self.homeo_muon_cap / max(1e-12, u0_tot)
                        if self.homeo_muon_cap > 0.0
                        else 0.0
                    )
                    param_caps = [
                        max(1e-6, scale_u * u0) if scale_u > 0.0 else 0.0
                        for u0 in self.muon_shape_u0s
                    ]
                self._homeo_muon_param_caps = param_caps
                self._homeo_muon_caps_t = torch.tensor(
                    param_caps, device=self.device, dtype=torch.float64
                )
                self._homeo_muon_wd_vec_t = torch.zeros(
                    len(param_caps), device=self.device, dtype=torch.float64
                )

            self._refresh_homeostatic_norms(sync=True)
            saved_m_wd = ts.get(
                "homeo_muon_wd_eff",
                ts.get("homeo_muon_wd", base_metrics.get("homeo_muon_wd")),
            )
            saved_a_wd = ts.get(
                "homeo_adamw_wd_eff",
                ts.get("homeo_adamw_wd", base_metrics.get("homeo_adamw_wd")),
            )
            if saved_m_wd is not None:
                self._homeo_muon_wd_eff = float(saved_m_wd)
            if saved_a_wd is not None:
                self._homeo_adamw_wd_eff = float(saved_a_wd)
            if ts.get("last_muon_frob") is not None:
                self._last_muon_frob = float(ts["last_muon_frob"])
            if ts.get("last_adamw_frob") is not None:
                self._last_adamw_frob = float(ts["last_adamw_frob"])
            self._set_homeostatic_tensors_from_scalars()

            # Restore Carnot lever `c` and apply step-1 handoff LR multipliers (`0` warmup, `0` WSD warmdown!)
            knee = max(1e-6, float(base_llm_cfg.training.carnot_muon_knee_mult))
            c_max = 1.0 / knee
            raw_c = (
                ts.get("carnot_c")
                if ts.get("carnot_c") is not None
                else (
                    ts.get("carnot_state_c")
                    if ts.get("carnot_state_c") is not None
                    else (
                        base_metrics.get("carnot_c")
                        if base_metrics.get("carnot_c") is not None
                        else base_metrics.get("carnot_state_c")
                    )
                )
            )
            init_c = float(raw_c) if raw_c is not None else 0.02
            self._carnot_c = min(c_max, max(1e-4, init_c))
            self._carnot_muon_mult, self._carnot_adamw_mult = self._carnot_multipliers(
                self._carnot_c
            )
            self.optimizer.set_lr_multipliers(
                muon_mult=self._carnot_muon_mult,
                adamw_mult=self._carnot_adamw_mult,
            )
            self.optimizer.set_torch_carnot_c(self._carnot_c)

        # 6. FP32 Neocortex EMA Moving-Belay shadow buffers
        self._ema_live_params: list[torch.Tensor] = []
        self._ema_shadow_fp32: list[torch.Tensor] = []
        self._ema_muon_live: list[torch.Tensor] = []
        self._ema_muon_shadow: list[torch.Tensor] = []
        self._ema_adamw_live: list[torch.Tensor] = []
        self._ema_adamw_shadow: list[torch.Tensor] = []
        self._shadow_live_backup: list[torch.Tensor] | None = None
        self._last_ema_beta_eff: float = (
            float(ts["last_ema_beta_eff"])
            if (self.seamless and ts.get("last_ema_beta_eff") is not None)
            else 0.0
        )
        resume_ema_shadow = (
            base_meta.get("ema_shadow_fp32")
            if (self.seamless and isinstance(base_meta.get("ema_shadow_fp32"), list))
            else None
        )
        if self.ema_shadow_decay > 0.0:
            muon_ids = {id(p) for p in self.optimizer.routing.muon_params}
            trainable_live = [p for p in self.raw_model.parameters() if p.requires_grad]
            valid_saved_ema = (
                resume_ema_shadow is not None
                and len(resume_ema_shadow) == len(trainable_live)
                and all(
                    isinstance(t, torch.Tensor) and t.shape == p.shape
                    for t, p in zip(resume_ema_shadow, trainable_live, strict=True)
                )
            )
            for ema_idx, p in enumerate(trainable_live):
                self._ema_live_params.append(p)
                if self.seamless and valid_saved_ema:
                    assert resume_ema_shadow is not None
                    shad_t = (
                        resume_ema_shadow[ema_idx]
                        .detach()
                        .to(device=self.device, dtype=torch.float32)
                        .clone()
                    )
                elif self.seamless and ema_idx < len(ema_from_smooth_model):
                    shad_t = ema_from_smooth_model[ema_idx]
                else:
                    shad_t = p.detach().float().clone()
                self._ema_shadow_fp32.append(shad_t)
                if id(p) in muon_ids:
                    self._ema_muon_live.append(p)
                    self._ema_muon_shadow.append(shad_t)
                else:
                    self._ema_adamw_live.append(p)
                    self._ema_adamw_shadow.append(shad_t)
        del ema_from_smooth_model

        self._ema_all_live_fp32: bool = all(
            p.dtype == torch.float32 for p in self._ema_live_params
        )
        self._ema_muon_all_fp32: bool = all(
            p.dtype == torch.float32 for p in self._ema_muon_live
        )
        self._ema_adamw_all_fp32: bool = all(
            p.dtype == torch.float32 for p in self._ema_adamw_live
        )

        # 7. Build SFT TaskMixtures, optional gradient-excluded Carnot monitor carveout, and streams
        raw_train_dataset, self.val_dataset = self._build_datasets(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            dataset_overrides=dataset_overrides,
            words_override=words_override,
        )
        self.raw_train_dataset_size: int = len(raw_train_dataset)
        self.carnot_mon_dataset: Task | None = None
        self.carnot_mon_fingerprints: frozenset[str] = frozenset()
        self.carnot_mon_batches: list[tuple[torch.Tensor, torch.Tensor]] = []

        if self.seamless and self.cfg.training.carnot_monitor_convs > 0:
            (
                self.carnot_mon_dataset,
                self.train_dataset,
                self.carnot_mon_fingerprints,
            ) = carve_out_sft_carnot_monitor(
                raw_train_dataset,
                self.cfg.training.carnot_monitor_convs,
                seed=self.cfg.data.seed,
            )
            if self.carnot_mon_dataset is not None and len(self.carnot_mon_dataset) > 0:
                mon_count = len(self.carnot_mon_dataset)
                max_mon_batches = max(
                    1,
                    math.ceil(mon_count / max(1, self.cfg.training.device_batch_size)),
                )
                mon_packer = BOSBestFitPadSFTStream(
                    self.carnot_mon_dataset,
                    self.tokenizer,
                    batch_size=self.cfg.training.device_batch_size,
                    seq_len=self.seq_len,
                    device="cpu",
                    buffer_size=min(self.cfg.data.buffer_size, mon_count),
                )
                while (
                    mon_packer.consumed < mon_count
                    and len(self.carnot_mon_batches) < max_mon_batches
                ):
                    mx, my, _ = next(mon_packer)
                    if int((my != -1).sum().item()) > 0:
                        self.carnot_mon_batches.append((mx, my))
        else:
            self.train_dataset = raw_train_dataset

        val_packer = BOSBestFitPadSFTStream(
            self.val_dataset,
            self.tokenizer,
            batch_size=self.cfg.training.device_batch_size,
            seq_len=self.seq_len,
            device="cpu",
            buffer_size=self.cfg.data.buffer_size,
        )
        self.val_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for _ in range(self.cfg.training.val_batches):
            vx, vy, _ = next(val_packer)
            self.val_batches.append((vx, vy))

        self.train_stream = BOSBestFitPadSFTStream(
            self.train_dataset,
            self.tokenizer,
            batch_size=self.cfg.training.device_batch_size,
            seq_len=self.seq_len,
            device=self.device,
            buffer_size=self.cfg.data.buffer_size,
        )

        # 8. Optional static [B, T] compilation on CUDA
        self.model: nn.Module = self.raw_model
        if self.use_compile:
            torch._dynamo.config.cache_size_limit = max(
                64, torch._dynamo.config.cache_size_limit
            )
            self.model = torch.compile(self.raw_model, dynamic=False)  # type: ignore[assignment]

        # 9. Output directory, configs, provenance & background archiver
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for stale_tmp in self.output_dir.glob("*.tmp.pt"):
            stale_tmp.unlink(missing_ok=True)
        self.llm_cfg.save_yaml(self.output_dir / "config.yaml")
        self.cfg.save_yaml(self.output_dir / "sft_config.yaml")
        self.metrics_log_path = self.output_dir / "metrics.jsonl"
        self._git_prov = get_git_provenance()

        self.flops_per_token = float(self.raw_model.estimate_flops_per_token(self.seq_len))
        self.best_val_loss = float("inf")
        self.best_val_bpb = float("inf")
        self.best_chatcore = float("-inf")
        self.supervised_tokens_seen = 0
        self.packed_tokens_seen = 0

        self.archive_run_dir: Path | None = self._resolve_archive_run_dir()
        self._prev_latest_step: int | None = None
        self._archive_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="llm-sft-archiver")
            if self.archive_run_dir is not None
            else None
        )

        self._print_banner()

    def _build_datasets(
        self,
        *,
        train_dataset: Task | None,
        val_dataset: Task | None,
        dataset_overrides: Mapping[str, HubDataset] | None,
        words_override: Sequence[str] | None,
    ) -> tuple[Task, Task]:
        if train_dataset is not None and val_dataset is not None:
            return train_dataset, val_dataset

        dcfg = self.cfg.data
        has_decl_train = dcfg.train_tasks is not None
        has_decl_val = dcfg.val_tasks is not None

        default_pair: tuple[TaskMixture, TaskMixture] | None = None
        if (train_dataset is None and not has_decl_train) or (
            val_dataset is None and not has_decl_val
        ):
            default_pair = build_default_sft_mixture(
                cache_dir=self.sft_cache_dir,
                identity_filepath=dcfg.identity_filepath,
                identity_count=dcfg.identity_count,
                identity_epochs=dcfg.identity_epochs,
                mmlu_epochs=dcfg.mmlu_epochs,
                gsm8k_epochs=dcfg.gsm8k_epochs,
                simple_spelling_size=dcfg.simple_spelling_size,
                spelling_bee_size=dcfg.spelling_bee_size,
                mmlu_val_stop=dcfg.mmlu_val_stop,
                gsm8k_val_stop=dcfg.gsm8k_val_stop,
                seed=dcfg.seed,
                dataset_overrides=dataset_overrides,
                words_override=words_override,
            )

        resolved_train: Task
        if train_dataset is not None:
            resolved_train = train_dataset
        elif dcfg.train_tasks is not None:
            resolved_train = build_sft_mixture_from_specs(
                dcfg.train_tasks,
                cache_dir=self.sft_cache_dir,
                seed=dcfg.seed,
                dataset_overrides=dataset_overrides,
                words_override=words_override,
            )
        else:
            assert default_pair is not None
            resolved_train = default_pair[0]

        resolved_val: Task
        if val_dataset is not None:
            resolved_val = val_dataset
        elif dcfg.val_tasks is not None:
            resolved_val = build_sft_mixture_from_specs(
                dcfg.val_tasks,
                cache_dir=self.sft_cache_dir,
                seed=dcfg.seed,
                dataset_overrides=dataset_overrides,
                words_override=words_override,
            )
        else:
            assert default_pair is not None
            resolved_val = default_pair[1]

        return resolved_train, resolved_val

    def _resolve_archive_run_dir(self) -> Path | None:
        raw_arch = self.cfg.training.archive_dir
        if not raw_arch:
            return None
        arch_base = Path(raw_arch)
        if len(arch_base.parts) >= 5 and arch_base.parts[:3] == ("/", "run", "media"):
            mount_root = Path(*arch_base.parts[:5])
            if not mount_root.exists():
                return None
        try:
            target_dir = arch_base / self.output_dir.name
            target_dir.mkdir(parents=True, exist_ok=True)
            return target_dir
        except OSError:
            return None

    def _stage_previous_latest_for_archive(self, latest_path: Path | None = None) -> None:
        if (
            self.archive_run_dir is None
            or self._archive_pool is None
            or self._prev_latest_step is None
        ):
            return
        target_latest = latest_path or (self.output_dir / "latest.pt")
        if not target_latest.exists():
            return
        retired_step = self._prev_latest_step
        dest_path = self.archive_run_dir / f"step_{retired_step:06d}.pt"
        if dest_path.exists():
            return
        staging = self.output_dir / f".retiring_step_{retired_step:06d}.pt"
        staging.unlink(missing_ok=True)
        try:
            os.link(target_latest, staging)
        except OSError:
            try:
                shutil.copy2(target_latest, staging)
            except OSError:
                return

        def _move_worker(src_p: Path, dst_p: Path) -> None:
            tmp_dst = dst_p.with_suffix(".tmp.pt")
            try:
                shutil.move(str(src_p), str(tmp_dst))
                tmp_dst.replace(dst_p)
            finally:
                src_p.unlink(missing_ok=True)
                tmp_dst.unlink(missing_ok=True)

        self._archive_pool.submit(_move_worker, staging, dest_path)

    def _print_banner(self) -> None:
        mcfg = self.llm_cfg.model
        ocfg = self.llm_cfg.optim
        tcfg = self.cfg.training
        total_params = self.raw_model.count_parameters()
        arch_str = format_model_arch_summary(mcfg, total_params=total_params)
        packed_tok_per_step = (
            tcfg.device_batch_size * self.seq_len * tcfg.grad_accum_steps
        )
        horizon_str = (
            f"{tcfg.max_steps:,} steps"
            if tcfg.max_steps > 0
            else f"1 full epoch ({len(self.train_dataset):,} packed conversations)"
        )
        title = (
            "Polyglot LLM Seamless Horizon-Free Continuous SFT"
            if self.seamless
            else "Polyglot LLM Supervised Fine-Tuning (SFT)"
        )
        tbl = Table(
            title=title,
            show_header=False,
            border_style="cyan",
        )
        live_tag = ", W_live+W_EMA restored" if self.restored_live_weights else ""
        tbl.add_row(
            "Base Checkpoint",
            f"{self.base_checkpoint_path} (pretrain step={self.base_step:,}{live_tag})",
        )
        tbl.add_row("Output Directory", str(self.output_dir))
        tbl.add_row(
            "Device & Precision",
            f"{self.device} | {self.precision} | compile={self.use_compile}",
        )
        tbl.add_row("Architecture", arch_str)

        if self.seamless:
            lrs = self.optimizer.current_lrs()
            tbl.add_row(
                "Optimizer (`HybridMuonAdamW`)",
                f"handoff lr_muon={lrs.get('muon', 0.0):.4e}, lr_adamw={lrs.get('adamw', 0.0):.4e} "
                f"(base={ocfg.muon_lr:g}/{ocfg.adamw_lr:g}, equipartition={ocfg.muon_equipartition}, "
                f"subspace_torch={ocfg.muon_subspace_torch}, warmstart={self.warmstarted_optimizer})",
            )
            b_tcfg = self.base_llm_cfg.training
            tbl.add_row(
                "Belay & Carnot Control",
                f"0-WSD Seamless | Carnot c0={self._carnot_c:.5f} "
                f"(gap=[{b_tcfg.carnot_gap_min:g}..{b_tcfg.carnot_gap_max:g}], "
                f"p={b_tcfg.carnot_muon_phase2_power:g}/{b_tcfg.carnot_adamw_phase2_power:g}) | "
                f"EMA decay={self.ema_shadow_decay:g} (eff_step0={self.base_step:,}), pull={self.ema_elastic_pull:g}",
            )
            homeo_parts: list[str] = []
            if self.homeo_muon_cap > 0.0:
                homeo_parts.append(
                    f"W <= {self.homeo_muon_cap:.3f} (||W||_F={self._last_muon_frob:.3f}, wd={self._homeo_muon_wd_eff:.5f})"
                )
            if self.homeo_adamw_cap > 0.0:
                homeo_parts.append(
                    f"E <= {self.homeo_adamw_cap:.3f} (||E||_F={self._last_adamw_frob:.3f}, wd={self._homeo_adamw_wd_eff:.5f})"
                )
            homeo_desc = (
                f"{', '.join(homeo_parts)} | gain={self._homeo_wd_gain:g}"
                if homeo_parts
                else "disabled"
            )
            tbl.add_row("Law-12 Homeostatic Caps", homeo_desc)
            mon_convs = len(self.carnot_mon_dataset) if self.carnot_mon_dataset is not None else 0
            carve_str = (
                f" | carnot_mon={mon_convs:,} carved-out convs ({len(self.carnot_mon_batches)} fixed batches)"
                if mon_convs > 0
                else ""
            )
            tbl.add_row(
                "Mixture & Packing",
                f"train={len(self.train_dataset):,} convs{carve_str} | val={len(self.val_dataset):,} convs "
                f"({len(self.val_batches)} fixed eval batches) | "
                f"{tcfg.device_batch_size}x{self.seq_len}x{tcfg.grad_accum_steps} = {packed_tok_per_step:,} packed tok/step | {horizon_str}",
            )
        else:
            tbl.add_row(
                "Optimizer (`HybridMuonAdamW`)",
                f"muon_lr={ocfg.muon_lr:.6g}, adamw_lr={ocfg.adamw_lr:.6g} "
                f"(frac={self.cfg.optim.init_lr_frac:g}, equipartition={ocfg.muon_equipartition}, "
                f"subspace_torch={ocfg.muon_subspace_torch}, warmstart={self.warmstarted_optimizer})",
            )
            tbl.add_row(
                "Schedule & EMA",
                f"WSD warmup={self.cfg.optim.warmup_ratio:.0%}, warmdown={self.cfg.optim.warmdown_ratio:.0%} "
                f"-> {self.cfg.optim.final_lr_frac:g} | EMA decay={self.ema_shadow_decay:g}",
            )
            tbl.add_row(
                "Mixture & Packing",
                f"train={len(self.train_dataset):,} convs | val={len(self.val_dataset):,} convs "
                f"({len(self.val_batches)} fixed eval batches) | "
                f"{tcfg.device_batch_size}x{self.seq_len}x{tcfg.grad_accum_steps} = {packed_tok_per_step:,} packed tok/step | {horizon_str}",
            )
        self.console.print(tbl)

    def _lr_multiplier(self, progress: float) -> float:
        p = min(1.0, max(0.0, float(progress)))
        w_up = float(self.cfg.optim.warmup_ratio)
        w_down = float(self.cfg.optim.warmdown_ratio)
        final_frac = float(self.cfg.optim.final_lr_frac)
        if w_up > 0.0 and p < w_up:
            return max(1e-4, p / w_up)
        if w_down > 0.0 and p > 1.0 - w_down:
            decay = min(1.0, (p - (1.0 - w_down)) / w_down)
            return (1.0 - decay) + decay * final_frac
        return 1.0

    def _carnot_multipliers(self, state_c: float) -> tuple[float, float]:
        """Map scalar Carnot lever `c` onto `(m_muon, m_adamw)` using `base_llm_cfg.training`."""
        b_tcfg = self.base_llm_cfg.training
        knee = max(1e-6, float(b_tcfg.carnot_muon_knee_mult))
        if state_c >= 1.0:
            return min(1.0, knee * state_c), 1.0
        c_pos = max(1e-9, state_c)
        p_m = float(b_tcfg.carnot_muon_phase2_power)
        p_a = float(b_tcfg.carnot_adamw_phase2_power)
        return min(1.0, knee * (c_pos**p_m)), min(1.0, c_pos**p_a)

    def _step_carnot_controller(
        self,
        done_step: int,
        shad_nll: float,
        thermal_gap: float,
    ) -> tuple[float, float]:
        """Update 1D Carnot lever `c` from SFT monitor thermal gap (`mon_live - mon_ema`)."""
        hist = self._carnot_mon_history
        has_prev = bool(hist)
        last_step = hist[-1][0] if has_prev else 0
        dt_k = (
            min(2.0, max(0.05, (done_step - last_step) / 1000.0))
            if has_prev and done_step > last_step
            else 1.0
        )

        if has_prev:
            look_idx = 0
            for idx in range(len(hist) - 1, -1, -1):
                if done_step - hist[idx][0] >= 2000:
                    look_idx = idx
                    break
            prev_step, prev_nll = hist[look_idx]
            span_k = max(0.05, (done_step - prev_step) / 1000.0)
            prog_1k = max(0.0, (prev_nll - shad_nll) / span_k)
        else:
            prog_1k = 1.0
        hist.append((done_step, shad_nll))

        b_tcfg = self.base_llm_cfg.training
        target_gap = min(
            float(b_tcfg.carnot_gap_max),
            max(
                float(b_tcfg.carnot_gap_min),
                float(b_tcfg.carnot_gap_min)
                + float(b_tcfg.carnot_progress_scale) * prog_1k,
            ),
        )
        if done_step > 0:
            eff_gap = max(1e-4, thermal_gap)
            damping_eff = float(b_tcfg.carnot_damping) * dt_k
            min_fac = float(b_tcfg.carnot_min_slew_per_1k) ** dt_k
            max_fac = 1.15**dt_k
            factor = min(
                max_fac,
                max(min_fac, (target_gap / eff_gap) ** damping_eff),
            )
            knee = max(1e-6, float(b_tcfg.carnot_muon_knee_mult))
            c_min = min(float(b_tcfg.carnot_min_mult), self._carnot_c)
            c_min = max(1e-4, c_min)
            c_max = 1.0 / knee
            self._carnot_c = min(c_max, max(c_min, self._carnot_c * factor))
            self._carnot_muon_mult, self._carnot_adamw_mult = self._carnot_multipliers(
                self._carnot_c
            )
        return prog_1k, target_gap

    @torch.no_grad()
    def _compute_current_frob_norms(self) -> tuple[float, float]:
        m_frob = (
            _compute_group_frob_norm(self.optimizer.routing.muon_params)
            if self.optimizer.routing.muon_params
            else 0.0
        )
        a_frob = (
            _compute_group_frob_norm(self.optimizer.routing.adamw_decay_params)
            if self.optimizer.routing.adamw_decay_params
            else 0.0
        )
        return m_frob, a_frob

    @torch.no_grad()
    def _set_homeostatic_tensors_from_scalars(self) -> None:
        self._last_muon_frob_t = torch.tensor(
            self._last_muon_frob, device=self.device, dtype=torch.float32
        )
        self._last_adamw_frob_t = torch.tensor(
            self._last_adamw_frob, device=self.device, dtype=torch.float32
        )
        self._homeo_muon_wd_t = torch.tensor(
            self._homeo_muon_wd_eff, device=self.device, dtype=torch.float64
        )
        self._homeo_adamw_wd_t = torch.tensor(
            self._homeo_adamw_wd_eff, device=self.device, dtype=torch.float64
        )
        if (
            self._homeo_per_matrix
            and self._homeo_muon_caps_t is not None
            and self.optimizer.routing.muon_params
        ):
            if self.homeo_muon_cap > 0.0:
                raw_ns = torch._foreach_norm(self.optimizer.routing.muon_params)  # pyright: ignore[reportPrivateImportUsage]
                p_ns = torch.stack([n.to(dtype=torch.float64) for n in raw_ns])
                self._homeo_muon_wd_vec_t = (
                    p_ns / self._homeo_muon_caps_t - 1.0
                ).clamp_min_(0.0) * self._homeo_wd_gain
            elif self._homeo_muon_wd_vec_t is not None:
                self._homeo_muon_wd_vec_t.zero_()
        self._homeo_scalars_dirty = False

    @torch.no_grad()
    def _sync_homeostatic_norms(self) -> None:
        if not self._homeo_scalars_dirty:
            return
        if self.optimizer.routing.muon_params:
            self._last_muon_frob = float(self._last_muon_frob_t.item())
            self._homeo_muon_wd_eff = float(self._homeo_muon_wd_t.item())
        if self.optimizer.routing.adamw_decay_params:
            self._last_adamw_frob = float(self._last_adamw_frob_t.item())
            self._homeo_adamw_wd_eff = float(self._homeo_adamw_wd_t.item())
        self._homeo_scalars_dirty = False

    @torch.no_grad()
    def _refresh_homeostatic_norms(self, *, sync: bool = True) -> None:
        gain = self._homeo_wd_gain
        if self.optimizer.routing.muon_params:
            if self._homeo_per_matrix and self._homeo_muon_caps_t is not None:
                raw_ns = torch._foreach_norm(self.optimizer.routing.muon_params)  # pyright: ignore[reportPrivateImportUsage]
                p_ns = torch.stack([n.to(dtype=torch.float64) for n in raw_ns])
                self._last_muon_frob_t = torch.linalg.vector_norm(p_ns).to(
                    dtype=torch.float32
                )
                if self.homeo_muon_cap > 0.0:
                    wd_vec = (p_ns / self._homeo_muon_caps_t - 1.0).clamp_min_(0.0) * gain
                    self._homeo_muon_wd_vec_t = wd_vec
                    sq = p_ns.square()
                    self._homeo_muon_wd_t = (wd_vec * sq).sum() / sq.sum().clamp_min(1e-24)
                else:
                    if self._homeo_muon_wd_vec_t is not None:
                        self._homeo_muon_wd_vec_t.zero_()
                    self._homeo_muon_wd_t.zero_()
            else:
                self._last_muon_frob_t = _compute_group_frob_norm_tensor(
                    self.optimizer.routing.muon_params,
                    device=self.device,
                )
                if self.homeo_muon_cap > 0.0:
                    self._homeo_muon_wd_t = (
                        self._last_muon_frob_t.to(dtype=torch.float64) / self.homeo_muon_cap
                        - 1.0
                    ).clamp_min_(0.0) * gain
                else:
                    self._homeo_muon_wd_t.zero_()
        if self.optimizer.routing.adamw_decay_params:
            self._last_adamw_frob_t = _compute_group_frob_norm_tensor(
                self.optimizer.routing.adamw_decay_params,
                device=self.device,
            )
            if self.homeo_adamw_cap > 0.0:
                self._homeo_adamw_wd_t = (
                    self._last_adamw_frob_t.to(dtype=torch.float64)
                    / self.homeo_adamw_cap
                    - 1.0
                ).clamp_min_(0.0) * gain
            else:
                self._homeo_adamw_wd_t.zero_()
        self._homeo_scalars_dirty = True
        if sync:
            self._sync_homeostatic_norms()

    @torch.no_grad()
    def _update_ema_shadow(self, step: int) -> None:
        if not self._ema_live_params:
            return
        raw_beta = float(self.ema_shadow_decay)
        eff_step = (self.base_step + step) if self.seamless else step
        beta = min(raw_beta, (1.0 + eff_step) / (10.0 + eff_step))
        self._last_ema_beta_eff = beta
        live_fp32 = (
            self._ema_live_params
            if self._ema_all_live_fp32
            else [
                p if p.dtype == torch.float32 else p.detach().float()
                for p in self._ema_live_params
            ]
        )
        torch._foreach_lerp_(self._ema_shadow_fp32, live_fp32, 1.0 - beta)

    @torch.no_grad()
    def _apply_seamless_post_step_hooks(self, step: int) -> None:
        """Apply Law-12 Homeostatic Sphere-Cap WD, `ema_elastic_pull`, and continuous Neocortex EMA."""
        lrs = self.optimizer.current_lrs()
        lr_m = lrs.get("muon", 0.0)
        lr_a = lrs.get("adamw", 0.0)

        if (
            self.homeo_muon_cap > 0.0
            and lr_m > 0.0
            and self.optimizer.routing.muon_params
        ):
            if self._homeo_per_matrix and self._homeo_muon_wd_vec_t is not None:
                muls_m = (
                    (1.0 - lr_m * self._homeo_muon_wd_vec_t)
                    .clamp_min(0.5)
                    .to(dtype=torch.float32)
                )
                torch._foreach_mul_(
                    self.optimizer.routing.muon_params, list(muls_m.unbind(0))
                )
            elif not self._homeo_scalars_dirty:
                if self._homeo_muon_wd_eff > 0.0:
                    torch._foreach_mul_(
                        self.optimizer.routing.muon_params,
                        max(0.5, 1.0 - lr_m * self._homeo_muon_wd_eff),
                    )
            else:
                mul_m = (1.0 - lr_m * self._homeo_muon_wd_t).clamp_min(0.5).to(
                    dtype=torch.float32
                )
                torch._foreach_mul_(self.optimizer.routing.muon_params, mul_m)

        if (
            self.homeo_adamw_cap > 0.0
            and lr_a > 0.0
            and self.optimizer.routing.adamw_decay_params
        ):
            if not self._homeo_scalars_dirty:
                if self._homeo_adamw_wd_eff > 0.0:
                    torch._foreach_mul_(
                        self.optimizer.routing.adamw_decay_params,
                        max(0.5, 1.0 - lr_a * self._homeo_adamw_wd_eff),
                    )
            else:
                mul_a = (1.0 - lr_a * self._homeo_adamw_wd_t).clamp_min(0.5).to(
                    dtype=torch.float32
                )
                torch._foreach_mul_(
                    self.optimizer.routing.adamw_decay_params, mul_a
                )

        if self._ema_live_params and self.ema_elastic_pull > 0.0:
            pull = float(self.ema_elastic_pull)
            if self._ema_muon_live and lr_m > 0.0:
                m_shad = (
                    self._ema_muon_shadow
                    if self._ema_muon_all_fp32
                    else [
                        s if p.dtype == torch.float32 else s.to(p.dtype)
                        for p, s in zip(self._ema_muon_live, self._ema_muon_shadow)
                    ]
                )
                torch._foreach_lerp_(
                    self._ema_muon_live, m_shad, min(1.0, lr_m * pull)
                )
            if self._ema_adamw_live and lr_a > 0.0:
                adamw_shad = (
                    self._ema_adamw_shadow
                    if self._ema_adamw_all_fp32
                    else [
                        s if p.dtype == torch.float32 else s.to(p.dtype)
                        for p, s in zip(self._ema_adamw_live, self._ema_adamw_shadow)
                    ]
                )
                torch._foreach_lerp_(
                    self._ema_adamw_live, adamw_shad, min(1.0, lr_a * pull)
                )

        self._update_ema_shadow(step)

    @contextmanager
    def _shadow_weights_context(self) -> Iterator[None]:
        if not self._ema_live_params:
            yield
            return
        with torch.no_grad():
            backup = [p.detach().clone() for p in self._ema_live_params]
            shadow_cast = (
                self._ema_shadow_fp32
                if self._ema_all_live_fp32
                else [
                    s if p.dtype == torch.float32 else s.to(dtype=p.dtype)
                    for s, p in zip(self._ema_shadow_fp32, self._ema_live_params)
                ]
            )
            torch._foreach_copy_(self._ema_live_params, shadow_cast)
            self._shadow_live_backup = backup
        try:
            yield
        finally:
            self._shadow_live_backup = None
            with torch.no_grad():
                torch._foreach_copy_(self._ema_live_params, backup)

    @torch.no_grad()
    def _export_live_model_state_dict(self) -> dict[str, torch.Tensor] | None:
        if not self._ema_live_params:
            return None
        backup = self._shadow_live_backup
        if backup is None:
            return clean_state_dict(self.raw_model.state_dict())
        cur_shadow = [p.detach().clone() for p in self._ema_live_params]
        torch._foreach_copy_(self._ema_live_params, backup)
        try:
            return {
                k: t.clone()
                for k, t in clean_state_dict(self.raw_model.state_dict()).items()
            }
        finally:
            torch._foreach_copy_(self._ema_live_params, cur_shadow)

    def _append_metrics(self, record: dict[str, Any]) -> None:
        with self.metrics_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _run_sample_probes(self) -> list[dict[str, Any]]:
        prompts = self.cfg.training.sample_prompts
        if not prompts or self.cfg.training.sample_max_new_tokens <= 0:
            return []
        engine = LLMChatEngine(
            self.raw_model,
            self.tokenizer,
            device=self.device,
            precision=self.precision,
        )
        valid_entries: list[tuple[str, str, list[int]]] = []
        for idx, item in enumerate(prompts):
            pid = str(item.get("id", f"sample_{idx:02d}"))
            msgs = item.get("messages")
            if not isinstance(msgs, list) or not msgs:
                continue
            conv = {"messages": [dict(m) for m in msgs]}
            raw_prompt_ids = self.tokenizer.render_for_completion(conv)
            valid_entries.append((pid, str(msgs[-1].get("content", "")), raw_prompt_ids))

        if not valid_entries:
            return []

        all_seqs, _ = engine.generate_prompts(
            [entry[2] for entry in valid_entries],
            num_samples=1,
            max_new_tokens=self.cfg.training.sample_max_new_tokens,
            temperature=0.0,
            top_k=1,
            seed=42,
            batch_size=len(valid_entries),
        )
        samples: list[dict[str, Any]] = []
        for (pid, prompt_str, raw_prompt_ids), seq_group in zip(
            valid_entries, all_seqs, strict=True
        ):
            gen_ids = seq_group[0][len(raw_prompt_ids) :]
            response_text = engine.format_reply_tokens(gen_ids, calc_inline=True).strip()
            samples.append(
                {
                    "id": pid,
                    "prompt": prompt_str,
                    "response": response_text,
                }
            )
        return samples

    def _parse_chatcore_tasks(self) -> list[str]:
        raw = self.cfg.training.chatcore_tasks
        tasks = [t.strip() for t in raw.split(",") if t.strip()]
        return tasks if tasks else list(CHATCORE_ALL_TASKS)

    def _resolve_chatcore_tasks(self, task_names: Sequence[str]) -> dict[str, Task]:
        """Resolve and cache `ChatCORE` `Task` datasets once per `LLMSFTTrainer` instance."""
        for task_name in task_names:
            if (
                self.chatcore_task_overrides is not None
                and task_name in self.chatcore_task_overrides
            ):
                self._cached_chatcore_tasks[task_name] = self.chatcore_task_overrides[
                    task_name
                ]
            elif task_name not in self._cached_chatcore_tasks:
                self._cached_chatcore_tasks[task_name] = build_default_chatcore_task(
                    task_name,
                    sft_cache_dir=self.sft_cache_dir,
                )
        return self._cached_chatcore_tasks

    def _save_checkpoints(
        self,
        *,
        step: int,
        metrics: dict[str, Any],
        save_latest: bool,
        save_best: bool,
    ) -> None:
        if not save_latest and not save_best:
            return
        if self.seamless:
            self._sync_homeostatic_norms()
        trainer_state: dict[str, Any] = {
            "phase": "sft",
            "seamless": self.seamless,
            "base_checkpoint": str(self.base_checkpoint_path),
            "base_step": self.base_step,
            "sft_config": self.cfg.to_dict(),
            "last_ema_beta_eff": self._last_ema_beta_eff,
            "supervised_tokens_seen": self.supervised_tokens_seen,
            "packed_tokens_seen": self.packed_tokens_seen,
            "best_chatcore": (
                self.best_chatcore if math.isfinite(self.best_chatcore) else None
            ),
        }
        if self.seamless:
            trainer_state.update(
                {
                    "carnot_c": float(self._carnot_c),
                    "carnot_state_c": float(self._carnot_c),
                    "carnot_val_history": [
                        (int(s), float(v)) for s, v in self._carnot_mon_history
                    ],
                    "homeo_muon_cap": float(self.homeo_muon_cap),
                    "homeo_adamw_cap": float(self.homeo_adamw_cap),
                    "homeo_muon_wd_eff": float(self._homeo_muon_wd_eff),
                    "homeo_adamw_wd_eff": float(self._homeo_adamw_wd_eff),
                    "last_muon_frob": float(self._last_muon_frob),
                    "last_adamw_frob": float(self._last_adamw_frob),
                }
            )
            if self._homeo_muon_param_caps is not None:
                trainer_state["homeo_muon_param_caps"] = list(
                    self._homeo_muon_param_caps
                )

        live_sd = self._export_live_model_state_dict()
        latest_path = self.output_dir / "latest.pt"
        best_path = self.output_dir / "best.pt"

        if save_latest:
            save_llm_checkpoint(
                latest_path,
                model=self.raw_model,
                cfg=self.llm_cfg,
                tokenizer_meta=self.tokenizer.metadata(),
                optimizer=self.optimizer,
                dataloader_state=self.train_stream.state_dict(),
                live_model_state_dict=live_sd,
                ema_shadow_fp32=self._ema_shadow_fp32 if self._ema_shadow_fp32 else None,
                trainer_state=trainer_state,
                step=step,
                epoch=self.train_stream.epoch,
                tokens_seen=self.supervised_tokens_seen,
                best_val_loss=self.best_val_loss,
                best_val_bpb=self.best_val_bpb,
                best_core_metric=(
                    self.best_chatcore if math.isfinite(self.best_chatcore) else 0.0
                ),
                metrics=metrics,
                before_replace=self._stage_previous_latest_for_archive,
            )
            self._prev_latest_step = step

        if save_best:
            if save_latest and latest_path.is_file():
                tmp_link = best_path.with_suffix(".link.tmp.pt")
                tmp_link.unlink(missing_ok=True)
                try:
                    os.link(latest_path, tmp_link)
                except OSError:
                    shutil.copyfile(latest_path, tmp_link)
                tmp_link.replace(best_path)
            else:
                save_llm_checkpoint(
                    best_path,
                    model=self.raw_model,
                    cfg=self.llm_cfg,
                    tokenizer_meta=self.tokenizer.metadata(),
                    optimizer=self.optimizer,
                    dataloader_state=self.train_stream.state_dict(),
                    live_model_state_dict=live_sd,
                    ema_shadow_fp32=(
                        self._ema_shadow_fp32 if self._ema_shadow_fp32 else None
                    ),
                    trainer_state=trainer_state,
                    step=step,
                    epoch=self.train_stream.epoch,
                    tokens_seen=self.supervised_tokens_seen,
                    best_val_loss=self.best_val_loss,
                    best_val_bpb=self.best_val_bpb,
                    best_core_metric=(
                        self.best_chatcore if math.isfinite(self.best_chatcore) else 0.0
                    ),
                    metrics=metrics,
                )

    def _evaluate_and_checkpoint(
        self,
        *,
        step: int,
        is_last_step: bool,
        run_val: bool,
        run_chatcore: bool,
        force_save_latest: bool,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if self.seamless:
            self._sync_homeostatic_norms()

        eval_record: dict[str, Any] = {
            "type": "eval",
            "phase": "sft",
            "step": step,
            "epoch": self.train_stream.epoch,
            "consumed_conversations": self.train_stream.consumed,
            "supervised_tokens_seen": self.supervised_tokens_seen,
            "packed_tokens_seen": self.packed_tokens_seen,
        }

        live_mon_nll: float | None = None
        if (
            self.seamless
            and run_val
            and self.carnot_mon_batches
            and self._ema_live_params
        ):
            live_mon_res = evaluate_nll_and_bpb(
                self.raw_model,
                self.carnot_mon_batches,
                self.token_bytes,
                device=self.device,
                precision=self.precision,
                fit_temperature=False,
            )
            live_mon_nll = float(live_mon_res.nll)

        improved_best = False
        with self._shadow_weights_context():
            if run_val:
                bpb_res = evaluate_nll_and_bpb(
                    self.raw_model,
                    self.val_batches,
                    self.token_bytes,
                    device=self.device,
                    precision=self.precision,
                    fit_temperature=False,
                )
                eval_record["val_loss"] = round(bpb_res.nll, 6)
                eval_record["val_bpb"] = round(bpb_res.bpb, 6)
                eval_record["val_ppl"] = round(bpb_res.perplexity, 4)
                eval_record["val_tokens"] = bpb_res.total_tokens

                if bpb_res.nll < self.best_val_loss:
                    self.best_val_loss = bpb_res.nll
                    self.best_val_bpb = min(self.best_val_bpb, bpb_res.bpb)
                    improved_best = True
                elif bpb_res.bpb < self.best_val_bpb:
                    self.best_val_bpb = bpb_res.bpb

                eval_record["best_val_loss"] = round(self.best_val_loss, 6)
                eval_record["best_val_bpb"] = round(self.best_val_bpb, 6)

                if self.seamless and self.carnot_mon_batches:
                    mon_res = evaluate_nll_and_bpb(
                        self.raw_model,
                        self.carnot_mon_batches,
                        self.token_bytes,
                        device=self.device,
                        precision=self.precision,
                        fit_temperature=False,
                    )
                    mon_ema = float(mon_res.nll)
                    mon_live = live_mon_nll if live_mon_nll is not None else mon_ema
                    thermal_gap = mon_live - mon_ema
                    eval_record["carnot_mon_loss"] = round(mon_ema, 6)
                    eval_record["carnot_mon_bpb"] = round(mon_res.bpb, 6)
                    eval_record["carnot_live_mon_loss"] = round(mon_live, 6)
                    eval_record["carnot_thermal_gap"] = round(thermal_gap, 6)

                    if step == 0:
                        if (
                            not self._carnot_mon_history
                            or self._carnot_mon_history[-1][0] != 0
                        ):
                            self._carnot_mon_history.append((0, mon_ema))
                    else:
                        prog_1k, target_gap = self._step_carnot_controller(
                            step, mon_ema, thermal_gap
                        )
                        self.optimizer.set_lr_multipliers(
                            muon_mult=self._carnot_muon_mult,
                            adamw_mult=self._carnot_adamw_mult,
                        )
                        self.optimizer.set_torch_carnot_c(self._carnot_c)
                        eval_record["carnot_prog_1k"] = round(prog_1k, 6)
                        eval_record["carnot_target_gap"] = round(target_gap, 6)

                eval_record["samples"] = self._run_sample_probes()

            if self.seamless:
                shad_m_frob, shad_a_frob = self._compute_current_frob_norms()
                lrs = self.optimizer.current_lrs()
                eval_record["muon_lr"] = round(lrs.get("muon", 0.0), 10)
                eval_record["adamw_lr"] = round(lrs.get("adamw", 0.0), 10)
                eval_record["carnot_c"] = round(self._carnot_c, 6)
                eval_record["carnot_muon_mult"] = round(self._carnot_muon_mult, 6)
                eval_record["carnot_adamw_mult"] = round(self._carnot_adamw_mult, 6)
                eval_record["muon_frob"] = round(shad_m_frob, 4)
                eval_record["adamw_frob"] = round(shad_a_frob, 4)
                eval_record["homeo_muon_wd"] = round(self._homeo_muon_wd_eff, 6)
                eval_record["homeo_adamw_wd"] = round(self._homeo_adamw_wd_eff, 6)
                eval_record["ema_beta_eff"] = round(self._last_ema_beta_eff, 6)

            if run_chatcore:
                max_cat = (
                    self.cfg.training.final_chatcore_max_cat
                    if is_last_step
                    else self.cfg.training.chatcore_max_cat
                )
                max_gen = (
                    self.cfg.training.final_chatcore_max_gen
                    if is_last_step
                    else self.cfg.training.chatcore_max_gen
                )
                cc_tasks = self._parse_chatcore_tasks()
                resolved_cc_tasks = self._resolve_chatcore_tasks(cc_tasks)
                cat_bsz = max(1, self.cfg.training.device_batch_size * 2)
                gen_bsz = max(32, cat_bsz)
                cc_t0 = time.perf_counter()
                last_task_t = cc_t0
                done_tasks = 0
                total_tasks = len(cc_tasks)

                def _on_chatcore_task(
                    t_name: str, acc: float, n_pass: int, n_tot: int
                ) -> None:
                    nonlocal last_task_t, done_tasks
                    now = time.perf_counter()
                    dt_task = now - last_task_t
                    dt_tot = now - cc_t0
                    last_task_t = now
                    done_tasks += 1
                    self.console.print(
                        f"  [dim]ChatCORE [{done_tasks}/{total_tasks}][/dim] "
                        f"{t_name:<14s} {100.0 * acc:6.2f}% ({n_pass}/{n_tot}) "
                        f"[dim]({dt_task:.1f}s | {dt_tot:.1f}s elapsed)[/dim]"
                    )

                cc_res: ChatCoreEvalResult = evaluate_chatcore(
                    self.raw_model,
                    self.tokenizer,
                    tasks=cc_tasks,
                    device=self.device,
                    precision=self.precision,
                    batch_size=cat_bsz,
                    gen_batch_size=gen_bsz,
                    max_cat=max_cat,
                    max_gen=max_gen,
                    sft_cache_dir=self.sft_cache_dir,
                    task_overrides=resolved_cc_tasks,
                    progress_callback=_on_chatcore_task,
                )
                self.best_chatcore = max(self.best_chatcore, cc_res.chatcore)
                eval_record["chatcore"] = round(cc_res.chatcore, 6)
                eval_record["chatcore_cat"] = (
                    round(cc_res.chatcore_cat, 6)
                    if cc_res.chatcore_cat is not None
                    else None
                )
                eval_record["chatcore_raw"] = {
                    k: round(v, 6) for k, v in cc_res.results.items()
                }
                eval_record["chatcore_centered"] = {
                    k: round(v, 6) for k, v in cc_res.centered_results.items()
                }

            eval_record["eval_sec"] = round(time.perf_counter() - t0, 3)
            eval_record["wall_time"] = round(time.time(), 3)

            should_save_latest = force_save_latest or is_last_step
            should_save_best = improved_best and (step > 0 or is_last_step)
            self._save_checkpoints(
                step=step,
                metrics=eval_record,
                save_latest=should_save_latest,
                save_best=should_save_best,
            )

        self._append_metrics(eval_record)

        msg_parts = [f"[bold cyan]SFT Eval @ step {step:,}[/bold cyan]"]
        if "val_loss" in eval_record:
            star = " [bold green]★ best[/bold green]" if (improved_best and step > 0) else ""
            msg_parts.append(
                f"val_loss={eval_record['val_loss']:.4f} | val_bpb={eval_record['val_bpb']:.4f}{star}"
            )
        if self.seamless:
            if "carnot_thermal_gap" in eval_record:
                msg_parts.append(
                    f"gap={eval_record['carnot_thermal_gap']:+.4f} "
                    f"(mon={eval_record['carnot_mon_loss']:.4f}, live={eval_record['carnot_live_mon_loss']:.4f})"
                )
            msg_parts.append(
                f"c={eval_record['carnot_c']:.5f} (lr_m={eval_record['muon_lr']:.2e}) | "
                f"||W||={eval_record['muon_frob']:.1f} (wd={eval_record['homeo_muon_wd']:.4f})"
            )
        if "chatcore" in eval_record:
            cat_s = (
                f" (cat={eval_record['chatcore_cat']:.4f})"
                if eval_record.get("chatcore_cat") is not None
                else ""
            )
            msg_parts.append(f"ChatCORE={eval_record['chatcore']:.4f}{cat_s}")
        msg_parts.append(f"({eval_record['eval_sec']:.1f}s)")
        self.console.print(" | ".join(msg_parts))
        return eval_record

    def train(self) -> dict[str, Any]:
        """Execute the token-weighted SFT loop and return the final evaluation summary."""
        tcfg = self.cfg.training
        grad_accum = tcfg.grad_accum_steps
        bsz = tcfg.device_batch_size
        packed_per_step = bsz * self.seq_len * grad_accum
        vocab_size = self.llm_cfg.model.vocab_size

        intervals = [10]
        if tcfg.log_every > 0:
            intervals.append(int(tcfg.log_every))
        if tcfg.eval_every > 0:
            intervals.append(int(tcfg.eval_every))
        homeo_refresh_interval = max(1, min(intervals))

        # Initial baseline evaluation before SFT updates (`step = 0`, seeds `mon_ema` history in seamless mode!)
        last_eval: dict[str, Any] = {}
        if tcfg.eval_every > 0:
            last_eval = self._evaluate_and_checkpoint(
                step=0,
                is_last_step=False,
                run_val=True,
                run_chatcore=False,
                force_save_latest=False,
            )

        step = 0
        progress = 0.0
        smooth_loss = 0.0
        ema_log_beta = 0.9

        try:
            while True:
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                t_step0 = time.perf_counter()

                self.model.train()
                self.optimizer.zero_grad(set_to_none=True)

                # Pre-fetch all micro-batches for this global step so exact `total_valid` is known
                # upfront while `.backward()` executes immediately per micro-batch (O(1) VRAM).
                micro_batches = [next(self.train_stream) for _ in range(grad_accum)]
                total_valid = sum(
                    int((y_mb != -1).sum().item()) for _, y_mb, _ in micro_batches
                )
                denom = float(max(1, total_valid))
                step_loss_nats = 0.0

                amp_ctx = get_autocast_context(self.device, self.precision)
                for x_mb, y_mb, _ in micro_batches:
                    mb_valid = int((y_mb != -1).sum().item())
                    if mb_valid == 0:
                        continue
                    with amp_ctx:
                        out = self.model(x_mb)
                        logits = out.logits if hasattr(out, "logits") else out
                        assert isinstance(logits, torch.Tensor)
                        loss_sum_mb = F.cross_entropy(
                            logits.float().reshape(-1, vocab_size),
                            y_mb.reshape(-1),
                            ignore_index=-1,
                            reduction="sum",
                        )
                        scaled_loss = loss_sum_mb / denom
                    step_loss_nats += float(loss_sum_mb.detach().item())
                    if self.grad_scaler.is_enabled():
                        self.grad_scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                step_token_loss = step_loss_nats / denom

                if tcfg.max_steps > 0:
                    progress = min(1.0, (step + 1) / float(tcfg.max_steps))
                else:
                    progress = max(
                        progress, min(1.0, float(self.train_stream.approx_progress))
                    )

                if self.seamless:
                    self.optimizer.set_lr_multipliers(
                        muon_mult=self._carnot_muon_mult,
                        adamw_mult=self._carnot_adamw_mult,
                    )
                    self.optimizer.set_torch_carnot_c(self._carnot_c)
                    lrm = self._carnot_muon_mult
                else:
                    lrm = self._lr_multiplier(progress)
                    self.optimizer.set_lr_multiplier(lrm)

                grad_norm_val = 0.0
                if self.grad_scaler.is_enabled():
                    self.grad_scaler.unscale_(self.optimizer)  # type: ignore[arg-type]
                if tcfg.max_grad_norm > 0.0:
                    grad_norm_val = float(
                        torch.nn.utils.clip_grad_norm_(
                            self.raw_model.parameters(),
                            tcfg.max_grad_norm,
                        ).item()
                    )

                if self.grad_scaler.is_enabled():
                    for sub_opt in self.optimizer.optimizers:
                        self.grad_scaler.step(sub_opt)
                    self.grad_scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

                done_step = step + 1
                if self.seamless:
                    if (
                        self.homeo_muon_cap > 0.0 or self.homeo_adamw_cap > 0.0
                    ) and (done_step % homeo_refresh_interval == 0 or done_step == 1):
                        self._refresh_homeostatic_norms(sync=False)
                    self._apply_seamless_post_step_hooks(step)
                else:
                    self._update_ema_shadow(step)

                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                dt_sec = max(1e-9, time.perf_counter() - t_step0)

                step = done_step
                self.supervised_tokens_seen += total_valid
                self.packed_tokens_seen += packed_per_step

                smooth_loss = ema_log_beta * smooth_loss + (1.0 - ema_log_beta) * step_token_loss
                debiased_loss = smooth_loss / (1.0 - (ema_log_beta**step))
                tok_per_sec = packed_per_step / dt_sec
                mfu_pct = (
                    100.0 * (self.flops_per_token * tok_per_sec) / self.peak_device_flops
                    if self.peak_device_flops
                    else 0.0
                )

                is_last_step = (
                    (step >= tcfg.max_steps)
                    if tcfg.max_steps > 0
                    else (self.train_stream.consumed >= len(self.train_dataset))
                )

                if (
                    tcfg.log_every > 0
                    and (step == 1 or step % tcfg.log_every == 0 or is_last_step)
                ):
                    lrs = self.optimizer.current_lrs()
                    train_rec: dict[str, Any] = {
                        "type": "train",
                        "phase": "sft",
                        "step": step,
                        "epoch": self.train_stream.epoch,
                        "progress": round(progress, 5),
                        "consumed_conversations": self.train_stream.consumed,
                        "train_loss": round(step_token_loss, 6),
                        "smooth_loss": round(debiased_loss, 6),
                        "valid_tokens": total_valid,
                        "packed_tokens": packed_per_step,
                        "supervised_tokens_seen": self.supervised_tokens_seen,
                        "lr_mult": round(lrm, 6),
                        "muon_lr": round(lrs.get("muon", 0.0), 10),
                        "adamw_lr": round(lrs.get("adamw", 0.0), 10),
                        "grad_norm": round(grad_norm_val, 4),
                        "tok_per_sec": round(tok_per_sec, 1),
                        "mfu_pct": round(mfu_pct, 2),
                        "step_ms": round(dt_sec * 1000.0, 2),
                        "wall_time": round(time.time(), 3),
                    }
                    if self.seamless:
                        self._sync_homeostatic_norms()
                        log_m_frob, log_a_frob = self._compute_current_frob_norms()
                        if self.homeo_muon_cap <= 0.0:
                            self._last_muon_frob = log_m_frob
                        if self.homeo_adamw_cap <= 0.0:
                            self._last_adamw_frob = log_a_frob
                        train_rec.update(
                            {
                                "carnot_c": round(self._carnot_c, 6),
                                "carnot_muon_mult": round(self._carnot_muon_mult, 6),
                                "carnot_adamw_mult": round(self._carnot_adamw_mult, 6),
                                "ema_beta_eff": round(self._last_ema_beta_eff, 6),
                                "muon_frob": round(log_m_frob, 4),
                                "adamw_frob": round(log_a_frob, 4),
                                "homeo_muon_wd": round(self._homeo_muon_wd_eff, 6),
                                "homeo_adamw_wd": round(self._homeo_adamw_wd_eff, 6),
                            }
                        )
                    self._append_metrics(train_rec)

                    if self.seamless:
                        lr_str = f"lr_m={lrs.get('muon', 0.0):.2e} (c={self._carnot_c:.4f})"
                    else:
                        lr_str = f"lrm={lrm:.3f}"
                    self.console.print(
                        f"step {step:05d} ({100.0 * progress:5.1f}%) | "
                        f"loss={step_token_loss:.4f} (ema={debiased_loss:.4f}) | "
                        f"sup_tok={total_valid:,}/{packed_per_step:,} | "
                        f"{lr_str} | {tok_per_sec:,.0f} tok/s | {dt_sec * 1000.0:.1f}ms"
                    )

                do_val = is_last_step or (
                    tcfg.eval_every > 0 and step % tcfg.eval_every == 0
                )
                do_cc = (is_last_step and tcfg.final_chatcore) or (
                    tcfg.chatcore_every > 0 and step % tcfg.chatcore_every == 0
                )
                do_save = is_last_step or (
                    tcfg.save_every > 0 and step % tcfg.save_every == 0
                )

                if do_val or do_cc or do_save:
                    last_eval = self._evaluate_and_checkpoint(
                        step=step,
                        is_last_step=is_last_step,
                        run_val=(do_val or (do_save and not (self.output_dir / "best.pt").exists())),
                        run_chatcore=do_cc,
                        force_save_latest=do_save,
                    )
                    if is_last_step and not (self.output_dir / "best.pt").exists():
                        with self._shadow_weights_context():
                            self._save_checkpoints(
                                step=step,
                                metrics=last_eval,
                                save_latest=False,
                                save_best=True,
                            )

                if is_last_step:
                    break
        finally:
            if self._archive_pool is not None:
                self._archive_pool.shutdown(wait=True)

        return last_eval
