"""Backward-compatible Supervised Fine-Tuning (`LLMSFTTrainer`) adapter over unified `LLMTrainer`.

All training loop execution, chunked `loss_chunk_tokens=2048` token-weighted cross-entropy,
Fused 3D `EquiMuon`, single-pass Inductor `fused_post_step`, `Law-12` Homeostatic Sphere-Cap WD,
closed-loop `Carnot` thermal-gap control, `0`-ULP bit-exact `--resume`, and inline `COREv2`/`COREnc`
+ `ChatCORE` evaluation live in the single unified `LLMTrainer` engine (`polyglot.llm.trainer`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from rich.console import Console
import yaml

from polyglot.config import MuonOrthoType, OptimConfig, PrecisionType, _parse_override_value
from polyglot.llm import chat as llm_chat
from polyglot.llm.chat import CHATCORE_ALL_TASKS
from polyglot.llm.config import (
    LLMDataConfig, LLMSFTDataPhaseConfig, LLMSFTTrainingPhaseConfig, LLMTrainingConfig,
    PolyglotLLMConfig, default_sft_sample_prompts, parse_token_count, resolve_sft_output_dir,
)
from polyglot.llm.sft import HubDataset, Task, carve_out_sft_carnot_monitor
from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.llm.trainer import LLMTrainer
from polyglot.storage import StorageConfig, default_llm_archive_dir

_ORIG_BUILD_CHATCORE_TASK = llm_chat.build_default_chatcore_task
build_default_chatcore_task = _ORIG_BUILD_CHATCORE_TASK

__all__ = [
    "LLMSFTDataConfig", "LLMSFTOptimConfig", "LLMSFTTrainingConfig", "LLMSFTConfig",
    "default_sft_sample_prompts", "resolve_sft_output_dir", "load_llm_sft_config",
    "carve_out_sft_carnot_monitor", "LLMSFTTrainer",
]


@dataclass
class LLMSFTDataConfig(LLMSFTDataPhaseConfig):
    """Declarative SFT mixture tasks, sequence packing, and local cache settings."""

    sft_cache_dir: str | None = None
    seq_len: int | None = None  # None = inherit base checkpoint's data.seq_len
    buffer_size: int = 100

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
    muon_lr: float | None = None
    adamw_lr: float | None = None
    muon_weight_decay: float = 0.0
    adamw_weight_decay: float = 0.0
    muon_ortho: MuonOrthoType | None = None
    muon_ns_steps: int | None = None
    muon_pe_l0: str | None = None
    muon_normuon: bool | None = None
    muon_equipartition: bool | None = None
    muon_subspace_torch: bool | None = None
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
        if not (0.0 <= self.warmup_ratio < 1.0) or not (0.0 <= self.warmdown_ratio <= 1.0):
            raise ValueError("optim.warmup_ratio must be in [0, 1) and warmdown_ratio in [0, 1].")
        if self.warmup_ratio + self.warmdown_ratio > 1.0 + 1e-9:
            raise ValueError("warmup_ratio + warmdown_ratio cannot exceed 1.0.")
        if not (0.0 <= self.final_lr_frac <= 1.0):
            raise ValueError(f"optim.final_lr_frac must be in [0, 1], got {self.final_lr_frac}")
        if self.muon_ortho is not None and self.muon_ortho not in ("newton_schulz", "polar_express"):
            raise ValueError(f"Unsupported optim.muon_ortho: {self.muon_ortho!r}")
        if self.muon_ns_steps is not None and int(self.muon_ns_steps) < 1:
            raise ValueError(f"optim.muon_ns_steps must be >= 1, got {self.muon_ns_steps}")
        if self.muon_torch_beta is not None and not (0.0 < float(self.muon_torch_beta) < 1.0):
            raise ValueError(f"optim.muon_torch_beta must lie in (0, 1), got {self.muon_torch_beta}")
        if self.muon_torch_alpha is not None and not (0.0 <= float(self.muon_torch_alpha) < 1.0):
            raise ValueError(f"optim.muon_torch_alpha must lie in [0, 1), got {self.muon_torch_alpha}")


@dataclass
class LLMSFTTrainingConfig:
    """SFT execution loop, seamless substrate handoff, EMA crystal, validation, and `ChatCORE`."""

    phase: str = "sft"
    seamless: bool = False
    carnot_monitor_convs: int = 256
    base_checkpoint: str | None = None
    output_dir: str | None = None
    archive_dir: str | None = field(default_factory=default_llm_archive_dir)
    seed: int = 42
    device: str = "auto"
    precision: PrecisionType = "bf16"
    explicit_dtype: bool = False
    bf16_weights: bool = False
    compile: bool = True
    compile_mode: str = "default"
    deterministic: bool = True
    fused_post_step: bool = True
    loss_chunk_tokens: int = 2048
    max_steps: int = -1
    max_tokens: int = 0
    warmup_tokens: int = 0
    device_batch_size: int = 8
    grad_accum_steps: int = 4
    total_batch_size: int = 0
    batch_scale_ref_tokens: int = 0
    batch_lr_scale_power: float = 0.5
    batch_ema_scale_power: float = 0.5
    batch_momentum_scale_power: float = 0.0
    max_grad_norm: float = 0.0
    ema_shadow_decay: float | None = None
    ema_elastic_pull: float | None = None
    log_every: int = 20
    eval_every: int = 200
    save_every: int = 400
    core_every: int = 0
    core_max_per_task: int = 200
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
        if isinstance(self.carnot_monitor_convs, bool) or not isinstance(self.carnot_monitor_convs, int) or self.carnot_monitor_convs < 0:
            raise ValueError(f"training.carnot_monitor_convs must be an int >= 0, got {self.carnot_monitor_convs!r}")
        self.total_batch_size = parse_token_count(self.total_batch_size, field_name="training.total_batch_size", binary=True)
        self.max_tokens = parse_token_count(self.max_tokens, field_name="training.max_tokens", binary=False)
        self.warmup_tokens = parse_token_count(self.warmup_tokens, field_name="training.warmup_tokens", binary=False)
        self.batch_scale_ref_tokens = parse_token_count(self.batch_scale_ref_tokens, field_name="training.batch_scale_ref_tokens", binary=True)
        if self.precision not in ("bf16", "fp16", "fp32") or self.compile_mode not in ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"):
            raise ValueError(f"Unsupported precision={self.precision!r} or compile_mode={self.compile_mode!r}")
        if self.device_batch_size < 1 or self.grad_accum_steps < 1 or self.val_batches < 1:
            raise ValueError("device_batch_size, grad_accum_steps, and val_batches must be >= 1.")
        if self.ema_shadow_decay is not None and not (0.0 <= float(self.ema_shadow_decay) < 1.0):
            raise ValueError(f"ema_shadow_decay must be in [0, 1) or None, got {self.ema_shadow_decay}")
        if (self.seamless and self.ema_shadow_decay is not None and float(self.ema_shadow_decay) <= 0.0) or (self.ema_elastic_pull is not None and float(self.ema_elastic_pull) < 0.0):
            raise ValueError("Invalid seamless ema_shadow_decay <= 0 or ema_elastic_pull < 0.")


_DATA_FIELD_NAMES = frozenset(f.name for f in fields(LLMSFTDataConfig))
_OPTIM_FIELD_NAMES = frozenset(f.name for f in fields(LLMSFTOptimConfig))
_TRAINING_FIELD_NAMES = frozenset(f.name for f in fields(LLMSFTTrainingConfig))
_WSD_OPTIM_FIELDS = frozenset({"warmstart_optimizer", "init_lr_frac", "warmup_ratio", "warmdown_ratio", "final_lr_frac"})
_OPTIONAL_OPTIM_ATTRS = tuple(sorted(_OPTIM_FIELD_NAMES - _WSD_OPTIM_FIELDS - {"muon_weight_decay", "adamw_weight_decay"}))
_SHARED_TRAIN_KWARGS = (
    "output_dir", "archive_dir", "seed", "device", "precision", "explicit_dtype", "bf16_weights",
    "compile", "compile_mode", "deterministic", "fused_post_step", "loss_chunk_tokens", "max_steps",
    "max_tokens", "warmup_tokens", "device_batch_size", "grad_accum_steps", "total_batch_size", "batch_scale_ref_tokens",
    "batch_lr_scale_power", "batch_ema_scale_power", "batch_momentum_scale_power", "max_grad_norm", "log_every", "eval_every",
    "save_every", "core_every", "core_max_per_task", "sample_max_new_tokens",
)


@dataclass
class LLMSFTConfig:
    """Typed SFT configuration supporting hierarchical (`data.sft.*`/`training.sft.*`) & flat keys."""

    data: LLMSFTDataConfig = field(default_factory=LLMSFTDataConfig)
    optim: LLMSFTOptimConfig = field(default_factory=LLMSFTOptimConfig)
    training: LLMSFTTrainingConfig = field(default_factory=LLMSFTTrainingConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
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
        return {"data": asdict(self.data), "optim": asdict(self.optim), "training": asdict(self.training)}

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    def save_yaml(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_yaml(), encoding="utf-8")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, preset_path: str | Path | None = None) -> LLMSFTConfig:
        raw_data = dict(raw.get("data") or {})
        raw_data_sft = raw_data.pop("sft", None)
        raw_data.pop("pretrain", None)
        data_dict = {k: v for k, v in raw_data.items() if k in _DATA_FIELD_NAMES}
        if isinstance(raw_data_sft, Mapping):
            data_dict.update({k: v for k, v in raw_data_sft.items() if k in _DATA_FIELD_NAMES})

        optim_dict = {k: v for k, v in dict(raw.get("optim") or {}).items() if k in _OPTIM_FIELD_NAMES}
        raw_train = dict(raw.get("training") or {})
        raw_train_sft = raw_train.pop("sft", None)
        raw_train.pop("pretrain", None)
        training_dict: dict[str, Any] = {}
        for k, v in raw_train.items():
            if k in _TRAINING_FIELD_NAMES:
                training_dict[k] = v
            elif k in _WSD_OPTIM_FIELDS:
                optim_dict[k] = v
        if isinstance(raw_train_sft, Mapping):
            for k, v in raw_train_sft.items():
                if k in _WSD_OPTIM_FIELDS:
                    optim_dict[k] = v
                elif k in _TRAINING_FIELD_NAMES:
                    training_dict[k] = v

        if isinstance(raw.get("sft"), Mapping):
            for k, v in raw["sft"].items():
                cls._route_flat_field(k, v, data_dict, optim_dict, training_dict)

        storage_cfg = StorageConfig.from_dict(raw["storage"]) if isinstance(raw.get("storage"), Mapping) else StorageConfig()
        for key, val in raw.items():
            if key not in ("data", "optim", "training", "sft", "model", "storage"):
                cls._route_flat_field(key, val, data_dict, optim_dict, training_dict)

        training_dict.setdefault("archive_dir", default_llm_archive_dir(storage_cfg))
        return cls(
            data=LLMSFTDataConfig(**data_dict),
            optim=LLMSFTOptimConfig(**optim_dict),
            training=LLMSFTTrainingConfig(**training_dict),
            storage=storage_cfg,
            preset_path=str(preset_path) if preset_path is not None else None,
        )

    @staticmethod
    def _route_flat_field(
        key: str, val: Any, data_dict: dict[str, Any], optim_dict: dict[str, Any], training_dict: dict[str, Any]
    ) -> None:
        if key == "seed":
            data_dict.setdefault("seed", val)
            training_dict["seed"] = val
        elif key in _TRAINING_FIELD_NAMES:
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
        payload = {**self.to_dict(), "storage": self.storage.to_dict()}
        for item in overrides:
            if "=" not in item:
                raise ValueError(f"Invalid override {item!r}: expected 'section.key=value'.")
            key_path, raw_val = item.split("=", 1)
            parsed_val = _parse_override_value(raw_val)
            parts = key_path.strip().split(".")
            if len(parts) == 1:
                self._route_flat_field(parts[0], parsed_val, payload["data"], payload["optim"], payload["training"])
            elif len(parts) == 2:
                sec, fname = parts
                if sec == "sft":
                    self._route_flat_field(fname, parsed_val, payload["data"], payload["optim"], payload["training"])
                elif sec == "storage":
                    payload["storage"][fname] = parsed_val
                elif sec == "training" and fname in _WSD_OPTIM_FIELDS:
                    payload["optim"][fname] = parsed_val
                elif sec in ("data", "optim", "training"):
                    valid = _DATA_FIELD_NAMES if sec == "data" else (_OPTIM_FIELD_NAMES if sec == "optim" else _TRAINING_FIELD_NAMES)
                    if fname not in valid:
                        raise KeyError(f"Unknown field {fname!r} in section {sec!r}.")
                    payload[sec][fname] = parsed_val
                else:
                    raise KeyError(f"Unknown SFT config section {sec!r}.")
            elif len(parts) == 3 and parts[1] == "sft":
                sec, _, fname = parts
                if sec == "data" and fname in _DATA_FIELD_NAMES:
                    payload["data"][fname] = parsed_val
                elif sec == "training" and fname in _WSD_OPTIM_FIELDS:
                    payload["optim"][fname] = parsed_val
                elif sec == "training" and fname in _TRAINING_FIELD_NAMES:
                    payload["training"][fname] = parsed_val
                else:
                    raise KeyError(f"Unknown hierarchical SFT override {key_path!r}.")
            else:
                raise ValueError(f"Invalid override path {key_path!r}.")
        return LLMSFTConfig.from_dict(payload, preset_path=self.preset_path)

    def to_polyglot_llm_config(self) -> PolyglotLLMConfig:
        """Translate `LLMSFTConfig` into a `phase='sft'` `PolyglotLLMConfig` for `LLMTrainer`."""
        sft_phase_fields = {f.name: getattr(self.data, f.name) for f in fields(LLMSFTDataPhaseConfig)}
        data_kwargs: dict[str, Any] = {
            "seq_len": int(self.data.seq_len) if self.data.seq_len is not None else 1024,
            "buffer_size": self.data.buffer_size,
            "sft": LLMSFTDataPhaseConfig(**sft_phase_fields),
        }
        if self.data.sft_cache_dir is not None:
            data_kwargs["sft_cache_dir"] = str(self.data.sft_cache_dir)
        llm_data = LLMDataConfig(**data_kwargs)
        llm_data._inherit_base_seq_len = self.data.seq_len is None
        llm_data._explicit_sft_cache_dir = self.data.sft_cache_dir is not None

        llm_opt = OptimConfig(
            muon_weight_decay=float(self.optim.muon_weight_decay),
            adamw_weight_decay=float(self.optim.adamw_weight_decay),
        )
        explicit_opt: set[str] = {"muon_weight_decay", "adamw_weight_decay"}
        null_opt: set[str] = set()
        for attr in _OPTIONAL_OPTIM_ATTRS:
            val = getattr(self.optim, attr)
            if val is not None:
                setattr(llm_opt, attr, val)
                explicit_opt.add(attr)
            else:
                null_opt.add(attr)

        t = self.training
        sft_phase_kw = {
            f.name: (getattr(self.optim, f.name) if f.name in _WSD_OPTIM_FIELDS else getattr(t, f.name))
            for f in fields(LLMSFTTrainingPhaseConfig)
        }
        sft_phase_kw["sample_prompts"] = list(t.sample_prompts)
        train_kw = {k: getattr(t, k) for k in _SHARED_TRAIN_KWARGS}
        llm_train = LLMTrainingConfig(
            phase="sft",
            **train_kw,
            ema_shadow_decay=float(t.ema_shadow_decay) if t.ema_shadow_decay is not None else 0.995,
            ema_elastic_pull=float(t.ema_elastic_pull) if t.ema_elastic_pull is not None else 0.0,
            sft=LLMSFTTrainingPhaseConfig(**sft_phase_kw),
        )
        llm_train._inherit_base_ema_shadow_decay = t.ema_shadow_decay is None
        llm_train._inherit_base_ema_elastic_pull = t.ema_elastic_pull is None
        llm_train._explicit_archive_dir = True

        llm_cfg = PolyglotLLMConfig(data=llm_data, optim=llm_opt, training=llm_train, storage=self.storage)
        llm_cfg._preset_path = self.preset_path
        llm_cfg._explicit_optim_fields = explicit_opt
        llm_cfg._null_optim_fields = null_opt
        return llm_cfg


def load_llm_sft_config(
    config_path: str | Path | None = None, overrides: Sequence[str] | None = None
) -> LLMSFTConfig:
    """Load an `LLMSFTConfig` from YAML (or defaults) and apply CLI `--set` overrides."""
    cfg = LLMSFTConfig.from_yaml(config_path) if config_path is not None else LLMSFTConfig()
    return cfg.apply_overrides(overrides) if overrides else cfg


def _dispatch_chatcore_task_builder(task_name: str, *, sft_cache_dir: str | Path) -> Task:
    if build_default_chatcore_task is not _ORIG_BUILD_CHATCORE_TASK:
        return build_default_chatcore_task(task_name, sft_cache_dir=sft_cache_dir)
    return llm_chat.build_default_chatcore_task(task_name, sft_cache_dir=sft_cache_dir)


class LLMSFTTrainer:
    """Thin backward-compatible SFT adapter delegating directly to the unified `LLMTrainer`."""

    def __init__(
        self,
        cfg: LLMSFTConfig | PolyglotLLMConfig,
        *,
        resume_from: str | Path | None = None,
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
        if isinstance(cfg, PolyglotLLMConfig):
            cfg.training.phase = "sft"
            llm_cfg, export_sft = cfg, None
        else:
            llm_cfg, export_sft = cfg.to_polyglot_llm_config(), cfg

        self._engine = LLMTrainer(
            llm_cfg, resume_from=resume_from, overwrite=overwrite, tokenizer=tokenizer,
            train_dataset=train_dataset, val_dataset=val_dataset,
            dataset_overrides=dataset_overrides, words_override=words_override,
            chatcore_task_overrides=chatcore_task_overrides, sft_config_for_export=export_sft,
            console=console,
        )
        self._engine._chatcore_task_builder = _dispatch_chatcore_task_builder  # type: ignore[attr-defined]

    @property
    def llm_cfg(self) -> PolyglotLLMConfig:
        return self._engine.cfg

    @property
    def ema_shadow_decay(self) -> float:
        return float(self._engine.cfg.training.ema_shadow_decay)

    @property
    def ema_elastic_pull(self) -> float:
        return float(self._engine.cfg.training.ema_elastic_pull)

    @property
    def _carnot_c(self) -> float:
        return float(self._engine._carnot_state_c)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._engine, name)

    def train(self) -> dict[str, Any]:
        return self._engine.train()
