"""Horizon-Free Interactive Online Trainer (`ChatOnlineTrainer`) for `polyglot-llm chat --web`.

Supports lazy warmstart of `HybridMuonAdamW` (`EquiMuon`, `Polar Express`, `NorMuon`,
`(1 - c)` Trace-Normalized Subspace-Torch, Law-12 Homeostatic Sphere-Cap WD, and Neocortex
FP32 EMA Moving-Belay) on the first `⚡ Train!` click, exact assistant-mask or full-conversation
token supervision, depth-1 host-RAM 1-click Undo (`< 50 ms`), in-place `nn.Parameter` mutation
preserving compiled decode wrappers, and atomic `_interactive` `.pt` checkpoint export.
"""

from __future__ import annotations

from collections.abc import Sequence
import copy
from dataclasses import replace as dc_replace
import datetime as dt
import io
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Literal, cast
import uuid

import torch
import torch._weights_only_unpickler as _weights_only_unpickler
import torch.nn as nn
import torch.nn.functional as F

from polyglot.checkpoint import clean_state_dict
from polyglot.config import OptimConfig
from polyglot.hardware import get_autocast_context
from polyglot.llm.chat import LLMChatEngine, _model_uses_explicit_dtype
from polyglot.llm.checkpoint import load_llm_checkpoint, save_llm_checkpoint
from polyglot.llm.config import LLMDataConfig, LLMModelConfig, LLMTrainingConfig, PolyglotLLMConfig
from polyglot.model.causal import CausalTransformer
from polyglot.model.linear import ExplicitLinear
from polyglot.optim import HybridMuonAdamW

__all__ = [
    "ChatOnlineTrainer",
    "compute_carnot_multipliers",
]

_LN2 = math.log(2.0)
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
WeightSyncMode = Literal["live", "ema"]


def compute_carnot_multipliers(
    cfg: PolyglotLLMConfig,
    state_c: float,
) -> tuple[float, float]:
    """Map scalar Carnot lever `c` onto `(m_muon, m_adamw)` matching `LLMTrainer._carnot_multipliers`."""
    tcfg = cfg.training
    knee = max(1e-6, float(tcfg.carnot_muon_knee_mult))
    if state_c >= 1.0:
        return min(1.0, knee * state_c), 1.0
    c_pos = max(1e-9, float(state_c))
    p_m = float(tcfg.carnot_muon_phase2_power)
    p_a = float(tcfg.carnot_adamw_phase2_power)
    return min(1.0, knee * (c_pos**p_m)), min(1.0, c_pos**p_a)


@torch.no_grad()
def _compute_group_frob_norm(params: Sequence[torch.Tensor]) -> float:
    if not params:
        return 0.0
    norms = [p.detach().float().norm() for p in params]
    return float(torch.linalg.vector_norm(torch.stack(norms)).item())


@torch.no_grad()
def _compute_grad_norm(params: Sequence[nn.Parameter]) -> float:
    grads = [p.grad.detach() for p in params if p.grad is not None]
    if not grads:
        return 0.0
    norms = [g.float().norm() for g in grads]
    return float(torch.linalg.vector_norm(torch.stack(norms)).item())


def _extract_carnot_c(
    cfg: PolyglotLLMConfig,
    trainer_state: dict[str, Any],
    metrics: dict[str, Any],
) -> float:
    for container in (trainer_state, metrics):
        for key in ("carnot_state_c", "carnot_c"):
            val = container.get(key)
            if val is not None:
                c_f = float(val)
                if math.isfinite(c_f) and c_f > 0.0:
                    return c_f
    if cfg.training.phase == "sft":
        return 0.02
    knee = max(1e-6, float(cfg.training.carnot_muon_knee_mult))
    return 1.0 / knee


def _sanitize_filename_stem(raw_name: str | None, *, default_stem: str) -> str:
    if raw_name is None:
        return default_stem
    cleaned = str(raw_name).strip()
    if not cleaned:
        return default_stem
    base = Path(cleaned).name
    if base.lower().endswith(".pt"):
        base = base[:-3]
    sanitized = _SAFE_STEM_RE.sub("_", base).strip("._-")
    if not sanitized or sanitized in (".", ".."):
        raise ValueError(f"Invalid checkpoint filename: {raw_name!r}")
    return sanitized


def _format_checkpoint_label(path: Path | None) -> str:
    if path is None:
        return ""
    parent_name = path.parent.name
    if parent_name and parent_name not in (".", ".."):
        return f"{parent_name}/{path.name}"
    if path.exists():
        resolved = path.resolve()
        if resolved.parent.name:
            return f"{resolved.parent.name}/{resolved.name}"
    return path.name


def _models_config_match(a: LLMModelConfig, b: LLMModelConfig) -> bool:
    """Return True when two `LLMModelConfig` instances have identical tensor shapes & topology."""
    return (
        int(a.vocab_size) == int(b.vocab_size)
        and int(a.d_model) == int(b.d_model)
        and int(a.n_heads) == int(b.n_heads)
        and int(a.effective_kv_heads) == int(b.effective_kv_heads)
        and int(a.n_layers) == int(b.n_layers)
        and int(a.n_loops) == int(b.n_loops)
        and int(a.ffn_extra_loops) == int(b.ffn_extra_loops)
        and int(a.d_ff) == int(b.d_ff)
        and a.ffn_type == b.ffn_type
        and a.norm_type == b.norm_type
        and a.pos_encoding == b.pos_encoding
        and bool(a.bias) == bool(b.bias)
        and bool(a.tie_embeddings) == bool(b.tie_embeddings)
        and bool(a.scale_embeddings) == bool(b.scale_embeddings)
    )


def _describe_model_config_mismatch(expected: LLMModelConfig, actual: LLMModelConfig) -> str:
    diffs: list[str] = []
    for attr in (
        "vocab_size",
        "d_model",
        "n_heads",
        "effective_kv_heads",
        "n_layers",
        "n_loops",
        "ffn_extra_loops",
        "d_ff",
        "ffn_type",
        "norm_type",
        "pos_encoding",
        "bias",
        "tie_embeddings",
        "scale_embeddings",
    ):
        v_exp = getattr(expected, attr)
        v_act = getattr(actual, attr)
        if v_exp != v_act:
            diffs.append(f"{attr}: expected {v_exp!r}, got {v_act!r}")
    return ", ".join(diffs) if diffs else "unknown model config mismatch"


def _peek_llm_checkpoint_header(path: Path) -> dict[str, Any]:
    """Read scalar header (`step`, `config`, `trainer_state`) from `data.pkl` without loading tensors."""
    try:
        reader: Any = cast(Any, torch._C.PyTorchFileReader(os.fspath(path)))
        meta_cache: dict[str, Any] = {}

        def _persistent_load_meta(pid: Any) -> Any:
            if not isinstance(pid, tuple) or len(pid) < 5:
                raise RuntimeError("Unexpected checkpoint storage tuple")
            storage_type, key, _location, numel = pid[1], pid[2], pid[3], pid[4]
            cached = meta_cache.get(key)
            if cached is not None:
                return cached
            dtype: torch.dtype = (
                torch.uint8 if storage_type is torch.UntypedStorage else storage_type.dtype
            )
            nbytes = int(numel) * int(dtype.itemsize)
            meta_u = torch.UntypedStorage(nbytes, device="meta")
            ts = torch.storage.TypedStorage(wrap_storage=meta_u, dtype=dtype, _internal=True)
            meta_cache[key] = ts
            return ts

        with torch.serialization.safe_globals([bytes]):
            unpickler: Any = _weights_only_unpickler.Unpickler(
                io.BytesIO(reader.get_record("data.pkl"))
            )
            unpickler.persistent_load = _persistent_load_meta
            try:
                payload: dict[str, Any] = unpickler.load()
            finally:
                unpickler.persistent_load = None

        raw_cfg = payload.get("config")
        parsed_cfg = (
            PolyglotLLMConfig.from_dict(raw_cfg) if isinstance(raw_cfg, dict) else None
        )
        raw_ts = payload.get("trainer_state")
        clean_ts = (
            {
                str(k): v
                for k, v in raw_ts.items()
                if v is None or isinstance(v, (bool, int, float, str))
            }
            if isinstance(raw_ts, dict)
            else {}
        )
        return {
            "step": int(payload.get("step", 0)),
            "config": parsed_cfg,
            "trainer_state": clean_ts,
        }
    except Exception:
        return {}


@torch.no_grad()
def _match_baseline_model_dtype_and_device(
    baseline_model: CausalTransformer,
    ref_model: nn.Module,
    *,
    device: torch.device,
) -> CausalTransformer:
    """Configure a freshly loaded `baseline_model` to match `ref_model`'s exact compute dtype & device."""
    unwrapped: Any = getattr(ref_model, "_orig_mod", ref_model)
    has_explicit_linear = any(
        isinstance(m, ExplicitLinear) for m in unwrapped.modules()
    )
    ref_params = list(unwrapped.parameters())
    first_float_p = next((p for p in ref_params if p.is_floating_point()), None)
    if (
        first_float_p is not None
        and first_float_p.dtype in (torch.bfloat16, torch.float16)
        and not has_explicit_linear
    ):
        baseline_model.to(device=device, dtype=first_float_p.dtype)
    else:
        baseline_model.to(device=device)

    ref_compute_dtype = getattr(unwrapped, "compute_dtype", None)
    if ref_compute_dtype is not None or has_explicit_linear:
        baseline_model.configure_compute_dtype(
            ref_compute_dtype,
            wrap_fp32_linears=has_explicit_linear,
        )

    baseline_model.requires_grad_(False)
    baseline_model.eval()
    return baseline_model


def _clone_messages_for_log(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deep-copy conversation message dicts (`role`, `content`) into clean JSON-serializable objects."""
    cloned: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", ""))
        raw_content = msg.get("content", "")
        if isinstance(raw_content, list):
            parts: list[Any] = []
            for p in raw_content:
                if isinstance(p, dict):
                    parts.append({str(k): v for k, v in p.items()})
                else:
                    parts.append(p)
            content: Any = parts
        elif isinstance(raw_content, dict):
            content = {str(k): v for k, v in raw_content.items()}
        else:
            content = raw_content
        cloned.append({"role": role, "content": content})
    return cloned


@torch.no_grad()
def _snapshot_frozen_baseline_model(
    raw_model: nn.Module,
    *,
    device: torch.device,
) -> nn.Module:
    """Create an inference-only frozen clone of `raw_model` on `device` in identical dtypes."""
    unwrapped: Any = getattr(raw_model, "_orig_mod", raw_model)
    if isinstance(unwrapped, CausalTransformer) and type(unwrapped) is CausalTransformer:
        baseline_model = CausalTransformer(unwrapped.cfg, _skip_init=True)
        raw_params = dict(unwrapped.named_parameters())
        for name, param in baseline_model.named_parameters():
            src_p = raw_params.get(name)
            if src_p is not None:
                param.data = param.data.to(device=device, dtype=src_p.dtype)
        if baseline_model.cfg.tie_embeddings:
            baseline_model.lm_head.weight = baseline_model.token_embedding.weight

        baseline_model.to(device=device)
        raw_buffers = dict(unwrapped.named_buffers())
        for b_name, _ in list(baseline_model.named_buffers()):
            src_b = raw_buffers.get(b_name)
            if src_b is not None:
                mod_path, _, attr = b_name.rpartition(".")
                submod = (
                    baseline_model.get_submodule(mod_path)
                    if mod_path
                    else baseline_model
                )
                setattr(
                    submod,
                    attr,
                    src_b.detach().to(device=device, dtype=src_b.dtype).clone(),
                )

        has_explicit_linear = any(
            isinstance(m, ExplicitLinear) for m in unwrapped.modules()
        )
        if unwrapped.compute_dtype is not None or has_explicit_linear:
            baseline_model.configure_compute_dtype(
                unwrapped.compute_dtype,
                wrap_fp32_linears=has_explicit_linear,
            )
            if unwrapped.rope is not None and baseline_model.rope is not None:
                baseline_model.rope._cache_dtype = unwrapped.rope._cache_dtype
                baseline_model.rope.max_seq_len = unwrapped.rope.max_seq_len
                baseline_model.rope.inv_freq = (
                    unwrapped.rope.inv_freq.detach().to(device=device).clone()
                )
                baseline_model.rope.cos_cached = (
                    unwrapped.rope.cos_cached.detach().to(device=device).clone()
                )
                baseline_model.rope.sin_cached = (
                    unwrapped.rope.sin_cached.detach().to(device=device).clone()
                )

        src_sd = {
            k: v.detach().to(device=device, dtype=v.dtype).clone()
            for k, v in clean_state_dict(unwrapped.state_dict()).items()
        }
        baseline_model.load_state_dict(src_sd, strict=True)
    else:
        saved_compiled = unwrapped.__dict__.pop("_compiled_static_step_fn", None)
        try:
            baseline_model = copy.deepcopy(unwrapped).to(device=device)
        finally:
            if saved_compiled is not None:
                unwrapped.__dict__["_compiled_static_step_fn"] = saved_compiled

    baseline_model.requires_grad_(False)
    baseline_model.eval()
    return baseline_model


class ChatOnlineTrainer:
    """Lazy-initialized Horizon-Free online trainer bound in-place to `LLMChatEngine`."""

    def __init__(
        self,
        engine: LLMChatEngine,
        *,
        checkpoint_path: str | Path | None = None,
        baseline_checkpoint_path: str | Path | None = None,
        train_log_path: str | Path | None = None,
        session_id: str | None = None,
        initial_step: int | None = None,
    ) -> None:
        self.engine: LLMChatEngine = engine
        self.checkpoint_path: Path | None = (
            Path(checkpoint_path) if checkpoint_path is not None else None
        )
        self.active_checkpoint_path: Path | None = self.checkpoint_path
        self.active_checkpoint_label: str = _format_checkpoint_label(self.checkpoint_path)
        self.baseline_checkpoint_path: Path | None = (
            Path(baseline_checkpoint_path)
            if baseline_checkpoint_path is not None
            else None
        )
        self.baseline_engine: LLMChatEngine | None = None

        cleaned_sess = str(session_id).strip() if session_id is not None else ""
        self.server_session_id: str = cleaned_sess or uuid.uuid4().hex[:12]

        self._initialized: bool = False
        self.cfg: PolyglotLLMConfig | None = None
        if train_log_path is not None:
            self.train_log_path: Path | None = Path(train_log_path)
        elif self.checkpoint_path is not None:
            self.train_log_path = (
                self._resolve_interactive_output_dir() / "online_train_log.jsonl"
            )
        else:
            self.train_log_path = None

        self._train_log_entries: list[dict[str, Any]] = []
        if self.train_log_path is not None and self.train_log_path.is_file():
            self._train_log_entries = self._read_log_entries_from_disk()
        self.optimizer: HybridMuonAdamW | None = None
        self._eff_optim_cfg: OptimConfig | None = None

        self._trainable_params: list[nn.Parameter] = []
        self._master_params: list[nn.Parameter] = []
        self._param_names: list[str] = []
        self._live_params_cpu: list[torch.Tensor] = []
        self._ema_shadow_fp32: list[torch.Tensor] = []
        self._muon_indices: list[int] = []
        self._adamw_indices: list[int] = []
        self._adamw_decay_indices: list[int] = []
        self._token_bytes: torch.Tensor | None = None

        self.checkpoint_step: int = int(initial_step or 0)
        self._loaded_online_step_offset: int = 0
        if self.checkpoint_path is not None and self.checkpoint_path.is_file():
            hdr = _peek_llm_checkpoint_header(self.checkpoint_path)
            if "step" in hdr:
                self.checkpoint_step = int(hdr["step"])
            ts_hdr = hdr.get("trainer_state")
            if isinstance(ts_hdr, dict):
                self._loaded_online_step_offset = int(
                    ts_hdr.get(
                        "online_train_step_count",
                        ts_hdr.get("interactive_train_steps", 0),
                    )
                    or 0
                )

        self.train_step_count: int = 0
        self.epoch: int = 1
        self.tokens_seen: int = 0
        self.supervised_tokens_trained: int = 0
        self.best_val_loss: float = float("inf")
        self.best_val_bpb: float = float("inf")
        self.best_core_metric: float = 0.0
        self.dataloader_state: dict[str, Any] | None = None
        self.ckpt_metrics: dict[str, Any] = {}
        self.trainer_state: dict[str, Any] = {}
        self.warmstarted_optimizer: bool = False
        self.has_ckpt_live_weights: bool = False

        self.carnot_state_c: float = 1.0
        self._carnot_muon_mult: float = 1.0
        self._carnot_adamw_mult: float = 1.0
        self.base_lr_muon: float = 0.0
        self.base_lr_adamw: float = 0.0

        self.homeo_muon_cap: float = 0.0
        self.homeo_adamw_cap: float = 0.0
        self._homeo_muon_wd_eff: float = 0.0
        self._homeo_adamw_wd_eff: float = 0.0
        self._last_ema_beta_eff: float = 0.995
        self._served_mode: WeightSyncMode = "live"

        # Single-level bounded (depth-1) Undo snapshot stored in host RAM
        self._undo_snapshot: dict[str, Any] | None = None

        # Auto-discover sibling base checkpoint when `-k` lives inside `<base_name>_interactive/`
        if self.baseline_checkpoint_path is None and self.checkpoint_path is not None:
            self.baseline_checkpoint_path = self._auto_discover_sibling_baseline(
                self.checkpoint_path
            )

        self.baseline_label: str = self.active_checkpoint_label
        self.baseline_step: int = int(self.checkpoint_step)
        if self.baseline_checkpoint_path is not None:
            if not self.baseline_checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Baseline checkpoint not found: {self.baseline_checkpoint_path}"
                )
            self._load_explicit_baseline_engine(self.baseline_checkpoint_path)

    def _auto_discover_sibling_baseline(self, ckpt_path: Path) -> Path | None:
        parent_dir = ckpt_path.parent
        if (not parent_dir.name or parent_dir.name in (".", "..")) and ckpt_path.exists():
            parent_dir = ckpt_path.resolve().parent
        parent_name = parent_dir.name
        suffix = "_interactive"
        if not (parent_name.endswith(suffix) and len(parent_name) > len(suffix)):
            return None

        base_name = parent_name[: -len(suffix)]
        sibling_dir = parent_dir.parent / base_name
        if not sibling_dir.is_dir():
            return None

        engine_mcfg = getattr(self.engine.model, "cfg", None)
        ckpt_resolved = ckpt_path.resolve() if ckpt_path.exists() else None

        for cand_name in ("best.pt", "latest.pt"):
            cand = sibling_dir / cand_name
            if not cand.is_file():
                continue
            if ckpt_resolved is not None and cand.resolve() == ckpt_resolved:
                continue
            hdr = _peek_llm_checkpoint_header(cand)
            cand_cfg = hdr.get("config")
            if isinstance(engine_mcfg, LLMModelConfig):
                if not (
                    isinstance(cand_cfg, PolyglotLLMConfig)
                    and _models_config_match(engine_mcfg, cand_cfg.model)
                ):
                    continue
            return cand
        return None

    def _load_explicit_baseline_engine(self, baseline_path: Path) -> None:
        with torch.inference_mode(False), torch.no_grad():
            baseline_model, base_cfg, base_meta = load_llm_checkpoint(
                baseline_path,
                device="cpu",
                include_optimizer=False,
            )
            engine_mcfg = getattr(self.engine.model, "cfg", None)
            if isinstance(engine_mcfg, LLMModelConfig) and not _models_config_match(
                engine_mcfg, base_cfg.model
            ):
                mismatch = _describe_model_config_mismatch(engine_mcfg, base_cfg.model)
                raise ValueError(
                    f"Baseline checkpoint {baseline_path} is incompatible with active model ({mismatch})."
                )
            _match_baseline_model_dtype_and_device(
                baseline_model,
                self.engine.model,
                device=self.engine.device,
            )
            self.baseline_engine = LLMChatEngine(
                baseline_model,
                self.engine.tokenizer,
                device=self.engine.device,
                precision=self.engine.precision,
                compile_decode=self.engine.compile_decode,
            )
            self.baseline_label = _format_checkpoint_label(baseline_path)
            self.baseline_step = int(base_meta.get("step", 0))

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def can_undo(self) -> bool:
        return self._undo_snapshot is not None

    @property
    def effective_step(self) -> int:
        return int(self.checkpoint_step) + int(self.train_step_count)

    @property
    def has_baseline_snapshot(self) -> bool:
        return self.baseline_engine is not None

    @property
    def steps_ahead_of_baseline(self) -> int:
        if not self.has_baseline_snapshot:
            return int(self.train_step_count)
        diff = int(self.effective_step) - int(self.baseline_step)
        if diff > 0:
            return max(int(self.train_step_count), diff)
        fallback_online = int(self._loaded_online_step_offset) + int(self.train_step_count)
        if (
            int(self.effective_step) == int(self.baseline_step)
            and self.active_checkpoint_label != self.baseline_label
            and fallback_online > 0
        ):
            return max(int(self.train_step_count), fallback_online)
        return max(0, int(self.train_step_count), diff)

    @property
    def has_distinct_baseline(self) -> bool:
        if not self.has_baseline_snapshot:
            return False
        if self.train_step_count > 0:
            return True
        if self.active_checkpoint_label != self.baseline_label:
            return True
        if (
            self.active_checkpoint_path is not None
            and self.baseline_checkpoint_path is not None
            and self.active_checkpoint_path.exists()
            and self.baseline_checkpoint_path.exists()
            and self.active_checkpoint_path.resolve() != self.baseline_checkpoint_path.resolve()
        ):
            return True
        return False

    @property
    def train_log_path_str(self) -> str | None:
        return str(self.train_log_path) if self.train_log_path is not None else None

    @property
    def train_log_entries_count(self) -> int:
        return len(self._train_log_entries)

    @property
    def entries(self) -> list[dict[str, Any]]:
        """Return a shallow copy of buffered online training log entries."""
        return list(self._train_log_entries)

    def get_baseline_engine(self) -> LLMChatEngine:
        """Return the frozen `W_0` baseline engine if snapshotted, else `self.engine` (at step 0)."""
        return self.baseline_engine if self.baseline_engine is not None else self.engine

    def ensure_baseline_snapshot(self) -> LLMChatEngine:
        """Lazily snapshot the initial untrained `engine.model` into `self.baseline_engine`."""
        if self.baseline_engine is None:
            with torch.inference_mode(False), torch.no_grad():
                frozen_model = _snapshot_frozen_baseline_model(
                    self.engine.model,
                    device=self.engine.device,
                )
                self.baseline_engine = LLMChatEngine(
                    frozen_model,
                    self.engine.tokenizer,
                    device=self.engine.device,
                    precision=self.engine.precision,
                    compile_decode=self.engine.compile_decode,
                )
                if self.baseline_checkpoint_path is None and self.checkpoint_path is not None:
                    self.baseline_checkpoint_path = self.checkpoint_path
                if not self.baseline_label:
                    self.baseline_label = self.active_checkpoint_label
                self.baseline_step = int(self.checkpoint_step)
        return self.baseline_engine

    def _format_session_id(self, conversation_id: str | None = None) -> str:
        conv_clean = str(conversation_id).strip() if conversation_id is not None else ""
        if conv_clean:
            return f"{self.server_session_id}:{conv_clean}"
        return self.server_session_id

    def _source_checkpoint_str(self) -> str | None:
        src = self.baseline_checkpoint_path or self.checkpoint_path
        return str(src) if src is not None else None

    def _read_log_entries_from_disk(self) -> list[dict[str, Any]]:
        if self.train_log_path is None or not self.train_log_path.is_file():
            return []
        parsed_entries: list[dict[str, Any]] = []
        with self.train_log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    item = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict):
                    parsed_entries.append(item)
        return parsed_entries

    def _append_train_log_event(self, entry: dict[str, Any]) -> None:
        self._train_log_entries.append(entry)
        if self.train_log_path is not None:
            self.train_log_path.parent.mkdir(parents=True, exist_ok=True)
            serialized = json.dumps(entry, ensure_ascii=False) + "\n"
            with self.train_log_path.open("a", encoding="utf-8") as fh:
                fh.write(serialized)
                fh.flush()

    def get_train_log(self, *, limit: int | None = None) -> dict[str, Any]:
        """Return structured online training ledger entries (from disk when persisted, else in-memory)."""
        if self.train_log_path is not None and self.train_log_path.is_file():
            all_entries = self._read_log_entries_from_disk()
            self._train_log_entries = list(all_entries)
        else:
            all_entries = list(self._train_log_entries)

        total_count = len(all_entries)
        if limit is not None and limit > 0 and total_count > limit:
            selected = all_entries[-limit:]
        else:
            selected = all_entries

        return {
            "status": "ok",
            "train_log_path": self.train_log_path_str,
            "count": total_count,
            "train_events": sum(1 for e in all_entries if e.get("event") == "train"),
            "entries": selected,
        }

    def export_train_log_jsonl_bytes(self) -> bytes:
        """Return raw `application/x-ndjson` bytes for `GET /chat/train_log.jsonl`."""
        if self.train_log_path is not None and self.train_log_path.is_file():
            return self.train_log_path.read_bytes()
        if not self._train_log_entries:
            return b""
        lines = "\n".join(
            json.dumps(e, ensure_ascii=False) for e in self._train_log_entries
        )
        return (lines + "\n").encode("utf-8")

    def _build_fallback_config(self) -> PolyglotLLMConfig:
        model = self.engine.model
        raw_mcfg = getattr(model, "cfg", None)
        if isinstance(raw_mcfg, LLMModelConfig):
            mcfg = raw_mcfg
        else:
            mcfg = LLMModelConfig(
                vocab_size=int(self.engine.tokenizer.vocab_size),
                max_seq_len=max(8, int(self.engine.max_seq_len)),
            )
        seq_len = max(8, min(int(mcfg.max_seq_len), int(self.engine.max_seq_len)))
        return PolyglotLLMConfig(
            model=mcfg,
            data=LLMDataConfig(seq_len=seq_len, buffer_size=8),
            optim=OptimConfig(
                muon_backend="custom",
                muon_ortho="polar_express",
                muon_weight_decay=0.0,
                adamw_weight_decay=0.0,
            ),
            training=LLMTrainingConfig(
                device=str(self.engine.device),
                precision=self.engine.precision,
                compile=False,
                device_batch_size=1,
                grad_accum_steps=1,
                ema_shadow_decay=0.995,
            ),
        )

    def _collect_unique_trainable_params(self) -> tuple[list[nn.Parameter], list[str]]:
        seen_ids: set[int] = set()
        trainable_params: list[nn.Parameter] = []
        param_names: list[str] = []
        for name, param in self.engine.model.named_parameters():
            if not param.requires_grad or id(param) in seen_ids:
                continue
            seen_ids.add(id(param))
            trainable_params.append(param)
            clean_name = (
                name[len("_orig_mod.") :] if name.startswith("_orig_mod.") else name
            )
            param_names.append(clean_name)
        if not trainable_params:
            raise ValueError("Model has no trainable parameters.")
        return trainable_params, param_names

    def _configure_optimizer_and_states(
        self,
        ckpt_cfg: PolyglotLLMConfig | None,
        ckpt_meta: dict[str, Any] | None,
        *,
        plastic_live_sd: dict[str, torch.Tensor] | None = None,
        served_mode: WeightSyncMode = "live",
        trust_ckpt_ema: bool = False,
    ) -> None:
        model = self.engine.model
        device = self.engine.device
        trainable_params, param_names = self._collect_unique_trainable_params()

        opt_sd: dict[str, Any] | None = None
        raw_ema_list: list[torch.Tensor] | None = None
        raw_live_sd: dict[str, Any] | None = None
        self.warmstarted_optimizer = False
        self.has_ckpt_live_weights = False

        if ckpt_cfg is not None and ckpt_meta is not None:
            self.cfg = ckpt_cfg
            self.checkpoint_step = int(ckpt_meta.get("step", 0))
            self.epoch = int(ckpt_meta.get("epoch", 1))
            self.tokens_seen = int(ckpt_meta.get("tokens_seen", 0))
            self.best_val_loss = float(ckpt_meta.get("best_val_loss", float("inf")))
            self.best_val_bpb = float(ckpt_meta.get("best_val_bpb", float("inf")))
            self.best_core_metric = float(ckpt_meta.get("best_core_metric", 0.0))
            raw_dl = ckpt_meta.get("dataloader_state")
            self.dataloader_state = dict(raw_dl) if isinstance(raw_dl, dict) else None
            raw_metrics = ckpt_meta.get("metrics")
            self.ckpt_metrics = dict(raw_metrics) if isinstance(raw_metrics, dict) else {}
            raw_ts = ckpt_meta.get("trainer_state")
            self.trainer_state = dict(raw_ts) if isinstance(raw_ts, dict) else {}
            self._loaded_online_step_offset = int(
                self.trainer_state.get(
                    "online_train_step_count",
                    self.trainer_state.get("interactive_train_steps", 0),
                )
                or 0
            )

            if isinstance(ckpt_meta.get("optimizer_state_dict"), dict):
                opt_sd = ckpt_meta["optimizer_state_dict"]
            if isinstance(ckpt_meta.get("ema_shadow_fp32"), list):
                raw_ema_list = ckpt_meta["ema_shadow_fp32"]
            if isinstance(ckpt_meta.get("live_model_state_dict"), dict):
                raw_live_sd = clean_state_dict(ckpt_meta["live_model_state_dict"])
                self.has_ckpt_live_weights = bool(raw_live_sd)
        else:
            self.cfg = self._build_fallback_config()
            self.trainer_state = {}
            self.ckpt_metrics = {}
            self._loaded_online_step_offset = 0

        assert self.cfg is not None
        cfg = self.cfg

        has_reduced_prec = any(
            p.dtype in (torch.bfloat16, torch.float16) for p in trainable_params
        )
        eff_optim_cfg = dc_replace(
            cfg.optim,
            muon_lr=float(cfg.effective_muon_lr),
            adamw_lr=float(cfg.effective_adamw_lr),
            muon_torch_beta=float(cfg.effective_muon_torch_beta),
            muon_momentum=float(cfg.effective_muon_momentum),
            muon_beta2=float(cfg.effective_muon_beta2),
            adamw_betas=cfg.effective_adamw_betas,
        )
        # Set compile_muon=False for instant interactive 1-step responsiveness without a 60s compile stall.
        optimizer = HybridMuonAdamW(
            model,
            eff_optim_cfg,
            compile_muon=False,
            fp32_master_weights=has_reduced_prec,
        )

        master_params = list(optimizer.master_params)
        if plastic_live_sd is not None and optimizer.uses_fp32_master:
            with torch.no_grad():
                for p_name, m_p in zip(param_names, master_params, strict=True):
                    if p_name in plastic_live_sd:
                        m_p.data.copy_(
                            plastic_live_sd[p_name].to(device=m_p.device, dtype=m_p.dtype)
                        )

        if opt_sd is not None:
            optimizer.load_state_dict(opt_sd)
            self.warmstarted_optimizer = True

        master_id_to_idx = {id(p): i for i, p in enumerate(master_params)}
        self._muon_indices = [
            master_id_to_idx[id(p)]
            for p in optimizer.routing.muon_params
            if id(p) in master_id_to_idx
        ]
        self._adamw_decay_indices = [
            master_id_to_idx[id(p)]
            for p in optimizer.routing.adamw_decay_params
            if id(p) in master_id_to_idx
        ]
        muon_idx_set = set(self._muon_indices)
        self._adamw_indices = [
            i for i in range(len(master_params)) if i not in muon_idx_set
        ]

        self._trainable_params = trainable_params
        self._master_params = master_params
        self._param_names = param_names
        if plastic_live_sd is not None and served_mode != "live":
            self._live_params_cpu = [
                plastic_live_sd[p_name].detach().cpu().to(dtype=m_p.dtype).clone()
                if p_name in plastic_live_sd
                else m_p.detach().cpu().clone()
                for p_name, m_p in zip(param_names, master_params, strict=True)
            ]
        else:
            self._live_params_cpu = [p.detach().cpu().clone() for p in master_params]

        ema_shadow: list[torch.Tensor] = []
        can_use_ckpt_ema = (
            raw_ema_list is not None
            and len(raw_ema_list) == len(master_params)
            and all(
                isinstance(t, torch.Tensor) and t.shape == p.shape
                for t, p in zip(raw_ema_list, master_params, strict=True)
            )
        )
        for idx, (p_name, m_p) in enumerate(zip(param_names, master_params, strict=True)):
            live_fp32_cpu = m_p.detach().cpu().to(dtype=torch.float32)
            if can_use_ckpt_ema:
                assert raw_ema_list is not None
                cand = raw_ema_list[idx].detach().cpu().to(dtype=torch.float32)
                if trust_ckpt_ema:
                    ema_shadow.append(cand.clone())
                    continue
                # Use checkpoint FP32 shadow directly when engine.model was not externally mutated
                matches_ema = float((cand - live_fp32_cpu).abs().max().item()) <= 2e-2
                matches_live = (
                    raw_live_sd is not None
                    and p_name in raw_live_sd
                    and float(
                        (
                            raw_live_sd[p_name].detach().cpu().to(dtype=torch.float32)
                            - live_fp32_cpu
                        )
                        .abs()
                        .max()
                        .item()
                    )
                    <= 2e-2
                )
                if matches_ema or matches_live:
                    ema_shadow.append(cand.clone())
                    continue
            ema_shadow.append(live_fp32_cpu.clone())
        self._ema_shadow_fp32 = ema_shadow

        # Resolve Law-12 Homeostatic Sphere-Cap ceilings
        init_m_frob = _compute_group_frob_norm(optimizer.routing.muon_params)
        init_a_frob = _compute_group_frob_norm(optimizer.routing.adamw_decay_params)

        if self.trainer_state.get("homeo_muon_cap") is not None:
            self.homeo_muon_cap = max(0.0, float(self.trainer_state["homeo_muon_cap"]))
        elif float(cfg.training.homeostatic_muon_norm) > 0.0:
            self.homeo_muon_cap = float(cfg.training.homeostatic_muon_norm)
        elif float(cfg.training.homeostatic_muon_norm) < 0.0:
            ref_m = self.trainer_state.get(
                "init_muon_frob", self.trainer_state.get("init_muon_norm")
            )
            base_m = float(ref_m) if ref_m is not None else init_m_frob
            self.homeo_muon_cap = abs(float(cfg.training.homeostatic_muon_norm)) * base_m
        else:
            self.homeo_muon_cap = 0.0

        if self.trainer_state.get("homeo_adamw_cap") is not None:
            self.homeo_adamw_cap = max(0.0, float(self.trainer_state["homeo_adamw_cap"]))
        elif float(cfg.training.homeostatic_adamw_norm) > 0.0:
            self.homeo_adamw_cap = float(cfg.training.homeostatic_adamw_norm)
        elif float(cfg.training.homeostatic_adamw_norm) < 0.0:
            ref_a = self.trainer_state.get(
                "init_adamw_frob", self.trainer_state.get("init_adamw_norm")
            )
            base_a = float(ref_a) if ref_a is not None else init_a_frob
            self.homeo_adamw_cap = abs(float(cfg.training.homeostatic_adamw_norm)) * base_a
        else:
            self.homeo_adamw_cap = 0.0

        self._homeo_muon_wd_eff = float(
            self.trainer_state.get("homeo_muon_wd_eff", 0.0) or 0.0
        )
        self._homeo_adamw_wd_eff = float(
            self.trainer_state.get("homeo_adamw_wd_eff", 0.0) or 0.0
        )

        # Resolve Horizon-Free Carnot / Base Learning Rates
        if bool(cfg.training.carnot_control):
            self.carnot_state_c = _extract_carnot_c(
                cfg, self.trainer_state, self.ckpt_metrics
            )
            self._carnot_muon_mult, self._carnot_adamw_mult = compute_carnot_multipliers(
                cfg, self.carnot_state_c
            )
        else:
            self.carnot_state_c = float(
                self.trainer_state.get(
                    "carnot_state_c", self.trainer_state.get("carnot_c", 1.0)
                )
                or 1.0
            )
            self._carnot_muon_mult = 1.0
            self._carnot_adamw_mult = 1.0

        self.base_lr_muon = float(cfg.effective_muon_lr) * self._carnot_muon_mult
        self.base_lr_adamw = float(cfg.effective_adamw_lr) * self._carnot_adamw_mult

        raw_ema_decay = float(cfg.effective_ema_shadow_decay)
        self._last_ema_beta_eff = (
            raw_ema_decay if 0.0 < raw_ema_decay < 1.0 else 0.995
        )

        optimizer.set_lr_multipliers(
            muon_mult=self._carnot_muon_mult,
            adamw_mult=self._carnot_adamw_mult,
        )
        optimizer.set_torch_carnot_c(
            self.carnot_state_c if bool(cfg.training.carnot_control) else 0.0
        )

        self._token_bytes = self.engine.tokenizer.compute_token_bytes(device)
        self._eff_optim_cfg = eff_optim_cfg
        self.optimizer = optimizer
        self._served_mode = served_mode
        self._initialized = True

    def ensure_initialized(self) -> None:
        """Lazily load optimizer state, EMA Belay shadow, Law-12 caps, and Carnot LRs."""
        if self._initialized:
            return

        _ = self._collect_unique_trainable_params()

        # Snapshot frozen untrained baseline engine (`W_0`) lazily before any optimizer setup/step.
        self.ensure_baseline_snapshot()

        ckpt_for_init = self.active_checkpoint_path or self.checkpoint_path
        ckpt_cfg: PolyglotLLMConfig | None = None
        ckpt_meta: dict[str, Any] | None = None
        if ckpt_for_init is not None and ckpt_for_init.is_file():
            loaded_model, ckpt_cfg, ckpt_meta = load_llm_checkpoint(
                ckpt_for_init,
                device="cpu",
                include_optimizer=True,
            )
            del loaded_model

        self._configure_optimizer_and_states(
            ckpt_cfg,
            ckpt_meta,
            plastic_live_sd=None,
            served_mode="live",
            trust_ckpt_ema=False,
        )

    def _normalize_target_message_indices(
        self,
        target_message_indices: Sequence[int] | None,
        num_messages: int,
    ) -> list[int] | None:
        """Validate, deduplicate, and sort 0-based `target_message_indices`."""
        if target_message_indices is None:
            return None
        if isinstance(target_message_indices, (str, bytes)) or not isinstance(
            target_message_indices, Sequence
        ):
            raise ValueError(
                "target_message_indices must be a list of integer message indices."
            )
        if len(target_message_indices) == 0:
            raise ValueError(
                "target_message_indices cannot be empty (unmask at least one turn)."
            )
        cleaned: list[int] = []
        for raw_idx in target_message_indices:
            if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                raise ValueError(
                    f"Each index in target_message_indices must be an int, got {raw_idx!r}."
                )
            if raw_idx < 0 or raw_idx >= num_messages:
                raise ValueError(
                    f"target_message_indices index {raw_idx} out of range [0, {max(0, num_messages - 1)}]."
                )
            cleaned.append(int(raw_idx))
        return sorted(set(cleaned))

    def prepare_conversation_tensors(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        system: str | None = None,
        train_all_tokens: bool = False,
        target_message_indices: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """Render `messages` into `(input_ids, labels, supervised_tokens, total_tokens)`.

        When `target_message_indices` is provided (0-based indices into `messages`), all earlier
        and non-selected turns remain in `input_ids` as causal conditioning context (`labels = -1`),
        turns strictly after `max(target_message_indices)` are causally sliced off, and cross-entropy
        loss supervises ONLY the selected turn(s).
        """
        raw_messages = [dict(m) for m in messages if isinstance(m, dict)]
        sys_txt = str(system or "").strip()
        if not raw_messages and not sys_txt:
            raise ValueError("Conversation must contain at least one message.")

        selected_indices = self._normalize_target_message_indices(
            target_message_indices, len(raw_messages)
        )
        max_tokens = int(self.engine.max_seq_len) + 1

        if selected_indices is None:
            if sys_txt and (not raw_messages or raw_messages[0].get("role") != "system"):
                conv_messages = [{"role": "system", "content": sys_txt}, *raw_messages]
            else:
                conv_messages = raw_messages

            if not conv_messages:
                raise ValueError("Conversation must contain at least one message.")

            ids, mask = self.engine.tokenizer.render_conversation(
                {"messages": conv_messages},
                max_tokens=max_tokens,
            )
            if len(ids) < 2:
                raise ValueError("Conversation is too short to form prediction targets.")

            target_ids = ids[1:]
            target_mask = [1] * len(target_ids) if train_all_tokens else mask[1:]
        else:
            max_target_idx = selected_indices[-1]
            active_raw = raw_messages[: max_target_idx + 1]
            prepended_system = bool(
                sys_txt and (not active_raw or active_raw[0].get("role") != "system")
            )
            conv_messages = (
                [{"role": "system", "content": sys_txt}, *active_raw]
                if prepended_system
                else list(active_raw)
            )
            if not conv_messages:
                raise ValueError("Conversation must contain at least one message.")

            full_ids, full_asst_mask = self.engine.tokenizer.render_conversation(
                {"messages": conv_messages},
                max_tokens=0,
            )
            if len(full_ids) < 2:
                raise ValueError("Conversation is too short to form prediction targets.")

            spans: list[tuple[int, int]] = []
            if prepended_system:
                prev_end = 1
                for orig_idx in range(len(active_raw)):
                    if orig_idx == len(active_raw) - 1:
                        end_pos = len(full_ids)
                    else:
                        prefix_ids, _ = self.engine.tokenizer.render_conversation(
                            {"messages": conv_messages[: orig_idx + 2]},
                            max_tokens=0,
                        )
                        end_pos = len(prefix_ids)
                    spans.append((prev_end, end_pos))
                    prev_end = end_pos
            elif active_raw[0].get("role") == "system":
                prefix_1_ids = (
                    full_ids
                    if len(active_raw) == 2
                    else self.engine.tokenizer.render_conversation(
                        {"messages": conv_messages[:2]},
                        max_tokens=0,
                    )[0]
                )
                sys_toks_est = 1 + len(
                    self.engine.tokenizer.enc.encode_ordinary(
                        f"{active_raw[0].get('content', '')}\n\n"
                    )
                )
                split_pos = min(len(prefix_1_ids), 1 + sys_toks_est)
                spans.append((1, split_pos))
                spans.append((split_pos, len(prefix_1_ids)))
                prev_end = len(prefix_1_ids)
                for orig_idx in range(2, len(active_raw)):
                    if orig_idx == len(active_raw) - 1:
                        end_pos = len(full_ids)
                    else:
                        prefix_ids, _ = self.engine.tokenizer.render_conversation(
                            {"messages": conv_messages[: orig_idx + 1]},
                            max_tokens=0,
                        )
                        end_pos = len(prefix_ids)
                    spans.append((prev_end, end_pos))
                    prev_end = end_pos
            else:
                prev_end = 1
                for orig_idx in range(len(active_raw)):
                    if orig_idx == len(active_raw) - 1:
                        end_pos = len(full_ids)
                    else:
                        prefix_ids, _ = self.engine.tokenizer.render_conversation(
                            {"messages": conv_messages[: orig_idx + 1]},
                            max_tokens=0,
                        )
                        end_pos = len(prefix_ids)
                    spans.append((prev_end, end_pos))
                    prev_end = end_pos

            selected_set = set(selected_indices)
            per_token_mask = [0] * len(full_ids)
            for orig_idx, (s_pos, e_pos) in enumerate(spans):
                if orig_idx not in selected_set:
                    continue
                if train_all_tokens:
                    start_sup = s_pos + 1 if (e_pos - s_pos) > 1 else s_pos
                    for pos in range(start_sup, e_pos):
                        per_token_mask[pos] = 1
                else:
                    for pos in range(s_pos, e_pos):
                        per_token_mask[pos] = full_asst_mask[pos]

            if max_tokens > 0 and len(full_ids) > max_tokens:
                if sum(per_token_mask[1:max_tokens]) > 0:
                    ids = full_ids[:max_tokens]
                    mask = per_token_mask[:max_tokens]
                else:
                    keep_tail = max_tokens - 1
                    ids = [full_ids[0], *full_ids[-keep_tail:]]
                    mask = [0, *per_token_mask[-keep_tail:]]
            else:
                ids = full_ids
                mask = per_token_mask

            target_ids = ids[1:]
            target_mask = mask[1:]

        supervised_tokens = int(sum(1 for m in target_mask if m == 1))
        if supervised_tokens <= 0:
            if selected_indices is not None:
                raise ValueError(
                    "Selected turn(s) contain 0 supervised assistant tokens "
                    "(unmask an assistant reply, or set Target to 'All turns')."
                )
            raise ValueError(
                "Conversation needs at least one assistant reply to train on."
            )

        device = self.engine.device
        input_ids = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        labels = torch.tensor(
            [[tok if m == 1 else -1 for tok, m in zip(target_ids, target_mask, strict=True)]],
            dtype=torch.long,
            device=device,
        )
        return input_ids, labels, supervised_tokens, len(ids)

    def _forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        model = self.engine.model
        amp_ctx = get_autocast_context(
            self.engine.device,
            self.engine.precision,
            enabled=not _model_uses_explicit_dtype(model, self.engine.precision),
        )
        with amp_ctx:
            out = model(input_ids)
        logits = out.logits if hasattr(out, "logits") else out
        if not isinstance(logits, torch.Tensor):
            raise TypeError(
                f"Expected model forward to return Tensor or CausalLMOutput, got {type(out).__name__}"
            )
        return logits

    @torch.no_grad()
    def _evaluate_loss_and_bpb(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[float, float]:
        model = self.engine.model
        was_training = bool(getattr(model, "training", False))
        if was_training:
            model.eval()
        try:
            logits = self._forward_logits(input_ids)
            flat_logits = logits.float().reshape(-1, logits.size(-1))
            flat_labels = labels.reshape(-1)
            valid_mask = flat_labels != -1
            valid_count = int(valid_mask.sum().item())
            if valid_count <= 0:
                return 0.0, 0.0

            per_tok = F.cross_entropy(
                flat_logits,
                flat_labels,
                ignore_index=-1,
                reduction="none",
            )
            valid_losses = per_tok[valid_mask]
            nll = float(valid_losses.mean().item())

            if self._token_bytes is None or self._token_bytes.device != flat_labels.device:
                self._token_bytes = self.engine.tokenizer.compute_token_bytes(
                    flat_labels.device
                )
            valid_targets = flat_labels[valid_mask]
            tok_bytes = self._token_bytes[valid_targets]
            counted_bytes = int(tok_bytes.sum().item())
            if counted_bytes > 0:
                counted_nats = float(valid_losses[tok_bytes > 0].sum().item())
                bpb = counted_nats / (_LN2 * float(counted_bytes))
            else:
                bpb = nll / _LN2
            return nll, bpb
        finally:
            if was_training:
                model.train()

    @torch.no_grad()
    def evaluate_conversation(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        system: str | None = None,
        train_all_tokens: bool = False,
        target_message_indices: Sequence[int] | None = None,
    ) -> tuple[float, float]:
        """Compute `(loss, bpb)` on `engine.model` without initializing optimizer buffers."""
        with torch.inference_mode(False):
            input_ids, labels, _, _ = self.prepare_conversation_tensors(
                messages,
                system=system,
                train_all_tokens=train_all_tokens,
                target_message_indices=target_message_indices,
            )
            return self._evaluate_loss_and_bpb(input_ids, labels)

    def _capture_undo_snapshot(self, *, include_optimizer_state: bool = False) -> None:
        """Capture bounded depth-1 CPU weight snapshot (`< 900 MB` at 235M) before mutating weights."""
        if not self._initialized or self.optimizer is None:
            trainable_params, _ = self._collect_unique_trainable_params()
            served_cpu = [p.detach().cpu().clone() for p in trainable_params]
            self._undo_snapshot = {
                "served_cpu": served_cpu,
                "live_cpu": served_cpu,
                "ema_cpu": [t.to(dtype=torch.float32).clone() for t in served_cpu],
                "served_mode": self._served_mode,
                "checkpoint_step": int(self.checkpoint_step),
                "active_checkpoint_path": self.active_checkpoint_path,
                "active_checkpoint_label": self.active_checkpoint_label,
                "loaded_online_step_offset": int(self._loaded_online_step_offset),
                "train_step_count": int(self.train_step_count),
                "tokens_seen": int(self.tokens_seen),
                "supervised_tokens_trained": int(self.supervised_tokens_trained),
                "homeo_muon_wd_eff": float(self._homeo_muon_wd_eff),
                "homeo_adamw_wd_eff": float(self._homeo_adamw_wd_eff),
                "last_ema_beta_eff": float(self._last_ema_beta_eff),
                "invalidate_optimizer_on_undo": True,
            }
            return

        served_cpu = [p.detach().cpu().clone() for p in self._trainable_params]
        if (
            self._served_mode == "live"
            and not self.optimizer.uses_fp32_master
            and len(self._live_params_cpu) == len(served_cpu)
        ):
            # Share immutable pre-step CPU tensor refs when served == live to halve host RAM footprint
            live_cpu = served_cpu
        else:
            live_cpu = [t.clone() for t in self._live_params_cpu]

        ema_cpu = [t.clone() for t in self._ema_shadow_fp32]
        snap: dict[str, Any] = {
            "served_cpu": served_cpu,
            "live_cpu": live_cpu,
            "ema_cpu": ema_cpu,
            "served_mode": self._served_mode,
            "checkpoint_step": int(self.checkpoint_step),
            "active_checkpoint_path": self.active_checkpoint_path,
            "active_checkpoint_label": self.active_checkpoint_label,
            "loaded_online_step_offset": int(self._loaded_online_step_offset),
            "train_step_count": int(self.train_step_count),
            "tokens_seen": int(self.tokens_seen),
            "supervised_tokens_trained": int(self.supervised_tokens_trained),
            "homeo_muon_wd_eff": float(self._homeo_muon_wd_eff),
            "homeo_adamw_wd_eff": float(self._homeo_adamw_wd_eff),
            "last_ema_beta_eff": float(self._last_ema_beta_eff),
            "invalidate_optimizer_on_undo": False,
        }
        if include_optimizer_state:
            snap["opt_sd_cpu"] = copy.deepcopy(self.optimizer.state_dict(cpu=True))
            snap["cfg"] = copy.deepcopy(self.cfg)
            snap["trainer_state"] = dict(self.trainer_state)
            snap["ckpt_metrics"] = dict(self.ckpt_metrics)
            snap["epoch"] = int(self.epoch)
            snap["best_val_loss"] = float(self.best_val_loss)
            snap["best_val_bpb"] = float(self.best_val_bpb)
            snap["best_core_metric"] = float(self.best_core_metric)
            snap["dataloader_state"] = (
                dict(self.dataloader_state)
                if isinstance(self.dataloader_state, dict)
                else None
            )
            snap["warmstarted_optimizer"] = bool(self.warmstarted_optimizer)
        self._undo_snapshot = snap

    @torch.no_grad()
    def _apply_post_step_hooks(self, *, lr_m: float, lr_a: float) -> None:
        """Apply Law-12 Homeostatic Sphere-Cap WD, Elastic Belay pull, and FP32 EMA update."""
        assert self.cfg is not None and self.optimizer is not None
        tcfg = self.cfg.training
        gain = float(tcfg.homeostatic_wd_gain)

        if self.homeo_muon_cap > 0.0 and lr_m > 0.0 and self.optimizer.routing.muon_params:
            m_frob = _compute_group_frob_norm(self.optimizer.routing.muon_params)
            wd_m = max(0.0, (m_frob / self.homeo_muon_cap) - 1.0) * gain
            self._homeo_muon_wd_eff = wd_m
            if wd_m > 0.0:
                mul_m = max(0.5, 1.0 - lr_m * wd_m)
                torch._foreach_mul_(self.optimizer.routing.muon_params, mul_m)
        else:
            self._homeo_muon_wd_eff = 0.0

        if (
            self.homeo_adamw_cap > 0.0
            and lr_a > 0.0
            and self.optimizer.routing.adamw_decay_params
        ):
            a_frob = _compute_group_frob_norm(self.optimizer.routing.adamw_decay_params)
            wd_a = max(0.0, (a_frob / self.homeo_adamw_cap) - 1.0) * gain
            self._homeo_adamw_wd_eff = wd_a
            if wd_a > 0.0:
                mul_a = max(0.5, 1.0 - lr_a * wd_a)
                torch._foreach_mul_(self.optimizer.routing.adamw_decay_params, mul_a)
        else:
            self._homeo_adamw_wd_eff = 0.0

        pull = float(tcfg.ema_elastic_pull)
        if pull > 0.0 and float(tcfg.ema_shadow_decay) > 0.0:
            pull_m = min(1.0, lr_m * pull) if lr_m > 0.0 else 0.0
            pull_a = min(1.0, lr_a * pull) if lr_a > 0.0 else 0.0
            if pull_m > 0.0:
                for idx in self._muon_indices:
                    p = self._master_params[idx]
                    shad = self._ema_shadow_fp32[idx].to(device=p.device, dtype=p.dtype)
                    p.data.lerp_(shad, pull_m)
            if pull_a > 0.0:
                for idx in self._adamw_indices:
                    p = self._master_params[idx]
                    shad = self._ema_shadow_fp32[idx].to(device=p.device, dtype=p.dtype)
                    p.data.lerp_(shad, pull_a)

        raw_beta = float(self.cfg.effective_ema_shadow_decay)
        beta = raw_beta if 0.0 < raw_beta < 1.0 else 0.995
        self._last_ema_beta_eff = beta
        one_minus_beta = 1.0 - beta
        for idx, m_p in enumerate(self._master_params):
            live_cpu_fp32 = m_p.detach().to(device="cpu", dtype=torch.float32)
            self._ema_shadow_fp32[idx].lerp_(live_cpu_fp32, one_minus_beta)

    def _prepare_candidate_tensors_batch(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        system: str | None = None,
        train_all_tokens: bool = False,
        selected_indices: list[int] | None = None,
        target_turn_candidates: Sequence[Any] | None = None,
    ) -> tuple[
        list[tuple[torch.Tensor, torch.Tensor]],
        int,
        int,
        list[int] | None,
        list[Any] | None,
    ]:
        """Prepare 1 or `M` `(input_ids, labels)` pairs for single-path or multi-candidate fan-out training."""
        if target_turn_candidates is None:
            inp, lbl, sup_tok, tot_tok = self.prepare_conversation_tensors(
                messages,
                system=system,
                train_all_tokens=bool(train_all_tokens),
                target_message_indices=selected_indices,
            )
            return [(inp, lbl)], sup_tok, tot_tok, selected_indices, None

        if isinstance(target_turn_candidates, (str, bytes)) or not isinstance(
            target_turn_candidates, Sequence
        ):
            raise ValueError(
                "target_turn_candidates must be a list of 1..16 assistant candidate replies."
            )
        if not (1 <= len(target_turn_candidates) <= 16):
            raise ValueError(
                f"target_turn_candidates count must be in [1, 16], got {len(target_turn_candidates)}."
            )

        raw_messages = [dict(m) for m in messages if isinstance(m, dict)]
        if not raw_messages:
            raise ValueError("Conversation must contain at least one message.")

        if selected_indices is not None:
            if len(selected_indices) != 1:
                raise ValueError(
                    "target_turn_candidates requires targeting a single message index."
                )
            cand_turn_idx = selected_indices[0]
        else:
            asst_indices = [
                i for i, m in enumerate(raw_messages) if m.get("role") == "assistant"
            ]
            if not asst_indices:
                raise ValueError(
                    "Conversation needs an assistant turn index for target_turn_candidates."
                )
            cand_turn_idx = asst_indices[-1]
            selected_indices = [cand_turn_idx]

        prefix_msgs = [dict(m) for m in raw_messages[:cand_turn_idx]]
        target_role = str(raw_messages[cand_turn_idx].get("role") or "assistant")
        batch_tensors: list[tuple[torch.Tensor, torch.Tensor]] = []
        cleaned_candidates: list[Any] = []
        sup_sum = 0
        tot_sum = 0

        for c_idx, raw_cand in enumerate(target_turn_candidates):
            if isinstance(raw_cand, dict) and "content" in raw_cand:
                cand_content = raw_cand["content"]
            else:
                cand_content = raw_cand
            if not isinstance(cand_content, (str, list)):
                raise ValueError(
                    f"Candidate #{c_idx + 1} must be a string or tool-parts list."
                )
            cloned_cand = _clone_messages_for_log(
                [{"role": target_role, "content": cand_content}]
            )[0]["content"]
            cand_conv = [*prefix_msgs, {"role": target_role, "content": cloned_cand}]
            inp_m, lbl_m, sup_m, tot_m = self.prepare_conversation_tensors(
                cand_conv,
                system=system,
                train_all_tokens=bool(train_all_tokens),
                target_message_indices=[cand_turn_idx],
            )
            batch_tensors.append((inp_m, lbl_m))
            cleaned_candidates.append(cloned_cand)
            sup_sum += int(sup_m)
            tot_sum += int(tot_m)

        return batch_tensors, sup_sum, tot_sum, selected_indices, cleaned_candidates

    @torch.no_grad()
    def _evaluate_batch_loss_and_bpb(
        self,
        batch_tensors: Sequence[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[float, float]:
        if len(batch_tensors) == 1:
            return self._evaluate_loss_and_bpb(batch_tensors[0][0], batch_tensors[0][1])
        loss_acc = 0.0
        bpb_acc = 0.0
        for inp_m, lbl_m in batch_tensors:
            l_m, b_m = self._evaluate_loss_and_bpb(inp_m, lbl_m)
            loss_acc += l_m
            bpb_acc += b_m
        inv_n = 1.0 / float(len(batch_tensors))
        return loss_acc * inv_n, bpb_acc * inv_n

    def train_conversation(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        system: str | None = None,
        steps: int = 1,
        lr_scale: float = 1.0,
        readout_lr_scale: float = 1.0,
        enforce_law8_readout_cap: bool = True,
        train_all_tokens: bool = False,
        target_message_indices: Sequence[int] | None = None,
        target_turn_candidates: Sequence[Any] | None = None,
        weight_sync: str = "live",
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        """Run `steps` Horizon-Free online update(s) in-place on `engine.model`."""
        t0 = time.perf_counter()

        if isinstance(steps, bool) or not isinstance(steps, int) or not (1 <= steps <= 16):
            raise ValueError(f"steps must be an integer in [1, 16], got {steps!r}.")
        try:
            lr_scale_f = float(lr_scale)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"lr_scale must be a float in [0.05, 5.0], got {lr_scale!r}.") from exc
        if not math.isfinite(lr_scale_f) or not (0.05 <= lr_scale_f <= 5.0):
            raise ValueError(f"lr_scale must be within [0.05, 5.0], got {lr_scale_f!r}.")
        if isinstance(readout_lr_scale, bool):
            raise ValueError("readout_lr_scale must be a float in [0.0, 5.0].")
        try:
            readout_lr_scale_f = float(readout_lr_scale)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"readout_lr_scale must be a float in [0.0, 5.0], got {readout_lr_scale!r}."
            ) from exc
        if not math.isfinite(readout_lr_scale_f) or not (0.0 <= readout_lr_scale_f <= 5.0):
            raise ValueError(
                f"readout_lr_scale must be within [0.0, 5.0], got {readout_lr_scale_f!r}."
            )
        sync_mode = str(weight_sync).strip().lower()
        if sync_mode not in ("live", "ema"):
            raise ValueError(
                f"weight_sync must be 'live' or 'ema', got {weight_sync!r}."
            )

        clean_system = str(system or "").strip()
        logged_messages = _clone_messages_for_log(messages)
        selected_indices = self._normalize_target_message_indices(
            target_message_indices, len(logged_messages)
        )

        with torch.inference_mode(False), torch.enable_grad():
            (
                batch_tensors,
                supervised_tokens,
                total_tokens,
                selected_indices,
                cleaned_candidates,
            ) = self._prepare_candidate_tensors_batch(
                messages,
                system=system,
                train_all_tokens=bool(train_all_tokens),
                selected_indices=selected_indices,
                target_turn_candidates=target_turn_candidates,
            )
            supervised_turn_numbers = (
                [idx + 1 for idx in selected_indices]
                if selected_indices is not None
                else None
            )
            candidate_count = len(batch_tensors)
            self.ensure_initialized()
            assert self.cfg is not None and self.optimizer is not None

            model = self.engine.model

            # 1. Measure exact pre-step served loss & capture depth-1 Undo snapshot
            loss_before, bpb_before = self._evaluate_batch_loss_and_bpb(batch_tensors)
            self._capture_undo_snapshot()

            # 2. If `engine.model` currently serves EMA weights from a prior `weight_sync='ema'`
            #    step, restore plastic `W_live` into `master_params` / `engine.model` before stepping.
            if self._served_mode != "live":
                with torch.no_grad():
                    for m_p, live_src in zip(
                        self._master_params, self._live_params_cpu, strict=True
                    ):
                        m_p.data.copy_(live_src.to(device=m_p.device, dtype=m_p.dtype))
                    if self.optimizer.uses_fp32_master:
                        self.optimizer.sync_master_to_model()

            # 3. Configure Horizon-Free Carnot / base LR scaled by `lr_scale`
            #    Law 15a (`PR-118A/B`): when `enforce_law8_readout_cap=True`, clamp online
            #    `B = 1` AdamW readout LR to at most `0.10 * lr_muon` so delimiter-bootstrap
            #    SFT checkpoints (`adamw_lr / muon_lr = 1.20`) never inject rank-3..25 readout drift.
            law8_cap_mult = 1.0
            if (
                bool(enforce_law8_readout_cap)
                and self.base_lr_muon > 0.0
                and self.base_lr_adamw > 0.100001 * self.base_lr_muon
            ):
                law8_cap_mult = (0.10 * self.base_lr_muon) / self.base_lr_adamw
            eff_adamw_mult_factor = law8_cap_mult * readout_lr_scale_f
            self.optimizer.set_lr_multipliers(
                muon_mult=self._carnot_muon_mult * lr_scale_f,
                adamw_mult=self._carnot_adamw_mult * lr_scale_f * eff_adamw_mult_factor,
            )
            self.optimizer.set_torch_carnot_c(
                self.carnot_state_c if bool(self.cfg.training.carnot_control) else 0.0
            )
            cur_lrs = self.optimizer.current_lrs()
            lr_muon_eff = float(
                cur_lrs.get("muon", self.base_lr_muon * lr_scale_f)
            )
            lr_adamw_eff = float(
                cur_lrs.get(
                    "adamw",
                    self.base_lr_adamw * lr_scale_f * eff_adamw_mult_factor,
                )
            )

            max_grad_norm = float(self.cfg.training.max_grad_norm)
            last_grad_norm = 0.0
            inv_cands = 1.0 / float(candidate_count)

            try:
                model.train()
                for _ in range(steps):
                    self.optimizer.zero_grad(set_to_none=True)
                    if candidate_count == 1:
                        inp_0, lbl_0 = batch_tensors[0]
                        logits = self._forward_logits(inp_0)
                        loss = F.cross_entropy(
                            logits.float().reshape(-1, logits.size(-1)),
                            lbl_0.reshape(-1),
                            ignore_index=-1,
                            reduction="mean",
                        )
                        loss.backward()
                    else:
                        for inp_m, lbl_m in batch_tensors:
                            logits_m = self._forward_logits(inp_m)
                            loss_m = (
                                F.cross_entropy(
                                    logits_m.float().reshape(-1, logits_m.size(-1)),
                                    lbl_m.reshape(-1),
                                    ignore_index=-1,
                                    reduction="mean",
                                )
                                * inv_cands
                            )
                            loss_m.backward()

                    if max_grad_norm > 0.0:
                        gn = torch.nn.utils.clip_grad_norm_(
                            self._trainable_params, max_grad_norm
                        )
                        last_grad_norm = float(gn.detach().item())
                    else:
                        last_grad_norm = _compute_grad_norm(self._trainable_params)

                    self.optimizer.step(sync_model=False)
                    self._apply_post_step_hooks(
                        lr_m=lr_muon_eff,
                        lr_a=lr_adamw_eff,
                    )
                    self.optimizer.sync_master_to_model()
                    self.train_step_count += 1
                    self.tokens_seen += supervised_tokens
                    self.supervised_tokens_trained += supervised_tokens

                with torch.no_grad():
                    self._live_params_cpu = [
                        m_p.detach().cpu().clone() for m_p in self._master_params
                    ]
                    if sync_mode == "ema":
                        for p, ema_t in zip(
                            self._trainable_params,
                            self._ema_shadow_fp32,
                            strict=True,
                        ):
                            p.data.copy_(ema_t.to(device=p.device, dtype=p.dtype))
                        self._served_mode = "ema"
                    else:
                        self.optimizer.sync_master_to_model()
                        self._served_mode = "live"
                    self.optimizer.zero_grad(set_to_none=True)
            finally:
                model.eval()

            loss_after, bpb_after = self._evaluate_batch_loss_and_bpb(batch_tensors)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        loss_before_r = round(loss_before, 6)
        bpb_before_r = round(bpb_before, 6)
        loss_after_r = round(loss_after, 6)
        bpb_after_r = round(bpb_after, 6)
        delta_loss_r = round(loss_after - loss_before, 6)
        delta_bpb_r = round(bpb_after - bpb_before, 6)
        grad_norm_r = round(last_grad_norm, 6)
        lr_scale_r = round(lr_scale_f, 4)
        elapsed_ms_r = round(elapsed_ms, 2)

        log_entry: dict[str, Any] = {
            "event": "train",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "session_id": self._format_session_id(conversation_id),
            "source_checkpoint": self._source_checkpoint_str(),
            "train_step_count": int(self.train_step_count),
            "checkpoint_step": int(self.checkpoint_step),
            "effective_step": int(self.effective_step),
            "steps": int(steps),
            "lr_scale": lr_scale_r,
            "readout_lr_scale": round(readout_lr_scale_f, 4),
            "law8_readout_capped": bool(law8_cap_mult < 0.999999),
            "lr_muon_eff": lr_muon_eff,
            "lr_adamw_eff": lr_adamw_eff,
            "train_all_tokens": bool(train_all_tokens),
            "target_message_indices": selected_indices,
            "supervised_turn_numbers": supervised_turn_numbers,
            "candidate_count": int(candidate_count),
            **(
                {"target_turn_candidates": cleaned_candidates}
                if cleaned_candidates is not None
                else {}
            ),
            "weight_sync": sync_mode,
            "supervised_tokens": int(supervised_tokens),
            "total_tokens": int(total_tokens),
            "loss_before": loss_before_r,
            "bpb_before": bpb_before_r,
            "loss_after": loss_after_r,
            "bpb_after": bpb_after_r,
            "delta_loss": delta_loss_r,
            "delta_bpb": delta_bpb_r,
            "grad_norm": grad_norm_r,
            "elapsed_ms": elapsed_ms_r,
            "system": clean_system,
            "messages": logged_messages,
        }
        self._append_train_log_event(log_entry)

        return {
            "status": "ok",
            "loss_before": loss_before_r,
            "bpb_before": bpb_before_r,
            "loss_after": loss_after_r,
            "bpb_after": bpb_after_r,
            "loss_delta": delta_loss_r,
            "bpb_delta": delta_bpb_r,
            "delta_loss": delta_loss_r,
            "delta_bpb": delta_bpb_r,
            "grad_norm": grad_norm_r,
            "supervised_tokens": int(supervised_tokens),
            "total_tokens": int(total_tokens),
            "steps": int(steps),
            "lr_scale": lr_scale_r,
            "readout_lr_scale": round(readout_lr_scale_f, 4),
            "law8_readout_capped": bool(law8_cap_mult < 0.999999),
            "train_all_tokens": bool(train_all_tokens),
            "target_message_indices": selected_indices,
            "supervised_turn_numbers": supervised_turn_numbers,
            "candidate_count": int(candidate_count),
            "weight_sync": sync_mode,
            "lr_muon_eff": lr_muon_eff,
            "lr_adamw_eff": lr_adamw_eff,
            "carnot_c": round(self.carnot_state_c, 6),
            "ema_beta_eff": round(self._last_ema_beta_eff, 6),
            "train_step_count": int(self.train_step_count),
            "checkpoint_step": int(self.checkpoint_step),
            "effective_step": int(self.effective_step),
            "baseline_checkpoint": self.baseline_label or None,
            "baseline_step": int(self.baseline_step),
            "active_checkpoint": self.active_checkpoint_label or None,
            "steps_ahead_of_baseline": int(self.steps_ahead_of_baseline),
            "can_undo": self.can_undo,
            "has_baseline_snapshot": self.has_baseline_snapshot,
            "has_distinct_baseline": self.has_distinct_baseline,
            "train_log_path": self.train_log_path_str,
            "train_log_entries": self.train_log_entries_count,
            "elapsed_ms": elapsed_ms_r,
        }

    def undo(
        self,
        *,
        messages: Sequence[dict[str, Any]] | None = None,
        system: str | None = None,
        train_all_tokens: bool = False,
        target_message_indices: Sequence[int] | None = None,
        target_turn_candidates: Sequence[Any] | None = None,
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        """Restore exact pre-train (or pre-snapshot-load) weights (`torch.equal`) in `< 50 ms`."""
        t0 = time.perf_counter()
        snap = self._undo_snapshot
        if snap is None:
            raise ValueError("No online training step available to undo.")

        with torch.inference_mode(False), torch.no_grad():
            served_cpu: list[torch.Tensor] = snap["served_cpu"]
            live_cpu: list[torch.Tensor] = snap["live_cpu"]
            ema_cpu: list[torch.Tensor] = snap["ema_cpu"]
            trainable_params = (
                self._trainable_params
                if self._trainable_params
                else self._collect_unique_trainable_params()[0]
            )

            for p, src in zip(trainable_params, served_cpu, strict=True):
                p.data.copy_(src.to(device=p.device, dtype=p.dtype))

            self.checkpoint_step = int(snap.get("checkpoint_step", self.checkpoint_step))
            self.active_checkpoint_path = snap.get(
                "active_checkpoint_path", self.active_checkpoint_path
            )
            self.active_checkpoint_label = str(
                snap.get("active_checkpoint_label", self.active_checkpoint_label)
            )
            self._loaded_online_step_offset = int(
                snap.get("loaded_online_step_offset", self._loaded_online_step_offset)
            )
            self._served_mode = snap["served_mode"]
            self.train_step_count = int(snap["train_step_count"])
            self.tokens_seen = int(snap["tokens_seen"])
            self.supervised_tokens_trained = int(snap["supervised_tokens_trained"])
            self._homeo_muon_wd_eff = float(snap["homeo_muon_wd_eff"])
            self._homeo_adamw_wd_eff = float(snap["homeo_adamw_wd_eff"])
            self._last_ema_beta_eff = float(snap["last_ema_beta_eff"])

            if bool(snap.get("invalidate_optimizer_on_undo", False)):
                self._initialized = False
                self.optimizer = None
                self._master_params = []
                self._live_params_cpu = []
                self._ema_shadow_fp32 = []
                self.warmstarted_optimizer = False
            else:
                if "opt_sd_cpu" in snap and snap.get("cfg") is not None:
                    restored_meta = {
                        "step": self.checkpoint_step,
                        "epoch": int(snap.get("epoch", self.epoch)),
                        "tokens_seen": self.tokens_seen,
                        "best_val_loss": float(snap.get("best_val_loss", self.best_val_loss)),
                        "best_val_bpb": float(snap.get("best_val_bpb", self.best_val_bpb)),
                        "best_core_metric": float(
                            snap.get("best_core_metric", self.best_core_metric)
                        ),
                        "dataloader_state": snap.get("dataloader_state"),
                        "metrics": snap.get("ckpt_metrics", {}),
                        "trainer_state": snap.get("trainer_state", {}),
                        "optimizer_state_dict": snap["opt_sd_cpu"],
                        "ema_shadow_fp32": ema_cpu,
                    }
                    self._configure_optimizer_and_states(
                        snap["cfg"],
                        restored_meta,
                        plastic_live_sd=None,
                        served_mode=self._served_mode,
                        trust_ckpt_ema=True,
                    )
                    self.warmstarted_optimizer = bool(
                        snap.get("warmstarted_optimizer", self.warmstarted_optimizer)
                    )
                for m_p, m_src in zip(self._master_params, live_cpu, strict=True):
                    m_p.data.copy_(m_src.to(device=m_p.device, dtype=m_p.dtype))
                self._live_params_cpu = [t.clone() for t in live_cpu]
                self._ema_shadow_fp32 = [t.clone() for t in ema_cpu]

            self._undo_snapshot = None
            self.engine.model.eval()

            restored_loss: float | None = None
            restored_bpb: float | None = None
            if messages:
                norm_indices = self._normalize_target_message_indices(
                    target_message_indices, len(messages)
                )
                batch_tensors, _, _, _, _ = self._prepare_candidate_tensors_batch(
                    messages,
                    system=system,
                    train_all_tokens=bool(train_all_tokens),
                    selected_indices=norm_indices,
                    target_turn_candidates=target_turn_candidates,
                )
                restored_loss, restored_bpb = self._evaluate_batch_loss_and_bpb(
                    batch_tensors
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        elapsed_ms_r = round(elapsed_ms, 2)
        undo_log_entry: dict[str, Any] = {
            "event": "undo",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "session_id": self._format_session_id(conversation_id),
            "reverted_to_train_step_count": int(self.train_step_count),
            "effective_step": int(self.effective_step),
            "active_checkpoint": self.active_checkpoint_label or None,
            "source_checkpoint": self._source_checkpoint_str(),
            "elapsed_ms": elapsed_ms_r,
        }
        if restored_loss is not None and restored_bpb is not None:
            undo_log_entry["restored_loss"] = round(restored_loss, 6)
            undo_log_entry["restored_bpb"] = round(restored_bpb, 6)
        self._append_train_log_event(undo_log_entry)

        out: dict[str, Any] = {
            "status": "ok",
            "undone": True,
            "can_undo": False,
            "served_mode": self._served_mode,
            "train_step_count": int(self.train_step_count),
            "checkpoint_step": int(self.checkpoint_step),
            "effective_step": int(self.effective_step),
            "baseline_checkpoint": self.baseline_label or None,
            "baseline_step": int(self.baseline_step),
            "active_checkpoint": self.active_checkpoint_label or None,
            "steps_ahead_of_baseline": int(self.steps_ahead_of_baseline),
            "has_baseline_snapshot": self.has_baseline_snapshot,
            "has_distinct_baseline": self.has_distinct_baseline,
            "reverted_to_train_step_count": int(self.train_step_count),
            "train_log_path": self.train_log_path_str,
            "train_log_entries": self.train_log_entries_count,
            "elapsed_ms": elapsed_ms_r,
        }
        if restored_loss is not None and restored_bpb is not None:
            out["restored_loss"] = round(restored_loss, 6)
            out["restored_bpb"] = round(restored_bpb, 6)
        return out

    def list_snapshots(self) -> list[dict[str, Any]]:
        """List saved `*.pt` files inside `<run>_interactive/` sorted newest-first without unpickling."""
        if self.checkpoint_path is None and (
            self.cfg is None or not self.cfg.training.output_dir
        ):
            return []
        out_dir = self._resolve_interactive_output_dir()
        if not out_dir.is_dir():
            return []

        entries: list[tuple[float, str, dict[str, Any]]] = []
        for p in out_dir.glob("*.pt"):
            if p.name.endswith(".tmp.pt") or not p.is_file():
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            entries.append(
                (
                    float(st.st_mtime),
                    p.name,
                    {
                        "filename": p.name,
                        "path": str(p),
                        "size_mb": round(st.st_size / (1024.0 * 1024.0), 1),
                        "mtime": float(st.st_mtime),
                    },
                )
            )
        entries.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in entries]

    def _resolve_snapshot_target(
        self,
        snapshot_path_or_name: str | Path,
        *,
        allow_external_path: bool = False,
    ) -> Path:
        raw_str = str(snapshot_path_or_name).strip() if snapshot_path_or_name is not None else ""
        if not raw_str:
            raise ValueError("Snapshot filename or path must be non-empty.")

        interactive_dir = self._resolve_interactive_output_dir()

        # Case 1: Bare filename inside `<run>_interactive/`
        if "/" not in raw_str and "\\" not in raw_str:
            if raw_str in (".", "..") or raw_str.lower().endswith(".tmp.pt"):
                raise ValueError(f"Invalid snapshot filename: {raw_str!r}")
            stem = _sanitize_filename_stem(raw_str, default_stem="")
            cand = interactive_dir / f"{stem}.pt"
            if cand.resolve().parent != interactive_dir.resolve():
                raise ValueError(f"Invalid snapshot filename traversal: {raw_str!r}")
            if not cand.is_file():
                raise FileNotFoundError(f"Hot snapshot not found: {cand}")
            return cand

        # Case 2: Explicit relative or absolute `.pt` path
        cand_path = Path(raw_str)
        if not cand_path.name.lower().endswith(".pt") or cand_path.name.lower().endswith(
            ".tmp.pt"
        ):
            raise ValueError(f"Snapshot path must point to a .pt file: {raw_str!r}")

        if not allow_external_path:
            allowed_roots: list[Path] = [
                Path("checkpoints_llm").resolve(),
                interactive_dir.resolve(),
                interactive_dir.resolve().parent,
            ]
            for ref_p in (self.checkpoint_path, self.baseline_checkpoint_path):
                if ref_p is not None:
                    allowed_roots.append(ref_p.resolve().parent)
                    allowed_roots.append(ref_p.resolve().parent.parent)

            resolved_cand = cand_path.resolve()
            if not any(
                resolved_cand == root or resolved_cand.is_relative_to(root)
                for root in allowed_roots
            ):
                raise ValueError(
                    f"Snapshot path {raw_str!r} is outside allowed checkpoint directories."
                )

        if not cand_path.is_file():
            raise FileNotFoundError(f"Hot snapshot not found: {cand_path}")
        return cand_path

    def load_hot_snapshot(
        self,
        snapshot_path_or_name: str | Path,
        *,
        conversation_id: str | None = None,
        allow_external_path: bool = False,
    ) -> dict[str, Any]:
        """Hot-load an `_interactive/*.pt` snapshot in-place while keeping `baseline_engine` frozen."""
        t0 = time.perf_counter()
        target_path = self._resolve_snapshot_target(
            snapshot_path_or_name,
            allow_external_path=allow_external_path,
        )

        with torch.inference_mode(False):
            # Pre-load and validate architecture + parameter shapes on CPU before mutating any state.
            loaded_model, ckpt_cfg, ckpt_meta = load_llm_checkpoint(
                target_path,
                device="cpu",
                include_optimizer=True,
            )
            engine_mcfg = getattr(self.engine.model, "cfg", None)
            if isinstance(engine_mcfg, LLMModelConfig) and not _models_config_match(
                engine_mcfg, ckpt_cfg.model
            ):
                mismatch = _describe_model_config_mismatch(engine_mcfg, ckpt_cfg.model)
                del loaded_model
                raise ValueError(
                    f"Hot snapshot {target_path.name} model config does not match active model ({mismatch})."
                )

            raw_ts = ckpt_meta.get("trainer_state")
            saved_served = (
                raw_ts.get("interactive_served_weights")
                if isinstance(raw_ts, dict)
                else None
            )
            eff_served_mode: WeightSyncMode = (
                "ema" if saved_served == "ema" else self._served_mode
            )
            loaded_served_sd = clean_state_dict(loaded_model.state_dict())
            del loaded_model
            raw_live_meta = ckpt_meta.get("live_model_state_dict")
            clean_live_sd = (
                clean_state_dict(raw_live_meta)
                if isinstance(raw_live_meta, dict) and raw_live_meta
                else None
            )
            target_served_sd = (
                clean_live_sd
                if (eff_served_mode == "live" and clean_live_sd is not None)
                else loaded_served_sd
            )
            plastic_live_sd = (
                clean_live_sd if clean_live_sd is not None else loaded_served_sd
            )

            for raw_name, param in self.engine.model.named_parameters():
                clean_name = (
                    raw_name[len("_orig_mod.") :]
                    if raw_name.startswith("_orig_mod.")
                    else raw_name
                )
                src_t = target_served_sd.get(clean_name)
                if src_t is None:
                    raise ValueError(
                        f"Hot snapshot {target_path.name} is missing parameter {clean_name!r}."
                    )
                if tuple(src_t.shape) != tuple(param.shape):
                    raise ValueError(
                        f"Hot snapshot {target_path.name} shape mismatch for {clean_name!r}: "
                        f"expected {tuple(param.shape)}, got {tuple(src_t.shape)}."
                    )

            # 1. Freeze Original Baseline (`W_0`) BEFORE mutating `self.engine.model`!
            self.ensure_baseline_snapshot()

            # 2. Capture depth-1 Undo snapshot so `↩ Undo` can revert the hot-snapshot load
            self._capture_undo_snapshot(include_optimizer_state=True)

            # 3. Copy hot snapshot weights strictly in-place (`p.data.copy_(...)`) preserving all parameter IDs
            with torch.no_grad():
                seen_param_ids: set[int] = set()
                for raw_name, param in self.engine.model.named_parameters():
                    if id(param) in seen_param_ids:
                        continue
                    seen_param_ids.add(id(param))
                    clean_name = (
                        raw_name[len("_orig_mod.") :]
                        if raw_name.startswith("_orig_mod.")
                        else raw_name
                    )
                    src_t = target_served_sd[clean_name]
                    param.data.copy_(src_t.to(device=param.device, dtype=param.dtype))

                seen_buf_ids: set[int] = set()
                for raw_bname, buf in self.engine.model.named_buffers():
                    if id(buf) in seen_buf_ids:
                        continue
                    seen_buf_ids.add(id(buf))
                    clean_bname = (
                        raw_bname[len("_orig_mod.") :]
                        if raw_bname.startswith("_orig_mod.")
                        else raw_bname
                    )
                    src_b = target_served_sd.get(clean_bname)
                    if src_b is not None and tuple(src_b.shape) == tuple(buf.shape):
                        buf.data.copy_(src_b.to(device=buf.device, dtype=buf.dtype))

                if getattr(self.engine.model, "cfg", None) is not None and bool(
                    getattr(self.engine.model.cfg, "tie_embeddings", False)
                ):
                    self.engine.model.lm_head.weight = (
                        self.engine.model.token_embedding.weight
                    )

            # 4. Reload optimizer state, master_params, live_params_cpu, EMA shadow, Carnot & Law-12 caps
            self._configure_optimizer_and_states(
                ckpt_cfg,
                ckpt_meta,
                plastic_live_sd=plastic_live_sd,
                served_mode=eff_served_mode,
                trust_ckpt_ema=True,
            )
            self.train_step_count = 0
            self.supervised_tokens_trained = 0
            self.active_checkpoint_path = target_path
            self.active_checkpoint_label = _format_checkpoint_label(target_path)
            self.engine.model.eval()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        load_log_entry: dict[str, Any] = {
            "event": "load_snapshot",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "session_id": self._format_session_id(conversation_id),
            "loaded_path": str(target_path),
            "active_checkpoint": self.active_checkpoint_label,
            "baseline_checkpoint": self.baseline_label or None,
            "baseline_step": int(self.baseline_step),
            "checkpoint_step": int(self.checkpoint_step),
            "effective_step": int(self.effective_step),
            "steps_ahead_of_baseline": int(self.steps_ahead_of_baseline),
            "warmstarted_optimizer": bool(self.warmstarted_optimizer),
            "source_checkpoint": self._source_checkpoint_str(),
            "elapsed_ms": elapsed_ms,
        }
        self._append_train_log_event(load_log_entry)

        return {
            "status": "ok",
            "path": str(target_path),
            "filename": target_path.name,
            "active_checkpoint": self.active_checkpoint_label,
            "baseline_checkpoint": self.baseline_label or None,
            "baseline_step": int(self.baseline_step),
            "checkpoint_step": int(self.checkpoint_step),
            "train_step_count": int(self.train_step_count),
            "effective_step": int(self.effective_step),
            "steps_ahead_of_baseline": int(self.steps_ahead_of_baseline),
            "served_mode": self._served_mode,
            "warmstarted_optimizer": bool(self.warmstarted_optimizer),
            "carnot_c": round(self.carnot_state_c, 6),
            "can_undo": self.can_undo,
            "has_baseline_snapshot": self.has_baseline_snapshot,
            "has_distinct_baseline": self.has_distinct_baseline,
            "train_log_path": self.train_log_path_str,
            "train_log_entries": self.train_log_entries_count,
            "elapsed_ms": elapsed_ms,
        }

    def reset_to_baseline(
        self,
        *,
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        """Restore `self.engine.model` strictly in-place back to frozen `self.baseline_engine` (`W_0`)."""
        t0 = time.perf_counter()
        if self.baseline_engine is None:
            return {
                "status": "ok",
                "reset": False,
                "active_checkpoint": self.active_checkpoint_label or None,
                "baseline_checkpoint": self.baseline_label or None,
                "baseline_step": int(self.baseline_step),
                "checkpoint_step": int(self.checkpoint_step),
                "train_step_count": int(self.train_step_count),
                "effective_step": int(self.effective_step),
                "steps_ahead_of_baseline": int(self.steps_ahead_of_baseline),
                "can_undo": self.can_undo,
                "has_baseline_snapshot": False,
                "has_distinct_baseline": False,
                "train_log_path": self.train_log_path_str,
                "train_log_entries": self.train_log_entries_count,
                "elapsed_ms": 0.0,
            }

        with torch.inference_mode(False), torch.no_grad():
            self._capture_undo_snapshot(include_optimizer_state=True)
            base_sd = clean_state_dict(self.baseline_engine.model.state_dict())

            seen_param_ids: set[int] = set()
            for raw_name, param in self.engine.model.named_parameters():
                if id(param) in seen_param_ids:
                    continue
                seen_param_ids.add(id(param))
                clean_name = (
                    raw_name[len("_orig_mod.") :]
                    if raw_name.startswith("_orig_mod.")
                    else raw_name
                )
                if clean_name in base_sd:
                    param.data.copy_(
                        base_sd[clean_name].to(device=param.device, dtype=param.dtype)
                    )

            seen_buf_ids: set[int] = set()
            for raw_bname, buf in self.engine.model.named_buffers():
                if id(buf) in seen_buf_ids:
                    continue
                seen_buf_ids.add(id(buf))
                clean_bname = (
                    raw_bname[len("_orig_mod.") :]
                    if raw_bname.startswith("_orig_mod.")
                    else raw_bname
                )
                src_b = base_sd.get(clean_bname)
                if src_b is not None and tuple(src_b.shape) == tuple(buf.shape):
                    buf.data.copy_(src_b.to(device=buf.device, dtype=buf.dtype))

            self.checkpoint_step = int(self.baseline_step)
            self.train_step_count = 0
            self.supervised_tokens_trained = 0
            self._loaded_online_step_offset = 0
            self.active_checkpoint_path = (
                self.baseline_checkpoint_path or self.checkpoint_path
            )
            self.active_checkpoint_label = self.baseline_label
            self._served_mode = "live"
            self._initialized = False
            self.optimizer = None
            self._master_params = []
            self._live_params_cpu = []
            self._ema_shadow_fp32 = []
            self.warmstarted_optimizer = False
            self.engine.model.eval()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        reset_log_entry: dict[str, Any] = {
            "event": "reset_baseline",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "session_id": self._format_session_id(conversation_id),
            "active_checkpoint": self.active_checkpoint_label or None,
            "baseline_checkpoint": self.baseline_label or None,
            "effective_step": int(self.effective_step),
            "source_checkpoint": self._source_checkpoint_str(),
            "elapsed_ms": elapsed_ms,
        }
        self._append_train_log_event(reset_log_entry)

        return {
            "status": "ok",
            "reset": True,
            "active_checkpoint": self.active_checkpoint_label or None,
            "baseline_checkpoint": self.baseline_label or None,
            "baseline_step": int(self.baseline_step),
            "checkpoint_step": int(self.checkpoint_step),
            "train_step_count": int(self.train_step_count),
            "effective_step": int(self.effective_step),
            "steps_ahead_of_baseline": int(self.steps_ahead_of_baseline),
            "can_undo": self.can_undo,
            "has_baseline_snapshot": self.has_baseline_snapshot,
            "has_distinct_baseline": self.has_distinct_baseline,
            "train_log_path": self.train_log_path_str,
            "train_log_entries": self.train_log_entries_count,
            "elapsed_ms": elapsed_ms,
        }
    def _resolve_interactive_output_dir(self) -> Path:
        if self.checkpoint_path is not None:
            parent_dir = self.checkpoint_path.parent
            parent_name = parent_dir.name
            if parent_name and parent_name not in (".", ".."):
                dir_name = (
                    parent_name
                    if parent_name.endswith("_interactive")
                    else f"{parent_name}_interactive"
                )
                return parent_dir.parent / dir_name
            stem = self.checkpoint_path.stem or "polyglot_chat"
            dir_name = stem if stem.endswith("_interactive") else f"{stem}_interactive"
            return Path("checkpoints_llm") / dir_name

        if self.cfg is not None and self.cfg.training.output_dir:
            out_p = Path(self.cfg.training.output_dir)
            base_name = out_p.name or "polyglot_chat"
            dir_name = (
                base_name
                if base_name.endswith("_interactive")
                else f"{base_name}_interactive"
            )
            return out_p.parent / dir_name

        return Path("checkpoints_llm") / "polyglot_chat_interactive"

    def _export_live_state_dict_cpu(self) -> dict[str, torch.Tensor]:
        """Build a clean FP32 `state_dict` representing plastic `W_live` without mutating `engine.model`."""
        live_by_param_id = {
            id(p): t
            for p, t in zip(self._trainable_params, self._live_params_cpu, strict=True)
        }
        out: dict[str, torch.Tensor] = {}
        for k, v in self.engine.model.state_dict(keep_vars=True).items():
            clean_k = k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k
            src = live_by_param_id.get(id(v), v)
            out[clean_k] = src.detach().cpu().to(dtype=torch.float32).clone()
        return out

    def save_checkpoint(
        self,
        *,
        filename: str | None = None,
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        """Atomically save a resumable `.pt` checkpoint inside `<orig_run>_interactive/`."""
        t0 = time.perf_counter()
        with torch.inference_mode(False):
            self.ensure_initialized()
            assert self.cfg is not None and self.optimizer is not None

            eff_step = self.effective_step
            default_stem = f"chat_train_step_{eff_step}"
            stem = _sanitize_filename_stem(filename, default_stem=default_stem)
            out_dir = self._resolve_interactive_output_dir()
            target_path = out_dir / f"{stem}.pt"

            # Never overwrite the original source or baseline checkpoint under any circumstance
            protected_paths = {
                p.resolve()
                for p in (self.checkpoint_path, self.baseline_checkpoint_path)
                if p is not None and p.exists()
            }
            if target_path.resolve() in protected_paths:
                target_path = out_dir / f"{stem}_{int(time.time())}.pt"

            src_ckpt = self.baseline_checkpoint_path or self.checkpoint_path
            live_sd = self._export_live_state_dict_cpu()
            updated_ts = {
                **self.trainer_state,
                "carnot_state_c": float(self.carnot_state_c),
                "carnot_c": float(self.carnot_state_c),
                "homeo_muon_cap": float(self.homeo_muon_cap),
                "homeo_adamw_cap": float(self.homeo_adamw_cap),
                "homeo_muon_wd_eff": float(self._homeo_muon_wd_eff),
                "homeo_adamw_wd_eff": float(self._homeo_adamw_wd_eff),
                "last_ema_beta_eff": float(self._last_ema_beta_eff),
                "online_train_step_count": int(self.train_step_count),
                "interactive_train_steps": int(self.train_step_count),
                "steps_ahead_of_baseline": int(self.steps_ahead_of_baseline),
                "interactive_served_weights": self._served_mode,
                "source_checkpoint": str(src_ckpt) if src_ckpt is not None else None,
            }
            updated_metrics = {
                **self.ckpt_metrics,
                "carnot_c": float(self.carnot_state_c),
                "ema_beta_eff": float(self._last_ema_beta_eff),
                "homeo_muon_wd": float(self._homeo_muon_wd_eff),
                "homeo_adamw_wd": float(self._homeo_adamw_wd_eff),
                "interactive_train_steps": int(self.train_step_count),
            }

            cfg_for_save = dc_replace(
                self.cfg,
                training=dc_replace(self.cfg.training, output_dir=str(out_dir)),
            )

            # When `uses_fp32_master` is active and served mode is 'ema', temporarily stage
            # FP32 EMA shadow into `master_params` so `save_llm_checkpoint` serializes exact
            # served weights in `model_state_dict` while `live_sd` preserves plastic `W_live`.
            master_backup: list[torch.Tensor] | None = None
            if self.optimizer.uses_fp32_master and self._served_mode == "ema":
                with torch.no_grad():
                    master_backup = [m_p.detach().cpu().clone() for m_p in self._master_params]
                    for m_p, ema_t in zip(
                        self._master_params, self._ema_shadow_fp32, strict=True
                    ):
                        m_p.data.copy_(ema_t.to(device=m_p.device, dtype=m_p.dtype))

            try:
                saved = save_llm_checkpoint(
                    target_path,
                    model=self.engine.model,
                    cfg=cfg_for_save,
                    tokenizer_meta=self.engine.tokenizer.metadata(),
                    optimizer=self.optimizer,
                    dataloader_state=self.dataloader_state,
                    live_model_state_dict=clean_state_dict(live_sd),
                    ema_shadow_fp32=self._ema_shadow_fp32,
                    trainer_state=updated_ts,
                    step=eff_step,
                    epoch=self.epoch,
                    tokens_seen=self.tokens_seen,
                    best_val_loss=self.best_val_loss,
                    best_val_bpb=self.best_val_bpb,
                    best_core_metric=self.best_core_metric,
                    metrics=updated_metrics,
                )
            finally:
                if master_backup is not None:
                    with torch.no_grad():
                        for m_p, b_t in zip(
                            self._master_params, master_backup, strict=True
                        ):
                            m_p.data.copy_(b_t.to(device=m_p.device, dtype=m_p.dtype))

            cfg_yaml = out_dir / "config.yaml"
            if not cfg_yaml.exists():
                cfg_for_save.save_yaml(cfg_yaml)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        elapsed_ms_r = round(elapsed_ms, 2)
        save_log_entry: dict[str, Any] = {
            "event": "save_checkpoint",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "session_id": self._format_session_id(conversation_id),
            "saved_path": str(saved),
            "step": int(eff_step),
            "train_step_count": int(self.train_step_count),
            "source_checkpoint": self._source_checkpoint_str(),
            "elapsed_ms": elapsed_ms_r,
        }
        self._append_train_log_event(save_log_entry)

        return {
            "status": "ok",
            "path": str(saved),
            "saved_path": str(saved),
            "directory": str(out_dir),
            "filename": saved.name,
            "step": int(eff_step),
            "train_step_count": int(self.train_step_count),
            "steps_ahead_of_baseline": int(self.steps_ahead_of_baseline),
            "active_checkpoint": self.active_checkpoint_label or None,
            "baseline_checkpoint": self.baseline_label or None,
            "baseline_step": int(self.baseline_step),
            "train_log_path": self.train_log_path_str,
            "train_log_entries": self.train_log_entries_count,
            "elapsed_ms": elapsed_ms_r,
        }
