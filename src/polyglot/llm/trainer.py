"""Decoder-Only Causal LLM Trainer with `HybridMuonAdamW`, EMA Moving-Belay, Law-12 Homeostasis & Carnot Control.

Pairs `polyglot`'s complete optimizer physics (`HybridMuonAdamW`, Polar Express, NorMuon,
Law-12 Homeostatic Dead-Zone Sphere-Cap Weight Decay, Neocortex FP32 EMA Moving-Belay,
Closed-Loop Carnot Thermal-Gap Control, and Zero-Temperature Solidification) with fixed-shape
`[B, T]` `torch.compile(..., dynamic=False)`, ClimbMix BOS-aligned Best-Fit streaming, inline
validation Bits-Per-Byte (`val_bpb`), DCLM 22-task `CORE` evaluation, 16-prompt raw base-model
canary completions, hardlinked `best.pt`/`best_core.pt`, and background `ThreadPoolExecutor`
checkpoint archiving.
"""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import datetime as dt
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import threading
import time
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table
import torch
import torch.nn as nn

from polyglot.checkpoint import clean_state_dict, get_git_provenance
from polyglot.hardware import (
    configure_cuda_performance,
    get_autocast_context,
    resolve_device,
    seed_everything,
)
from polyglot.llm.checkpoint import (
    load_llm_checkpoint,
    save_llm_checkpoint,
)
from polyglot.llm.config import PolyglotLLMConfig
from polyglot.llm.data import (
    BOSBestFitStream,
    build_fixed_eval_batches,
    discover_climbmix_shards,
)
from polyglot.llm.epistemic import EpistemicScoreboard
from polyglot.llm.eval import (
    PreparedCoreBenchmark,
    evaluate_canary_completions,
    evaluate_core_benchmark,
    evaluate_nll_and_bpb,
    prepare_core_benchmark,
)
from polyglot.llm.reporting import score_canary_completion
from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.model.causal import CausalTransformer
from polyglot.optim import HybridMuonAdamW, LRSchedule
from polyglot.optim.muon import _run_orthogonalizer
from polyglot.training.focus_sampling import (
    compute_focus_blend_rho,
    forward_split_readout_loss,
)

# Hardware BF16 Tensor Core peak FLOP/s lookup for Model FLOPs Utilization (MFU %)
_GPU_BF16_PEAK_FLOPS: tuple[tuple[str, float], ...] = (
    ("5090", 209.5e12),
    ("4090", 165.2e12),
    ("h100", 989.0e12),
    ("h200", 989.0e12),
    ("b200", 2250.0e12),
    ("a100", 312.0e12),
    ("l40s", 362.0e12),
    ("3090", 71.0e12),
)


def lookup_device_bf16_peak_flops(device: torch.device) -> float | None:
    """Return dense BF16 peak FLOP/s for known NVIDIA GPUs, or `None` on CPU / unknown GPU."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    idx = device.index if device.index is not None else torch.cuda.current_device()
    dev_name = torch.cuda.get_device_name(idx).lower()
    for needle, peak in _GPU_BF16_PEAK_FLOPS:
        if needle in dev_name:
            return peak
    return None


@torch.no_grad()
def _compute_group_frob_norm_tensor(
    params: list[nn.Parameter],
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Compute joint Frobenius norm `sqrt(sum_i ||P_i||_F^2)` as a 0-D FP32 tensor without CPU sync."""
    if not params:
        dev = device if device is not None else torch.device("cpu")
        return torch.zeros((), device=dev, dtype=torch.float32)
    norms = torch._foreach_norm(params)
    if norms[0].dtype == torch.float32 and all(n.dtype == torch.float32 for n in norms):
        stacked = torch.stack(norms)
    else:
        stacked = torch.stack([n.float() for n in norms])
    return torch.linalg.vector_norm(stacked)


@torch.no_grad()
def _compute_group_frob_norm(params: list[nn.Parameter]) -> float:
    """Compute joint Frobenius norm `sqrt(sum_i ||P_i||_F^2)` in FP32 across `params`."""
    if not params:
        return 0.0
    return float(_compute_group_frob_norm_tensor(params).item())


def resolve_llm_tokenizer(
    cfg: PolyglotLLMConfig,
    ckpt_meta: dict[str, Any] | None = None,
) -> LLMTokenizer:
    """Resolve `LLMTokenizer` from `cfg.data.tokenizer_dir` or `ckpt_meta['tokenizer_meta']`."""
    tok_meta = (ckpt_meta or {}).get("tokenizer_meta")
    expected_vocab = (
        int(tok_meta["vocab_size"])
        if isinstance(tok_meta, dict) and tok_meta.get("vocab_size")
        else None
    )

    tok_dir = Path(cfg.data.tokenizer_dir)
    pkl_candidate = tok_dir if tok_dir.is_file() else (tok_dir / "tokenizer.pkl")
    if pkl_candidate.is_file():
        dir_tok = LLMTokenizer.from_directory(tok_dir)
        if expected_vocab is None or dir_tok.vocab_size == expected_vocab:
            return dir_tok

    if isinstance(tok_meta, dict):
        enc_name = str(tok_meta.get("name", tok_meta.get("encoding", ""))).strip()
        if enc_name:
            try:
                if enc_name.endswith("_chat"):
                    return LLMTokenizer.from_tiktoken(
                        enc_name[: -len("_chat")],
                        add_chat_special_tokens=True,
                    )
                return LLMTokenizer.from_tiktoken(enc_name)
            except Exception:
                pass

    return LLMTokenizer.from_directory(tok_dir)


class LLMTrainer:
    """Single-GPU / CPU Causal LLM Trainer with full `polyglot` optimizer physics."""

    def __init__(
        self,
        cfg: PolyglotLLMConfig,
        *,
        resume_from: str | Path | None = None,
        overwrite: bool = False,
        tokenizer: LLMTokenizer | None = None,
        train_shards: list[Path] | None = None,
        val_shard: Path | None = None,
        console: Console | None = None,
    ) -> None:
        self.cfg = cfg
        self.console = console or Console()
        self.output_dir = Path(self.cfg.training.output_dir)

        if self.cfg.training.muon_focus_sampling and (
            self.cfg.training.epistemic_scoreboard
            or getattr(self.cfg.training, "epistemic_enabled", False)
        ):
            raise ValueError(
                "training.muon_focus_sampling=True cannot be combined with "
                "training.epistemic_scoreboard=True."
            )

        # 1. Accidental overwrite protection
        if resume_from is None:
            existing_files = [
                name
                for name in ("latest.pt", "best.pt", "best_core.pt", "metrics.jsonl")
                if (self.output_dir / name).exists()
                and (
                    name != "metrics.jsonl"
                    or (self.output_dir / name).stat().st_size > 0
                )
            ]
            if existing_files and not overwrite:
                ckpt_hint = (
                    self.output_dir / "latest.pt"
                    if (self.output_dir / "latest.pt").exists()
                    else (self.output_dir / "best.pt")
                )
                raise FileExistsError(
                    f"LLM run directory '{self.output_dir}' already exists "
                    f"({', '.join(existing_files)}). "
                    f"Pass `--resume {ckpt_hint}` to continue training, "
                    f"`--set training.output_dir=checkpoints_llm/<new_name>` for a new run, "
                    f"or `--overwrite` to wipe and restart from step 0."
                )
            if existing_files and overwrite:
                for stale_name in (
                    "latest.pt",
                    "best.pt",
                    "best_core.pt",
                    "metrics.jsonl",
                    "config.yaml",
                ):
                    (self.output_dir / stale_name).unlink(missing_ok=True)

        seed_everything(self.cfg.training.seed)
        self.device = resolve_device(self.cfg.training.device)
        configure_cuda_performance(
            self.device,
            deterministic=bool(self.cfg.training.deterministic),
        )
        self.precision: str = (
            "fp32" if self.device.type == "cpu" else self.cfg.training.precision
        )
        self.peak_device_flops = lookup_device_bf16_peak_flops(self.device)

        # 2. Load checkpoint first when resuming so architecture/vocab & homeostatic caps align
        loaded_model: CausalTransformer | None = None
        ckpt_cfg: PolyglotLLMConfig | None = None
        ckpt_meta: dict[str, Any] = {}
        if resume_from is not None:
            loaded_model, ckpt_cfg, ckpt_meta = load_llm_checkpoint(
                resume_from,
                device=self.device,
                include_optimizer=True,
            )
            if self.cfg.model.vocab_size != ckpt_cfg.model.vocab_size:
                self.cfg.model.vocab_size = ckpt_cfg.model.vocab_size

        # 3. Tokenizer loading & vocab_size sync (when not resuming)
        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            self.tokenizer = self._load_default_tokenizer(ckpt_meta)

        if resume_from is None and self.cfg.model.vocab_size != self.tokenizer.vocab_size:
            self.cfg.model.vocab_size = self.tokenizer.vocab_size

        self.token_bytes = self.tokenizer.compute_token_bytes(self.device)

        # 4. ClimbMix training & validation shard discovery
        if train_shards is not None and val_shard is not None:
            self.train_shards = [Path(p) for p in train_shards]
            self.val_shard = Path(val_shard)
        else:
            disc_train, disc_val = discover_climbmix_shards(
                self.cfg.data.data_dir,
                self.cfg.data.extra_data_dirs,
            )
            self.train_shards = (
                [Path(p) for p in train_shards]
                if train_shards is not None
                else [Path(p) for p in disc_train]
            )
            self.val_shard = (
                Path(val_shard) if val_shard is not None else Path(disc_val)
            )
        if not self.train_shards:
            raise ValueError("No training parquet shards provided or discovered.")

        # 5. Build CausalTransformer & restore resumed weights / counters
        self.raw_model = CausalTransformer(self.cfg.model).to(self.device)
        self.start_step = 0
        self.epoch = 0
        self.tokens_seen = 0
        self.best_val_loss = float("inf")
        self.best_val_bpb = float("inf")
        self.best_core_metric = float("-inf")
        self._dataloader_state: dict[str, Any] | None = None

        knee_init = max(1e-6, float(self.cfg.training.carnot_muon_knee_mult))
        self._carnot_state_c: float = 1.0 / knee_init
        self._carnot_muon_mult: float = 1.0
        self._carnot_adamw_mult: float = 1.0
        self._carnot_val_history: list[tuple[int, float]] = []
        resume_opt_state: dict[str, Any] | None = None
        resume_ema_shadow: list[torch.Tensor] | None = None
        resume_trainer_state: dict[str, Any] | None = None
        self._resume_rng_state: dict[str, Any] | None = None

        if loaded_model is not None:
            raw_live_sd = ckpt_meta.get("live_model_state_dict")
            if isinstance(raw_live_sd, dict) and raw_live_sd:
                self.raw_model.load_state_dict(clean_state_dict(raw_live_sd), strict=True)
            else:
                self.raw_model.load_state_dict(loaded_model.state_dict(), strict=True)
            self.start_step = int(ckpt_meta.get("step", 0))
            self.epoch = int(ckpt_meta.get("epoch", 0))
            self.tokens_seen = int(
                ckpt_meta.get("tokens_seen", self.start_step * self.cfg.tokens_per_step)
            )
            raw_dl_state = ckpt_meta.get("dataloader_state")
            if isinstance(raw_dl_state, dict):
                self._dataloader_state = dict(raw_dl_state)
            if (self.output_dir / "best.pt").exists():
                if ckpt_meta.get("best_val_loss") is not None:
                    self.best_val_loss = float(ckpt_meta["best_val_loss"])
                if ckpt_meta.get("best_val_bpb") is not None:
                    self.best_val_bpb = float(ckpt_meta["best_val_bpb"])
            if (
                self.output_dir / "best_core.pt"
            ).exists() and ckpt_meta.get("best_core_metric") is not None:
                val_core = float(ckpt_meta["best_core_metric"])
                if math.isfinite(val_core):
                    self.best_core_metric = val_core

            resumed_metrics = ckpt_meta.get("metrics") or {}
            if isinstance(resumed_metrics, dict):
                c_key = (
                    "carnot_c"
                    if "carnot_c" in resumed_metrics
                    else ("carnot_state_c" if "carnot_state_c" in resumed_metrics else None)
                )
                if c_key is not None and resumed_metrics[c_key] is not None:
                    self._carnot_state_c = float(resumed_metrics[c_key])
                    self._carnot_muon_mult, self._carnot_adamw_mult = (
                        self._carnot_multipliers(self._carnot_state_c)
                    )
            if isinstance(ckpt_meta.get("ema_shadow_fp32"), list):
                resume_ema_shadow = ckpt_meta["ema_shadow_fp32"]

            raw_ts = ckpt_meta.get("trainer_state")
            if isinstance(raw_ts, dict):
                resume_trainer_state = raw_ts
                if raw_ts.get("carnot_state_c") is not None:
                    self._carnot_state_c = float(raw_ts["carnot_state_c"])
                    self._carnot_muon_mult, self._carnot_adamw_mult = (
                        self._carnot_multipliers(self._carnot_state_c)
                    )
                raw_hist = raw_ts.get("carnot_val_history")
                if isinstance(raw_hist, (list, tuple)):
                    self._carnot_val_history = [
                        (int(item[0]), float(item[1]))
                        for item in raw_hist
                        if isinstance(item, (list, tuple)) and len(item) == 2
                    ]
                if isinstance(raw_ts.get("rng_state"), dict):
                    self._resume_rng_state = raw_ts["rng_state"]

            # Fallback to metrics.jsonl ONLY for legacy checkpoints lacking trainer_state
            if not self._carnot_val_history:
                cand_logs = [self.output_dir / "metrics.jsonl"]
                if resume_from is not None:
                    parent_log = Path(resume_from).parent / "metrics.jsonl"
                    if parent_log not in cand_logs:
                        cand_logs.append(parent_log)
                for log_p in cand_logs:
                    if not log_p.is_file():
                        continue
                    try:
                        for raw_ln in log_p.read_text(
                            encoding="utf-8", errors="ignore"
                        ).splitlines():
                            if not raw_ln.strip():
                                continue
                            row = json.loads(raw_ln)
                            if row.get("type") != "eval":
                                continue
                            r_step = int(row.get("step", 0))
                            if r_step <= self.start_step:
                                h_val = row.get("carnot_mon_loss", row.get("val_loss"))
                                if h_val is not None:
                                    self._carnot_val_history.append((r_step, float(h_val)))
                                if (
                                    resume_trainer_state is None
                                    or resume_trainer_state.get("carnot_state_c") is None
                                ):
                                    c_logged = row.get("carnot_c", row.get("carnot_state_c"))
                                    if c_logged is not None:
                                        self._carnot_state_c = float(c_logged)
                                        self._carnot_muon_mult, self._carnot_adamw_mult = (
                                            self._carnot_multipliers(self._carnot_state_c)
                                        )
                        if self._carnot_val_history:
                            break
                    except Exception:
                        pass

            resume_opt_state = ckpt_meta.get("optimizer_state_dict")
            del loaded_model

        self.flops_per_token = float(
            self.raw_model.estimate_flops_per_token(self.cfg.data.seq_len)
        )
        self.flops_so_far = float(self.tokens_seen) * self.flops_per_token

        # 6. Optimizer & Scheduler
        self.use_compile = bool(
            self.cfg.training.compile and self.device.type == "cuda"
        )
        self.optimizer = HybridMuonAdamW(
            self.raw_model,
            self.cfg.optim,
            compile_muon=self.use_compile,
        )
        if resume_opt_state is not None:
            self.optimizer.load_state_dict(resume_opt_state)

        self.scheduler = LRSchedule(
            self.cfg.optim,
            max_steps=self.cfg.training.max_steps,
        )
        self.grad_scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(self.device.type == "cuda" and self.precision == "fp16"),
        )

        from polyglot.optim.muon import compute_muon_lr_scale

        # 7. Dimensionless Auto Sphere-Cap Resolution (`< 0` => `abs(val) * ||W_0||_F` / `||E_0||_F`)
        self.muon_shape_u0s: list[float] = [
            compute_muon_lr_scale(p.shape, self.cfg.optim.muon_lr_scale)
            * math.sqrt(min(int(p.shape[0]), int(p.shape[1])))
            for p in self.optimizer.routing.muon_params
        ]
        self.init_muon_frob = _compute_group_frob_norm(
            self.optimizer.routing.muon_params
        )
        self.init_adamw_frob = _compute_group_frob_norm(
            self.optimizer.routing.adamw_decay_params
        )

        if self.cfg.training.homeostatic_muon_norm < 0.0:
            if (
                ckpt_cfg is not None
                and ckpt_cfg.training.homeostatic_muon_norm > 0.0
            ):
                resolved_w = float(ckpt_cfg.training.homeostatic_muon_norm)
            else:
                resolved_w = round(
                    abs(float(self.cfg.training.homeostatic_muon_norm))
                    * self.init_muon_frob,
                    6,
                )
            self.cfg.training.homeostatic_muon_norm = resolved_w

        if self.cfg.training.homeostatic_adamw_norm < 0.0:
            if (
                ckpt_cfg is not None
                and ckpt_cfg.training.homeostatic_adamw_norm > 0.0
            ):
                resolved_e = float(ckpt_cfg.training.homeostatic_adamw_norm)
            else:
                resolved_e = round(
                    abs(float(self.cfg.training.homeostatic_adamw_norm))
                    * self.init_adamw_frob,
                    6,
                )
            self.cfg.training.homeostatic_adamw_norm = resolved_e

        self.homeo_muon_cap: float = max(
            0.0, float(self.cfg.training.homeostatic_muon_norm)
        )
        self.homeo_adamw_cap: float = max(
            0.0, float(self.cfg.training.homeostatic_adamw_norm)
        )
        if resume_trainer_state is not None:
            if resume_trainer_state.get("homeo_muon_cap") is not None:
                self.homeo_muon_cap = float(resume_trainer_state["homeo_muon_cap"])
                self.cfg.training.homeostatic_muon_norm = self.homeo_muon_cap
            if resume_trainer_state.get("homeo_adamw_cap") is not None:
                self.homeo_adamw_cap = float(resume_trainer_state["homeo_adamw_cap"])
                self.cfg.training.homeostatic_adamw_norm = self.homeo_adamw_cap

        self._homeo_muon_param_caps: list[float] | None = None
        self._homeo_muon_caps_t: torch.Tensor | None = None
        self._homeo_muon_wd_vec_t: torch.Tensor | None = None
        if (
            self.cfg.training.homeostatic_per_matrix
            and self.optimizer.routing.muon_params
        ):
            saved_caps = (
                resume_trainer_state.get("homeo_muon_param_caps")
                if resume_trainer_state is not None
                else None
            )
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
        self._refresh_homeostatic_norms(sync=True)
        if resume_trainer_state is not None:
            if resume_trainer_state.get("homeo_muon_wd_eff") is not None:
                self._homeo_muon_wd_eff = float(resume_trainer_state["homeo_muon_wd_eff"])
            if resume_trainer_state.get("homeo_adamw_wd_eff") is not None:
                self._homeo_adamw_wd_eff = float(resume_trainer_state["homeo_adamw_wd_eff"])
            if resume_trainer_state.get("last_muon_frob") is not None:
                self._last_muon_frob = float(resume_trainer_state["last_muon_frob"])
            if resume_trainer_state.get("last_adamw_frob") is not None:
                self._last_adamw_frob = float(resume_trainer_state["last_adamw_frob"])
            self._set_homeostatic_tensors_from_scalars()

        # 8. Neocortex FP32 EMA Moving-Belay Shadow Buffers
        self._ema_live_params: list[torch.Tensor] = []
        self._ema_shadow_fp32: list[torch.Tensor] = []
        self._ema_muon_idx: list[int] = []
        self._ema_adamw_idx: list[int] = []
        self._ema_muon_live: list[torch.Tensor] = []
        self._ema_muon_shadow: list[torch.Tensor] = []
        self._ema_adamw_live: list[torch.Tensor] = []
        self._ema_adamw_shadow: list[torch.Tensor] = []
        self._ema_embed_live: list[torch.Tensor] = []
        self._ema_embed_shadow: list[torch.Tensor] = []
        self._ema_norm_live: list[torch.Tensor] = []
        self._ema_norm_shadow: list[torch.Tensor] = []
        self._shadow_live_backup: list[torch.Tensor] | None = None
        self._last_ema_beta_eff: float = (
            float(resume_trainer_state["last_ema_beta_eff"])
            if (
                resume_trainer_state is not None
                and resume_trainer_state.get("last_ema_beta_eff") is not None
            )
            else 0.0
        )
        self.epistemic_board: EpistemicScoreboard | None = None
        if self.cfg.training.epistemic_scoreboard:
            t_ep = self.cfg.training
            self.epistemic_board = EpistemicScoreboard(
                bos_token_id=self.tokenizer.bos_token_id,
                device=self.device,
                table_bits=t_ep.epistemic_table_bits,
                warmup_steps=t_ep.epistemic_warmup_steps,
                min_recheck_steps=t_ep.epistemic_min_recheck_steps,
                record_nll=t_ep.epistemic_record_nll,
                suspect_nll=t_ep.epistemic_suspect_nll,
                entropy_max=t_ep.epistemic_entropy_max,
                exonerate_delta=t_ep.epistemic_exonerate_delta,
                penalty_gamma=t_ep.epistemic_penalty_gamma,
                min_weight=t_ep.epistemic_min_weight,
                probation_capacity=t_ep.epistemic_probation_capacity,
            )
            if resume_trainer_state is not None and isinstance(
                resume_trainer_state.get("epistemic_state"), dict
            ):
                self.epistemic_board.load_state_dict(
                    resume_trainer_state["epistemic_state"]
                )
        if self.cfg.training.ema_shadow_decay > 0.0:
            muon_ids = {id(p) for p in self.optimizer.routing.muon_params}
            adamw_decay_ids = {id(p) for p in self.optimizer.routing.adamw_decay_params}
            ema_idx = 0
            for p in self.raw_model.parameters():
                if not p.requires_grad:
                    continue
                self._ema_live_params.append(p)
                if (
                    resume_ema_shadow is not None
                    and ema_idx < len(resume_ema_shadow)
                    and isinstance(resume_ema_shadow[ema_idx], torch.Tensor)
                    and resume_ema_shadow[ema_idx].shape == p.shape
                ):
                    shad_t = (
                        resume_ema_shadow[ema_idx]
                        .detach()
                        .to(device=self.device, dtype=torch.float32)
                        .clone()
                    )
                else:
                    shad_t = p.detach().float().clone()
                self._ema_shadow_fp32.append(shad_t)
                if id(p) in muon_ids:
                    self._ema_muon_idx.append(ema_idx)
                    self._ema_muon_live.append(p)
                    self._ema_muon_shadow.append(shad_t)
                else:
                    self._ema_adamw_idx.append(ema_idx)
                    self._ema_adamw_live.append(p)
                    self._ema_adamw_shadow.append(shad_t)
                    if id(p) in adamw_decay_ids:
                        self._ema_embed_live.append(p)
                        self._ema_embed_shadow.append(shad_t)
                    else:
                        self._ema_norm_live.append(p)
                        self._ema_norm_shadow.append(shad_t)
                ema_idx += 1
        self._ema_all_live_fp32: bool = all(
            p.dtype == torch.float32 for p in self._ema_live_params
        )
        self._ema_muon_all_fp32: bool = all(
            p.dtype == torch.float32 for p in self._ema_muon_live
        )
        self._ema_adamw_all_fp32: bool = all(
            p.dtype == torch.float32 for p in self._ema_adamw_live
        )
        self._ema_embed_all_fp32: bool = all(
            p.dtype == torch.float32 for p in self._ema_embed_live
        )
        self._ema_norm_all_fp32: bool = all(
            p.dtype == torch.float32 for p in self._ema_norm_live
        )

        # Persistent 0-D CPU scalar tensors & single-pass fused post-step kernel
        self._post_lr_m_t = torch.tensor(0.0, dtype=torch.float64, device="cpu")
        self._post_lr_a_t = torch.tensor(0.0, dtype=torch.float64, device="cpu")
        self._post_pull_m_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._post_pull_a_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._post_omb_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._post_pull_m_f: float = 0.0
        self._post_pull_a_f: float = 0.0
        self._post_omb_f: float = 0.0
        self._fused_post_step_fn = self._build_fused_post_step_fn()

        # 9. Pre-build deterministic fixed evaluation & 0-VAL Carnot monitor batches
        val_num_seqs = max(
            1, int(self.cfg.training.eval_tokens) // int(self.cfg.data.seq_len)
        )
        self.val_batches = build_fixed_eval_batches(
            [self.val_shard],
            self.tokenizer,
            num_sequences=val_num_seqs,
            seq_len=self.cfg.data.seq_len,
            batch_size=self.cfg.training.device_batch_size,
            seed=0,
        )
        # Anchor 0-VAL Carnot monitor sequences to shard #0 so appending future training shards
        # (`extra_data_dirs`) on a continuation run never shifts `carnot_mon_batches`.
        carnot_carveout_rgs: set[tuple[Path, int]] | None = (
            set()
            if (
                self.cfg.training.carnot_monitor_carveout
                and self.cfg.training.carnot_monitor_sequences > 0
            )
            else None
        )
        self.carnot_excluded_row_groups: set[tuple[Path, int]] = (
            carnot_carveout_rgs if carnot_carveout_rgs is not None else set()
        )
        self.carnot_mon_batches = (
            build_fixed_eval_batches(
                self.train_shards[:1],
                self.tokenizer,
                num_sequences=self.cfg.training.carnot_monitor_sequences,
                seq_len=self.cfg.data.seq_len,
                batch_size=self.cfg.training.device_batch_size,
                seed=self.cfg.training.seed + 7919,
                **(
                    {
                        "buffer_size": self.cfg.data.buffer_size,
                        "consumed_row_groups": carnot_carveout_rgs,
                    }
                    if carnot_carveout_rgs is not None
                    else {}
                ),
            )
            if self.cfg.training.carnot_monitor_sequences > 0
            else []
        )

        # 10. Streaming BOS-aligned Best-Fit training dataloader
        self.train_stream = BOSBestFitStream(
            self.train_shards,
            self.tokenizer,
            batch_size=self.cfg.training.device_batch_size,
            seq_len=self.cfg.data.seq_len,
            device=self.device,
            buffer_size=self.cfg.data.buffer_size,
            tokenizer_threads=self.cfg.data.tokenizer_threads,
            tokenizer_batch_size=self.cfg.data.tokenizer_batch_size,
            resume_state=self._dataloader_state,
            excluded_row_groups=carnot_carveout_rgs,
        )

        # 11. Fixed-shape `[B, T]` static compilation (`dynamic=False`) on CUDA
        self.model: nn.Module = self.raw_model
        if self.use_compile:
            torch._dynamo.config.cache_size_limit = max(
                64, torch._dynamo.config.cache_size_limit
            )
            self.model = torch.compile(self.raw_model, dynamic=False)  # type: ignore[assignment]

        # 12. Output directory, resolved config persistence, provenance & background archiver
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for stale_tmp in self.output_dir.glob("*.tmp.pt"):
            stale_tmp.unlink(missing_ok=True)
        self.cfg.save_yaml(self.output_dir / "config.yaml")
        self.metrics_log_path = self.output_dir / "metrics.jsonl"
        self._git_prov = get_git_provenance()
        now_init = round(time.time(), 3)
        prov_rec = {
            "event": "resume" if resume_from is not None else "init",
            "start_step": self.start_step,
            "max_steps": self.cfg.training.max_steps,
            "resume_from": str(resume_from) if resume_from is not None else None,
            "device": str(self.device),
            "wall_time": now_init,
            "timestamp_utc": dt.datetime.fromtimestamp(
                now_init, tz=dt.timezone.utc
            ).isoformat(),
            "git_sha": self._git_prov["git_sha"],
            "git_dirty": self._git_prov["git_dirty"],
        }
        with (self.output_dir / "provenance.jsonl").open(
            "a", encoding="utf-8"
        ) as prov_fh:
            prov_fh.write(json.dumps(prov_rec, ensure_ascii=False) + "\n")

        self._stop_requested = False
        self._interrupt_count = 0
        self._in_critical_io = False
        self._banner_printed = False
        self._last_tok_per_sec: float = 0.0
        self._last_mfu_pct: float = 0.0
        self._focus_win_calls: int = 0
        self._focus_win_knife_sum: float = 0.0
        self._focus_win_w_max: float = 0.0
        self._prepared_core_benchmark: PreparedCoreBenchmark | None = None
        self._prepared_core_key: tuple[str, int, int] | None = None

        self.archive_run_dir: Path | None = self._resolve_archive_run_dir()
        self._prev_latest_step: int | None = (
            self.start_step
            if (self.start_step > 0 and (self.output_dir / "latest.pt").exists())
            else None
        )
        self._archive_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="llm-ckpt-archiver")
            if self.archive_run_dir is not None
            else None
        )

        self._print_banner()

    def _load_default_tokenizer(self, ckpt_meta: dict[str, Any]) -> LLMTokenizer:
        return resolve_llm_tokenizer(self.cfg, ckpt_meta)

    def _resolve_archive_run_dir(self) -> Path | None:
        raw_arch = self.cfg.training.archive_dir
        if not raw_arch:
            return None
        arch_base = Path(raw_arch)
        if len(arch_base.parts) >= 5 and arch_base.parts[:3] == ("/", "run", "media"):
            mount_root = Path(*arch_base.parts[:5])
            if not mount_root.exists():
                self.console.print(
                    f"[yellow]⚠ External archive mount {mount_root} not available; skipping checkpoint archival.[/yellow]"
                )
                return None
        try:
            target_dir = arch_base / self.output_dir.name
            target_dir.mkdir(parents=True, exist_ok=True)
            return target_dir
        except OSError as exc:
            self.console.print(
                f"[yellow]⚠ Cannot write to archive_dir {arch_base} ({exc}); skipping archival.[/yellow]"
            )
            return None

    @staticmethod
    def _atomic_hardlink_or_copy(src: Path, dst: Path) -> bool:
        """Atomically point `dst` to `src`'s inode via hardlink (`0` extra NVMe writes; copy fallback)."""
        tmp_link = dst.with_suffix(".link.tmp.pt")
        tmp_link.unlink(missing_ok=True)
        hardlinked = False
        try:
            try:
                os.link(src, tmp_link)
                hardlinked = True
            except OSError:
                shutil.copyfile(src, tmp_link)
            tmp_link.replace(dst)
        except BaseException:
            tmp_link.unlink(missing_ok=True)
            raise
        return hardlinked

    def _stage_previous_latest_for_archive(self, latest_path: Path | None = None) -> None:
        """Stage outgoing `latest.pt` via hardlink right before atomic `replace()` onto `latest.pt`."""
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
        if self._banner_printed:
            return
        self._banner_printed = True

        routing = self.optimizer.routing
        breakdown = self.raw_model.parameter_breakdown()
        mcfg = self.cfg.model
        ocfg = self.cfg.optim
        tcfg = self.cfg.training

        table = Table(
            title="Polyglot LLM Training Session",
            show_header=False,
            border_style="cyan",
        )
        dev_label = str(self.device)
        if self.device.type == "cuda":
            idx = self.device.index or 0
            peak_str = (
                f", {self.peak_device_flops / 1e12:.1f} TFLOP/s BF16"
                if self.peak_device_flops
                else ""
            )
            dev_label = f"{self.device} ({torch.cuda.get_device_name(idx)}{peak_str})"

        table.add_row(
            "Device & Precision",
            f"{dev_label} | {self.precision} | compile={self.use_compile} (static [B, T])",
        )
        total_p = int(breakdown.get("total", routing.total_numel))
        circuit_p = int(breakdown.get("circuit_2d", routing.muon_numel))
        tie_str = "tied lm_head" if mcfg.tie_embeddings else "untied lm_head"
        if mcfg.n_loops > 1 and mcfg.ffn_extra_loops > 0:
            depth_str = (
                f"{mcfg.n_layers} -> {mcfg.effective_layers} attn / {mcfg.effective_ffn_layers} FFN layers "
                f"(K={mcfg.n_loops} + {mcfg.ffn_extra_loops} FFN-only)"
            )
        elif mcfg.n_loops > 1:
            depth_str = f"{mcfg.n_layers} -> {mcfg.effective_layers} effective layers (K={mcfg.n_loops} loops)"
        elif mcfg.ffn_extra_loops > 0:
            depth_str = (
                f"{mcfg.n_layers} attn / {mcfg.effective_ffn_layers} FFN layers "
                f"(+{mcfg.ffn_extra_loops} FFN-only)"
            )
        else:
            depth_str = f"{mcfg.n_layers} layers (unlooped)"
        gqa_str = (
            f"GQA {mcfg.n_heads}:{mcfg.effective_kv_heads}"
            if mcfg.effective_kv_heads != mcfg.n_heads
            else f"MHA {mcfg.n_heads} heads"
        )
        table.add_row(
            "Causal Architecture",
            f"{total_p:,} ({total_p / 1e6:.2f}M) | d={mcfg.d_model}, d_ff={mcfg.d_ff} ({mcfg.ffn_type}) | {gqa_str} | {tie_str}",
        )
        table.add_row("Looped Effective Depth", depth_str)

        muon_tags = [
            ocfg.muon_ortho if ocfg.muon_backend == "custom" else "torch.optim.Muon",
            f"ns={ocfg.muon_ns_steps}",
        ]
        if ocfg.muon_ortho == "polar_express" and getattr(ocfg, "muon_pe_l0", "1e-3") != "1e-3":
            muon_tags.append(f"pe_l0={ocfg.muon_pe_l0}")
        if ocfg.muon_normuon:
            muon_tags.append(f"normuon(b2={ocfg.muon_beta2})")
        if ocfg.muon_cautious_wd:
            muon_tags.append("cautious_wd")
        if ocfg.muon_equipartition:
            muon_tags.append("equipartition")
        if ocfg.muon_subspace_torch:
            rms_tag = ",rms" if ocfg.muon_torch_normalize_rms else ""
            cc_tag = ",1-c" if ocfg.muon_torch_carnot_coupled else ""
            if ocfg.muon_torch_trace_norm:
                muon_tags.append(
                    f"torch_trace(a={ocfg.muon_torch_alpha:g},b={ocfg.muon_torch_beta:g}{rms_tag}{cc_tag})"
                )
            else:
                muon_tags.append(
                    f"torch(s={ocfg.muon_torch_simmer:g},g={ocfg.muon_torch_gain:g},b={ocfg.muon_torch_beta:g}{rms_tag}{cc_tag})"
                )
        if ocfg.muon_tikhonov_gate > 0.0:
            muon_tags.append(f"tikhonov={ocfg.muon_tikhonov_gate:g}")
        table.add_row(
            "Muon (2D Matrices)",
            f"{routing.muon_numel:,} ({routing.muon_percentage:.1f}%) across {len(routing.muon_params)} matrices | lr={ocfg.muon_lr} ({', '.join(muon_tags)})",
        )
        table.add_row(
            "AdamW (Embeds & Norms)",
            f"{routing.adamw_numel:,} ({100.0 - routing.muon_percentage:.1f}%) | lr={ocfg.adamw_lr} (decay={routing.adamw_decay_numel:,}, nodecay={routing.adamw_nodecay_numel:,})",
        )
        table.add_row(
            "ClimbMix Shards",
            f"train={len(self.train_shards)} shard(s) | val={self.val_shard.name} ({len(self.val_batches)} fixed eval batches)",
        )

        tok_per_step = self.cfg.tokens_per_step
        horizon_tokens = tcfg.max_steps * tok_per_step
        tok_circuit_ratio = horizon_tokens / max(1, circuit_p)
        table.add_row(
            "Batching & Horizon",
            f"{tcfg.device_batch_size} x {self.cfg.data.seq_len} x {tcfg.grad_accum_steps} = {tok_per_step:,} tok/step | "
            f"{self.start_step:,} -> {tcfg.max_steps:,} steps ({horizon_tokens / 1e6:,.1f}M tok, {tok_circuit_ratio:.1f} tok:circuit_param)",
        )

        homeo_parts = []
        if self.homeo_muon_cap > 0.0:
            pm_tag = r" \[per-matrix]" if tcfg.homeostatic_per_matrix else ""
            homeo_parts.append(
                f"W <= {self.homeo_muon_cap:.3f}{pm_tag} (||W_0||_F={self.init_muon_frob:.3f})"
            )
        if self.homeo_adamw_cap > 0.0:
            homeo_parts.append(
                f"E <= {self.homeo_adamw_cap:.3f} (||E_0||_F={self.init_adamw_frob:.3f})"
            )
        homeo_desc = (
            f"{', '.join(homeo_parts)} | gain={tcfg.homeostatic_wd_gain:g}"
            if homeo_parts
            else "disabled (standard WD)"
        )
        table.add_row("Law-12 Homeostatic Caps", homeo_desc)

        ema_desc = (
            f"EMA decay={tcfg.ema_shadow_decay:g}, pull={tcfg.ema_elastic_pull:g}"
            if tcfg.ema_shadow_decay > 0.0
            else "EMA off"
        )
        if tcfg.carnot_control:
            carve_sfx = (
                f", carveout={len(self.carnot_excluded_row_groups)}rg"
                if self.carnot_excluded_row_groups
                else ""
            )
            mon_desc = (
                f"0-VAL TrainMon ({tcfg.carnot_monitor_sequences} seqs{carve_sfx})"
                if tcfg.carnot_monitor_sequences > 0
                else "VAL gap"
            )
            carnot_desc = (
                f"ENABLED ({mon_desc}, gap=[{tcfg.carnot_gap_min:g}..{tcfg.carnot_gap_max:g}], "
                f"knee={tcfg.carnot_muon_knee_mult:g}, p={tcfg.carnot_muon_phase2_power:g}/{tcfg.carnot_adamw_phase2_power:g}, c0={self._carnot_state_c:.2f})"
            )
        else:
            carnot_desc = "disabled"
        table.add_row("Belay & Carnot Control", f"{ema_desc} | Carnot: {carnot_desc}")
        self.console.print(table)

    def _warmup_compiled_kernels(self) -> None:
        """Pre-compile fixed-shape `[B, T]` CausalTransformer & batched 3D Muon Triton kernels."""
        if not self.use_compile:
            return
        t0 = time.perf_counter()
        with self.console.status(
            "[cyan]Compiling static [B, T] CausalTransformer & batched 3D Muon kernels...[/cyan]"
        ):
            bsz = self.cfg.training.device_batch_size
            seq_len = self.cfg.data.seq_len
            vocab = self.cfg.model.vocab_size
            w_in = torch.randint(0, vocab, (bsz, seq_len), device=self.device)
            w_lbl = torch.randint(0, vocab, (bsz, seq_len), device=self.device)
            self.model.train()
            with get_autocast_context(self.device, self.precision):  # type: ignore[arg-type]
                if self.cfg.training.muon_focus_sampling:
                    w_trunk = self.model(w_in, return_pre_norm_hidden=True)
                    assert isinstance(w_trunk, torch.Tensor)
                    w_gate = w_trunk.clone()
                    w_logits = self.raw_model.lm_head(self.raw_model.final_norm(w_gate))
                    w_loss = torch.nn.functional.cross_entropy(
                        w_logits.float().reshape(-1, vocab),
                        w_lbl.reshape(-1),
                        ignore_index=-1,
                    )
                    w_loss.backward()
                    del w_trunk, w_gate, w_logits, w_loss
                elif self.epistemic_board is not None:
                    out = self.model(w_in, labels=w_lbl, loss_reduction="none")
                    assert out.loss is not None
                    out.loss.mean().backward()
                    del out
                else:
                    out = self.model(w_in, labels=w_lbl, return_logits=False)
                    assert out.loss is not None
                    out.loss.backward()
                    del out
            self.raw_model.zero_grad(set_to_none=True)

            self.model.eval()
            with torch.no_grad(), get_autocast_context(self.device, self.precision):  # type: ignore[arg-type]
                _ = self.model(w_in)
            self.model.train()
            del w_in, w_lbl

            if (
                self.cfg.optim.muon_backend == "custom"
                and self.optimizer.routing.muon_params
            ):
                self.optimizer.warmup_compile()

            if self._fused_post_step_fn is not None and self._ema_live_params:
                with torch.no_grad():
                    b_live = [p.detach().clone() for p in self._ema_live_params]
                    b_shad = [s.detach().clone() for s in self._ema_shadow_fp32]
                    self._post_lr_m_t.fill_(float(self.cfg.optim.muon_lr))
                    self._post_lr_a_t.fill_(float(self.cfg.optim.adamw_lr))
                    self._post_pull_m_t.fill_(0.0004)
                    self._post_pull_a_t.fill_(0.00004)
                    self._post_omb_t.fill_(1.0 - float(self.cfg.training.ema_shadow_decay))
                    self._post_pull_m_f = 0.0004
                    self._post_pull_a_f = 0.00004
                    self._post_omb_f = 1.0 - float(self.cfg.training.ema_shadow_decay)
                    self._fused_post_step_fn(
                        self._ema_muon_live,
                        self._ema_muon_shadow,
                        self._ema_embed_live,
                        self._ema_embed_shadow,
                        self._ema_norm_live,
                        self._ema_norm_shadow,
                        self._homeo_muon_wd_t,
                        self._homeo_adamw_wd_t,
                        self._post_lr_m_t,
                        self._post_lr_a_t,
                        self._post_pull_m_t,
                        self._post_pull_a_t,
                        self._post_omb_t,
                    )
                    torch._foreach_copy_(self._ema_live_params, b_live)
                    torch._foreach_copy_(self._ema_shadow_fp32, b_shad)
                    del b_live, b_shad

            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)

        self.console.print(
            f"[green]✓ Compiled static [B, T] GPU kernels in {time.perf_counter() - t0:.1f}s (zero mid-run recompiles).[/green]"
        )

    @torch.no_grad()
    def _compute_current_frob_norms(self) -> tuple[float, float]:
        """Compute current `(muon_frob, adamw_frob)` without mutating live homeostatic WD state."""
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
        """Restore 0-D device tensors from materialized homeostatic scalar state."""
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
            self.cfg.training.homeostatic_per_matrix
            and self._homeo_muon_caps_t is not None
            and self.optimizer.routing.muon_params
        ):
            if self.homeo_muon_cap > 0.0:
                gain = float(self.cfg.training.homeostatic_wd_gain)
                raw_ns = torch._foreach_norm(self.optimizer.routing.muon_params)  # pyright: ignore[reportPrivateImportUsage]
                p_ns = torch.stack([n.to(dtype=torch.float64) for n in raw_ns])
                self._homeo_muon_wd_vec_t = (
                    p_ns / self._homeo_muon_caps_t - 1.0
                ).clamp_min_(0.0) * gain
            elif self._homeo_muon_wd_vec_t is not None:
                self._homeo_muon_wd_vec_t.zero_()
        self._homeo_scalars_dirty = False

    @torch.no_grad()
    def _sync_homeostatic_norms(self) -> None:
        """Materialize pending async 0-D homeostatic tensors to Python floats without mutating them."""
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
        """Refresh Muon & AdamW Frobenius norms and Law-12 dead-zone hoop stiffness.

        When `sync=False`, computes 0-D device tensors asynchronously with zero `.item()`
        synchronizations on CUDA; call `_sync_homeostatic_norms()` on log/eval/save steps.
        """
        gain = float(self.cfg.training.homeostatic_wd_gain)
        if self.optimizer.routing.muon_params:
            if (
                self.cfg.training.homeostatic_per_matrix
                and self._homeo_muon_caps_t is not None
            ):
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

    def _carnot_multipliers(self, state_c: float) -> tuple[float, float]:
        """Map scalar Carnot lever `c` onto `(m_muon, m_adamw)` with C0 hand-off at `c = 1.0`."""
        tcfg = self.cfg.training
        knee = max(1e-6, float(tcfg.carnot_muon_knee_mult))
        if state_c >= 1.0:
            return min(1.0, knee * state_c), 1.0
        c_pos = max(1e-9, state_c)
        p_m = float(tcfg.carnot_muon_phase2_power)
        p_a = float(tcfg.carnot_adamw_phase2_power)
        return min(1.0, knee * (c_pos**p_m)), min(1.0, c_pos**p_a)

    def _step_carnot_controller(
        self,
        done_step: int,
        shad_nll: float,
        thermal_gap: float,
    ) -> tuple[float, float]:
        """Update 1D piecewise Carnot lever `c` with `eval_every`-invariant continuous-time scaling."""
        hist = self._carnot_val_history
        last_step = hist[-1][0] if hist else 0
        dt_k = min(2.0, max(0.05, (done_step - last_step) / 1000.0)) if last_step > 0 else 1.0

        if hist:
            # Anchor finite-difference progress over a ~2k-3k step physical window regardless of eval_every
            look_idx = 0
            for idx in range(len(hist) - 1, -1, -1):
                if done_step - hist[idx][0] >= 2000:
                    look_idx = idx
                    break
            prev_step, prev_nll = hist[look_idx]
            span_k = max(0.25, (done_step - prev_step) / 1000.0)
            prog_1k = max(0.0, (prev_nll - shad_nll) / span_k)
        else:
            prog_1k = 1.0
        hist.append((done_step, shad_nll))

        tcfg = self.cfg.training
        target_gap = min(
            float(tcfg.carnot_gap_max),
            max(
                float(tcfg.carnot_gap_min),
                float(tcfg.carnot_gap_min)
                + float(tcfg.carnot_progress_scale) * prog_1k,
            ),
        )
        if done_step > self.cfg.optim.warmup_steps:
            eff_gap = max(1e-4, thermal_gap)
            damping_eff = float(tcfg.carnot_damping) * dt_k
            min_fac = float(tcfg.carnot_min_slew_per_1k) ** dt_k
            max_fac = 1.15**dt_k
            factor = min(
                max_fac,
                max(min_fac, (target_gap / eff_gap) ** damping_eff),
            )
            knee = max(1e-6, float(tcfg.carnot_muon_knee_mult))
            c_min = float(tcfg.carnot_min_mult)
            c_max = 1.0 / knee
            self._carnot_state_c = min(
                c_max, max(c_min, self._carnot_state_c * factor)
            )
            self._carnot_muon_mult, self._carnot_adamw_mult = (
                self._carnot_multipliers(self._carnot_state_c)
            )
        return prog_1k, target_gap

    def _can_use_fused_post_step(self) -> bool:
        return (
            bool(self.cfg.training.fused_post_step)
            and bool(self._ema_live_params)
            and self._ema_all_live_fp32
            and not bool(self.cfg.training.homeostatic_per_matrix)
        )

    @staticmethod
    def _make_fused_post_step_graph_fn(
        *,
        has_homeo_m: bool,
        has_homeo_a: bool,
        has_pull: bool,
    ) -> Any:
        """Build Inductor-fusible single-pass post-step graph (`2.82 GB` vs `7.45 GB` at `235M`).

        Uses `aten._foreach_mul.Tensor` + `aten._foreach_sub.List` + `aten._foreach_add.List`
        with persistent `0-D` CPU scalar tensors so TorchInductor fuses all three parameter
        groups (`muon`, `embed`, `norm`) into a single zero-temporary multi-tensor CUDA kernel
        with zero Dynamo recompilations across WSD LR decay and Carnot `c(t)` updates.
        """

        def _fused_post_step_compiled_impl(
            m_live: list[torch.Tensor],
            m_shad: list[torch.Tensor],
            e_live: list[torch.Tensor],
            e_shad: list[torch.Tensor],
            n_live: list[torch.Tensor],
            n_shad: list[torch.Tensor],
            homeo_m_wd_t: torch.Tensor,
            homeo_a_wd_t: torch.Tensor,
            lr_m_t: torch.Tensor,
            lr_a_t: torch.Tensor,
            pull_m_t: torch.Tensor,
            pull_a_t: torch.Tensor,
            omb_t: torch.Tensor,
        ) -> None:
            if m_live:
                if has_homeo_m:
                    mul_m = (
                        (1.0 - lr_m_t * homeo_m_wd_t)
                        .clamp_min(0.5)
                        .to(torch.float32)
                    )
                    torch._foreach_mul_(m_live, mul_m)
                if has_pull:
                    dm1 = torch._foreach_sub(m_shad, m_live)
                    torch._foreach_mul_(dm1, pull_m_t)
                    torch._foreach_add_(m_live, dm1)
                dm2 = torch._foreach_sub(m_live, m_shad)
                torch._foreach_mul_(dm2, omb_t)
                torch._foreach_add_(m_shad, dm2)

            if e_live:
                if has_homeo_a:
                    mul_e = (
                        (1.0 - lr_a_t * homeo_a_wd_t)
                        .clamp_min(0.5)
                        .to(torch.float32)
                    )
                    torch._foreach_mul_(e_live, mul_e)
                if has_pull:
                    de1 = torch._foreach_sub(e_shad, e_live)
                    torch._foreach_mul_(de1, pull_a_t)
                    torch._foreach_add_(e_live, de1)
                de2 = torch._foreach_sub(e_live, e_shad)
                torch._foreach_mul_(de2, omb_t)
                torch._foreach_add_(e_shad, de2)

            if n_live:
                if has_pull:
                    dn1 = torch._foreach_sub(n_shad, n_live)
                    torch._foreach_mul_(dn1, pull_a_t)
                    torch._foreach_add_(n_live, dn1)
                dn2 = torch._foreach_sub(n_live, n_shad)
                torch._foreach_mul_(dn2, omb_t)
                torch._foreach_add_(n_shad, dn2)

        return _fused_post_step_compiled_impl

    def _build_fused_post_step_fn(self) -> Any:
        """Build single-pass `(Law-12 Homeostatic WD + Elastic Belay + Neocortex FP32 EMA)` kernel."""
        if not self._can_use_fused_post_step():
            return None

        has_homeo_m = self.homeo_muon_cap > 0.0 and bool(self._ema_muon_live)
        has_homeo_a = self.homeo_adamw_cap > 0.0 and bool(self._ema_embed_live)
        has_pull = float(self.cfg.training.ema_elastic_pull) > 0.0

        if self.use_compile:
            graph_fn = self._make_fused_post_step_graph_fn(
                has_homeo_m=has_homeo_m,
                has_homeo_a=has_homeo_a,
                has_pull=has_pull,
            )
            return torch.compile(graph_fn, dynamic=False)

        def _fused_post_step_eager_impl(
            m_live: list[torch.Tensor],
            m_shad: list[torch.Tensor],
            e_live: list[torch.Tensor],
            e_shad: list[torch.Tensor],
            n_live: list[torch.Tensor],
            n_shad: list[torch.Tensor],
            homeo_m_wd_t: torch.Tensor,
            homeo_a_wd_t: torch.Tensor,
            lr_m_t: torch.Tensor,
            lr_a_t: torch.Tensor,
            pull_m_t: torch.Tensor,
            pull_a_t: torch.Tensor,
            omb_t: torch.Tensor,
        ) -> None:
            _ = (pull_m_t, pull_a_t, omb_t)
            pull_m_f = self._post_pull_m_f
            pull_a_f = self._post_pull_a_f
            omb_f = self._post_omb_f
            if m_live:
                if has_homeo_m:
                    mul_m = (
                        (1.0 - lr_m_t * homeo_m_wd_t)
                        .clamp_min(0.5)
                        .to(torch.float32)
                    )
                    torch._foreach_mul_(m_live, mul_m)
                if has_pull and pull_m_f > 0.0:
                    torch._foreach_lerp_(m_live, m_shad, pull_m_f)
                torch._foreach_lerp_(m_shad, m_live, omb_f)

            if e_live:
                if has_homeo_a:
                    mul_e = (
                        (1.0 - lr_a_t * homeo_a_wd_t)
                        .clamp_min(0.5)
                        .to(torch.float32)
                    )
                    torch._foreach_mul_(e_live, mul_e)
                if has_pull and pull_a_f > 0.0:
                    torch._foreach_lerp_(e_live, e_shad, pull_a_f)
                torch._foreach_lerp_(e_shad, e_live, omb_f)

            if n_live:
                if has_pull and pull_a_f > 0.0:
                    torch._foreach_lerp_(n_live, n_shad, pull_a_f)
                torch._foreach_lerp_(n_shad, n_live, omb_f)

        return _fused_post_step_eager_impl

    def _apply_post_step_substrate_hooks(self, step: int) -> None:
        """Apply Law-12 Homeostatic Sphere-Cap WD and Neocortex FP32 EMA Moving-Belay."""
        lrs = self.optimizer.current_lrs()
        lr_m = lrs.get("muon", 0.0)
        lr_a = lrs.get("adamw", 0.0)
        if lr_m <= 0.0 and lr_a <= 0.0:
            return

        if self._fused_post_step_fn is not None and self._can_use_fused_post_step():
            with torch.no_grad():
                pull = float(self.cfg.training.ema_elastic_pull)
                if (
                    self.cfg.optim.warmup_steps > 0
                    and step < self.cfg.optim.warmup_steps
                ):
                    pull *= float(step + 1) / float(self.cfg.optim.warmup_steps)

                pull_m = min(1.0, lr_m * pull) if (pull > 0.0 and lr_m > 0.0) else 0.0
                pull_a = min(1.0, lr_a * pull) if (pull > 0.0 and lr_a > 0.0) else 0.0

                raw_beta = float(self.cfg.training.ema_shadow_decay)
                sync_pow = float(self.cfg.training.ema_action_sync_power)
                if (
                    sync_pow > 0.0
                    and step >= self.cfg.optim.warmup_steps
                    and self.cfg.optim.muon_lr > 0.0
                    and lr_m > 0.0
                ):
                    m_ratio = min(
                        1.0, max(1e-6, lr_m / float(self.cfg.optim.muon_lr))
                    )
                    alpha_eff = (1.0 - raw_beta) * (m_ratio**sync_pow)
                    raw_beta = min(
                        float(self.cfg.training.ema_max_decay),
                        max(raw_beta, 1.0 - alpha_eff),
                    )
                beta = min(raw_beta, (1.0 + step) / (10.0 + step))
                self._last_ema_beta_eff = beta

                self._post_lr_m_t.fill_(max(0.0, lr_m))
                self._post_lr_a_t.fill_(max(0.0, lr_a))
                self._post_pull_m_t.fill_(pull_m)
                self._post_pull_a_t.fill_(pull_a)
                self._post_omb_t.fill_(1.0 - beta)
                self._post_pull_m_f = pull_m
                self._post_pull_a_f = pull_a
                self._post_omb_f = 1.0 - beta

                self._fused_post_step_fn(
                    self._ema_muon_live,
                    self._ema_muon_shadow,
                    self._ema_embed_live,
                    self._ema_embed_shadow,
                    self._ema_norm_live,
                    self._ema_norm_shadow,
                    self._homeo_muon_wd_t,
                    self._homeo_adamw_wd_t,
                    self._post_lr_m_t,
                    self._post_lr_a_t,
                    self._post_pull_m_t,
                    self._post_pull_a_t,
                    self._post_omb_t,
                )
            return

        with torch.no_grad():
            if (
                self.homeo_muon_cap > 0.0
                and lr_m > 0.0
                and self.optimizer.routing.muon_params
            ):
                if (
                    self.cfg.training.homeostatic_per_matrix
                    and self._homeo_muon_wd_vec_t is not None
                ):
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

            if self._ema_live_params:
                pull = float(self.cfg.training.ema_elastic_pull)
                if (
                    self.cfg.optim.warmup_steps > 0
                    and step < self.cfg.optim.warmup_steps
                ):
                    pull *= float(step + 1) / float(self.cfg.optim.warmup_steps)
                if pull > 0.0:
                    if self._ema_muon_live and lr_m > 0.0:
                        m_shad = (
                            self._ema_muon_shadow
                            if self._ema_muon_all_fp32
                            else [
                                s if p.dtype == torch.float32 else s.to(p.dtype)
                                for p, s in zip(
                                    self._ema_muon_live, self._ema_muon_shadow
                                )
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
                                for p, s in zip(
                                    self._ema_adamw_live, self._ema_adamw_shadow
                                )
                            ]
                        )
                        torch._foreach_lerp_(
                            self._ema_adamw_live, adamw_shad, min(1.0, lr_a * pull)
                        )

                raw_beta = float(self.cfg.training.ema_shadow_decay)
                sync_pow = float(self.cfg.training.ema_action_sync_power)
                if (
                    sync_pow > 0.0
                    and step >= self.cfg.optim.warmup_steps
                    and self.cfg.optim.muon_lr > 0.0
                    and lr_m > 0.0
                ):
                    m_ratio = min(
                        1.0, max(1e-6, lr_m / float(self.cfg.optim.muon_lr))
                    )
                    alpha_eff = (1.0 - raw_beta) * (m_ratio**sync_pow)
                    raw_beta = min(
                        float(self.cfg.training.ema_max_decay),
                        max(raw_beta, 1.0 - alpha_eff),
                    )
                beta = min(raw_beta, (1.0 + step) / (10.0 + step))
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
    def _apply_punctuated_belay_condensation(self, done_step: int) -> bool:
        """Execute deterministic post-Carnot Wake-Consolidate condensation stroke (`§6.14`)."""
        tcfg = self.cfg.training
        snap_every = int(tcfg.belay_snap_every)
        if (
            snap_every <= 0
            or not self._ema_live_params
            or done_step <= self.cfg.optim.warmup_steps
            or done_step % snap_every != 0
        ):
            return False

        did_snap = False
        for live_list, shad_list, all_fp32, alpha in (
            (
                self._ema_muon_live,
                self._ema_muon_shadow,
                self._ema_muon_all_fp32,
                float(tcfg.belay_snap_muon_alpha),
            ),
            (
                self._ema_embed_live,
                self._ema_embed_shadow,
                self._ema_embed_all_fp32,
                float(tcfg.belay_snap_embed_alpha),
            ),
            (
                self._ema_norm_live,
                self._ema_norm_shadow,
                self._ema_norm_all_fp32,
                float(tcfg.belay_snap_norm_alpha),
            ),
        ):
            if not live_list or alpha <= 0.0:
                continue
            shad_cast = (
                shad_list
                if all_fp32
                else [
                    s if p.dtype == torch.float32 else s.to(dtype=p.dtype)
                    for s, p in zip(shad_list, live_list)
                ]
            )
            if alpha >= 1.0:
                torch._foreach_copy_(live_list, shad_cast)
            else:
                torch._foreach_lerp_(live_list, shad_cast, alpha)
            did_snap = True

        if did_snap and (self.homeo_muon_cap > 0.0 or self.homeo_adamw_cap > 0.0):
            self._refresh_homeostatic_norms(sync=False)
        return did_snap

    @contextmanager
    def _shadow_weights_context(self) -> Iterator[None]:
        """Temporarily swap FP32 Neocortex EMA shadow weights in for evaluation & checkpointing."""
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
        """Snapshot exact live plastic weights even while `_shadow_weights_context` is active."""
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

    def _capture_rng_state(self) -> dict[str, Any]:
        np_st = np.random.get_state()
        rng: dict[str, Any] = {
            "python": random.getstate(),
            "numpy": [
                str(np_st[0]),
                np.asarray(np_st[1], dtype=np.uint32).tobytes(),
                int(np_st[2]),
                int(np_st[3]),
                float(np_st[4]),
            ],
            "torch_cpu": torch.get_rng_state(),
        }
        if self.device.type == "cuda" and torch.cuda.is_available():
            rng["torch_cuda"] = torch.cuda.get_rng_state(self.device)
        return rng

    def _restore_rng_state(self, rng: dict[str, Any] | None) -> None:
        if not isinstance(rng, dict):
            return
        try:
            if "python" in rng and rng["python"] is not None:
                py_st = rng["python"]
                if isinstance(py_st, (list, tuple)) and len(py_st) == 3:
                    st_inner = (
                        tuple(py_st[1]) if isinstance(py_st[1], list) else py_st[1]
                    )
                    random.setstate((int(py_st[0]), st_inner, py_st[2]))
            if "numpy" in rng and isinstance(rng["numpy"], (list, tuple)) and len(rng["numpy"]) == 5:
                np_st = rng["numpy"]
                raw_keys = np_st[1]
                keys_arr = (
                    np.frombuffer(raw_keys, dtype=np.uint32).copy()
                    if isinstance(raw_keys, (bytes, bytearray))
                    else np.asarray(raw_keys, dtype=np.uint32)
                )
                np.random.set_state((str(np_st[0]), keys_arr, int(np_st[2]), int(np_st[3]), float(np_st[4])))
            if isinstance(rng.get("torch_cpu"), torch.Tensor):
                torch.set_rng_state(rng["torch_cpu"].to(device="cpu", dtype=torch.uint8))
            if (
                self.device.type == "cuda"
                and torch.cuda.is_available()
                and isinstance(rng.get("torch_cuda"), torch.Tensor)
            ):
                torch.cuda.set_rng_state(
                    rng["torch_cuda"].to(device="cpu", dtype=torch.uint8),
                    self.device,
                )
        except Exception:
            pass

    def _build_trainer_state_payload(self) -> dict[str, Any]:
        self._sync_homeostatic_norms()
        payload: dict[str, Any] = {
            "carnot_state_c": float(self._carnot_state_c),
            "carnot_val_history": [
                (int(s), float(v)) for s, v in self._carnot_val_history
            ],
            "homeo_muon_cap": float(self.homeo_muon_cap),
            "homeo_adamw_cap": float(self.homeo_adamw_cap),
            "homeo_muon_wd_eff": float(self._homeo_muon_wd_eff),
            "homeo_adamw_wd_eff": float(self._homeo_adamw_wd_eff),
            "last_muon_frob": float(self._last_muon_frob),
            "last_adamw_frob": float(self._last_adamw_frob),
            "last_ema_beta_eff": float(self._last_ema_beta_eff),
            "rng_state": self._capture_rng_state(),
        }
        if self._homeo_muon_param_caps is not None:
            payload["homeo_muon_param_caps"] = list(self._homeo_muon_param_caps)
        if self.epistemic_board is not None:
            payload["epistemic_state"] = self.epistemic_board.state_dict()
        return payload

    def _next_microbatch(
        self, stream_iter: Iterator[Any]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fetch `(input_ids, targets)` from `BOSBestFitStream` and capture resume state."""
        item = next(stream_iter)
        if isinstance(item, tuple):
            if len(item) == 3:
                x, y, st = item
                if isinstance(st, dict):
                    self._dataloader_state = dict(st)
                    if "epoch" in st and st["epoch"] is not None:
                        self.epoch = int(st["epoch"])
            elif len(item) == 2:
                x, y = item
            else:
                raise ValueError(
                    f"Unexpected tuple length {len(item)} from BOSBestFitStream."
                )
        elif hasattr(item, "input_ids"):
            x = item.input_ids
            y = getattr(item, "labels", getattr(item, "targets"))
        else:
            raise TypeError(f"Unsupported BOSBestFitStream batch type: {type(item)!r}")

        got_tuple_state = isinstance(item, tuple) and len(item) == 3
        if not got_tuple_state and hasattr(self.train_stream, "state_dict") and callable(
            getattr(self.train_stream, "state_dict")
        ):
            st = self.train_stream.state_dict()  # type: ignore[attr-defined]
            if isinstance(st, dict):
                self._dataloader_state = dict(st)
                if "epoch" in st and st["epoch"] is not None:
                    self.epoch = int(st["epoch"])
        elif hasattr(self.train_stream, "get_state") and callable(
            getattr(self.train_stream, "get_state")
        ):
            st = self.train_stream.get_state()  # type: ignore[attr-defined]
            if isinstance(st, dict):
                self._dataloader_state = dict(st)
                if "epoch" in st and st["epoch"] is not None:
                    self.epoch = int(st["epoch"])
        if hasattr(self.train_stream, "epoch") and getattr(self.train_stream, "epoch") is not None:
            self.epoch = int(getattr(self.train_stream, "epoch"))

        non_blocking = self.device.type == "cuda"
        if x.device != self.device:
            x = x.to(self.device, non_blocking=non_blocking)
        if y.device != self.device:
            y = y.to(self.device, non_blocking=non_blocking)
        return x, y

    @staticmethod
    def _extract_loss_bpb(res: Any) -> tuple[float, float, float]:
        if isinstance(res, dict):
            nll = float(res.get("val_loss", res.get("nll", res.get("loss", 0.0))))
            bpb = float(res.get("val_bpb", res.get("bpb", 0.0)))
            ppl_raw = res.get("val_ppl", res.get("ppl", res.get("perplexity")))
        else:
            nll = float(
                getattr(
                    res,
                    "nll",
                    getattr(res, "val_loss", getattr(res, "loss", 0.0)),
                )
            )
            bpb = float(getattr(res, "bpb", getattr(res, "val_bpb", 0.0)))
            ppl_raw = getattr(
                res, "ppl", getattr(res, "perplexity", getattr(res, "val_ppl", None))
            )
        ppl = (
            float(ppl_raw)
            if ppl_raw is not None
            else math.exp(min(20.0, max(-20.0, nll)))
        )
        return nll, bpb, ppl

    def _get_prepared_core_benchmark(self, bundle_path: Path) -> PreparedCoreBenchmark:
        max_per_task = int(self.cfg.training.core_max_per_task)
        max_seq_len = int(self.cfg.model.max_seq_len)
        key = (str(bundle_path.resolve()), max_per_task, max_seq_len)
        if self._prepared_core_benchmark is None or self._prepared_core_key != key:
            self._prepared_core_benchmark = prepare_core_benchmark(
                self.tokenizer,
                bundle_path,
                max_per_task=max_per_task,
                max_seq_len=max_seq_len,
            )
            self._prepared_core_key = key
        return self._prepared_core_benchmark

    def _run_core_benchmark(self, bundle_path: Path) -> Any:
        prepared_core = self._get_prepared_core_benchmark(bundle_path)
        core_batch_size = 64 if self.device.type == "cuda" else 32
        return evaluate_core_benchmark(
            self.raw_model,
            self.tokenizer,
            bundle_path,
            device=self.device,
            precision=self.precision,  # type: ignore[arg-type]
            max_per_task=self.cfg.training.core_max_per_task,
            batch_size=core_batch_size,
            prepared=prepared_core,
        )

    def _record_core_eval_metrics(
        self,
        eval_rec: dict[str, Any],
        core_res: Any,
    ) -> float:
        cm_nc, cm_centered = self._extract_core_result(core_res)
        raw_tasks = (
            core_res.get("results", core_res.get("core_tasks", {}))
            if isinstance(core_res, dict)
            else getattr(core_res, "results", {})
        )
        cm_nc_explicit = (
            core_res.get("core_nc_metric")
            if isinstance(core_res, dict)
            else getattr(core_res, "core_nc_metric", None)
        )
        cm_v2 = (
            core_res.get("core_v2_metric")
            if isinstance(core_res, dict)
            else getattr(core_res, "core_v2_metric", None)
        )
        v2_tasks = (
            core_res.get("v2_results", core_res.get("core_v2_tasks", {}))
            if isinstance(core_res, dict)
            else getattr(core_res, "v2_results", {})
        )
        v2_centered = (
            core_res.get("v2_centered_results", core_res.get("core_v2_centered", {}))
            if isinstance(core_res, dict)
            else getattr(core_res, "v2_centered_results", {})
        )

        nc_metric_val = float(cm_nc_explicit) if cm_nc_explicit is not None else cm_nc
        eval_rec["core_metric"] = round(cm_nc, 5)
        eval_rec["core_nc_metric"] = round(nc_metric_val, 5)
        if isinstance(raw_tasks, dict) and raw_tasks:
            eval_rec["core_tasks"] = {
                str(k): round(float(v), 5) for k, v in raw_tasks.items()
            }
        eval_rec["core_centered"] = cm_centered

        v2_metric_val = float(cm_v2) if cm_v2 is not None else nc_metric_val
        eval_rec["core_v2_metric"] = round(v2_metric_val, 5)
        if isinstance(v2_tasks, dict) and v2_tasks:
            eval_rec["core_v2_tasks"] = {
                str(k): round(float(v), 5) for k, v in v2_tasks.items()
            }
        elif "core_tasks" in eval_rec:
            eval_rec["core_v2_tasks"] = dict(eval_rec["core_tasks"])
        if isinstance(v2_centered, dict) and v2_centered:
            eval_rec["core_v2_centered"] = {
                str(k): round(float(v), 5) for k, v in v2_centered.items()
            }
        else:
            eval_rec["core_v2_centered"] = dict(cm_centered)
        return cm_nc

    @staticmethod
    def _extract_core_result(res: Any) -> tuple[float, dict[str, float]]:
        if isinstance(res, dict):
            cm = float(res.get("core_metric", res.get("centered_mean", 0.0)))
            centered = dict(
                res.get(
                    "core_centered",
                    res.get("centered_results", res.get("centered", {})),
                )
            )
        else:
            cm = float(
                getattr(
                    res,
                    "core_metric",
                    getattr(res, "centered_mean", getattr(res, "score", 0.0)),
                )
            )
            centered = dict(
                getattr(
                    res,
                    "centered_results",
                    getattr(
                        res,
                        "core_centered",
                        getattr(res, "centered", {}),
                    ),
                )
            )
        return cm, {str(k): round(float(v), 5) for k, v in centered.items()}

    def _normalize_canary_eval(self, res: dict[str, Any]) -> dict[str, Any]:
        samples_raw = res.get(
            "samples", res.get("results", res.get("completions", []))
        )
        mastery_pct = res.get("canary_mastery_pct", res.get("mastery_pct"))
        cat_scores = res.get(
            "canary_category_scores", res.get("category_scores", {})
        )
        if mastery_pct is None and isinstance(samples_raw, list) and samples_raw:
            hits = 0
            cat_hits: dict[str, list[bool]] = {}
            for item in samples_raw:
                if not isinstance(item, dict):
                    continue
                comp = str(
                    item.get("completion", item.get("output", item.get("hyp", "")))
                )
                passed = (
                    bool(item["passed"])
                    if "passed" in item
                    else score_canary_completion(comp, item.get("expected", []))
                )
                if passed:
                    hits += 1
                cat_hits.setdefault(str(item.get("category", "General")), []).append(
                    passed
                )
            mastery_pct = round(100.0 * hits / max(1, len(samples_raw)), 2)
            if not cat_scores:
                cat_scores = {
                    cat: round(100.0 * sum(vals) / len(vals), 2)
                    for cat, vals in cat_hits.items()
                    if vals
                }
        return {
            "canary_mastery_pct": (
                round(float(mastery_pct), 2) if mastery_pct is not None else 0.0
            ),
            "canary_category_scores": (
                {str(k): round(float(v), 2) for k, v in cat_scores.items()}
                if isinstance(cat_scores, dict)
                else {}
            ),
            "samples": samples_raw,
        }

    @torch.no_grad()
    def _compute_current_grad_norm(self) -> float:
        grads = [
            p.grad.detach()
            for p in self.raw_model.parameters()
            if p.grad is not None
        ]
        if not grads:
            return 0.0
        norms = torch._foreach_norm(grads)
        return float(
            torch.linalg.vector_norm(torch.stack([n.float() for n in norms])).item()
        )

    def _log_metrics(self, record: dict[str, Any]) -> None:
        stamped = {
            **record,
            "wall_time": round(time.time(), 3),
            "git_sha": str(self._git_prov.get("git_sha", "unknown"))[:12],
        }
        if self._git_prov.get("git_dirty"):
            stamped["git_dirty"] = True
        with self.metrics_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(stamped, ensure_ascii=False) + "\n")

    def _has_logged_eval_at_step(self, target_step: int) -> bool:
        """Return True if `metrics.jsonl` already has an `"eval"` entry at `target_step`."""
        if not self.metrics_log_path.is_file():
            return False
        try:
            for raw_ln in self.metrics_log_path.read_text(
                encoding="utf-8", errors="ignore"
            ).splitlines():
                if not raw_ln.strip():
                    continue
                row = json.loads(raw_ln)
                if (
                    isinstance(row, dict)
                    and row.get("type") == "eval"
                    and int(row.get("step", -1)) == target_step
                ):
                    return True
        except Exception:
            return False
        return False

    def _run_resume_baseline_eval(self) -> dict[str, Any]:
        """Evaluate the resumed checkpoint at `start_step` under the continuation config's eval suite."""
        tcfg = self.cfg.training
        run_bpb = tcfg.eval_every > 0
        run_core = tcfg.core_every > 0
        run_sample = tcfg.sample_every > 0 and bool(tcfg.canary_prompts)
        if not (run_bpb or run_core or run_sample):
            return {}

        self.scheduler.step_optimizer(self.optimizer, self.start_step)
        if tcfg.carnot_control and self.start_step >= self.cfg.optim.warmup_steps:
            base_m = self.scheduler.multiplier(self.start_step)
            base_a = self.scheduler.adamw_multiplier(self.start_step)
            self.optimizer.set_lr_multiplier(
                base_m * self._carnot_muon_mult,
                adamw_multiplier=base_a * self._carnot_adamw_mult,
            )
        if self.optimizer.muon is not None:
            live_c = float(self._carnot_state_c) if tcfg.carnot_control else 0.0
            for mg in self.optimizer.muon.param_groups:
                mg["torch_carnot_c"] = live_c

        mon_batches = (
            self.carnot_mon_batches
            if self.carnot_mon_batches
            else (self.val_batches if tcfg.carnot_control else [])
        )
        live_mon_loss: float | None = None
        if run_bpb and mon_batches and self._ema_live_params:
            self.model.eval()
            live_mon_res = evaluate_nll_and_bpb(
                self.model,
                mon_batches,
                self.token_bytes,
                device=self.device,
                precision=self.precision,  # type: ignore[arg-type]
            )
            live_mon_loss, _, _ = self._extract_loss_bpb(live_mon_res)

        with self._shadow_weights_context():
            shad_m_frob, shad_a_frob = self._compute_current_frob_norms()
            lrs = self.optimizer.current_lrs()
            eval_rec: dict[str, Any] = {
                "type": "eval",
                "step": self.start_step,
                "baseline_eval": True,
                "epoch": self.epoch,
                "tokens_seen": self.tokens_seen,
                "flops_so_far": round(self.flops_so_far, 1),
                "lr_muon": lrs.get("muon", 0.0),
                "lr_adamw": lrs.get("adamw", 0.0),
                "muon_frob": round(shad_m_frob, 4),
                "adamw_frob": round(shad_a_frob, 4),
                "loop_gains": [
                    round(float(g), 5) for g in self.raw_model.loop_gain_profile()
                ],
                "tok_per_sec": round(self._last_tok_per_sec, 1),
                "mfu_pct": round(self._last_mfu_pct, 2),
            }

            if run_bpb:
                self.model.eval()
                val_res = evaluate_nll_and_bpb(
                    self.model,
                    self.val_batches,
                    self.token_bytes,
                    device=self.device,
                    precision=self.precision,  # type: ignore[arg-type]
                )
                val_nll, val_bpb, val_ppl = self._extract_loss_bpb(val_res)
                eval_rec["val_loss"] = round(val_nll, 5)
                eval_rec["val_bpb"] = round(val_bpb, 5)
                eval_rec["val_ppl"] = round(val_ppl, 3)

                if mon_batches:
                    mon_res = evaluate_nll_and_bpb(
                        self.model,
                        mon_batches,
                        self.token_bytes,
                        device=self.device,
                        precision=self.precision,  # type: ignore[arg-type]
                    )
                    mon_nll, mon_bpb, _ = self._extract_loss_bpb(mon_res)
                    eff_live_nll = (
                        live_mon_loss if live_mon_loss is not None else mon_nll
                    )
                    t_gap = eff_live_nll - mon_nll
                    eval_rec["carnot_mon_loss"] = round(mon_nll, 5)
                    eval_rec["carnot_mon_bpb"] = round(mon_bpb, 5)
                    eval_rec["carnot_live_mon_loss"] = round(eff_live_nll, 5)
                    eval_rec["carnot_thermal_gap"] = round(t_gap, 5)
                    if tcfg.carnot_control:
                        if (
                            not self._carnot_val_history
                            or self._carnot_val_history[-1][0] != self.start_step
                        ):
                            self._carnot_val_history.append((self.start_step, mon_nll))
                        eval_rec["carnot_c"] = round(self._carnot_state_c, 5)
                        eval_rec["carnot_muon_mult"] = round(self._carnot_muon_mult, 5)
                        eval_rec["carnot_adamw_mult"] = round(
                            self._carnot_adamw_mult, 5
                        )
                elif tcfg.carnot_control:
                    eval_rec["carnot_c"] = round(self._carnot_state_c, 5)

            if run_core:
                bundle_path = Path(self.cfg.data.eval_bundle_dir)
                if bundle_path.exists():
                    self.raw_model.eval()
                    core_res = self._run_core_benchmark(bundle_path)
                    self._record_core_eval_metrics(eval_rec, core_res)

            if run_sample:
                self.raw_model.eval()
                raw_can = evaluate_canary_completions(
                    self.raw_model,
                    self.tokenizer,
                    tcfg.canary_prompts,
                    max_new_tokens=tcfg.sample_max_new_tokens,
                    device=self.device,
                    precision=self.precision,  # type: ignore[arg-type]
                )
                norm_can = self._normalize_canary_eval(raw_can)
                eval_rec["canary_mastery_pct"] = norm_can["canary_mastery_pct"]
                eval_rec["canary_category_scores"] = norm_can["canary_category_scores"]
                eval_rec["samples"] = norm_can["samples"]

            self._print_eval_summary(self.start_step, eval_rec)
            self._in_critical_io = True
            try:
                self._log_metrics(eval_rec)
            finally:
                self._in_critical_io = False
            self.model.train()
            return {k: v for k, v in eval_rec.items() if k != "type"}

    def train(self) -> dict[str, Any]:
        """Run the Causal LLM training loop and return the latest evaluation metrics dict."""
        self._print_banner()
        self._warmup_compiled_kernels()
        self.model.train()

        stream_iter = iter(self.train_stream)
        tcfg = self.cfg.training
        accum_steps = max(1, int(tcfg.grad_accum_steps))
        max_steps = int(tcfg.max_steps)
        micro_tokens = int(tcfg.device_batch_size) * int(self.cfg.data.seq_len)
        homeo_refresh_interval = max(1, min(10, int(tcfg.log_every), int(tcfg.eval_every)))

        window_loss_gpu = torch.zeros((), device=self.device, dtype=torch.float32)
        last_gnorm_gpu: torch.Tensor | None = None
        window_steps = 0
        window_tokens = 0
        window_t0 = time.perf_counter()
        last_eval_metrics: dict[str, Any] = {}
        last_done_step = self.start_step

        self._stop_requested = False
        self._interrupt_count = 0
        can_handle_signals = threading.current_thread() is threading.main_thread()
        prev_sigint: Any = None
        prev_sigterm: Any = None

        def _handle_stop_signal(signum: int, _frame: Any) -> None:
            self._interrupt_count += 1
            self._stop_requested = True
            sig_name = "SIGINT" if signum == signal.SIGINT else "SIGTERM"
            if self._interrupt_count == 1:
                self.console.print(
                    f"\n[yellow]⚠ {sig_name} received — completing current step & atomic checkpoint save "
                    f"before exiting (press Ctrl+C again to force abort)...[/yellow]"
                )
            elif not self._in_critical_io:
                raise KeyboardInterrupt
            else:
                self.console.print(
                    "[yellow]⚠ Atomic checkpoint save in progress — deferring abort until disk replace finishes...[/yellow]"
                )

        if can_handle_signals:
            prev_sigint = signal.signal(signal.SIGINT, _handle_stop_signal)
            prev_sigterm = signal.signal(signal.SIGTERM, _handle_stop_signal)

        was_gc_enabled = gc.isenabled()
        gc.collect()
        gc.freeze()
        gc.disable()

        try:
            if (
                self.start_step > 0
                and self.start_step < max_steps
                and not self._has_logged_eval_at_step(self.start_step)
            ):
                last_eval_metrics = self._run_resume_baseline_eval()
                window_t0 = time.perf_counter()

            if self._resume_rng_state is not None:
                self._restore_rng_state(self._resume_rng_state)
                self._resume_rng_state = None
            self.model.train()

            for step in range(self.start_step, max_steps):
                self.scheduler.step_optimizer(self.optimizer, step)
                if tcfg.carnot_control and step >= self.cfg.optim.warmup_steps:
                    base_m = self.scheduler.multiplier(step)
                    base_a = self.scheduler.adamw_multiplier(step)
                    self.optimizer.set_lr_multiplier(
                        base_m * self._carnot_muon_mult,
                        adamw_multiplier=base_a * self._carnot_adamw_mult,
                    )
                if self.optimizer.muon is not None:
                    live_c = float(self._carnot_state_c) if tcfg.carnot_control else 0.0
                    for mg in self.optimizer.muon.param_groups:
                        mg["torch_carnot_c"] = live_c
                self.optimizer.zero_grad(set_to_none=True)

                inv_accum = 1.0 / float(accum_steps)
                done_step = step + 1
                if (
                    self.epistemic_board is not None
                    and self.epistemic_board.probation_capacity > 0
                ):
                    self.epistemic_board.run_due_probation_classifications(
                        self.raw_model,
                        step=done_step,
                        max_sequences=min(8, int(tcfg.device_batch_size)),
                        autocast_ctx=get_autocast_context(self.device, self.precision),  # type: ignore[arg-type]
                    )

                for _ in range(accum_steps):
                    x_mb, y_mb = self._next_microbatch(stream_iter)
                    with get_autocast_context(self.device, self.precision):  # type: ignore[arg-type]
                        if self.epistemic_board is not None:
                            out = self.model(x_mb, labels=y_mb, loss_reduction="none")
                            assert out.loss is not None
                            tok_w = self.epistemic_board.compute_weights(
                                x_mb,
                                y_mb,
                                out.logits,
                                out.loss,
                                step=done_step,
                            )
                            valid_f = (y_mb != -1).to(tok_w.dtype)
                            w_eff = tok_w * valid_f
                            mb_loss = (out.loss * w_eff).sum() / w_eff.sum().clamp_min(1.0)
                        elif tcfg.muon_focus_sampling:
                            x_trunk = self.model(x_mb, return_pre_norm_hidden=True)
                            assert isinstance(x_trunk, torch.Tensor)
                            blend_rho = compute_focus_blend_rho(
                                step, tcfg.muon_focus_warmup_steps
                            )
                            mb_loss, _logits, _w_focus, focus_stats = (
                                forward_split_readout_loss(
                                    x_trunk,
                                    y_mb,
                                    norm_module=self.raw_model.final_norm,
                                    lm_head=self.raw_model.lm_head,
                                    ignore_index=-1,
                                    label_smoothing=0.0,
                                    cast_logits_fp32=True,
                                    easy_floor=tcfg.muon_focus_easy_floor,
                                    boost=tcfg.muon_focus_boost,
                                    margin_center=tcfg.muon_focus_margin_center,
                                    margin_width=tcfg.muon_focus_margin_width,
                                    outlier_floor=tcfg.muon_focus_outlier_floor,
                                    blend_rho=blend_rho,
                                )
                            )
                            self._focus_win_calls += 1
                            self._focus_win_knife_sum += focus_stats.knife_frac
                            if focus_stats.w_max > self._focus_win_w_max:
                                self._focus_win_w_max = focus_stats.w_max
                        else:
                            out = self.model(x_mb, labels=y_mb, return_logits=False)
                            assert out.loss is not None
                            mb_loss = out.loss
                        scaled_loss = (
                            mb_loss * inv_accum if accum_steps > 1 else mb_loss
                        )
                    self.grad_scaler.scale(scaled_loss).backward()
                    window_loss_gpu += scaled_loss.detach().float()
                    window_tokens += micro_tokens

                if self.grad_scaler.is_enabled():
                    for sub_opt in self.optimizer.optimizers:
                        self.grad_scaler.unscale_(sub_opt)

                is_last = done_step == max_steps
                is_log_step = (
                    (done_step % tcfg.log_every == 0)
                    or (done_step == self.start_step + 1)
                    or is_last
                )

                grad_norm_val: float | None = None
                if tcfg.max_grad_norm > 0.0:
                    last_gnorm_gpu = torch.nn.utils.clip_grad_norm_(
                        self.raw_model.parameters(),
                        tcfg.max_grad_norm,
                        foreach=(self.device.type == "cuda"),
                    ).detach()
                elif is_log_step:
                    grad_norm_val = self._compute_current_grad_norm()

                if self.grad_scaler.is_enabled():
                    for sub_opt in self.optimizer.optimizers:
                        self.grad_scaler.step(sub_opt)
                    self.grad_scaler.update()
                else:
                    self.optimizer.step()

                if (
                    self.homeo_muon_cap > 0.0 or self.homeo_adamw_cap > 0.0
                ) and (done_step % homeo_refresh_interval == 0 or done_step == 1):
                    self._refresh_homeostatic_norms(sync=False)

                self._apply_post_step_substrate_hooks(step)

                self.tokens_seen += micro_tokens * accum_steps
                self.flops_so_far = float(self.tokens_seen) * self.flops_per_token
                last_done_step = done_step
                window_steps += 1

                if is_log_step:
                    avg_loss = float((window_loss_gpu / max(1, window_steps)).item())
                    if grad_norm_val is None:
                        grad_norm_val = (
                            float(last_gnorm_gpu.item())
                            if last_gnorm_gpu is not None
                            else 0.0
                        )
                    dt_s = max(1e-6, time.perf_counter() - window_t0)
                    tok_s = window_tokens / dt_s
                    mfu_pct = (
                        100.0 * (tok_s * self.flops_per_token) / self.peak_device_flops
                        if self.peak_device_flops
                        else 0.0
                    )
                    self._last_tok_per_sec = tok_s
                    self._last_mfu_pct = mfu_pct
                    self._sync_homeostatic_norms()
                    log_m_frob, log_a_frob = self._compute_current_frob_norms()
                    if self.homeo_muon_cap <= 0.0 and self.homeo_adamw_cap <= 0.0:
                        self._last_muon_frob = log_m_frob
                        self._last_adamw_frob = log_a_frob

                    lrs = self.optimizer.current_lrs()
                    vram_str = ""
                    if self.device.type == "cuda":
                        gb = torch.cuda.max_memory_allocated(self.device) / (1024**3)
                        vram_str = f" | mfu={mfu_pct:.1f}% | vram={gb:.1f}G"

                    self.console.print(
                        f"[bold]step {done_step:>6d}/{max_steps}[/bold] | "
                        f"tok={self.tokens_seen / 1e6:,.2f}M | loss={avg_loss:.4f} | "
                        f"gnorm={grad_norm_val:.2f} | "
                        f"lr_m={lrs.get('muon', 0.0):.4e} lr_a={lrs.get('adamw', 0.0):.2e} | "
                        f"{tok_s:,.0f} tok/s{vram_str}"
                    )

                    train_rec: dict[str, Any] = {
                        "type": "train",
                        "step": done_step,
                        "epoch": self.epoch,
                        "tokens_seen": self.tokens_seen,
                        "flops_so_far": round(self.flops_so_far, 1),
                        "loss": round(avg_loss, 4),
                        "grad_norm": round(grad_norm_val, 4),
                        "lr_muon": lrs.get("muon", 0.0),
                        "lr_adamw": lrs.get("adamw", 0.0),
                        "muon": lrs.get("muon", 0.0),
                        "adamw": lrs.get("adamw", 0.0),
                        "muon_frob": round(log_m_frob, 4),
                        "adamw_frob": round(log_a_frob, 4),
                        "homeo_muon_wd": round(self._homeo_muon_wd_eff, 6),
                        "homeo_adamw_wd": round(self._homeo_adamw_wd_eff, 6),
                        "tok_per_sec": round(tok_s, 1),
                        "mfu_pct": round(mfu_pct, 2),
                    }
                    if tcfg.carnot_control:
                        train_rec["carnot_c"] = round(self._carnot_state_c, 5)
                    if tcfg.ema_shadow_decay > 0.0:
                        train_rec["ema_beta_eff"] = round(self._last_ema_beta_eff, 6)
                    if self.epistemic_board is not None:
                        train_rec.update(self.epistemic_board.pop_window_stats())
                    if tcfg.muon_focus_sampling:
                        train_rec["focus_knife_frac"] = round(
                            self._focus_win_knife_sum / max(1, self._focus_win_calls), 4
                        )
                        train_rec["focus_w_max"] = round(self._focus_win_w_max, 4)
                        self._focus_win_calls = 0
                        self._focus_win_knife_sum = 0.0
                        self._focus_win_w_max = 0.0

                    self._in_critical_io = True
                    try:
                        self._log_metrics(train_rec)
                    finally:
                        self._in_critical_io = False

                    window_loss_gpu.zero_()
                    window_steps = 0
                    window_tokens = 0
                    window_t0 = time.perf_counter()

                is_bpb_step = (
                    tcfg.eval_every > 0 and done_step % tcfg.eval_every == 0
                ) or is_last
                is_core_step = tcfg.core_every > 0 and (
                    done_step % tcfg.core_every == 0 or is_last
                )
                is_sample_step = (
                    tcfg.sample_every > 0
                    and bool(tcfg.canary_prompts)
                    and (done_step % tcfg.sample_every == 0 or is_last)
                )
                is_any_eval = is_bpb_step or is_core_step or is_sample_step
                is_save_step = (
                    (tcfg.save_every > 0 and done_step % tcfg.save_every == 0)
                    or is_last
                    or self._stop_requested
                )

                is_new_best_bpb = False
                is_new_best_core = False
                best_path = self.output_dir / "best.pt"
                best_core_path = self.output_dir / "best_core.pt"
                latest_path = self.output_dir / "latest.pt"

                if is_any_eval:
                    self._sync_homeostatic_norms()
                    mon_batches = (
                        self.carnot_mon_batches
                        if self.carnot_mon_batches
                        else (self.val_batches if tcfg.carnot_control else [])
                    )
                    live_mon_loss: float | None = None
                    if is_bpb_step and mon_batches and self._ema_live_params:
                        self.model.eval()
                        live_mon_res = evaluate_nll_and_bpb(
                            self.model,
                            mon_batches,
                            self.token_bytes,
                            device=self.device,
                            precision=self.precision,  # type: ignore[arg-type]
                        )
                        live_mon_loss, _, _ = self._extract_loss_bpb(live_mon_res)

                    with self._shadow_weights_context():
                        shad_m_frob, shad_a_frob = self._compute_current_frob_norms()
                        lrs = self.optimizer.current_lrs()
                        eval_rec: dict[str, Any] = {
                            "type": "eval",
                            "step": done_step,
                            "epoch": self.epoch,
                            "tokens_seen": self.tokens_seen,
                            "flops_so_far": round(self.flops_so_far, 1),
                            "lr_muon": lrs.get("muon", 0.0),
                            "lr_adamw": lrs.get("adamw", 0.0),
                            "muon_frob": round(shad_m_frob, 4),
                            "adamw_frob": round(shad_a_frob, 4),
                            "loop_gains": [
                                round(float(g), 5)
                                for g in self.raw_model.loop_gain_profile()
                            ],
                            "tok_per_sec": round(self._last_tok_per_sec, 1),
                            "mfu_pct": round(self._last_mfu_pct, 2),
                        }

                        if is_bpb_step:
                            self.model.eval()
                            val_res = evaluate_nll_and_bpb(
                                self.model,
                                self.val_batches,
                                self.token_bytes,
                                device=self.device,
                                precision=self.precision,  # type: ignore[arg-type]
                            )
                            val_nll, val_bpb, val_ppl = self._extract_loss_bpb(
                                val_res
                            )
                            eval_rec["val_loss"] = round(val_nll, 5)
                            eval_rec["val_bpb"] = round(val_bpb, 5)
                            eval_rec["val_ppl"] = round(val_ppl, 3)

                            if val_nll < self.best_val_loss:
                                self.best_val_loss = val_nll
                            if val_bpb < self.best_val_bpb:
                                self.best_val_bpb = val_bpb
                                is_new_best_bpb = True

                            if mon_batches:
                                mon_res = evaluate_nll_and_bpb(
                                    self.model,
                                    mon_batches,
                                    self.token_bytes,
                                    device=self.device,
                                    precision=self.precision,  # type: ignore[arg-type]
                                )
                                mon_nll, mon_bpb, _ = self._extract_loss_bpb(
                                    mon_res
                                )
                                eff_live_nll = (
                                    live_mon_loss
                                    if live_mon_loss is not None
                                    else mon_nll
                                )
                                t_gap = eff_live_nll - mon_nll
                                eval_rec["carnot_mon_loss"] = round(mon_nll, 5)
                                eval_rec["carnot_mon_bpb"] = round(mon_bpb, 5)
                                eval_rec["carnot_live_mon_loss"] = round(
                                    eff_live_nll, 5
                                )
                                eval_rec["carnot_thermal_gap"] = round(t_gap, 5)
                                if tcfg.carnot_control:
                                    prog_1k, target_gap = (
                                        self._step_carnot_controller(
                                            done_step, mon_nll, t_gap
                                        )
                                    )
                                    eval_rec["carnot_prog_1k"] = round(prog_1k, 5)
                                    eval_rec["carnot_target_gap"] = round(
                                        target_gap, 5
                                    )
                                    eval_rec["carnot_c"] = round(
                                        self._carnot_state_c, 5
                                    )
                                    eval_rec["carnot_muon_mult"] = round(
                                        self._carnot_muon_mult, 5
                                    )
                                    eval_rec["carnot_adamw_mult"] = round(
                                        self._carnot_adamw_mult, 5
                                    )
                                    next_s = min(done_step, max(0, max_steps - 1))
                                    if next_s >= self.cfg.optim.warmup_steps:
                                        eval_rec["lr_muon"] = (
                                            float(self.cfg.optim.muon_lr)
                                            * self.scheduler.multiplier(next_s)
                                            * self._carnot_muon_mult
                                        )
                                        eval_rec["lr_adamw"] = (
                                            float(self.cfg.optim.adamw_lr)
                                            * self.scheduler.adamw_multiplier(next_s)
                                            * self._carnot_adamw_mult
                                        )
                            elif tcfg.carnot_control:
                                eval_rec["carnot_c"] = round(
                                    self._carnot_state_c, 5
                                )

                        # Variable-shape CORE & canary generation ALWAYS run on unwrapped `self.raw_model`!
                        if is_core_step:
                            bundle_path = Path(self.cfg.data.eval_bundle_dir)
                            if bundle_path.exists():
                                self.raw_model.eval()
                                core_res = self._run_core_benchmark(bundle_path)
                                cm_val = self._record_core_eval_metrics(
                                    eval_rec, core_res
                                )
                                if cm_val > self.best_core_metric:
                                    self.best_core_metric = cm_val
                                    is_new_best_core = True

                        if is_sample_step:
                            self.raw_model.eval()
                            raw_can = evaluate_canary_completions(
                                self.raw_model,
                                self.tokenizer,
                                tcfg.canary_prompts,
                                max_new_tokens=tcfg.sample_max_new_tokens,
                                device=self.device,
                                precision=self.precision,  # type: ignore[arg-type]
                            )
                            norm_can = self._normalize_canary_eval(raw_can)
                            eval_rec["canary_mastery_pct"] = norm_can[
                                "canary_mastery_pct"
                            ]
                            eval_rec["canary_category_scores"] = norm_can[
                                "canary_category_scores"
                            ]
                            eval_rec["samples"] = norm_can["samples"]

                        self._print_eval_summary(done_step, eval_rec)
                        last_eval_metrics = {
                            k: v for k, v in eval_rec.items() if k != "type"
                        }
                        self._in_critical_io = True
                        try:
                            self._log_metrics(eval_rec)
                        finally:
                            self._in_critical_io = False
                        self.model.train()
                        window_t0 = time.perf_counter()

                # Execute deterministic post-Carnot Wake-Consolidate condensation BEFORE saving
                # checkpoints so Carnot always reads the true pre-snap thermal gap while any checkpoint
                # saved on `done_step` captures the exact post-snap `live_model_state_dict` (`0-ULP` resume).
                if self._apply_punctuated_belay_condensation(done_step):
                    self.console.print(
                        f"  [magenta][Condense][/magenta] step {done_step:,} post-Carnot stroke "
                        f"(M={tcfg.belay_snap_muon_alpha:g}, E={tcfg.belay_snap_embed_alpha:g}, "
                        f"N={tcfg.belay_snap_norm_alpha:g})"
                    )
                    window_t0 = time.perf_counter()

                any_new_champ = is_new_best_bpb or is_new_best_core
                if is_save_step or any_new_champ:
                    self._sync_homeostatic_norms()
                    with self._shadow_weights_context():
                        if True:
                            ckpt_metrics_payload = {
                                **last_eval_metrics,
                                "muon_frob": round(self._last_muon_frob, 4),
                                "adamw_frob": round(self._last_adamw_frob, 4),
                                "homeo_muon_wd": round(self._homeo_muon_wd_eff, 6),
                                "homeo_adamw_wd": round(self._homeo_adamw_wd_eff, 6),
                                "carnot_c": round(self._carnot_state_c, 5),
                                "ema_beta_eff": round(self._last_ema_beta_eff, 6),
                            }
                            best_core_out = (
                                self.best_core_metric
                                if math.isfinite(self.best_core_metric)
                                else float("-inf")
                            )
                            full_dl_state = self._dataloader_state
                            if hasattr(self.train_stream, "state_dict") and callable(
                                getattr(self.train_stream, "state_dict")
                            ):
                                try:
                                    full_dl_state = self.train_stream.state_dict(  # type: ignore[attr-defined]
                                        include_buffer=True
                                    )
                                except TypeError:
                                    full_dl_state = self.train_stream.state_dict()  # type: ignore[attr-defined]
                            live_sd_payload = self._export_live_model_state_dict()
                            ema_fp32_payload = (
                                self._ema_shadow_fp32 if self._ema_shadow_fp32 else None
                            )
                            trainer_state_payload = self._build_trainer_state_payload()
                            self._in_critical_io = True
                            try:
                                if is_save_step:
                                    save_llm_checkpoint(
                                        latest_path,
                                        model=self.raw_model,
                                        cfg=self.cfg,
                                        tokenizer_meta=self.tokenizer.metadata(),
                                        optimizer=self.optimizer,
                                        dataloader_state=full_dl_state,
                                        live_model_state_dict=live_sd_payload,
                                        ema_shadow_fp32=ema_fp32_payload,
                                        trainer_state=trainer_state_payload,
                                        step=done_step,
                                        epoch=self.epoch,
                                        tokens_seen=self.tokens_seen,
                                        best_val_loss=self.best_val_loss,
                                        best_val_bpb=self.best_val_bpb,
                                        best_core_metric=best_core_out,
                                        metrics=ckpt_metrics_payload,
                                        before_replace=self._stage_previous_latest_for_archive,
                                    )
                                    self._prev_latest_step = done_step
                                    if is_new_best_bpb:
                                        linked = self._atomic_hardlink_or_copy(
                                            latest_path, best_path
                                        )
                                        tag = (
                                            " (hardlinked to latest.pt)"
                                            if linked
                                            else ""
                                        )
                                        self.console.print(
                                            f"  [bold green]Saved new best-BPB checkpoint[/bold green] "
                                            f"(val_bpb={self.best_val_bpb:.4f}) -> {best_path}{tag}"
                                        )
                                    if is_new_best_core:
                                        linked = self._atomic_hardlink_or_copy(
                                            latest_path, best_core_path
                                        )
                                        tag = " (hardlinked)" if linked else ""
                                        self.console.print(
                                            f"  [bold cyan]Saved new best-CORE checkpoint[/bold cyan] "
                                            f"(CORE={self.best_core_metric:.4f}) -> {best_core_path}{tag}"
                                        )
                                    if (
                                        is_last
                                        and self.archive_run_dir is not None
                                        and self._archive_pool is not None
                                    ):
                                        final_dest = (
                                            self.archive_run_dir
                                            / f"step_{done_step:06d}.pt"
                                        )
                                        if not final_dest.exists():
                                            self._archive_pool.submit(
                                                shutil.copy2,
                                                str(latest_path),
                                                str(final_dest),
                                            )
                                else:
                                    src_champ: Path | None = None
                                    for flag, dest_p, label in (
                                        (is_new_best_bpb, best_path, "best-BPB"),
                                        (
                                            is_new_best_core,
                                            best_core_path,
                                            "best-CORE",
                                        ),
                                    ):
                                        if not flag:
                                            continue
                                        if src_champ is None:
                                            save_llm_checkpoint(
                                                dest_p,
                                                model=self.raw_model,
                                                cfg=self.cfg,
                                                tokenizer_meta=self.tokenizer.metadata(),
                                                optimizer=self.optimizer,
                                                dataloader_state=full_dl_state,
                                                live_model_state_dict=live_sd_payload,
                                                ema_shadow_fp32=ema_fp32_payload,
                                                trainer_state=trainer_state_payload,
                                                step=done_step,
                                                epoch=self.epoch,
                                                tokens_seen=self.tokens_seen,
                                                best_val_loss=self.best_val_loss,
                                                best_val_bpb=self.best_val_bpb,
                                                best_core_metric=best_core_out,
                                                metrics=ckpt_metrics_payload,
                                            )
                                            src_champ = dest_p
                                        else:
                                            self._atomic_hardlink_or_copy(
                                                src_champ, dest_p
                                            )
                                        self.console.print(
                                            f"  [bold green]Saved new {label} checkpoint[/bold green] -> {dest_p}"
                                        )
                            finally:
                                self._in_critical_io = False
                            gc.collect()

                if self._stop_requested:
                    self.console.print(
                        f"[bold yellow]✓ Stopped cleanly after step {last_done_step:,} "
                        f"(latest.pt @ step {self._prev_latest_step or last_done_step:,}). "
                        f"Flushing pending archive writes...[/bold yellow]"
                    )
                    break
        finally:
            if hasattr(gc, "unfreeze"):
                gc.unfreeze()
            if was_gc_enabled:
                gc.enable()
            gc.collect()
            if hasattr(self.train_stream, "close") and callable(
                getattr(self.train_stream, "close")
            ):
                try:
                    self.train_stream.close()  # type: ignore[attr-defined]
                except Exception:
                    pass
            if self._archive_pool is not None:
                self._archive_pool.shutdown(wait=True)
            if can_handle_signals:
                if prev_sigint is not None:
                    signal.signal(signal.SIGINT, prev_sigint)
                if prev_sigterm is not None:
                    signal.signal(signal.SIGTERM, prev_sigterm)

        return last_eval_metrics

    def _print_eval_summary(self, step: int, rec: dict[str, Any]) -> None:
        parts = [f"[green]eval step {step:,}[/green]"]
        if "val_bpb" in rec and "val_loss" in rec:
            parts.append(
                f"val_bpb=[bold]{rec['val_bpb']:.4f}[/bold] | val_nll={rec['val_loss']:.4f} (ppl={rec.get('val_ppl', 0.0):.2f})"
            )
        if "core_v2_metric" in rec and "core_metric" in rec:
            nc_val = float(rec.get("core_nc_metric", rec["core_metric"]))
            v2_val = float(rec["core_v2_metric"])
            parts.append(
                f"COREv2=[bold cyan]{v2_val:.4f}[/bold cyan] "
                f"(COREnc=[cyan]{nc_val:.4f}[/cyan])"
            )
        elif "core_metric" in rec:
            parts.append(f"CORE=[bold cyan]{rec['core_metric']:.4f}[/bold cyan]")
        if "canary_mastery_pct" in rec:
            parts.append(
                f"Canary=[bold magenta]{rec['canary_mastery_pct']:.1f}%[/bold magenta]"
            )
        self.console.print(" | ".join(parts))

        if "carnot_thermal_gap" in rec and (
            self.cfg.training.carnot_control or self.cfg.training.ema_shadow_decay > 0.0
        ):
            msg = (
                f"  [cyan][Carnot][/cyan] mon_ema={rec['carnot_mon_loss']:.4f} | "
                f"mon_live={rec['carnot_live_mon_loss']:.4f} | gap={rec['carnot_thermal_gap']:+.4f}"
            )
            if self.cfg.training.carnot_control and "carnot_c" in rec:
                msg += (
                    f" -> target={rec.get('carnot_target_gap', 0.0):.4f} | "
                    f"c={rec['carnot_c']:.3f} (m_muon={self._carnot_muon_mult:.3f}, m_adamw={self._carnot_adamw_mult:.3f})"
                )
            self.console.print(msg)
