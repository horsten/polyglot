"""Typed configuration system with YAML serialization and CLI dot-path overrides.

Every component of Polyglot (model architecture, dataset pipeline, hybrid Muon+AdamW
optimizer, training loop, and decoding) is controlled through nested dataclasses.
Checkpoints store the full serialized `PolyglotConfig`, making trained models completely
self-describing at inference time.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field, fields, is_dataclass
import math
from pathlib import Path
from typing import Any, Literal

import yaml

from polyglot.storage import StorageConfig

FFNType = Literal["swiglu", "gelu", "relu", "relu_sq"]
NormType = Literal["rmsnorm", "layernorm"]
PosEncodingType = Literal["rope", "sinusoidal", "learned"]
DirectionType = Literal["both", "da-en", "en-da"]
MuonBackendType = Literal["custom", "torch"]
MuonOrthoType = Literal["newton_schulz", "polar_express"]
MuonLRScaleType = Literal["spectral", "rms_adamw", "none"]
MuonWDScheduleType = Literal["constant", "coupled_lr"]
SchedulerType = Literal[
    "wsd",
    "wsd_linear",
    "wsd_sqrt",
    "wsd_quad",
    "wsd_power",
    "wsd_hybrid",
    "inv_sqrt",
    "cosine",
    "constant",
]
PrecisionType = Literal["bf16", "fp16", "fp32"]


@dataclass
class ModelConfig:
    """Encoder-Decoder Transformer architecture hyperparameters.

    Default values produce a 60.31M-parameter model whose matrix dimensions
    (512, 1792, 16384, head_dim=64) are all multiples of 64/256 for peak Tensor Core
    efficiency on Blackwell (RTX 5090).
    """

    vocab_size: int = 16_384
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int | None = None  # Defaults to n_heads (standard MHA); < n_heads enables GQA
    n_encoder_layers: int = 6
    n_decoder_layers: int = 6
    encoder_loops: int = 1  # Recursive passes over inner encoder core [E_1..E_{L-2}] (`1` = standard unlooped)
    decoder_loops: int = 1  # Recursive passes over inner decoder core [D_1..D_{L-2}] (`1` = standard unlooped)
    d_ff: int = 1_792
    ffn_type: FFNType = "swiglu"
    encoder_ffn_type: FFNType | None = None
    decoder_ffn_type: FFNType | None = None
    encoder_d_ff: int | None = None
    decoder_d_ff: int | None = None
    norm_type: NormType = "rmsnorm"
    norm_eps: float = 1e-6
    pos_encoding: PosEncodingType = "rope"
    rope_theta: float = 10_000.0
    rope_in_cross_attention: bool = False
    max_seq_len: int = 256
    dropout: float = 0.1
    attention_dropout: float = 0.0
    bias: bool = False
    tie_embeddings: bool = True
    scale_embeddings: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})."
            )
        kv_heads = self.effective_kv_heads
        if self.n_heads % kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({kv_heads})."
            )
        if self.pos_encoding == "rope" and (self.head_dim % 2 != 0):
            raise ValueError(f"RoPE requires an even head_dim, got {self.head_dim}.")
        if self.ffn_type not in ("swiglu", "gelu", "relu", "relu_sq"):
            raise ValueError(f"Unsupported ffn_type: {self.ffn_type!r}")
        if isinstance(self.d_ff, bool) or not isinstance(self.d_ff, int) or self.d_ff < 1:
            raise ValueError(f"d_ff must be an int >= 1, got {self.d_ff!r}")
        if self.encoder_ffn_type is not None and self.encoder_ffn_type not in (
            "swiglu",
            "gelu",
            "relu",
            "relu_sq",
        ):
            raise ValueError(f"Unsupported encoder_ffn_type: {self.encoder_ffn_type!r}")
        if self.decoder_ffn_type is not None and self.decoder_ffn_type not in (
            "swiglu",
            "gelu",
            "relu",
            "relu_sq",
        ):
            raise ValueError(f"Unsupported decoder_ffn_type: {self.decoder_ffn_type!r}")
        if self.encoder_d_ff is not None and (
            isinstance(self.encoder_d_ff, bool)
            or not isinstance(self.encoder_d_ff, int)
            or self.encoder_d_ff < 1
        ):
            raise ValueError(f"encoder_d_ff must be an int >= 1, got {self.encoder_d_ff!r}")
        if self.decoder_d_ff is not None and (
            isinstance(self.decoder_d_ff, bool)
            or not isinstance(self.decoder_d_ff, int)
            or self.decoder_d_ff < 1
        ):
            raise ValueError(f"decoder_d_ff must be an int >= 1, got {self.decoder_d_ff!r}")
        if self.norm_type not in ("rmsnorm", "layernorm"):
            raise ValueError(f"Unsupported norm_type: {self.norm_type!r}")
        if self.pos_encoding not in ("rope", "sinusoidal", "learned"):
            raise ValueError(f"Unsupported pos_encoding: {self.pos_encoding!r}")
        if isinstance(self.encoder_loops, bool) or not isinstance(self.encoder_loops, int) or self.encoder_loops < 1:
            raise ValueError(f"encoder_loops must be an int >= 1, got {self.encoder_loops!r}")
        if isinstance(self.decoder_loops, bool) or not isinstance(self.decoder_loops, int) or self.decoder_loops < 1:
            raise ValueError(f"decoder_loops must be an int >= 1, got {self.decoder_loops!r}")

    @property
    def effective_encoder_layers(self) -> int:
        if self.encoder_loops <= 1 or self.n_encoder_layers <= 0:
            return self.n_encoder_layers
        inner = self.n_encoder_layers - 2 if self.n_encoder_layers >= 3 else self.n_encoder_layers
        return self.n_encoder_layers + (self.encoder_loops - 1) * inner

    @property
    def effective_decoder_layers(self) -> int:
        if self.decoder_loops <= 1 or self.n_decoder_layers <= 0:
            return self.n_decoder_layers
        inner = self.n_decoder_layers - 2 if self.n_decoder_layers >= 3 else self.n_decoder_layers
        return self.n_decoder_layers + (self.decoder_loops - 1) * inner

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def effective_kv_heads(self) -> int:
        return self.n_heads if self.n_kv_heads is None else self.n_kv_heads

    @property
    def effective_encoder_ffn_type(self) -> FFNType:
        return self.ffn_type if self.encoder_ffn_type is None else self.encoder_ffn_type

    @property
    def effective_decoder_ffn_type(self) -> FFNType:
        return self.ffn_type if self.decoder_ffn_type is None else self.decoder_ffn_type

    @property
    def effective_encoder_d_ff(self) -> int:
        return self.d_ff if self.encoder_d_ff is None else self.encoder_d_ff

    @property
    def effective_decoder_d_ff(self) -> int:
        return self.d_ff if self.decoder_d_ff is None else self.decoder_d_ff


@dataclass
class DataConfig:
    """Dataset downloading, quality filtering, BPE tokenizer, and batching settings."""

    dataset_name: str = "Helsinki-NLP/opus-100"
    dataset_config: str = "da-en"
    extra_datasets: list[dict[str, Any]] = field(default_factory=list)
    data_dir: str = "data/opus100_da_en"
    direction: DirectionType = "both"
    max_train_pairs: int | None = None
    max_val_pairs: int = 2_000
    max_test_pairs: int = 2_000
    min_chars: int = 2
    max_chars: int = 600
    max_length_ratio: float = 3.0
    deduplicate: bool = True
    tokenizer_sample_pairs: int = 500_000
    min_token_frequency: int = 2
    num_workers: int = 4

    def __post_init__(self) -> None:
        if self.direction not in ("both", "da-en", "en-da"):
            raise ValueError(f"Unsupported translation direction: {self.direction!r}")


@dataclass
class OptimConfig:
    """Hybrid Muon + AdamW optimizer and learning-rate schedule hyperparameters.

    Muon optimizes all internal 2D hidden-layer weight matrices via Newton-Schulz
    orthogonalization, while AdamW optimizes token embeddings, output projection
    heads (if untied), normalization parameters, and biases.
    """

    muon_backend: MuonBackendType = "custom"
    muon_ortho: MuonOrthoType = "newton_schulz"
    muon_lr: float = 0.02
    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    muon_ns_steps: int = 5
    muon_pe_l0: str = "1e-3"
    muon_weight_decay: float = 0.01
    muon_wd_schedule: MuonWDScheduleType = "constant"
    muon_wd_min_ratio: float = 0.0  # Floor ratio in [0, 1] when muon_wd_schedule == 'coupled_lr'
    muon_lr_scale: MuonLRScaleType = "spectral"
    muon_normuon: bool = False
    muon_beta2: float = 0.9
    muon_cautious_wd: bool = False
    muon_equipartition: bool = False
    muon_subspace_torch: bool = False
    muon_torch_beta: float = 0.99
    muon_torch_simmer: float = 0.55
    muon_torch_gain: float = 2.50
    muon_torch_normalize_rms: bool = False
    muon_torch_carnot_coupled: bool = False
    muon_torch_trace_norm: bool = False
    muon_torch_alpha: float = 0.65
    muon_polar_notch_kappa: float = 0.0
    muon_polar_notch_power: int = 2
    muon_fused_step: bool = True
    muon_fp64: bool = False
    muon_fp64_stages: int | None = None
    muon_fp64_square_only: bool = True

    adamw_lr: float = 6e-4
    adamw_betas: tuple[float, float] = (0.9, 0.95)
    adamw_eps: float = 1e-8
    adamw_weight_decay: float = 0.01

    max_grad_norm: float = 1.0
    scheduler: SchedulerType = "wsd"
    wsd_power: float = 1.5  # Exponent q in (1 - progress)^q when scheduler == 'wsd_power'
    hybrid_knee_ratio: float = 0.36  # Progress p_k in (0, 1) where wsd_hybrid hands off quad -> linear
    hybrid_knee_lr_ratio: float = 0.22  # Multiplier m_k in (0, 1 - p_k] at p = p_k for C1 hand-off
    inv_sqrt_tau: float = 8_000.0  # Horizon-free post-warmup cooling timescale tau_0 in (1 + dt/tau_0)^(-p)
    inv_sqrt_power: float = 0.5  # Anytime power exponent p in (0, 2] when scheduler == 'inv_sqrt'
    warmup_steps: int = 1_500
    decay_ratio: float = 0.2
    min_lr_ratio: float = 0.1

    # Optional decoupled AdamW schedule overrides (inherit Muon's primary schedule fields when None)
    adamw_scheduler: SchedulerType | None = None
    adamw_wsd_power: float | None = None
    adamw_decay_ratio: float | None = None
    adamw_min_lr_ratio: float | None = None

    # Optional matched-compute linear cooldown probe override (for `step >= cooldown_start_step`,
    # linearly ramps multiplier from `cooldown_start_mult` down to `min_lr_ratio` at `max_steps`)
    cooldown_start_step: int | None = None
    cooldown_start_mult: float | None = None

    # Optional decoupled resurrection / re-warmup envelope when branching/extending a run at
    # `reheat_start_step`: linearly blends each optimizer arm from `reheat_start_mult` onto the
    # active schedule curve over `*_reheat_warmup_steps` (`0` = skip warmup, jump straight onto curve).
    reheat_start_step: int | None = None
    reheat_start_mult: float = 0.0
    muon_reheat_warmup_steps: int = 0
    adamw_reheat_warmup_steps: int = 0

    # Non-melting crystal revival & weight-space programming controls (all opt-in, default off):
    # - `muon_tikhonov_gate`: Tikhonov noise-gate multiple `c` (`tau = c / sqrt(min(M, N))`) inside
    #   Polar Express so singular modes below the Marchenko-Pastur hiss floor damp smoothly to 0.
    # - `crystal_anchor_wd`: Elastic restoring spring `-lr * crystal_anchor_wd * (W - W_crystal)`
    #   anchoring 2D weights & embeddings to the initial resumed crystal instead of origin `0`.
    # - `precharge_zero_lr_steps`: Number of initial resumed steps held at `lr = 0.0` to populate
    #   clean cross-corpus momentum & second-moment buffers before moving weights.
    # - `reset_momentum_on_resume`: Zero momentum buffers upon resume before pre-charging.
    # - `svd_lock_rank_ratio`: Fraction `r in [0, 1)` of top singular modes `(U_k, V_k)` locked to
    #   exact crystal core `U_k^T W(t) V_k == Sigma_k` (`0` gauge drift, orthogonal tail plasticity).
    muon_tikhonov_gate: float = 0.0
    muon_coherence_gamma: float = 0.0
    muon_coherence_min_mult: float = 0.08
    crystal_anchor_wd: float = 0.0
    precharge_zero_lr_steps: int = 0
    reset_momentum_on_resume: bool = False
    svd_lock_rank_ratio: float = 0.0

    def __post_init__(self) -> None:
        valid_schedulers = (
            "wsd",
            "wsd_linear",
            "wsd_sqrt",
            "wsd_quad",
            "wsd_power",
            "wsd_hybrid",
            "inv_sqrt",
            "cosine",
            "constant",
        )
        if isinstance(self.adamw_betas, list):
            self.adamw_betas = (float(self.adamw_betas[0]), float(self.adamw_betas[1]))
        if self.muon_backend not in ("custom", "torch"):
            raise ValueError(f"Unsupported muon_backend: {self.muon_backend!r}")
        if self.muon_ortho not in ("newton_schulz", "polar_express"):
            raise ValueError(f"Unsupported muon_ortho: {self.muon_ortho!r}")
        if isinstance(self.muon_pe_l0, (int, float)) and not isinstance(self.muon_pe_l0, bool):
            raw_s = f"{self.muon_pe_l0:.6e}" if self.muon_pe_l0 < 1e-2 else f"{self.muon_pe_l0:g}"
            mant, _, exp = raw_s.partition("e")
            if exp:
                mant = mant.rstrip("0").rstrip(".")
                sign = "-" if exp.startswith("-") else ""
                digits = exp.lstrip("+-").lstrip("0") or "0"
                self.muon_pe_l0 = f"{mant}e{sign}{digits}"
            else:
                self.muon_pe_l0 = raw_s
        if not isinstance(self.muon_pe_l0, str) or not self.muon_pe_l0.strip():
            raise ValueError(f"muon_pe_l0 must be a non-empty numeric string, got {self.muon_pe_l0!r}")
        try:
            pe_l0_val = float(self.muon_pe_l0)
        except ValueError as exc:
            raise ValueError(f"muon_pe_l0 must parse as a positive float in (0, 1), got {self.muon_pe_l0!r}") from exc
        if not (0.0 < pe_l0_val < 1.0):
            raise ValueError(f"muon_pe_l0 must lie strictly in (0, 1), got {self.muon_pe_l0!r}")
        if not isinstance(self.muon_equipartition, bool):
            raise ValueError(
                f"muon_equipartition must be a bool, got {self.muon_equipartition!r}"
            )
        if self.muon_equipartition and self.muon_backend == "torch":
            raise ValueError(
                "optim.muon_equipartition=True requires optim.muon_backend='custom'."
            )
        if not isinstance(self.muon_subspace_torch, bool):
            raise ValueError(
                f"muon_subspace_torch must be a bool, got {self.muon_subspace_torch!r}"
            )
        if not isinstance(self.muon_torch_normalize_rms, bool):
            raise ValueError(
                f"muon_torch_normalize_rms must be a bool, got {self.muon_torch_normalize_rms!r}"
            )
        if not isinstance(self.muon_torch_carnot_coupled, bool):
            raise ValueError(
                f"muon_torch_carnot_coupled must be a bool, got {self.muon_torch_carnot_coupled!r}"
            )
        if not isinstance(self.muon_torch_trace_norm, bool):
            raise ValueError(
                f"muon_torch_trace_norm must be a bool, got {self.muon_torch_trace_norm!r}"
            )
        if not isinstance(self.muon_fused_step, bool):
            raise ValueError(
                f"muon_fused_step must be a bool, got {self.muon_fused_step!r}"
            )
        if (
            isinstance(self.muon_polar_notch_kappa, bool)
            or not isinstance(self.muon_polar_notch_kappa, (int, float))
            or not (
                math.isfinite(float(self.muon_polar_notch_kappa))
                and 0.0 <= float(self.muon_polar_notch_kappa) <= 0.95
            )
        ):
            raise ValueError(
                f"muon_polar_notch_kappa must lie in [0.0, 0.95], got {self.muon_polar_notch_kappa!r}"
            )
        self.muon_polar_notch_kappa = float(self.muon_polar_notch_kappa)
        if isinstance(self.muon_polar_notch_power, bool) or self.muon_polar_notch_power not in (1, 2):
            raise ValueError(
                f"muon_polar_notch_power must be 1 or 2, got {self.muon_polar_notch_power!r}"
            )
        if self.muon_polar_notch_kappa > 0.0 and self.muon_backend == "torch":
            raise ValueError(
                "optim.muon_polar_notch_kappa > 0 requires optim.muon_backend='custom'."
            )
        if (
            isinstance(self.muon_torch_alpha, bool)
            or not isinstance(self.muon_torch_alpha, (int, float))
            or not math.isfinite(float(self.muon_torch_alpha))
            or not (0.0 <= float(self.muon_torch_alpha) < 1.0)
        ):
            raise ValueError(
                f"muon_torch_alpha must lie in [0, 1), got {self.muon_torch_alpha!r}"
            )
        if self.muon_subspace_torch and self.muon_backend == "torch":
            raise ValueError(
                "optim.muon_subspace_torch=True requires optim.muon_backend='custom'."
            )
        if (
            isinstance(self.muon_torch_beta, bool)
            or not isinstance(self.muon_torch_beta, (int, float))
            or not math.isfinite(float(self.muon_torch_beta))
            or not (0.0 <= float(self.muon_torch_beta) < 1.0)
        ):
            raise ValueError(
                f"muon_torch_beta must lie in [0, 1), got {self.muon_torch_beta!r}"
            )
        if self.muon_subspace_torch and float(self.muon_torch_beta) <= 0.0:
            raise ValueError(
                f"muon_torch_beta must lie strictly in (0, 1) when muon_subspace_torch=True, got {self.muon_torch_beta!r}"
            )
        if (
            isinstance(self.muon_torch_simmer, bool)
            or not isinstance(self.muon_torch_simmer, (int, float))
            or not (math.isfinite(float(self.muon_torch_simmer)) and float(self.muon_torch_simmer) > 0.0)
        ):
            raise ValueError(
                f"muon_torch_simmer must be > 0, got {self.muon_torch_simmer!r}"
            )
        if (
            isinstance(self.muon_torch_gain, bool)
            or not isinstance(self.muon_torch_gain, (int, float))
            or not (math.isfinite(float(self.muon_torch_gain)) and float(self.muon_torch_gain) >= 0.0)
        ):
            raise ValueError(
                f"muon_torch_gain must be >= 0, got {self.muon_torch_gain!r}"
            )
        if self.muon_subspace_torch and not self.muon_torch_trace_norm:
            beta_v = float(self.muon_torch_beta)
            min_conductivity = float(self.muon_torch_simmer) - float(self.muon_torch_gain) * (
                (1.0 - beta_v) / (1.0 + beta_v)
            )
            if not (min_conductivity > 0.0):
                raise ValueError(
                    f"Subspace-Torch requires positive-definite conductivity "
                    f"muon_torch_simmer - muon_torch_gain * (1 - beta)/(1 + beta) > 0, "
                    f"got {min_conductivity:.6f} (simmer={self.muon_torch_simmer}, "
                    f"gain={self.muon_torch_gain}, beta={self.muon_torch_beta})."
                )
        if not isinstance(self.muon_fp64, bool):
            raise ValueError(f"muon_fp64 must be a bool, got {self.muon_fp64!r}")
        if not isinstance(self.muon_fp64_square_only, bool):
            raise ValueError(
                f"muon_fp64_square_only must be a bool, got {self.muon_fp64_square_only!r}"
            )
        if self.muon_fp64 and self.muon_backend == "torch":
            raise ValueError(
                "optim.muon_fp64=True requires optim.muon_backend='custom' "
                "(native torch.optim.Muon hardcodes bfloat16 orthogonalization)."
            )
        if self.muon_fp64_stages is not None:
            if isinstance(self.muon_fp64_stages, bool) or not isinstance(
                self.muon_fp64_stages, int
            ):
                raise ValueError(
                    f"muon_fp64_stages must be an int >= 0 or None, got {self.muon_fp64_stages!r}"
                )
            if self.muon_fp64_stages < 0:
                raise ValueError(
                    f"muon_fp64_stages must be >= 0, got {self.muon_fp64_stages}"
                )
            if not self.muon_fp64:
                raise ValueError(
                    "optim.muon_fp64_stages requires optim.muon_fp64=True."
                )
        if self.muon_lr_scale not in ("spectral", "rms_adamw", "none"):
            raise ValueError(f"Unsupported muon_lr_scale: {self.muon_lr_scale!r}")
        if self.muon_wd_schedule not in ("constant", "coupled_lr"):
            raise ValueError(f"Unsupported muon_wd_schedule: {self.muon_wd_schedule!r}")
        if not (0.0 <= self.muon_wd_min_ratio <= 1.0):
            raise ValueError(f"muon_wd_min_ratio must be in [0, 1], got {self.muon_wd_min_ratio}")
        if self.scheduler not in valid_schedulers:
            raise ValueError(f"Unsupported scheduler: {self.scheduler!r}")
        if self.wsd_power <= 0.0:
            raise ValueError(f"wsd_power must be > 0, got {self.wsd_power}")
        if not (0.0 < self.hybrid_knee_ratio < 1.0):
            raise ValueError(
                f"hybrid_knee_ratio must be in (0, 1), got {self.hybrid_knee_ratio}"
            )
        max_knee_lr = 1.0 - self.hybrid_knee_ratio
        if not (0.0 < self.hybrid_knee_lr_ratio <= max_knee_lr + 1e-9):
            raise ValueError(
                f"hybrid_knee_lr_ratio must be in (0, 1 - hybrid_knee_ratio={max_knee_lr:.4f}], "
                f"got {self.hybrid_knee_lr_ratio}"
            )
        if self.inv_sqrt_tau <= 0.0:
            raise ValueError(f"inv_sqrt_tau must be > 0, got {self.inv_sqrt_tau}")
        if not (0.0 < self.inv_sqrt_power <= 2.0):
            raise ValueError(f"inv_sqrt_power must be in (0, 2], got {self.inv_sqrt_power}")
        if self.adamw_scheduler is not None and self.adamw_scheduler not in valid_schedulers:
            raise ValueError(f"Unsupported adamw_scheduler: {self.adamw_scheduler!r}")
        if self.adamw_wsd_power is not None and self.adamw_wsd_power <= 0.0:
            raise ValueError(f"adamw_wsd_power must be > 0, got {self.adamw_wsd_power}")
        if self.adamw_decay_ratio is not None and not (0.0 <= self.adamw_decay_ratio <= 1.0):
            raise ValueError(
                f"adamw_decay_ratio must be in [0, 1], got {self.adamw_decay_ratio}"
            )
        if self.adamw_min_lr_ratio is not None and not (0.0 <= self.adamw_min_lr_ratio <= 1.0):
            raise ValueError(
                f"adamw_min_lr_ratio must be in [0, 1], got {self.adamw_min_lr_ratio}"
            )
        if (self.cooldown_start_step is None) != (self.cooldown_start_mult is None):
            raise ValueError(
                "cooldown_start_step and cooldown_start_mult must either both be set or both be None."
            )
        if self.cooldown_start_step is not None and self.cooldown_start_step < 0:
            raise ValueError(
                f"cooldown_start_step must be >= 0, got {self.cooldown_start_step}"
            )
        if self.cooldown_start_mult is not None and not (0.0 <= self.cooldown_start_mult <= 1.0):
            raise ValueError(
                f"cooldown_start_mult must be in [0, 1], got {self.cooldown_start_mult}"
            )
        if self.reheat_start_step is not None and self.reheat_start_step < 0:
            raise ValueError(
                f"reheat_start_step must be >= 0, got {self.reheat_start_step}"
            )
        if not (0.0 <= self.reheat_start_mult <= 1.0):
            raise ValueError(
                f"reheat_start_mult must be in [0, 1], got {self.reheat_start_mult}"
            )
        if self.muon_reheat_warmup_steps < 0:
            raise ValueError(
                f"muon_reheat_warmup_steps must be >= 0, got {self.muon_reheat_warmup_steps}"
            )
        if self.adamw_reheat_warmup_steps < 0:
            raise ValueError(
                f"adamw_reheat_warmup_steps must be >= 0, got {self.adamw_reheat_warmup_steps}"
            )
        if self.muon_tikhonov_gate < 0.0:
            raise ValueError(
                f"muon_tikhonov_gate must be >= 0, got {self.muon_tikhonov_gate}"
            )
        if self.muon_coherence_gamma < 0.0:
            raise ValueError(
                f"muon_coherence_gamma must be >= 0, got {self.muon_coherence_gamma}"
            )
        if not (0.0 <= self.muon_coherence_min_mult <= 1.0):
            raise ValueError(
                f"muon_coherence_min_mult must be in [0, 1], got {self.muon_coherence_min_mult}"
            )
        if self.crystal_anchor_wd < 0.0:
            raise ValueError(
                f"crystal_anchor_wd must be >= 0, got {self.crystal_anchor_wd}"
            )
        if self.precharge_zero_lr_steps < 0:
            raise ValueError(
                f"precharge_zero_lr_steps must be >= 0, got {self.precharge_zero_lr_steps}"
            )
        if not (0.0 <= self.svd_lock_rank_ratio < 1.0):
            raise ValueError(
                f"svd_lock_rank_ratio must be in [0, 1), got {self.svd_lock_rank_ratio}"
            )


_REPO_CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"
_DEFAULT_CANARY_PROMPTS_FILE = _REPO_CONFIGS_DIR / "canary_prompts.yaml"


def _resolve_include_path(raw_path: str | Path, base_dir: Path | None) -> Path:
    """Locate a canary-prompts YAML file relative to `base_dir`, CWD, or `configs/`."""
    p = Path(raw_path)
    candidates: list[Path] = []
    if p.is_absolute():
        candidates.append(p)
    else:
        if base_dir is not None:
            candidates.append(base_dir / p)
        candidates.append(p)
        candidates.append(_REPO_CONFIGS_DIR / p)

    for cand in candidates:
        if cand.is_file():
            return cand.resolve()

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Canary prompts include file {str(raw_path)!r} not found (searched: {searched})."
    )


def resolve_canary_prompts(
    raw: Any,
    *,
    base_dir: Path | None = None,
    _seen: frozenset[Path] = frozenset(),
) -> list[dict[str, str]]:
    """Expand inline `{to, text}` items, scalar file paths, and `- include: <file>` entries.

    Supports:
      - `canary_prompts: canary_prompts.yaml` (scalar YAML path)
      - `canary_prompts: [{include: canary_prompts.yaml}, {to: da, text: "..."}]` (composable list)
      - Included YAML files formatted as a bare list `[...]`, `{canary_prompts: [...]}`,
        or `{training: {canary_prompts: [...]}}`.
    """
    if raw is None:
        return []

    def _load_from_file(inc_target: str | Path) -> list[dict[str, str]]:
        inc_path = _resolve_include_path(inc_target, base_dir)
        if inc_path in _seen:
            chain = " -> ".join(str(x) for x in (*_seen, inc_path))
            raise ValueError(f"Circular canary_prompts include detected: {chain}")
        loaded = yaml.safe_load(inc_path.read_text(encoding="utf-8"))
        if loaded is None:
            return []
        if isinstance(loaded, dict):
            if "canary_prompts" in loaded:
                payload = loaded["canary_prompts"]
            elif isinstance(loaded.get("training"), dict) and "canary_prompts" in loaded["training"]:
                payload = loaded["training"]["canary_prompts"]
            else:
                raise ValueError(
                    f"Included canary prompts file {inc_path} must be a YAML list or contain a "
                    f"'canary_prompts' key; got keys {sorted(loaded.keys())!r}."
                )
        elif isinstance(loaded, list):
            payload = loaded
        else:
            raise ValueError(
                f"Included canary prompts file {inc_path} must contain a list or mapping, "
                f"got {type(loaded).__name__}."
            )
        return resolve_canary_prompts(
            payload,
            base_dir=inc_path.parent,
            _seen=_seen | {inc_path},
        )

    expanded: list[dict[str, str]] = []
    if isinstance(raw, (str, Path)):
        expanded.extend(_load_from_file(raw))
    elif isinstance(raw, list):
        for idx, item in enumerate(raw):
            if isinstance(item, (str, Path)):
                expanded.extend(_load_from_file(item))
            elif isinstance(item, dict) and "include" in item:
                extra_keys = set(item.keys()) - {"include"}
                if extra_keys:
                    raise ValueError(
                        f"canary_prompts[{idx}] cannot mix 'include' with extra keys {sorted(extra_keys)!r}."
                    )
                inc_val = item["include"]
                if not isinstance(inc_val, (str, Path)) or not str(inc_val).strip():
                    raise ValueError(
                        f"canary_prompts[{idx}]['include'] must be a non-empty file path, got {inc_val!r}."
                    )
                expanded.extend(_load_from_file(inc_val))
            elif isinstance(item, dict) and "to" in item and "text" in item:
                to_lang = str(item["to"]).strip()
                text_val = str(item["text"]).strip()
                if to_lang not in ("da", "en"):
                    raise ValueError(
                        f"canary_prompts[{idx}]['to'] must be 'da' or 'en', got {to_lang!r}."
                    )
                if not text_val:
                    raise ValueError(f"canary_prompts[{idx}]['text'] must be non-empty.")
                expanded.append({"to": to_lang, "text": text_val})
            else:
                raise ValueError(
                    f"Invalid canary_prompts[{idx}]={item!r}: expected {{'to': 'da'|'en', 'text': '...'}} "
                    f"or {{'include': '<path>.yaml'}}."
                )
    else:
        raise ValueError(
            f"canary_prompts must be a list or YAML file path, got {type(raw).__name__}."
        )

    # Deduplicate exact (to, text) pairs while preserving order
    deduped: list[dict[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for entry in expanded:
        key = (entry["to"], entry["text"])
        if key not in seen_pairs:
            seen_pairs.add(key)
            deduped.append(entry)
    return deduped


def _builtin_canary_prompts() -> list[dict[str, str]]:
    """Fallback 30-prompt suite when running from an installed package outside the repo."""
    return [
        # --- Original 14 curated probes (+ 2 OPUS val[0] samples = 16 legacy probes) ---
        {
            "to": "da",
            "text": "I have no choice — unfortunately, we have to leave Copenhagen tonight.",
        },
        {
            "to": "da",
            "text": "We need to get over to the station before the last train leaves.",
        },
        {
            "to": "en",
            "text": "Det kan da slet ikke passe, at du aldrig har smagt rødgrød med fløde!",
        },
        {
            "to": "en",
            "text": "I morgen tager vi toget til Aarhus, hvis vejret ellers tillader det.",
        },
        {
            "to": "en",
            "text": "Vi spiste klassisk dansk smørrebrød til frokost nær Det Ægæiske Hav.",
        },
        {
            "to": "da",
            "text": "Have you ever tasted traditional Danish berry pudding with cream on a summer evening?",
        },
        {
            "to": "da",
            "text": "I told you it wouldn't be as easy as it looked!",
        },
        {
            "to": "da",
            "text": "You haven't forgotten our appointment tomorrow morning, have you?",
        },
        {
            "to": "da",
            "text": "I'm really looking forward to a quiet weekend at home.",
        },
        {
            "to": "da",
            "text": "Wait a second, let me check if the back door is locked.",
        },
        {
            "to": "en",
            "text": "Så slipper vi i det mindste for at køre hele vejen tilbage i mørke.",
        },
        {
            "to": "en",
            "text": "Det gør vel ikke noget, hvis jeg åbner vinduet et øjeblik?",
        },
        {
            "to": "en",
            "text": "Der sad to gamle mænd på bænken nede ved havnen og spillede skak.",
        },
        {
            "to": "en",
            "text": "Det var da trods alt godt, at ingen kom noget til i ulykken.",
        },
        # --- 8 New Linguistic & Reasoning Probes (en -> da) ---
        {
            "to": "da",
            "text": "The doctor asked Thomas to take off his shirt so he could listen to his heart.",
        },
        {
            "to": "da",
            "text": "Although she had never visited the island before, she quickly found the narrow path down to the lighthouse.",
        },
        {
            "to": "da",
            "text": "Having lived in Aarhus for ten years, she knew every shortcut through the old city center.",
        },
        {
            "to": "da",
            "text": "We eventually realized that the actual price was almost twice as high as what they had advertised.",
        },
        {
            "to": "da",
            "text": "She thought her ticket was fine, but the inspector gave her a fine because her phone had no charge left.",
        },
        {
            "to": "da",
            "text": "Don't just stand outside in the heavy rain — come inside and hang your wet coat in the hall.",
        },
        {
            "to": "da",
            "text": "The old summer house behind the tall trees is much too cold to live in during the winter.",
        },
        {
            "to": "da",
            "text": "Nobody could explain what had happened, or who was responsible for leaving the front door open.",
        },
        # --- 8 New Linguistic & Reasoning Probes (da -> en) ---
        {
            "to": "en",
            "text": "Mon ikke det snart holder op med at regne, så vi kan spise aftensmad ude på terrassen?",
        },
        {
            "to": "en",
            "text": "Hvis tilbuddet ikke længere er aktuelt, kan vi eventuelt finde en anden løsning inden udgangen af måneden.",
        },
        {
            "to": "en",
            "text": "I bogen opdager politiet hurtigt, at manden kun havde været gift i få uger, før han blev myrdet med gift.",
        },
        {
            "to": "en",
            "text": "Du havde helt ret — den første ret på menuen var faktisk ret stærk, men den smagte fantastisk.",
        },
        {
            "to": "en",
            "text": "Priserne i hovedstaden er steget støt gennem de seneste fem år, selvom renten blev hævet for et år siden.",
        },
        {
            "to": "en",
            "text": "Der tales stadig meget om sagen, men indtil videre er ingen blevet sigtet af politiet.",
        },
        {
            "to": "en",
            "text": "Alle ved bordet grinede så højt af hendes historie, at hun måtte vente et øjeblik med at fortsætte.",
        },
        {
            "to": "en",
            "text": "Hvis vi henter pakken på vej hjem fra arbejde, kan vi slå to fluer med ét smæk.",
        },
    ]


def default_canary_prompts() -> list[dict[str, str]]:
    """Load the canonical 30-prompt suite from `configs/canary_prompts.yaml` (or built-in fallback)."""
    if _DEFAULT_CANARY_PROMPTS_FILE.is_file():
        return resolve_canary_prompts(_DEFAULT_CANARY_PROMPTS_FILE)
    return _builtin_canary_prompts()


@dataclass
class TrainingConfig:
    """Training loop, hardware precision, and checkpoint/evaluation schedule."""

    output_dir: str = "checkpoints/default_60m"
    archive_dir: str | None = None  # Optional external disk directory for retired latest.pt files
    seed: int = 42
    device: str = "auto"
    precision: PrecisionType = "bf16"
    compile: bool = True
    max_steps: int = 50_000
    max_tokens_per_batch: int = 32_768
    batch_size: int | None = None  # If set, uses fixed sentence count instead of token budget
    bucket_pool_multiplier: int = 32  # Number of batches pooled together for length sorting
    grad_accum_steps: int = 1
    label_smoothing: float = 0.1
    log_every: int = 50
    eval_every: int = 1_000
    save_every: int = 1_000
    eval_bleu_samples: int = 200
    canary_prompts: list[dict[str, str]] = field(default_factory=default_canary_prompts)

    # Optional non-melting curriculum, functional memory, secant preprocessing & EMA shadow crystal:
    self_distill_kl_weight: float = 0.0  # Blends `(1 - a) * CE + a * KL(p_crystal || p_student)`
    zpd_surprise_curriculum: bool = False  # Focus token loss on `[0.35, 3.8]`-nat learnable edge
    secant_prev_checkpoint: str | None = None  # Earlier `.pt` for `W_0 + gamma * (W_0 - W_prev)`
    secant_extrapolation: float = 0.0
    ema_shadow_decay: float = 0.0  # FP32 Neocortical EMA shadow crystal decay `beta in (0, 1)`
    ema_elastic_pull: float = 0.0  # Bidirectional elastic pull `-lr * pull * (W_fast - W_shadow)`
    ema_action_sync_power: float = 0.0  # If > 0, scale `(1 - beta_t) = (1 - beta_0) * (lr_m / lr_m0)**p` (ODE-time EMA)
    ema_max_decay: float = 0.9997  # Upper bound on dynamic `beta_t` when `ema_action_sync_power > 0`
    antiskip_lambda: float = 0.0  # Epoch-1 lookahead-skip & premature-close unlikelihood weight (annealed linearly to 0)
    antiskip_steps: int = 40_000  # Step horizon over which `antiskip_lambda` linearly anneals to 0.0 (restoring proper MLE)

    # Optional Law-12 Homeostatic Sphere-Cap Weight Decay & Real-Time Carnot Thermal-Gap Control:
    homeostatic_muon_norm: float = 0.0  # Target 108-matrix Frobenius radius (0 = off; zero WD inside)
    homeostatic_adamw_norm: float = 0.0  # Target AdamW decay/embedding Frobenius norm (0 = off)
    homeostatic_wd_gain: float = 0.25  # Elastic wall gain `wd_eff = gain * max(0, ||W|| / target - 1)`
    homeostatic_per_matrix: bool = False  # Enforce independent Law-12 dead-zone caps R_{i,cap} = rho * ||W_{i,0}||_F per 2D matrix
    carnot_control: bool = False  # Real-time closed-loop Carnot thermal-gap (`val_live - val_shad`) lever
    carnot_gap_min: float = 0.006  # Minimum target thermal gap (nats) near convergence
    carnot_gap_max: float = 0.080  # Maximum target thermal gap (nats) during rapid descent
    carnot_progress_scale: float = 3.5  # `target_gap = clamp(gap_min + scale * d_val_1k, gap_min, gap_max)`
    carnot_damping: float = 0.35  # Overdamped multiplicative exponent `(target_gap / gap) ** damping`
    carnot_muon_knee_mult: float = 0.22  # Muon levers in `[knee, 1]` while AdamW stays 1.0; below knee both cool
    carnot_muon_phase2_power: float = 1.0  # Phase-2 (c < 1) exponent p_m in m_muon = knee * c**p_m (<1 prevents Muon vitrification)
    carnot_adamw_phase2_power: float = 1.0  # Phase-2 (c < 1) exponent p_a in m_adamw = c**p_a (>1 cools embedding floor faster)
    carnot_min_mult: float = 0.04  # Deep-condensation multiplier floor
    carnot_monitor_pairs: int = 0  # If > 0, carve N gradient-excluded train pairs for 0-VAL-feedback Carnot

    # Optional Decoupled "Muon-Focus / AdamW-Calibrate" Split-Objective Knife-Edge Token Sampling (`Probe A`):
    muon_focus_sampling: bool = False
    muon_focus_warmup_steps: int = 3_000
    muon_focus_easy_floor: float = 0.30
    muon_focus_boost: float = 2.20
    muon_focus_margin_center: float = 0.25
    muon_focus_margin_width: float = 1.50
    muon_focus_outlier_floor: float = 0.50

    def __post_init__(self) -> None:
        if self.precision not in ("bf16", "fp16", "fp32"):
            raise ValueError(f"Unsupported precision: {self.precision!r}")
        if not (0.0 <= self.self_distill_kl_weight <= 1.0):
            raise ValueError(
                f"self_distill_kl_weight must be in [0, 1], got {self.self_distill_kl_weight}"
            )
        if not (0.0 <= self.ema_shadow_decay < 1.0):
            raise ValueError(
                f"ema_shadow_decay must be in [0, 1), got {self.ema_shadow_decay}"
            )
        if self.ema_elastic_pull < 0.0:
            raise ValueError(
                f"ema_elastic_pull must be >= 0, got {self.ema_elastic_pull}"
            )
        if not (0.0 <= self.ema_action_sync_power <= 2.0):
            raise ValueError(
                f"ema_action_sync_power must be in [0, 2], got {self.ema_action_sync_power}"
            )
        if not (0.0 <= self.ema_max_decay < 1.0):
            raise ValueError(
                f"ema_max_decay must be in [0, 1), got {self.ema_max_decay}"
            )
        if not (0.0 <= self.antiskip_lambda <= 2.0):
            raise ValueError(
                f"antiskip_lambda must be in [0, 2], got {self.antiskip_lambda}"
            )
        if (
            isinstance(self.antiskip_steps, bool)
            or not isinstance(self.antiskip_steps, int)
            or self.antiskip_steps <= 0
        ):
            raise ValueError(
                f"antiskip_steps must be a positive int, got {self.antiskip_steps!r}"
            )
        if self.homeostatic_muon_norm < 0.0:
            raise ValueError(
                f"homeostatic_muon_norm must be >= 0, got {self.homeostatic_muon_norm}"
            )
        if self.homeostatic_adamw_norm < 0.0:
            raise ValueError(
                f"homeostatic_adamw_norm must be >= 0, got {self.homeostatic_adamw_norm}"
            )
        if self.homeostatic_wd_gain < 0.0:
            raise ValueError(
                f"homeostatic_wd_gain must be >= 0, got {self.homeostatic_wd_gain}"
            )
        if not isinstance(self.homeostatic_per_matrix, bool):
            raise ValueError(
                f"homeostatic_per_matrix must be a bool, got {self.homeostatic_per_matrix!r}"
            )
        if not (0.0 < self.carnot_gap_min <= self.carnot_gap_max):
            raise ValueError(
                f"Require 0 < carnot_gap_min <= carnot_gap_max, got "
                f"({self.carnot_gap_min}, {self.carnot_gap_max})"
            )
        if self.carnot_progress_scale < 0.0:
            raise ValueError(
                f"carnot_progress_scale must be >= 0, got {self.carnot_progress_scale}"
            )
        if not (0.0 < self.carnot_damping <= 1.0):
            raise ValueError(
                f"carnot_damping must be in (0, 1], got {self.carnot_damping}"
            )
        if not (0.0 < self.carnot_muon_knee_mult <= 1.0):
            raise ValueError(
                f"carnot_muon_knee_mult must be in (0, 1], got {self.carnot_muon_knee_mult}"
            )
        if not (0.0 < self.carnot_muon_phase2_power <= 3.0):
            raise ValueError(
                f"carnot_muon_phase2_power must be in (0, 3], got {self.carnot_muon_phase2_power}"
            )
        if not (0.0 < self.carnot_adamw_phase2_power <= 3.0):
            raise ValueError(
                f"carnot_adamw_phase2_power must be in (0, 3], got {self.carnot_adamw_phase2_power}"
            )
        if not (0.0 < self.carnot_min_mult <= 1.0):
            raise ValueError(
                f"carnot_min_mult must be in (0, 1], got {self.carnot_min_mult}"
            )
        if self.carnot_control and self.ema_shadow_decay <= 0.0:
            raise ValueError(
                "training.carnot_control=True requires training.ema_shadow_decay > 0."
            )
        if (
            isinstance(self.carnot_monitor_pairs, bool)
            or not isinstance(self.carnot_monitor_pairs, int)
            or self.carnot_monitor_pairs < 0
        ):
            raise ValueError(
                f"carnot_monitor_pairs must be an int >= 0, got {self.carnot_monitor_pairs!r}"
            )
        if not isinstance(self.muon_focus_sampling, bool):
            raise ValueError(
                f"muon_focus_sampling must be a bool, got {self.muon_focus_sampling!r}"
            )
        if (
            isinstance(self.muon_focus_warmup_steps, bool)
            or not isinstance(self.muon_focus_warmup_steps, int)
            or self.muon_focus_warmup_steps < 0
        ):
            raise ValueError(
                f"muon_focus_warmup_steps must be an int >= 0, got {self.muon_focus_warmup_steps!r}"
            )
        for fname, fval in (
            ("muon_focus_easy_floor", self.muon_focus_easy_floor),
            ("muon_focus_boost", self.muon_focus_boost),
            ("muon_focus_margin_width", self.muon_focus_margin_width),
            ("muon_focus_outlier_floor", self.muon_focus_outlier_floor),
        ):
            if isinstance(fval, bool) or not isinstance(fval, (int, float)) or not (math.isfinite(float(fval)) and float(fval) > 0.0):
                raise ValueError(f"{fname} must be > 0, got {fval!r}")
        if (
            isinstance(self.muon_focus_margin_center, bool)
            or not isinstance(self.muon_focus_margin_center, (int, float))
            or not math.isfinite(float(self.muon_focus_margin_center))
        ):
            raise ValueError(
                f"muon_focus_margin_center must be a finite float, got {self.muon_focus_margin_center!r}"
            )
        self.canary_prompts = resolve_canary_prompts(self.canary_prompts)


@dataclass
class InferenceConfig:
    """Autoregressive decoding parameters (greedy, sampling, or beam search)."""

    max_new_tokens: int = 192
    num_beams: int = 4
    length_penalty: float = 0.6
    do_sample: bool = False
    temperature: float = 0.8
    top_p: float = 0.9
    batch_size: int = 32


@dataclass
class PolyglotConfig:
    """Top-level configuration container for Polyglot."""

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)

    def to_dict(self) -> dict[str, Any]:
        """Convert nested config dataclasses into plain YAML/JSON-friendly dicts."""
        raw = asdict(self)
        # Convert tuples (like adamw_betas) to lists for clean YAML serialization
        raw["optim"]["adamw_betas"] = list(raw["optim"]["adamw_betas"])
        return raw

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    def save_yaml(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_yaml(), encoding="utf-8")

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        base_dir: Path | None = None,
    ) -> PolyglotConfig:
        """Instantiate and validate `PolyglotConfig` from a dictionary."""
        training_raw = dict(data.get("training", {}))
        if "canary_prompts" in training_raw:
            training_raw["canary_prompts"] = resolve_canary_prompts(
                training_raw["canary_prompts"],
                base_dir=base_dir,
            )
        return cls(
            model=ModelConfig(**data.get("model", {})),
            data=DataConfig(**data.get("data", {})),
            optim=OptimConfig(**data.get("optim", {})),
            training=TrainingConfig(**training_raw),
            inference=InferenceConfig(**data.get("inference", {})),
            storage=StorageConfig(**(data.get("storage") or {})),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> PolyglotConfig:
        yaml_path = Path(path)
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Expected mapping at root of {path}, got {type(raw).__name__}.")
        return cls.from_dict(raw, base_dir=yaml_path.resolve().parent)

    def apply_overrides(self, overrides: list[str]) -> PolyglotConfig:
        """Apply CLI dot-notation overrides like `model.d_model=768` or `training.compile=false`."""
        if not overrides:
            return self
        data = self.to_dict()
        for item in overrides:
            if "=" not in item:
                raise ValueError(
                    f"Invalid override {item!r}: expected 'section.key=value' format."
                )
            key_path, raw_val = item.split("=", 1)
            parts = key_path.strip().split(".")
            if len(parts) != 2:
                raise ValueError(
                    f"Invalid override path {key_path!r}: expected 'section.field' "
                    f"(e.g. 'model.d_model=512')."
                )
            section_name, field_name = parts
            if section_name not in data:
                raise KeyError(
                    f"Unknown config section {section_name!r}. "
                    f"Valid sections: {', '.join(data.keys())}"
                )
            section_obj = getattr(self, section_name)
            valid_fields = {f.name for f in fields(section_obj) if is_dataclass(section_obj)}
            if field_name not in valid_fields:
                raise KeyError(
                    f"Unknown field {field_name!r} in section {section_name!r}. "
                    f"Valid fields: {', '.join(sorted(valid_fields))}"
                )
            parsed_val = _parse_override_value(raw_val)
            if (
                section_name == "storage"
                and field_name in ("library_dir", "climbmix_data_dir", "tokenizer_dir", "eval_bundle_dir")
                and (parsed_val is None or parsed_val is False)
            ):
                parsed_val = "none"
            data[section_name][field_name] = parsed_val
        return PolyglotConfig.from_dict(data)


def _parse_override_value(raw: str) -> Any:
    """Parse scalar/list CLI strings (`true`, `none`, `1e-4`, `512`, `[0.9, 0.98]`, `gelu`)."""
    stripped = raw.strip()
    lower = stripped.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in ("none", "null"):
        return None
    try:
        return ast.literal_eval(stripped)
    except (ValueError, SyntaxError):
        return stripped


def load_config(
    config_path: str | Path | None = None,
    overrides: list[str] | None = None,
) -> PolyglotConfig:
    """Load a YAML configuration (or defaults) and apply any CLI `--set` overrides."""
    cfg = PolyglotConfig.from_yaml(config_path) if config_path is not None else PolyglotConfig()
    if overrides:
        cfg = cfg.apply_overrides(overrides)
    return cfg
