"""Typed configuration system for Polyglot's Decoder-Only Causal LLM lane.

Reuses `polyglot.config.OptimConfig` directly so every optimizer law (Polar Express,
NorMuon, Tikhonov gate, WSD/constant schedules) is shared bit-for-bit between the
Seq2Seq Translator and the Causal LLM, while pairing `polyglot`'s native Transformer
building blocks with `nanochat` ClimbMix-400B pretraining shards, 32k BPE tokenizer,
bits-per-byte (`bpb`) + DCLM 22-task `CORE` evaluation, and SFT task mixtures.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
import math
from pathlib import Path
from typing import Any

import yaml

from polyglot.config import (
    FFNType,
    ModelConfig,
    NormType,
    OptimConfig,
    PosEncodingType,
    PrecisionType,
    _parse_override_value,
)

# Shared optimizer config across Seq2Seq and Causal LLM lanes
LLMOptimConfig = OptimConfig

_DEFAULT_LLM_CANARIES_FILE = (
    Path(__file__).resolve().parents[3] / "configs" / "llm_canaries.yaml"
)


def _builtin_llm_canaries() -> list[dict[str, Any]]:
    return [
        {
            "id": "fact_paris",
            "category": "Factual",
            "prompt": "The capital of France is",
            "expected": ["Paris"],
            "scope": "first_sentence",
            "forbidden_before": ["capital", "London", "Berlin", "Rome", "Madrid", "Lyon"],
        },
        {
            "id": "fact_gold",
            "category": "Factual",
            "prompt": "The chemical symbol of gold is",
            "expected": ["Au"],
            "scope": "first_sentence",
            "case_sensitive": True,
            "forbidden_before": ["gold", "symbol", r"(?-i:\b(?:Ag|Fe|Cu|Hg|Pb)\b)"],
        },
        {
            "id": "temporal_friday",
            "category": "Reasoning",
            "prompt": "If yesterday was Friday, then tomorrow will be",
            "expected": ["Sunday"],
            "scope": "first_sentence",
            "forbidden_before": [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
            ],
        },
        {
            "id": "lexical_hot",
            "category": "Lexical",
            "prompt": "The opposite of hot is",
            "expected": ["cold", "cool"],
            "scope": "first_sentence",
            "forbidden_before": ["hot", "warm", "same as", "common"],
        },
        {
            "id": "fact_planets",
            "category": "Factual",
            "prompt": "The planets of the solar system are:",
            "expected": ["Mercury", "Venus", "Earth", "Mars"],
            "scope": "full",
            "match_mode": "ordered",
            "forbidden_before": ["Earth's"],
        },
        {
            "id": "math_linear",
            "category": "Math",
            "prompt": "If 5*x + 3 = 13, then x is",
            "expected": ["2"],
            "scope": "first_sentence",
            "pattern": r"^\s*(?:equal\s+to\s+|equals\s+|=\s*)?(?:2|two)\b(?!\s*[*/^=xX]|\.\d)",
        },
        {
            "id": "code_fib",
            "category": "Code",
            "prompt": "def square(x):\n    return",
            "expected": ["x * x", "x**2", "x ** 2"],
            "scope": "first_line",
        },
    ]


_VALID_CANARY_SCOPES = ("first_sentence", "first_line", "full")
_VALID_CANARY_MATCH_MODES = ("any", "all", "ordered")


def resolve_llm_canaries(
    spec: Any,
    *,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Resolve `canary_prompts` from a YAML path, list of dicts/strings, or `{'include': ...}`."""
    if spec is None:
        return []
    if isinstance(spec, (str, Path)):
        p = Path(spec)
        if not p.is_absolute() and base_dir is not None and (base_dir / p).is_file():
            p = base_dir / p
        elif not p.is_absolute() and (_DEFAULT_LLM_CANARIES_FILE.parent.parent / p).is_file():
            p = _DEFAULT_LLM_CANARIES_FILE.parent.parent / p
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "canary_prompts" in raw:
            raw = raw["canary_prompts"]
        return resolve_llm_canaries(raw, base_dir=p.resolve().parent)
    if isinstance(spec, dict):
        if "include" in spec:
            return resolve_llm_canaries(spec["include"], base_dir=base_dir)
        raise ValueError(f"Unsupported LLM canary dict spec: {spec!r}")
    if isinstance(spec, list):
        out: list[dict[str, Any]] = []
        for idx, item in enumerate(spec):
            if isinstance(item, str):
                out.append(
                    {
                        "id": f"prompt_{idx:02d}",
                        "category": "General",
                        "prompt": item,
                        "expected": [],
                    }
                )
            elif isinstance(item, dict):
                if "include" in item:
                    out.extend(resolve_llm_canaries(item["include"], base_dir=base_dir))
                else:
                    prompt_text = str(item.get("prompt", item.get("text", ""))).strip()
                    if not prompt_text:
                        raise ValueError(f"LLM canary entry missing 'prompt': {item!r}")
                    expected_raw = item.get("expected", [])
                    if isinstance(expected_raw, str):
                        expected_list = [expected_raw]
                    else:
                        expected_list = [str(x) for x in (expected_raw or [])]
                    entry: dict[str, Any] = {
                        "id": str(item.get("id", f"prompt_{idx:02d}")),
                        "category": str(item.get("category", "General")),
                        "prompt": prompt_text,
                        "expected": expected_list,
                    }
                    if "scope" in item and item["scope"] is not None:
                        scope_val = str(item["scope"]).strip()
                        if scope_val not in _VALID_CANARY_SCOPES:
                            raise ValueError(
                                f"Invalid canary scope {scope_val!r}; expected one of {_VALID_CANARY_SCOPES}"
                            )
                        entry["scope"] = scope_val
                    if "match_mode" in item and item["match_mode"] is not None:
                        mode_val = str(item["match_mode"]).strip()
                        if mode_val not in _VALID_CANARY_MATCH_MODES:
                            raise ValueError(
                                f"Invalid canary match_mode {mode_val!r}; expected one of {_VALID_CANARY_MATCH_MODES}"
                            )
                        entry["match_mode"] = mode_val
                    if "case_sensitive" in item and item["case_sensitive"] is not None:
                        entry["case_sensitive"] = bool(item["case_sensitive"])
                    if "pattern" in item and item["pattern"] is not None:
                        pat_val = str(item["pattern"])
                        if pat_val:
                            entry["pattern"] = pat_val
                    if "forbidden_before" in item and item["forbidden_before"] is not None:
                        fb_raw = item["forbidden_before"]
                        fb_list = (
                            [fb_raw]
                            if isinstance(fb_raw, str)
                            else [str(x) for x in (fb_raw or []) if str(x)]
                        )
                        if fb_list:
                            entry["forbidden_before"] = fb_list
                    out.append(entry)
            else:
                raise ValueError(f"Invalid LLM canary item: {item!r}")
        return out
    raise ValueError(f"Unsupported canary_prompts type: {type(spec).__name__}")


def default_llm_canaries() -> list[dict[str, Any]]:
    if _DEFAULT_LLM_CANARIES_FILE.is_file():
        return resolve_llm_canaries(_DEFAULT_LLM_CANARIES_FILE)
    return _builtin_llm_canaries()


@dataclass
class LLMModelConfig:
    """Decoder-Only Causal Transformer architecture hyperparameters (Polyglot modules).

    Uses Polyglot's parameterized Pre-Norm (`RMSNorm`), `MultiHeadAttention(is_causal=True)`
    with GQA + RoPE, `SwiGLU` or `ReLU²` FFNs, optional tied/untied `lm_head`, and
    `Prelude + Looped Causal Core + Coda` (`n_loops >= 1`, `Law 14c`) with untied per-loop
    `RMSNorm` gains and distinct per-effective-layer KV cache slots.
    """

    vocab_size: int = 32_768
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int | None = None
    n_layers: int = 8
    n_loops: int = 1  # Recursive passes over inner core [L_1..L_{n-2}] (`1` = unlooped)
    ffn_extra_loops: int = 0  # Extra FFN-only associative Picard passes after n_loops (`Law 14d`)
    d_ff: int = 1_792
    ffn_type: FFNType = "swiglu"
    norm_type: NormType = "rmsnorm"
    norm_eps: float = 1e-6
    pos_encoding: PosEncodingType = "rope"
    rope_theta: float = 10_000.0
    max_seq_len: int = 1_024
    dropout: float = 0.0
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
        if self.norm_type not in ("rmsnorm", "layernorm"):
            raise ValueError(f"Unsupported norm_type: {self.norm_type!r}")
        if self.pos_encoding not in ("rope", "sinusoidal", "learned"):
            raise ValueError(f"Unsupported pos_encoding: {self.pos_encoding!r}")
        if isinstance(self.n_layers, bool) or not isinstance(self.n_layers, int) or self.n_layers < 1:
            raise ValueError(f"n_layers must be an int >= 1, got {self.n_layers!r}")
        if isinstance(self.n_loops, bool) or not isinstance(self.n_loops, int) or self.n_loops < 1:
            raise ValueError(f"n_loops must be an int >= 1, got {self.n_loops!r}")
        if (
            isinstance(self.ffn_extra_loops, bool)
            or not isinstance(self.ffn_extra_loops, int)
            or self.ffn_extra_loops < 0
        ):
            raise ValueError(
                f"ffn_extra_loops must be an int >= 0, got {self.ffn_extra_loops!r}"
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def effective_kv_heads(self) -> int:
        return self.n_heads if self.n_kv_heads is None else self.n_kv_heads

    @property
    def effective_layers(self) -> int:
        if self.n_loops <= 1 or self.n_layers <= 0:
            return self.n_layers
        inner = self.n_layers - 2 if self.n_layers >= 3 else self.n_layers
        return self.n_layers + (self.n_loops - 1) * inner

    @property
    def effective_ffn_layers(self) -> int:
        total_passes = self.n_loops + self.ffn_extra_loops
        if total_passes <= 1 or self.n_layers <= 0:
            return self.n_layers
        inner = self.n_layers - 2 if self.n_layers >= 3 else self.n_layers
        return self.n_layers + (total_passes - 1) * inner

    def to_seq2seq_compat(self) -> ModelConfig:
        """Build a `ModelConfig` adapter for reusing `MultiHeadAttention`, `build_ffn`, etc."""
        return ModelConfig(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            n_encoder_layers=0,
            n_decoder_layers=self.n_layers,
            encoder_loops=1,
            decoder_loops=self.n_loops,
            d_ff=self.d_ff,
            ffn_type=self.ffn_type,
            norm_type=self.norm_type,
            norm_eps=self.norm_eps,
            pos_encoding=self.pos_encoding,
            rope_theta=self.rope_theta,
            max_seq_len=self.max_seq_len,
            dropout=self.dropout,
            attention_dropout=self.attention_dropout,
            bias=self.bias,
            tie_embeddings=self.tie_embeddings,
            scale_embeddings=self.scale_embeddings,
        )


@dataclass
class LLMDataConfig:
    """ClimbMix-400B parquet shard paths, 32k BPE tokenizer, CORE eval bundle, and packing."""

    data_dir: str = "/home/th/m/trio/triowork/base_data_climbmix"
    extra_data_dirs: list[str] = field(
        default_factory=lambda: [
            "/run/media/th/Library/scratch/polyglot/llm_data/base_data_climbmix"
        ]
    )
    tokenizer_dir: str = "/home/th/m/trio/triowork/tokenizer"
    eval_bundle_dir: str = "/home/th/m/trio/triowork/eval_bundle"
    sft_cache_dir: str = "/run/media/th/Library/scratch/polyglot/llm_data/sft_tasks"
    seq_len: int = 1_024
    buffer_size: int = 1_000
    tokenizer_threads: int = 4
    tokenizer_batch_size: int = 128

    def __post_init__(self) -> None:
        if self.seq_len < 8:
            raise ValueError(f"data.seq_len must be >= 8, got {self.seq_len}")
        if self.buffer_size < 1:
            raise ValueError(f"data.buffer_size must be >= 1, got {self.buffer_size}")


@dataclass
class LLMTrainingConfig:
    """LLM training loop, inline BPB/CORE/canary schedule, EMA Belay, Homeostatic WD & Carnot."""

    output_dir: str = "checkpoints_llm/default_llm"
    archive_dir: str | None = "/run/media/th/Library/scratch/polyglot/checkpoints_llm"
    seed: int = 42
    device: str = "auto"
    precision: PrecisionType = "bf16"
    compile: bool = True
    deterministic: bool = True  # Enforce bitwise-deterministic CUDA/Inductor kernels for bit-exact stop/resume parity
    fused_post_step: bool = True  # Fuse Law-12 Homeostatic WD + Elastic Belay + Neocortex FP32 EMA into a single pass
    max_steps: int = 10_000
    device_batch_size: int = 32  # Sequences per micro-batch; tokens/step = device_batch_size * seq_len * grad_accum_steps
    grad_accum_steps: int = 1
    max_grad_norm: float = 0.0  # 0.0 disables gradient clipping (following nanochat & Muon norms)
    log_every: int = 25
    eval_every: int = 250
    save_every: int = 500
    eval_tokens: int = 1_048_576  # Deterministic val tokens evaluated per inline BPB/NLL check
    core_every: int = 1_000  # Evaluate DCLM 22-task CORE benchmark every N steps (0 or <0 disables inline)
    core_max_per_task: int = 100  # Fast inline subsample per CORE task (-1 = full task dataset)
    sample_every: int = 250  # Decode canary_prompts every N steps (0 or <0 disables)
    sample_max_new_tokens: int = 24
    canary_prompts: list[dict[str, Any]] = field(default_factory=default_llm_canaries)

    # Neocortex EMA Moving-Belay (`Theorem 11a` / `Law 10c`) & Wake-Consolidate Condensation (`§6.14`):
    ema_shadow_decay: float = 0.0
    ema_elastic_pull: float = 0.0
    ema_action_sync_power: float = 0.0
    ema_max_decay: float = 0.9997
    belay_snap_every: int = 0  # > 0 executes periodic post-Carnot condensation W_live <- (1 - a)*W_live + a*W_EMA
    belay_snap_muon_alpha: float = 0.0
    belay_snap_embed_alpha: float = 0.0
    belay_snap_norm_alpha: float = 0.0

    # Law 12 Homeostatic Dead-Zone Sphere-Cap Weight Decay & Closed-Loop Carnot Control:
    homeostatic_muon_norm: float = 0.0  # 0 = off; < 0 (e.g. -1.125) auto-sets `abs(val) * ||W_0||_F`!
    homeostatic_adamw_norm: float = 0.0  # 0 = off; < 0 auto-sets `abs(val) * ||E_0||_F`!
    homeostatic_wd_gain: float = 0.25
    homeostatic_per_matrix: bool = False  # Independent per-matrix sphere caps R_{i,cap} = rho * ||W_{i,0}||_F conserving sum R_{i,cap}^2
    carnot_control: bool = False
    carnot_gap_min: float = 0.006
    carnot_gap_max: float = 0.080
    carnot_progress_scale: float = 3.5
    carnot_damping: float = 0.35
    carnot_min_slew_per_1k: float = 0.80
    carnot_muon_knee_mult: float = 0.50
    carnot_muon_phase2_power: float = 0.38
    carnot_adamw_phase2_power: float = 0.72
    carnot_min_mult: float = 0.005
    carnot_monitor_sequences: int = 256  # Fixed deterministic train sequences (`0` VAL bits!) for Carnot & Law-8b T*_mon
    carnot_monitor_carveout: bool = False  # Exclude row groups consumed by `carnot_mon_batches` from `BOSBestFitStream`

    # Temporal Epistemic Truthiness Scoreboard & Classification-Only Probation (`EpistemicScoreboard`):
    epistemic_scoreboard: bool = False
    epistemic_table_bits: int = 23  # 2^23 = 8,388,608 direct-mapped slots (~100.7 MiB)
    epistemic_warmup_steps: int = 400
    epistemic_min_recheck_steps: int = 800
    epistemic_record_nll: float = 3.8
    epistemic_suspect_nll: float = 4.5
    epistemic_entropy_max: float = 0.75
    epistemic_exonerate_delta: float = 0.20
    epistemic_penalty_gamma: float = 1.25
    epistemic_min_weight: float = 0.25
    epistemic_probation_capacity: int = 0  # > 0 enables bounded `no_grad` classification-only re-audit queue

    # Decoupled "Muon-Focus / AdamW-Calibrate" Split-Objective Knife-Edge Token Sampling (`Probe A`):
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
        if not isinstance(self.fused_post_step, bool):
            raise ValueError(
                f"fused_post_step must be a bool, got {self.fused_post_step!r}"
            )
        if self.device_batch_size < 1:
            raise ValueError(f"device_batch_size must be >= 1, got {self.device_batch_size}")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}")
        if not (0.0 <= self.ema_shadow_decay < 1.0):
            raise ValueError(f"ema_shadow_decay must be in [0, 1), got {self.ema_shadow_decay}")
        if self.ema_elastic_pull < 0.0:
            raise ValueError(f"ema_elastic_pull must be >= 0, got {self.ema_elastic_pull}")
        if isinstance(self.belay_snap_every, bool) or self.belay_snap_every < 0:
            raise ValueError(f"belay_snap_every must be an int >= 0, got {self.belay_snap_every!r}")
        for field_name, alpha_val in (
            ("belay_snap_muon_alpha", self.belay_snap_muon_alpha),
            ("belay_snap_embed_alpha", self.belay_snap_embed_alpha),
            ("belay_snap_norm_alpha", self.belay_snap_norm_alpha),
        ):
            if not (0.0 <= float(alpha_val) <= 1.0):
                raise ValueError(f"{field_name} must be in [0, 1], got {alpha_val}")
        if (
            self.belay_snap_every > 0
            and (
                self.belay_snap_muon_alpha > 0.0
                or self.belay_snap_embed_alpha > 0.0
                or self.belay_snap_norm_alpha > 0.0
            )
            and self.ema_shadow_decay <= 0.0
        ):
            raise ValueError(
                "training.belay_snap_every > 0 with non-zero alpha requires training.ema_shadow_decay > 0."
            )
        if self.homeostatic_wd_gain < 0.0:
            raise ValueError(f"homeostatic_wd_gain must be >= 0, got {self.homeostatic_wd_gain}")
        if not isinstance(self.homeostatic_per_matrix, bool):
            raise ValueError(
                f"homeostatic_per_matrix must be a bool, got {self.homeostatic_per_matrix!r}"
            )
        if not (0.0 < self.carnot_gap_min <= self.carnot_gap_max):
            raise ValueError(
                f"Require 0 < carnot_gap_min <= carnot_gap_max, got "
                f"({self.carnot_gap_min}, {self.carnot_gap_max})"
            )
        if not (0.0 < self.carnot_damping <= 1.0):
            raise ValueError(f"carnot_damping must be in (0, 1], got {self.carnot_damping}")
        if not (0.05 <= self.carnot_min_slew_per_1k <= 1.0):
            raise ValueError(
                f"carnot_min_slew_per_1k must be in [0.05, 1.0], got {self.carnot_min_slew_per_1k}"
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
            raise ValueError(f"carnot_min_mult must be in (0, 1], got {self.carnot_min_mult}")
        if self.carnot_control and self.ema_shadow_decay <= 0.0:
            raise ValueError(
                "training.carnot_control=True requires training.ema_shadow_decay > 0."
            )
        if self.carnot_monitor_sequences < 0:
            raise ValueError(
                f"carnot_monitor_sequences must be >= 0, got {self.carnot_monitor_sequences}"
            )
        if not isinstance(self.carnot_monitor_carveout, bool):
            raise ValueError(
                f"carnot_monitor_carveout must be a bool, got {self.carnot_monitor_carveout!r}"
            )
        if not (8 <= self.epistemic_table_bits <= 26):
            raise ValueError(
                f"epistemic_table_bits must be in [8, 26], got {self.epistemic_table_bits}"
            )
        if self.epistemic_warmup_steps < 0 or self.epistemic_min_recheck_steps < 1:
            raise ValueError(
                "epistemic_warmup_steps must be >= 0 and epistemic_min_recheck_steps >= 1."
            )
        if not (0.0 < self.epistemic_min_weight <= 1.0):
            raise ValueError(
                f"epistemic_min_weight must be in (0, 1], got {self.epistemic_min_weight}"
            )
        if self.epistemic_entropy_max <= 0.0 or self.epistemic_penalty_gamma < 0.0:
            raise ValueError(
                "epistemic_entropy_max must be > 0 and epistemic_penalty_gamma >= 0."
            )
        if self.epistemic_probation_capacity < 0:
            raise ValueError("epistemic_probation_capacity must be >= 0.")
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
        self.canary_prompts = resolve_llm_canaries(self.canary_prompts)


@dataclass
class PolyglotLLMConfig:
    """Top-level configuration container for Polyglot Decoder-Only LLM runs."""

    model: LLMModelConfig = field(default_factory=LLMModelConfig)
    data: LLMDataConfig = field(default_factory=LLMDataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    training: LLMTrainingConfig = field(default_factory=LLMTrainingConfig)

    def __post_init__(self) -> None:
        if self.data.seq_len > self.model.max_seq_len:
            raise ValueError(
                f"data.seq_len ({self.data.seq_len}) cannot exceed "
                f"model.max_seq_len ({self.model.max_seq_len})."
            )

    @property
    def tokens_per_step(self) -> int:
        return (
            int(self.training.device_batch_size)
            * int(self.data.seq_len)
            * int(self.training.grad_accum_steps)
        )

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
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
    ) -> PolyglotLLMConfig:
        training_raw = dict(data.get("training", {}))
        if "canary_prompts" in training_raw:
            training_raw["canary_prompts"] = resolve_llm_canaries(
                training_raw["canary_prompts"],
                base_dir=base_dir,
            )
        optim_raw = dict(data.get("optim", {}))
        if "adamw_betas" in optim_raw and isinstance(optim_raw["adamw_betas"], list):
            optim_raw["adamw_betas"] = tuple(optim_raw["adamw_betas"])
        return cls(
            model=LLMModelConfig(**data.get("model", {})),
            data=LLMDataConfig(**data.get("data", {})),
            optim=OptimConfig(**optim_raw),
            training=LLMTrainingConfig(**training_raw),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> PolyglotLLMConfig:
        yaml_path = Path(path)
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Expected mapping at root of {path}, got {type(raw).__name__}.")
        return cls.from_dict(raw, base_dir=yaml_path.resolve().parent)

    def apply_overrides(self, overrides: list[str]) -> PolyglotLLMConfig:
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
                    f"Invalid override path {key_path!r}: expected 'section.field'."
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
            data[section_name][field_name] = _parse_override_value(raw_val)
        return PolyglotLLMConfig.from_dict(data)


def load_llm_config(
    config_path: str | Path | None = None,
    overrides: list[str] | None = None,
) -> PolyglotLLMConfig:
    """Load a `PolyglotLLMConfig` from YAML (or defaults) and apply `--set` overrides."""
    cfg = PolyglotLLMConfig.from_yaml(config_path) if config_path is not None else PolyglotLLMConfig()
    if overrides:
        cfg = cfg.apply_overrides(overrides)
    return cfg
