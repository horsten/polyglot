"""Typed hierarchical configuration system for Polyglot's Decoder-Only Causal LLM lane.

Unifies Pretraining and Supervised Fine-Tuning (SFT) under `PolyglotLLMConfig`:
  - `model: LLMModelConfig`
  - `data: LLMDataConfig` (`pretrain: LLMPretrainDataConfig`, `sft: LLMSFTDataPhaseConfig`)
  - `optim: OptimConfig` (shared 100% across Seq2Seq, Causal Pretrain, and Causal SFT)
  - `training: LLMTrainingConfig` (`pretrain: LLMPretrainTrainingConfig`, `sft: LLMSFTTrainingPhaseConfig`)
  - `storage: StorageConfig` (configurable cold `Library` routing & offline policy)

Provides 100% backward-compatible `@property` / `@setter` flat aliases, constructor kwargs,
`from_dict` migration, and both 2-part (`section.field=val`) and 3-part
(`section.subsection.field=val`) `--set` overrides so every existing `configs/llm_*.yaml`,
`configs/sft_*.yaml`, and saved `checkpoints_llm/*/best.pt` loads seamlessly.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, is_dataclass
import math
from pathlib import Path
from typing import Any, Literal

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
from polyglot.storage import (
    StorageConfig,
    default_climbmix_cache_dir,
    default_climbmix_data_dir,
    default_eval_bundle_dir,
    default_llm_archive_dir,
    default_sft_cache_dir,
    default_tokenizer_dir,
)

__all__ = [
    "LLMOptimConfig",
    "LLMModelConfig",
    "LLMPretrainDataConfig",
    "LLMSFTDataPhaseConfig",
    "LLMDataConfig",
    "LLMPretrainTrainingConfig",
    "LLMSFTTrainingPhaseConfig",
    "LLMTrainingConfig",
    "PolyglotLLMConfig",
    "default_llm_canaries",
    "default_sft_sample_prompts",
    "load_llm_config",
    "resolve_llm_canaries",
    "resolve_sft_output_dir",
]

# Shared optimizer config across Seq2Seq and Causal LLM lanes
LLMOptimConfig = OptimConfig

_UNSET: Any = object()
_DEFAULT_CHATCORE_TASKS_CSV = "ARC-Easy,ARC-Challenge,MMLU,GSM8K,SpellingBee,HumanEval"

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


def parse_token_count(
    value: int | float | str | None,
    *,
    field_name: str = "token_count",
    binary: bool = True,
) -> int:
    """Parse an integer or human-readable token count (`524288`, `'512k'`, `'1M'`, `'2B'`).

    When `binary=True` (used for power-of-two batch sizes such as `total_batch_size` and
    `batch_scale_ref_tokens`), `'k'`/`'m'`/`'g'` use `1024` multiples (`'512k' -> 524,288`,
    `'32k' -> 32,768`, `'1M' -> 1,048,576`). When `binary=False` (used for `max_tokens`),
    `'k'`/`'m'`/`'b'`/`'g'` default to decimal (`10^3`, `10^6`, `10^9`) while `'ki'`/`'mi'`/`'gi'`
    explicitly request `1024` powers.
    """
    if value is None:
        return 0
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be a bool, got {value!r}")
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value) or not float(value).is_integer():
            raise ValueError(f"{field_name} must be an integer token count, got {value!r}")
        return int(value)
    raw = str(value).strip().replace("_", "").replace(",", "")
    if not raw or raw.lower() in ("none", "null"):
        return 0
    sign = 1
    if raw[0] in "+-":
        if raw[0] == "-":
            sign = -1
        raw = raw[1:].strip()
    lower = raw.lower()
    mult = 1
    num_str = lower
    for suffix, bin_m, dec_m in (
        ("ki", 1024, 1024),
        ("mi", 1024**2, 1024**2),
        ("gi", 1024**3, 1024**3),
        ("bi", 1024**3, 1024**3),
        ("kd", 1_000, 1_000),
        ("md", 1_000_000, 1_000_000),
        ("gd", 1_000_000_000, 1_000_000_000),
        ("bd", 1_000_000_000, 1_000_000_000),
        ("k", 1024, 1_000),
        ("m", 1024**2, 1_000_000),
        ("g", 1024**3, 1_000_000_000),
        ("b", 1024**3, 1_000_000_000),
    ):
        if lower.endswith(suffix):
            mult = bin_m if binary else dec_m
            num_str = lower[: -len(suffix)].strip()
            break
    try:
        val_f = float(num_str) * float(mult) * float(sign)
    except ValueError as exc:
        raise ValueError(f"Invalid {field_name} value: {value!r}") from exc
    if not math.isfinite(val_f):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return int(round(val_f))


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
    """Decoder-Only Causal Transformer architecture hyperparameters (Polyglot modules)."""

    vocab_size: int = 32_768
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int | None = None
    n_layers: int = 8
    n_loops: int = 1
    ffn_extra_loops: int = 0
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
class LLMPretrainDataConfig:
    """Pretraining-specific ClimbMix parquet shard roots and BPE worker settings."""

    data_dir: str = field(default_factory=default_climbmix_data_dir)
    extra_data_dirs: list[str] = field(
        default_factory=lambda: [default_climbmix_cache_dir()]
    )
    tokenizer_threads: int = 4
    tokenizer_batch_size: int = 128

    def __post_init__(self) -> None:
        if self.tokenizer_threads < 1:
            raise ValueError(
                f"data.pretrain.tokenizer_threads must be >= 1, got {self.tokenizer_threads}"
            )
        if self.tokenizer_batch_size < 1:
            raise ValueError(
                f"data.pretrain.tokenizer_batch_size must be >= 1, got {self.tokenizer_batch_size}"
            )


@dataclass
class LLMSFTDataPhaseConfig:
    """SFT-specific declarative task mixtures, shuffle seed, and fallback counts."""

    seed: int = 42
    train_tasks: list[dict[str, Any]] | None = None
    val_tasks: list[dict[str, Any]] | None = None
    identity_filepath: str | None = None
    identity_count: int = 1000
    identity_epochs: int = 2
    mmlu_epochs: int = 3
    gsm8k_epochs: int = 4
    simple_spelling_size: int = 200_000
    spelling_bee_size: int = 80_000
    mmlu_val_stop: int = 5200
    gsm8k_val_stop: int = 420


_PRETRAIN_DATA_FIELDS = frozenset(f.name for f in fields(LLMPretrainDataConfig))
_SFT_DATA_FIELDS = frozenset(f.name for f in fields(LLMSFTDataPhaseConfig))


@dataclass(init=False)
class LLMDataConfig:
    """Unified Causal LLM data configuration with `pretrain` and `sft` subsections."""

    seq_len: int
    buffer_size: int
    tokenizer_dir: str
    eval_bundle_dir: str
    sft_cache_dir: str
    pretrain: LLMPretrainDataConfig
    sft: LLMSFTDataPhaseConfig

    def __init__(
        self,
        *,
        seq_len: int | None = 1_024,
        buffer_size: int = 1_000,
        tokenizer_dir: str | Any = _UNSET,
        eval_bundle_dir: str | Any = _UNSET,
        sft_cache_dir: str | None | Any = _UNSET,
        pretrain: LLMPretrainDataConfig | Mapping[str, Any] | None = None,
        sft: LLMSFTDataPhaseConfig | Mapping[str, Any] | None = None,
        **legacy_kwargs: Any,
    ) -> None:
        self._inherit_base_seq_len: bool = seq_len is None
        self.seq_len = 1_024 if seq_len is None else int(seq_len)
        self.buffer_size = int(buffer_size)

        self._explicit_tokenizer_dir: bool = tokenizer_dir is not _UNSET and tokenizer_dir is not None
        self._explicit_eval_bundle_dir: bool = eval_bundle_dir is not _UNSET and eval_bundle_dir is not None
        self._explicit_sft_cache_dir: bool = sft_cache_dir is not _UNSET and sft_cache_dir is not None

        self.tokenizer_dir = (
            str(tokenizer_dir)
            if self._explicit_tokenizer_dir
            else default_tokenizer_dir()
        )
        self.eval_bundle_dir = (
            str(eval_bundle_dir)
            if self._explicit_eval_bundle_dir
            else default_eval_bundle_dir()
        )
        self.sft_cache_dir = (
            str(sft_cache_dir)
            if self._explicit_sft_cache_dir
            else default_sft_cache_dir()
        )

        pt_dict: dict[str, Any] = {}
        if isinstance(pretrain, LLMPretrainDataConfig):
            pt_dict.update(asdict(pretrain))
            explicit_data_dir = True
            explicit_extra_dirs = True
        elif isinstance(pretrain, Mapping):
            pt_dict.update(pretrain)
            explicit_data_dir = "data_dir" in pretrain
            explicit_extra_dirs = "extra_data_dirs" in pretrain
        elif pretrain is None:
            explicit_data_dir = False
            explicit_extra_dirs = False
        else:
            raise TypeError(f"Invalid data.pretrain value: {pretrain!r}")

        sft_dict: dict[str, Any] = {}
        if isinstance(sft, LLMSFTDataPhaseConfig):
            sft_dict.update(asdict(sft))
        elif isinstance(sft, Mapping):
            sft_dict.update(sft)
        elif sft is not None:
            raise TypeError(f"Invalid data.sft value: {sft!r}")

        for k, v in legacy_kwargs.items():
            if k in _PRETRAIN_DATA_FIELDS:
                pt_dict[k] = v
                if k == "data_dir":
                    explicit_data_dir = True
                elif k == "extra_data_dirs":
                    explicit_extra_dirs = True
            elif k in _SFT_DATA_FIELDS:
                sft_dict[k] = v
            else:
                raise TypeError(f"LLMDataConfig got an unexpected keyword argument {k!r}")

        self._explicit_data_dir: bool = explicit_data_dir
        self._explicit_extra_data_dirs: bool = explicit_extra_dirs
        self.pretrain = LLMPretrainDataConfig(**pt_dict)
        self.sft = LLMSFTDataPhaseConfig(**sft_dict)

        if self.seq_len < 8:
            raise ValueError(f"data.seq_len must be >= 8, got {self.seq_len}")
        if self.buffer_size < 1:
            raise ValueError(f"data.buffer_size must be >= 1, got {self.buffer_size}")

    # Backward-compatible flat aliases -> `self.pretrain.*` and `self.sft.*`
    @property
    def data_dir(self) -> str:
        return self.pretrain.data_dir

    @data_dir.setter
    def data_dir(self, value: str) -> None:
        self._explicit_data_dir = True
        self.pretrain.data_dir = str(value)

    @property
    def extra_data_dirs(self) -> list[str]:
        return self.pretrain.extra_data_dirs

    @extra_data_dirs.setter
    def extra_data_dirs(self, value: list[str]) -> None:
        self._explicit_extra_data_dirs = True
        self.pretrain.extra_data_dirs = list(value)

    @property
    def tokenizer_threads(self) -> int:
        return self.pretrain.tokenizer_threads

    @tokenizer_threads.setter
    def tokenizer_threads(self, value: int) -> None:
        self.pretrain.tokenizer_threads = int(value)

    @property
    def tokenizer_batch_size(self) -> int:
        return self.pretrain.tokenizer_batch_size

    @tokenizer_batch_size.setter
    def tokenizer_batch_size(self, value: int) -> None:
        self.pretrain.tokenizer_batch_size = int(value)

    @property
    def train_tasks(self) -> list[dict[str, Any]] | None:
        return self.sft.train_tasks

    @train_tasks.setter
    def train_tasks(self, value: list[dict[str, Any]] | None) -> None:
        self.sft.train_tasks = value

    @property
    def val_tasks(self) -> list[dict[str, Any]] | None:
        return self.sft.val_tasks

    @val_tasks.setter
    def val_tasks(self, value: list[dict[str, Any]] | None) -> None:
        self.sft.val_tasks = value


@dataclass
class LLMPretrainTrainingConfig:
    """Pretraining-specific inline BPB budget, canary probes, Epistemic scoreboard & Muon-Focus."""

    eval_tokens: int = 1_048_576
    canary_prompts: list[dict[str, Any]] = field(default_factory=default_llm_canaries)

    epistemic_scoreboard: bool = False
    epistemic_table_bits: int = 23
    epistemic_warmup_steps: int = 400
    epistemic_min_recheck_steps: int = 800
    epistemic_record_nll: float = 3.8
    epistemic_suspect_nll: float = 4.5
    epistemic_entropy_max: float = 0.75
    epistemic_exonerate_delta: float = 0.20
    epistemic_penalty_gamma: float = 1.25
    epistemic_min_weight: float = 0.25
    epistemic_probation_capacity: int = 0

    muon_focus_sampling: bool = False
    muon_focus_warmup_steps: int = 3_000
    muon_focus_easy_floor: float = 0.30
    muon_focus_boost: float = 2.20
    muon_focus_margin_center: float = 0.25
    muon_focus_margin_width: float = 1.50
    muon_focus_outlier_floor: float = 0.50

    def __post_init__(self) -> None:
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
            if (
                isinstance(fval, bool)
                or not isinstance(fval, (int, float))
                or not (math.isfinite(float(fval)) and float(fval) > 0.0)
            ):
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
class LLMSFTTrainingPhaseConfig:
    """SFT-specific base checkpoint handoff, Carnot carveout, `ChatCORE`, and legacy WSD controls."""

    base_checkpoint: str | None = None
    seamless: bool = False
    carnot_monitor_convs: int = 256
    val_batches: int = 64
    chatcore_every: int = 400
    chatcore_tasks: str = _DEFAULT_CHATCORE_TASKS_CSV
    chatcore_max_cat: int = 500
    chatcore_max_gen: int = 32
    final_chatcore: bool = True
    final_chatcore_max_cat: int = -1
    final_chatcore_max_gen: int = 64
    sample_prompts: list[dict[str, Any]] = field(default_factory=default_sft_sample_prompts)

    # Legacy fixed-horizon WSD SFT schedule controls (used only when `seamless=False`)
    warmstart_optimizer: bool = False
    init_lr_frac: float = 0.25
    warmup_ratio: float = 0.03
    warmdown_ratio: float = 0.50
    final_lr_frac: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.seamless, bool):
            raise ValueError(f"training.sft.seamless must be a bool, got {self.seamless!r}")
        if (
            isinstance(self.carnot_monitor_convs, bool)
            or not isinstance(self.carnot_monitor_convs, int)
            or self.carnot_monitor_convs < 0
        ):
            raise ValueError(
                f"training.sft.carnot_monitor_convs must be an int >= 0, got {self.carnot_monitor_convs!r}"
            )
        if self.val_batches < 1:
            raise ValueError(f"training.sft.val_batches must be >= 1, got {self.val_batches}")
        if self.init_lr_frac <= 0.0:
            raise ValueError(f"training.sft.init_lr_frac must be > 0, got {self.init_lr_frac}")
        if not (0.0 <= self.warmup_ratio < 1.0):
            raise ValueError(
                f"training.sft.warmup_ratio must be in [0, 1), got {self.warmup_ratio}"
            )
        if not (0.0 <= self.warmdown_ratio <= 1.0):
            raise ValueError(
                f"training.sft.warmdown_ratio must be in [0, 1], got {self.warmdown_ratio}"
            )
        if self.warmup_ratio + self.warmdown_ratio > 1.0 + 1e-9:
            raise ValueError(
                f"warmup_ratio ({self.warmup_ratio}) + warmdown_ratio ({self.warmdown_ratio}) cannot exceed 1.0."
            )
        if not (0.0 <= self.final_lr_frac <= 1.0):
            raise ValueError(
                f"training.sft.final_lr_frac must be in [0, 1], got {self.final_lr_frac}"
            )


_PRETRAIN_TRAINING_FIELDS = frozenset(f.name for f in fields(LLMPretrainTrainingConfig))
_SFT_TRAINING_FIELDS = frozenset(f.name for f in fields(LLMSFTTrainingPhaseConfig))
_LEGACY_SFT_OPTIM_WSD_FIELDS = frozenset(
    {
        "warmstart_optimizer",
        "init_lr_frac",
        "warmup_ratio",
        "warmdown_ratio",
        "final_lr_frac",
    }
)


@dataclass(init=False)
class LLMTrainingConfig:
    """Unified Causal LLM training loop config shared across Pretraining and SFT."""

    phase: Literal["pretrain", "sft"]
    output_dir: str | None
    archive_dir: str | None
    seed: int
    device: str
    precision: PrecisionType
    explicit_dtype: bool
    bf16_weights: bool
    compile: bool
    compile_mode: str
    deterministic: bool
    fused_post_step: bool
    loss_chunk_tokens: int
    max_steps: int
    max_tokens: int
    warmup_tokens: int
    device_batch_size: int
    grad_accum_steps: int
    total_batch_size: int
    batch_scale_ref_tokens: int
    batch_lr_scale_power: float
    batch_ema_scale_power: float
    batch_momentum_scale_power: float
    max_grad_norm: float
    log_every: int
    eval_every: int
    save_every: int
    core_every: int
    core_max_per_task: int
    sample_every: int
    sample_max_new_tokens: int

    ema_shadow_decay: float
    ema_elastic_pull: float
    ema_action_sync_power: float
    ema_max_decay: float
    belay_snap_every: int
    belay_snap_muon_alpha: float
    belay_snap_embed_alpha: float
    belay_snap_norm_alpha: float

    homeostatic_muon_norm: float
    homeostatic_adamw_norm: float
    homeostatic_wd_gain: float
    homeostatic_per_matrix: bool
    carnot_control: bool
    carnot_gap_min: float
    carnot_gap_max: float
    carnot_progress_scale: float
    carnot_damping: float
    carnot_min_slew_per_1k: float
    carnot_muon_knee_mult: float
    carnot_muon_phase2_power: float
    carnot_adamw_phase2_power: float
    carnot_min_mult: float
    carnot_monitor_sequences: int
    carnot_monitor_carveout: bool

    pretrain: LLMPretrainTrainingConfig
    sft: LLMSFTTrainingPhaseConfig

    def __init__(
        self,
        *,
        phase: Literal["pretrain", "sft"] = "pretrain",
        output_dir: str | None = "checkpoints_llm/default_llm",
        archive_dir: str | None | Any = _UNSET,
        seed: int = 42,
        device: str = "auto",
        precision: PrecisionType = "bf16",
        explicit_dtype: bool = False,
        bf16_weights: bool = False,
        compile: bool = True,
        compile_mode: str = "default",
        deterministic: bool = True,
        fused_post_step: bool = True,
        loss_chunk_tokens: int = 2048,
        max_steps: int = 10_000,
        max_tokens: int | str | None = 0,
        warmup_tokens: int | str | None = 0,
        device_batch_size: int = 32,
        grad_accum_steps: int = 1,
        total_batch_size: int | str | None = 0,
        batch_scale_ref_tokens: int | str | None = 0,
        batch_lr_scale_power: float = 0.5,
        batch_ema_scale_power: float = 0.5,
        batch_momentum_scale_power: float = 0.0,
        max_grad_norm: float = 0.0,
        log_every: int = 25,
        eval_every: int = 250,
        save_every: int = 500,
        core_every: int = 1_000,
        core_max_per_task: int = 100,
        sample_every: int = 250,
        sample_max_new_tokens: int = 24,
        ema_shadow_decay: float | None = 0.0,
        ema_elastic_pull: float | None = 0.0,
        ema_action_sync_power: float = 0.0,
        ema_max_decay: float = 0.9997,
        belay_snap_every: int = 0,
        belay_snap_muon_alpha: float = 0.0,
        belay_snap_embed_alpha: float = 0.0,
        belay_snap_norm_alpha: float = 0.0,
        homeostatic_muon_norm: float = 0.0,
        homeostatic_adamw_norm: float = 0.0,
        homeostatic_wd_gain: float = 0.25,
        homeostatic_per_matrix: bool = False,
        carnot_control: bool = False,
        carnot_gap_min: float = 0.006,
        carnot_gap_max: float = 0.080,
        carnot_progress_scale: float = 3.5,
        carnot_damping: float = 0.35,
        carnot_min_slew_per_1k: float = 0.80,
        carnot_muon_knee_mult: float = 0.50,
        carnot_muon_phase2_power: float = 0.38,
        carnot_adamw_phase2_power: float = 0.72,
        carnot_min_mult: float = 0.005,
        carnot_monitor_sequences: int = 256,
        carnot_monitor_carveout: bool = False,
        pretrain: LLMPretrainTrainingConfig | Mapping[str, Any] | None = None,
        sft: LLMSFTTrainingPhaseConfig | Mapping[str, Any] | None = None,
        **legacy_kwargs: Any,
    ) -> None:
        if phase not in ("pretrain", "sft"):
            raise ValueError(f"training.phase must be 'pretrain' or 'sft', got {phase!r}")
        self.phase = phase
        self.output_dir = None if output_dir is None else str(output_dir)

        self._explicit_archive_dir: bool = archive_dir is not _UNSET
        self.archive_dir = (
            (None if archive_dir is None else str(archive_dir))
            if self._explicit_archive_dir
            else default_llm_archive_dir()
        )
        self.seed = int(seed)
        self.device = str(device)
        self.precision = precision
        self.explicit_dtype = explicit_dtype
        self.bf16_weights = bf16_weights
        self.compile = bool(compile)
        self.compile_mode = str(compile_mode).strip() if compile_mode is not None else "default"
        self.deterministic = bool(deterministic)
        self.fused_post_step = fused_post_step
        self.loss_chunk_tokens = int(loss_chunk_tokens)
        self.max_steps = int(max_steps)
        self.max_tokens = parse_token_count(
            max_tokens, field_name="training.max_tokens", binary=False
        )
        self.warmup_tokens = parse_token_count(
            warmup_tokens, field_name="training.warmup_tokens", binary=False
        )
        self.device_batch_size = int(device_batch_size)
        self.grad_accum_steps = int(grad_accum_steps)
        self.total_batch_size = parse_token_count(
            total_batch_size, field_name="training.total_batch_size", binary=True
        )
        self.batch_scale_ref_tokens = parse_token_count(
            batch_scale_ref_tokens,
            field_name="training.batch_scale_ref_tokens",
            binary=True,
        )
        self.batch_lr_scale_power = float(batch_lr_scale_power)
        self.batch_ema_scale_power = float(batch_ema_scale_power)
        self.batch_momentum_scale_power = float(batch_momentum_scale_power)
        self.max_grad_norm = float(max_grad_norm)
        self.log_every = int(log_every)
        self.eval_every = int(eval_every)
        self.save_every = int(save_every)
        self.core_every = int(core_every)
        self.core_max_per_task = int(core_max_per_task)
        self.sample_every = int(sample_every)
        self.sample_max_new_tokens = int(sample_max_new_tokens)

        self._inherit_base_ema_shadow_decay: bool = ema_shadow_decay is None
        self._inherit_base_ema_elastic_pull: bool = ema_elastic_pull is None
        self.ema_shadow_decay = 0.0 if ema_shadow_decay is None else float(ema_shadow_decay)
        self.ema_elastic_pull = 0.0 if ema_elastic_pull is None else float(ema_elastic_pull)
        self.ema_action_sync_power = float(ema_action_sync_power)
        self.ema_max_decay = float(ema_max_decay)
        self.belay_snap_every = belay_snap_every
        self.belay_snap_muon_alpha = float(belay_snap_muon_alpha)
        self.belay_snap_embed_alpha = float(belay_snap_embed_alpha)
        self.belay_snap_norm_alpha = float(belay_snap_norm_alpha)

        self.homeostatic_muon_norm = float(homeostatic_muon_norm)
        self.homeostatic_adamw_norm = float(homeostatic_adamw_norm)
        self.homeostatic_wd_gain = float(homeostatic_wd_gain)
        self.homeostatic_per_matrix = homeostatic_per_matrix
        self.carnot_control = bool(carnot_control)
        self.carnot_gap_min = float(carnot_gap_min)
        self.carnot_gap_max = float(carnot_gap_max)
        self.carnot_progress_scale = float(carnot_progress_scale)
        self.carnot_damping = float(carnot_damping)
        self.carnot_min_slew_per_1k = float(carnot_min_slew_per_1k)
        self.carnot_muon_knee_mult = float(carnot_muon_knee_mult)
        self.carnot_muon_phase2_power = float(carnot_muon_phase2_power)
        self.carnot_adamw_phase2_power = float(carnot_adamw_phase2_power)
        self.carnot_min_mult = float(carnot_min_mult)
        self.carnot_monitor_sequences = int(carnot_monitor_sequences)
        self.carnot_monitor_carveout = carnot_monitor_carveout

        pt_dict: dict[str, Any] = {}
        if isinstance(pretrain, LLMPretrainTrainingConfig):
            pt_dict.update(asdict(pretrain))
        elif isinstance(pretrain, Mapping):
            pt_dict.update(pretrain)
        elif pretrain is not None:
            raise TypeError(f"Invalid training.pretrain value: {pretrain!r}")

        sft_dict: dict[str, Any] = {}
        if isinstance(sft, LLMSFTTrainingPhaseConfig):
            sft_dict.update(asdict(sft))
        elif isinstance(sft, Mapping):
            sft_dict.update(sft)
        elif sft is not None:
            raise TypeError(f"Invalid training.sft value: {sft!r}")

        for k, v in legacy_kwargs.items():
            if k in _PRETRAIN_TRAINING_FIELDS:
                pt_dict[k] = v
            elif k in _SFT_TRAINING_FIELDS:
                sft_dict[k] = v
            else:
                raise TypeError(f"LLMTrainingConfig got an unexpected keyword argument {k!r}")

        self.pretrain = LLMPretrainTrainingConfig(**pt_dict)
        self.sft = LLMSFTTrainingPhaseConfig(**sft_dict)
        self._validate()

    def _validate(self) -> None:
        if self.precision not in ("bf16", "fp16", "fp32"):
            raise ValueError(f"Unsupported precision: {self.precision!r}")
        if not isinstance(self.explicit_dtype, bool):
            raise ValueError(f"explicit_dtype must be a bool, got {self.explicit_dtype!r}")
        if not isinstance(self.bf16_weights, bool):
            raise ValueError(f"bf16_weights must be a bool, got {self.bf16_weights!r}")
        if self.compile_mode not in (
            "default",
            "reduce-overhead",
            "max-autotune",
            "max-autotune-no-cudagraphs",
        ):
            raise ValueError(
                f"Unsupported compile_mode {self.compile_mode!r}; expected one of "
                "'default', 'max-autotune-no-cudagraphs', 'max-autotune', 'reduce-overhead'."
            )
        if not isinstance(self.fused_post_step, bool):
            raise ValueError(
                f"fused_post_step must be a bool, got {self.fused_post_step!r}"
            )
        if self.device_batch_size < 1:
            raise ValueError(f"device_batch_size must be >= 1, got {self.device_batch_size}")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}")
        if self.total_batch_size < -1:
            raise ValueError(
                f"total_batch_size must be >= 0 (or -1 to use grad_accum_steps), got {self.total_batch_size}"
            )
        if self.max_tokens < 0:
            raise ValueError(f"max_tokens must be >= 0, got {self.max_tokens}")
        if self.warmup_tokens < 0:
            raise ValueError(f"warmup_tokens must be >= 0, got {self.warmup_tokens}")
        if self.batch_scale_ref_tokens < 0:
            raise ValueError(
                f"batch_scale_ref_tokens must be >= 0, got {self.batch_scale_ref_tokens}"
            )
        if not math.isfinite(self.batch_lr_scale_power) or self.batch_lr_scale_power < 0.0:
            raise ValueError(
                f"batch_lr_scale_power must be finite and >= 0, got {self.batch_lr_scale_power}"
            )
        if not math.isfinite(self.batch_ema_scale_power) or self.batch_ema_scale_power < 0.0:
            raise ValueError(
                f"batch_ema_scale_power must be finite and >= 0, got {self.batch_ema_scale_power}"
            )
        if (
            not math.isfinite(self.batch_momentum_scale_power)
            or self.batch_momentum_scale_power < 0.0
        ):
            raise ValueError(
                "batch_momentum_scale_power must be finite and >= 0, "
                f"got {self.batch_momentum_scale_power}"
            )
        if not (0.0 <= self.ema_shadow_decay < 1.0):
            raise ValueError(f"ema_shadow_decay must be in [0, 1), got {self.ema_shadow_decay}")
        if (
            self.phase == "sft"
            and self.sft.seamless
            and not self._inherit_base_ema_shadow_decay
            and self.ema_shadow_decay <= 0.0
        ):
            raise ValueError(
                "training.sft.seamless=True requires training.ema_shadow_decay > 0."
            )
        if self.ema_elastic_pull < 0.0:
            raise ValueError(f"ema_elastic_pull must be >= 0, got {self.ema_elastic_pull}")
        if isinstance(self.belay_snap_every, bool) or self.belay_snap_every < 0:
            raise ValueError(
                f"belay_snap_every must be an int >= 0, got {self.belay_snap_every!r}"
            )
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
            and not self._inherit_base_ema_shadow_decay
        ):
            raise ValueError(
                "training.belay_snap_every > 0 with non-zero alpha requires training.ema_shadow_decay > 0."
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
        if (
            self.carnot_control
            and self.ema_shadow_decay <= 0.0
            and not self._inherit_base_ema_shadow_decay
        ):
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

    # Backward-compatible flat aliases -> `self.pretrain.*`
    @property
    def eval_tokens(self) -> int:
        return self.pretrain.eval_tokens

    @eval_tokens.setter
    def eval_tokens(self, value: int) -> None:
        self.pretrain.eval_tokens = int(value)

    @property
    def canary_prompts(self) -> list[dict[str, Any]]:
        return self.pretrain.canary_prompts

    @canary_prompts.setter
    def canary_prompts(self, value: Any) -> None:
        self.pretrain.canary_prompts = resolve_llm_canaries(value)

    @property
    def epistemic_scoreboard(self) -> bool:
        return self.pretrain.epistemic_scoreboard

    @epistemic_scoreboard.setter
    def epistemic_scoreboard(self, value: bool) -> None:
        self.pretrain.epistemic_scoreboard = bool(value)

    @property
    def epistemic_table_bits(self) -> int:
        return self.pretrain.epistemic_table_bits

    @epistemic_table_bits.setter
    def epistemic_table_bits(self, value: int) -> None:
        self.pretrain.epistemic_table_bits = int(value)

    @property
    def epistemic_warmup_steps(self) -> int:
        return self.pretrain.epistemic_warmup_steps

    @epistemic_warmup_steps.setter
    def epistemic_warmup_steps(self, value: int) -> None:
        self.pretrain.epistemic_warmup_steps = int(value)

    @property
    def epistemic_min_recheck_steps(self) -> int:
        return self.pretrain.epistemic_min_recheck_steps

    @epistemic_min_recheck_steps.setter
    def epistemic_min_recheck_steps(self, value: int) -> None:
        self.pretrain.epistemic_min_recheck_steps = int(value)

    @property
    def epistemic_record_nll(self) -> float:
        return self.pretrain.epistemic_record_nll

    @epistemic_record_nll.setter
    def epistemic_record_nll(self, value: float) -> None:
        self.pretrain.epistemic_record_nll = float(value)

    @property
    def epistemic_suspect_nll(self) -> float:
        return self.pretrain.epistemic_suspect_nll

    @epistemic_suspect_nll.setter
    def epistemic_suspect_nll(self, value: float) -> None:
        self.pretrain.epistemic_suspect_nll = float(value)

    @property
    def epistemic_entropy_max(self) -> float:
        return self.pretrain.epistemic_entropy_max

    @epistemic_entropy_max.setter
    def epistemic_entropy_max(self, value: float) -> None:
        self.pretrain.epistemic_entropy_max = float(value)

    @property
    def epistemic_exonerate_delta(self) -> float:
        return self.pretrain.epistemic_exonerate_delta

    @epistemic_exonerate_delta.setter
    def epistemic_exonerate_delta(self, value: float) -> None:
        self.pretrain.epistemic_exonerate_delta = float(value)

    @property
    def epistemic_penalty_gamma(self) -> float:
        return self.pretrain.epistemic_penalty_gamma

    @epistemic_penalty_gamma.setter
    def epistemic_penalty_gamma(self, value: float) -> None:
        self.pretrain.epistemic_penalty_gamma = float(value)

    @property
    def epistemic_min_weight(self) -> float:
        return self.pretrain.epistemic_min_weight

    @epistemic_min_weight.setter
    def epistemic_min_weight(self, value: float) -> None:
        self.pretrain.epistemic_min_weight = float(value)

    @property
    def epistemic_probation_capacity(self) -> int:
        return self.pretrain.epistemic_probation_capacity

    @epistemic_probation_capacity.setter
    def epistemic_probation_capacity(self, value: int) -> None:
        self.pretrain.epistemic_probation_capacity = int(value)

    @property
    def muon_focus_sampling(self) -> bool:
        return self.pretrain.muon_focus_sampling

    @muon_focus_sampling.setter
    def muon_focus_sampling(self, value: bool) -> None:
        self.pretrain.muon_focus_sampling = bool(value)

    @property
    def muon_focus_warmup_steps(self) -> int:
        return self.pretrain.muon_focus_warmup_steps

    @muon_focus_warmup_steps.setter
    def muon_focus_warmup_steps(self, value: int) -> None:
        self.pretrain.muon_focus_warmup_steps = int(value)

    @property
    def muon_focus_easy_floor(self) -> float:
        return self.pretrain.muon_focus_easy_floor

    @muon_focus_easy_floor.setter
    def muon_focus_easy_floor(self, value: float) -> None:
        self.pretrain.muon_focus_easy_floor = float(value)

    @property
    def muon_focus_boost(self) -> float:
        return self.pretrain.muon_focus_boost

    @muon_focus_boost.setter
    def muon_focus_boost(self, value: float) -> None:
        self.pretrain.muon_focus_boost = float(value)

    @property
    def muon_focus_margin_center(self) -> float:
        return self.pretrain.muon_focus_margin_center

    @muon_focus_margin_center.setter
    def muon_focus_margin_center(self, value: float) -> None:
        self.pretrain.muon_focus_margin_center = float(value)

    @property
    def muon_focus_margin_width(self) -> float:
        return self.pretrain.muon_focus_margin_width

    @muon_focus_margin_width.setter
    def muon_focus_margin_width(self, value: float) -> None:
        self.pretrain.muon_focus_margin_width = float(value)

    @property
    def muon_focus_outlier_floor(self) -> float:
        return self.pretrain.muon_focus_outlier_floor

    @muon_focus_outlier_floor.setter
    def muon_focus_outlier_floor(self, value: float) -> None:
        self.pretrain.muon_focus_outlier_floor = float(value)

    # Backward-compatible flat aliases -> `self.sft.*`
    @property
    def base_checkpoint(self) -> str | None:
        return self.sft.base_checkpoint

    @base_checkpoint.setter
    def base_checkpoint(self, value: str | None) -> None:
        self.sft.base_checkpoint = value

    @property
    def seamless(self) -> bool:
        return self.sft.seamless

    @seamless.setter
    def seamless(self, value: bool) -> None:
        self.sft.seamless = bool(value)

    @property
    def carnot_monitor_convs(self) -> int:
        return self.sft.carnot_monitor_convs

    @carnot_monitor_convs.setter
    def carnot_monitor_convs(self, value: int) -> None:
        self.sft.carnot_monitor_convs = int(value)

    @property
    def val_batches(self) -> int:
        return self.sft.val_batches

    @val_batches.setter
    def val_batches(self, value: int) -> None:
        self.sft.val_batches = int(value)

    @property
    def chatcore_every(self) -> int:
        return self.sft.chatcore_every

    @chatcore_every.setter
    def chatcore_every(self, value: int) -> None:
        self.sft.chatcore_every = int(value)

    @property
    def chatcore_tasks(self) -> str:
        return self.sft.chatcore_tasks

    @chatcore_tasks.setter
    def chatcore_tasks(self, value: str) -> None:
        self.sft.chatcore_tasks = str(value)

    @property
    def chatcore_max_cat(self) -> int:
        return self.sft.chatcore_max_cat

    @chatcore_max_cat.setter
    def chatcore_max_cat(self, value: int) -> None:
        self.sft.chatcore_max_cat = int(value)

    @property
    def chatcore_max_gen(self) -> int:
        return self.sft.chatcore_max_gen

    @chatcore_max_gen.setter
    def chatcore_max_gen(self, value: int) -> None:
        self.sft.chatcore_max_gen = int(value)

    @property
    def final_chatcore(self) -> bool:
        return self.sft.final_chatcore

    @final_chatcore.setter
    def final_chatcore(self, value: bool) -> None:
        self.sft.final_chatcore = bool(value)

    @property
    def final_chatcore_max_cat(self) -> int:
        return self.sft.final_chatcore_max_cat

    @final_chatcore_max_cat.setter
    def final_chatcore_max_cat(self, value: int) -> None:
        self.sft.final_chatcore_max_cat = int(value)

    @property
    def final_chatcore_max_gen(self) -> int:
        return self.sft.final_chatcore_max_gen

    @final_chatcore_max_gen.setter
    def final_chatcore_max_gen(self, value: int) -> None:
        self.sft.final_chatcore_max_gen = int(value)

    @property
    def sample_prompts(self) -> list[dict[str, Any]]:
        return self.sft.sample_prompts

    @sample_prompts.setter
    def sample_prompts(self, value: list[dict[str, Any]]) -> None:
        self.sft.sample_prompts = list(value)

    @property
    def warmstart_optimizer(self) -> bool:
        return self.sft.warmstart_optimizer

    @warmstart_optimizer.setter
    def warmstart_optimizer(self, value: bool) -> None:
        self.sft.warmstart_optimizer = bool(value)

    @property
    def init_lr_frac(self) -> float:
        return self.sft.init_lr_frac

    @init_lr_frac.setter
    def init_lr_frac(self, value: float) -> None:
        self.sft.init_lr_frac = float(value)

    @property
    def warmup_ratio(self) -> float:
        return self.sft.warmup_ratio

    @warmup_ratio.setter
    def warmup_ratio(self, value: float) -> None:
        self.sft.warmup_ratio = float(value)

    @property
    def warmdown_ratio(self) -> float:
        return self.sft.warmdown_ratio

    @warmdown_ratio.setter
    def warmdown_ratio(self, value: float) -> None:
        self.sft.warmdown_ratio = float(value)

    @property
    def final_lr_frac(self) -> float:
        return self.sft.final_lr_frac

    @final_lr_frac.setter
    def final_lr_frac(self, value: float) -> None:
        self.sft.final_lr_frac = float(value)


_DIRECT_DATA_FIELDS = frozenset(f.name for f in fields(LLMDataConfig)) - {"pretrain", "sft"}
_DIRECT_TRAINING_FIELDS = frozenset(f.name for f in fields(LLMTrainingConfig)) - {"pretrain", "sft"}
_OPTIM_CONFIG_FIELDS = frozenset(f.name for f in fields(OptimConfig))
_OPTIONAL_NULLABLE_OPTIM_FIELDS = frozenset(
    {"muon_fp64_stages", "adamw_scheduler", "adamw_wsd_power", "adamw_decay_ratio", "adamw_min_lr_ratio", "cooldown_start_step", "cooldown_start_mult", "reheat_start_step"}
)


@dataclass
class PolyglotLLMConfig:
    """Top-level hierarchical configuration container for Polyglot Decoder-Only LLM runs."""

    model: LLMModelConfig = field(default_factory=LLMModelConfig)
    data: LLMDataConfig = field(default_factory=LLMDataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    training: LLMTrainingConfig = field(default_factory=LLMTrainingConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)

    def __post_init__(self) -> None:
        self._preset_path: str | None = getattr(self, "_preset_path", None)
        self._explicit_optim_fields: set[str] = set(
            getattr(self, "_explicit_optim_fields", set())
        )
        self._null_optim_fields: set[str] = set(
            getattr(self, "_null_optim_fields", set())
        )
        self._sync_storage_derived_defaults()
        if self.data.seq_len > self.model.max_seq_len:
            raise ValueError(
                f"data.seq_len ({self.data.seq_len}) cannot exceed "
                f"model.max_seq_len ({self.model.max_seq_len})."
            )
        if not getattr(self.data, "_inherit_base_seq_len", False):
            self.sync_batch_geometry()

    def sync_batch_geometry(self) -> None:
        """Resolve `grad_accum_steps` from `total_batch_size` and `max_steps` from `max_tokens`."""
        micro_tokens = int(self.training.device_batch_size) * int(self.data.seq_len)
        if micro_tokens < 1:
            raise ValueError(
                f"device_batch_size * seq_len must be >= 1, got {micro_tokens}"
            )
        if self.training.total_batch_size > 0:
            if self.training.total_batch_size % micro_tokens != 0:
                raise ValueError(
                    f"training.total_batch_size ({self.training.total_batch_size:,}) must be an exact "
                    f"multiple of device_batch_size * data.seq_len "
                    f"({self.training.device_batch_size} * {self.data.seq_len} = {micro_tokens:,} tokens)."
                )
            self.training.grad_accum_steps = (
                self.training.total_batch_size // micro_tokens
            )
        tok_step = micro_tokens * int(self.training.grad_accum_steps)
        if self.training.max_tokens > 0:
            self.training.max_steps = max(
                1, int(round(float(self.training.max_tokens) / float(tok_step)))
            )
        if self.training.warmup_tokens > 0:
            self.optim.warmup_steps = max(
                1, int(round(float(self.training.warmup_tokens) / float(tok_step)))
            )

    def _sync_storage_derived_defaults(self) -> None:
        """Route un-overridden cold cache and archive directories through `self.storage`."""
        if not getattr(self.data, "_explicit_data_dir", True):
            self.data.pretrain.data_dir = default_climbmix_data_dir(self.storage)
        if not getattr(self.data, "_explicit_extra_data_dirs", True):
            self.data.pretrain.extra_data_dirs = [default_climbmix_cache_dir(self.storage)]
        if not getattr(self.data, "_explicit_tokenizer_dir", True):
            self.data.tokenizer_dir = default_tokenizer_dir(self.storage)
        if not getattr(self.data, "_explicit_eval_bundle_dir", True):
            self.data.eval_bundle_dir = default_eval_bundle_dir(self.storage)
        if not getattr(self.data, "_explicit_sft_cache_dir", True):
            self.data.sft_cache_dir = default_sft_cache_dir(self.storage)
        if not getattr(self.training, "_explicit_archive_dir", True):
            self.training.archive_dir = default_llm_archive_dir(self.storage)

    @property
    def tokens_per_step(self) -> int:
        return (
            int(self.training.device_batch_size)
            * int(self.data.seq_len)
            * int(self.training.grad_accum_steps)
        )

    @property
    def batch_ratio(self) -> float:
        ref = int(self.training.batch_scale_ref_tokens)
        if ref <= 0:
            return 1.0
        return float(self.tokens_per_step) / float(ref)

    @property
    def batch_lr_scale(self) -> float:
        if int(self.training.batch_scale_ref_tokens) <= 0:
            return 1.0
        p = float(self.training.batch_lr_scale_power)
        return float(self.batch_ratio**p) if p > 0.0 else 1.0

    @property
    def batch_ema_horizon_scale(self) -> float:
        if int(self.training.batch_scale_ref_tokens) <= 0:
            return 1.0
        p = float(self.training.batch_ema_scale_power)
        return float(self.batch_ratio**p) if p > 0.0 else 1.0

    @property
    def batch_momentum_horizon_scale(self) -> float:
        if int(self.training.batch_scale_ref_tokens) <= 0:
            return 1.0
        p = float(self.training.batch_momentum_scale_power)
        return float(self.batch_ratio**p) if p > 0.0 else 1.0

    @property
    def effective_muon_lr(self) -> float:
        return float(self.optim.muon_lr) * self.batch_lr_scale

    @property
    def effective_adamw_lr(self) -> float:
        return float(self.optim.adamw_lr) * self.batch_lr_scale

    @property
    def effective_muon_momentum(self) -> float:
        base = float(self.optim.muon_momentum)
        scale = self.batch_momentum_horizon_scale
        if not (0.0 < base < 1.0) or scale == 1.0:
            return base
        return max(0.50, float(base**scale))

    @property
    def effective_muon_beta2(self) -> float:
        base = float(self.optim.muon_beta2)
        scale = self.batch_momentum_horizon_scale
        if not (0.0 < base < 1.0) or scale == 1.0:
            return base
        return max(0.50, float(base**scale))

    @property
    def effective_adamw_betas(self) -> tuple[float, float]:
        b1, b2 = float(self.optim.adamw_betas[0]), float(self.optim.adamw_betas[1])
        scale = self.batch_momentum_horizon_scale
        if scale == 1.0:
            return (b1, b2)
        eff_b1 = max(0.50, float(b1**scale)) if 0.0 < b1 < 1.0 else b1
        eff_b2 = max(0.50, float(b2**scale)) if 0.0 < b2 < 1.0 else b2
        return (eff_b1, eff_b2)

    @property
    def effective_ema_shadow_decay(self) -> float:
        base = float(self.training.ema_shadow_decay)
        if not (0.0 < base < 1.0):
            return base
        scale = self.batch_ema_horizon_scale
        return float(base**scale) if scale != 1.0 else base

    @property
    def effective_muon_torch_beta(self) -> float:
        base = float(self.optim.muon_torch_beta)
        if not (0.0 < base < 1.0):
            return base
        scale = self.batch_ema_horizon_scale
        return float(base**scale) if scale != 1.0 else base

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
        data: Mapping[str, Any],
        *,
        base_dir: Path | None = None,
        preset_path: str | Path | None = None,
    ) -> PolyglotLLMConfig:
        storage_raw = dict(data.get("storage") or {})
        storage_obj = StorageConfig(**storage_raw)

        data_raw = dict(data.get("data") or {})
        training_raw = dict(data.get("training") or {})
        optim_in = dict(data.get("optim") or {})

        # Route legacy SFT-WSD keys under `optim.*` into `training.sft.*`
        sft_training_sub = dict(training_raw.get("sft") or {})
        explicit_optim_fields: set[str] = set()
        null_optim_fields: set[str] = set()
        optim_clean: dict[str, Any] = {}
        for k, v in optim_in.items():
            if k in _LEGACY_SFT_OPTIM_WSD_FIELDS:
                sft_training_sub.setdefault(k, v)
                continue
            if v is None and k not in _OPTIONAL_NULLABLE_OPTIM_FIELDS:
                null_optim_fields.add(k)
                continue
            explicit_optim_fields.add(k)
            optim_clean[k] = v

        if "adamw_betas" in optim_clean and isinstance(optim_clean["adamw_betas"], list):
            optim_clean["adamw_betas"] = tuple(optim_clean["adamw_betas"])

        if sft_training_sub:
            training_raw["sft"] = sft_training_sub

        # Resolve canary_prompts whether flat (`training.canary_prompts`) or nested (`training.pretrain.canary_prompts`)
        if "canary_prompts" in training_raw:
            training_raw["canary_prompts"] = resolve_llm_canaries(
                training_raw["canary_prompts"],
                base_dir=base_dir,
            )
        if isinstance(training_raw.get("pretrain"), Mapping) and "canary_prompts" in training_raw["pretrain"]:
            pt_sub = dict(training_raw["pretrain"])
            pt_sub["canary_prompts"] = resolve_llm_canaries(
                pt_sub["canary_prompts"],
                base_dir=base_dir,
            )
            training_raw["pretrain"] = pt_sub

        # Auto-infer `phase: "sft"` on legacy flat SFT YAML files that omitted `training.phase`
        if "phase" not in training_raw:
            has_sft_markers = (
                "train_tasks" in data_raw
                or (
                    isinstance(data_raw.get("sft"), Mapping)
                    and data_raw["sft"].get("train_tasks") is not None
                )
                or any(
                    k in training_raw
                    for k in ("base_checkpoint", "seamless", "chatcore_every", "val_batches")
                )
                or (
                    "sft" in data.get("training", {})
                    and "model" not in data
                )
            )
            if has_sft_markers and "model" not in data:
                training_raw["phase"] = "sft"

        cfg = cls(
            model=LLMModelConfig(**(data.get("model") or {})),
            data=LLMDataConfig(**data_raw),
            optim=OptimConfig(**optim_clean),
            training=LLMTrainingConfig(**training_raw),
            storage=storage_obj,
        )
        cfg._preset_path = str(preset_path) if preset_path is not None else None
        cfg._explicit_optim_fields = explicit_optim_fields
        cfg._null_optim_fields = null_optim_fields
        cfg._sync_storage_derived_defaults()
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> PolyglotLLMConfig:
        yaml_path = Path(path)
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Expected mapping at root of {path}, got {type(raw).__name__}.")
        return cls.from_dict(
            raw,
            base_dir=yaml_path.resolve().parent,
            preset_path=yaml_path,
        )

    def apply_overrides(self, overrides: list[str]) -> PolyglotLLMConfig:
        if not overrides:
            return self
        data = self.to_dict()

        # Preserve unset/inherit markers unless explicitly touched by an override
        inherit_seq_len = getattr(self.data, "_inherit_base_seq_len", False)
        explicit_data_dir = getattr(self.data, "_explicit_data_dir", True)
        explicit_extra_dirs = getattr(self.data, "_explicit_extra_data_dirs", True)
        explicit_tok_dir = getattr(self.data, "_explicit_tokenizer_dir", True)
        explicit_eval_dir = getattr(self.data, "_explicit_eval_bundle_dir", True)
        explicit_sft_cache = getattr(self.data, "_explicit_sft_cache_dir", True)
        explicit_arch_dir = getattr(self.training, "_explicit_archive_dir", True)
        inherit_ema_decay = getattr(self.training, "_inherit_base_ema_shadow_decay", False)
        inherit_ema_pull = getattr(self.training, "_inherit_base_ema_elastic_pull", False)
        explicit_opt = set(getattr(self, "_explicit_optim_fields", set()))
        null_opt = set(getattr(self, "_null_optim_fields", set()))

        if inherit_seq_len:
            data["data"]["seq_len"] = None
        if inherit_ema_decay:
            data["training"]["ema_shadow_decay"] = None
        if inherit_ema_pull:
            data["training"]["ema_elastic_pull"] = None

        for item in overrides:
            if "=" not in item:
                raise ValueError(
                    f"Invalid override {item!r}: expected 'section.key=value' or 'section.sub.key=value' format."
                )
            key_path, raw_val = item.split("=", 1)
            parsed_val = _parse_override_value(raw_val)
            parts = key_path.strip().split(".")

            if len(parts) == 2:
                section_name, field_name = parts
                if section_name not in data:
                    raise KeyError(
                        f"Unknown config section {section_name!r}. "
                        f"Valid sections: {', '.join(data.keys())}"
                    )
                if section_name == "data":
                    if field_name in _DIRECT_DATA_FIELDS:
                        data["data"][field_name] = parsed_val
                        if field_name == "seq_len":
                            inherit_seq_len = parsed_val is None
                        elif field_name == "tokenizer_dir":
                            explicit_tok_dir = True
                        elif field_name == "eval_bundle_dir":
                            explicit_eval_dir = True
                        elif field_name == "sft_cache_dir":
                            explicit_sft_cache = True
                    elif field_name in _PRETRAIN_DATA_FIELDS:
                        data["data"]["pretrain"][field_name] = parsed_val
                        if field_name == "data_dir":
                            explicit_data_dir = True
                        elif field_name == "extra_data_dirs":
                            explicit_extra_dirs = True
                    elif field_name in _SFT_DATA_FIELDS:
                        data["data"]["sft"][field_name] = parsed_val
                    else:
                        valid = sorted(_DIRECT_DATA_FIELDS | _PRETRAIN_DATA_FIELDS | _SFT_DATA_FIELDS)
                        raise KeyError(
                            f"Unknown field {field_name!r} in section 'data'. Valid fields: {', '.join(valid)}"
                        )
                elif section_name == "training":
                    if field_name in _DIRECT_TRAINING_FIELDS:
                        data["training"][field_name] = parsed_val
                        if field_name == "archive_dir":
                            explicit_arch_dir = True
                        elif field_name == "ema_shadow_decay":
                            inherit_ema_decay = parsed_val is None
                        elif field_name == "ema_elastic_pull":
                            inherit_ema_pull = parsed_val is None
                    elif field_name in _PRETRAIN_TRAINING_FIELDS:
                        data["training"]["pretrain"][field_name] = parsed_val
                    elif field_name in _SFT_TRAINING_FIELDS:
                        data["training"]["sft"][field_name] = parsed_val
                    else:
                        valid = sorted(
                            _DIRECT_TRAINING_FIELDS | _PRETRAIN_TRAINING_FIELDS | _SFT_TRAINING_FIELDS
                        )
                        raise KeyError(
                            f"Unknown field {field_name!r} in section 'training'. Valid fields: {', '.join(valid)}"
                        )
                elif section_name == "optim":
                    if field_name in _OPTIM_CONFIG_FIELDS:
                        if parsed_val is None and field_name not in _OPTIONAL_NULLABLE_OPTIM_FIELDS:
                            data["optim"][field_name] = None
                            explicit_opt.discard(field_name)
                            null_opt.add(field_name)
                        else:
                            data["optim"][field_name] = parsed_val
                            explicit_opt.add(field_name)
                            null_opt.discard(field_name)
                    elif field_name in _LEGACY_SFT_OPTIM_WSD_FIELDS:
                        data["training"]["sft"][field_name] = parsed_val
                    else:
                        valid = sorted(_OPTIM_CONFIG_FIELDS | _LEGACY_SFT_OPTIM_WSD_FIELDS)
                        raise KeyError(
                            f"Unknown field {field_name!r} in section 'optim'. Valid fields: {', '.join(valid)}"
                        )
                else:
                    section_obj = getattr(self, section_name)
                    valid_fields = {f.name for f in fields(section_obj) if is_dataclass(section_obj)}
                    if field_name not in valid_fields:
                        raise KeyError(
                            f"Unknown field {field_name!r} in section {section_name!r}. "
                            f"Valid fields: {', '.join(sorted(valid_fields))}"
                        )
                    if (
                        section_name == "storage"
                        and field_name in ("library_dir", "climbmix_data_dir", "tokenizer_dir", "eval_bundle_dir")
                        and (parsed_val is None or parsed_val is False)
                    ):
                        parsed_val = "none"
                    data[section_name][field_name] = parsed_val
            elif len(parts) == 3:
                section_name, sub_name, field_name = parts
                if section_name not in ("data", "training") or sub_name not in ("pretrain", "sft"):
                    raise KeyError(
                        f"Unknown hierarchical override section '{section_name}.{sub_name}' "
                        "(expected data.pretrain, data.sft, training.pretrain, or training.sft)."
                    )
                valid_sub = (
                    _PRETRAIN_DATA_FIELDS
                    if (section_name, sub_name) == ("data", "pretrain")
                    else (
                        _SFT_DATA_FIELDS
                        if (section_name, sub_name) == ("data", "sft")
                        else (
                            _PRETRAIN_TRAINING_FIELDS
                            if (section_name, sub_name) == ("training", "pretrain")
                            else _SFT_TRAINING_FIELDS
                        )
                    )
                )
                if field_name not in valid_sub:
                    raise KeyError(
                        f"Unknown field {field_name!r} in '{section_name}.{sub_name}'. "
                        f"Valid fields: {', '.join(sorted(valid_sub))}"
                    )
                data[section_name][sub_name][field_name] = parsed_val
                if (section_name, sub_name, field_name) == ("data", "pretrain", "data_dir"):
                    explicit_data_dir = True
                elif (section_name, sub_name, field_name) == ("data", "pretrain", "extra_data_dirs"):
                    explicit_extra_dirs = True
            else:
                raise ValueError(
                    f"Invalid override path {key_path!r}: expected 'section.field' or 'section.subsection.field'."
                )

        if not explicit_data_dir:
            data["data"]["pretrain"].pop("data_dir", None)
        if not explicit_extra_dirs:
            data["data"]["pretrain"].pop("extra_data_dirs", None)
        if not explicit_tok_dir:
            data["data"].pop("tokenizer_dir", None)
        if not explicit_eval_dir:
            data["data"].pop("eval_bundle_dir", None)
        if not explicit_sft_cache:
            data["data"].pop("sft_cache_dir", None)
        if not explicit_arch_dir:
            data["training"].pop("archive_dir", None)

        out = PolyglotLLMConfig.from_dict(data, preset_path=self._preset_path)
        if explicit_opt or null_opt:
            # Keep only truly explicit optim keys (not default OptimConfig fields from to_dict())
            out._explicit_optim_fields = explicit_opt
            out._null_optim_fields = null_opt
        return out


def load_llm_config(
    config_path: str | Path | None = None,
    overrides: list[str] | None = None,
) -> PolyglotLLMConfig:
    """Load a `PolyglotLLMConfig` from YAML (or defaults) and apply `--set` overrides."""
    cfg = PolyglotLLMConfig.from_yaml(config_path) if config_path is not None else PolyglotLLMConfig()
    if overrides:
        cfg = cfg.apply_overrides(overrides)
    return cfg
