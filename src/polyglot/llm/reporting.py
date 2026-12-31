"""Multi-run interactive HTML/SVG & GitHub-Flavored Markdown reporting for `polyglot-llm`.

Scans `checkpoints_llm/*` (or explicit run directories), parses `config.yaml` and
deduplicated `metrics.jsonl` telemetry, and generates:
  1. `reports/llm_comparison.html` — zero-dependency standalone dark/light interactive
     dashboard with sticky module navigation tabs (`Overview & Curves`, `22-Task CORE Matrix`,
     `Canary Head-to-Head`, `Canary Timelines`, `Step Snapshot`, `All-in-One`), full
     `localStorage` state persistence, smart run-selection presets, 2D drag-box / cursor-wheel /
     Shift+drag chart zoom & pan with perceptual run colors and high-contrast gold `★` anchor,
     4-tier OpenAI GPT-2 `CORE` reference benchmarks (`124M`, `355M`, `774M`, `1.5B`), and
     responsive zero-horizontal-scroll canary completion cards.
  2. `reports/llm_comparison.md` — clean GitHub-Flavored Markdown leaderboard, run config
     summary, `CORE` task matrix, validation trajectory, and side-by-side canary completions.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import csv
from dataclasses import dataclass, field
import datetime as dt
import gc
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any

from polyglot.llm.config import PolyglotLLMConfig, default_llm_canaries
from polyglot.storage import default_eval_bundle_dir, default_llm_archive_dir

# Official DCLM 22-task centered CORE scores for OpenAI GPT-2 family:
#   - `COREnc` (`GPT2_*_CORE_REF`): unmodified upstream `karpathy/nanochat` parity
#   - `COREv2` (`GPT2_*_CORE_V2_REF`): corrected semantic 22-task `CORE` evaluating extracted
#     answer strings at the true 25.0% (`1/4`) random baseline on `commonsense_qa`,
#     `bigbench_language_identification`, and `agi_eval_lsat_ar`
GPT2_124M_CORE_REF: float = 0.1139
GPT2_MEDIUM_CORE_REF: float = 0.1849
GPT2_LARGE_CORE_REF: float = 0.2146
GPT2_XL_CORE_REF: float = 0.2565

GPT2_124M_CORE_V2_REF: float = 0.1102
GPT2_MEDIUM_CORE_V2_REF: float = 0.1897
GPT2_LARGE_CORE_V2_REF: float = 0.2171
GPT2_XL_CORE_V2_REF: float = 0.2658

CORE_V2_SEMANTIC_ABCD_TASKS: frozenset[str] = frozenset(
    {
        "commonsense_qa",
        "bigbench_language_identification",
        "agi_eval_lsat_ar",
    }
)

def _resolve_default_eval_bundle_dir() -> Path:
    return Path(default_eval_bundle_dir())


def _resolve_default_llm_archive_dir() -> Path | None:
    raw = default_llm_archive_dir()
    return Path(raw) if raw else None


_CORE_BACKFILL_CACHE_FILENAME = "core_backfill_cache.json"
_STEP_CKPT_RE = re.compile(r"^step_(\d+)\.pt$")

# Lazy-loaded hooks for `backfill_llm_core_for_runs` (overrideable via `monkeypatch.setattr`)
load_llm_checkpoint: Callable[..., Any] | None = None
evaluate_core_benchmark: Callable[..., Any] | None = None

_GPT2_124M_NC_TASKS: dict[str, float] = {
    "hellaswag_zeroshot": 0.078006,
    "jeopardy": 0.001889,
    "bigbench_qa_wikidata": 0.282663,
    "arc_easy": 0.216611,
    "arc_challenge": -0.037543,
    "copa": 0.200000,
    "commonsense_qa": 0.030508,
    "piqa": 0.245919,
    "openbook_qa": 0.037333,
    "lambada_openai": 0.322919,
    "hellaswag": 0.077209,
    "winograd": 0.157509,
    "winogrande": -0.027624,
    "bigbench_dyck_languages": 0.155000,
    "agi_eval_lsat_ar": 0.032609,
    "bigbench_cs_algorithms": 0.419697,
    "bigbench_operators": 0.085714,
    "bigbench_repeat_copy_logic": 0.031250,
    "squad": 0.058278,
    "coqa": 0.133659,
    "boolq": -0.178175,
    "bigbench_language_identification": 0.182178,
}

_GPT2_355M_NC_TASKS: dict[str, float] = {
    "hellaswag_zeroshot": 0.186667,
    "jeopardy": 0.044000,
    "bigbench_qa_wikidata": 0.428000,
    "arc_easy": 0.306667,
    "arc_challenge": 0.016000,
    "copa": 0.320000,
    "commonsense_qa": -0.005000,
    "piqa": 0.340000,
    "openbook_qa": 0.077333,
    "lambada_openai": 0.426000,
    "hellaswag": 0.193333,
    "winograd": 0.311355,
    "winogrande": 0.042000,
    "bigbench_dyck_languages": 0.170000,
    "agi_eval_lsat_ar": 0.038043,
    "bigbench_cs_algorithms": 0.456000,
    "bigbench_operators": 0.100000,
    "bigbench_repeat_copy_logic": 0.062500,
    "squad": 0.169000,
    "coqa": 0.227000,
    "boolq": -0.036842,
    "bigbench_language_identification": 0.195820,
}

_GPT2_774M_NC_TASKS: dict[str, float] = {
    "hellaswag_zeroshot": 0.253333,
    "jeopardy": 0.045000,
    "bigbench_qa_wikidata": 0.480000,
    "arc_easy": 0.380000,
    "arc_challenge": 0.018667,
    "copa": 0.340000,
    "commonsense_qa": 0.087500,
    "piqa": 0.396000,
    "openbook_qa": 0.090667,
    "lambada_openai": 0.488000,
    "hellaswag": 0.258667,
    "winograd": 0.377289,
    "winogrande": 0.082000,
    "bigbench_dyck_languages": 0.225000,
    "agi_eval_lsat_ar": 0.070652,
    "bigbench_cs_algorithms": 0.440000,
    "bigbench_operators": 0.114286,
    "bigbench_repeat_copy_logic": 0.062500,
    "squad": 0.235000,
    "coqa": 0.230000,
    "boolq": -0.139474,
    "bigbench_language_identification": 0.187019,
}

_GPT2_1500M_NC_TASKS: dict[str, float] = {
    "hellaswag_zeroshot": 0.336000,
    "jeopardy": 0.092000,
    "bigbench_qa_wikidata": 0.531000,
    "arc_easy": 0.460000,
    "arc_challenge": 0.065333,
    "copa": 0.340000,
    "commonsense_qa": 0.033750,
    "piqa": 0.450000,
    "openbook_qa": 0.128000,
    "lambada_openai": 0.523000,
    "hellaswag": 0.349333,
    "winograd": 0.428571,
    "winogrande": 0.138000,
    "bigbench_dyck_languages": 0.247000,
    "agi_eval_lsat_ar": 0.092391,
    "bigbench_cs_algorithms": 0.417000,
    "bigbench_operators": 0.157143,
    "bigbench_repeat_copy_logic": 0.093750,
    "squad": 0.309000,
    "coqa": 0.280000,
    "boolq": -0.002632,
    "bigbench_language_identification": 0.174917,
}

# Standalone embedded 22-task centered `COREnc` (`openai-community-gpt2*.csv`) & `COREv2`
# (`reports/core_v2_audit/gpt2_core_nc_vs_v2.json`) scores for OpenAI GPT-2 family
_EMBEDDED_GPT2_CORE_REFS: tuple[dict[str, Any], ...] = (
    {
        "id": "gpt2_124m",
        "label": "GPT-2 124M",
        "short": "124M",
        "paramsM": 124,
        "csvFile": "openai-community-gpt2.csv",
        "coreMetric": GPT2_124M_CORE_REF,
        "coreV2Metric": GPT2_124M_CORE_V2_REF,
        "tasks": _GPT2_124M_NC_TASKS,
        "v2Tasks": {
            **_GPT2_124M_NC_TASKS,
            "commonsense_qa": 0.188643,
            "bigbench_language_identification": 0.047467,
            "agi_eval_lsat_ar": -0.072464,
        },
    },
    {
        "id": "gpt2_355m",
        "label": "GPT-2 Med 355M",
        "short": "355M",
        "paramsM": 355,
        "csvFile": "openai-community-gpt2-medium.csv",
        "coreMetric": GPT2_MEDIUM_CORE_REF,
        "coreV2Metric": GPT2_MEDIUM_CORE_V2_REF,
        "tasks": _GPT2_355M_NC_TASKS,
        "v2Tasks": {
            **_GPT2_355M_NC_TASKS,
            "commonsense_qa": 0.294667,
            "bigbench_language_identification": 0.072000,
            "agi_eval_lsat_ar": -0.031884,
        },
    },
    {
        "id": "gpt2_774m",
        "label": "GPT-2 Large 774M",
        "short": "774M",
        "paramsM": 774,
        "csvFile": "openai-community-gpt2-large.csv",
        "coreMetric": GPT2_LARGE_CORE_REF,
        "coreV2Metric": GPT2_LARGE_CORE_V2_REF,
        "tasks": _GPT2_774M_NC_TASKS,
        "v2Tasks": {
            **_GPT2_774M_NC_TASKS,
            "commonsense_qa": 0.337333,
            "bigbench_language_identification": 0.065333,
            "agi_eval_lsat_ar": -0.002899,
        },
    },
    {
        "id": "gpt2_1500m",
        "label": "GPT-2 XL 1.5B",
        "short": "1.5B",
        "paramsM": 1558,
        "csvFile": "openai-community-gpt2-xl.csv",
        "coreMetric": GPT2_XL_CORE_REF,
        "coreV2Metric": GPT2_XL_CORE_V2_REF,
        "tasks": _GPT2_1500M_NC_TASKS,
        "v2Tasks": {
            **_GPT2_1500M_NC_TASKS,
            "commonsense_qa": 0.410667,
            "bigbench_language_identification": 0.109333,
            "agi_eval_lsat_ar": -0.014493,
        },
    },
)


def load_gpt2_core_references(
    eval_bundle_dirs: Sequence[str | Path] | None = None,
    *,
    include_default_dir: bool = True,
) -> list[dict[str, Any]]:
    """Load 22-task centered DCLM `COREnc` & `COREv2` benchmarks for GPT-2 (124M..1.5B).

    Reads `openai-community-gpt2*.csv` from `eval_bundle_dirs` (or the configured
    `storage.eval_bundle_dir`) when present on disk, and falls back
    seamlessly to `_EMBEDDED_GPT2_CORE_REFS` so `reporting.py` remains 100% standalone.
    """
    candidates: list[Path] = []
    if eval_bundle_dirs:
        for d in eval_bundle_dirs:
            if d:
                p = Path(d)
                if p not in candidates:
                    candidates.append(p)
    default_eval_dir = _resolve_default_eval_bundle_dir()
    if include_default_dir and default_eval_dir not in candidates:
        candidates.append(default_eval_dir)

    refs: list[dict[str, Any]] = []
    for base_spec in _EMBEDDED_GPT2_CORE_REFS:
        entry: dict[str, Any] = {
            "id": str(base_spec["id"]),
            "label": str(base_spec["label"]),
            "short": str(base_spec["short"]),
            "paramsM": int(base_spec["paramsM"]),
            "coreMetric": float(base_spec["coreMetric"]),
            "coreNcMetric": float(base_spec["coreMetric"]),
            "coreV2Metric": float(base_spec["coreV2Metric"]),
            "tasks": dict(base_spec["tasks"]),
            "v2Tasks": dict(base_spec["v2Tasks"]),
        }
        csv_name = str(base_spec["csvFile"])
        for cdir in candidates:
            csv_path = cdir / csv_name
            try:
                if not csv_path.is_file():
                    continue
                parsed_tasks: dict[str, float] = {}
                parsed_core: float | None = None
                with csv_path.open("r", encoding="utf-8", errors="ignore") as fh:
                    reader = csv.reader(fh)
                    for row in reader:
                        if len(row) < 3:
                            continue
                        t_name = row[0].strip()
                        if not t_name or t_name.lower() == "task":
                            continue
                        val = _opt_float(row[2].strip())
                        if val is None:
                            continue
                        if t_name.upper() == "CORE":
                            parsed_core = round(val, 4)
                        else:
                            parsed_tasks[t_name] = round(val, 6)
                if parsed_tasks:
                    entry["tasks"].update(parsed_tasks)
                    non_abcd_changed = False
                    for t_name, val in parsed_tasks.items():
                        if t_name not in CORE_V2_SEMANTIC_ABCD_TASKS:
                            prev_v = base_spec["tasks"].get(t_name)
                            if prev_v is None or abs(val - float(prev_v)) > 1e-5:
                                non_abcd_changed = True
                            entry["v2Tasks"][t_name] = val
                    if non_abcd_changed and entry["v2Tasks"]:
                        entry["coreV2Metric"] = round(
                            sum(entry["v2Tasks"].values()) / len(entry["v2Tasks"]),
                            4,
                        )
                if parsed_core is not None:
                    entry["coreMetric"] = parsed_core
                    entry["coreNcMetric"] = parsed_core
                break
            except OSError:
                continue
        refs.append(entry)
    return refs


@dataclass(frozen=True)
class LLMCanarySpec:
    """Canonical base-model completion canary prompt specification."""

    id: str
    category: str
    prompt: str
    expected: list[str] = field(default_factory=list)
    scope: str = "first_sentence"
    match_mode: str = "any"
    case_sensitive: bool = False
    pattern: str | None = None
    forbidden_before: list[str] = field(default_factory=list)


def canary_spec_from_dict(item: Mapping[str, Any]) -> LLMCanarySpec:
    """Build an `LLMCanarySpec` from a resolved canary config mapping."""
    exp_raw = item.get("expected", [])
    expected = (
        [exp_raw]
        if isinstance(exp_raw, str)
        else [str(x) for x in (exp_raw or [])]
    )
    fb_raw = item.get("forbidden_before", [])
    forbidden_before = (
        [fb_raw]
        if isinstance(fb_raw, str)
        else [str(x) for x in (fb_raw or []) if str(x)]
    )
    pat_raw = item.get("pattern")
    pattern = str(pat_raw) if pat_raw else None
    return LLMCanarySpec(
        id=str(item.get("id", "")),
        category=str(item.get("category", "General") or "General"),
        prompt=str(item.get("prompt", item.get("text", ""))),
        expected=expected,
        scope=str(item.get("scope") or "first_sentence"),
        match_mode=str(item.get("match_mode") or "any"),
        case_sensitive=bool(item.get("case_sensitive", False)),
        pattern=pattern,
        forbidden_before=forbidden_before,
    )


@dataclass
class LLMTrainPoint:
    """Deduplicated training step telemetry point for optimizer & Carnot curves."""

    step: int
    tokens_seen: int = 0
    flops_so_far: float = 0.0
    loss: float | None = None
    grad_norm: float | None = None
    lr_muon: float | None = None
    lr_adamw: float | None = None
    muon_frob: float | None = None
    adamw_frob: float | None = None
    homeo_muon_wd: float | None = None
    homeo_adamw_wd: float | None = None
    carnot_c: float | None = None
    tok_per_sec: float | None = None
    mfu_pct: float | None = None


@dataclass
class LLMEvalPoint:
    """Deduplicated evaluation snapshot (`val_bpb`, `val_loss`, `CORE`, Carnot, canaries)."""

    step: int
    epoch: float | None = None
    tokens_seen: int = 0
    flops_so_far: float = 0.0
    val_loss: float | None = None
    val_bpb: float | None = None
    val_ppl: float | None = None
    carnot_mon_loss: float | None = None
    carnot_mon_bpb: float | None = None
    carnot_live_mon_loss: float | None = None
    carnot_thermal_gap: float | None = None
    carnot_c: float | None = None
    lr_muon: float | None = None
    lr_adamw: float | None = None
    muon_frob: float | None = None
    adamw_frob: float | None = None
    core_metric: float | None = None
    core_centered: dict[str, float] = field(default_factory=dict)
    has_core_eval: bool = False
    core_nc_metric: float | None = None
    core_nc_tasks: dict[str, float] = field(default_factory=dict)
    core_v2_metric: float | None = None
    core_v2_tasks: dict[str, float] = field(default_factory=dict)
    core_v2_centered: dict[str, float] = field(default_factory=dict)
    has_core_v2_eval: bool = False
    is_chatcore: bool = False
    canary_mastery_pct: float | None = None
    canary_category_scores: dict[str, float] = field(default_factory=dict)
    completions: dict[str, str] = field(default_factory=dict)
    completion_hits: dict[str, bool] = field(default_factory=dict)
    loop_gains: list[float] = field(default_factory=list)


@dataclass
class LLMRunSummary:
    """Aggregated telemetry, badges, and milestone trajectories for one `polyglot-llm` run."""

    name: str
    run_dir: Path
    config: PolyglotLLMConfig | None
    arch_desc: str
    optimizer_desc: str
    max_steps: int
    latest_step: int
    latest_tokens: int
    latest_flops: float
    tokens_per_step: int
    mean_tok_per_sec: float
    mean_mfu_pct: float
    best_val_bpb: float | None = None
    best_val_bpb_step: int | None = None
    best_val_loss: float | None = None
    best_val_loss_step: int | None = None
    best_core_metric: float | None = None
    best_core_step: int | None = None
    best_core_nc_metric: float | None = None
    best_core_nc_step: int | None = None
    best_core_v2_metric: float | None = None
    best_core_v2_step: int | None = None
    best_canary_pct: float | None = None
    best_canary_step: int | None = None
    is_active: bool = False
    est_params: int = 0
    scale_bracket: str = "d8"
    has_carnot: bool = False
    is_unified: bool = False
    is_wsd_baseline: bool = False
    is_sft: bool = False
    default_visible: bool = True
    pr_id: str = ""
    pr_group: str = "Unregistered"
    pr_num: int = 0
    pr_title: str = ""
    start_step: int = 0
    parent_run: str | None = None
    lineage_chain: list[str] = field(default_factory=list)
    feature_tags: list[dict[str, str]] = field(default_factory=list)
    train_points: dict[int, LLMTrainPoint] = field(default_factory=dict)
    evals: dict[int, LLMEvalPoint] = field(default_factory=dict)


@dataclass
class LLMComparisonBundle:
    """Complete multi-run LLM comparison bundle ready for HTML & Markdown rendering."""

    generated_at: str
    prompts: list[LLMCanarySpec]
    runs: list[LLMRunSummary]
    all_eval_steps: list[int]
    core_tasks: list[str]
    gpt2_refs: list[dict[str, Any]] = field(default_factory=load_gpt2_core_references)
    best_flagship_name: str = ""
    best_flagship_lineage: list[str] = field(default_factory=list)


def discover_llm_run_dirs(root: str | Path = "checkpoints_llm") -> list[Path]:
    """Discover run directories under `root` containing `metrics.jsonl` or `config.yaml`."""
    root_path = Path(root)
    if not root_path.exists():
        return []
    if (root_path / "metrics.jsonl").is_file() or (root_path / "config.yaml").is_file():
        return [root_path]
    out: list[Path] = []
    for child in sorted(root_path.iterdir()):
        if not child.is_dir():
            continue
        if (child / "metrics.jsonl").is_file() or (child / "config.yaml").is_file():
            out.append(child)
    return out


_CANARY_SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)\.(?!\d)|[!?;\n]")
_REGEX_META_CHARS = frozenset(r"\(?[|^$+*")


def _extract_canary_scope(completion: str, scope: str = "first_sentence") -> str:
    """Extract the leading answer span (`first_sentence`, `first_line`, or `full`)."""
    stripped = str(completion).lstrip()
    if not stripped:
        return ""
    if scope == "full":
        return stripped.strip()
    if scope == "first_line":
        return stripped.split("\n", 1)[0].strip()
    return _CANARY_SENTENCE_SPLIT_RE.split(stripped, maxsplit=1)[0].strip()


def _find_canary_needle(
    text: str,
    exp: str,
    *,
    case_sensitive: bool = False,
) -> re.Match[str] | None:
    """Locate `exp` in `text` with numeric/word boundaries for alphanumeric targets."""
    needle = str(exp).strip()
    if not needle:
        return None
    flags = 0 if case_sensitive else re.IGNORECASE
    if needle.isdigit():
        rx = rf"(?<![0-9])(?<!\d\.){re.escape(needle)}(?![0-9])(?!\.\d)"
    elif needle.isalnum():
        rx = rf"\b{re.escape(needle)}\b"
    else:
        rx = re.escape(needle)
    return re.search(rx, text, flags=flags)


def _match_canary_expected(
    text: str,
    exp: str,
    *,
    case_sensitive: bool = False,
) -> bool:
    """Match `exp` against `text` with numeric/word boundaries for short alphanumeric targets."""
    return _find_canary_needle(text, exp, case_sensitive=case_sensitive) is not None


def _matches_forbidden_item(prefix: str, item: str) -> bool:
    """Return True if distractor token/phrase/regex `item` appears in `prefix`."""
    token = str(item).strip()
    if not token or not prefix:
        return False
    if any(ch in token for ch in _REGEX_META_CHARS):
        return re.search(token, prefix, flags=re.IGNORECASE) is not None
    esc = re.escape(token)
    left_wb = r"\b" if token[0].isalnum() else ""
    right_wb = r"\b" if token[-1].isalnum() else ""
    return re.search(f"{left_wb}{esc}{right_wb}", prefix, flags=re.IGNORECASE) is not None


def score_canary_completion(
    completion: str,
    expected: Sequence[str] = (),
    *,
    scope: str = "first_sentence",
    match_mode: str = "any",
    case_sensitive: bool = False,
    pattern: str | None = None,
    forbidden_before: Sequence[str] = (),
) -> bool:
    """Score a raw base-model `completion` on its immediate answer clause with distractor guards."""
    scoped = _extract_canary_scope(completion, scope=scope)
    if not scoped:
        return False

    expected_clean = [str(e).strip() for e in expected if str(e).strip()]
    match_pos: int | None = None

    if pattern:
        flags = 0 if case_sensitive else re.IGNORECASE
        m = re.search(pattern, scoped, flags=flags)
        if m is None:
            return False
        match_pos = m.start()
    elif not expected_clean:
        match_pos = 0
    elif match_mode == "all":
        positions: list[int] = []
        for exp in expected_clean:
            m = _find_canary_needle(scoped, exp, case_sensitive=case_sensitive)
            if m is None:
                return False
            positions.append(m.start())
        match_pos = min(positions)
    elif match_mode == "ordered":
        cursor = 0
        first_pos: int | None = None
        for exp in expected_clean:
            m = _find_canary_needle(scoped[cursor:], exp, case_sensitive=case_sensitive)
            if m is None:
                return False
            abs_pos = cursor + m.start()
            if first_pos is None:
                first_pos = abs_pos
            cursor += m.end()
        match_pos = first_pos if first_pos is not None else 0
    else:
        positions = []
        for exp in expected_clean:
            m = _find_canary_needle(scoped, exp, case_sensitive=case_sensitive)
            if m is not None:
                positions.append(m.start())
        if not positions:
            return False
        match_pos = min(positions)

    if forbidden_before and match_pos is not None and match_pos > 0:
        prefix = scoped[:match_pos]
        for distractor in forbidden_before:
            if _matches_forbidden_item(prefix, str(distractor)):
                return False
    return True


def score_canary_spec(
    completion: str,
    spec: LLMCanarySpec | Mapping[str, Any],
) -> bool:
    """Score `completion` against an `LLMCanarySpec` or resolved canary dict."""
    resolved = spec if isinstance(spec, LLMCanarySpec) else canary_spec_from_dict(spec)
    return score_canary_completion(
        completion,
        resolved.expected,
        scope=resolved.scope,
        match_mode=resolved.match_mode,
        case_sensitive=resolved.case_sensitive,
        pattern=resolved.pattern,
        forbidden_before=resolved.forbidden_before,
    )


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _describe_llm_arch(cfg: PolyglotLLMConfig | None) -> str:
    if cfg is None:
        return "unknown arch"
    m = cfg.model
    if m.n_loops > 1 and m.ffn_extra_loops > 0:
        loop_str = f"{m.n_layers}L×{m.n_loops}+{m.ffn_extra_loops}F ({m.effective_layers}A/{m.effective_ffn_layers}F)"
    elif m.n_loops > 1:
        loop_str = f"{m.n_layers}L×{m.n_loops} ({m.effective_layers}L_eff)"
    elif m.ffn_extra_loops > 0:
        loop_str = f"{m.n_layers}L+{m.ffn_extra_loops}F ({m.effective_ffn_layers}F)"
    else:
        loop_str = f"{m.n_layers}L"
    gqa_str = (
        f", GQA {m.n_heads}:{m.effective_kv_heads}"
        if m.effective_kv_heads != m.n_heads
        else f", {m.n_heads}H"
    )
    ffn_lbl = "ReLU²" if m.ffn_type == "relu_sq" else m.ffn_type
    tie_lbl = "tied" if m.tie_embeddings else "untied"
    return f"d={m.d_model}, {loop_str}{gqa_str}, d_ff={m.d_ff} ({ffn_lbl}, {tie_lbl})"


def _describe_llm_optimizer(cfg: PolyglotLLMConfig | None) -> str:
    if cfg is None:
        return "unknown optimizer"
    o = cfg.optim
    t = cfg.training
    pe_l0 = getattr(o, "muon_pe_l0", "1e-3")
    pe_tag = f", l0={pe_l0}" if (o.muon_ortho == "polar_express" and pe_l0 != "1e-3") else ""
    ortho = f"{o.muon_ortho}({o.muon_ns_steps}{pe_tag})" if o.muon_backend == "custom" else "torch.Muon"
    equi_tag = ", equipartition" if getattr(o, "muon_equipartition", False) else ""
    if getattr(o, "muon_subspace_torch", False):
        cc_s = ",1-c" if getattr(o, "muon_torch_carnot_coupled", False) else ""
        if getattr(o, "muon_torch_trace_norm", False):
            torch_tag = f", torch(trace,a={o.muon_torch_alpha:g}{cc_s})"
        else:
            torch_tag = f", torch(s={o.muon_torch_simmer:g},g={o.muon_torch_gain:g}{cc_s})"
    else:
        torch_tag = ""
    eff_lr_m = getattr(cfg, "effective_muon_lr", o.muon_lr)
    eff_lr_a = getattr(cfg, "effective_adamw_lr", o.adamw_lr)
    eff_ema = getattr(cfg, "effective_ema_shadow_decay", t.ema_shadow_decay)
    eff_mom = getattr(cfg, "effective_muon_momentum", o.muon_momentum)
    b_ratio = float(getattr(cfg, "batch_ratio", 1.0) or 1.0)
    lr_mult = float(getattr(cfg, "batch_lr_scale", 1.0) or 1.0)
    sb_note = (
        f" [{lr_mult:g}x@{cfg.tokens_per_step // 1024}k]"
        if abs(b_ratio - 1.0) > 1e-6 and cfg.tokens_per_step > 0
        else ""
    )
    mom_tag = (
        f", mom={eff_mom:.4g}"
        if abs(float(eff_mom) - float(o.muon_momentum)) > 1e-6
        else ""
    )
    parts = [
        f"Muon lr={eff_lr_m:g}{sb_note} ({ortho}{mom_tag}{', normuon' if o.muon_normuon else ''}{equi_tag}{torch_tag})",
        f"AdamW lr={eff_lr_a:g}",
        f"sched={o.scheduler}",
    ]
    if t.carnot_control:
        parts.append(f"Carnot[{t.carnot_gap_min:g}..{t.carnot_gap_max:g}]")
    if t.ema_shadow_decay > 0:
        parts.append(f"EMA={eff_ema:.6g}")
    if t.homeostatic_muon_norm != 0 or t.homeostatic_adamw_norm != 0:
        pm_s = ",per-matrix" if getattr(t, "homeostatic_per_matrix", False) else ""
        parts.append(f"Homeo(W={t.homeostatic_muon_norm:g},E={t.homeostatic_adamw_norm:g}{pm_s})")
    if getattr(t, "epistemic_scoreboard", False):
        parts.append(
            f"Epistemic(H<{t.epistemic_entropy_max:g},w>={t.epistemic_min_weight:g})"
        )
    if getattr(t, "muon_focus_sampling", False):
        parts.append(
            f"MuonFocus(b={t.muon_focus_boost:g},ef={t.muon_focus_easy_floor:g})"
        )
    return ", ".join(parts)


def extract_llm_feature_tags(
    cfg: PolyglotLLMConfig | None,
    *,
    final_lr_muon: float | None = None,
) -> list[dict[str, str]]:
    """Extract concise semantic feature badges highlighting architecture & optimizer physics."""
    if cfg is None:
        return []
    m = cfg.model
    o = cfg.optim
    t = cfg.training
    tags: list[dict[str, str]] = []

    def _add(label: str, tone: str, tip: str) -> None:
        tags.append({"label": label, "tone": tone, "tip": tip})

    # 1. Architecture badges
    if m.n_loops > 1 and m.ffn_extra_loops > 0:
        _add(
            f"Looped K={m.n_loops}+{m.ffn_extra_loops}F",
            "violet",
            f"Asymmetric Law 14d Picard core: {m.n_loops}× full Attn+FFN passes + {m.ffn_extra_loops}× FFN-only associative pass ({m.effective_layers} KV layers / {m.effective_ffn_layers} FFN layers)",
        )
    elif m.n_loops > 1:
        _add(
            f"Looped K={m.n_loops}",
            "violet",
            f"Prelude + {m.n_loops}× looped causal core + Coda ({m.n_layers} -> {m.effective_layers} effective layers) with untied per-loop RMSNorm gains",
        )
    elif m.ffn_extra_loops > 0:
        _add(
            f"FFN+{m.ffn_extra_loops}L",
            "violet",
            f"Unlooped attention ({m.n_layers} KV layers) + {m.ffn_extra_loops}× extra FFN-only associative core passes ({m.effective_ffn_layers} FFN layers)",
        )
    if m.ffn_type == "relu_sq":
        _add("ReLU²", "violet", "2-matrix squared-ReLU FFN (ReLU²)")
    elif m.ffn_type == "swiglu":
        _add("SwiGLU", "info", "3-matrix gated SwiGLU FFN")
    else:
        _add(f"FFN: {m.ffn_type}", "info", f"Feed-forward activation: {m.ffn_type}")

    if m.dropout == 0.0 and m.attention_dropout == 0.0:
        _add("No-Dropout", "muted", "Zero residual & attention dropout for clean pretraining capacity")
    else:
        _add(f"Dropout {m.dropout:g}", "warn", f"Residual dropout={m.dropout:g}, attn={m.attention_dropout:g}")

    if not m.tie_embeddings:
        _add("Untied Head", "info", "Decoupled input token embedding and output lm_head matrices")

    if m.n_kv_heads is not None and m.n_kv_heads < m.n_heads:
        _add(
            f"GQA {m.n_heads}:{m.n_kv_heads}",
            "violet",
            f"Grouped-Query Attention ({m.n_heads} query heads sharing {m.n_kv_heads} KV heads)",
        )

    # 2. Optimizer physics, Carnot, Homeostatic Sphere-Cap, EMA Belay & Solidification
    tok_per_step = int(getattr(cfg, "tokens_per_step", 0) or 0)
    b_ratio = float(getattr(cfg, "batch_ratio", 1.0) or 1.0)
    if tok_per_step > 32_768:
        k_tok = f"{tok_per_step // 1024}k" if tok_per_step % 1024 == 0 else f"{tok_per_step:,}"
        lr_mult = float(getattr(cfg, "batch_lr_scale", 1.0) or 1.0)
        _add(
            f"Superbatch {k_tok}",
            "info",
            f"Superbatch gradient accumulation ({t.device_batch_size}×{cfg.data.seq_len}×{t.grad_accum_steps} = {tok_per_step:,} tok/step, B/B_ref={b_ratio:g}×, LR×{lr_mult:g})",
        )
    if getattr(t, "bf16_weights", False):
        _add(
            "BF16 Weights",
            "info",
            "Explicit non-autocast BF16 live model parameters with lossless FP32 optimizer master weights & states",
        )
    elif getattr(t, "explicit_dtype", False):
        _add(
            "Explicit BF16",
            "info",
            "Explicit non-autocast BF16 compute with FP32 live model weights",
        )
    c_mode = str(getattr(t, "compile_mode", "default") or "default")
    if getattr(t, "compile", False) and c_mode != "default":
        _add(
            c_mode,
            "info",
            f"TorchInductor static compilation mode='{c_mode}'",
        )
    if getattr(o, "muon_equipartition", False):
        _add(
            "EquiMuon",
            "good",
            "Angular Equipartition Muon: scales per-matrix orthogonal updates by ||W_i||_F / ||W||_tot so angular velocity Δθ_i is equipartitioned while conserving total Euclidean step energy",
        )
    if getattr(o, "muon_subspace_torch", False):
        rms_lbl = ", RMS-norm" if getattr(o, "muon_torch_normalize_rms", False) else ""
        cc_lbl = ", Carnot (1-c) gated" if getattr(o, "muon_torch_carnot_coupled", False) else ""
        if getattr(o, "muon_torch_trace_norm", False):
            torch_tip = (
                f"Trace-Normalized Convex Subspace-Torch Muon (α={o.muon_torch_alpha:g}, "
                f"β={o.muon_torch_beta:g}{rms_lbl}{cc_lbl})"
            )
        else:
            torch_tip = (
                f"SVD-free Subspace Drift-Conductivity Muon: simmers settled Stiefel modes at "
                f"{o.muon_torch_simmer:g}× while amplifying coherent drifting subspaces by +{o.muon_torch_gain:g}× "
                f"(β={o.muon_torch_beta:g}{rms_lbl}{cc_lbl})"
            )
        _add("Subspace-Torch", "good", torch_tip)
    if o.muon_ortho == "polar_express" and getattr(o, "muon_pe_l0", "1e-3") != "1e-3":
        _add(
            f"PE-{o.muon_ns_steps} (l0={o.muon_pe_l0})",
            "good",
            f"Deep-tail Polar Express schedule ({o.muon_ns_steps} stages, lower spectral cutoff l0={o.muon_pe_l0}) rescuing ultra-ill-conditioned Layer-0 singular modes down to {o.muon_pe_l0}",
        )
    notch_k = float(getattr(o, "muon_polar_notch_kappa", 0.0) or 0.0)
    if notch_k > 0.0:
        notch_p = int(getattr(o, "muon_polar_notch_power", 2) or 2)
        _add(
            f"PolarNotch κ={notch_k:g}",
            "violet",
            f"SVD-free Apochromatic Polar Notch lens (1 - {notch_k:g}·(σ/σ₁)^{notch_p}, Frobenius-normalized): damps dominant common-noise modes to {(1.0 - notch_k):.2f}× while sharpening rare coherent superbatch tail modes",
        )
    if getattr(t, "homeostatic_per_matrix", False):
        _add(
            "Per-Matrix Cap",
            "info",
            "Per-matrix Law-12 dead-zone sphere caps R_{i,cap} = R_global * (u_{0,i} / U_0) conserving total squared cap sum_i R_{i,cap}^2 == R_global^2",
        )
    if t.carnot_control:
        ver = "v4.3" if t.carnot_monitor_sequences > 0 else "v4.2"
        mon_note = (
            f"0-VAL TrainMon ({t.carnot_monitor_sequences} seqs)"
            if t.carnot_monitor_sequences > 0
            else "VAL thermal gap"
        )
        _add(
            f"Carnot {ver}",
            "good",
            f"Closed-loop Carnot thermal-gap controller ({mon_note}, gap=[{t.carnot_gap_min:g}..{t.carnot_gap_max:g}], knee={t.carnot_muon_knee_mult:g}, p={t.carnot_muon_phase2_power:g}/{t.carnot_adamw_phase2_power:g})",
        )
        if all(abs(t.carnot_gap_min - std_g) > 1e-6 for std_g in (0.006, 0.012, 0.015)):
            _add(
                f"GapMin {t.carnot_gap_min:g}",
                "info",
                f"Custom Carnot steady-state thermal-gap floor carnot_gap_min={t.carnot_gap_min:g} nats",
            )
    if getattr(t, "carnot_monitor_carveout", False) and t.carnot_monitor_sequences > 0:
        _add(
            "Mon-Carveout",
            "good",
            f"Gradient-excluded Carnot monitor row-group carveout ({t.carnot_monitor_sequences} monitor sequences strictly excluded from BOSBestFitStream)",
        )

    if t.homeostatic_muon_norm != 0.0 or t.homeostatic_adamw_norm != 0.0:
        w_str = (
            f"{abs(t.homeostatic_muon_norm):g}×W0"
            if t.homeostatic_muon_norm < 0
            else f"{t.homeostatic_muon_norm:g}"
        )
        e_str = (
            f"{abs(t.homeostatic_adamw_norm):g}×E0"
            if t.homeostatic_adamw_norm < 0
            else f"{t.homeostatic_adamw_norm:g}"
        )
        parts = []
        if t.homeostatic_muon_norm != 0.0:
            parts.append(f"W<={w_str}")
        if t.homeostatic_adamw_norm != 0.0:
            parts.append(f"E<={e_str}")
        _add(
            f"Homeo {' '.join(parts)}",
            "info",
            f"Law 12 Homeostatic Dead-Zone Sphere-Cap WD (gain={t.homeostatic_wd_gain:g}): zero origin decay inside cap",
        )

    if t.ema_shadow_decay > 0.0:
        _add(
            "EMA Belay",
            "violet",
            f"Neocortex FP32 EMA Moving-Belay (decay={t.ema_shadow_decay:g}, elastic_pull={t.ema_elastic_pull:g})",
        )

    snap_every = int(getattr(t, "belay_snap_every", 0) or 0)
    a_m = float(getattr(t, "belay_snap_muon_alpha", 0.0) or 0.0)
    a_e = float(getattr(t, "belay_snap_embed_alpha", 0.0) or 0.0)
    a_n = float(getattr(t, "belay_snap_norm_alpha", 0.0) or 0.0)
    if snap_every > 0 and (a_m > 0.0 or a_e > 0.0 or a_n > 0.0):
        k_lbl = f"{snap_every // 1000}k" if snap_every % 1000 == 0 else str(snap_every)
        if a_m == a_e == a_n:
            a_lbl = f"α={a_m:g}"
        else:
            a_lbl = f"M={a_m:g}/E={a_e:g}/N={a_n:g}"
        _add(
            f"Condense {k_lbl} ({a_lbl})",
            "good",
            f"Wake-Consolidate post-Carnot condensation every {snap_every:,} steps (Muon α={a_m:g}, Embed α={a_e:g}, Norm α={a_n:g})",
        )

    if getattr(t, "epistemic_scoreboard", False):
        prob_str = (
            f", probation={t.epistemic_probation_capacity}"
            if getattr(t, "epistemic_probation_capacity", 0) > 0
            else ""
        )
        _add(
            f"Epistemic w>={t.epistemic_min_weight:g}",
            "good",
            f"Temporal Epistemic Truthiness Scoreboard (2^{t.epistemic_table_bits} slots, H<{t.epistemic_entropy_max:g}, NLL>{t.epistemic_suspect_nll:g}, γ={t.epistemic_penalty_gamma:g}{prob_str})",
        )
    if getattr(t, "muon_focus_sampling", False):
        _add(
            "Muon-Focus",
            "good",
            (
                f"Decoupled Muon-Focus / AdamW-Calibrate split-readout knife-edge token sampling "
                f"(boost={t.muon_focus_boost:g}, easy_floor={t.muon_focus_easy_floor:g}, "
                f"outlier_floor={t.muon_focus_outlier_floor:g}, m0={t.muon_focus_margin_center:g}, "
                f"width={t.muon_focus_margin_width:g}, warmup={t.muon_focus_warmup_steps:,})"
            ),
        )

    is_d2z = (
        o.scheduler != "constant"
        and o.min_lr_ratio == 0.0
        and (o.decay_ratio > 0.0 or o.scheduler == "cosine" or o.cooldown_start_step is not None)
    )
    if is_d2z or (final_lr_muon is not None and final_lr_muon <= 1e-8):
        _add(
            "Solidified",
            "good",
            f"Zero-Temperature Solidification ({o.scheduler} -> min_lr_ratio=0.0)",
        )

    return tags


def _estimate_model_params(cfg: PolyglotLLMConfig | None) -> int:
    """Fast closed-form parameter estimate for FLOP fallback when `flops_so_far` is unlogged."""
    if cfg is None:
        return 0
    m = cfg.model
    d = m.d_model
    kv_d = m.effective_kv_heads * m.head_dim
    attn = d * (d + 2 * kv_d + d)
    ffn = (3 * d * m.d_ff) if m.ffn_type == "swiglu" else (2 * d * m.d_ff)
    emb = m.vocab_size * d * (1 if m.tie_embeddings else 2)
    return emb + m.n_layers * (attn + ffn + 2 * d) + d


def _classify_run_regimes(
    name: str,
    cfg: PolyglotLLMConfig | None,
    est_params: int,
) -> tuple[str, bool, bool, bool]:
    """Classify `(scale_bracket, has_carnot, is_unified, is_wsd_baseline)` for preset filtering."""
    low = name.lower()
    if (
        "d16" in low
        or "235m" in low
        or est_params >= 175_000_000
        or (cfg is not None and cfg.model.d_model >= 960)
    ):
        scale = "d16"
    elif (
        "d12" in low
        or "110m" in low
        or 90_000_000 <= est_params < 175_000_000
        or (cfg is not None and cfg.model.d_model >= 700)
    ):
        scale = "d12"
    else:
        scale = "d8"

    has_carnot = bool(cfg is not None and cfg.training.carnot_control) or ("carnot" in low)
    is_unified = ("unified" in low) or bool(
        cfg is not None
        and cfg.model.n_loops > 1
        and cfg.model.ffn_type == "relu_sq"
        and (
            cfg.training.carnot_control
            or cfg.training.ema_shadow_decay > 0.0
            or cfg.training.homeostatic_muon_norm != 0.0
        )
    )
    is_wsd = (
        ("wsd" in low)
        or ("baseline" in low)
        or bool(
            cfg is not None
            and not has_carnot
            and not is_unified
            and ("wsd" in cfg.optim.scheduler or cfg.optim.scheduler == "constant")
        )
    )
    return scale, has_carnot, is_unified, is_wsd


def _assign_default_visibility(runs: list[LLMRunSummary]) -> None:
    """Select ~8-10 flagship, active, and WSD baseline runs on first visit when 10+ runs exist."""
    if len(runs) < 10:
        for r in runs:
            r.default_visible = True
        return

    selected: set[str] = {r.name for r in runs if r.is_active}
    for bracket in ("d16", "d12", "d8"):
        b_runs = [r for r in runs if r.scale_bracket == bracket and not r.is_sft]
        if not b_runs:
            continue
        ranked = sorted(
            b_runs,
            key=lambda x: (
                x.best_val_bpb if x.best_val_bpb is not None else 999.0,
                -x.latest_step,
                x.name,
            ),
        )
        for top_r in ranked[:2]:
            selected.add(top_r.name)
        explicit_base = [r for r in ranked if "baseline" in r.name.lower()]
        wsd_candidates = explicit_base or [
            r for r in ranked if r.is_wsd_baseline and not r.has_carnot
        ]
        if wsd_candidates:
            selected.add(wsd_candidates[0].name)

    if not selected and runs:
        selected.add(runs[0].name)

    for r in runs:
        r.default_visible = r.name in selected


def _normalize_eval_samples(
    raw_samples: Any,
    known_specs_by_id: dict[str, LLMCanarySpec],
    known_specs_by_prompt: dict[str, LLMCanarySpec],
    discovered_specs: list[LLMCanarySpec],
) -> tuple[dict[str, str], dict[str, bool]]:
    """Parse `samples` from an `eval` record whether formatted as a list of dicts or a dict."""
    completions: dict[str, str] = {}
    hits: dict[str, bool] = {}

    def _register_spec(
        pid: str,
        prompt_text: str,
        category: str = "General",
        expected: list[str] | None = None,
    ) -> LLMCanarySpec:
        if pid in known_specs_by_id:
            return known_specs_by_id[pid]
        if prompt_text and prompt_text in known_specs_by_prompt:
            return known_specs_by_prompt[prompt_text]
        spec = LLMCanarySpec(
            id=pid,
            category=category or "General",
            prompt=prompt_text or pid,
            expected=list(expected or []),
        )
        known_specs_by_id[spec.id] = spec
        known_specs_by_prompt[spec.prompt] = spec
        discovered_specs.append(spec)
        return spec

    def _score_against_spec(
        comp_text: str,
        spec: LLMCanarySpec,
        fallback_flag: Any = None,
    ) -> bool:
        if spec.expected or spec.pattern:
            return score_canary_spec(comp_text, spec)
        if isinstance(fallback_flag, bool):
            return bool(fallback_flag)
        return bool(comp_text.strip())

    if isinstance(raw_samples, list):
        for idx, item in enumerate(raw_samples):
            if not isinstance(item, dict):
                continue
            prompt_txt = str(item.get("prompt", item.get("src", ""))).strip()
            pid = str(item.get("id", "")).strip()
            if not pid:
                if prompt_txt in known_specs_by_prompt:
                    pid = known_specs_by_prompt[prompt_txt].id
                else:
                    pid = f"canary_{idx:02d}"
            exp_raw = item.get("expected")
            exp_list = (
                [str(x) for x in exp_raw]
                if isinstance(exp_raw, list)
                else ([str(exp_raw)] if isinstance(exp_raw, str) else None)
            )
            spec = _register_spec(
                pid,
                prompt_txt,
                category=str(item.get("category", "General")),
                expected=exp_list,
            )
            comp = str(
                item.get(
                    "completion",
                    item.get(
                        "response",
                        item.get("continuation", item.get("output", item.get("hyp", ""))),
                    ),
                )
            )
            completions[spec.id] = comp
            raw_flag = item.get("passed", item.get("matched", item.get("hit")))
            hits[spec.id] = _score_against_spec(comp, spec, fallback_flag=raw_flag)
    elif isinstance(raw_samples, dict):
        for idx, (k, val) in enumerate(raw_samples.items()):
            key_str = str(k).strip()
            if isinstance(val, dict):
                prompt_txt = str(val.get("prompt", key_str)).strip()
                pid = str(val.get("id", key_str if key_str in known_specs_by_id else "")).strip()
                if not pid:
                    pid = (
                        known_specs_by_prompt[prompt_txt].id
                        if prompt_txt in known_specs_by_prompt
                        else f"canary_{idx:02d}"
                    )
                exp_raw = val.get("expected")
                exp_list = [str(x) for x in exp_raw] if isinstance(exp_raw, list) else None
                spec = _register_spec(
                    pid,
                    prompt_txt,
                    category=str(val.get("category", "General")),
                    expected=exp_list,
                )
                comp = str(
                    val.get(
                        "completion",
                        val.get("response", val.get("continuation", val.get("output", ""))),
                    )
                )
                completions[spec.id] = comp
                raw_flag = val.get("passed", val.get("matched", val.get("hit")))
                hits[spec.id] = _score_against_spec(comp, spec, fallback_flag=raw_flag)
            else:
                if key_str in known_specs_by_id:
                    spec = known_specs_by_id[key_str]
                elif key_str in known_specs_by_prompt:
                    spec = known_specs_by_prompt[key_str]
                else:
                    spec = _register_spec(f"canary_{idx:02d}", key_str)
                comp = str(val)
                completions[spec.id] = comp
                hits[spec.id] = _score_against_spec(comp, spec)

    return completions, hits


def _clean_float_dict(raw: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(raw, Mapping):
        for tk, tv in raw.items():
            fv = _opt_float(tv)
            if fv is not None:
                out[str(tk)] = fv
    return out


def _load_core_backfill_cache(run_dir: Path) -> dict[str, Any]:
    """Load `<run_dir>/core_backfill_cache.json` supporting structured and flat step schemas."""
    cache_path = run_dir / _CORE_BACKFILL_CACHE_FILENAME
    empty: dict[str, Any] = {"version": 1, "steps": {}, "checkpoints": {}}
    if not cache_path.is_file():
        return empty
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return empty
    if not isinstance(raw, dict):
        return empty

    steps_out: dict[str, dict[str, Any]] = {}
    raw_steps = raw.get("steps")
    if isinstance(raw_steps, dict):
        for sk, sv in raw_steps.items():
            if isinstance(sv, dict):
                steps_out[str(sk).strip()] = dict(sv)

    # Also support flat `{ "<step>": { "core_nc_metric": ..., "core_v2_metric": ... } }` files
    for top_k, top_v in raw.items():
        k_str = str(top_k).strip()
        if k_str in ("version", "steps", "checkpoints"):
            continue
        if k_str.isdigit() and isinstance(top_v, dict):
            steps_out.setdefault(k_str, dict(top_v))

    ckpts_out: dict[str, dict[str, Any]] = {}
    raw_ckpts = raw.get("checkpoints")
    if isinstance(raw_ckpts, dict):
        for ck, cv in raw_ckpts.items():
            if isinstance(cv, dict):
                ckpts_out[str(ck)] = dict(cv)

    return {
        "version": int(raw.get("version", 1) or 1),
        "steps": steps_out,
        "checkpoints": ckpts_out,
    }


def _save_core_backfill_cache(run_dir: Path, cache_obj: Mapping[str, Any]) -> None:
    """Atomically write `<run_dir>/core_backfill_cache.json`."""
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_path = run_dir / _CORE_BACKFILL_CACHE_FILENAME
    tmp_path = run_dir / f".{_CORE_BACKFILL_CACHE_FILENAME}.tmp"
    try:
        tmp_path.write_text(
            json.dumps(dict(cache_obj), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        tmp_path.replace(cache_path)
    except OSError:
        tmp_path.unlink(missing_ok=True)


def _recompute_run_best_metrics(run: LLMRunSummary) -> None:
    """Recompute `best_val_bpb`, `best_val_loss`, `best_core_*`, and `best_canary_pct` from `run.evals`."""
    best_bpb: float | None = None
    best_bpb_step: int | None = None
    best_loss: float | None = None
    best_loss_step: int | None = None
    best_core: float | None = None
    best_core_step: int | None = None
    best_core_nc: float | None = None
    best_core_nc_step: int | None = None
    best_core_v2: float | None = None
    best_core_v2_step: int | None = None
    best_canary: float | None = None
    best_canary_step: int | None = None

    for step, ev in sorted(run.evals.items()):
        if ev.val_bpb is not None and ev.val_bpb > 0 and (best_bpb is None or ev.val_bpb < best_bpb):
            best_bpb = ev.val_bpb
            best_bpb_step = step
        if ev.val_loss is not None and ev.val_loss > 0 and (best_loss is None or ev.val_loss < best_loss):
            best_loss = ev.val_loss
            best_loss_step = step
        if ev.core_metric is not None and (best_core is None or ev.core_metric > best_core):
            best_core = ev.core_metric
            best_core_step = step
        nc_val = (
            ev.core_nc_metric
            if ev.core_nc_metric is not None
            else (None if ev.is_chatcore else ev.core_metric)
        )
        if nc_val is not None and (best_core_nc is None or nc_val > best_core_nc):
            best_core_nc = nc_val
            best_core_nc_step = step
        if ev.core_v2_metric is not None and (
            best_core_v2 is None or ev.core_v2_metric > best_core_v2
        ):
            best_core_v2 = ev.core_v2_metric
            best_core_v2_step = step
        if ev.canary_mastery_pct is not None and (
            best_canary is None or ev.canary_mastery_pct > best_canary
        ):
            best_canary = ev.canary_mastery_pct
            best_canary_step = step

    run.best_val_bpb = best_bpb
    run.best_val_bpb_step = best_bpb_step
    run.best_val_loss = best_loss
    run.best_val_loss_step = best_loss_step
    run.best_core_metric = best_core
    run.best_core_step = best_core_step
    run.best_core_nc_metric = best_core_nc
    run.best_core_nc_step = best_core_nc_step
    run.best_core_v2_metric = best_core_v2
    run.best_core_v2_step = best_core_v2_step
    run.best_canary_pct = best_canary
    run.best_canary_step = best_canary_step

    all_steps = list(run.train_points.keys()) + list(run.evals.keys())
    if all_steps:
        newest = max(all_steps)
        if newest > run.latest_step:
            run.latest_step = newest
            if run.config is None:
                run.max_steps = max(run.max_steps, newest)
        if run.latest_step in run.evals:
            run.latest_tokens = max(run.latest_tokens, run.evals[run.latest_step].tokens_seen)
            run.latest_flops = max(run.latest_flops, run.evals[run.latest_step].flops_so_far)


def _merge_core_backfill_step_into_run(
    run: LLMRunSummary,
    step: int,
    entry: Mapping[str, Any],
) -> None:
    """Merge one cached `{core_nc_*, core_v2_*}` step dictionary into `run.evals[step]`."""
    nc_metric = _opt_float(entry.get("core_nc_metric", entry.get("core_metric")))
    nc_centered = _clean_float_dict(
        entry.get("core_nc_centered", entry.get("core_centered", entry.get("centered_results")))
    )
    nc_tasks = _clean_float_dict(
        entry.get("core_nc_tasks", entry.get("core_tasks", entry.get("results")))
    )
    v2_metric = _opt_float(entry.get("core_v2_metric"))
    v2_centered = _clean_float_dict(
        entry.get("core_v2_centered", entry.get("v2_centered_results"))
    )
    v2_tasks = _clean_float_dict(
        entry.get("core_v2_tasks", entry.get("v2_results"))
    )

    if nc_metric is None and nc_centered:
        nc_metric = round(sum(nc_centered.values()) / len(nc_centered), 5)
    if v2_metric is None and "core_v2_metric" not in entry and v2_centered:
        v2_metric = round(sum(v2_centered.values()) / len(v2_centered), 5)

    if nc_metric is None and not nc_centered and v2_metric is None and not v2_centered:
        return

    ev = run.evals.get(step)
    tr = run.train_points.get(step)
    raw_tok = entry.get("tokens_seen")
    tok_seen = (
        int(raw_tok)
        if isinstance(raw_tok, (int, float)) and int(raw_tok) > 0
        else (
            tr.tokens_seen
            if (tr is not None and tr.tokens_seen > 0)
            else (step * run.tokens_per_step)
        )
    )
    flops = (
        tr.flops_so_far
        if (tr is not None and tr.flops_so_far > 0.0)
        else (float(6 * run.est_params * tok_seen) if run.est_params > 0 else 0.0)
    )

    if ev is None:
        ev = LLMEvalPoint(
            step=step,
            tokens_seen=tok_seen,
            flops_so_far=flops,
            lr_muon=tr.lr_muon if tr is not None else None,
            lr_adamw=tr.lr_adamw if tr is not None else None,
            muon_frob=tr.muon_frob if tr is not None else None,
            adamw_frob=tr.adamw_frob if tr is not None else None,
            carnot_c=tr.carnot_c if tr is not None else None,
        )
        run.evals[step] = ev
    else:
        if ev.tokens_seen <= 0 and tok_seen > 0:
            ev.tokens_seen = tok_seen
        if ev.flops_so_far <= 0.0 and flops > 0.0:
            ev.flops_so_far = flops

    if nc_metric is not None:
        if ev.core_nc_metric is None:
            ev.core_nc_metric = nc_metric
        if ev.core_metric is None:
            ev.core_metric = nc_metric
    if nc_tasks and not ev.core_nc_tasks:
        ev.core_nc_tasks = dict(nc_tasks)
    if nc_centered and (not ev.core_centered or ev.is_chatcore):
        if not ev.is_chatcore:
            ev.core_centered = dict(nc_centered)
            ev.has_core_eval = True

    if v2_metric is not None:
        if ev.core_v2_metric is None:
            ev.core_v2_metric = v2_metric
        if v2_tasks and not ev.core_v2_tasks:
            ev.core_v2_tasks = dict(v2_tasks)
        if v2_centered and not ev.core_v2_centered:
            ev.core_v2_centered = dict(v2_centered)
        ev.has_core_v2_eval = True


def _merge_cached_core_backfill_into_run(run: LLMRunSummary) -> bool:
    """Read `<run_dir>/core_backfill_cache.json` (zero-GPU) and merge into `run.evals`."""
    cache = _load_core_backfill_cache(run.run_dir)
    steps_map = cache.get("steps", {})
    if not isinstance(steps_map, dict) or not steps_map:
        return False

    merged_any = False
    for step_key, entry in sorted(steps_map.items(), key=lambda kv: str(kv[0])):
        if not isinstance(entry, Mapping):
            continue
        try:
            step_num = int(entry.get("step", step_key))
        except (TypeError, ValueError):
            continue
        if step_num < 0:
            continue
        _merge_core_backfill_step_into_run(run, step_num, entry)
        merged_any = True

    if merged_any:
        run.evals = dict(sorted(run.evals.items()))
        _recompute_run_best_metrics(run)
    return merged_any


def _extract_dual_core_eval_result(core_res: Any) -> dict[str, Any]:
    """Extract `COREnc` and `COREv2` compatibility-safely from `CoreEvalResult` or a dict."""
    if isinstance(core_res, Mapping):
        raw_nc = _opt_float(core_res.get("core_nc_metric", core_res.get("core_metric")))
        nc_tasks = _clean_float_dict(
            core_res.get("results", core_res.get("core_nc_tasks", core_res.get("core_tasks")))
        )
        nc_centered = _clean_float_dict(
            core_res.get(
                "centered_results",
                core_res.get("core_nc_centered", core_res.get("core_centered")),
            )
        )
        raw_v2 = _opt_float(core_res.get("core_v2_metric"))
        v2_tasks = _clean_float_dict(
            core_res.get("v2_results", core_res.get("core_v2_tasks"))
        )
        v2_centered = _clean_float_dict(
            core_res.get("v2_centered_results", core_res.get("core_v2_centered"))
        )
        max_per = int(core_res.get("max_per_task", 0) or 0)
    else:
        raw_nc = _opt_float(getattr(core_res, "core_nc_metric", None))
        if raw_nc is None:
            raw_nc = _opt_float(getattr(core_res, "core_metric", None))
        nc_tasks = _clean_float_dict(getattr(core_res, "results", None))
        nc_centered = _clean_float_dict(
            getattr(core_res, "centered_results", None)
            or getattr(core_res, "core_centered", None)
        )
        raw_v2 = _opt_float(getattr(core_res, "core_v2_metric", None))
        v2_tasks = _clean_float_dict(
            getattr(core_res, "v2_results", None)
            or getattr(core_res, "core_v2_tasks", None)
        )
        v2_centered = _clean_float_dict(
            getattr(core_res, "v2_centered_results", None)
            or getattr(core_res, "core_v2_centered", None)
        )
        max_per = int(getattr(core_res, "max_per_task", 0) or 0)

    if raw_nc is None and nc_centered:
        raw_nc = sum(nc_centered.values()) / len(nc_centered)

    payload: dict[str, Any] = {
        "core_nc_metric": round(float(raw_nc), 5) if raw_nc is not None else None,
        "core_nc_tasks": {k: round(float(v), 6) for k, v in nc_tasks.items()},
        "core_nc_centered": {k: round(float(v), 6) for k, v in nc_centered.items()},
        "core_v2_metric": round(float(raw_v2), 5) if raw_v2 is not None else None,
        "core_v2_tasks": (
            {k: round(float(v), 6) for k, v in v2_tasks.items()}
            if raw_v2 is not None
            else {}
        ),
        "core_v2_centered": (
            {k: round(float(v), 6) for k, v in v2_centered.items()}
            if raw_v2 is not None
            else {}
        ),
    }
    if max_per > 0:
        payload["max_per_task"] = max_per
    return payload


def _resolve_backfill_tokenizer(
    cfg: PolyglotLLMConfig | None,
    ckpt_meta: Mapping[str, Any] | None,
    tokenizer_cache: dict[tuple[str, int | None, str], Any],
) -> Any:
    """Resolve and cache `LLMTokenizer` for checkpoint `CORE` backfilling without circular imports."""
    from polyglot.llm.tokenizer import LLMTokenizer

    tok_meta = (ckpt_meta or {}).get("tokenizer_meta")
    expected_vocab = (
        int(tok_meta["vocab_size"])
        if isinstance(tok_meta, Mapping) and tok_meta.get("vocab_size")
        else (int(cfg.model.vocab_size) if cfg is not None else None)
    )
    enc_name = (
        str(tok_meta.get("name", tok_meta.get("encoding", ""))).strip()
        if isinstance(tok_meta, Mapping)
        else ""
    )
    tok_dir_str = str(cfg.data.tokenizer_dir) if cfg is not None else ""
    cache_key = (tok_dir_str, expected_vocab, enc_name)
    if cache_key in tokenizer_cache:
        return tokenizer_cache[cache_key]

    resolved: Any = None
    if tok_dir_str:
        tok_dir = Path(tok_dir_str)
        pkl_candidate = tok_dir if tok_dir.is_file() else (tok_dir / "tokenizer.pkl")
        if pkl_candidate.is_file():
            dir_tok = LLMTokenizer.from_directory(tok_dir)
            if expected_vocab is None or dir_tok.vocab_size == expected_vocab:
                resolved = dir_tok

    if resolved is None and enc_name:
        try:
            if enc_name.endswith("_chat"):
                resolved = LLMTokenizer.from_tiktoken(
                    enc_name[: -len("_chat")],
                    add_chat_special_tokens=True,
                )
            else:
                resolved = LLMTokenizer.from_tiktoken(enc_name)
        except Exception:
            resolved = None

    if resolved is None:
        if tok_dir_str:
            tok_dir = Path(tok_dir_str)
            pkl_candidate = tok_dir if tok_dir.is_file() else (tok_dir / "tokenizer.pkl")
            if pkl_candidate.is_file():
                resolved = LLMTokenizer.from_directory(tok_dir)
        if resolved is None:
            resolved = LLMTokenizer.from_tiktoken("gpt2")

    tokenizer_cache[cache_key] = resolved
    return resolved


def backfill_llm_core_for_runs(
    runs: Sequence[LLMRunSummary | str | Path],
    *,
    backfill_archived_steps: bool = False,
    device: str = "cpu",
    core_max_per_task: int = 250,
    archive_dir: str | Path | None = None,
    eval_bundle_dir: str | Path | None = None,
    include_sft: bool = False,
    progress_log: Callable[[str], None] | None = None,
) -> dict[str, int]:
    """Evaluate uncached `best.pt` / `latest.pt` (and optional archived `step_*.pt`) for `COREv2` + `COREnc`.

    Persists results atomically into `<run_dir>/core_backfill_cache.json` keyed by
    `(filename, mtime_ns, size, core_max_per_task)` so subsequent passes skip reloads.
    """
    resolved_runs: list[LLMRunSummary] = []
    for item in runs:
        if isinstance(item, LLMRunSummary):
            resolved_runs.append(item)
        else:
            resolved_runs.append(_parse_single_llm_run(Path(item), {}, {}, []))

    use_default_loader = load_llm_checkpoint is None
    loader_fn = load_llm_checkpoint
    if loader_fn is None:
        from polyglot.llm.checkpoint import load_llm_checkpoint as _default_loader

        loader_fn = _default_loader

    eval_fn = evaluate_core_benchmark
    if eval_fn is None:
        from polyglot.llm.eval import evaluate_core_benchmark as _default_eval

        eval_fn = _default_eval

    resolved_dev: Any = None
    reusable_models: dict[str, Any] = {}

    def _get_dev() -> Any:
        nonlocal resolved_dev
        if resolved_dev is None:
            from polyglot.hardware import configure_cuda_performance, resolve_device

            resolved_dev = resolve_device(device) if isinstance(device, str) else device
            configure_cuda_performance(resolved_dev)
        return resolved_dev

    tokenizer_cache: dict[tuple[str, int | None, str], Any] = {}
    stats = {"evaluated": 0, "cache_hits": 0, "skipped_sft": 0}
    eff_max_per_task = int(core_max_per_task)

    for run in resolved_runs:
        if run.is_sft and not include_sft:
            stats["skipped_sft"] += 1
            continue

        cache = _load_core_backfill_cache(run.run_dir)
        steps_cache: dict[str, dict[str, Any]] = cache.setdefault("steps", {})
        ckpts_cache: dict[str, dict[str, Any]] = cache.setdefault("checkpoints", {})
        cache_dirty = False

        # Discover candidate checkpoints: local best.pt / latest.pt + optional archived step_*.pt
        candidate_ckpts: list[Path] = []
        for named in ("best.pt", "latest.pt"):
            p_named = run.run_dir / named
            if p_named.is_file():
                candidate_ckpts.append(p_named)

        if backfill_archived_steps:
            if archive_dir is not None:
                arch_root: Path | None = Path(archive_dir)
            elif run.config is not None and run.config.training.archive_dir:
                arch_root = Path(run.config.training.archive_dir)
            else:
                arch_root = _resolve_default_llm_archive_dir()

            step_ckpt_by_name: dict[str, Path] = {}
            if arch_root is not None:
                arch_run_dir = arch_root / run.name
                try:
                    if arch_run_dir.is_dir():
                        for sp in sorted(arch_run_dir.glob("step_*.pt")):
                            if sp.is_file():
                                step_ckpt_by_name[sp.name] = sp
                except OSError:
                    pass
            try:
                for sp in sorted(run.run_dir.glob("step_*.pt")):
                    if sp.is_file():
                        step_ckpt_by_name[sp.name] = sp
            except OSError:
                pass
            for sname in sorted(step_ckpt_by_name):
                candidate_ckpts.append(step_ckpt_by_name[sname])

        if not candidate_ckpts:
            _merge_cached_core_backfill_into_run(run)
            continue

        inode_results: dict[tuple[int, int], dict[str, Any]] = {}

        for ckpt_path in candidate_ckpts:
            try:
                st = ckpt_path.stat()
            except OSError:
                continue

            ckpt_key = (
                f"{ckpt_path.name}::{st.st_mtime_ns}::{st.st_size}::{eff_max_per_task}"
            )
            inode_sig = (int(st.st_dev), int(st.st_ino))

            cached_ckpt = ckpts_cache.get(ckpt_key)
            if isinstance(cached_ckpt, dict) and cached_ckpt.get("core_v2_metric") is not None:
                stats["cache_hits"] += 1
                inode_results[inode_sig] = cached_ckpt
                c_step = int(cached_ckpt.get("step", 0) or 0)
                if c_step >= 0 and str(c_step) not in steps_cache:
                    steps_cache[str(c_step)] = dict(cached_ckpt)
                    cache_dirty = True
                continue

            # Hardlink / same-inode shortcut (e.g. `latest.pt` hardlinked to `best.pt`)
            if inode_sig in inode_results:
                stats["cache_hits"] += 1
                ckpts_cache[ckpt_key] = dict(inode_results[inode_sig])
                cache_dirty = True
                continue

            # Filename step shortcut for `step_XXXXXX.pt` if that step is already cached at matching max_per_task
            m_step_file = _STEP_CKPT_RE.match(ckpt_path.name)
            file_step_hint = int(m_step_file.group(1)) if m_step_file is not None else None
            if file_step_hint is not None:
                existing_step_entry = steps_cache.get(str(file_step_hint))
                if (
                    isinstance(existing_step_entry, dict)
                    and existing_step_entry.get("core_v2_metric") is not None
                    and int(existing_step_entry.get("max_per_task", eff_max_per_task))
                    == eff_max_per_task
                ):
                    stats["cache_hits"] += 1
                    ckpts_cache[ckpt_key] = dict(existing_step_entry)
                    inode_results[inode_sig] = existing_step_entry
                    cache_dirty = True
                    continue

            t0_eval = time.perf_counter()
            dev = _get_dev()
            loaded_model, ckpt_cfg, meta = loader_fn(
                ckpt_path,
                device="cpu" if use_default_loader else dev,
                include_optimizer=False,
            )
            if use_default_loader and isinstance(ckpt_cfg, PolyglotLLMConfig):
                arch_key = json.dumps(ckpt_cfg.to_dict().get("model", {}), sort_keys=True)
                cached_model = reusable_models.get(arch_key)
                if cached_model is None:
                    if reusable_models:
                        reusable_models.clear()
                        gc.collect()
                        if getattr(dev, "type", "") == "cuda":
                            torch.cuda.empty_cache()
                    loaded_model.to(dev)
                    loaded_model.eval()
                    reusable_models[arch_key] = loaded_model
                    model = loaded_model
                    loaded_model = None
                else:
                    cached_model.load_state_dict(loaded_model.state_dict(), strict=True)
                    del loaded_model
                    loaded_model = None
                    model = cached_model
            else:
                model = loaded_model
                loaded_model = None
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    fd = os.open(ckpt_path, os.O_RDONLY)
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    finally:
                        os.close(fd)
                except OSError:
                    pass
            try:
                meta_dict = meta if isinstance(meta, Mapping) else {}
                raw_step = int(meta_dict.get("step", 0) or 0)
                ckpt_step = (
                    raw_step
                    if raw_step > 0 or file_step_hint is None
                    else file_step_hint
                )
                ckpt_tokens = int(meta_dict.get("tokens_seen", 0) or 0)

                # Skip duplicate evaluation when `latest.pt` (separate copy) sits at the exact same step as `best.pt`
                existing_step_entry = steps_cache.get(str(ckpt_step))
                if (
                    isinstance(existing_step_entry, dict)
                    and existing_step_entry.get("core_v2_metric") is not None
                    and int(existing_step_entry.get("max_per_task", eff_max_per_task))
                    == eff_max_per_task
                ):
                    stats["cache_hits"] += 1
                    ckpts_cache[ckpt_key] = dict(existing_step_entry)
                    inode_results[inode_sig] = existing_step_entry
                    cache_dirty = True
                    continue

                eff_cfg = ckpt_cfg if isinstance(ckpt_cfg, PolyglotLLMConfig) else run.config
                default_eval_dir = _resolve_default_eval_bundle_dir()
                if eval_bundle_dir is not None:
                    bundle_path = Path(eval_bundle_dir)
                elif eff_cfg is not None and eff_cfg.data.eval_bundle_dir:
                    cand_b = Path(eff_cfg.data.eval_bundle_dir)
                    bundle_path = (
                        cand_b
                        if (cand_b.exists() or not default_eval_dir.exists())
                        else default_eval_dir
                    )
                else:
                    bundle_path = default_eval_dir

                tokenizer = _resolve_backfill_tokenizer(eff_cfg, meta_dict, tokenizer_cache)
                dev_type = getattr(dev, "type", str(dev))
                precision = (
                    "fp32"
                    if dev_type == "cpu"
                    else (eff_cfg.training.precision if eff_cfg is not None else "bf16")
                )
                core_res = eval_fn(
                    model,
                    tokenizer,
                    bundle_path,
                    device=dev,
                    precision=precision,
                    max_per_task=eff_max_per_task,
                )
                dual_payload = _extract_dual_core_eval_result(core_res)
                record_entry: dict[str, Any] = {
                    "step": ckpt_step,
                    "tokens_seen": ckpt_tokens,
                    "max_per_task": int(dual_payload.get("max_per_task", eff_max_per_task)),
                    "source_ckpt": ckpt_path.name,
                    "core_nc_metric": dual_payload["core_nc_metric"],
                    "core_nc_tasks": dual_payload["core_nc_tasks"],
                    "core_nc_centered": dual_payload["core_nc_centered"],
                    "core_v2_metric": dual_payload["core_v2_metric"],
                    "core_v2_tasks": dual_payload["core_v2_tasks"],
                    "core_v2_centered": dual_payload["core_v2_centered"],
                }
                ckpts_cache[ckpt_key] = record_entry
                steps_cache[str(ckpt_step)] = record_entry
                inode_results[inode_sig] = record_entry
                _save_core_backfill_cache(run.run_dir, cache)
                cache_dirty = False
                stats["evaluated"] += 1
                if progress_log is not None:
                    dt_eval = time.perf_counter() - t0_eval
                    v2_f = dual_payload.get("core_v2_metric")
                    nc_f = dual_payload.get("core_nc_metric")
                    v2_s = f"{float(v2_f):.4f}" if v2_f is not None else "—"
                    nc_s = f"{float(nc_f):.4f}" if nc_f is not None else "—"
                    progress_log(
                        f"[cyan]\\[CORE backfill #{stats['evaluated']}][/cyan] "
                        f"[bold]{run.name}[/bold]/{ckpt_path.name} (step={ckpt_step:,}) -> "
                        f"[green]COREv2={v2_s}[/green] | COREnc={nc_s} [dim]({dt_eval:.1f}s)[/dim]"
                    )
            finally:
                if not use_default_loader:
                    del model
                gc.collect()

        if cache_dirty:
            _save_core_backfill_cache(run.run_dir, cache)
        _merge_cached_core_backfill_into_run(run)

    reusable_models.clear()
    gc.collect()
    return stats


def _parse_single_llm_run(
    run_dir: Path,
    known_specs_by_id: dict[str, LLMCanarySpec],
    known_specs_by_prompt: dict[str, LLMCanarySpec],
    discovered_specs: list[LLMCanarySpec],
) -> LLMRunSummary:
    cfg_path = run_dir / "config.yaml"
    cfg: PolyglotLLMConfig | None = None
    if cfg_path.is_file():
        try:
            cfg = PolyglotLLMConfig.from_yaml(cfg_path)
        except Exception:
            cfg = None

    if cfg is not None:
        for item in cfg.training.canary_prompts:
            pid = str(item.get("id", "")).strip()
            ptxt = str(item.get("prompt", "")).strip()
            if pid and ptxt and pid not in known_specs_by_id:
                spec = canary_spec_from_dict(item)
                known_specs_by_id[spec.id] = spec
                known_specs_by_prompt[spec.prompt] = spec
                discovered_specs.append(spec)

    tokens_per_step = cfg.tokens_per_step if cfg is not None else 0
    est_params = _estimate_model_params(cfg)

    is_sft = (run_dir / "sft_config.yaml").is_file() or run_dir.name.lower().startswith("sft_")
    train_by_step: dict[int, LLMTrainPoint] = {}
    eval_by_step: dict[int, LLMEvalPoint] = {}
    metrics_path = run_dir / "metrics.jsonl"

    if metrics_path.is_file():
        for raw_line in metrics_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue

            if row.get("phase") == "sft":
                is_sft = True
            step = int(row.get("step", 0))
            rtype = row.get("type")
            tok_seen = int(
                row.get("tokens_seen")
                or row.get("supervised_tokens_seen")
                or row.get("packed_tokens_seen")
                or (step * tokens_per_step)
            )
            flops = _opt_float(row.get("flops_so_far"))
            if flops is None:
                flops = float(6 * est_params * tok_seen) if est_params > 0 else 0.0

            if rtype == "train":
                lr_m = _opt_float(row.get("lr_muon", row.get("muon_lr", row.get("muon"))))
                lr_a = _opt_float(row.get("lr_adamw", row.get("adamw_lr", row.get("adamw"))))
                train_by_step[step] = LLMTrainPoint(
                    step=step,
                    tokens_seen=tok_seen,
                    flops_so_far=flops,
                    loss=_opt_float(row.get("loss", row.get("train_loss"))),
                    grad_norm=_opt_float(row.get("grad_norm")),
                    lr_muon=lr_m,
                    lr_adamw=lr_a,
                    muon_frob=_opt_float(row.get("muon_frob")),
                    adamw_frob=_opt_float(row.get("adamw_frob", row.get("emb_frob"))),
                    homeo_muon_wd=_opt_float(row.get("homeo_muon_wd")),
                    homeo_adamw_wd=_opt_float(row.get("homeo_adamw_wd")),
                    carnot_c=_opt_float(row.get("carnot_c", row.get("carnot_state_c"))),
                    tok_per_sec=_opt_float(row.get("tok_per_sec")),
                    mfu_pct=_opt_float(row.get("mfu_pct")),
                )
            elif rtype == "eval":
                # Merge if multiple partial eval records share the same step
                prev_ev = eval_by_step.get(step)
                completions, hits = _normalize_eval_samples(
                    row.get("samples"),
                    known_specs_by_id,
                    known_specs_by_prompt,
                    discovered_specs,
                )
                if prev_ev is not None:
                    merged_comp = {**prev_ev.completions, **completions}
                    merged_hits = {**prev_ev.completion_hits, **hits}
                else:
                    merged_comp = completions
                    merged_hits = hits

                if merged_hits:
                    mastery_pct = round(
                        100.0 * sum(1 for v in merged_hits.values() if v) / len(merged_hits),
                        2,
                    )
                    cat_totals: dict[str, int] = {}
                    cat_passed: dict[str, int] = {}
                    for pid_k, hit_v in merged_hits.items():
                        sp_k = known_specs_by_id.get(pid_k)
                        cat_k = sp_k.category if sp_k is not None else "General"
                        cat_totals[cat_k] = cat_totals.get(cat_k, 0) + 1
                        if hit_v:
                            cat_passed[cat_k] = cat_passed.get(cat_k, 0) + 1
                    cat_scores = {
                        ck: round(100.0 * cat_passed.get(ck, 0) / tot, 2)
                        for ck, tot in cat_totals.items()
                        if tot > 0
                    }
                else:
                    mastery_pct = _opt_float(row.get("canary_mastery_pct"))
                    if mastery_pct is None and prev_ev is not None:
                        mastery_pct = prev_ev.canary_mastery_pct
                    raw_cat_scores = row.get("canary_category_scores")
                    cat_scores = (
                        dict(prev_ev.canary_category_scores) if prev_ev is not None else {}
                    )
                    if isinstance(raw_cat_scores, dict):
                        for ck, cv in raw_cat_scores.items():
                            fv = _opt_float(cv)
                            if fv is not None:
                                cat_scores[str(ck)] = fv

                is_chatcore_row = (
                    "core_metric" not in row
                    and "core_nc_metric" not in row
                    and "core_centered" not in row
                    and ("chatcore" in row or "chatcore_centered" in row)
                )
                raw_core_metric = _opt_float(
                    row.get("core_metric", row.get("core_nc_metric", row.get("chatcore")))
                )
                raw_core_nc_metric = _opt_float(row.get("core_nc_metric"))
                fresh_core_tasks = _clean_float_dict(
                    row.get("core_tasks", row.get("chatcore_raw"))
                )
                raw_core_centered = (
                    row.get("core_centered")
                    if isinstance(row.get("core_centered"), dict)
                    else row.get("chatcore_centered")
                )
                fresh_core_centered = _clean_float_dict(raw_core_centered)

                row_has_core = bool(fresh_core_centered) and raw_core_metric is not None
                if (
                    not row_has_core
                    and bool(fresh_core_centered)
                    and "core_metric" not in row
                    and "core_nc_metric" not in row
                    and "chatcore" not in row
                ):
                    raw_core_metric = round(
                        sum(fresh_core_centered.values()) / len(fresh_core_centered), 5
                    )
                    row_has_core = True

                if row_has_core:
                    core_centered = (
                        {**prev_ev.core_centered, **fresh_core_centered}
                        if (prev_ev is not None and prev_ev.has_core_eval)
                        else fresh_core_centered
                    )
                    core_nc_tasks = (
                        {**prev_ev.core_nc_tasks, **fresh_core_tasks}
                        if (prev_ev is not None and prev_ev.core_nc_tasks)
                        else fresh_core_tasks
                    )
                    merged_core_metric = raw_core_metric
                    merged_is_chatcore = is_chatcore_row
                    merged_core_nc_metric = (
                        None
                        if merged_is_chatcore
                        else (
                            raw_core_nc_metric
                            if raw_core_nc_metric is not None
                            else raw_core_metric
                        )
                    )
                    has_core_eval = True
                elif prev_ev is not None and prev_ev.has_core_eval:
                    core_centered = dict(prev_ev.core_centered)
                    core_nc_tasks = dict(prev_ev.core_nc_tasks)
                    merged_core_metric = prev_ev.core_metric
                    merged_core_nc_metric = prev_ev.core_nc_metric
                    merged_is_chatcore = prev_ev.is_chatcore
                    has_core_eval = True
                else:
                    # Ignore forward-filled core_centered dicts on non-CORE eval rows
                    core_centered = {}
                    core_nc_tasks = {}
                    merged_core_metric = (
                        raw_core_metric
                        if raw_core_metric is not None
                        else (prev_ev.core_metric if prev_ev is not None else None)
                    )
                    merged_is_chatcore = (
                        is_chatcore_row
                        if raw_core_metric is not None
                        else (prev_ev.is_chatcore if prev_ev is not None else False)
                    )
                    merged_core_nc_metric = (
                        None
                        if merged_is_chatcore
                        else (
                            raw_core_nc_metric
                            if raw_core_nc_metric is not None
                            else (
                                raw_core_metric
                                if raw_core_metric is not None
                                else (prev_ev.core_nc_metric if prev_ev is not None else None)
                            )
                        )
                    )
                    has_core_eval = False

                # Parse corrected semantic 22-task `COREv2` strictly when `core_v2_*` is present
                # (NEVER mislabeling historical `core_metric` / `COREnc` rows as `COREv2`!)
                raw_core_v2_metric = _opt_float(row.get("core_v2_metric"))
                fresh_core_v2_tasks = _clean_float_dict(row.get("core_v2_tasks"))
                fresh_core_v2_centered = _clean_float_dict(row.get("core_v2_centered"))

                row_has_core_v2 = raw_core_v2_metric is not None
                if (
                    not row_has_core_v2
                    and bool(fresh_core_v2_centered)
                    and "core_v2_metric" not in row
                ):
                    raw_core_v2_metric = round(
                        sum(fresh_core_v2_centered.values()) / len(fresh_core_v2_centered),
                        5,
                    )
                    row_has_core_v2 = True

                if row_has_core_v2:
                    if fresh_core_v2_centered:
                        core_v2_centered = (
                            {**prev_ev.core_v2_centered, **fresh_core_v2_centered}
                            if (prev_ev is not None and prev_ev.has_core_v2_eval)
                            else fresh_core_v2_centered
                        )
                    elif prev_ev is not None and prev_ev.has_core_v2_eval:
                        core_v2_centered = dict(prev_ev.core_v2_centered)
                    else:
                        core_v2_centered = {}
                    core_v2_tasks = (
                        {**prev_ev.core_v2_tasks, **fresh_core_v2_tasks}
                        if (prev_ev is not None and prev_ev.core_v2_tasks)
                        else fresh_core_v2_tasks
                    )
                    merged_core_v2_metric = raw_core_v2_metric
                    has_core_v2_eval = True
                elif prev_ev is not None and prev_ev.has_core_v2_eval:
                    core_v2_centered = dict(prev_ev.core_v2_centered)
                    core_v2_tasks = dict(prev_ev.core_v2_tasks)
                    merged_core_v2_metric = prev_ev.core_v2_metric
                    has_core_v2_eval = True
                else:
                    core_v2_centered = {}
                    core_v2_tasks = {}
                    merged_core_v2_metric = None
                    has_core_v2_eval = False

                raw_gains = row.get("loop_gains")
                loop_gains = (
                    [float(g) for g in raw_gains if _opt_float(g) is not None]
                    if isinstance(raw_gains, list)
                    else (list(prev_ev.loop_gains) if prev_ev is not None else [])
                )

                tr_ref = train_by_step.get(step)
                lr_m = _opt_float(row.get("lr_muon", row.get("muon_lr", row.get("muon"))))
                if lr_m is None and tr_ref is not None:
                    lr_m = tr_ref.lr_muon
                lr_a = _opt_float(row.get("lr_adamw", row.get("adamw_lr", row.get("adamw"))))
                if lr_a is None and tr_ref is not None:
                    lr_a = tr_ref.lr_adamw
                m_frob = _opt_float(row.get("muon_frob"))
                if m_frob is None and tr_ref is not None:
                    m_frob = tr_ref.muon_frob
                a_frob = _opt_float(row.get("adamw_frob", row.get("emb_frob")))
                if a_frob is None and tr_ref is not None:
                    a_frob = tr_ref.adamw_frob
                c_val = _opt_float(row.get("carnot_c", row.get("carnot_state_c")))
                if c_val is None and tr_ref is not None:
                    c_val = tr_ref.carnot_c

                def _pick(new_v: float | None, old_v: float | None) -> float | None:
                    return new_v if new_v is not None else old_v

                eval_by_step[step] = LLMEvalPoint(
                    step=step,
                    epoch=_pick(
                        _opt_float(row.get("epoch")),
                        prev_ev.epoch if prev_ev else None,
                    ),
                    tokens_seen=tok_seen or (prev_ev.tokens_seen if prev_ev else 0),
                    flops_so_far=flops or (prev_ev.flops_so_far if prev_ev else 0.0),
                    val_loss=_pick(
                        _opt_float(row.get("val_loss")),
                        prev_ev.val_loss if prev_ev else None,
                    ),
                    val_bpb=_pick(
                        _opt_float(row.get("val_bpb")),
                        prev_ev.val_bpb if prev_ev else None,
                    ),
                    val_ppl=_pick(
                        _opt_float(row.get("val_ppl")),
                        prev_ev.val_ppl if prev_ev else None,
                    ),
                    carnot_mon_loss=_pick(
                        _opt_float(row.get("carnot_mon_loss")),
                        prev_ev.carnot_mon_loss if prev_ev else None,
                    ),
                    carnot_mon_bpb=_pick(
                        _opt_float(row.get("carnot_mon_bpb")),
                        prev_ev.carnot_mon_bpb if prev_ev else None,
                    ),
                    carnot_live_mon_loss=_pick(
                        _opt_float(
                            row.get("carnot_live_mon_loss", row.get("carnot_mon_live_loss"))
                        ),
                        prev_ev.carnot_live_mon_loss if prev_ev else None,
                    ),
                    carnot_thermal_gap=_pick(
                        _opt_float(
                            row.get(
                                "carnot_thermal_gap",
                                row.get("carnot_mon_gap", row.get("thermal_gap")),
                            )
                        ),
                        prev_ev.carnot_thermal_gap if prev_ev else None,
                    ),
                    carnot_c=_pick(c_val, prev_ev.carnot_c if prev_ev else None),
                    lr_muon=_pick(lr_m, prev_ev.lr_muon if prev_ev else None),
                    lr_adamw=_pick(lr_a, prev_ev.lr_adamw if prev_ev else None),
                    muon_frob=_pick(m_frob, prev_ev.muon_frob if prev_ev else None),
                    adamw_frob=_pick(a_frob, prev_ev.adamw_frob if prev_ev else None),
                    core_metric=merged_core_metric,
                    core_centered=core_centered,
                    has_core_eval=has_core_eval,
                    core_nc_metric=merged_core_nc_metric,
                    core_nc_tasks=core_nc_tasks,
                    core_v2_metric=merged_core_v2_metric,
                    core_v2_tasks=core_v2_tasks,
                    core_v2_centered=core_v2_centered,
                    has_core_v2_eval=has_core_v2_eval,
                    is_chatcore=merged_is_chatcore,
                    canary_mastery_pct=mastery_pct,
                    canary_category_scores=cat_scores,
                    completions=merged_comp,
                    completion_hits=merged_hits,
                    loop_gains=loop_gains,
                )

    train_by_step = dict(sorted(train_by_step.items()))
    eval_by_step = dict(sorted(eval_by_step.items()))

    # Backfill tokens_seen / flops_so_far / lr_muon on eval points from nearest train step if needed
    for step, ev in eval_by_step.items():
        tr = train_by_step.get(step)
        if tr is not None:
            if ev.tokens_seen <= 0 and tr.tokens_seen > 0:
                ev.tokens_seen = tr.tokens_seen
            if ev.flops_so_far <= 0.0 and tr.flops_so_far > 0.0:
                ev.flops_so_far = tr.flops_so_far
            if ev.lr_muon is None:
                ev.lr_muon = tr.lr_muon
            if ev.muon_frob is None:
                ev.muon_frob = tr.muon_frob
            if ev.carnot_c is None:
                ev.carnot_c = tr.carnot_c

    all_seen_steps = list(train_by_step.keys()) + list(eval_by_step.keys())
    latest_step = max(all_seen_steps) if all_seen_steps else 0
    max_steps = cfg.training.max_steps if cfg is not None else max(1, latest_step)

    latest_tokens = 0
    latest_flops = 0.0
    if latest_step in train_by_step:
        latest_tokens = train_by_step[latest_step].tokens_seen
        latest_flops = train_by_step[latest_step].flops_so_far
    if latest_step in eval_by_step:
        latest_tokens = max(latest_tokens, eval_by_step[latest_step].tokens_seen)
        latest_flops = max(latest_flops, eval_by_step[latest_step].flops_so_far)

    tps_vals = [
        pt.tok_per_sec
        for pt in train_by_step.values()
        if pt.tok_per_sec is not None and pt.tok_per_sec > 0
    ]
    if len(tps_vals) > 2:
        tps_vals = tps_vals[1:]  # skip step-1 warmup outlier
    mean_tps = sum(tps_vals) / len(tps_vals) if tps_vals else 0.0

    mfu_vals = [
        pt.mfu_pct for pt in train_by_step.values() if pt.mfu_pct is not None and pt.mfu_pct > 0
    ]
    if len(mfu_vals) > 2:
        mfu_vals = mfu_vals[1:]
    mean_mfu = sum(mfu_vals) / len(mfu_vals) if mfu_vals else 0.0

    final_lr_m: float | None = None
    if train_by_step:
        final_lr_m = train_by_step[max(train_by_step)].lr_muon

    is_active = False
    if 0 < latest_step < max_steps and metrics_path.is_file():
        try:
            is_active = (time.time() - metrics_path.stat().st_mtime) <= 900.0
        except OSError:
            is_active = False

    scale_bracket, has_carnot, is_unified, is_wsd = _classify_run_regimes(
        run_dir.name, cfg, est_params
    )

    ftags = extract_llm_feature_tags(cfg, final_lr_muon=final_lr_m)
    if is_sft:
        ftags = [
            {
                "label": "SFT / Chat",
                "tone": "good",
                "tip": "Supervised Chat & Python Calculator Tool-Use Fine-Tuning (SFT & ChatCORE)",
            },
            *ftags,
        ]

    summary = LLMRunSummary(
        name=run_dir.name,
        run_dir=run_dir,
        config=cfg,
        arch_desc=_describe_llm_arch(cfg),
        optimizer_desc=_describe_llm_optimizer(cfg),
        max_steps=max_steps,
        latest_step=latest_step,
        latest_tokens=latest_tokens,
        latest_flops=latest_flops,
        tokens_per_step=tokens_per_step,
        mean_tok_per_sec=round(mean_tps, 1),
        mean_mfu_pct=round(mean_mfu, 2),
        is_active=is_active,
        est_params=est_params,
        scale_bracket=scale_bracket,
        has_carnot=has_carnot,
        is_unified=is_unified,
        is_wsd_baseline=is_wsd,
        is_sft=is_sft,
        feature_tags=ftags,
        train_points=train_by_step,
        evals=eval_by_step,
    )
    _recompute_run_best_metrics(summary)
    _merge_cached_core_backfill_into_run(summary)
    return summary


_BRACE_COMMA_SPACE_RE = re.compile(
    r"(?<=[A-Za-z0-9_./-])\{\s*([A-Za-z0-9_.-]+(?:\s*,\s*[A-Za-z0-9_.-]+)+)\s*\}"
    r"|\{\s*([A-Za-z0-9_.-]+(?:\s*,\s*[A-Za-z0-9_.-]+)+)\s*\}(?=[A-Za-z0-9_./-])"
)
_BRACE_WHOLE_TOKEN_RE = re.compile(r"[A-Za-z0-9_./-]*\{[A-Za-z0-9_,.-]+\}[A-Za-z0-9_./,{}-]*")
_SINGLE_BRACE_GROUP_RE = re.compile(r"\{([A-Za-z0-9_.-]+(?:,[A-Za-z0-9_.-]+)+)\}")


def _expand_shell_braces_with_groups(text: str) -> tuple[str, list[list[str]]]:
    """Expand shell-style brace patterns (e.g. `foo_{a,b,c}_bar`, `seed{42,43,44}`) in `text`.

    Returns `(expanded_text, expanded_groups)` where each entry in `expanded_groups`
    records the ordered tuple of identifiers generated by one brace-pattern token.
    """
    if "{" not in text or "," not in text:
        return text, []

    def _norm_spaces(m: re.Match[str]) -> str:
        inner = m.group(1) if m.group(1) is not None else m.group(2)
        compact = ",".join(part.strip() for part in inner.split(",") if part.strip())
        return "{" + compact + "}"

    normalized = _BRACE_COMMA_SPACE_RE.sub(_norm_spaces, text)
    groups: list[list[str]] = []

    def _expand_token(m: re.Match[str]) -> str:
        token = m.group(0)
        # Ensure at least one prefix/suffix char outside braces so bare `{a,b}` sets stay intact
        stripped_braces = _SINGLE_BRACE_GROUP_RE.sub("", token)
        if not stripped_braces:
            return token
        items = [token]
        for _ in range(6):
            next_items: list[str] = []
            any_expanded = False
            for cur in items:
                bm = _SINGLE_BRACE_GROUP_RE.search(cur)
                if bm is None:
                    next_items.append(cur)
                    continue
                opts = [p.strip() for p in bm.group(1).split(",") if p.strip()]
                if len(opts) < 2 or len(next_items) + len(opts) > 64:
                    next_items.append(cur)
                    continue
                any_expanded = True
                pre, post = cur[: bm.start()], cur[bm.end() :]
                for opt in opts:
                    next_items.append(f"{pre}{opt}{post}")
            items = next_items
            if not any_expanded:
                break
        if len(items) > 1:
            clean_ids: list[str] = []
            for it in items:
                stem = it.strip(".,;:()")
                if stem.startswith("configs/") and stem.endswith(".yaml"):
                    stem = stem[len("configs/") : -len(".yaml")]
                elif stem.startswith("checkpoints_llm/"):
                    stem = stem[len("checkpoints_llm/") :].split("/", 1)[0]
                elif stem.startswith("checkpoints/"):
                    stem = stem[len("checkpoints/") :].split("/", 1)[0]
                clean_ids.append(stem)
            groups.append(clean_ids)
        return " ".join(items)

    expanded = _BRACE_WHOLE_TOKEN_RE.sub(_expand_token, normalized)
    return expanded, groups


def _expand_shell_braces(text: str) -> str:
    """Return `text` with shell-style `{a,b,c}` identifier patterns expanded."""
    return _expand_shell_braces_with_groups(text)[0]


def _clean_pr_group_title(raw_heading: str) -> str:
    """Extract a clean, concise (~50–88 char) PR group title from a `RESEARCH_LOG.md` heading."""
    s = raw_heading.strip()
    s = re.sub(r"^#{2,4}\s+", "", s)
    s = re.sub(r"^`?\[[A-Z0-9_ &+-]+\]`?\s+(?:for|on)\s+", "", s, flags=re.IGNORECASE)
    s = s.replace("`", "").replace("**", "")
    s = re.sub(
        r"^(?:PR-\d+[a-z]?(?:\s*(?:\.\.|/|,|&|and|to|-|–)\s*(?:PR-)?\d*[a-z]?)*\s*(?:\([^)]*\)\s*)?)+[—–:-]\s*",
        "",
        s,
    )
    s = re.sub(r"\s*[—–-]\s*\[[^\]]+\].*$", "", s)
    s = re.sub(r"^\[[^\]]+\]\s*", "", s)
    s = (
        s.replace("\\to", "→")
        .replace("\\times", "×")
        .replace("\\tau", "τ")
        .replace("\\approx", "≈")
    )

    def _paren_filter(m: re.Match[str]) -> str:
        inner = m.group(1).strip()
        if any(
            kw in inner
            for kw in (
                "configs/",
                "checkpoints",
                "Pre-Reg",
                "RTX ",
                "Verdict",
                "on --device",
                "docs/",
            )
        ):
            return ""
        if len(inner) > 34:
            return ""
        return f"({inner})"

    prev = None
    while s != prev:
        prev = s
        s = re.sub(r"\(([^()]*)\)", _paren_filter, s)
    s = re.sub(r"\s+([,:;])", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip(" —–-:;,")
    if len(s) > 88:
        cut = s[:85].rsplit(" ", 1)[0]
        s = cut.rstrip(" —–-:;,(&") + "…"
    return s


def _expand_heading_sub_ids(heading_prefix: str, owned_nums: Sequence[int]) -> list[str]:
    """Expand heading PR ranges like `PR-99a .. PR-99g` or `PR-84a..d` into explicit sub-IDs."""
    owned_set = set(owned_nums)
    clean_h = heading_prefix.replace("`", "")
    sub_ids: list[str] = []

    # Expand letter ranges: `PR-99a .. PR-99g` or `PR-84a..d`
    for m_rng in re.finditer(
        r"PR-(\d+)([a-z])\s*(?:\.\.|–|-|to)\s*(?:PR-\1)?([a-z])\b",
        clean_h,
    ):
        num = int(m_rng.group(1))
        if num not in owned_set:
            continue
        c0, c1 = ord(m_rng.group(2)), ord(m_rng.group(3))
        if c0 <= c1 and (c1 - c0) <= 25:
            for code in range(c0, c1 + 1):
                pid = f"PR-{num}{chr(code)}"
                if pid not in sub_ids:
                    sub_ids.append(pid)

    for m_pr in re.finditer(r"PR-(\d+)([a-z]?)", clean_h):
        num = int(m_pr.group(1))
        sub = m_pr.group(2)
        if num not in owned_set:
            continue
        pid = f"PR-{num}{sub}"
        if sub and pid not in sub_ids:
            sub_ids.append(pid)

    if not sub_ids:
        for m_pr in re.finditer(r"PR-(\d+)([a-z]?)", clean_h):
            num = int(m_pr.group(1))
            if num in owned_set:
                pid = f"PR-{num}{m_pr.group(2)}"
                if pid not in sub_ids:
                    sub_ids.append(pid)
    return sub_ids


def _locate_research_log_path(
    research_log_path: str | Path | None = None,
    *,
    checkpoints_dir: str | Path | None = None,
) -> Path | None:
    """Locate `docs/RESEARCH_LOG.md` relative to `checkpoints_dir` (or workspace/repo root)."""
    if research_log_path is not None:
        explicit = Path(research_log_path)
        return explicit if explicit.is_file() else None

    if checkpoints_dir is not None:
        cpath = Path(checkpoints_dir).resolve()
        for cand in (
            cpath.parent / "docs" / "RESEARCH_LOG.md",
            cpath / "docs" / "RESEARCH_LOG.md",
        ):
            if cand.is_file():
                return cand
        return None

    for cand in (
        Path.cwd() / "docs" / "RESEARCH_LOG.md",
        Path(__file__).resolve().parents[3] / "docs" / "RESEARCH_LOG.md",
    ):
        if cand.is_file():
            return cand
    return None


def _discover_pr_metadata_from_research_log(
    research_log_path: str | Path | None = None,
    *,
    run_names: Sequence[str] | None = None,
    checkpoints_dir: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Zero-maintenance parser mapping run names to `{pr_id, pr_group, pr_num, pr_title}`.

    Parses `### ...` sections in `docs/RESEARCH_LOG.md`, expands shell-style brace patterns,
    pairs multi-arm sections (`PR-99a .. PR-99g`, `PR-84a / PR-84b / ...`) to exact sub-arm IDs,
    ignores `--resume <parent_ckpt>` references so parent checkpoints keep their original PR,
    and gracefully returns `{}` when `RESEARCH_LOG.md` is absent.
    """
    resolved_log = _locate_research_log_path(
        research_log_path, checkpoints_dir=checkpoints_dir
    )
    if resolved_log is None or not resolved_log.is_file():
        return {}

    try:
        text = resolved_log.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return {}

    sections: list[tuple[str, list[str]]] = []
    cur_hdr = ""
    cur_body: list[str] = []
    for ln in text.splitlines():
        if ln.startswith("### "):
            if cur_hdr:
                sections.append((cur_hdr, cur_body))
            cur_hdr = ln
            cur_body = []
        elif ln.startswith("## "):
            if cur_hdr:
                sections.append((cur_hdr, cur_body))
                cur_hdr = ""
                cur_body = []
        elif cur_hdr:
            cur_body.append(ln)
    if cur_hdr:
        sections.append((cur_hdr, cur_body))

    group_titles: dict[str, str] = {}
    parsed_sections: list[
        tuple[str, list[str], list[list[str]], list[int], list[str], bool]
    ] = []
    candidate_names: set[str] = {str(n) for n in (run_names or []) if str(n)}
    log_discovered_names: set[str] = set()

    for hdr, body_lines in sections:
        is_followup = bool(
            re.search(r"\[(OUTCOME|INTERIM|FORENSIC|ERRATUM)", hdr, flags=re.IGNORECASE)
        )
        head_prefix = re.split(r"\s+[—–]\s+", hdr, maxsplit=1)[0]
        pr_matches = re.findall(r"PR-(\d+)([a-z]?)", head_prefix)
        if not pr_matches:
            pr_matches = re.findall(r"PR-(\d+)([a-z]?)", hdr)
        if not pr_matches:
            continue

        owned_nums: list[int] = []
        for num_s, _sub_s in pr_matches:
            n = int(num_s)
            if n not in owned_nums:
                owned_nums.append(n)

        section_sub_ids = _expand_heading_sub_ids(head_prefix, owned_nums)
        title = _clean_pr_group_title(hdr)
        for n in owned_nums:
            grp = f"PR-{n}"
            if title and (grp not in group_titles or not is_followup):
                group_titles[grp] = title

        cleaned_lines: list[str] = []
        sec_brace_groups: list[list[str]] = []
        for raw_ln in [hdr, *body_lines]:
            no_resume = re.sub(r"--resume\s+\S+", "", raw_ln)
            no_resume = re.sub(r"resume_from\s*[:=]\s*\S+", "", no_resume)
            exp_ln, line_groups = _expand_shell_braces_with_groups(no_resume)
            cleaned_lines.append(exp_ln)
            sec_brace_groups.extend(line_groups)

            for m_cfg in re.finditer(r"configs/([A-Za-z0-9_.-]+)\.yaml", exp_ln):
                log_discovered_names.add(m_cfg.group(1))
            for m_ck in re.finditer(
                r"checkpoints(?:_llm)?/([A-Za-z0-9_.-]+)", exp_ln
            ):
                if not m_ck.group(1).endswith(".pt"):
                    log_discovered_names.add(m_ck.group(1))
            for m_llm in re.finditer(r"\b((?:sft_)?llm_[A-Za-z0-9_]+)\b", exp_ln):
                log_discovered_names.add(m_llm.group(1))
            for grp_items in line_groups:
                for it in grp_items:
                    if it and not it.endswith(".pt"):
                        log_discovered_names.add(it)

        parsed_sections.append(
            (
                hdr,
                cleaned_lines,
                sec_brace_groups,
                owned_nums,
                section_sub_ids,
                is_followup,
            )
        )

    if run_names is None:
        candidate_names.update(log_discovered_names)
    lookup_names = candidate_names | log_discovered_names

    # Primary/pre-reg sections take precedence over later outcome/comparison mentions
    ordered_sections = [s for s in parsed_sections if not s[5]] + [
        s for s in parsed_sections if s[5]
    ]
    sorted_names = sorted(lookup_names, key=len, reverse=True)
    run_meta: dict[str, dict[str, Any]] = {}
    group_has_solid: set[str] = set()
    section_texts_by_group: dict[str, list[str]] = {}

    for (
        _hdr,
        cleaned_lines,
        sec_brace_groups,
        owned_nums,
        section_sub_ids,
        _is_followup,
    ) in ordered_sections:
        owned_set = set(owned_nums)
        full_sec_text = "\n".join(cleaned_lines)
        for n in owned_nums:
            section_texts_by_group.setdefault(f"PR-{n}", []).append(full_sec_text)
        if re.search(r"solidif|_solid\b", full_sec_text, flags=re.IGNORECASE):
            for n in owned_nums:
                group_has_solid.add(f"PR-{n}")

        # Map `Arm A1` / `Arm B2` labels to sub-IDs like `PR-112a` / `PR-112b` within multi-arm sections
        arm_to_sub_id: dict[str, str] = {}
        sub_id_set = set(section_sub_ids)
        if len(owned_nums) == 1 and len(section_sub_ids) > 1:
            for cln in cleaned_lines:
                line_sub_ids = [
                    f"PR-{int(m.group(1))}{m.group(2)}"
                    for m in re.finditer(r"PR-(\d+)([a-z])", cln)
                    if f"PR-{int(m.group(1))}{m.group(2)}" in sub_id_set
                ]
                unique_line_subs = list(dict.fromkeys(line_sub_ids))
                if len(unique_line_subs) == 1:
                    sid_only = unique_line_subs[0]
                    for m_arm_lbl in re.finditer(r"\bArm\s+([A-Z]\d+)\b", cln):
                        arm_to_sub_id.setdefault(m_arm_lbl.group(1), sid_only)

        # Build positional/letter sub-ID hints for multi-arm brace expansions on a single line
        brace_sub_hint: dict[str, str] = {}
        brace_members: set[str] = set()
        for bgrp in sec_brace_groups:
            brace_members.update(bgrp)
            if len(bgrp) == len(section_sub_ids) and len(bgrp) > 1:
                for item_name, sid in zip(bgrp, section_sub_ids):
                    brace_sub_hint.setdefault(item_name, sid)
            elif len(owned_nums) == 1:
                pnum0 = owned_nums[0]
                for item_name in bgrp:
                    for m_arm in re.finditer(r"_([a-z])_", item_name):
                        cand_sid = f"PR-{pnum0}{m_arm.group(1)}"
                        if cand_sid in sub_id_set:
                            brace_sub_hint.setdefault(item_name, cand_sid)
                            break

        for rname in sorted_names:
            if rname in run_meta:
                continue
            rx_name = rf"(?<![A-Za-z0-9_]){re.escape(rname)}(?![A-Za-z0-9_])"
            if not re.search(rx_name, full_sec_text):
                continue

            matched_pr_id: str | None = None
            rejected_as_external = False

            for cln in cleaned_lines:
                m_run = re.search(rx_name, cln)
                if m_run is None:
                    continue
                line_prs = [
                    (int(m.group(1)), f"PR-{int(m.group(1))}{m.group(2)}", m.start())
                    for m in re.finditer(r"PR-(\d+)([a-z]?)", cln)
                ]
                owned_line_prs = [x for x in line_prs if x[0] in owned_set]
                prec_prs = [
                    x
                    for x in line_prs
                    if x[2] < m_run.start() and (m_run.start() - x[2]) <= 95
                ]

                # If this run came from a multi-item brace expansion on this line, prefer its positional/arm hint
                if rname in brace_members and rname in brace_sub_hint:
                    # Guard against external control references
                    if prec_prs and prec_prs[-1][0] not in owned_set:
                        rejected_as_external = True
                        continue
                    matched_pr_id = brace_sub_hint[rname]
                    break

                if arm_to_sub_id and not owned_line_prs:
                    prec_arms = [
                        m_a.group(1)
                        for m_a in re.finditer(r"\bArm\s+([A-Z]\d+)\b", cln)
                        if m_a.start() < m_run.start() and (m_run.start() - m_a.start()) <= 65
                    ]
                    if prec_arms and prec_arms[-1] in arm_to_sub_id:
                        matched_pr_id = arm_to_sub_id[prec_arms[-1]]
                        break

                if prec_prs:
                    nearest_num, nearest_id, _ = prec_prs[-1]
                    if nearest_num in owned_set:
                        if rname in brace_members and len(owned_line_prs) > 1:
                            matched_pr_id = brace_sub_hint.get(
                                rname, f"PR-{nearest_num}"
                            )
                        else:
                            matched_pr_id = nearest_id
                        break
                    rejected_as_external = True
                    continue

                if owned_line_prs:
                    if rname in brace_members and len(owned_line_prs) > 1:
                        matched_pr_id = brace_sub_hint.get(
                            rname, f"PR-{owned_line_prs[0][0]}"
                        )
                    else:
                        closest = min(
                            owned_line_prs, key=lambda x: abs(x[2] - m_run.start())
                        )
                        matched_pr_id = closest[1]
                    break

            if matched_pr_id is None and rejected_as_external:
                continue

            if matched_pr_id is None:
                if rname in brace_sub_hint:
                    matched_pr_id = brace_sub_hint[rname]
                elif len(section_sub_ids) == 1:
                    matched_pr_id = section_sub_ids[0]
                elif len(owned_nums) == 1:
                    matched_pr_id = f"PR-{owned_nums[0]}"

            if matched_pr_id:
                m_num = re.match(r"PR-(\d+)", matched_pr_id)
                if m_num is not None:
                    pnum = int(m_num.group(1))
                    pgrp = f"PR-{pnum}"
                    run_meta[rname] = {
                        "pr_id": matched_pr_id,
                        "pr_group": pgrp,
                        "pr_num": pnum,
                        "pr_title": group_titles.get(pgrp, ""),
                    }

    # Companion solidification stem pass (e.g. `foo_solid_191k` paired with `foo_190k` in `PR-84`)
    stem_to_meta: dict[str, dict[str, Any]] = {}
    for k, v in list(run_meta.items()):
        m_stem = re.match(r"^(.+)_\d+k$", k)
        if m_stem and not re.search(r"_solid(?:ified)?$", m_stem.group(1)):
            stem_to_meta[m_stem.group(1)] = v

    for rname in sorted_names:
        if rname in run_meta:
            continue
        m_sol = re.match(r"^(.+)_solid(?:ified)?_\d+k$", rname)
        if m_sol and m_sol.group(1) in stem_to_meta:
            base_m = stem_to_meta[m_sol.group(1)]
            if base_m["pr_group"] in group_has_solid:
                run_meta[rname] = dict(base_m)

    # Auto-derived SFT directory pass (`sft_<base_run>_<preset_suffix>` paired with `configs/sft_<preset_suffix>.yaml`)
    base_candidates = sorted(
        (k for k in run_meta if not k.startswith("sft_")),
        key=len,
        reverse=True,
    )
    for rname in sorted_names:
        if rname in run_meta or not rname.startswith("sft_"):
            continue
        rest = rname[len("sft_") :]
        for base_name in base_candidates:
            prefix = f"{base_name}_"
            if not rest.startswith(prefix):
                continue
            preset_suffix = rest[len(prefix) :]
            preset_stem = f"sft_{preset_suffix}"
            sft_meta = run_meta.get(preset_stem)
            if sft_meta is None:
                continue
            sft_grp = str(sft_meta.get("pr_group", ""))
            sec_blob = "\n".join(section_texts_by_group.get(sft_grp, []))
            base_meta = run_meta[base_name]
            base_grp = str(base_meta.get("pr_group", ""))
            base_id = str(base_meta.get("pr_id", ""))
            if (
                re.search(rf"\b{re.escape(base_name)}\b", sec_blob)
                or (base_grp and re.search(rf"\b{re.escape(base_grp)}\b", sec_blob))
                or (base_id and re.search(rf"\b{re.escape(base_id)}\b", sec_blob))
            ):
                run_meta[rname] = dict(sft_meta)
                break

    # Sync latest resolved group_titles across all entries
    for meta_entry in run_meta.values():
        pgrp = str(meta_entry.get("pr_group", ""))
        if pgrp in group_titles and not meta_entry.get("pr_title"):
            meta_entry["pr_title"] = group_titles[pgrp]

    if run_names is not None:
        return {k: v for k, v in run_meta.items() if k in candidate_names}
    return run_meta


def _strip_step_and_solid_stem(name: str) -> str:
    return re.sub(r"_(?:solid(?:ified)?_)?\d+k$", "", name)


def _resolve_run_lineages(runs: list[LLMRunSummary]) -> tuple[str, list[str]]:
    """Resolve split continuation parent lineages & return `(best_flagship_name, best_flagship_lineage)`."""
    if not runs:
        return "", []

    info: dict[str, dict[str, Any]] = {}
    for r in runs:
        tr_steps = sorted(r.train_points.keys())
        ev_steps = sorted(r.evals.keys())
        min_tr = tr_steps[0] if tr_steps else None
        min_ev = ev_steps[0] if ev_steps else None
        if min_tr is not None and min_tr > 1:
            start_s = min_tr - 1
        elif min_tr is None and min_ev is not None and min_ev >= 2000:
            start_s = min_ev
        else:
            start_s = 0
        r.start_step = start_s

        first_ev_step: int | None = None
        first_ev_bpb: float | None = None
        for s in ev_steps:
            if r.evals[s].val_bpb is not None:
                first_ev_step = s
                first_ev_bpb = r.evals[s].val_bpb
                break

        final_ev_bpb: float | None = None
        for s in reversed(ev_steps):
            if r.evals[s].val_bpb is not None:
                final_ev_bpb = r.evals[s].val_bpb
                break

        m = r.config.model if r.config is not None else None
        arch_sig = (
            (
                m.d_model,
                m.n_layers,
                m.n_loops,
                m.ffn_extra_loops,
                m.d_ff,
                m.ffn_type,
                m.tie_embeddings,
            )
            if m is not None
            else None
        )
        first_frob: float | None = None
        if tr_steps and r.train_points[tr_steps[0]].muon_frob is not None:
            first_frob = r.train_points[tr_steps[0]].muon_frob
        elif first_ev_step is not None and r.evals[first_ev_step].muon_frob is not None:
            first_frob = r.evals[first_ev_step].muon_frob

        info[r.name] = {
            "run": r,
            "start_step": start_s,
            "max_step": r.latest_step,
            "first_ev_step": first_ev_step,
            "first_bpb": first_ev_bpb,
            "final_bpb": final_ev_bpb,
            "first_frob": first_frob,
            "arch_sig": arch_sig,
            "scale": r.scale_bracket,
            "stem": _strip_step_and_solid_stem(r.name),
        }

    parents: dict[str, str | None] = {}
    for r in runs:
        ri = info[r.name]
        start_s = int(ri["start_step"])
        if start_s <= 0 or r.is_sft:
            parents[r.name] = None
            continue

        same_scale = [
            ci
            for cname, ci in info.items()
            if cname != r.name
            and not ci["run"].is_sft
            and ci["scale"] == ri["scale"]
            and (
                ri["arch_sig"] is None
                or ci["arch_sig"] is None
                or ci["arch_sig"] == ri["arch_sig"]
            )
            and int(ci["start_step"]) < start_s
        ]

        # 1. Exact step handoff (`cand.max_step >= start_step`)
        exact_cands: list[tuple[Any, ...]] = []
        delayed_eval = (
            ri["first_ev_step"] is not None and int(ri["first_ev_step"]) > start_s
        )
        for ci in same_scale:
            cr: LLMRunSummary = ci["run"]
            if int(ci["max_step"]) < start_s:
                continue
            cand_bpb: float | None = None
            cand_frob: float | None = None
            if start_s in cr.evals and cr.evals[start_s].val_bpb is not None:
                cand_bpb = cr.evals[start_s].val_bpb
                cand_frob = cr.evals[start_s].muon_frob
            elif int(ci["max_step"]) == start_s and ci["final_bpb"] is not None:
                cand_bpb = ci["final_bpb"]
            if cand_frob is None and start_s in cr.train_points:
                cand_frob = cr.train_points[start_s].muon_frob
            if cand_bpb is None or ri["first_bpb"] is None:
                continue

            if (
                cand_frob is not None
                and ri["first_frob"] is not None
                and abs(cand_frob - float(ri["first_frob"])) > 15.0
            ):
                continue

            diff = abs(cand_bpb - float(ri["first_bpb"]))
            bpb_drop = cand_bpb - float(ri["first_bpb"])
            stem_mismatch = 0 if ci["stem"] == ri["stem"] else 1
            common_pfx = len(os.path.commonprefix([cr.name, r.name]))

            if not delayed_eval and diff <= 0.003:
                exact_cands.append(
                    (
                        round(diff, 6),
                        0 if int(ci["max_step"]) == start_s else 1,
                        int(ci["start_step"]),
                        stem_mismatch,
                        -common_pfx,
                        cr.name,
                    )
                )
            elif delayed_eval and (-0.001 <= bpb_drop <= 0.006 or diff <= 0.003):
                exact_cands.append(
                    (
                        stem_mismatch,
                        0 if int(ci["max_step"]) == start_s else 1,
                        round(diff, 6),
                        int(ci["start_step"]),
                        -common_pfx,
                        cr.name,
                    )
                )

        if exact_cands:
            exact_cands.sort()
            parents[r.name] = str(exact_cands[0][-1])
            continue

        # 2. Small bridge fallback (`0 < start_step - cand.max_step <= 10,000`)
        bridge_cands: list[tuple[Any, ...]] = []
        for ci in same_scale:
            step_gap = start_s - int(ci["max_step"])
            if not (0 < step_gap <= 10_000):
                continue
            if ci["final_bpb"] is None or ri["first_bpb"] is None:
                continue
            bpb_drop = float(ci["final_bpb"]) - float(ri["first_bpb"])
            if 0.0 <= bpb_drop <= 0.006:
                common_pfx = len(os.path.commonprefix([ci["run"].name, r.name]))
                bridge_cands.append(
                    (
                        round(bpb_drop, 6),
                        step_gap,
                        int(ci["start_step"]),
                        -common_pfx,
                        ci["run"].name,
                    )
                )
        if bridge_cands:
            bridge_cands.sort()
            parents[r.name] = str(bridge_cands[0][-1])
        else:
            parents[r.name] = None

    for r in runs:
        r.parent_run = parents.get(r.name)
        chain = [r.name]
        seen = {r.name}
        cur = r.parent_run
        while cur and cur not in seen:
            chain.append(cur)
            seen.add(cur)
            cur = parents.get(cur)
        chain.reverse()
        r.lineage_chain = chain

    pretrain_with_bpb = [r for r in runs if not r.is_sft and r.best_val_bpb is not None]
    runs_with_bpb = pretrain_with_bpb or [r for r in runs if r.best_val_bpb is not None]
    if runs_with_bpb:
        best_run = min(
            runs_with_bpb,
            key=lambda x: (float(x.best_val_bpb), -x.latest_step, x.name),
        )
    else:
        pretrain_runs = [r for r in runs if not r.is_sft] or runs
        best_run = max(pretrain_runs, key=lambda x: (x.latest_step, x.name))
    return best_run.name, list(best_run.lineage_chain)


def build_llm_comparison_bundle(
    run_dirs: Sequence[str | Path] | None = None,
    *,
    root: str | Path = "checkpoints_llm",
    research_log_path: str | Path | None = None,
    backfill_core: bool = False,
    backfill_archived_steps: bool = False,
    device: str = "cpu",
    core_max_per_task: int = 250,
    archive_dir: str | Path | None = None,
    eval_bundle_dir: str | Path | None = None,
    include_sft_backfill: bool = False,
    progress_log: Callable[[str], None] | None = None,
) -> LLMComparisonBundle:
    """Parse `config.yaml`, `metrics.jsonl`, and `core_backfill_cache.json` across LLM runs."""
    resolved_dirs = (
        [Path(p) for p in run_dirs] if run_dirs else discover_llm_run_dirs(root=root)
    )

    known_specs_by_id: dict[str, LLMCanarySpec] = {}
    known_specs_by_prompt: dict[str, LLMCanarySpec] = {}
    canonical_specs: list[LLMCanarySpec] = []

    for item in default_llm_canaries():
        spec = canary_spec_from_dict(item)
        known_specs_by_id[spec.id] = spec
        known_specs_by_prompt[spec.prompt] = spec
        canonical_specs.append(spec)

    runs = [
        _parse_single_llm_run(
            rdir,
            known_specs_by_id,
            known_specs_by_prompt,
            canonical_specs,
        )
        for rdir in resolved_dirs
    ]

    if backfill_core:
        backfill_llm_core_for_runs(
            runs,
            backfill_archived_steps=backfill_archived_steps,
            device=device,
            core_max_per_task=core_max_per_task,
            archive_dir=archive_dir,
            eval_bundle_dir=eval_bundle_dir,
            include_sft=include_sft_backfill,
            progress_log=progress_log,
        )

    best_flagship_name, best_flagship_lineage = _resolve_run_lineages(runs)

    ckpt_base_dir = (
        resolved_dirs[0].parent
        if (run_dirs and resolved_dirs)
        else Path(root)
    )
    pr_map = _discover_pr_metadata_from_research_log(
        research_log_path,
        run_names=[r.name for r in runs],
        checkpoints_dir=ckpt_base_dir,
    )
    run_by_name = {r.name: r for r in runs}
    for r in runs:
        meta = pr_map.get(r.name)
        if meta is not None:
            r.pr_id = str(meta.get("pr_id", ""))
            r.pr_group = str(meta.get("pr_group", "Unregistered") or "Unregistered")
            r.pr_num = int(meta.get("pr_num", 0) or 0)
            r.pr_title = str(meta.get("pr_title", ""))
        else:
            if r.is_sft:
                r.pr_id = "SFT"
                r.pr_group = "SFT"
                r.pr_num = 0
                r.pr_title = "Supervised Chat & Tool-Use Fine-Tuning (SFT & ChatCORE)"
            else:
                r.pr_id = ""
                r.pr_group = "Unregistered"
                r.pr_num = 0
                r.pr_title = ""

    # Inherit PR continuation metadata from nearest registered parent when unregistered & resumed
    for r in runs:
        if r.pr_group == "Unregistered" and len(r.lineage_chain) > 1:
            for anc_name in reversed(r.lineage_chain[:-1]):
                anc = run_by_name.get(anc_name)
                if anc is not None and anc.pr_group != "Unregistered":
                    r.pr_group = anc.pr_group
                    r.pr_num = anc.pr_num
                    r.pr_title = anc.pr_title
                    r.pr_id = anc.pr_id
                    break

    _assign_default_visibility(runs)

    all_eval_steps_set: set[int] = set()
    core_tasks_set: set[str] = set()
    bundle_dirs: list[str] = []
    if eval_bundle_dir is not None:
        bundle_dirs.append(str(eval_bundle_dir))
    for run in runs:
        all_eval_steps_set.update(run.evals.keys())
        for ev in run.evals.values():
            core_tasks_set.update(ev.core_centered.keys())
            core_tasks_set.update(ev.core_v2_centered.keys())
        if run.config is not None and run.config.data.eval_bundle_dir:
            bundle_dirs.append(run.config.data.eval_bundle_dir)

    gpt2_refs = load_gpt2_core_references(bundle_dirs)
    now_str = dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    return LLMComparisonBundle(
        generated_at=now_str,
        prompts=canonical_specs,
        runs=runs,
        all_eval_steps=sorted(all_eval_steps_set),
        core_tasks=sorted(core_tasks_set),
        gpt2_refs=gpt2_refs,
        best_flagship_name=best_flagship_name,
        best_flagship_lineage=best_flagship_lineage,
    )


def _md_esc(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ↵ ").strip()


def _md_run_tag(r: LLMRunSummary) -> str:
    tag = r.pr_id or (r.pr_group if r.pr_group and r.pr_group != "Unregistered" else "")
    return f"`{tag}` **`{r.name}`**" if tag else f"**`{r.name}`**"


def _md_run_hdr(r: LLMRunSummary) -> str:
    tag = r.pr_id or (r.pr_group if r.pr_group and r.pr_group != "Unregistered" else "")
    return f"`{tag}` `{r.name}`" if tag else f"`{r.name}`"


def _latest_or_best_core_map(
    run: LLMRunSummary,
) -> tuple[
    int | None,
    float | None,
    dict[str, float],
    float | None,
    dict[str, float],
]:
    """Return `(step, core_v2_metric, core_v2_centered, core_nc_metric, core_nc_centered)`."""
    if run.best_core_v2_step is not None and run.best_core_v2_step in run.evals:
        ev = run.evals[run.best_core_v2_step]
        nc_val = (
            ev.core_nc_metric
            if ev.core_nc_metric is not None
            else (None if ev.is_chatcore else ev.core_metric)
        )
        return (
            ev.step,
            ev.core_v2_metric,
            ev.core_v2_centered,
            nc_val,
            ev.core_centered if not ev.is_chatcore else {},
        )
    if run.best_core_step is not None and run.best_core_step in run.evals:
        ev = run.evals[run.best_core_step]
        if ev.core_centered or ev.core_v2_centered:
            nc_val = (
                ev.core_nc_metric
                if ev.core_nc_metric is not None
                else ev.core_metric
            )
            return (
                ev.step,
                ev.core_v2_metric,
                ev.core_v2_centered,
                nc_val,
                ev.core_centered,
            )
    for step in sorted(run.evals.keys(), reverse=True):
        ev = run.evals[step]
        if ev.core_centered or ev.core_v2_centered:
            nc_val = (
                ev.core_nc_metric
                if ev.core_nc_metric is not None
                else ev.core_metric
            )
            return (
                step,
                ev.core_v2_metric,
                ev.core_v2_centered,
                nc_val,
                ev.core_centered,
            )
    return None, None, {}, None, {}


def _compute_clean19_shared_mean(task_map: Mapping[str, float]) -> float | None:
    vals = [
        float(v)
        for k, v in task_map.items()
        if k not in CORE_V2_SEMANTIC_ABCD_TASKS and _opt_float(v) is not None
    ]
    return (sum(vals) / len(vals)) if vals else None


def render_llm_markdown_report(bundle: LLMComparisonBundle) -> str:
    """Render a clean GitHub-Flavored Markdown comparison report for `polyglot-llm` runs."""
    lines: list[str] = [
        "# Polyglot-LLM — Pretraining, DCLM `COREv2` / `COREnc` & Canary Completion Report",
        "",
        f"*Generated: `{bundle.generated_at}` — refresh anytime via `polyglot-llm report`*",
        "",
    ]

    if not bundle.runs:
        lines.append("> No `polyglot-llm` runs found.")
        return "\n".join(lines) + "\n"

    # 1. Leaderboard
    lines.extend(
        [
            "## 1. Run Leaderboard",
            "",
            "| Run | Progress | Tokens | Best `val_bpb` | Best `val_loss` | Best `COREv2` | Best `COREnc` | Best Canary % | Speed (`MFU`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in bundle.runs:
        pct = 100.0 * r.latest_step / max(1, r.max_steps)
        tok_m = f"`{r.latest_tokens / 1e6:,.1f}M`" if r.latest_tokens > 0 else "—"
        bpb_str = (
            f"**{r.best_val_bpb:.4f}** (`@{r.best_val_bpb_step:,}`)"
            if r.best_val_bpb is not None and r.best_val_bpb_step is not None
            else "—"
        )
        loss_str = (
            f"**{r.best_val_loss:.4f}** (`@{r.best_val_loss_step:,}`)"
            if r.best_val_loss is not None and r.best_val_loss_step is not None
            else "—"
        )
        if r.best_core_v2_metric is not None and r.best_core_v2_step is not None:
            core_v2_str = f"**{r.best_core_v2_metric:.4f}** (`@{r.best_core_v2_step:,}`)"
        elif r.best_core_nc_metric is not None and not r.is_sft:
            core_v2_str = f"— *(`COREnc`: {r.best_core_nc_metric:.4f})*"
        else:
            core_v2_str = "—"

        if r.best_core_nc_metric is not None and r.best_core_nc_step is not None:
            core_nc_str = f"**{r.best_core_nc_metric:.4f}** (`@{r.best_core_nc_step:,}`)"
        elif r.best_core_metric is not None and r.best_core_step is not None:
            lbl = " `ChatCORE`" if r.is_sft else ""
            core_nc_str = f"**{r.best_core_metric:.4f}**{lbl} (`@{r.best_core_step:,}`)"
        else:
            core_nc_str = "—"

        can_str = (
            f"**{r.best_canary_pct:.1f}%** (`@{r.best_canary_step:,}`)"
            if r.best_canary_pct is not None and r.best_canary_step is not None
            else "—"
        )
        spd_str = (
            f"{r.mean_tok_per_sec:,.0f} tok/s ({r.mean_mfu_pct:.1f}%)"
            if r.mean_tok_per_sec > 0
            else "—"
        )
        lines.append(
            f"| {_md_run_tag(r)} | `{r.latest_step:,}/{r.max_steps:,}` ({pct:.0f}%) | "
            f"{tok_m} | {bpb_str} | {loss_str} | {core_v2_str} | {core_nc_str} | {can_str} | {spd_str} |"
        )
    lines.append("")

    # 2. Run Configuration & Feature Badges
    lines.extend(
        [
            "## 2. Architecture, Optimizer Physics & Feature Badges",
            "",
            "| Run | Architecture | Optimizer & Schedule | Active Feature Badges |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for r in bundle.runs:
        badges = " ".join(f"`{t['label']}`" for t in r.feature_tags) or "—"
        lines.append(
            f"| {_md_run_tag(r)} | `{_md_esc(r.arch_desc)}` | `{_md_esc(r.optimizer_desc)}` | {badges} |"
        )
    lines.append("")

    # 3. DCLM 22-Task CORE Breakdown Table (`COREv2` + `COREnc`)
    if bundle.core_tasks:
        any_v2 = any(r.best_core_v2_metric is not None for r in bundle.runs)
        active_task_mode_lbl = "`COREv2` Semantic" if any_v2 else "`COREnc` (`nanochat` Upstream)"
        lines.extend(
            [
                f"## 3. DCLM 22-Task `COREv2` & `COREnc` Centered Accuracy Breakdown ({active_task_mode_lbl} Task Rows)",
                "",
                (
                    "- **`COREv2` (Corrected 22-Task Semantic, `25.0%` true 4-choice baseline on "
                    "`commonsense_qa`, `bigbench_language_identification`, `agi_eval_lsat_ar`)** — "
                    f"OpenAI GPT-2 124M: `{GPT2_124M_CORE_V2_REF:.4f}` · "
                    f"Medium 355M: `{GPT2_MEDIUM_CORE_V2_REF:.4f}` · "
                    f"Large 774M: `{GPT2_LARGE_CORE_V2_REF:.4f}` · "
                    f"XL 1.5B: `{GPT2_XL_CORE_V2_REF:.4f}`"
                ),
                (
                    "- **`COREnc` (Upstream `nanochat` Parity, unmodified `0%` letter baseline)** — "
                    f"OpenAI GPT-2 124M: `{GPT2_124M_CORE_REF:.4f}` · "
                    f"Medium 355M: `{GPT2_MEDIUM_CORE_REF:.4f}` · "
                    f"Large 774M: `{GPT2_LARGE_CORE_REF:.4f}` · "
                    f"XL 1.5B: `{GPT2_XL_CORE_REF:.4f}`"
                ),
                "",
            ]
        )
        run_maps = [(r, *_latest_or_best_core_map(r)) for r in bundle.runs]
        hdr_cols = [
            f"{_md_run_hdr(r)} (`@{st:,}`)" if st is not None else _md_run_hdr(r)
            for r, st, _, _, _, _ in run_maps
        ]
        lines.append("| Task | " + " | ".join(hdr_cols) + " |")
        lines.append("| :--- | " + " | ".join(":---:" for _ in hdr_cols) + " |")

        v2_cells: list[str] = []
        nc_cells: list[str] = []
        c19_cells: list[str] = []
        for r, _st, v2_m, v2_map, nc_m, nc_map in run_maps:
            if v2_m is not None:
                v2_cells.append(f"**{v2_m:.4f}**")
            elif nc_m is not None and not r.is_sft:
                v2_cells.append(f"— *(`COREnc`: {nc_m:.4f})*")
            else:
                v2_cells.append("—")

            nc_cells.append(f"**{nc_m:.4f}**" if nc_m is not None else "—")
            src_19 = v2_map if v2_map else (nc_map if not r.is_sft else {})
            c19 = _compute_clean19_shared_mean(src_19) if src_19 else None
            c19_cells.append(f"{c19:.4f}" if c19 is not None else "—")

        lines.append("| **`COREv2` Mean (22-Task Semantic)** | " + " | ".join(v2_cells) + " |")
        lines.append("| **`COREnc` Mean (`nanochat` Upstream)** | " + " | ".join(nc_cells) + " |")
        lines.append("| **Clean 19-Task Shared Mean (ex-ABCD)** | " + " | ".join(c19_cells) + " |")

        for task_name in bundle.core_tasks:
            # Never mix unbackfilled `COREnc` values into `COREv2` task rows when `any_v2` is active
            vals = [
                (v2_map.get(task_name) if v2_m is not None else None)
                if any_v2
                else nc_map.get(task_name)
                for _r, _st, v2_m, v2_map, _nc_m, nc_map in run_maps
            ]
            finite_vals = [v for v in vals if v is not None]
            best_v = max(finite_vals) if finite_vals else None
            cells: list[str] = []
            for v in vals:
                if v is None:
                    cells.append("—")
                elif best_v is not None and len(finite_vals) > 1 and abs(v - best_v) < 1e-9:
                    cells.append(f"**{v:.4f}**")
                else:
                    cells.append(f"{v:.4f}")
            v2_tag = " *(v2 25%)*" if (any_v2 and task_name in CORE_V2_SEMANTIC_ABCD_TASKS) else ""
            lines.append(f"| `{_md_esc(task_name)}`{v2_tag} | " + " | ".join(cells) + " |")
        lines.append("")

    # 4. Validation Trajectory
    if bundle.all_eval_steps:
        lines.extend(
            [
                "## 4. Validation Trajectory (`val_bpb` / `val_loss`)",
                "",
            ]
        )
        r_hdrs = [f"`{r.name}` (`bpb` / `NLL`)" for r in bundle.runs]
        lines.append("| Step | " + " | ".join(r_hdrs) + " |")
        lines.append("| ---: | " + " | ".join(":---:" for _ in r_hdrs) + " |")
        for step in bundle.all_eval_steps:
            cells = []
            for r in bundle.runs:
                ev = r.evals.get(step)
                if ev is None or (ev.val_bpb is None and ev.val_loss is None):
                    cells.append("—")
                else:
                    bpb_s = f"{ev.val_bpb:.4f}" if ev.val_bpb is not None else "—"
                    nll_s = f"{ev.val_loss:.4f}" if ev.val_loss is not None else "—"
                    cells.append(f"`{bpb_s}` / `{nll_s}`")
            lines.append(f"| `{step:,}` | " + " | ".join(cells) + " |")
        lines.append("")

    # 5. Latest Canary Completions Side-by-Side
    lines.extend(
        [
            "## 5. Latest Raw Base-Model Canary Completions",
            "",
        ]
    )
    latest_comp_steps: list[tuple[LLMRunSummary, int | None]] = []
    for r in bundle.runs:
        c_step = next(
            (s for s in sorted(r.evals.keys(), reverse=True) if r.evals[s].completions),
            None,
        )
        latest_comp_steps.append((r, c_step))

    c_hdrs = [
        f"`{r.name}` (`@{s:,}`)" if s is not None else f"`{r.name}`"
        for r, s in latest_comp_steps
    ]
    lines.append("| ID (`Category`) | Prompt | Expected | " + " | ".join(c_hdrs) + " |")
    lines.append("| :--- | :--- | :--- | " + " | ".join(":---" for _ in c_hdrs) + " |")

    for p in bundle.prompts:
        exp_str = ", ".join(f"`{_md_esc(e)}`" for e in p.expected) if p.expected else "—"
        row_cells = []
        for r, s in latest_comp_steps:
            if s is None or p.id not in r.evals[s].completions:
                row_cells.append("*—*")
            else:
                comp = r.evals[s].completions[p.id]
                hit = r.evals[s].completion_hits.get(p.id, False)
                mark = "✓" if hit else "✗"
                row_cells.append(f"`{mark}` {_md_esc(comp)}")
        lines.append(
            f"| **`{p.id}`** (`{p.category}`) | `{_md_esc(p.prompt)}` | {exp_str} | "
            + " | ".join(row_cells)
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


def _bundle_to_json_dict(bundle: LLMComparisonBundle) -> dict[str, Any]:
    """Serialize `LLMComparisonBundle` into a compact JSON dictionary for the HTML UI."""
    prompts_json = [
        {
            "id": p.id,
            "category": p.category,
            "prompt": p.prompt,
            "expected": p.expected,
            "scope": p.scope,
            "caseSensitive": p.case_sensitive,
        }
        for p in bundle.prompts
    ]

    runs_json: list[dict[str, Any]] = []
    for r in bundle.runs:
        train_list = [
            {
                "step": pt.step,
                "tokens": pt.tokens_seen,
                "flops": pt.flops_so_far,
                "loss": pt.loss,
                "lrMuon": pt.lr_muon,
                "lrAdamw": pt.lr_adamw,
                "muonFrob": pt.muon_frob,
                "adamwFrob": pt.adamw_frob,
                "carnotC": pt.carnot_c,
                "tokPerSec": pt.tok_per_sec,
                "mfuPct": pt.mfu_pct,
            }
            for pt in r.train_points.values()
        ]
        any_flagged_core = any(
            ev.has_core_eval or ev.has_core_v2_eval for ev in r.evals.values()
        )
        evals_dict: dict[str, Any] = {}
        core_snapshots: list[dict[str, Any]] = []
        prev_fallback_sig: tuple[float, tuple[tuple[str, float], ...]] | None = None
        for step, ev in r.evals.items():
            is_true_core = bool(ev.has_core_eval and ev.core_centered)
            is_true_core_v2 = bool(
                ev.has_core_v2_eval and (ev.core_v2_centered or ev.core_v2_metric is not None)
            )
            if not any_flagged_core and ev.core_metric is not None and ev.core_centered:
                sig = (round(float(ev.core_metric), 6), tuple(sorted(ev.core_centered.items())))
                if sig != prev_fallback_sig:
                    is_true_core = True
                    prev_fallback_sig = sig
            nc_val = (
                ev.core_nc_metric
                if ev.core_nc_metric is not None
                else (None if ev.is_chatcore else ev.core_metric)
            )
            evals_dict[str(step)] = {
                "step": ev.step,
                "epoch": ev.epoch,
                "tokens": ev.tokens_seen,
                "flops": ev.flops_so_far,
                "valLoss": ev.val_loss,
                "valBpb": ev.val_bpb,
                "valPpl": ev.val_ppl,
                "carnotMonLoss": ev.carnot_mon_loss,
                "carnotMonBpb": ev.carnot_mon_bpb,
                "carnotLiveLoss": ev.carnot_live_mon_loss,
                "thermalGap": ev.carnot_thermal_gap,
                "carnotC": ev.carnot_c,
                "lrMuon": ev.lr_muon,
                "muonFrob": ev.muon_frob,
                "adamwFrob": ev.adamw_frob,
                "coreMetric": ev.core_metric,
                "coreNcMetric": nc_val,
                "coreCentered": ev.core_centered if is_true_core else {},
                "hasCore": is_true_core,
                "coreV2Metric": ev.core_v2_metric if is_true_core_v2 else None,
                "coreV2Centered": ev.core_v2_centered if is_true_core_v2 else {},
                "hasCoreV2": is_true_core_v2,
                "isChatCore": ev.is_chatcore,
                "canaryPct": ev.canary_mastery_pct,
                "canaryCatScores": ev.canary_category_scores,
                "completions": ev.completions,
                "hits": ev.completion_hits,
                "loopGains": ev.loop_gains,
            }
            if is_true_core or is_true_core_v2:
                core_snapshots.append(
                    {
                        "step": ev.step,
                        "tokens": ev.tokens_seen,
                        "flops": ev.flops_so_far,
                        "valBpb": ev.val_bpb,
                        "valLoss": ev.val_loss,
                        "coreMetric": ev.core_metric,
                        "coreNcMetric": nc_val,
                        "coreV2Metric": ev.core_v2_metric if is_true_core_v2 else None,
                        "hasCoreV2": is_true_core_v2,
                    }
                )
        runs_json.append(
            {
                "name": r.name,
                "runDir": str(r.run_dir),
                "archDesc": r.arch_desc,
                "optimizerDesc": r.optimizer_desc,
                "maxSteps": r.max_steps,
                "latestStep": r.latest_step,
                "latestTokens": r.latest_tokens,
                "latestFlops": r.latest_flops,
                "tokensPerStep": r.tokens_per_step,
                "meanTokPerSec": r.mean_tok_per_sec,
                "meanMfuPct": r.mean_mfu_pct,
                "bestValBpb": r.best_val_bpb,
                "bestValBpbStep": r.best_val_bpb_step,
                "bestValLoss": r.best_val_loss,
                "bestValLossStep": r.best_val_loss_step,
                "bestCoreMetric": r.best_core_metric,
                "bestCoreStep": r.best_core_step,
                "bestCoreNcMetric": r.best_core_nc_metric,
                "bestCoreNcStep": r.best_core_nc_step,
                "bestCoreV2Metric": r.best_core_v2_metric,
                "bestCoreV2Step": r.best_core_v2_step,
                "bestCanaryPct": r.best_canary_pct,
                "bestCanaryStep": r.best_canary_step,
                "isActive": r.is_active,
                "estParams": r.est_params,
                "scaleBracket": r.scale_bracket,
                "hasCarnot": r.has_carnot,
                "isUnified": r.is_unified,
                "isWsdBaseline": r.is_wsd_baseline,
                "isSft": r.is_sft,
                "defaultVisible": r.default_visible,
                "prId": r.pr_id,
                "prGroup": r.pr_group,
                "prNum": r.pr_num,
                "prTitle": r.pr_title,
                "startStep": r.start_step,
                "parentRun": r.parent_run,
                "lineageChain": r.lineage_chain,
                "featureTags": r.feature_tags,
                "coreSnapshots": core_snapshots,
                "trainPoints": train_list,
                "evals": evals_dict,
            }
        )

    gpt2_refs = bundle.gpt2_refs or load_gpt2_core_references()
    return {
        "generatedAt": bundle.generated_at,
        "gpt2CoreRef": GPT2_124M_CORE_REF,
        "gpt2MediumCoreRef": GPT2_MEDIUM_CORE_REF,
        "gpt2LargeCoreRef": GPT2_LARGE_CORE_REF,
        "gpt2XlCoreRef": GPT2_XL_CORE_REF,
        "gpt2CoreV2Ref": GPT2_124M_CORE_V2_REF,
        "gpt2MediumCoreV2Ref": GPT2_MEDIUM_CORE_V2_REF,
        "gpt2LargeCoreV2Ref": GPT2_LARGE_CORE_V2_REF,
        "gpt2XlCoreV2Ref": GPT2_XL_CORE_V2_REF,
        "gpt2CoreRefs": gpt2_refs,
        "bestFlagshipName": bundle.best_flagship_name,
        "bestFlagshipLineage": bundle.best_flagship_lineage,
        "prompts": prompts_json,
        "runs": runs_json,
        "allEvalSteps": bundle.all_eval_steps,
        "coreTasks": bundle.core_tasks,
    }


_LLM_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Polyglot-LLM — Pretraining, CORE &amp; Canary Dashboard</title>
  <style>
    :root {
      --bg: #0b0f17;
      --surface: #121826;
      --surface-2: #1a2234;
      --surface-3: #202a40;
      --border: #263147;
      --text: #e6edf7;
      --muted: #93a3bd;
      --accent: #38bdf8;
      --run-0: #38bdf8;
      --run-1: #10b981;
      --run-2: #a855f7;
      --run-3: #f43f5e;
      --run-4: #f97316;
      --run-5: #22d3ee;
      --run-6: #84cc16;
      --run-7: #ec4899;
      --run-8: #3b82f6;
      --run-9: #2dd4bf;
      --run-10: #818cf8;
      --run-11: #fb7185;
      --run-12: #c084fc;
      --run-13: #4ade80;
      --run-14: #f59e0b;
      --run-15: #e879f9;
      --run-16: #06b6d4;
      --run-17: #e2e8f0;
      --run-18: #fb923c;
      --run-19: #a3e635;
      --run-star: #facc15;
      --star-bg: rgba(250, 204, 21, 0.11);
      --star-border: rgba(250, 204, 21, 0.42);
      --good-bg: rgba(16, 185, 129, 0.16);
      --good-fg: #34d399;
      --warn-bg: rgba(245, 158, 11, 0.18);
      --warn-fg: #fbbf24;
      --bad-bg: rgba(244, 63, 94, 0.15);
      --bad-fg: #fb7185;
      --info-bg: rgba(56, 189, 248, 0.16);
      --info-fg: #7dd3fc;
      --violet-bg: rgba(168, 85, 247, 0.16);
      --violet-fg: #d8b4fe;
      --ref-bg: rgba(99, 102, 241, 0.08);
      --ref-hdr: rgba(99, 102, 241, 0.15);
      --code-bg: #0f1522;
    }
    html.light {
      --bg: #f6f8fc;
      --surface: #ffffff;
      --surface-2: #eef2f9;
      --surface-3: #e4ebf6;
      --border: #d7e0ee;
      --text: #0f172a;
      --muted: #52627a;
      --accent: #0284c7;
      --run-0: #0284c7;
      --run-1: #059669;
      --run-2: #7c3aed;
      --run-3: #e11d48;
      --run-4: #ea580c;
      --run-5: #0891b2;
      --run-6: #65a30d;
      --run-7: #db2777;
      --run-8: #2563eb;
      --run-9: #0d9488;
      --run-10: #4f46e5;
      --run-11: #be123c;
      --run-12: #9333ea;
      --run-13: #16a34a;
      --run-14: #d97706;
      --run-15: #c026d3;
      --run-16: #0e7490;
      --run-17: #334155;
      --run-18: #c2410c;
      --run-19: #4d7c0f;
      --run-star: #ca8a04;
      --star-bg: rgba(202, 138, 4, 0.09);
      --star-border: rgba(202, 138, 4, 0.45);
      --good-bg: rgba(5, 150, 105, 0.12);
      --good-fg: #047857;
      --warn-bg: rgba(217, 119, 6, 0.14);
      --warn-fg: #b45309;
      --bad-bg: rgba(225, 29, 72, 0.11);
      --bad-fg: #be123c;
      --info-bg: rgba(2, 132, 199, 0.12);
      --info-fg: #0369a1;
      --violet-bg: rgba(124, 58, 237, 0.12);
      --violet-fg: #6d28d9;
      --ref-bg: rgba(79, 70, 229, 0.05);
      --ref-hdr: rgba(79, 70, 229, 0.11);
      --code-bg: #f1f5f9;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
      font-size: 13.5px;
      line-height: 1.5;
    }
    .wrap { max-width: 1480px; margin: 0 auto; padding: 18px 22px 54px; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start;
      gap: 12px; padding-bottom: 13px; border-bottom: 1px solid var(--border); margin-bottom: 14px;
    }
    h1 { font-size: 20px; font-weight: 700; margin: 0 0 3px 0; letter-spacing: -0.01em; }
    h2 { font-size: 14.5px; font-weight: 650; margin: 0; }
    .sub { color: var(--muted); font-size: 12px; }
    code, .mono {
      font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
    }
    .cmd-pill {
      background: var(--code-bg); border: 1px solid var(--border);
      padding: 2px 7px; border-radius: 6px; color: var(--accent);
    }
    button, select, input[type="search"] {
      background: var(--surface); color: var(--text); border: 1px solid var(--border);
      border-radius: 7px; padding: 5px 10px; font-size: 12px;
    }
    input[type="search"] { background: var(--code-bg); min-width: 220px; }
    button { cursor: pointer; transition: background 0.12s, border-color 0.12s, opacity 0.12s; }
    button:hover:not(:disabled) { background: var(--surface-2); }
    button:disabled { opacity: 0.45; cursor: default; }
    button.active {
      background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600;
    }
    .mini-btn { padding: 3px 8px; font-size: 11px; border-radius: 6px; }
    .toolbar {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 9px 12px; background: var(--surface); border: 1px solid var(--border);
      border-radius: 11px; padding: 10px 14px; margin-bottom: 12px;
    }
    .btn-group { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
    .seg-group {
      display: inline-flex; align-items: center; gap: 2px;
      background: var(--bg); border: 1px solid var(--border);
      border-radius: 8px; padding: 2px;
    }
    .seg-group .mini-btn { border-color: transparent; background: transparent; }
    .seg-group .mini-btn:hover:not(:disabled):not(.active) { background: var(--surface-2); }
    .seg-group .mini-btn.active {
      background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600;
    }
    .core-mode-toggle {
      display: inline-flex; align-items: center; gap: 4px;
      border-radius: 999px; padding: 2px 7px; font-size: 11px;
      background: var(--surface-2); border: 1px solid var(--border);
    }
    .core-mode-toggle:hover:not(:disabled) { border-color: var(--accent); }
    .core-mode-toggle .core-opt {
      padding: 1px 6px; border-radius: 999px; font-weight: 560; color: var(--muted);
      transition: background 0.12s, color 0.12s;
    }
    .core-mode-toggle .core-opt.active {
      background: var(--accent); color: #fff; font-weight: 700;
    }
    .module-nav {
      display: flex; flex-wrap: wrap; gap: 6px; align-items: center;
      background: var(--surface); border: 1px solid var(--border); border-radius: 11px;
      padding: 8px 10px; margin-bottom: 14px;
      position: sticky; top: 8px; z-index: 30;
      box-shadow: 0 4px 18px rgba(0, 0, 0, 0.22);
    }
    .module-nav button {
      font-size: 12.5px; font-weight: 600; padding: 6px 12px; border-radius: 8px;
    }
    .run-pill {
      display: inline-flex; align-items: center; gap: 6px; border-radius: 999px;
      padding: 4px 10px; font-size: 12px; font-weight: 560;
      border: 1.5px solid var(--border); background: var(--surface-2);
    }
    .run-pill.off {
      opacity: 0.44; background: transparent; border-style: dashed; color: var(--muted);
    }
    .run-pill:hover { opacity: 1; }
    .run-dot { display: inline-block; width: 9px; height: 9px; border-radius: 999px; flex-shrink: 0; }
    .scale-tag {
      font-size: 10px; font-weight: 650; padding: 0 5px; border-radius: 4px;
      background: var(--code-bg); color: var(--muted); border: 1px solid var(--border);
    }
    .preset-gold {
      border-color: var(--star-border);
      background: var(--star-bg);
      color: var(--run-star);
      font-weight: 650;
    }
    .preset-gold:hover:not(:disabled):not(.active) {
      background: rgba(250, 204, 21, 0.20);
    }
    .pr-badge {
      display: inline-flex; align-items: center;
      font-size: 10.5px; font-weight: 700; padding: 0.5px 5.5px; border-radius: 4px;
      background: var(--info-bg); color: var(--info-fg);
      border: 1px solid rgba(56, 189, 248, 0.28);
      white-space: nowrap; flex-shrink: 0;
    }
    .lineage-tag {
      display: inline-flex; align-items: center;
      font-size: 11px; color: var(--accent); cursor: help; flex-shrink: 0;
    }
    .selector-drawer {
      display: flex; flex-direction: column; gap: 7px;
      padding-top: 7px; border-top: 1px solid var(--border);
    }
    .selector-subheader {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 6px 10px;
    }
    .selector-search-wrap {
      position: relative; display: inline-flex; align-items: center; flex: 1;
      min-width: 240px; max-width: 420px;
    }
    .selector-search-wrap input[type="search"] {
      width: 100%; min-width: 0; padding: 4px 26px 4px 9px; font-size: 12px;
    }
    .selector-clear-btn {
      position: absolute; right: 4px; padding: 1px 6px; font-size: 12px; line-height: 1.2;
      border: none; background: transparent; color: var(--muted); border-radius: 4px;
    }
    .selector-clear-btn:hover { color: var(--text); background: var(--surface-2); }
    .selector-count-pill {
      font-size: 11.5px; font-weight: 600; padding: 2px 8px; border-radius: 6px;
      background: var(--code-bg); border: 1px solid var(--border); color: var(--muted);
    }
    .pr-groups-scroll {
      display: flex; flex-direction: column; gap: 5px;
      max-height: 335px; overflow-y: auto; padding-right: 2px;
    }
    .pr-group-card {
      border: 1px solid var(--border); border-radius: 8px;
      background: var(--surface-2); overflow: hidden; flex-shrink: 0;
    }
    .pr-group-card.has-selected { border-color: rgba(56, 189, 248, 0.38); }
    .pr-group-card.has-live { border-color: rgba(52, 211, 153, 0.45); }
    .pr-group-head {
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      padding: 4px 9px; background: rgba(0, 0, 0, 0.12); font-size: 12px; user-select: none;
    }
    html.light .pr-group-head { background: rgba(15, 23, 42, 0.035); }
    .pr-group-head-left {
      display: flex; align-items: center; gap: 6px; flex: 1; min-width: 0;
    }
    .grp-fold-btn {
      padding: 1px 5px; border: none; background: transparent; color: var(--muted);
      font-size: 11px; border-radius: 4px; flex-shrink: 0;
    }
    .grp-check-btn {
      display: inline-flex; align-items: center; gap: 5px; padding: 1px 6px;
      border-radius: 5px; border: 1px solid transparent; background: transparent;
      font-weight: 700; font-size: 12px; flex-shrink: 0;
    }
    .grp-check-btn:hover { background: var(--surface-3); border-color: var(--border); }
    .grp-cbx { font-size: 12.5px; color: var(--muted); line-height: 1; }
    .grp-cbx.checked, .grp-cbx.partial { color: var(--accent); }
    .grp-title {
      color: var(--muted); font-size: 11.8px; white-space: nowrap;
      overflow: hidden; text-overflow: ellipsis; min-width: 0; flex: 1; cursor: pointer;
    }
    .grp-title:hover { color: var(--text); }
    .grp-cnt-pill {
      font-size: 10.8px; font-weight: 650; padding: 0.5px 6px; border-radius: 999px;
      background: var(--code-bg); border: 1px solid var(--border); color: var(--muted);
    }
    .grp-cnt-pill.on {
      background: var(--info-bg); color: var(--info-fg); border-color: rgba(56, 189, 248, 0.32);
    }
    .grp-only-btn {
      padding: 1px 6px; font-size: 10.5px; border-radius: 5px; color: var(--muted);
    }
    .grp-only-btn:hover { color: var(--text); border-color: var(--accent); }
    .pr-group-runs {
      display: flex; flex-wrap: wrap; gap: 5px; padding: 6px 9px;
      border-top: 1px solid var(--border); background: var(--surface);
    }
    .run-chip {
      display: inline-flex; align-items: center; gap: 5px; border-radius: 7px;
      padding: 2.5px 7px; font-size: 11.8px; font-weight: 550;
      border: 1.5px solid var(--border); background: var(--surface-2);
      cursor: pointer; user-select: none; max-width: 100%;
      transition: background 0.12s, border-color 0.12s, opacity 0.12s;
    }
    .run-chip.off {
      opacity: 0.48; background: transparent; border-style: dashed; color: var(--muted);
    }
    .run-chip:hover { opacity: 1; background: var(--surface-3); }
    .chip-name {
      overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 310px;
    }
    .chip-bpb {
      font-size: 10.8px; padding: 0 4.5px; border-radius: 4px;
      background: var(--code-bg); color: var(--muted); border: 1px solid var(--border);
    }
    .run-chip.on .chip-bpb { color: var(--text); }
    .chip-star {
      padding: 0 4px; font-size: 11.5px; line-height: 1.2; border-radius: 4px;
      border: 1px solid transparent; background: transparent; color: var(--muted);
      opacity: 0.65;
    }
    .chip-star:hover { opacity: 1; color: var(--run-star); background: var(--star-bg); }
    .chip-star.on {
      opacity: 1; color: var(--run-star); border-color: var(--star-border); background: var(--star-bg);
    }
    .cards-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 12px; margin-bottom: 14px;
    }
    .card {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 11px; padding: 13px 15px;
    }
    .card.is-star-card { border-color: var(--star-border); }
    .progress-track {
      height: 6px; background: var(--surface-2); border-radius: 999px;
      overflow: hidden; margin: 8px 0;
    }
    .progress-bar { height: 100%; border-radius: 999px; }
    .stat-grid {
      display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-top: 8px;
    }
    .stat-box { background: var(--surface-2); border-radius: 7px; padding: 5px 8px; }
    .stat-label { color: var(--muted); font-size: 10.5px; display: block; }
    .stat-val { font-weight: 650; font-size: 11.8px; font-variant-numeric: tabular-nums; }
    .feat-tags { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 6px; }
    .feat-pill {
      font-size: 10.5px; font-weight: 600; padding: 1.5px 6.5px; border-radius: 5px;
      border: 1px solid transparent; cursor: help;
    }
    .feat-pill.good { background: var(--good-bg); color: var(--good-fg); border-color: rgba(52, 211, 153, 0.25); }
    .feat-pill.warn { background: var(--warn-bg); color: var(--warn-fg); border-color: rgba(251, 191, 36, 0.28); }
    .feat-pill.info { background: var(--info-bg); color: var(--info-fg); border-color: rgba(125, 211, 252, 0.22); }
    .feat-pill.violet { background: var(--violet-bg); color: var(--violet-fg); border-color: rgba(216, 180, 254, 0.25); }
    .feat-pill.muted { background: var(--surface-2); color: var(--muted); border-color: var(--border); }
    .live-badge {
      display: inline-flex; align-items: center; gap: 3px;
      font-size: 10px; font-weight: 700; padding: 1px 6px; border-radius: 999px;
      background: var(--good-bg); color: var(--good-fg);
    }
    .charts-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 460px), 1fr));
      gap: 13px; margin-bottom: 14px;
    }
    .chart-head {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 6px; margin-bottom: 7px;
    }
    .chart-gesture-hint { font-size: 11px; color: var(--muted); }
    .chart-canvas-wrap { position: relative; }
    .chart-svg {
      width: 100%; height: auto; display: block;
      cursor: crosshair; user-select: none; -webkit-user-select: none; touch-action: none;
    }
    .chart-svg.is-panning { cursor: grabbing; }
    .xhair-hud {
      position: absolute; z-index: 4; pointer-events: none;
      background: rgba(15, 23, 42, 0.80);
      border: 1px solid rgba(148, 163, 184, 0.26);
      border-radius: 7px; padding: 4px 8px;
      font-size: 10.6px; line-height: 1.36; color: var(--text);
      backdrop-filter: blur(5px); -webkit-backdrop-filter: blur(5px);
      box-shadow: 0 3px 10px rgba(0, 0, 0, 0.24);
      max-width: min(64%, 290px); white-space: nowrap; overflow: hidden;
      transition: left 0.11s ease-out, top 0.11s ease-out;
    }
    html.light .xhair-hud {
      background: rgba(255, 255, 255, 0.88);
      border-color: rgba(15, 23, 42, 0.16);
      box-shadow: 0 3px 10px rgba(15, 23, 42, 0.10);
    }
    .xhair-hud-hdr {
      font-weight: 700; color: var(--accent); font-size: 10.2px;
      margin-bottom: 1.5px; letter-spacing: 0.01em;
    }
    .xhair-hud-row {
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
    }
    .xhair-hud-row.is-focus { font-weight: 700; }
    .xhair-hud-lbl {
      display: inline-flex; align-items: center; gap: 4px;
      min-width: 0; overflow: hidden; text-overflow: ellipsis; color: var(--muted);
    }
    .xhair-hud-row.is-focus .xhair-hud-lbl { color: var(--text); }
    .xhair-hud-val {
      font-variant-numeric: tabular-nums; font-weight: 650; color: var(--text); flex-shrink: 0;
    }
    .zoom-reset-btn.is-zoomed {
      border-color: var(--accent); color: var(--accent);
      background: var(--info-bg); font-weight: 600;
    }
    .hover-bar {
      background: var(--surface); border: 1px solid var(--border); border-radius: 9px;
      padding: 6px 12px; margin-bottom: 12px; min-height: 34px;
      display: flex; flex-wrap: wrap; align-items: center; align-content: flex-start;
      gap: 4px 12px; font-size: 11.8px;
    }
    #hover-bar {
      position: sticky; top: 6px; z-index: 25;
      max-height: 64px; overflow-y: auto;
      background: rgba(17, 24, 39, 0.90);
      backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
      box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22);
    }
    html.light #hover-bar {
      background: rgba(255, 255, 255, 0.92);
      box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
    }
    .section-box {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 11px; margin-bottom: 16px; overflow: hidden;
    }
    .section-head {
      padding: 10px 14px; background: var(--surface-2); border-bottom: 1px solid var(--border);
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px;
    }
    .table-scroll { width: 100%; max-height: 76vh; overflow: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td {
      padding: 7px 11px; border-bottom: 1px solid var(--border);
      text-align: left; vertical-align: top;
    }
    th {
      font-size: 11.5px; font-weight: 600; color: var(--muted); background: var(--surface-2);
      position: sticky; top: 0; z-index: 3; box-shadow: 0 1px 0 var(--border);
    }
    tr:last-child td { border-bottom: none; }
    tr:hover td { background: rgba(56, 189, 248, 0.035); }
    .sticky-col {
      position: sticky; left: 0; z-index: 2;
      background: var(--surface);
      box-shadow: 1px 0 0 var(--border);
    }
    thead th.sticky-col {
      position: sticky; left: 0; top: 0; z-index: 5;
      background: var(--surface-2);
      box-shadow: 1px 1px 0 var(--border);
    }
    tr:hover td.sticky-col { background: var(--surface-2); }
    .ref-col-hdr { background: var(--ref-hdr) !important; color: var(--text) !important; }
    .ref-col-td { background: var(--ref-bg); }
    .sortable-th { cursor: pointer; user-select: none; white-space: nowrap; }
    .sortable-th:hover { color: var(--text); }
    .badge-hit {
      display: inline-flex; align-items: center; gap: 3px;
      padding: 1px 6.5px; border-radius: 999px; font-size: 10.5px;
      font-weight: 650; background: var(--good-bg); color: var(--good-fg); white-space: nowrap;
    }
    .badge-miss {
      display: inline-flex; align-items: center; gap: 3px;
      padding: 1px 6.5px; border-radius: 999px; font-size: 10.5px;
      font-weight: 650; background: var(--surface-3); color: var(--muted); white-space: nowrap;
    }
    .badge-warn-pill {
      display: inline-flex; align-items: center; gap: 3px;
      padding: 1px 6.5px; border-radius: 999px; font-size: 10.5px;
      font-weight: 650; background: var(--warn-bg); color: var(--warn-fg); white-space: nowrap;
    }
    .delta-good { color: var(--good-fg); font-weight: 650; }
    .delta-bad { color: var(--warn-fg); }
    .star-btn {
      padding: 1px 6px; border-color: transparent; background: transparent;
      color: var(--muted); font-size: 12px; border-radius: 5px;
    }
    .star-btn.on {
      color: var(--run-star); border-color: var(--star-border); background: var(--star-bg);
    }
    .slider-bar {
      display: flex; flex-wrap: wrap; align-items: center; gap: 10px 12px;
      padding: 10px 14px; background: var(--surface); border: 1px solid var(--border);
      border-radius: 11px; margin-bottom: 12px;
    }
    .slider-bar input[type="range"] { flex: 1; min-width: 180px; accent-color: var(--accent); }

    /* Zero-Horizontal-Scroll Prompt Cards (Tabs 3, 4, 5) */
    .prompt-card {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 11px; margin-bottom: 13px; overflow: hidden;
    }
    .prompt-card-head {
      padding: 10px 14px; background: var(--surface-2); border-bottom: 1px solid var(--border);
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 8px;
    }
    .prompt-card-title {
      display: flex; flex-wrap: wrap; align-items: center; gap: 7px; font-weight: 650; font-size: 13.5px;
    }
    .prompt-text-line {
      margin-top: 4px; font-size: 13px; color: var(--text);
      overflow-wrap: anywhere; word-break: break-word;
    }
    .target-pill {
      display: inline-flex; align-items: center; gap: 4px;
      font-size: 11px; padding: 1px 7px; border-radius: 5px;
      background: var(--code-bg); border: 1px solid var(--border); color: var(--info-fg);
    }
    .cat-badge {
      font-size: 10.5px; font-weight: 650; padding: 1px 7px; border-radius: 999px;
      border: 1px solid var(--border); background: var(--surface); color: var(--muted);
    }
    .cat-factual { background: var(--info-bg); color: var(--info-fg); border-color: rgba(56, 189, 248, 0.3); }
    .cat-reasoning { background: var(--violet-bg); color: var(--violet-fg); border-color: rgba(168, 85, 247, 0.3); }
    .cat-math { background: var(--good-bg); color: var(--good-fg); border-color: rgba(16, 185, 129, 0.3); }
    .cat-code { background: var(--warn-bg); color: var(--warn-fg); border-color: rgba(245, 158, 11, 0.3); }
    .cat-syntax { background: rgba(34, 211, 238, 0.14); color: #22d3ee; border-color: rgba(34, 211, 238, 0.3); }
    html.light .cat-syntax { color: #0e7490; }
    .cat-lexical { background: var(--bad-bg); color: var(--bad-fg); border-color: rgba(244, 63, 94, 0.3); }

    .run-comp-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(min(100%, 420px), 1fr));
      gap: 8px;
      padding: 10px 13px;
    }
    .run-comp-item {
      background: var(--code-bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 10px;
      min-width: 0;
    }
    .run-comp-item.is-star {
      border-color: var(--star-border);
      background: linear-gradient(0deg, var(--star-bg), var(--star-bg)), var(--code-bg);
    }
    .run-comp-meta {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 6px; margin-bottom: 5px; font-size: 11.8px;
    }
    .run-comp-name {
      display: inline-flex; align-items: center; gap: 5px; font-weight: 650; min-width: 0;
      overflow-wrap: anywhere;
    }
    .run-comp-body {
      font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px; line-height: 1.48; color: var(--text);
      white-space: pre-wrap; overflow-wrap: anywhere; word-break: break-word;
    }
    mark.kw-hit {
      background: var(--good-bg); color: var(--good-fg);
      border-bottom: 1.5px solid var(--good-fg);
      padding: 0 2px; border-radius: 3px; font-weight: 650;
    }

    /* Timeline No-Scroll Run Rows & Wrapping Transition Chips (Tab 4) */
    .timeline-run-list { display: flex; flex-direction: column; }
    .timeline-run-row {
      padding: 9px 13px; border-bottom: 1px solid var(--border);
    }
    .timeline-run-row:last-child { border-bottom: none; }
    .timeline-run-row.is-star {
      background: var(--star-bg);
    }
    .timeline-run-hdr {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 6px; margin-bottom: 6px;
    }
    .timeline-steps-wrap {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(min(100%, 270px), 1fr));
      gap: 7px;
    }
    .step-chip-card {
      background: var(--code-bg); border: 1px solid var(--border);
      border-radius: 7px; padding: 6px 9px; min-width: 0;
    }
    .step-chip-card.pass-card { border-color: rgba(16, 185, 129, 0.34); }
    .step-chip-top {
      display: flex; justify-content: space-between; align-items: center;
      gap: 6px; font-size: 11px; margin-bottom: 3px; color: var(--muted);
    }
    .prompt-pills-bar {
      display: flex; flex-wrap: wrap; gap: 5px; align-items: center;
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 11px; padding: 8px 12px; margin-bottom: 12px;
    }
    .core-ref-banner {
      padding: 8px 14px; background: var(--ref-bg); border-bottom: 1px solid var(--border);
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 8px; font-size: 12px;
    }
    .heat-beat-gpt2 { background: rgba(16, 185, 129, 0.09); }
    .heat-top-task { background: rgba(16, 185, 129, 0.18); font-weight: 700; color: var(--good-fg); }
    .core-step-select {
      padding: 2px 5px; font-size: 11px; border-radius: 5px;
      background: var(--code-bg); color: var(--text); border: 1px solid var(--border);
      max-width: 215px; cursor: pointer;
    }
    .core-step-select.is-custom-step {
      border-color: var(--accent); color: var(--info-fg); background: var(--info-bg); font-weight: 600;
    }
    .core-approx-badge {
      display: inline-block; font-size: 10px; font-weight: 650; padding: 0 4.5px; border-radius: 4px;
      background: var(--warn-bg); color: var(--warn-fg); border: 1px solid rgba(251, 191, 36, 0.3);
      white-space: nowrap;
    }
    .clean20-row td {
      background: rgba(56, 189, 248, 0.045);
      font-size: 11.8px;
    }
    .clean20-row td.sticky-col {
      background: var(--surface);
    }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Polyglot-LLM — Pretraining, DCLM CORE &amp; Canary Completion Dashboard</h1>
        <div class="sub">
          Generated <span class="mono" id="gen-time"></span> &middot;
          <span class="mono" id="run-count-lbl"></span> &middot;
          Refresh: <code class="cmd-pill">polyglot-llm report</code>
        </div>
      </div>
      <div class="btn-group">
        <button type="button" id="reset-view-btn" title="Clear saved localStorage view state and restore smart defaults">↺ Reset View</button>
        <button type="button" id="theme-btn" title="Switch Light / Dark theme (persisted)">Light / Dark</button>
      </div>
    </header>

    <div class="toolbar" id="run-filter-bar" style="flex-direction:column;align-items:stretch;gap:7px;">
      <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;">
        <div class="btn-group" id="run-preset-group">
          <span class="sub" style="font-weight:600;margin-right:2px;">Presets:</span>
          <button type="button" class="preset-gold" data-rpreset="best_flagship" title="Select ONLY the #1 overall best flagship run + its split continuation lineage (0 → tip) and set ★ Reference">🏆 Best Flagship</button>
          <button type="button" data-rpreset="live_vs_best" title="1-click head-to-head: active live run(s) (or newest PR group) vs. #1 Best Flagship (+ lineage)">⚡ Live + Best Flagship</button>
          <button type="button" data-rpreset="flagships" title="Live runs + best runs per scale bracket (d16/d12/d8) + matched WSD baselines">★ Key Flagships &amp; Active</button>
          <button type="button" data-rpreset="all" id="show-all-runs-btn"></button>
          <button type="button" data-rpreset="live" title="Currently active training runs">Live Only</button>
          <button type="button" data-rpreset="d16" title="d16 (235M) scale bracket">d16</button>
          <button type="button" data-rpreset="d12" title="d12 (110M) scale bracket">d12</button>
          <button type="button" data-rpreset="d8" title="d8 (<100M: 47M & 64M) scale bracket">d8</button>
          <button type="button" data-rpreset="carnot" title="Runs with Carnot thermal control or Unified Law-14 recipe">Carnot / Unified</button>
          <button type="button" data-rpreset="wsd" title="WSD & unlooped baseline runs across scale brackets">WSD Baselines</button>
          <button type="button" data-rpreset="sft" title="Supervised Chat & Tool-Use Fine-Tuning (SFT & ChatCORE) runs">💬 SFT / Chat</button>
          <button type="button" data-rpreset="invert" title="Invert current run selection">Invert</button>
          <button type="button" data-rpreset="clear" title="Clear all selected runs so you can tick individual PR groups from a clean slate">Clear</button>
          <button type="button" id="add-lineage-btn" class="mini-btn" title="Add any missing ancestor continuation segments (0 → start_step) for currently selected split runs">⛓ +Lineage</button>
        </div>
        <div class="btn-group">
          <label class="sub" for="anchor-select">★ Reference:</label>
          <select id="anchor-select" class="mono" style="max-width:310px;"></select>
          <button type="button" id="toggle-pills-drawer" class="mini-btn" title="Expand or collapse the PR-grouped run selector drawer">Selector ▴</button>
        </div>
      </div>

      <div class="selector-drawer" id="run-selector-drawer">
        <div class="selector-subheader">
          <div class="selector-search-wrap">
            <input type="search" id="run-filter-search" placeholder="🔍 Filter PR-98, EquiMuon, d16, run name..." autocomplete="off" />
            <button type="button" class="selector-clear-btn" id="run-filter-clear" title="Clear run search filter" style="display:none;">×</button>
          </div>
          <div class="btn-group" id="run-group-mode-btns">
            <span class="sub" style="font-weight:600;">Group:</span>
            <button type="button" data-gmode="pr" class="mini-btn active" title="Group runs by RESEARCH_LOG.md PR-XX (live pinned first, newest PRs first)">By PR (Newest)</button>
            <button type="button" data-gmode="scale" class="mini-btn" title="Group runs by model scale bracket (d16 / d12 / d8)">By Scale (d16/d12/d8)</button>
            <button type="button" data-gmode="selected" class="mini-btn" title="Show only currently selected runs">Selected Only</button>
          </div>
          <div class="btn-group" style="margin-left:auto;">
            <span class="selector-count-pill mono" id="selector-count-badge">Selected: 0 / 0 runs</span>
            <button type="button" id="toggle-all-pr-groups-btn" class="mini-btn" title="Collapse or expand all PR group rows">Fold Groups</button>
          </div>
        </div>
        <div class="pr-groups-scroll" id="run-pills"></div>
      </div>
    </div>

    <nav class="module-nav" id="module-tabs">
      <button type="button" data-mod="overview" class="active">1. Overview &amp; Curves</button>
      <button type="button" data-mod="core">2. 22-Task CORE Matrix</button>
      <button type="button" data-mod="head2head">3. Canary Head-to-Head</button>
      <button type="button" data-mod="timeline">4. Canary Timelines</button>
      <button type="button" data-mod="snapshot">5. Step Snapshot</button>
      <button type="button" data-mod="all">All-in-One</button>
    </nav>

    <!-- TAB 1: OVERVIEW & CURVES -->
    <section id="sec-overview">
      <div class="section-box">
        <div class="section-head">
          <div>
            <h2>Run Leaderboard <span class="sub" id="lb-anchor-lbl" style="font-weight:400;"></span></h2>
          </div>
          <div class="btn-group">
            <span class="sub">Click column headers to sort &middot; ★ sets gold reference &middot; Alt+Click pill to solo</span>
            <button type="button" id="toggle-cards-btn" class="mini-btn">Show Cards</button>
          </div>
        </div>
        <div class="table-scroll" style="max-height:none;">
          <table id="leaderboard-table"></table>
        </div>
      </div>

      <div class="cards-grid" id="run-cards"></div>

      <div class="toolbar">
        <div class="btn-group" id="xaxis-btns">
          <span class="sub" style="font-weight:600;">X-Axis:</span>
          <button type="button" data-x="step" class="active">Steps</button>
          <button type="button" data-x="tokens">Tokens (M)</button>
          <button type="button" data-x="flops">Training FLOPs</button>
        </div>
        <div class="btn-group" id="curve-mode-btns">
          <span class="sub" style="font-weight:600;">Curve:</span>
          <button type="button" data-cmode="bpb" class="active">val_bpb</button>
          <button type="button" data-cmode="nll">val_loss</button>
          <button type="button" data-cmode="delta" title="Plot Δ val_bpb relative to ★ reference run">Δ vs ★</button>
        </div>
        <div class="btn-group" id="xwin-btns">
          <span class="sub" style="font-weight:600;">X-Window:</span>
          <button type="button" data-xwin="full" class="active">Full</button>
          <button type="button" data-xwin="overlap" title="Zoom to the shared X-overlap window of visible runs (ideal for comparing an early superbatch run against a multi-billion-token flagship)">Overlap</button>
          <button type="button" data-xwin="6k" id="xwin-early-btn" title="Zoom into early horizon">Early ≤ 6k</button>
          <button type="button" data-xwin="26k" id="xwin-mid-btn" title="Zoom into medium horizon">≤ 26k</button>
          <button type="button" data-xwin="cont20k" id="xwin-cont-btn" title="Zoom into continual pretraining regime">Continual ≥ 20k</button>
          <button type="button" data-xwin="live" title="Fit X-axis to currently active runs">Live Tip</button>
        </div>
        <div class="btn-group" id="ycap-btns">
          <span class="sub" style="font-weight:600;">Y-Cap:</span>
          <button type="button" data-ycap="full" class="active">Full Range</button>
          <button type="button" data-ycap="mid">Mid (≤ 1.20 bpb)</button>
          <button type="button" data-ycap="endgame">Endgame (≤ 0.95 bpb)</button>
        </div>
        <div class="btn-group" style="margin-left:auto;">
          <button type="button" id="stitch-lineage-btn" class="mini-btn active" title="Automatically prepend unshown parent continuation segments (e.g. 0→60k parent onto 60k→180k continuation) so curves span from token 0">⛓ Stitch Chain</button>
          <button type="button" id="wheel-zoom-btn" class="mini-btn active" title="Toggle smooth mouse-wheel zoom around cursor">🖱 Wheel Zoom</button>
          <button type="button" id="reset-zoom-btn" class="mini-btn zoom-reset-btn" title="Reset X and Y chart zoom (or double-click any chart)">↺ Reset Zoom</button>
        </div>
      </div>

      <div class="hover-bar mono" id="hover-bar">
        <span class="sub">Drag on any chart to 2D-box or X-range zoom &middot; Wheel to zoom around cursor &middot; Shift+Drag to pan &middot; Double-click to reset.</span>
      </div>

      <div class="charts-grid">
        <div class="card">
          <div class="chart-head">
            <h2 id="chart-bpb-title">1. Validation Bits-Per-Byte (val_bpb ↓)</h2>
            <span class="chart-gesture-hint mono" id="bpb-zoom-badge">Drag / Wheel to zoom</span>
          </div>
          <div id="chart-bpb"></div>
        </div>
        <div class="card">
          <div class="chart-head">
            <h2 id="chart-cap-title">2. DCLM CORE &amp; Canary Mastery % (↑)</h2>
            <div class="btn-group">
              <div class="seg-group" id="cap-btns">
                <button type="button" data-cap="both" class="mini-btn active" title="Plot both DCLM CORE (×100%, dashed) and Canary Mastery % (solid)">Both</button>
                <button type="button" data-cap="core" class="mini-btn" id="cap-core-only-btn" title="Plot DCLM CORE (×100%) only">CORE (×100%)</button>
                <button type="button" data-cap="canary" class="mini-btn" title="Plot 16-probe Canary Mastery % only">Canary %</button>
              </div>
              <button type="button" id="cap-core-mode-btns" class="core-mode-toggle" data-action="toggle-coremode" title="Click to toggle DCLM CORE score type between COREv2 (corrected 25% semantic 4-choice baseline) and COREnc (upstream nanochat parity)">
                <span class="sub" style="font-size:10.5px;">CORE:</span>
                <span class="core-opt" data-coremode="v2">v2</span>
                <span class="sub" style="font-size:10px;">⇄</span>
                <span class="core-opt" data-coremode="nc">nc</span>
              </button>
              <button type="button" id="chart-gpt2-lines-btn" class="mini-btn active" title="Show OpenAI GPT-2 reference lines on CORE chart">GPT-2 Refs</button>
            </div>
          </div>
          <div id="chart-cap"></div>
          <div id="chart-cap-note" class="sub mono" style="display:none;margin-top:5px;font-size:11px;"></div>
        </div>
      </div>

      <div class="section-box" style="margin-bottom:16px;">
        <div class="section-head">
          <div class="btn-group">
            <h2>Optimizer, Carnot &amp; Companion NLL Telemetry</h2>
            <span class="sub mono" id="telem-zoom-badge">(Synced X-zoom &amp; crosshair)</span>
          </div>
          <div class="btn-group">
            <div class="btn-group" id="telem-btns">
              <button type="button" data-telem="lrMuon" class="mini-btn active" title="Per-step Muon learning rate (ΔW per optimizer step)">lr_muon</button>
              <button type="button" data-telem="lrMuonTok" class="mini-btn" title="Token-normalized Muon velocity: lr_muon × (32,768 / tokens_per_step) — apples-to-apples per-token drift rate across batch sizes">lr / 32k tok</button>
              <button type="button" data-telem="carnotC" class="mini-btn">carnot_c</button>
              <button type="button" data-telem="muonFrob" class="mini-btn">||W||_F</button>
              <button type="button" data-telem="thermalGap" class="mini-btn">Thermal Gap</button>
              <button type="button" data-telem="carnotLiveLoss" class="mini-btn" title="Held-out monitor NLL on raw live plastic weights W_live (NO EMA averaging)">W_live NLL</button>
              <button type="button" data-telem="loss" class="mini-btn">Train Loss</button>
              <button type="button" data-telem="tokPerSec" class="mini-btn">tok/s</button>
            </div>
            <button type="button" id="toggle-telem-btn" class="mini-btn">Hide Telemetry ▴</button>
          </div>
        </div>
        <div class="charts-grid" id="telem-charts-wrap" style="padding:12px 13px;margin-bottom:0;">
          <div class="card" style="padding:11px 13px;">
            <div class="chart-head">
              <h2 id="chart-telem-title">3. Optimizer &amp; Carnot Telemetry (lr_muon)</h2>
              <span class="sub mono">Synced X-zoom</span>
            </div>
            <div id="chart-telem"></div>
          </div>
          <div class="card" style="padding:11px 13px;">
            <div class="chart-head">
              <h2 id="chart-nll-title">4. Validation Token NLL (val_loss ↓)</h2>
              <span class="sub mono">Lower is better</span>
            </div>
            <div id="chart-nll"></div>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 2: 22-TASK CORE MATRIX -->
    <section id="sec-core" style="display:none;">
      <div class="section-box">
        <div class="section-head">
          <div>
            <h2 id="core-matrix-title">DCLM 22-Task CORE Centered Accuracy Matrix</h2>
          </div>
          <div class="btn-group">
            <button type="button" id="matrix-core-mode-btns" class="core-mode-toggle" data-action="toggle-coremode" title="Click to toggle active task scores &amp; GPT-2 reference columns between COREv2 (corrected 22-task semantic 25% 4-choice baseline) and COREnc (upstream nanochat parity)">
              <span class="sub" style="font-size:10.5px;">CORE:</span>
              <span class="core-opt" data-coremode="v2">v2</span>
              <span class="sub" style="font-size:10px;">⇄</span>
              <span class="core-opt" data-coremode="nc">nc</span>
            </button>
            <div class="btn-group" id="core-layout-btns">
              <span class="sub" style="font-weight:600;">Layout:</span>
              <button type="button" data-clayout="top" class="mini-btn active" title="Show ★ reference + live runs + top CORE runs (fits without horizontal scroll)">Top / Pinned Runs</button>
              <button type="button" data-clayout="all_cols" class="mini-btn" title="Show all currently visible runs as columns">All Selected</button>
              <button type="button" data-clayout="transposed" class="mini-btn" title="Flip Runs & GPT-2 References as rows × 22 compact task columns">Transposed (Runs as Rows)</button>
            </div>
            <div class="btn-group" id="core-step-align-group">
              <label class="sub" for="core-align-select" style="font-weight:600;">Align Steps:</label>
              <select id="core-align-select" class="mono" title="Align all visible runs to Best CORE, Latest CORE, or a shared milestone step"></select>
              <button type="button" id="core-reset-best-btn" class="mini-btn" style="display:none;" title="Reset every run in the CORE matrix back to ★ Best CORE">Reset All → Best</button>
            </div>
            <button type="button" id="core-gpt2-btn" class="mini-btn active" title="Show/hide OpenAI GPT-2 124M / 355M / 774M / 1.5B reference benchmarks">GPT-2 Tiers (4)</button>
            <div class="btn-group" id="core-valmode-btns">
              <button type="button" data-cvmode="raw" class="mini-btn active">Scores</button>
              <button type="button" data-cvmode="delta" class="mini-btn" title="Show per-task centered delta relative to ★ reference run">Δ vs ★</button>
            </div>
            <select id="core-sort-select" class="mono" title="Sort 22 DCLM tasks">
              <option value="default">Sort: Task Name</option>
              <option value="star_desc">Sort: ★ Score (High→Low)</option>
              <option value="star_asc">Sort: ★ Score (Low→High)</option>
              <option value="vs_gpt2">Sort: ★ Edge vs GPT-2 124M</option>
              <option value="spread_desc">Sort: Max Run Spread</option>
            </select>
          </div>
        </div>
        <div class="core-ref-banner mono" id="core-ref-banner"></div>
        <div class="table-scroll">
          <table id="core-table"></table>
        </div>
        <div id="core-footnote-bar" class="sub" style="padding:8px 14px;border-top:1px solid var(--border);background:var(--surface-2);font-size:11.5px;">
          <strong><code>COREv2</code> vs. <code>COREnc</code>:</strong>
          <code>COREv2</code> evaluates extracted semantic answer strings at the true <code>25.0%</code> (<code>1/4</code>) random baseline on the 3 single-letter <code>['A','B','C','D']</code> tasks (<code>commonsense_qa</code>, <code>bigbench_language_identification</code>, <code>agi_eval_lsat_ar</code>; OpenAI GPT-2: <code>0.1102 / 0.1897 / 0.2171 / 0.2658</code>).
          <code>COREnc</code> preserves unmodified upstream <code>karpathy/nanochat</code> scoring (<code>0.1139 / 0.1849 / 0.2146 / 0.2565</code>) for <code>1:1</code> external comparison; the remaining 19 tasks are identical.
        </div>
      </div>
    </section>

    <!-- SHARED CANARY FILTER & LAYOUT BAR (TABS 3, 4, 5) -->
    <div class="toolbar" id="canary-filter-bar" style="display:none;">
      <div class="btn-group" id="canary-cat-btns"></div>
      <div class="btn-group" id="canary-status-btns">
        <span class="sub" style="font-weight:600;">Status:</span>
        <button type="button" data-cstatus="all" class="mini-btn active">All</button>
        <button type="button" data-cstatus="differs" class="mini-btn" title="Only prompts where visible runs disagree on pass/fail or text">Differs</button>
        <button type="button" data-cstatus="pass" class="mini-btn" title="Prompts where at least one visible run passes">✓ Pass</button>
        <button type="button" data-cstatus="fail" class="mini-btn" title="Prompts where at least one visible run still fails">· Fail</button>
      </div>
      <div class="btn-group" id="canary-layout-btns">
        <span class="sub" style="font-weight:600;">Layout:</span>
        <button type="button" data-clayout-mode="cards" class="mini-btn active" title="Responsive 2-column stacked cards inside each prompt — zero horizontal scroll!">Stacked Cards (No Scroll)</button>
        <button type="button" data-clayout-mode="table" class="mini-btn" title="Compact matrix table with sticky prompt/step column">Compact Matrix</button>
      </div>
      <div>
        <input type="search" id="prompt-search" placeholder="Search prompt, target, completion..." />
      </div>
    </div>

    <!-- TAB 3: CANARY HEAD-TO-HEAD -->
    <section id="sec-head2head" style="display:none;">
      <div class="toolbar" style="padding:8px 14px;">
        <div class="sub">
          Side-by-side 16-prompt base-model completion comparison (<strong id="h2h-count-lbl"></strong>) &middot;
          <code>★</code> reference pinned first, followed by leaderboard rank.
        </div>
        <div class="btn-group" id="h2h-ckpt-btns">
          <span class="sub" style="font-weight:600;">Checkpoint:</span>
          <button type="button" data-hckpt="best" class="mini-btn active" title="Use each run's best-val_bpb evaluation step (with completions)">Best-BPB Step</button>
          <button type="button" data-hckpt="latest" class="mini-btn" title="Use each run's latest evaluation step">Latest Step</button>
        </div>
      </div>
      <div id="head2head-container"></div>
    </section>

    <!-- TAB 4: CANARY TIMELINES -->
    <section id="sec-timeline" style="display:none;">
      <div class="toolbar" style="padding:8px 14px;">
        <div class="btn-group" id="timeline-mode-btns">
          <span class="sub" style="font-weight:600;">Step Density:</span>
          <button type="button" data-tmode="transitions" class="mini-btn active" title="Collapse consecutive eval steps where completion & pass/fail did not change">Transitions only (compact)</button>
          <button type="button" data-tmode="all" class="mini-btn" title="Show every logged evaluation step">All eval steps</button>
        </div>
        <div class="sub" id="timeline-summary-lbl">Per-prompt completion evolution across training milestones (zero horizontal scroll).</div>
      </div>
      <div class="prompt-pills-bar" id="timeline-prompt-pills"></div>
      <div id="timeline-container"></div>
    </section>

    <!-- TAB 5: STEP SNAPSHOT -->
    <section id="sec-snapshot" style="display:none;">
      <div class="slider-bar" id="snapshot-bar">
        <div class="btn-group">
          <button type="button" id="snap-prev-btn" class="mini-btn" title="Previous eval step">◀</button>
          <span class="mono" id="step-slider-lbl" style="font-weight:700;min-width:128px;text-align:center;">Latest Step</span>
          <button type="button" id="snap-next-btn" class="mini-btn" title="Next eval step">▶</button>
          <button type="button" id="snap-latest-btn" class="mini-btn active" title="Jump to each run's latest logged eval">Latest</button>
        </div>
        <input type="range" id="step-slider" min="0" max="0" value="0" />
        <span class="sub mono" id="snap-range-lbl"></span>
      </div>
      <div class="hover-bar mono" id="snapshot-metrics-strip" style="margin-bottom:12px;"></div>
      <div id="snapshot-container"></div>
    </section>
  </div>

  <script>
    const DATA = __LLM_REPORT_DATA_JSON__;
    const STORAGE_KEY = "polyglot_llm_report_state_v1";

    const RUN_COLORS = [
      "var(--run-0)", "var(--run-1)", "var(--run-2)", "var(--run-3)",
      "var(--run-4)", "var(--run-5)", "var(--run-6)", "var(--run-7)",
      "var(--run-8)", "var(--run-9)", "var(--run-10)", "var(--run-11)",
      "var(--run-12)", "var(--run-13)", "var(--run-14)", "var(--run-15)",
      "var(--run-16)", "var(--run-17)", "var(--run-18)", "var(--run-19)"
    ];
    const RUN_COLOR_RGB = [
      [56, 189, 248],  [16, 185, 129],  [168, 85, 247],  [244, 63, 94],
      [249, 115, 22],  [34, 211, 238],  [132, 204, 22],  [236, 72, 153],
      [59, 130, 246],  [45, 212, 191],  [129, 140, 248], [251, 113, 133],
      [192, 132, 252], [74, 222, 128],  [245, 158, 11],  [232, 121, 249],
      [6, 182, 212],   [226, 232, 240], [251, 146, 60],  [163, 230, 53]
    ];
    const STAR_RUN_COLOR = "var(--run-star)";
    const STAR_COLOR_RGB = [250, 204, 21];

    const RUN_BY_NAME = {};
    DATA.runs.forEach((r, idx) => {
      r._idx = idx;
      RUN_BY_NAME[r.name] = r;
    });

    function runPrLabel(r) {
      if (!r) return "";
      if (r.prId) return r.prId;
      if (r.prGroup && r.prGroup !== "Unregistered") return r.prGroup;
      return "";
    }

    function prBadgeHtml(r) {
      const lbl = runPrLabel(r);
      if (!lbl) return "";
      const tip = r.prTitle ? `${lbl} — ${r.prTitle}` : lbl;
      return `<span class="pr-badge mono" title="${esc(tip)}">${esc(lbl)}</span>`;
    }

    function lineageIconHtml(r) {
      if (!r || !r.parentRun) return "";
      const pRun = RUN_BY_NAME[r.parentRun];
      const pTag = pRun && runPrLabel(pRun) ? `[${runPrLabel(pRun)}] ` : "";
      const stLbl = r.startStep ? ` @ step ${Number(r.startStep).toLocaleString()}` : "";
      const chainLen = Array.isArray(r.lineageChain) ? r.lineageChain.length : 2;
      return `<span class="lineage-tag" title="Resumed from ${esc(pTag + r.parentRun + stLbl)} (${chainLen}-segment lineage)">⛓</span>`;
    }

    function shortRunChipName(name) {
      const s = String(name || "");
      return s.startsWith("llm_") && s.length > 10 ? s.slice(4) : s;
    }

    function getBestFlagshipName() {
      if (DATA.bestFlagshipName && RUN_BY_NAME[DATA.bestFlagshipName]) {
        return DATA.bestFlagshipName;
      }
      if (!DATA.runs.length) return "";
      const preWithBpb = DATA.runs.filter(r => !r.isSft && r.bestValBpb != null).sort((a, b) => a.bestValBpb - b.bestValBpb);
      if (preWithBpb.length) return preWithBpb[0].name;
      const withBpb = DATA.runs.filter(r => r.bestValBpb != null).sort((a, b) => a.bestValBpb - b.bestValBpb);
      return withBpb.length ? withBpb[0].name : DATA.runs[0].name;
    }

    function getBestFlagshipLineage() {
      if (Array.isArray(DATA.bestFlagshipLineage) && DATA.bestFlagshipLineage.length) {
        const valid = DATA.bestFlagshipLineage.filter(n => Boolean(RUN_BY_NAME[n]));
        if (valid.length) return valid;
      }
      const bestName = getBestFlagshipName();
      if (!bestName) return [];
      const bestRun = RUN_BY_NAME[bestName];
      if (bestRun && Array.isArray(bestRun.lineageChain) && bestRun.lineageChain.length) {
        return bestRun.lineageChain.filter(n => Boolean(RUN_BY_NAME[n]));
      }
      return [bestName];
    }

    function defaultVisibleNames() {
      const pref = DATA.runs.filter(r => r.defaultVisible !== false).map(r => r.name);
      return pref.length ? pref : DATA.runs.map(r => r.name);
    }

    function pickDefaultAnchor() {
      if (!DATA.runs.length) return "";
      const activePreWithBpb = DATA.runs
        .filter(r => !r.isSft && r.isActive && r.bestValBpb != null)
        .sort((a, b) => a.bestValBpb - b.bestValBpb);
      if (activePreWithBpb.length) return activePreWithBpb[0].name;
      const activeWithBpb = DATA.runs
        .filter(r => r.isActive && r.bestValBpb != null)
        .sort((a, b) => a.bestValBpb - b.bestValBpb);
      if (activeWithBpb.length) return activeWithBpb[0].name;
      const bestName = getBestFlagshipName();
      if (bestName) return bestName;
      return DATA.runs[0].name;
    }

    const CORE_V2_SEMANTIC_TASKS = new Set([
      "commonsense_qa",
      "bigbench_language_identification",
      "agi_eval_lsat_ar"
    ]);
    const UNBACKFILLED_CORE_V2_TIP =
      "Run backfill to compute COREv2; showing COREnc in COREnc mode";

    function runHasCoreV2(r) {
      if (!r) return false;
      return (
        r.bestCoreV2Metric != null ||
        Object.values(r.evals || {}).some(e => e.coreV2Metric != null)
      );
    }

    function anyRunHasCoreV2() {
      return DATA.runs.some(r => runHasCoreV2(r));
    }

    function pickDefaultCoreMetricMode() {
      const anchorName = pickDefaultAnchor();
      const anchorObj = DATA.runs.find(r => r.name === anchorName);
      if (anchorObj) {
        const evList = Object.values(anchorObj.evals || {});
        const ncCount = evList.filter(e => !e.isChatCore && (e.coreNcMetric != null || e.coreMetric != null)).length;
        const v2Count = evList.filter(e => e.coreV2Metric != null).length;
        if (ncCount > 1 && v2Count < 2) return "nc";
        return runHasCoreV2(anchorObj) ? "v2" : "nc";
      }
      return anyRunHasCoreV2() ? "v2" : "nc";
    }

    function buildDefaultState() {
      return {
        module: "overview",
        theme: "dark",
        visibleRuns: new Set(defaultVisibleNames()),
        anchorRun: pickDefaultAnchor(),
        showPillsDrawer: true,
        selectorMode: "pr",
        runSearch: "",
        collapsedGroups: new Set(),
        showCards: DATA.runs.length <= 10,
        showTelemetry: true,
        sortBy: "bpb",
        sortAsc: true,
        xAxis: "step",
        curveMode: "bpb",
        xWinPreset: "full",
        yCap: "full",
        stitchLineage: true,
        wheelZoom: true,
        zoomState: {
          zoomX: null,
          zoomXAxis: "step",
          zoomYBpb: null,
          zoomYCap: null,
          zoomYTelem: null,
          zoomYNll: null
        },
        coreMetricMode: pickDefaultCoreMetricMode(),
        coreMetricModeExplicit: false,
        capMode: "both",
        showGpt2ChartRefs: true,
        telemKey: "lrMuon",
        coreLayout: DATA.runs.length > 10 ? "top" : "all_cols",
        showGpt2CoreRefs: true,
        coreValMode: "raw",
        coreTaskSort: "default",
        coreStepByRun: {},
        coreApproxTargetByRun: {},
        coreAlignMode: "best",
        canaryLayout: "cards",
        catFilter: "all",
        statusFilter: "all",
        search: "",
        h2hCkpt: "best",
        timelineMode: "transitions",
        timelinePromptId: "all",
        snapshotStep: "latest"
      };
    }

    const state = buildDefaultState();

    function validRangePair(v) {
      return Array.isArray(v) && v.length === 2 &&
        Number.isFinite(v[0]) && Number.isFinite(v[1]) && v[1] > v[0];
    }

    function loadPersistedState() {
      try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (!raw) return;
        const s = JSON.parse(raw);
        if (!s || typeof s !== "object") return;

        if (["overview", "core", "head2head", "timeline", "snapshot", "all"].includes(s.module)) {
          state.module = s.module;
        }
        if (s.theme === "light" || s.theme === "dark") state.theme = s.theme;
        if (typeof s.anchorRun === "string" && DATA.runs.some(r => r.name === s.anchorRun)) {
          state.anchorRun = s.anchorRun;
        }
        if (typeof s.showPillsDrawer === "boolean") state.showPillsDrawer = s.showPillsDrawer;
        if (["pr", "scale", "selected"].includes(s.selectorMode)) state.selectorMode = s.selectorMode;
        if (Array.isArray(s.collapsedGroups)) {
          state.collapsedGroups = new Set(s.collapsedGroups.filter(x => typeof x === "string"));
        }
        if (typeof s.showCards === "boolean") state.showCards = s.showCards;
        if (typeof s.showTelemetry === "boolean") state.showTelemetry = s.showTelemetry;
        if (["bpb", "delta", "loss", "core", "canary", "step", "speed", "params", "name", "pr"].includes(s.sortBy)) {
          state.sortBy = s.sortBy;
        }
        if (typeof s.sortAsc === "boolean") state.sortAsc = s.sortAsc;
        if (["step", "tokens", "flops"].includes(s.xAxis)) state.xAxis = s.xAxis;
        if (["bpb", "nll", "delta"].includes(s.curveMode)) state.curveMode = s.curveMode;
        if (["full", "overlap", "6k", "26k", "cont20k", "live", "custom"].includes(s.xWinPreset)) state.xWinPreset = s.xWinPreset;
        if (["full", "mid", "endgame"].includes(s.yCap)) state.yCap = s.yCap;
        if (typeof s.stitchLineage === "boolean") state.stitchLineage = s.stitchLineage;
        if (typeof s.wheelZoom === "boolean") state.wheelZoom = s.wheelZoom;
        if (s.zoomState && typeof s.zoomState === "object") {
          const savedXAxis = typeof s.zoomState.zoomXAxis === "string" ? s.zoomState.zoomXAxis : null;
          const sameUnit = !savedXAxis || savedXAxis === state.xAxis;
          state.zoomState.zoomX = (sameUnit && validRangePair(s.zoomState.zoomX)) ? s.zoomState.zoomX : null;
          state.zoomState.zoomXAxis = state.xAxis;
          state.zoomState.zoomYBpb = validRangePair(s.zoomState.zoomYBpb) ? s.zoomState.zoomYBpb : null;
          state.zoomState.zoomYCap = validRangePair(s.zoomState.zoomYCap) ? s.zoomState.zoomYCap : null;
          state.zoomState.zoomYTelem = validRangePair(s.zoomState.zoomYTelem) ? s.zoomState.zoomYTelem : null;
          state.zoomState.zoomYNll = validRangePair(s.zoomState.zoomYNll) ? s.zoomState.zoomYNll : null;
          if (!sameUnit && state.xWinPreset === "custom") {
            state.xWinPreset = "full";
          }
        }
        if (s.coreMetricModeExplicit === true && (s.coreMetricMode === "v2" || s.coreMetricMode === "nc")) {
          state.coreMetricMode = s.coreMetricMode;
          state.coreMetricModeExplicit = true;
        } else {
          state.coreMetricMode = pickDefaultCoreMetricMode();
          state.coreMetricModeExplicit = false;
        }
        if (["both", "core", "canary"].includes(s.capMode)) state.capMode = s.capMode;
        if (typeof s.showGpt2ChartRefs === "boolean") state.showGpt2ChartRefs = s.showGpt2ChartRefs;
        if (["lrMuon", "lrMuonTok", "carnotC", "muonFrob", "thermalGap", "carnotLiveLoss", "loss", "tokPerSec"].includes(s.telemKey)) {
          state.telemKey = s.telemKey;
        }
        if (["top", "all_cols", "transposed"].includes(s.coreLayout)) state.coreLayout = s.coreLayout;
        if (typeof s.showGpt2CoreRefs === "boolean") state.showGpt2CoreRefs = s.showGpt2CoreRefs;
        if (["raw", "delta"].includes(s.coreValMode)) state.coreValMode = s.coreValMode;
        if (["default", "star_desc", "star_asc", "vs_gpt2", "spread_desc"].includes(s.coreTaskSort)) {
          state.coreTaskSort = s.coreTaskSort;
        }
        if (s.coreStepByRun && typeof s.coreStepByRun === "object") {
          const restoredSteps = {};
          Object.keys(s.coreStepByRun).forEach(rName => {
            const runObj = RUN_BY_NAME[rName];
            if (!runObj) return;
            const rawChoice = String(s.coreStepByRun[rName] || "best");
            if (rawChoice === "best") return;
            const coreEvs = getRunCoreEvals(runObj);
            if (!coreEvs.length) return;
            if (rawChoice === "latest") {
              restoredSteps[rName] = "latest";
            } else if (/^\d+$/.test(rawChoice) && coreEvs.some(e => String(e.step) === rawChoice)) {
              restoredSteps[rName] = rawChoice;
            }
            // Non-existent saved step numbers gracefully fall back to "best" (omitted)
          });
          state.coreStepByRun = restoredSteps;
          state.coreApproxTargetByRun = {};
          if (typeof s.coreAlignMode === "string" && (s.coreAlignMode === "best" || s.coreAlignMode === "latest" || s.coreAlignMode === "custom" || /^step:\d+$/.test(s.coreAlignMode))) {
            state.coreAlignMode = Object.keys(restoredSteps).length === 0 ? "best" : s.coreAlignMode;
          } else {
            state.coreAlignMode = Object.keys(restoredSteps).length === 0 ? "best" : "custom";
          }
          if (state.coreAlignMode.startsWith("step:")) {
            const alignedTarget = Number(state.coreAlignMode.slice(5));
            Object.keys(restoredSteps).forEach(rName => {
              if (Number(restoredSteps[rName]) !== alignedTarget) {
                state.coreApproxTargetByRun[rName] = alignedTarget;
              }
            });
          }
        }
        if (["cards", "table"].includes(s.canaryLayout)) state.canaryLayout = s.canaryLayout;
        if (typeof s.catFilter === "string") state.catFilter = s.catFilter;
        if (["all", "differs", "pass", "fail"].includes(s.statusFilter)) state.statusFilter = s.statusFilter;
        if (typeof s.search === "string") state.search = s.search;
        if (["best", "latest"].includes(s.h2hCkpt)) state.h2hCkpt = s.h2hCkpt;
        if (["transitions", "all"].includes(s.timelineMode)) state.timelineMode = s.timelineMode;
        if (typeof s.timelinePromptId === "string") {
          if (s.timelinePromptId === "all" || DATA.prompts.some(p => p.id === s.timelinePromptId)) {
            state.timelinePromptId = s.timelinePromptId;
          }
        }
        if (s.snapshotStep === "latest" || typeof s.snapshotStep === "number") {
          state.snapshotStep = s.snapshotStep;
        }
        if (s.runVisibility && typeof s.runVisibility === "object") {
          const restored = new Set();
          DATA.runs.forEach(r => {
            if (typeof s.runVisibility[r.name] === "boolean") {
              if (s.runVisibility[r.name]) restored.add(r.name);
            } else if (r.defaultVisible !== false) {
              restored.add(r.name);
            }
          });
          if (restored.size > 0) state.visibleRuns = restored;
        }
        refreshPresetZoomX();
      } catch (_err) {}
    }

    function savePersistedState() {
      try {
        state.zoomState.zoomXAxis = state.xAxis;
        const runVisibility = {};
        DATA.runs.forEach(r => {
          runVisibility[r.name] = state.visibleRuns.has(r.name);
        });
        const payload = {
          module: state.module,
          theme: state.theme,
          anchorRun: state.anchorRun,
          showPillsDrawer: state.showPillsDrawer,
          selectorMode: state.selectorMode,
          collapsedGroups: Array.from(state.collapsedGroups),
          showCards: state.showCards,
          showTelemetry: state.showTelemetry,
          sortBy: state.sortBy,
          sortAsc: state.sortAsc,
          xAxis: state.xAxis,
          curveMode: state.curveMode,
          xWinPreset: state.xWinPreset,
          yCap: state.yCap,
          stitchLineage: Boolean(state.stitchLineage),
          wheelZoom: state.wheelZoom,
          zoomState: state.zoomState,
          coreMetricMode: state.coreMetricMode,
          coreMetricModeExplicit: Boolean(state.coreMetricModeExplicit),
          capMode: state.capMode,
          showGpt2ChartRefs: state.showGpt2ChartRefs,
          telemKey: state.telemKey,
          coreLayout: state.coreLayout,
          showGpt2CoreRefs: state.showGpt2CoreRefs,
          coreValMode: state.coreValMode,
          coreTaskSort: state.coreTaskSort,
          coreStepByRun: state.coreStepByRun,
          coreAlignMode: state.coreAlignMode,
          canaryLayout: state.canaryLayout,
          catFilter: state.catFilter,
          statusFilter: state.statusFilter,
          search: state.search,
          h2hCkpt: state.h2hCkpt,
          timelineMode: state.timelineMode,
          timelinePromptId: state.timelinePromptId,
          snapshotStep: state.snapshotStep,
          runVisibility
        };
        localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
      } catch (_err) {}
    }

    function resetPersistedView() {
      try { localStorage.removeItem(STORAGE_KEY); } catch (_err) {}
      const fresh = buildDefaultState();
      Object.keys(fresh).forEach(k => { state[k] = fresh[k]; });
      lastHoverHtml = DEFAULT_HOVER_HINT_HTML;
      applyTheme();
      syncControlsFromState();
      renderAll();
    }

    function applyTheme() {
      document.documentElement.classList.toggle("light", state.theme === "light");
    }

    function esc(s) {
      return String(s ?? "")
        .replace(/&/g, "&amp;").replace(/</g, "&lt;")
        .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
    }

    /* Perceptual Run Color Allocator with Dedicated High-Contrast Gold ★ Reference */
    function hashRunNameSlot(name) {
      let h = 2166136261;
      for (let i = 0; i < name.length; i++) {
        h ^= name.charCodeAt(i);
        h = Math.imul(h, 16777619);
      }
      return (h >>> 0) % RUN_COLORS.length;
    }

    function rgbPerceptualDist(a, b) {
      const rmean = 0.5 * (a[0] + b[0]);
      const dr = a[0] - b[0], dg = a[1] - b[1], db = a[2] - b[2];
      return Math.sqrt(
        (2.0 + rmean / 256.0) * dr * dr +
        4.0 * dg * dg +
        (2.0 + (255.0 - rmean) / 256.0) * db * db
      );
    }

    let _cachedColorKey = "";
    let _cachedColorSlots = {};

    function getActiveRunColorSlots() {
      const visList = DATA.runs.filter(r => state.visibleRuns.has(r.name));
      const key = `${state.anchorRun || ""}::${visList.map(r => r.name).join("|")}`;
      if (key === _cachedColorKey) return _cachedColorSlots;

      const anchorVisible = Boolean(state.anchorRun && state.visibleRuns.has(state.anchorRun));
      const thresh = visList.length <= 10 ? 115.0 : (visList.length <= 15 ? 82.0 : 52.0);
      const starThresh = visList.length <= 12 ? 175.0 : (visList.length <= 16 ? 130.0 : 70.0);
      const usedSlots = [];
      const slotMap = {};

      const orderedVis = visList
        .filter(r => r.name !== state.anchorRun)
        .sort((a, b) => {
          if (Boolean(a.isActive) !== Boolean(b.isActive)) return a.isActive ? -1 : 1;
          return (a.bestValBpb ?? 999) - (b.bestValBpb ?? 999);
        });

      orderedVis.forEach(r => {
        const pref = hashRunNameSlot(r.name);
        const farStar = !anchorVisible || rgbPerceptualDist(RUN_COLOR_RGB[pref], STAR_COLOR_RGB) >= starThresh;
        const ok = farStar && !usedSlots.includes(pref) &&
          usedSlots.every(u => rgbPerceptualDist(RUN_COLOR_RGB[pref], RUN_COLOR_RGB[u]) >= thresh);
        let chosen = pref;
        if (!ok) {
          let bestScore = -1;
          for (let s = 0; s < RUN_COLORS.length; s++) {
            if (usedSlots.includes(s) && usedSlots.length < RUN_COLORS.length) continue;
            const dStar = anchorVisible ? rgbPerceptualDist(RUN_COLOR_RGB[s], STAR_COLOR_RGB) : 9999.0;
            if (anchorVisible && dStar < starThresh && usedSlots.length < RUN_COLORS.length - 3) continue;
            let minD = dStar;
            for (let k = 0; k < usedSlots.length; k++) {
              const d = rgbPerceptualDist(RUN_COLOR_RGB[s], RUN_COLOR_RGB[usedSlots[k]]);
              if (d < minD) minD = d;
            }
            if (minD > bestScore) {
              bestScore = minD;
              chosen = s;
            }
          }
        }
        usedSlots.push(chosen);
        slotMap[r.name] = chosen;
      });

      DATA.runs.forEach(r => {
        if (!Object.prototype.hasOwnProperty.call(slotMap, r.name)) {
          slotMap[r.name] = hashRunNameSlot(r.name);
        }
      });
      _cachedColorKey = key;
      _cachedColorSlots = slotMap;
      return slotMap;
    }

    function runColor(run) {
      if (run && state.anchorRun && run.name === state.anchorRun) return STAR_RUN_COLOR;
      const slots = getActiveRunColorSlots();
      const s = Object.prototype.hasOwnProperty.call(slots, run.name) ? slots[run.name] : hashRunNameSlot(run.name);
      return RUN_COLORS[s % RUN_COLORS.length];
    }

    function visibleRuns() {
      return DATA.runs.filter(r => state.visibleRuns.has(r.name));
    }

    function getAnchorRun() {
      return DATA.runs.find(r => r.name === state.anchorRun) || visibleRuns()[0] || DATA.runs[0] || null;
    }

    function orderedVisibleRuns() {
      const vis = visibleRuns();
      return [...vis].sort((a, b) => {
        const aStar = a.name === state.anchorRun ? 0 : 1;
        const bStar = b.name === state.anchorRun ? 0 : 1;
        if (aStar !== bStar) return aStar - bStar;
        const dBpb = (a.bestValBpb ?? 999) - (b.bestValBpb ?? 999);
        if (Math.abs(dBpb) > 1e-9) return dBpb;
        return b.latestStep - a.latestStep;
      });
    }

    function fmtParamsBadge(r) {
      if (!r.estParams) return r.scaleBracket || "";
      const m = r.estParams / 1e6;
      return m >= 100 ? `${Math.round(m)}M` : `${m.toFixed(0)}M`;
    }

    function fmtTokens(tok) {
      if (!tok || tok <= 0) return "—";
      if (tok >= 1e9) return `${(tok / 1e9).toFixed(2)}B`;
      return `${(tok / 1e6).toFixed(1)}M`;
    }

    function pointX(pt, run) {
      if (state.xAxis === "tokens") {
        const tok = pt.tokens || (pt.step * (run.tokensPerStep || 0));
        return tok / 1e6;
      }
      if (state.xAxis === "flops") {
        return (pt.flops || 0) / 1e15;
      }
      return pt.step;
    }

    function fmtX(val, spanX) {
      if (state.xAxis === "tokens") {
        if (Math.abs(val) < 1e-12) return "0M tok";
        if (val >= 1000) {
          const dec = spanX != null && spanX < 150 ? 3 : ((spanX == null || spanX < 1500) ? 2 : 1);
          return `${(val / 1000).toFixed(dec)}B tok`;
        }
        const dec = (spanX != null && spanX < 2)
          ? 3
          : ((spanX != null && spanX < 15) ? 2 : (val >= 100 ? 0 : 1));
        return `${val.toFixed(dec)}M tok`;
      }
      if (state.xAxis === "flops") {
        if (Math.abs(val) < 1e-12) return "0 PF";
        if (val >= 1000) {
          const dec = spanX != null && spanX < 150 ? 3 : ((spanX == null || spanX < 1500) ? 2 : 1);
          return `${(val / 1000).toFixed(dec)} EF`;
        }
        const dec = (spanX != null && spanX < 2)
          ? 3
          : ((spanX != null && spanX < 15) ? 2 : (val >= 100 ? 0 : (val >= 10 ? 1 : 2)));
        return `${val.toFixed(dec)} PF`;
      }
      if (spanX != null && spanX < 5000) return `${Math.round(val).toLocaleString()}`;
      return val >= 1000 ? `${(val / 1000).toFixed(val % 1000 === 0 ? 0 : 1)}k` : `${Math.round(val)}`;
    }

    /* Run Selection Presets & Continuation Lineage Actions */
    function computePresetSet(preset) {
      const all = DATA.runs;
      if (!all.length) return [];
      if (preset === "all") return all.map(r => r.name);
      if (preset === "clear") return [];
      if (preset === "best_flagship") {
        const lin = getBestFlagshipLineage();
        return lin.length ? lin : defaultVisibleNames();
      }
      if (preset === "live_vs_best") {
        const base = new Set(getBestFlagshipLineage());
        const live = all.filter(r => r.isActive);
        if (live.length) {
          live.forEach(r => base.add(r.name));
        } else {
          const maxPr = Math.max(0, ...all.map(r => r.prNum || 0));
          if (maxPr > 0) {
            all.filter(r => (r.prNum || 0) === maxPr).forEach(r => base.add(r.name));
          } else {
            [...all].sort((a, b) => b.latestStep - a.latestStep).slice(0, 2).forEach(r => base.add(r.name));
          }
        }
        return Array.from(base);
      }
      if (preset === "flagships") return defaultVisibleNames();
      if (preset === "live") {
        const live = all.filter(r => r.isActive).map(r => r.name);
        if (live.length) return live;
        return [...all].sort((a, b) => b.latestStep - a.latestStep).slice(0, 2).map(r => r.name);
      }
      if (preset === "d16" || preset === "d12" || preset === "d8") {
        const m = all.filter(r => r.scaleBracket === preset).map(r => r.name);
        return m.length ? m : defaultVisibleNames();
      }
      if (preset === "carnot") {
        const m = all.filter(r => r.hasCarnot || r.isUnified).map(r => r.name);
        return m.length ? m : defaultVisibleNames();
      }
      if (preset === "wsd") {
        const m = all.filter(r => r.isWsdBaseline && !r.hasCarnot && !r.isSft).map(r => r.name);
        return m.length ? m : defaultVisibleNames();
      }
      if (preset === "sft") {
        const m = all.filter(r => r.isSft).map(r => r.name);
        return m.length ? m : defaultVisibleNames();
      }
      if (preset === "invert") {
        const inv = all.filter(r => !state.visibleRuns.has(r.name)).map(r => r.name);
        if (inv.length) return inv;
        const anc = getAnchorRun();
        return anc ? [anc.name] : [all[0].name];
      }
      return defaultVisibleNames();
    }

    function missingLineageNames() {
      const missing = new Set();
      state.visibleRuns.forEach(name => {
        const r = RUN_BY_NAME[name];
        if (r && Array.isArray(r.lineageChain)) {
          r.lineageChain.forEach(anc => {
            if (RUN_BY_NAME[anc] && !state.visibleRuns.has(anc)) missing.add(anc);
          });
        }
      });
      return Array.from(missing);
    }

    function addSelectedLineages() {
      const missing = missingLineageNames();
      if (!missing.length) return;
      missing.forEach(n => state.visibleRuns.add(n));
      if (state.xWinPreset !== "full" && state.xWinPreset !== "custom") {
        refreshPresetZoomX();
      }
      lastHoverHtml = DEFAULT_HOVER_HINT_HTML;
      savePersistedState();
      syncControlsFromState();
      renderAll();
    }

    function applyRunPreset(preset) {
      const names = computePresetSet(preset);
      if (!names.length && preset !== "clear") return;
      state.visibleRuns = new Set(names);
      if (preset === "best_flagship" || preset === "live_vs_best") {
        const bestName = getBestFlagshipName();
        if (bestName) state.anchorRun = bestName;
      }
      if (state.xWinPreset !== "full" && state.xWinPreset !== "custom") {
        refreshPresetZoomX();
      }
      lastHoverHtml = DEFAULT_HOVER_HINT_HTML;
      savePersistedState();
      syncControlsFromState();
      renderAll();
    }

    function toggleRun(name, solo = false) {
      if (solo) {
        if (state.visibleRuns.size === 1 && state.visibleRuns.has(name)) {
          state.visibleRuns = new Set(defaultVisibleNames());
        } else {
          state.visibleRuns = new Set([name]);
        }
      } else if (state.visibleRuns.has(name)) {
        state.visibleRuns.delete(name);
      } else {
        state.visibleRuns.add(name);
      }
      if (state.xWinPreset !== "full" && state.xWinPreset !== "custom") {
        refreshPresetZoomX();
      }
      lastHoverHtml = DEFAULT_HOVER_HINT_HTML;
      savePersistedState();
      syncControlsFromState();
      renderAll();
    }

    function toggleRunGroup(runNames, solo = false) {
      if (!runNames || !runNames.length) return;
      if (solo) {
        const alreadySolo = state.visibleRuns.size === runNames.length &&
          runNames.every(n => state.visibleRuns.has(n));
        state.visibleRuns = alreadySolo ? new Set(defaultVisibleNames()) : new Set(runNames);
      } else {
        const allOn = runNames.every(n => state.visibleRuns.has(n));
        if (allOn) {
          runNames.forEach(n => state.visibleRuns.delete(n));
        } else {
          runNames.forEach(n => state.visibleRuns.add(n));
        }
      }
      if (state.xWinPreset !== "full" && state.xWinPreset !== "custom") {
        refreshPresetZoomX();
      }
      lastHoverHtml = DEFAULT_HOVER_HINT_HTML;
      savePersistedState();
      syncControlsFromState();
      renderAll();
    }

    function runMatchesSearchQuery(r, qLow) {
      if (!qLow) return true;
      const hay = [
        r.prId || "",
        r.prGroup || "",
        r.prTitle || "",
        r.name || "",
        r.scaleBracket || "",
        r.archDesc || "",
        r.optimizerDesc || "",
        ...(r.featureTags || []).map(t => t.label || "")
      ].join(" ").toLowerCase();
      return qLow.split(/\s+/).every(tok => !tok || hay.includes(tok));
    }

    function sortRunsWithinPrGroup(runs) {
      return [...runs].sort((a, b) => {
        const pa = a.prId || "", pb = b.prId || "";
        if (pa !== pb) return pa.localeCompare(pb, undefined, { numeric: true });
        if ((a.startStep || 0) !== (b.startStep || 0)) return (a.startStep || 0) - (b.startStep || 0);
        const dBpb = (a.bestValBpb ?? 999) - (b.bestValBpb ?? 999);
        if (Math.abs(dBpb) > 1e-9) return dBpb;
        return a.name.localeCompare(b.name);
      });
    }

    function buildSelectorGroups() {
      const qLow = (state.runSearch || "").trim().toLowerCase();
      const bestName = getBestFlagshipName();

      if (state.selectorMode === "selected") {
        const selRuns = orderedVisibleRuns().filter(r => runMatchesSearchQuery(r, qLow));
        return selRuns.length ? [{
          key: "selected_active",
          badge: "Selected",
          title: `Currently Active Comparison Set (${state.visibleRuns.size} selected)`,
          scales: Array.from(new Set(selRuns.map(r => r.scaleBracket).filter(Boolean))),
          hasLive: selRuns.some(r => r.isActive),
          hasBest: selRuns.some(r => r.name === bestName),
          bestBpb: selRuns.reduce((m, r) => (r.bestValBpb != null && r.bestValBpb < m ? r.bestValBpb : m), Infinity),
          runs: selRuns,
          allGroupNames: Array.from(state.visibleRuns)
        }] : [];
      }

      if (state.selectorMode === "scale") {
        const scaleMeta = [
          { id: "d16", label: "d16", title: "235M Scale Bracket (d_model ≥ 1024)" },
          { id: "d12", label: "d12", title: "110M Scale Bracket (d_model = 768)" },
          { id: "d8",  label: "d8",  title: "Sub-100M Scale Bracket (47M & 64M, d_model ≤ 640)" }
        ];
        const groups = [];
        scaleMeta.forEach(sm => {
          const allInScale = DATA.runs.filter(r => r.scaleBracket === sm.id);
          if (!allInScale.length) return;
          const matching = allInScale
            .filter(r => runMatchesSearchQuery(r, qLow))
            .sort((a, b) => {
              if (Boolean(a.isActive) !== Boolean(b.isActive)) return a.isActive ? -1 : 1;
              if ((b.prNum || 0) !== (a.prNum || 0)) return (b.prNum || 0) - (a.prNum || 0);
              return (a.bestValBpb ?? 999) - (b.bestValBpb ?? 999);
            });
          if (!matching.length) return;
          groups.push({
            key: `scale_${sm.id}`,
            badge: sm.label,
            title: sm.title,
            scales: [sm.id],
            hasLive: allInScale.some(r => r.isActive),
            hasBest: allInScale.some(r => r.name === bestName),
            bestBpb: allInScale.reduce((m, r) => (r.bestValBpb != null && r.bestValBpb < m ? r.bestValBpb : m), Infinity),
            runs: matching,
            allGroupNames: allInScale.map(r => r.name)
          });
        });
        return groups;
      }

      // Default: `By PR (Newest)` — Live PRs pinned first, then descending PR number, then Unregistered
      const byGrp = new Map();
      DATA.runs.forEach(r => {
        const gKey = (r.prGroup && r.prGroup !== "Unregistered") ? r.prGroup : "Unregistered";
        if (!byGrp.has(gKey)) {
          byGrp.set(gKey, {
            key: `pr_${gKey}`,
            prGroup: gKey,
            prNum: r.prNum || 0,
            title: r.prTitle || (gKey === "Unregistered" ? "Unregistered / Scratch Runs" : ""),
            allRuns: []
          });
        }
        const g = byGrp.get(gKey);
        if (!g.title && r.prTitle) g.title = r.prTitle;
        if ((r.prNum || 0) > g.prNum) g.prNum = r.prNum;
        g.allRuns.push(r);
      });

      const out = [];
      byGrp.forEach(g => {
        const matching = sortRunsWithinPrGroup(g.allRuns.filter(r => runMatchesSearchQuery(r, qLow)));
        if (!matching.length) return;
        const scaleOrder = ["d16", "d12", "d8"];
        const scales = scaleOrder.filter(sc => g.allRuns.some(r => r.scaleBracket === sc));
        out.push({
          key: g.key,
          badge: g.prGroup,
          prNum: g.prNum,
          title: g.title,
          scales,
          hasLive: g.allRuns.some(r => r.isActive),
          hasBest: g.allRuns.some(r => r.name === bestName),
          bestBpb: g.allRuns.reduce((m, r) => (r.bestValBpb != null && r.bestValBpb < m ? r.bestValBpb : m), Infinity),
          runs: matching,
          allGroupNames: g.allRuns.map(r => r.name)
        });
      });

      out.sort((a, b) => {
        if (a.hasLive !== b.hasLive) return a.hasLive ? -1 : 1;
        const aReg = a.prNum > 0 ? 2 : (a.badge === "SFT" ? 1 : 0);
        const bReg = b.prNum > 0 ? 2 : (b.badge === "SFT" ? 1 : 0);
        if (aReg !== bReg) return bReg - aReg;
        if (a.prNum !== b.prNum) return b.prNum - a.prNum;
        return a.badge.localeCompare(b.badge);
      });
      return out;
    }

    function renderRunChipHtml(r) {
      const on = state.visibleRuns.has(r.name);
      const col = runColor(r);
      const isStar = r.name === state.anchorRun;
      const dotStyle = on ? `background:${col};` : `background:transparent;border:1.5px solid ${col};`;
      const prHtml = prBadgeHtml(r);
      const chainHtml = lineageIconHtml(r);
      const bpbHtml = r.bestValBpb != null ? `<span class="chip-bpb mono">${r.bestValBpb.toFixed(4)}</span>` : "";
      const liveHtml = r.isActive ? `<span class="live-badge">● LIVE</span>` : "";
      const tipParts = [
        runPrLabel(r) ? `[${runPrLabel(r)}] ${r.name}` : r.name,
        r.prTitle ? r.prTitle : "",
        r.bestValBpb != null ? `Best val_bpb: ${r.bestValBpb.toFixed(5)} @ step ${(r.bestValBpbStep || 0).toLocaleString()}` : "",
        `Horizon: ${(r.startStep || 0).toLocaleString()} → ${(r.latestStep || 0).toLocaleString()} / ${(r.maxSteps || 0).toLocaleString()} steps (${r.scaleBracket || ""})`,
        r.parentRun ? `Resumed from: ${r.parentRun} @ step ${(r.startStep || 0).toLocaleString()}` : "",
        "Click to toggle · Shift/Alt+Click to solo · ★ sets reference"
      ].filter(Boolean).join("\n");

      return `<div class="run-chip ${on ? "on" : "off"}" data-run="${esc(r.name)}" style="${on ? "border-color:" + col : ""}" title="${esc(tipParts)}">
        <span class="run-dot" style="${dotStyle}"></span>${prHtml}<span class="mono chip-name">${esc(shortRunChipName(r.name))}</span>${chainHtml}${bpbHtml}${liveHtml}<button type="button" class="chip-star ${isStar ? "on" : ""}" data-chip-star="${esc(r.name)}" title="Set ${esc(r.name)} as ★ Gold Reference">★</button>
      </div>`;
    }

    function renderSelectorGroupsList() {
      const pills = document.getElementById("run-pills");
      const groups = buildSelectorGroups();
      const qTrim = (state.runSearch || "").trim();
      const clearBtn = document.getElementById("run-filter-clear");
      clearBtn.style.display = qTrim ? "block" : "none";

      const matchRunCount = groups.reduce((acc, g) => acc + g.runs.length, 0);
      document.getElementById("selector-count-badge").textContent = qTrim
        ? `Selected: ${state.visibleRuns.size} / ${DATA.runs.length} runs (${matchRunCount} match)`
        : `Selected: ${state.visibleRuns.size} / ${DATA.runs.length} runs`;

      const allFolded = groups.length > 0 && groups.every(g => state.collapsedGroups.has(g.key));
      document.getElementById("toggle-all-pr-groups-btn").textContent = allFolded ? "Unfold Groups" : "Fold Groups";

      document.querySelectorAll("#run-group-mode-btns button[data-gmode]").forEach(btn => {
        btn.classList.toggle("active", btn.dataset.gmode === state.selectorMode);
      });

      if (!groups.length) {
        const msg = state.selectorMode === "selected" && state.visibleRuns.size === 0
          ? 'No runs currently selected — click <strong>🏆 Best Flagship</strong> above or switch to <strong>By PR (Newest)</strong>.'
          : `No PR groups or runs match <code>${esc(qTrim)}</code>.`;
        pills.innerHTML = `<div class="sub" style="padding:14px;text-align:center;background:var(--surface-2);border-radius:8px;border:1px dashed var(--border);">${msg}</div>`;
        return;
      }

      pills.innerHTML = groups.map(g => {
        const targetNames = qTrim ? g.runs.map(r => r.name) : g.allGroupNames;
        const selCnt = targetNames.filter(n => state.visibleRuns.has(n)).length;
        const totCnt = targetNames.length;
        const allOn = totCnt > 0 && selCnt === totCnt;
        const someOn = selCnt > 0 && !allOn;
        const cbxChar = allOn ? "☑" : (someOn ? "▣" : "☐");
        const cbxCls = allOn ? "checked" : (someOn ? "partial" : "");
        const folded = !qTrim && state.selectorMode !== "selected" && state.collapsedGroups.has(g.key);
        const scaleBadges = g.scales.map(sc => `<span class="scale-tag mono">${esc(sc)}</span>`).join("");
        const liveTag = g.hasLive ? ' <span class="live-badge">● LIVE</span>' : "";
        const bestTag = g.hasBest ? ' <span title="Contains #1 Overall Best Flagship">🏆</span>' : "";
        const bpbMeta = Number.isFinite(g.bestBpb) ? `<span class="sub mono" style="font-size:11px;">best ${g.bestBpb.toFixed(4)}</span>` : "";
        const encodedNames = esc(JSON.stringify(targetNames));

        return `<div class="pr-group-card ${selCnt > 0 ? "has-selected" : ""} ${g.hasLive ? "has-live" : ""}">
          <div class="pr-group-head">
            <div class="pr-group-head-left">
              <button type="button" class="grp-fold-btn" data-fold-grp="${esc(g.key)}" title="${folded ? "Expand group runs" : "Collapse group runs"}">${folded ? "▸" : "▾"}</button>
              <button type="button" class="grp-check-btn mono" data-grp-names="${encodedNames}" title="Click to toggle all ${totCnt} run(s) in ${esc(g.badge)} · Shift/Alt+Click to solo">
                <span class="grp-cbx ${cbxCls}">${cbxChar}</span>
                <span>${esc(g.badge)}</span>${liveTag}${bestTag}
              </button>
              ${scaleBadges}
              <span class="grp-title" data-grp-title-names="${encodedNames}" title="${esc(g.title || g.badge)} — Click to toggle group · Shift/Alt+Click to solo">${esc(g.title)}</span>
            </div>
            <div class="btn-group" style="flex-shrink:0;">
              ${bpbMeta}
              <span class="grp-cnt-pill mono ${selCnt > 0 ? "on" : ""}">${selCnt}/${totCnt}</span>
              <button type="button" class="mini-btn grp-only-btn" data-solo-grp-names="${encodedNames}" title="Select ONLY ${esc(g.badge)} (${totCnt} run${totCnt === 1 ? "" : "s"})">Only</button>
            </div>
          </div>
          ${folded ? "" : `<div class="pr-group-runs">${g.runs.map(renderRunChipHtml).join("")}</div>`}
        </div>`;
      }).join("");

      pills.querySelectorAll("button[data-fold-grp]").forEach(btn => {
        btn.addEventListener("click", () => {
          const k = btn.dataset.foldGrp;
          if (state.collapsedGroups.has(k)) state.collapsedGroups.delete(k);
          else state.collapsedGroups.add(k);
          savePersistedState();
          renderSelectorGroupsList();
        });
      });
      pills.querySelectorAll("button[data-grp-names]").forEach(btn => {
        btn.addEventListener("click", ev => {
          const names = JSON.parse(btn.dataset.grpNames || "[]");
          toggleRunGroup(names, ev.shiftKey || ev.altKey || ev.metaKey);
        });
      });
      pills.querySelectorAll("span[data-grp-title-names]").forEach(sp => {
        sp.addEventListener("click", ev => {
          const names = JSON.parse(sp.dataset.grpTitleNames || "[]");
          toggleRunGroup(names, ev.shiftKey || ev.altKey || ev.metaKey);
        });
      });
      pills.querySelectorAll("button[data-solo-grp-names]").forEach(btn => {
        btn.addEventListener("click", () => {
          const names = JSON.parse(btn.dataset.soloGrpNames || "[]");
          toggleRunGroup(names, true);
        });
      });
      pills.querySelectorAll("button[data-chip-star]").forEach(btn => {
        btn.addEventListener("click", ev => {
          ev.stopPropagation();
          const rName = btn.dataset.chipStar;
          state.anchorRun = rName;
          state.visibleRuns.add(rName);
          savePersistedState();
          syncControlsFromState();
          renderAll();
        });
      });
      pills.querySelectorAll(".run-chip[data-run]").forEach(chip => {
        chip.addEventListener("click", ev => {
          toggleRun(chip.dataset.run, ev.shiftKey || ev.altKey || ev.metaKey);
        });
      });
    }

    function renderHeaderAndPills() {
      document.getElementById("gen-time").textContent = DATA.generatedAt;
      document.getElementById("run-count-lbl").textContent =
        `${state.visibleRuns.size}/${DATA.runs.length} runs · ${DATA.prompts.length} canary probes`;
      document.getElementById("show-all-runs-btn").textContent = `All (${DATA.runs.length})`;

      const missingLin = missingLineageNames();
      const linBtn = document.getElementById("add-lineage-btn");
      linBtn.disabled = missingLin.length === 0;
      linBtn.textContent = missingLin.length > 0 ? `⛓ +Lineage (+${missingLin.length})` : "⛓ +Lineage";
      linBtn.classList.toggle("is-zoomed", missingLin.length > 0);

      const sortedForAnchor = [...DATA.runs].sort((a, b) => {
        if (Boolean(a.isActive) !== Boolean(b.isActive)) return a.isActive ? -1 : 1;
        if ((b.prNum || 0) !== (a.prNum || 0)) return (b.prNum || 0) - (a.prNum || 0);
        return a.name.localeCompare(b.name);
      });
      const sel = document.getElementById("anchor-select");
      sel.innerHTML = sortedForAnchor.map(r => {
        const pTag = runPrLabel(r) ? `[${runPrLabel(r)}] ` : "";
        return `<option value="${esc(r.name)}" ${r.name === state.anchorRun ? "selected" : ""}>★ ${esc(pTag + r.name)}</option>`;
      }).join("");

      const drawer = document.getElementById("run-selector-drawer");
      drawer.style.display = state.showPillsDrawer ? "flex" : "none";
      document.getElementById("toggle-pills-drawer").textContent =
        state.showPillsDrawer
          ? `Selector (${state.visibleRuns.size}/${DATA.runs.length}) ▴`
          : `Selector (${state.visibleRuns.size}/${DATA.runs.length}) ▾`;

      const searchEl = document.getElementById("run-filter-search");
      if (searchEl.value !== state.runSearch) searchEl.value = state.runSearch;

      if (state.showPillsDrawer) {
        renderSelectorGroupsList();
      }

      document.querySelectorAll("#run-preset-group button[data-rpreset]").forEach(btn => {
        const p = btn.dataset.rpreset;
        if (p === "invert") { btn.classList.remove("active"); return; }
        if (p === "clear") { btn.classList.toggle("active", state.visibleRuns.size === 0); return; }
        const target = computePresetSet(p);
        const match = target.length > 0 && target.length === state.visibleRuns.size && target.every(n => state.visibleRuns.has(n));
        btn.classList.toggle("active", match);
      });
    }

    function isCoreV2Mode() {
      return state.coreMetricMode === "v2";
    }

    function activeCoreModeLabel() {
      return isCoreV2Mode() ? "COREv2" : "COREnc";
    }

    function activeGpt2TierThresholds() {
      if (isCoreV2Mode()) {
        return {
          small: DATA.gpt2CoreV2Ref ?? 0.1102,
          medium: DATA.gpt2MediumCoreV2Ref ?? 0.1897,
          large: DATA.gpt2LargeCoreV2Ref ?? 0.2171,
          xl: DATA.gpt2XlCoreV2Ref ?? 0.2658
        };
      }
      return {
        small: DATA.gpt2CoreRef ?? 0.1139,
        medium: DATA.gpt2MediumCoreRef ?? 0.1849,
        large: DATA.gpt2LargeCoreRef ?? 0.2146,
        xl: DATA.gpt2XlCoreRef ?? 0.2565
      };
    }

    function getRefCoreNcMetric(ref) {
      if (!ref) return null;
      return ref.coreNcMetric != null ? ref.coreNcMetric : (ref.coreMetric ?? null);
    }

    function getRefCoreV2Metric(ref) {
      if (!ref) return null;
      return ref.coreV2Metric != null ? ref.coreV2Metric : null;
    }

    function getRefActiveCoreMetric(ref) {
      return isCoreV2Mode() ? getRefCoreV2Metric(ref) : getRefCoreNcMetric(ref);
    }

    function getRefActiveTaskMap(ref) {
      if (!ref) return {};
      return (isCoreV2Mode() && ref.v2Tasks) ? ref.v2Tasks : (ref.tasks || {});
    }

    function getRunBestCoreNc(r) {
      if (!r) return null;
      if (r.bestCoreNcMetric != null) return r.bestCoreNcMetric;
      return r.isSft ? null : (r.bestCoreMetric ?? null);
    }

    function getRunActiveBestCore(r) {
      if (!r) return null;
      if (isCoreV2Mode()) {
        return r.bestCoreV2Metric != null ? r.bestCoreV2Metric : null;
      }
      return r.bestCoreNcMetric != null ? r.bestCoreNcMetric : (r.bestCoreMetric ?? null);
    }

    function getEvalCoreNcMetric(ev) {
      if (!ev) return null;
      if (ev.coreNcMetric != null) return ev.coreNcMetric;
      return ev.isChatCore ? null : (ev.coreMetric ?? null);
    }

    function getEvalActiveCoreMetric(ev) {
      if (!ev) return null;
      if (isCoreV2Mode()) {
        return ev.coreV2Metric != null ? ev.coreV2Metric : null;
      }
      return ev.coreNcMetric != null ? ev.coreNcMetric : (ev.coreMetric ?? null);
    }

    function getEvalActiveTaskMap(ev) {
      if (!ev) return null;
      if (isCoreV2Mode()) {
        return (ev.hasCoreV2 && ev.coreV2Centered && Object.keys(ev.coreV2Centered).length > 0)
          ? ev.coreV2Centered
          : null;
      }
      return (ev.coreCentered && Object.keys(ev.coreCentered).length > 0)
        ? ev.coreCentered
        : null;
    }

    function setCoreMetricMode(mode, explicit = true) {
      if (mode !== "v2" && mode !== "nc") return;
      state.coreMetricMode = mode;
      state.coreMetricModeExplicit = Boolean(explicit);
      state.zoomState.zoomYCap = null;
      savePersistedState();
      syncControlsFromState();
      renderVisibleModules();
    }

    function renderLeaderboard() {
      const tbl = document.getElementById("leaderboard-table");
      const anchor = getAnchorRun();
      document.getElementById("lb-anchor-lbl").textContent =
        anchor ? `(Δ measured vs ★ ${anchor.name}${anchor.bestValBpb != null ? " = " + anchor.bestValBpb.toFixed(4) + " bpb" : ""})` : "";

      const v2Mode = isCoreV2Mode();
      const coreColHdr = v2Mode ? "Best COREv2" : "Best COREnc";
      const tiers = activeGpt2TierThresholds();

      const vis = visibleRuns();
      const rows = vis.map(r => {
        const dBpb = (r.bestValBpb != null && anchor && anchor.bestValBpb != null)
          ? (r.bestValBpb - anchor.bestValBpb)
          : null;
        return { r, dBpb };
      });

      rows.sort((a, b) => {
        let cmp = 0;
        const ra = a.r, rb = b.r;
        if (state.sortBy === "bpb") cmp = (ra.bestValBpb ?? 999) - (rb.bestValBpb ?? 999);
        else if (state.sortBy === "delta") cmp = (a.dBpb ?? 999) - (b.dBpb ?? 999);
        else if (state.sortBy === "loss") cmp = (ra.bestValLoss ?? 999) - (rb.bestValLoss ?? 999);
        else if (state.sortBy === "core") cmp = (getRunActiveBestCore(rb) ?? -9) - (getRunActiveBestCore(ra) ?? -9);
        else if (state.sortBy === "canary") cmp = (rb.bestCanaryPct ?? -9) - (ra.bestCanaryPct ?? -9);
        else if (state.sortBy === "step") cmp = rb.latestStep - ra.latestStep;
        else if (state.sortBy === "speed") cmp = (rb.meanTokPerSec || 0) - (ra.meanTokPerSec || 0);
        else if (state.sortBy === "params") cmp = (rb.estParams || 0) - (ra.estParams || 0);
        else if (state.sortBy === "pr") cmp = ((rb.prNum || 0) - (ra.prNum || 0)) || (ra.prId || "").localeCompare(rb.prId || "");
        else cmp = ra.name.localeCompare(rb.name);
        return state.sortAsc ? cmp : -cmp;
      });

      const arrow = col => state.sortBy === col ? (state.sortAsc ? " ▴" : " ▾") : "";

      const trs = rows.length ? rows.map(({ r, dBpb }) => {
        const col = runColor(r);
        const isAnc = Boolean(anchor && r.name === anchor.name);
        const pct = Math.min(100, (100 * r.latestStep / Math.max(1, r.maxSteps))).toFixed(0);
        let dHtml = "—";
        if (isAnc) dHtml = '<span class="sub mono" style="color:var(--run-star);font-weight:600;">★ reference</span>';
        else if (dBpb != null) {
          const cls = dBpb < -0.0002 ? "delta-good" : (dBpb > 0.0002 ? "delta-bad" : "sub");
          dHtml = `<span class="mono ${cls}">${dBpb >= 0 ? "+" : ""}${dBpb.toFixed(4)}</span>`;
        }

        const activeCoreVal = getRunActiveBestCore(r);
        const ncFallbackVal = getRunBestCoreNc(r);
        let coreTierTag = "";
        if (activeCoreVal != null && !(r.isSft && !v2Mode && r.bestCoreNcMetric == null)) {
          if (activeCoreVal >= tiers.xl) coreTierTag = ` <span class="badge-hit" title="Surpasses GPT-2 XL 1.5B (${tiers.xl.toFixed(4)})">≥1.5B</span>`;
          else if (activeCoreVal >= tiers.large) coreTierTag = ` <span class="badge-hit" title="Surpasses GPT-2 Large 774M (${tiers.large.toFixed(4)})">≥774M</span>`;
          else if (activeCoreVal >= tiers.medium) coreTierTag = ` <span class="badge-hit" title="Surpasses GPT-2 Medium 355M (${tiers.medium.toFixed(4)})">≥355M</span>`;
          else if (activeCoreVal >= tiers.small) coreTierTag = ` <span class="badge-hit" title="Surpasses OpenAI GPT-2 124M (${tiers.small.toFixed(4)})">&gt;GPT2-124M</span>`;
        }

        let coreCellHtml = "—";
        if (activeCoreVal != null) {
          const dualTip = (v2Mode && ncFallbackVal != null)
            ? ` title="COREv2: ${activeCoreVal.toFixed(4)} · COREnc: ${ncFallbackVal.toFixed(4)}"`
            : ((!v2Mode && r.bestCoreV2Metric != null)
                ? ` title="COREnc: ${activeCoreVal.toFixed(4)} · COREv2: ${r.bestCoreV2Metric.toFixed(4)}"`
                : "");
          const sftLbl = (r.isSft && !v2Mode && r.bestCoreNcMetric == null) ? ' <span class="sub">ChatCORE</span>' : "";
          coreCellHtml = `<strong${dualTip}>${activeCoreVal.toFixed(4)}</strong>${sftLbl}${coreTierTag}`;
        } else if (v2Mode && ncFallbackVal != null) {
          coreCellHtml = `<span class="sub" title="${esc(UNBACKFILLED_CORE_V2_TIP)}">— (COREnc: ${ncFallbackVal.toFixed(4)})</span>`;
        } else if (v2Mode && r.isSft && r.bestCoreMetric != null) {
          coreCellHtml = `<span class="sub" title="SFT ChatCORE metric; switch to COREnc or run base CORE backfill">— (ChatCORE: ${r.bestCoreMetric.toFixed(4)})</span>`;
        }

        return `<tr>
          <td style="white-space:nowrap;">
            <button type="button" class="star-btn ${isAnc ? "on" : ""}" data-star="${esc(r.name)}" title="Set ${esc(r.name)} as ★ Reference">★</button>
            <span class="run-dot" style="background:${col};margin:0 5px;"></span>
            ${prBadgeHtml(r)}
            <strong style="margin-left:3px;">${esc(r.name)}</strong>
            ${lineageIconHtml(r)}
            ${r.isActive ? ' <span class="live-badge">● LIVE</span>' : ""}
          </td>
          <td class="mono sub" style="font-size:11.5px;">
            <span class="scale-tag">${esc(fmtParamsBadge(r))}</span> ${esc(r.archDesc)}
          </td>
          <td style="min-width:145px;">
            <div class="mono" style="font-size:11.5px;">${r.latestStep.toLocaleString()}/${r.maxSteps.toLocaleString()} (${pct}%) &middot; ${fmtTokens(r.latestTokens)}</div>
            <div class="progress-track" style="margin:4px 0 0 0;height:5px;"><div class="progress-bar" style="width:${pct}%;background:${col};"></div></div>
          </td>
          <td class="mono">${r.bestValBpb != null ? `<strong>${r.bestValBpb.toFixed(4)}</strong> <span class="sub">@${r.bestValBpbStep >= 1000 ? (r.bestValBpbStep / 1000).toFixed(r.bestValBpbStep % 1000 === 0 ? 0 : 1) + "k" : r.bestValBpbStep}</span>` : "—"}</td>
          <td>${dHtml}</td>
          <td class="mono">${r.bestValLoss != null ? r.bestValLoss.toFixed(4) : "—"}</td>
          <td class="mono">${coreCellHtml}</td>
          <td class="mono">${r.bestCanaryPct != null ? r.bestCanaryPct.toFixed(1) + "%" : "—"}</td>
          <td class="mono sub" style="white-space:nowrap;">${r.meanTokPerSec > 0 ? Math.round(r.meanTokPerSec / 1000) + "k/s (" + r.meanMfuPct.toFixed(1) + "%)" : "—"}</td>
          <td style="white-space:nowrap;">
            <button type="button" class="mini-btn" data-solo-run="${esc(r.name)}">Solo</button>
            ${vis.length > 1 ? `<button type="button" class="mini-btn" data-hide-run="${esc(r.name)}">Hide</button>` : ""}
          </td>
        </tr>`;
      }).join("") : `<tr><td colspan="10" class="sub" style="text-align:center;padding:18px;">No runs currently selected — pick a PR group or preset above.</td></tr>`;

      tbl.innerHTML = `<thead><tr>
        <th class="sortable-th" data-sort="name">Run${arrow("name")} <span class="sub" data-sort-pr="pr" title="Sort by PR number">(PR${arrow("pr")})</span></th>
        <th class="sortable-th" data-sort="params">Architecture${arrow("params")}</th>
        <th class="sortable-th" data-sort="step">Progress &amp; Tokens${arrow("step")}</th>
        <th class="sortable-th" data-sort="bpb">Best val_bpb${arrow("bpb")}</th>
        <th class="sortable-th" data-sort="delta">Δ bpb${arrow("delta")}</th>
        <th class="sortable-th" data-sort="loss">Best val_loss${arrow("loss")}</th>
        <th class="sortable-th" data-sort="core" title="Sorted by active ${esc(activeCoreModeLabel())} mode (toggle COREv2 / COREnc in Panel 2 or Tab 2)">${esc(coreColHdr)}${arrow("core")}</th>
        <th class="sortable-th" data-sort="canary">Canary %${arrow("canary")}</th>
        <th class="sortable-th" data-sort="speed">Speed (MFU)${arrow("speed")}</th>
        <th>Actions</th>
      </tr></thead><tbody>${trs}</tbody>`;

      tbl.querySelectorAll("th[data-sort]").forEach(th => {
        th.addEventListener("click", ev => {
          const isPrClick = ev.target && ev.target.dataset && ev.target.dataset.sortPr === "pr";
          const col = isPrClick ? "pr" : th.dataset.sort;
          if (state.sortBy === col) state.sortAsc = !state.sortAsc;
          else {
            state.sortBy = col;
            state.sortAsc = ["bpb", "delta", "loss", "name"].includes(col);
          }
          savePersistedState();
          renderLeaderboard();
        });
      });
      tbl.querySelectorAll("button[data-star]").forEach(b => {
        b.addEventListener("click", () => {
          state.anchorRun = b.dataset.star;
          savePersistedState();
          renderAll();
        });
      });
      tbl.querySelectorAll("button[data-solo-run]").forEach(b => {
        b.addEventListener("click", () => toggleRun(b.dataset.soloRun, true));
      });
      tbl.querySelectorAll("button[data-hide-run]").forEach(b => {
        b.addEventListener("click", () => toggleRun(b.dataset.hideRun, false));
      });
    }

    function renderCards() {
      const grid = document.getElementById("run-cards");
      document.getElementById("toggle-cards-btn").textContent = state.showCards ? "Hide Cards" : "Show Cards";
      if (!state.showCards) {
        grid.style.display = "none";
        return;
      }
      grid.style.display = "grid";
      const runs = orderedVisibleRuns();
      grid.innerHTML = runs.map(r => {
        const col = runColor(r);
        const isStar = r.name === state.anchorRun;
        const pct = Math.min(100, (100 * r.latestStep / Math.max(1, r.maxSteps))).toFixed(1);
        const badges = (r.featureTags || []).map(t =>
          `<span class="feat-pill ${esc(t.tone || "muted")}" title="${esc(t.tip || t.label)}">${esc(t.label)}</span>`
        ).join("");
        const bpb = r.bestValBpb != null ? `${r.bestValBpb.toFixed(4)} (@${r.bestValBpbStep})` : "—";
        const nll = r.bestValLoss != null ? `${r.bestValLoss.toFixed(4)} (@${r.bestValLossStep})` : "—";
        const cardCoreVal = getRunActiveBestCore(r);
        const cardNcVal = getRunBestCoreNc(r);
        const cardCoreLbl = `Best ${activeCoreModeLabel()}`;
        const core = cardCoreVal != null
          ? `${cardCoreVal.toFixed(4)} (${(cardCoreVal * 100).toFixed(1)}%)`
          : ((isCoreV2Mode() && cardNcVal != null) ? `— (COREnc: ${cardNcVal.toFixed(4)})` : "—");
        const coreTipAttr = (cardCoreVal == null && isCoreV2Mode() && cardNcVal != null)
          ? ` title="${esc(UNBACKFILLED_CORE_V2_TIP)}"`
          : "";
        const can = r.bestCanaryPct != null ? `${r.bestCanaryPct.toFixed(1)}% (@${r.bestCanaryStep})` : "—";
        const spd = r.meanTokPerSec > 0 ? `${Math.round(r.meanTokPerSec).toLocaleString()} tok/s` : "—";
        const mfu = r.meanMfuPct > 0 ? `${r.meanMfuPct.toFixed(1)}% (${fmtTokens(r.latestTokens)})` : fmtTokens(r.latestTokens);
        return `<div class="card ${isStar ? "is-star-card" : ""}">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
            <div style="font-weight:700;font-size:14px;min-width:0;overflow-wrap:anywhere;display:flex;align-items:center;gap:5px;flex-wrap:wrap;">
              <span class="run-dot" style="background:${col};"></span>${isStar ? '<span style="color:var(--run-star)">★</span>' : ""}${prBadgeHtml(r)}<span>${esc(r.name)}</span>${lineageIconHtml(r)}
              ${r.isActive ? '<span class="live-badge">● LIVE</span>' : ""}
            </div>
            <div class="btn-group" style="flex-shrink:0;">
              <span class="mono sub">${r.latestStep.toLocaleString()}/${r.maxSteps.toLocaleString()}</span>
              ${runs.length > 1 ? `<button type="button" class="mini-btn" data-card-hide="${esc(r.name)}">Hide</button>` : ""}
            </div>
          </div>
          <div class="feat-tags">${badges}</div>
          <div class="mono sub" style="margin-top:5px;">${esc(r.archDesc)}</div>
          <div class="mono sub">${esc(r.optimizerDesc)}</div>
          <div class="progress-track"><div class="progress-bar" style="width:${pct}%;background:${col};"></div></div>
          <div class="stat-grid">
            <div class="stat-box"><span class="stat-label">Best val_bpb</span><span class="stat-val mono">${esc(bpb)}</span></div>
            <div class="stat-box"><span class="stat-label">Best val_loss</span><span class="stat-val mono">${esc(nll)}</span></div>
            <div class="stat-box"${coreTipAttr}><span class="stat-label">${esc(cardCoreLbl)}</span><span class="stat-val mono">${esc(core)}</span></div>
            <div class="stat-box"><span class="stat-label">Canary Mastery</span><span class="stat-val mono">${esc(can)}</span></div>
            <div class="stat-box"><span class="stat-label">Avg Throughput</span><span class="stat-val mono">${esc(spd)}</span></div>
            <div class="stat-box"><span class="stat-label">MFU (Tokens)</span><span class="stat-val mono">${esc(mfu)}</span></div>
          </div>
        </div>`;
      }).join("");
      grid.querySelectorAll("button[data-card-hide]").forEach(btn => {
        btn.addEventListener("click", () => toggleRun(btn.dataset.cardHide, false));
      });
    }

    /* Interactive 2D Box-Zoom / Cursor-Wheel / Shift+Drag Pan SVG Chart Engine */
    const chartControllers = {};

    function isChartZoomed() {
      const z = state.zoomState;
      return Boolean(z.zoomX || z.zoomYBpb || z.zoomYCap || z.zoomYTelem || z.zoomYNll);
    }

    function resetChartZoom() {
      state.zoomState = {
        zoomX: null,
        zoomXAxis: state.xAxis,
        zoomYBpb: null,
        zoomYCap: null,
        zoomYTelem: null,
        zoomYNll: null
      };
      state.xWinPreset = "full";
      savePersistedState();
      syncControlsFromState();
      renderCharts();
    }

    function getRunChartEvalItems(r) {
      if (!r) return [];
      const own = Object.values(r.evals || {})
        .sort((a, b) => a.step - b.step)
        .map(ev => ({ ev, segRun: r, x: pointX(ev, r) }));
      if (!state.stitchLineage || !Array.isArray(r.lineageChain) || r.lineageChain.length <= 1) {
        return own;
      }
      const merged = [...own];
      let minSeenStep = own.length ? own[0].ev.step : Infinity;
      for (let i = r.lineageChain.length - 2; i >= 0; i--) {
        const ancName = r.lineageChain[i];
        if (state.visibleRuns.has(ancName)) break;
        const ancRun = RUN_BY_NAME[ancName];
        if (!ancRun) continue;
        const seg = Object.values(ancRun.evals || {})
          .filter(ev => ev.step < minSeenStep)
          .sort((a, b) => a.step - b.step)
          .map(ev => ({ ev, segRun: ancRun, x: pointX(ev, ancRun) }));
        if (seg.length) {
          minSeenStep = Math.min(minSeenStep, seg[0].ev.step);
          merged.unshift(...seg);
        }
      }
      return merged.sort((a, b) => a.x - b.x || a.ev.step - b.ev.step);
    }

    function getRunChartTrainItems(r) {
      if (!r) return [];
      const own = (r.trainPoints || [])
        .slice()
        .sort((a, b) => a.step - b.step)
        .map(pt => ({ pt, segRun: r, x: pointX(pt, r) }));
      if (!state.stitchLineage || !Array.isArray(r.lineageChain) || r.lineageChain.length <= 1) {
        return own;
      }
      const merged = [...own];
      let minSeenStep = own.length ? own[0].pt.step : Infinity;
      for (let i = r.lineageChain.length - 2; i >= 0; i--) {
        const ancName = r.lineageChain[i];
        if (state.visibleRuns.has(ancName)) break;
        const ancRun = RUN_BY_NAME[ancName];
        if (!ancRun) continue;
        const seg = (ancRun.trainPoints || [])
          .filter(pt => pt.step < minSeenStep)
          .sort((a, b) => a.step - b.step)
          .map(pt => ({ pt, segRun: ancRun, x: pointX(pt, ancRun) }));
        if (seg.length) {
          minSeenStep = Math.min(minSeenStep, seg[0].pt.step);
          merged.unshift(...seg);
        }
      }
      return merged.sort((a, b) => a.x - b.x || a.pt.step - b.pt.step);
    }

    function computeXWindowDomain(preset) {
      const runs = visibleRuns();
      const perRunPts = runs.map(r => ({
        r,
        pts: getRunChartEvalItems(r).map(it => ({ step: it.ev.step, x: it.x, active: r.isActive }))
      })).filter(entry => entry.pts.length > 0);
      const allEvalPts = perRunPts.flatMap(entry => entry.pts);
      if (!allEvalPts.length) return null;

      if (preset === "overlap") {
        if (perRunPts.length >= 2) {
          const runMins = perRunPts.map(entry => Math.min(...entry.pts.map(p => p.x)));
          const runMaxs = perRunPts.map(entry => Math.max(...entry.pts.map(p => p.x)));
          const sharedMin = Math.max(...runMins);
          const sharedMax = Math.min(...runMaxs);
          if (sharedMax > sharedMin) {
            const startX = state.xAxis === "step" ? Math.min(sharedMin, 500) : Math.min(sharedMin, sharedMax * 0.02);
            const pad = Math.max(state.xAxis === "step" ? 5 : 0.5, (sharedMax - startX) * 0.06);
            return [Math.max(0, startX), sharedMax + pad];
          }
          const shortestMax = Math.min(...runMaxs);
          const pad = Math.max(state.xAxis === "step" ? 5 : 0.5, shortestMax * 0.06);
          return [0, shortestMax + pad];
        }
      }

      let subset = [];
      if (state.xAxis === "tokens") {
        if (preset === "6k") subset = allEvalPts.filter(p => p.x <= 205);
        else if (preset === "26k") subset = allEvalPts.filter(p => p.x <= 1050);
        else if (preset === "cont20k") subset = allEvalPts.filter(p => p.x >= 650);
      } else if (state.xAxis === "flops") {
        if (preset === "6k") subset = allEvalPts.filter(p => p.x <= 300);
        else if (preset === "26k") subset = allEvalPts.filter(p => p.x <= 1500);
        else if (preset === "cont20k") subset = allEvalPts.filter(p => p.x >= 1000);
      } else {
        if (preset === "6k") subset = allEvalPts.filter(p => p.step <= 6200);
        else if (preset === "26k") subset = allEvalPts.filter(p => p.step <= 26500);
        else if (preset === "cont20k") subset = allEvalPts.filter(p => p.step >= 20000);
      }
      if (preset === "live") {
        // Fit to live tip without dragging down to 0 if only un-stitched or active segments requested
        const activeOwnPts = runs
          .filter(r => r.isActive)
          .flatMap(r => Object.values(r.evals || {}).map(e => ({ step: e.step, x: pointX(e, r) })));
        subset = activeOwnPts.length ? activeOwnPts : allEvalPts;
      }

      if (!subset.length) {
        if (state.xAxis === "tokens") {
          if (preset === "6k") return [0, 205];
          if (preset === "26k") return [0, 1050];
          if (preset === "cont20k") return [650, Math.max(2000, ...allEvalPts.map(p => p.x))];
        } else if (state.xAxis === "flops") {
          if (preset === "6k") return [0, 300];
          if (preset === "26k") return [0, 1500];
          if (preset === "cont20k") return [1000, Math.max(3000, ...allEvalPts.map(p => p.x))];
        } else {
          if (preset === "6k") return [0, 6200];
          if (preset === "26k") return [0, 26500];
          if (preset === "cont20k") return [20000, Math.max(60000, ...allEvalPts.map(p => p.x))];
        }
        return null;
      }
      let minX = Math.min(...subset.map(p => p.x));
      let maxX = Math.max(...subset.map(p => p.x));
      if (preset !== "cont20k" && preset !== "live") {
        if (state.xAxis === "step") minX = Math.min(minX, 500);
        else minX = 0;
      }
      if (maxX <= minX) maxX = minX + (state.xAxis === "step" ? 1000 : 1);
      const pad = (maxX - minX) * 0.03;
      return [minX, maxX + pad];
    }

    function refreshPresetZoomX() {
      if (state.xWinPreset === "full") {
        state.zoomState.zoomX = null;
        state.zoomState.zoomXAxis = state.xAxis;
        return;
      }
      if (state.xWinPreset !== "custom") {
        const dom = computeXWindowDomain(state.xWinPreset);
        state.zoomState.zoomX = dom;
        state.zoomState.zoomXAxis = state.xAxis;
        if (!dom) state.xWinPreset = "full";
      }
    }

    function applyXWinPreset(preset) {
      state.zoomState.zoomYBpb = null;
      state.zoomState.zoomYCap = null;
      state.zoomState.zoomYTelem = null;
      state.zoomState.zoomYNll = null;
      if (preset === "full") {
        state.zoomState.zoomX = null;
        state.zoomState.zoomXAxis = state.xAxis;
        state.xWinPreset = "full";
      } else {
        state.zoomState.zoomX = computeXWindowDomain(preset);
        state.zoomState.zoomXAxis = state.xAxis;
        state.xWinPreset = state.zoomState.zoomX ? preset : "full";
      }
      savePersistedState();
      syncControlsFromState();
      renderCharts();
    }

    function updateZoomIndicators() {
      const z = state.zoomState;
      const zoomed = isChartZoomed();
      const zSpanX = validRangePair(z.zoomX) ? (z.zoomX[1] - z.zoomX[0]) : null;
      const resetBtn = document.getElementById("reset-zoom-btn");
      if (resetBtn) {
        resetBtn.classList.toggle("is-zoomed", zoomed);
        resetBtn.textContent = z.zoomX
          ? `↺ Reset Zoom (${fmtX(z.zoomX[0], zSpanX)}–${fmtX(z.zoomX[1], zSpanX)})`
          : (zoomed ? "↺ Reset Y-Zoom" : "↺ Reset Zoom");
      }
      const xUnitTag = state.xAxis === "flops"
        ? "[X: FLOPs] · "
        : (state.xAxis === "tokens" ? "[X: Tokens] · " : "");
      const bpbBadge = document.getElementById("bpb-zoom-badge");
      if (bpbBadge) {
        if (z.zoomYBpb) {
          bpbBadge.textContent = `${xUnitTag}2D Zoom (Y: ${z.zoomYBpb[0].toFixed(3)}..${z.zoomYBpb[1].toFixed(3)}) · dblclick reset`;
        } else if (z.zoomX) {
          bpbBadge.textContent = `${xUnitTag}X: ${fmtX(z.zoomX[0], zSpanX)}..${fmtX(z.zoomX[1], zSpanX)} (Auto-Y) · Shift+Drag pan`;
        } else {
          bpbBadge.textContent = `${xUnitTag}Drag box/span or Wheel to zoom`;
        }
      }
      const telemBadge = document.getElementById("telem-zoom-badge");
      if (telemBadge) {
        telemBadge.textContent = xUnitTag
          ? `(${xUnitTag}Synced X-zoom & crosshair)`
          : "(Synced X-zoom & crosshair)";
      }
    }

    function interpSeriesAtX(sortedPts, targetX) {
      if (!sortedPts || !sortedPts.length) return null;
      if (targetX < sortedPts[0].x - 1e-9 || targetX > sortedPts[sortedPts.length - 1].x + 1e-9) {
        return null;
      }
      for (let i = 0; i < sortedPts.length; i++) {
        if (Math.abs(sortedPts[i].x - targetX) < 1e-9) return sortedPts[i].y;
        if (i > 0 && sortedPts[i - 1].x <= targetX && sortedPts[i].x >= targetX) {
          const span = sortedPts[i].x - sortedPts[i - 1].x;
          if (span <= 1e-12) return sortedPts[i].y;
          const t = (targetX - sortedPts[i - 1].x) / span;
          return sortedPts[i - 1].y + t * (sortedPts[i].y - sortedPts[i - 1].y);
        }
      }
      return null;
    }

    const HOVER_BAR_MIN_PX = 34;
    const HOVER_BAR_MAX_PX = 62;
    const DEFAULT_HOVER_HINT_HTML =
      '<span class="sub">Drag on any chart to 2D-box or X-range zoom &middot; Wheel to zoom around cursor &middot; Shift+Drag to pan &middot; Double-click to reset.</span>';
    let lastHoverHtml = DEFAULT_HOVER_HINT_HTML;
    let lockedHoverBarPx = 0;

    function syncHoverBarHeight() {
      const bar = document.getElementById("hover-bar");
      const sec = document.getElementById("sec-overview");
      if (!bar || (sec && sec.style.display === "none")) return;

      const runs = visibleRuns();
      const targetPx = runs.length >= 3 ? 54 : HOVER_BAR_MIN_PX;
      lockedHoverBarPx = targetPx;
      bar.style.height = targetPx + "px";
      bar.style.minHeight = targetPx + "px";
      bar.innerHTML = lastHoverHtml || DEFAULT_HOVER_HINT_HTML;
    }

    function syncChartsCrosshair(dataX, spanX, activeId, cursorSvgX, cursorSvgY) {
      const tolX = Math.max(1e-6, spanX * 0.045);
      Object.entries(chartControllers).forEach(([cid, ctrl]) => {
        const isSrc = cid === activeId;
        ctrl.showCrosshair(
          dataX,
          tolX,
          spanX,
          isSrc ? cursorSvgX : null,
          isSrc ? cursorSvgY : null
        );
      });
      updateHoverBar(dataX, tolX, spanX);
    }

    function hideChartsCrosshair() {
      Object.values(chartControllers).forEach(ctrl => ctrl.hideCrosshair());
    }

    function updateHoverBar(dataX, tolX, spanX) {
      const bar = document.getElementById("hover-bar");
      if (!bar) return;
      const runs = visibleRuns();
      const anchor = getAnchorRun();
      const entries = [];
      runs.forEach(r => {
        const evItems = getRunChartEvalItems(r);
        if (!evItems.length) return;
        let best = null, bestD = Infinity;
        evItems.forEach(it => {
          const d = Math.abs(it.x - dataX);
          if (d < bestD) { bestD = d; best = it; }
        });
        if (best && bestD <= tolX * 2.5) entries.push({ r, ev: best.ev, segRun: best.segRun });
      });
      if (!entries.length) return;
      entries.sort((a, b) => (a.ev.valBpb ?? 999) - (b.ev.valBpb ?? 999));

      let ancBpb = null;
      if (anchor) {
        const aEntry = entries.find(x => x.r.name === anchor.name);
        if (aEntry && aEntry.ev.valBpb != null) ancBpb = aEntry.ev.valBpb;
      }

      const parts = entries.map(({ r, ev, segRun }, idx) => {
        const isStar = anchor && r.name === anchor.name;
        const bits = [];
        if (ev.valBpb != null) {
          let dStr = "";
          if (!isStar && ancBpb != null) {
            const d = ev.valBpb - ancBpb;
            const cls = d < -0.0002 ? "delta-good" : (d > 0.0002 ? "delta-bad" : "sub");
            dStr = ` <span class="${cls}">(${d >= 0 ? "+" : ""}${d.toFixed(4)})</span>`;
          }
          bits.push(`bpb=${ev.valBpb.toFixed(4)}${dStr}`);
        }
        if (ev.valLoss != null) bits.push(`NLL=${ev.valLoss.toFixed(4)}`);
        const activeEvCore = getEvalActiveCoreMetric(ev);
        if (activeEvCore != null) {
          bits.push(`${activeCoreModeLabel()}=${activeEvCore.toFixed(4)}`);
        } else if (isCoreV2Mode() && getEvalCoreNcMetric(ev) != null) {
          bits.push(`COREnc=${getEvalCoreNcMetric(ev).toFixed(4)}`);
        }
        if (ev.canaryPct != null) bits.push(`Can=${ev.canaryPct.toFixed(0)}%`);
        const pTag = runPrLabel(r) ? `[${runPrLabel(r)}] ` : "";
        const segNote = (segRun && segRun.name !== r.name) ? ` ⛓` : "";
        return `<span><span class="sub">#${idx + 1}</span> <span class="run-dot" style="background:${runColor(r)};margin:0 4px;"></span><strong>${isStar ? "★ " : ""}${esc(pTag + r.name)}</strong> <span class="sub">(@${ev.step}${segNote})</span>: ${bits.join(" · ")}</span>`;
      });
      const hoverSpan = (spanX != null && (
        (state.xAxis === "flops" && spanX < 150) ||
        (state.xAxis === "tokens" && spanX < 150) ||
        (state.xAxis === "step" && spanX < 5000)
      )) ? spanX : null;
      lastHoverHtml = `<span style="color:var(--accent);font-weight:700;">@ ${esc(fmtX(dataX, hoverSpan))}:</span> ` + parts.join(" &middot; ");
      bar.innerHTML = lastHoverHtml;

      // Upward-only ratchet guard: never shrink during hover so charts beneath never jump
      const sh = Number(bar.scrollHeight) || 0;
      if (sh > lockedHoverBarPx && lockedHoverBarPx < HOVER_BAR_MAX_PX) {
        lockedHoverBarPx = Math.min(HOVER_BAR_MAX_PX, sh + 2);
        bar.style.height = lockedHoverBarPx + "px";
        bar.style.minHeight = lockedHoverBarPx + "px";
      }
    }

    function computeNiceTicks(min, max, targetCount = 5) {
      if (!Number.isFinite(min) || !Number.isFinite(max)) return [];
      const span = max - min;
      if (!(span > 0) || span < 1e-12) return [min];

      const rawStep = span / Math.max(2, targetCount);
      const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
      const norm = rawStep / mag;
      let niceNorm;
      if (norm <= 1.4) niceNorm = 1;
      else if (norm <= 2.2) niceNorm = 2;
      else if (norm <= 3.0) niceNorm = 2.5;
      else if (norm <= 7.0) niceNorm = 5;
      else niceNorm = 10;
      let step = niceNorm * mag;
      if (state.xAxis === "step" && step < 1) step = 1;

      const eps = step * 1e-9;
      const first = Math.ceil((min - eps) / step) * step;
      const ticks = [];
      for (let v = first; v <= max + eps && ticks.length < 32; v += step) {
        const clean = Math.abs(v) < eps ? 0 : Number(v.toPrecision(12));
        if (clean >= min - eps && clean <= max + eps) {
          ticks.push(clean);
        }
      }
      if (ticks.length < 2) {
        return [min, 0.5 * (min + max), max];
      }
      return ticks;
    }

    function drawInteractiveSvgChart(containerId, seriesList, opts = {}) {
      const el = document.getElementById(containerId);
      delete chartControllers[containerId];
      if (!el) return;

      const W = 640, H = 258, padL = 58, padR = 24, padT = 15, padB = 33;
      const plotW = W - padL - padR, plotH = H - padT - padB;
      const allPts = seriesList.flatMap(s => s.points);
      if (!allPts.length) {
        el.innerHTML = `<div class="sub" style="padding:32px;text-align:center;">No telemetry logged yet for this metric.</div>`;
        return;
      }

      let dataMinX = Math.min(...allPts.map(p => p.x));
      let dataMaxX = Math.max(...allPts.map(p => p.x));
      if (dataMaxX <= dataMinX) { dataMinX -= 1; dataMaxX += 1; }

      const fullSpanX = Math.max(1e-9, dataMaxX - dataMinX);
      const domainMaxX = dataMaxX + fullSpanX * 0.015;
      const minSpanX = Math.max(
        1e-4,
        Math.min(fullSpanX * 0.015, state.xAxis === "step" ? 500 : fullSpanX * 0.003)
      );

      const rawZoomX = state.zoomState.zoomX;
      const activeZoomX = (
        validRangePair(rawZoomX) &&
        !(rawZoomX[1] < dataMinX || rawZoomX[0] > dataMaxX)
      ) ? rawZoomX : null;
      const activeZoomY = opts.getZoomY ? opts.getZoomY() : null;
      let minX = activeZoomX ? activeZoomX[0] : dataMinX;
      let maxX = activeZoomX ? activeZoomX[1] : domainMaxX;
      if (maxX <= minX) { minX = dataMinX; maxX = domainMaxX; }

      let minY, maxY;
      if (validRangePair(activeZoomY)) {
        minY = activeZoomY[0];
        maxY = activeZoomY[1];
      } else {
        let visPts = allPts.filter(p => p.x >= minX - 1e-9 && p.x <= maxX + 1e-9);
        if (!visPts.length) visPts = allPts;
        if (opts.yCap != null) {
          const capped = visPts.filter(p => p.y <= opts.yCap);
          if (capped.length) visPts = capped;
        }
        const ys = visPts.map(p => p.y);
        if (opts.refLines && opts.includeRefsInDomain) {
          opts.refLines.forEach(rl => ys.push(rl.y));
        }
        minY = Math.min(...ys);
        maxY = Math.max(...ys);
        if (opts.yCap != null) maxY = Math.min(Math.max(maxY, minY + 0.01), opts.yCap);
        const minSpan = opts.minSpanY || 0.008;
        const span = Math.max(minSpan, maxY - minY);
        minY -= span * 0.07;
        maxY += span * 0.07;
      }
      if (maxY <= minY) maxY = minY + 0.02;

      const spanX = maxX - minX;
      const spanY = maxY - minY;
      const sx = x => padL + ((x - minX) / spanX) * plotW;
      const sy = y => padT + plotH - ((y - minY) / spanY) * plotH;
      const clipId = `clip-${containerId}`;

      let gridHtml = "";
      for (let i = 0; i <= 4; i++) {
        const yv = minY + (i / 4) * spanY;
        const py = sy(yv).toFixed(1);
        const lbl = opts.yFmt ? opts.yFmt(yv, spanY) : yv.toFixed(3);
        gridHtml += `<line x1="${padL}" y1="${py}" x2="${W - padR}" y2="${py}" stroke="var(--border)" stroke-dasharray="3,3" stroke-width="1"/>`;
        gridHtml += `<text x="${padL - 6}" y="${Number(py) + 3.8}" fill="var(--muted)" font-size="10.5" text-anchor="end" class="mono">${esc(lbl)}</text>`;
      }
      const xTicks = computeNiceTicks(minX, maxX, 5);
      let lastTickPx = -Infinity;
      let lastBoxR = -Infinity;
      xTicks.forEach(xv => {
        const pxNum = sx(xv);
        if (pxNum < padL - 0.5 || pxNum > W - padR + 0.5) return;
        const lbl = fmtX(xv, spanX);
        const wEst = Math.max(18, lbl.length * 6.5);
        let anchor = "middle";
        let txNum = pxNum;
        if (pxNum > W - 34 || pxNum + 0.5 * wEst > W - 6) {
          anchor = "end";
          txNum = Math.min(W - 6, pxNum);
        } else if (pxNum < padL + 34 || pxNum - 0.5 * wEst < 8) {
          anchor = "start";
          txNum = Math.max(8, Math.max(padL, pxNum - 12));
        }
        const boxL = anchor === "start" ? txNum : (anchor === "end" ? txNum - wEst : txNum - 0.5 * wEst);
        const boxR = anchor === "start" ? txNum + wEst : (anchor === "end" ? txNum : txNum + 0.5 * wEst);
        if (pxNum - lastTickPx < 58 || boxL < lastBoxR + 6) return;
        lastTickPx = pxNum;
        lastBoxR = boxR;
        const px = pxNum.toFixed(1);
        const tx = txNum.toFixed(1);
        gridHtml += `<line x1="${px}" y1="${padT}" x2="${px}" y2="${H - padB}" stroke="var(--border)" stroke-dasharray="2,4" stroke-opacity="0.45" stroke-width="1"/>`;
        gridHtml += `<line x1="${px}" y1="${H - padB}" x2="${px}" y2="${H - padB + 4}" stroke="var(--muted)" stroke-opacity="0.65" stroke-width="1"/>`;
        gridHtml += `<text x="${tx}" y="${H - 9}" fill="var(--muted)" font-size="10.5" text-anchor="${anchor}" class="mono">${esc(lbl)}</text>`;
      });

      if (opts.refLines) {
        opts.refLines.forEach(rl => {
          if (rl.y < minY || rl.y > maxY) return;
          const ry = sy(rl.y).toFixed(1);
          const col = rl.color || "var(--run-star)";
          gridHtml += `<line x1="${padL}" y1="${ry}" x2="${W - padR}" y2="${ry}" stroke="${col}" stroke-dasharray="5,4" stroke-opacity="0.72" stroke-width="1.15"/>`;
          if (rl.label) {
            gridHtml += `<text x="${W - padR - 4}" y="${Math.max(padT + 9, Number(ry) - 3.5)}" fill="${col}" font-size="9.8" text-anchor="end" class="mono">${esc(rl.label)}</text>`;
          }
        });
      }

      const allY = allPts.map(p => p.y);
      const fullSpanY = Math.max(1e-9, Math.max(...allY) - Math.min(...allY));
      const zoomedNow = Boolean(activeZoomX || activeZoomY || opts.yCap != null);
      let zoomRatio = 1.0;
      if (zoomedNow) {
        const rx = activeZoomX ? Math.min(1.0, spanX / fullSpanX) : 1.0;
        const ry = (activeZoomY || opts.yCap != null) ? Math.min(1.0, spanY / fullSpanY) : 1.0;
        zoomRatio = Math.max(0.05, Math.min(1.0, Math.min(rx, ry)));
      }
      const zScale = zoomedNow ? Math.pow(zoomRatio, 0.22) : 1.0;
      const baseStrokeW = 1.48 * zScale;
      const starStrokeW = 2.28 * zScale;
      const baseDotR = 2.15 * zScale;
      const starDotR = 2.75 * zScale;

      const orderedSeries = [
        ...seriesList.filter(s => !s.isStar),
        ...seriesList.filter(s => s.isStar)
      ];

      let pathsHtml = "";
      orderedSeries.forEach(s => {
        if (!s.points.length) return;
        const sw = s.isStar ? starStrokeW : baseStrokeW;
        const d = s.points.map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
        const dash = s.dashed ? `stroke-dasharray="${(3.3 * sw).toFixed(1)},${(2.5 * sw).toFixed(1)}"` : "";
        const halo = s.isStar
          ? `<path d="${d}" fill="none" stroke="var(--surface)" stroke-width="${(sw + 1.5).toFixed(2)}" stroke-opacity="0.78" stroke-linejoin="round" stroke-linecap="round"/>`
          : "";
        const visPts = s.points.filter(p => p.x >= minX && p.x <= maxX && p.y >= minY && p.y <= maxY);
        const showDots = visPts.length <= 28;
        const dr = (s.isStar ? starDotR : baseDotR).toFixed(2);
        const dots = showDots
          ? visPts.map(p => `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="${dr}" fill="${s.color}"/>`).join("")
          : "";
        pathsHtml += `<g clip-path="url(#${clipId})">${halo}<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${sw.toFixed(2)}" stroke-linejoin="round" stroke-linecap="round" ${dash}/>${dots}</g>`;
      });

      const legendHtml = seriesList.slice(0, 14).map((s, idx) => `
        <span style="display:inline-flex;align-items:center;gap:4px;margin-right:10px;font-size:11px;color:${s.isStar ? "var(--text);font-weight:650" : "var(--muted)"};">
          <span style="display:inline-block;width:12px;height:${s.isStar ? "2.5px" : "1.8px"};background:${s.color};${s.dashed ? "border-top:2px dashed " + s.color + ";background:transparent;" : ""}"></span>
          <span>${s.isStar ? "★ " : ""}${esc(s.name)}</span><span class="mono" data-leg-val="${idx}" style="color:var(--text);font-weight:650;"></span>
        </span>`).join("") + (seriesList.length > 14 ? `<span class="sub mono">+${seriesList.length - 14} more</span>` : "");

      el.innerHTML = `<div class="chart-canvas-wrap">
        <svg viewBox="0 0 ${W} ${H}" class="chart-svg">
          <defs><clipPath id="${clipId}"><rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}"/></clipPath></defs>
          <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="transparent"/>
          ${gridHtml}
          ${pathsHtml}
          <line class="xhair" x1="0" y1="${padT}" x2="0" y2="${padT + plotH}" stroke="var(--accent)" stroke-width="1.15" stroke-dasharray="3,3" style="display:none;pointer-events:none;"/>
          <line class="yhair" x1="${padL}" y1="0" x2="${padL}" y2="0" stroke="var(--accent)" stroke-width="1.0" stroke-dasharray="2,3" stroke-opacity="0.55" style="display:none;pointer-events:none;"/>
          <g class="xhair-dots" clip-path="url(#${clipId})" style="pointer-events:none;"></g>
          <g class="xhair-axis-badges" style="pointer-events:none;"></g>
          <rect class="zoom-box" x="0" y="0" width="0" height="0" fill="rgba(56, 189, 248, 0.16)" stroke="var(--accent)" stroke-width="1.25" stroke-dasharray="4,2" style="display:none;pointer-events:none;"/>
        </svg>
        <div class="xhair-hud" style="display:none;"></div>
      </div>
      <div style="margin-top:5px;line-height:1.35;">${legendHtml}</div>`;

      const svg = el.querySelector("svg");
      const xhair = svg.querySelector(".xhair");
      const yhair = svg.querySelector(".yhair");
      const xhairDots = svg.querySelector(".xhair-dots");
      const xhairAxisBadges = svg.querySelector(".xhair-axis-badges");
      const xhairHud = el.querySelector(".xhair-hud");
      const legValEls = Array.from(el.querySelectorAll("[data-leg-val]"));
      const zoomBox = svg.querySelector(".zoom-box");

      const fmtVal = v => opts.valFmt ? opts.valFmt(v, spanY) : (opts.yFmt ? opts.yFmt(v, spanY) : v.toFixed(3));
      const fmtAxisY = v => opts.yFmt ? opts.yFmt(v, spanY) : v.toFixed(3);
      const shortHudLabel = s => {
        const raw = String(s.rawName || s.name || "");
        const pTag = s.prLabel ? `[${s.prLabel}] ` : "";
        const suffix = s.metricTag ? ` ${s.metricTag}` : "";
        const maxCore = s.prLabel ? 17 : 23;
        const core = raw.length > maxCore ? ("…" + raw.slice(-(maxCore - 1))) : raw;
        return `${s.isStar ? "★ " : ""}${pTag}${core}${suffix}`;
      };

      // Pre-sample visible polyline points + sparse segment midpoints for <0.05ms obstacle-avoiding HUD placement
      const rawObsPts = [];
      orderedSeries.forEach(s => {
        let prev = null;
        s.points.forEach(p => {
          if (p.x < minX - 1e-9 || p.x > maxX + 1e-9) return;
          const qx = sx(p.x), qy = Math.max(padT - 8, Math.min(padT + plotH + 8, sy(p.y)));
          if (prev && Math.hypot(qx - prev.x, qy - prev.y) > 26) {
            rawObsPts.push({ x: 0.5 * (prev.x + qx), y: 0.5 * (prev.y + qy) });
          }
          rawObsPts.push({ x: qx, y: qy });
          prev = { x: qx, y: qy };
        });
      });
      const obsStride = Math.max(1, Math.ceil(rawObsPts.length / 180));
      const obstaclePts = rawObsPts.filter((_, idx) => idx % obsStride === 0);
      const refLabelBoxes = [];
      if (opts.refLines) {
        opts.refLines.forEach(rl => {
          if (rl.y < minY || rl.y > maxY || !rl.label) return;
          const ry = sy(rl.y);
          const lw = Math.min(plotW * 0.55, Math.max(70, rl.label.length * 6.0));
          refLabelBoxes.push({ x0: W - padR - lw - 6, y0: ry - 13, x1: W - padR, y1: ry + 3 });
        });
      }
      const seriesIdxMap = new Map();
      seriesList.forEach((s, idx) => seriesIdxMap.set(s, idx));
      let lastHudSlot = 0;

      const boxSignedDist = (bx, by, bw, bh, qx, qy) => {
        const dx = Math.max(bx - qx, 0, qx - (bx + bw));
        const dy = Math.max(by - qy, 0, qy - (by + bh));
        if (dx === 0 && dy === 0) {
          return -Math.min(qx - bx, bx + bw - qx, qy - by, by + bh - qy) - 10;
        }
        return Math.hypot(dx, dy);
      };

      const clientToSvg = (ev, fixedRect) => {
        const rect = fixedRect || svg.getBoundingClientRect();
        return {
          x: ((ev.clientX - rect.left) / Math.max(1, rect.width)) * W,
          y: ((ev.clientY - rect.top) / Math.max(1, rect.height)) * H
        };
      };
      const clampX = px => Math.max(padL, Math.min(W - padR, px));
      const clampY = py => Math.max(padT, Math.min(H - padB, py));
      const pxToDataX = px => minX + ((clampX(px) - padL) / plotW) * spanX;
      const pyToDataY = py => minY + (1 - (clampY(py) - padT) / plotH) * spanY;

      chartControllers[containerId] = {
        showCrosshair(targetX, tolX, hoverSpanX, cursorSvgX, cursorSvgY) {
          if (targetX < minX || targetX > maxX) {
            this.hideCrosshair();
            return;
          }
          const xPxNum = sx(targetX);
          const px = xPxNum.toFixed(1);
          xhair.setAttribute("x1", px);
          xhair.setAttribute("x2", px);
          xhair.style.display = "block";

          const hits = [];
          const hitByIdx = new Map();
          orderedSeries.forEach(s => {
            let best = null, bestD = Infinity;
            s.points.forEach(p => {
              const d = Math.abs(p.x - targetX);
              if (d < bestD && d <= tolX * 2.2) { bestD = d; best = p; }
            });
            if (best) {
              const sIdx = seriesIdxMap.get(s);
              const hit = {
                s,
                sIdx,
                pt: best,
                px: sx(best.x),
                py: sy(best.y),
                inY: best.y >= minY && best.y <= maxY
              };
              hits.push(hit);
              if (sIdx != null) hitByIdx.set(sIdx, hit);
            }
          });

          legValEls.forEach((spanEl, idx) => {
            const h = hitByIdx.get(idx);
            spanEl.textContent = h ? `: ${fmtVal(h.pt.y)}` : "";
          });

          const visHits = hits.filter(h => h.inY);
          let focusHit = null;
          if (visHits.length) {
            if (cursorSvgY != null && Number.isFinite(cursorSvgY)) {
              focusHit = visHits.reduce((bestH, h) =>
                Math.abs(h.py - cursorSvgY) < Math.abs(bestH.py - cursorSvgY) ? h : bestH
              , visHits[0]);
            } else {
              focusHit = visHits.find(h => h.s.isStar) || visHits[visHits.length - 1];
            }
          } else if (hits.length) {
            focusHit = hits.find(h => h.s.isStar) || hits[hits.length - 1];
          }

          xhairDots.innerHTML = visHits.map(h => {
            const isF = focusHit && h.s === focusHit.s;
            const r = isF ? (h.s.isStar ? 4.3 : 3.8) : (h.s.isStar ? 3.6 : 2.9);
            return `<circle cx="${h.px.toFixed(1)}" cy="${h.py.toFixed(1)}" r="${r}" fill="${h.s.color}" stroke="var(--surface)" stroke-width="${isF ? 1.45 : 1.15}"/>`;
          }).join("");

          const effSpan = (hoverSpanX != null && (
            (state.xAxis === "flops" && hoverSpanX < 150) ||
            (state.xAxis === "tokens" && hoverSpanX < 150) ||
            (state.xAxis === "step" && hoverSpanX < 5000)
          )) ? hoverSpanX : null;
          const xLbl = fmtX(targetX, effSpan);

          // 1. Zero-obstruction Axis-Margin Pills (strictly inside bottom X-rail and left Y-rail margins)
          let badgesSvg = "";
          const xw = Math.max(36, xLbl.length * 6.2 + 10);
          const xc = Math.max(padL + 0.5 * xw, Math.min(W - 3 - 0.5 * xw, xPxNum));
          const xy = H - padB + 2.5;
          badgesSvg += `<rect x="${(xc - 0.5 * xw).toFixed(1)}" y="${xy.toFixed(1)}" width="${xw.toFixed(1)}" height="16.2" rx="4" fill="var(--surface-2)" stroke="var(--accent)" stroke-width="1.1"/>`;
          badgesSvg += `<text x="${xc.toFixed(1)}" y="${(xy + 11.5).toFixed(1)}" fill="var(--accent)" font-size="10.1" font-weight="700" text-anchor="middle" class="mono">${esc(xLbl)}</text>`;

          if (focusHit && focusHit.inY) {
            yhair.setAttribute("x1", String(padL));
            yhair.setAttribute("y1", focusHit.py.toFixed(1));
            yhair.setAttribute("x2", focusHit.px.toFixed(1));
            yhair.setAttribute("y2", focusHit.py.toFixed(1));
            yhair.setAttribute("stroke", focusHit.s.color);
            yhair.style.display = "block";

            const rawYLbl = fmtVal(focusHit.pt.y);
            const yAxisLbl = rawYLbl.length <= 7 ? rawYLbl : fmtAxisY(focusHit.pt.y);
            const yFontSz = yAxisLbl.length >= 7 ? "9.4" : "10.0";
            const charW = yAxisLbl.length >= 7 ? 5.55 : 6.0;
            const yw = Math.min(padL - 2.5, Math.max(34, yAxisLbl.length * charW + 7.5));
            const yc = Math.max(padT + 8.5, Math.min(padT + plotH - 8.5, focusHit.py));
            badgesSvg += `<rect x="${(padL - 2.0 - yw).toFixed(1)}" y="${(yc - 8.1).toFixed(1)}" width="${yw.toFixed(1)}" height="16.2" rx="4" fill="var(--surface-2)" stroke="${focusHit.s.color}" stroke-width="1.2"/>`;
            badgesSvg += `<text x="${(padL - 5.2).toFixed(1)}" y="${(yc + 3.4).toFixed(1)}" fill="var(--text)" font-size="${yFontSz}" font-weight="700" text-anchor="end" class="mono">${esc(yAxisLbl)}</text>`;
          } else {
            yhair.style.display = "none";
          }
          xhairAxisBadges.innerHTML = badgesSvg;

          // 2. 6-Slot Obstacle-Avoiding Corner Mini-HUD inside plot canvas
          if (!xhairHud || !hits.length) {
            if (xhairHud) xhairHud.style.display = "none";
            return;
          }
          const sortedHits = hits.slice().sort((a, b) => {
            if (opts.sortAsc === true) return a.pt.y - b.pt.y;
            if (opts.sortAsc === false) return b.pt.y - a.pt.y;
            return (a.sIdx ?? 0) - (b.sIdx ?? 0);
          });
          const topHits = sortedHits.slice(0, 5);
          const stepHint = (state.xAxis !== "step" && focusHit && focusHit.pt.step != null)
            ? ` <span class="sub" style="font-weight:500;">(@${focusHit.pt.step.toLocaleString()})</span>`
            : "";
          const rowsHtml = topHits.map(h => {
            const isF = Boolean(focusHit && h.s === focusHit.s);
            return `<div class="xhair-hud-row${isF ? " is-focus" : ""}">
              <span class="xhair-hud-lbl"><span class="run-dot" style="width:6.5px;height:6.5px;background:${h.s.color};flex-shrink:0;"></span><span>${esc(shortHudLabel(h.s))}</span></span>
              <span class="xhair-hud-val mono">${esc(fmtVal(h.pt.y))}</span>
            </div>`;
          }).join("") + (sortedHits.length > 5 ? `<div class="sub mono" style="font-size:9.8px;">+${sortedHits.length - 5} more in bar</div>` : "");
          xhairHud.innerHTML = `<div class="xhair-hud-hdr mono">@ ${esc(xLbl)}${stepHint}</div>${rowsHtml}`;
          xhairHud.style.display = "block";

          const svgRect = svg.getBoundingClientRect();
          const bw = Math.min(plotW * 0.66, ((xhairHud.offsetWidth || 175) / Math.max(1, svgRect.width)) * W);
          const bh = Math.min(plotH * 0.72, ((xhairHud.offsetHeight || 44) / Math.max(1, svgRect.height)) * H);
          const mx = 6, my = 5;
          const candidates = [
            { bx: W - padR - mx - bw, by: padT + my },
            { bx: padL + mx, by: padT + my },
            { bx: padL + mx, by: padT + plotH - my - bh },
            { bx: W - padR - mx - bw, by: padT + plotH - my - bh },
            { bx: padL + 0.5 * (plotW - bw), by: padT + my },
            { bx: padL + 0.5 * (plotW - bw), by: padT + plotH - my - bh }
          ];

          let bestSlot = lastHudSlot;
          let bestScore = -Infinity;
          candidates.forEach((cand, slotIdx) => {
            const { bx, by } = cand;
            let minCurveD = 72;
            for (let i = 0; i < obstaclePts.length; i++) {
              const d = boxSignedDist(bx, by, bw, bh, obstaclePts[i].x, obstaclePts[i].y);
              if (d < minCurveD) minCurveD = d;
            }
            let score = minCurveD;
            visHits.forEach(h => {
              const dDot = boxSignedDist(bx, by, bw, bh, h.px, h.py);
              if (dDot < 0) score -= 70;
              else if (dDot < 24) score -= (24 - dDot) * 2.4;
            });
            if (xPxNum >= bx - 4 && xPxNum <= bx + bw + 4) {
              score -= 9;
            }
            if (cursorSvgX != null && cursorSvgY != null) {
              const dCur = boxSignedDist(bx, by, bw, bh, cursorSvgX, cursorSvgY);
              if (dCur < 0) score -= 110;
              else if (dCur < 34) score -= (34 - dCur) * 3.0;
            }
            refLabelBoxes.forEach(rb => {
              const overlapX = Math.min(bx + bw, rb.x1) - Math.max(bx, rb.x0);
              const overlapY = Math.min(by + bh, rb.y1) - Math.max(by, rb.y0);
              if (overlapX > 0 && overlapY > 0) score -= 34;
            });
            if (slotIdx === lastHudSlot) score += 5.5;
            if (score > bestScore) {
              bestScore = score;
              bestSlot = slotIdx;
            }
          });
          lastHudSlot = bestSlot;
          const chosen = candidates[bestSlot];
          xhairHud.style.left = ((chosen.bx / W) * 100).toFixed(2) + "%";
          xhairHud.style.top = ((chosen.by / H) * 100).toFixed(2) + "%";
        },
        hideCrosshair() {
          xhair.style.display = "none";
          yhair.style.display = "none";
          xhairDots.innerHTML = "";
          xhairAxisBadges.innerHTML = "";
          if (xhairHud) xhairHud.style.display = "none";
          legValEls.forEach(spanEl => { spanEl.textContent = ""; });
        }
      };

      let dragSess = null;

      svg.addEventListener("mousemove", ev => {
        if (dragSess) return;
        const pt = clientToSvg(ev);
        if (pt.x < padL - 4 || pt.x > W - padR + 4 || pt.y < padT - 4 || pt.y > H - padB + 4) {
          hideChartsCrosshair();
          return;
        }
        syncChartsCrosshair(pxToDataX(pt.x), spanX, containerId, pt.x, pt.y);
      });
      svg.addEventListener("mouseleave", () => { if (!dragSess) hideChartsCrosshair(); });
      svg.addEventListener("dblclick", ev => { ev.preventDefault(); resetChartZoom(); });

      svg.addEventListener("mousedown", ev => {
        if (ev.button !== 0 && ev.button !== 1) return;
        const rect = svg.getBoundingClientRect();
        const pt = clientToSvg(ev, rect);
        if (pt.x < padL || pt.x > W - padR || pt.y < padT || pt.y > H - padB) return;
        ev.preventDefault();

        const isPan = (ev.shiftKey || ev.button === 1) && (state.zoomState.zoomX || activeZoomY);
        dragSess = {
          isPan, rect,
          rawStartX: pt.x, rawStartY: pt.y,
          startX: clampX(pt.x), startY: clampY(pt.y),
          curX: clampX(pt.x), curY: clampY(pt.y),
          initMinX: minX, initMaxX: maxX,
          initMinY: minY, initMaxY: maxY
        };
        if (isPan) {
          svg.classList.add("is-panning");
          document.body.style.cursor = "grabbing";
        }

        const onMove = moveEv => {
          if (!dragSess) return;
          const cur = clientToSvg(moveEv, dragSess.rect);
          dragSess.curX = clampX(cur.x);
          dragSess.curY = clampY(cur.y);

          if (dragSess.isPan) {
            const dxData = -((cur.x - dragSess.rawStartX) / plotW) * spanX;
            const dyData = ((cur.y - dragSess.rawStartY) / plotH) * spanY;
            if (state.zoomState.zoomX) {
              let nx0 = dragSess.initMinX + dxData;
              let nx1 = dragSess.initMaxX + dxData;
              if (nx0 < dataMinX) { nx1 += (dataMinX - nx0); nx0 = dataMinX; }
              if (nx1 > domainMaxX) { const over = nx1 - domainMaxX; nx0 -= over; nx1 -= over; }
              state.zoomState.zoomX = [Math.max(0, nx0), nx1];
              state.zoomState.zoomXAxis = state.xAxis;
              state.xWinPreset = "custom";
            }
            if (activeZoomY && opts.setZoomY) {
              opts.setZoomY([dragSess.initMinY + dyData, dragSess.initMaxY + dyData]);
            }
            renderCharts();
            return;
          }

          const dx = Math.abs(dragSess.curX - dragSess.startX);
          const dy = Math.abs(dragSess.curY - dragSess.startY);
          if (dx < 6 && dy < 12) { zoomBox.style.display = "none"; return; }
          hideChartsCrosshair();
          const is2D = dy >= 16 && dx >= 8;
          zoomBox.setAttribute("x", Math.min(dragSess.startX, dragSess.curX).toFixed(1));
          zoomBox.setAttribute("y", (is2D ? Math.min(dragSess.startY, dragSess.curY) : padT).toFixed(1));
          zoomBox.setAttribute("width", Math.max(2, dx).toFixed(1));
          zoomBox.setAttribute("height", (is2D ? Math.max(2, dy) : plotH).toFixed(1));
          zoomBox.style.display = "block";
        };

        const onUp = () => {
          window.removeEventListener("mousemove", onMove);
          window.removeEventListener("mouseup", onUp);
          svg.classList.remove("is-panning");
          document.body.style.cursor = "";
          zoomBox.style.display = "none";
          if (!dragSess) return;
          const sess = dragSess;
          dragSess = null;
          if (sess.isPan) {
            savePersistedState();
            syncControlsFromState();
            return;
          }
          const dx = Math.abs(sess.curX - sess.startX);
          const dy = Math.abs(sess.curY - sess.startY);
          if (dx < 8) return;

          const x0 = pxToDataX(Math.min(sess.startX, sess.curX));
          const x1 = pxToDataX(Math.max(sess.startX, sess.curX));
          if (x1 - x0 > 0) {
            const cx = 0.5 * (x0 + x1);
            const half = Math.max(0.5 * (x1 - x0), 0.5 * minSpanX);
            state.zoomState.zoomX = [Math.max(dataMinX, cx - half), cx + half];
            state.zoomState.zoomXAxis = state.xAxis;
            state.xWinPreset = "custom";
          }
          if (dy >= 16 && opts.setZoomY) {
            const y0 = pyToDataY(Math.max(sess.startY, sess.curY));
            const y1 = pyToDataY(Math.min(sess.startY, sess.curY));
            if (y1 > y0) opts.setZoomY([y0, y1]);
          } else {
            state.zoomState.zoomYBpb = null;
            state.zoomState.zoomYCap = null;
            state.zoomState.zoomYTelem = null;
            state.zoomState.zoomYNll = null;
          }
          savePersistedState();
          syncControlsFromState();
          renderCharts();
        };

        window.addEventListener("mousemove", onMove);
        window.addEventListener("mouseup", onUp);
      });

      svg.addEventListener("wheel", ev => {
        if (!state.wheelZoom && !ev.ctrlKey && !ev.metaKey && !ev.altKey && !ev.shiftKey) return;
        const pt = clientToSvg(ev);
        if (pt.x < padL || pt.x > W - padR || pt.y < padT || pt.y > H - padB) return;
        ev.preventDefault();

        if (ev.shiftKey && !ev.ctrlKey && !ev.metaKey && state.zoomState.zoomX) {
          const panStep = (ev.deltaY > 0 ? 0.16 : -0.16) * spanX;
          let nx0 = minX + panStep, nx1 = maxX + panStep;
          if (nx0 < dataMinX) { nx1 += (dataMinX - nx0); nx0 = dataMinX; }
          if (nx1 > domainMaxX) { nx0 -= (nx1 - domainMaxX); nx1 = domainMaxX; }
          state.zoomState.zoomX = [Math.max(dataMinX, nx0), Math.min(domainMaxX, nx1)];
          state.zoomState.zoomXAxis = state.xAxis;
          state.xWinPreset = "custom";
          savePersistedState();
          syncControlsFromState();
          renderCharts();
          return;
        }

        const factor = ev.deltaY < 0 ? 0.80 : 1.25;
        const cursorX = pxToDataX(pt.x);
        const cursorY = pyToDataY(pt.y);
        const relX = (clampX(pt.x) - padL) / plotW;
        const relY = 1 - (clampY(pt.y) - padT) / plotH;
        const newSpanX = spanX * factor;

        if (factor > 1 && newSpanX >= fullSpanX * 0.98) {
          state.zoomState = {
            zoomX: null,
            zoomXAxis: state.xAxis,
            zoomYBpb: null,
            zoomYCap: null,
            zoomYTelem: null,
            zoomYNll: null
          };
          state.xWinPreset = "full";
        } else {
          const clampedSpanX = Math.max(minSpanX, Math.min(fullSpanX * 1.015, newSpanX));
          let nx0 = cursorX - relX * clampedSpanX;
          let nx1 = nx0 + clampedSpanX;
          if (nx0 < dataMinX) { nx1 += (dataMinX - nx0); nx0 = dataMinX; }
          if (nx1 > domainMaxX) { nx0 -= (nx1 - domainMaxX); nx1 = domainMaxX; }
          state.zoomState.zoomX = [Math.max(dataMinX, nx0), Math.min(domainMaxX, nx1)];
          state.zoomState.zoomXAxis = state.xAxis;
          state.xWinPreset = "custom";

          if ((activeZoomY || ev.altKey) && opts.setZoomY) {
            const newSpanY = Math.max(opts.minSpanY || 0.005, spanY * factor);
            const ny0 = cursorY - relY * newSpanY;
            opts.setZoomY([ny0, ny0 + newSpanY]);
          }
        }
        savePersistedState();
        syncControlsFromState();
        renderCharts();
        syncChartsCrosshair(
          cursorX,
          state.zoomState.zoomX ? (state.zoomState.zoomX[1] - state.zoomState.zoomX[0]) : fullSpanX,
          containerId,
          pt.x,
          pt.y
        );
      }, { passive: false });
    }

    function buildAnchorLineageSeries(anchor, field) {
      if (!anchor) return [];
      const chainNames = (Array.isArray(anchor.lineageChain) && anchor.lineageChain.length)
        ? anchor.lineageChain
        : [anchor.name];
      const chainRuns = chainNames.map(n => RUN_BY_NAME[n]).filter(Boolean);
      if (chainRuns.length <= 1) {
        return Object.values(anchor.evals || {})
          .filter(e => e[field] != null)
          .map(e => ({ x: pointX(e, anchor), y: e[field] }))
          .sort((a, b) => a.x - b.x);
      }
      // Stitch from newest segment backward so child segments take precedence at handoff steps
      const merged = [];
      let minSeenX = Infinity;
      for (let i = chainRuns.length - 1; i >= 0; i--) {
        const segRun = chainRuns[i];
        const segPts = Object.values(segRun.evals || {})
          .filter(e => e[field] != null)
          .map(e => ({ x: pointX(e, segRun), y: e[field] }))
          .sort((a, b) => a.x - b.x)
          .filter(p => p.x < minSeenX - 1e-9);
        if (segPts.length) {
          minSeenX = Math.min(minSeenX, segPts[0].x);
          merged.push(...segPts);
        }
      }
      return merged.sort((a, b) => a.x - b.x);
    }

    function renderCharts() {
      const runs = visibleRuns();
      const anchor = getAnchorRun();
      const cmode = state.curveMode;
      const isDelta = cmode === "delta" && anchor != null;
      const metricField = cmode === "nll" ? "valLoss" : "valBpb";

      updateZoomIndicators();
      syncHoverBarHeight();

      const anchorSortedBpb = buildAnchorLineageSeries(anchor, "valBpb");
      const anchorSortedNll = buildAnchorLineageSeries(anchor, "valLoss");

      // Chart 1: Primary BPB / NLL / Delta Curve
      const title1 = isDelta
        ? `1. Δ Validation BPB vs. ★ ${anchor.name} (< 0 beats ★)`
        : (cmode === "nll" ? "1. Validation Token NLL (val_loss ↓)" : "1. Validation Bits-Per-Byte (val_bpb ↓)");
      document.getElementById("chart-bpb-title").textContent = title1;

      let yCapPrimary = null;
      if (!isDelta) {
        if (cmode === "nll") {
          yCapPrimary = state.yCap === "endgame" ? 2.85 : (state.yCap === "mid" ? 3.55 : null);
        } else {
          yCapPrimary = state.yCap === "endgame" ? 0.95 : (state.yCap === "mid" ? 1.20 : null);
        }
      }

      const primarySeries = runs.map(r => {
        const isStar = Boolean(anchor && r.name === anchor.name);
        const evItems = getRunChartEvalItems(r).filter(it => it.ev[metricField] != null);
        const pts = evItems.map(({ ev: e, x }) => {
          let y = e[metricField];
          if (isDelta) {
            const ay = interpSeriesAtX(anchorSortedBpb, x);
            if (ay == null) return null;
            y = e.valBpb - ay;
          }
          return { x, y, step: e.step };
        }).filter(Boolean);
        return { name: r.name, rawName: r.name, prLabel: runPrLabel(r), color: runColor(r), isStar, dashed: isDelta && isStar, points: pts };
      });

      drawInteractiveSvgChart("chart-bpb", primarySeries, {
        yCap: yCapPrimary,
        minSpanY: isDelta ? 0.004 : 0.008,
        sortAsc: true,
        yFmt: (v, sp) => isDelta ? `${v >= 0 ? "+" : ""}${v.toFixed(sp < 0.04 ? 4 : 3)}` : v.toFixed(sp < 0.08 ? 4 : 3),
        valFmt: v => isDelta ? `${v >= 0 ? "+" : ""}${v.toFixed(4)}` : v.toFixed(4),
        refLines: isDelta ? [{ y: 0.0, label: `★ ${anchor.name}`, color: "var(--run-star)" }] : [],
        getZoomY: () => state.zoomState.zoomYBpb,
        setZoomY: v => { state.zoomState.zoomYBpb = v; }
      });

      // Chart 2: DCLM COREv2 / COREnc & Canary Mastery %
      const v2Mode = isCoreV2Mode();
      const coreLbl = activeCoreModeLabel();
      const tiers = activeGpt2TierThresholds();
      document.getElementById("chart-cap-title").textContent =
        `2. DCLM ${coreLbl} & Canary Mastery % (↑)`;
      document.getElementById("cap-core-only-btn").textContent = `${coreLbl} (×100%)`;

      const capSeries = [];
      runs.forEach(r => {
        const col = runColor(r);
        const isStar = Boolean(anchor && r.name === anchor.name);
        const pLbl = runPrLabel(r);
        const evItems = getRunChartEvalItems(r);
        if (state.capMode === "both" || state.capMode === "canary") {
          const cPts = evItems.filter(it => it.ev.canaryPct != null).map(it => ({ x: it.x, y: it.ev.canaryPct, step: it.ev.step }));
          if (cPts.length) capSeries.push({ name: state.capMode === "both" ? `${r.name} Canary` : r.name, rawName: r.name, prLabel: pLbl, metricTag: state.capMode === "both" ? "Can" : "", color: col, isStar, dashed: false, points: cPts });
        }
        if (state.capMode === "both" || state.capMode === "core") {
          // Strictly filter by active mode — NEVER mix unbackfilled COREnc points onto the COREv2 axis
          const corePts = evItems
            .filter(it => getEvalActiveCoreMetric(it.ev) != null)
            .map(it => ({ x: it.x, y: getEvalActiveCoreMetric(it.ev) * 100.0, step: it.ev.step }));
          if (corePts.length) {
            capSeries.push({
              name: state.capMode === "both" ? `${r.name} ${coreLbl}` : r.name,
              rawName: r.name,
              prLabel: pLbl,
              metricTag: state.capMode === "both" ? coreLbl : "",
              color: col,
              isStar,
              dashed: state.capMode === "both",
              points: corePts
            });
          }
        }
      });

      const unbackfilledVis = (v2Mode && (state.capMode === "both" || state.capMode === "core"))
        ? runs.filter(r => !r.isSft && r.bestCoreV2Metric == null && getRunBestCoreNc(r) != null)
        : [];
      const capNoteEl = document.getElementById("chart-cap-note");
      if (unbackfilledVis.length > 0) {
        capNoteEl.style.display = "block";
        capNoteEl.textContent =
          `Omitted from COREv2 curve (${unbackfilledVis.length} unbackfilled COREnc-only run${unbackfilledVis.length === 1 ? "" : "s"} — switch to COREnc or run backfill): ` +
          unbackfilledVis.map(r => `${r.name} (COREnc: ${getRunBestCoreNc(r).toFixed(4)})`).join(", ");
      } else {
        capNoteEl.style.display = "none";
        capNoteEl.textContent = "";
      }

      const hasCorePts = runs.some(r => getRunChartEvalItems(r).some(it => getEvalActiveCoreMetric(it.ev) != null));
      const hasCanaryPts = (state.capMode === "both" || state.capMode === "canary") &&
        runs.some(r => getRunChartEvalItems(r).some(it => it.ev.canaryPct != null));
      const showRefs = state.showGpt2ChartRefs && (state.capMode === "both" || state.capMode === "core") && hasCorePts;
      const gpt2ChartLines = showRefs ? [
        { y: tiers.small * 100.0, label: `GPT-2 124M ${coreLbl} (${(tiers.small * 100).toFixed(2)}%)`, color: "#38bdf8" },
        { y: tiers.medium * 100.0, label: `GPT-2 355M ${coreLbl} (${(tiers.medium * 100).toFixed(2)}%)`, color: "#a855f7" },
        { y: tiers.large * 100.0, label: `GPT-2 774M ${coreLbl} (${(tiers.large * 100).toFixed(2)}%)`, color: "#f59e0b" },
        { y: tiers.xl * 100.0, label: `GPT-2 1.5B ${coreLbl} (${(tiers.xl * 100).toFixed(2)}%)`, color: "#f43f5e" }
      ] : [];

      drawInteractiveSvgChart("chart-cap", capSeries, {
        minSpanY: 1.5,
        sortAsc: false,
        yFmt: (v, sp) => `${v.toFixed(sp < 5 ? 2 : 1)}%`,
        valFmt: v => `${v.toFixed(2)}%`,
        refLines: gpt2ChartLines,
        includeRefsInDomain: (state.capMode === "core" || !hasCanaryPts) && showRefs,
        getZoomY: () => state.zoomState.zoomYCap,
        setZoomY: v => { state.zoomState.zoomYCap = v; }
      });

      // Secondary Telemetry Row (Charts 3 & 4)
      const telemWrap = document.getElementById("telem-charts-wrap");
      document.getElementById("toggle-telem-btn").textContent =
        state.showTelemetry ? "Hide Telemetry ▴" : "Show Telemetry ▾";
      if (!state.showTelemetry) {
        telemWrap.style.display = "none";
        return;
      }
      telemWrap.style.display = "grid";

      const tLabels = {
        lrMuon: "lr_muon (per step)",
        lrMuonTok: "lr_muon per 32k Tokens (Token Velocity)",
        carnotC: "carnot_c",
        muonFrob: "||W||_F (Muon Frobenius)",
        thermalGap: "Carnot Thermal Gap (L_live - L_EMA)",
        carnotLiveLoss: "Held-Out Live Plastic NLL (W_live, No EMA ↓)",
        loss: "Training Step Loss",
        tokPerSec: "Throughput (tok/s)"
      };
      document.getElementById("chart-telem-title").textContent =
        `3. Optimizer & Carnot Telemetry (${tLabels[state.telemKey] || state.telemKey})`;

      const extractTelemVal = (rec, segRun) => {
        if (!rec) return null;
        if (state.telemKey === "lrMuonTok") {
          if (rec.lrMuon == null) return null;
          const tps = (rec.tokens > 0 && rec.step > 0)
            ? (rec.tokens / rec.step)
            : ((segRun && segRun.latestTokens > 0 && segRun.latestStep > 0)
              ? (segRun.latestTokens / segRun.latestStep)
              : 32768.0);
          return rec.lrMuon * (32768.0 / Math.max(1.0, tps));
        }
        return rec[state.telemKey] != null ? rec[state.telemKey] : null;
      };

      const evalOnlyKeys = new Set(["thermalGap", "carnotLiveLoss"]);
      const telemSeries = runs.map(r => {
        const isStar = Boolean(anchor && r.name === anchor.name);
        const trItems = getRunChartTrainItems(r);
        const evItems = getRunChartEvalItems(r);
        const preferTrain = !evalOnlyKeys.has(state.telemKey) && trItems.length > 0;
        let pts = preferTrain
          ? trItems
              .map(it => ({ x: it.x, y: extractTelemVal(it.pt, it.segRun), step: it.pt.step }))
              .filter(p => p.y != null)
          : evItems
              .map(it => ({ x: it.x, y: extractTelemVal(it.ev, it.segRun), step: it.ev.step }))
              .filter(p => p.y != null);
        if (!pts.length) {
          pts = evItems
            .map(it => ({ x: it.x, y: extractTelemVal(it.ev, it.segRun), step: it.ev.step }))
            .filter(p => p.y != null);
        }
        // Downsample dense train telemetry cleanly if > 450 points for instant SVG responsiveness
        if (pts.length > 450) {
          const stride = Math.ceil(pts.length / 400);
          pts = pts.filter((_, idx) => idx % stride === 0 || idx === pts.length - 1);
        }
        return { name: r.name, rawName: r.name, prLabel: runPrLabel(r), color: runColor(r), isStar, points: pts };
      });

      const isExpTelem = state.telemKey === "lrMuon" || state.telemKey === "lrMuonTok";
      drawInteractiveSvgChart("chart-telem", telemSeries, {
        minSpanY: 1e-5,
        sortAsc: state.telemKey === "carnotLiveLoss" || state.telemKey === "loss" ? true : undefined,
        yFmt: v => isExpTelem ? v.toExponential(2) : (state.telemKey === "tokPerSec" ? `${Math.round(v / 1000)}k` : v.toFixed(3)),
        valFmt: v => isExpTelem
          ? v.toExponential(3)
          : (state.telemKey === "tokPerSec"
            ? `${Math.round(v).toLocaleString()} tok/s`
            : (state.telemKey === "thermalGap"
              ? `${v >= 0 ? "+" : ""}${v.toFixed(4)}`
              : (state.telemKey === "muonFrob" ? v.toFixed(2) : v.toFixed(4)))),
        getZoomY: () => state.zoomState.zoomYTelem,
        setZoomY: v => { state.zoomState.zoomYTelem = v; }
      });

      // Chart 4: Companion Validation Token NLL
      document.getElementById("chart-nll-title").textContent = isDelta
        ? `4. Δ Validation Token NLL vs. ★ ${anchor.name}`
        : "4. Validation Token NLL (val_loss ↓)";
      const yCapNll = !isDelta ? (state.yCap === "endgame" ? 2.85 : (state.yCap === "mid" ? 3.55 : null)) : null;
      const nllSeries = runs.map(r => {
        const isStar = Boolean(anchor && r.name === anchor.name);
        const evItems = getRunChartEvalItems(r).filter(it => it.ev.valLoss != null);
        const pts = evItems.map(({ ev: e, x }) => {
          let y = e.valLoss;
          if (isDelta) {
            const ay = interpSeriesAtX(anchorSortedNll, x);
            if (ay == null) return null;
            y = y - ay;
          }
          return { x, y, step: e.step };
        }).filter(Boolean);
        return { name: r.name, rawName: r.name, prLabel: runPrLabel(r), color: runColor(r), isStar, dashed: isDelta && isStar, points: pts };
      });
      drawInteractiveSvgChart("chart-nll", nllSeries, {
        yCap: yCapNll,
        minSpanY: isDelta ? 0.01 : 0.02,
        sortAsc: true,
        yFmt: (v, sp) => isDelta ? `${v >= 0 ? "+" : ""}${v.toFixed(3)}` : v.toFixed(sp < 0.15 ? 3 : 2),
        valFmt: v => isDelta ? `${v >= 0 ? "+" : ""}${v.toFixed(4)}` : v.toFixed(4),
        refLines: isDelta ? [{ y: 0.0, label: `★ ${anchor.name}`, color: "var(--run-star)" }] : [],
        getZoomY: () => state.zoomState.zoomYNll,
        setZoomY: v => { state.zoomState.zoomYNll = v; }
      });
    }

    /* TAB 2: 22-Task DCLM COREv2 / COREnc Matrix with Per-Run Step Selector, Dual Summary Rows, Clean-20/19, 4 GPT-2 Tiers & Transposed Mode */
    const CORE_NOISY_PRIOR_TASKS = new Set(["boolq", "commonsense_qa"]);

    function getRunCoreEvals(run) {
      if (!run || !run.evals) return [];
      const allEvs = Object.values(run.evals);
      const flagged = allEvs.filter(e =>
        (e.hasCore === true && e.coreCentered && Object.keys(e.coreCentered).length > 0) ||
        (e.hasCoreV2 === true && (e.coreV2Metric != null || (e.coreV2Centered && Object.keys(e.coreV2Centered).length > 0)))
      );
      if (flagged.length) {
        return flagged.sort((a, b) => a.step - b.step);
      }
      // Fallback safety for legacy payloads without explicit hasCore flags (deduplicating forward-fills)
      const candidates = allEvs
        .filter(e => e.coreMetric != null && e.coreCentered && Object.keys(e.coreCentered).length > 0)
        .sort((a, b) => a.step - b.step);
      if (candidates.length <= 1) return candidates;
      const deduped = [candidates[0]];
      for (let i = 1; i < candidates.length; i++) {
        const prev = deduped[deduped.length - 1];
        const cur = candidates[i];
        const sameMetric = Math.abs((cur.coreMetric ?? 0) - (prev.coreMetric ?? 0)) < 1e-9;
        const sameTasks = sameMetric && JSON.stringify(cur.coreCentered) === JSON.stringify(prev.coreCentered);
        if (!sameTasks) deduped.push(cur);
      }
      return deduped;
    }

    function pickBestCoreEvalFromList(evs) {
      if (!evs || !evs.length) return null;
      if (isCoreV2Mode()) {
        const v2Evs = evs.filter(e => e.coreV2Metric != null);
        if (v2Evs.length) {
          return [...v2Evs].sort((a, b) => ((b.coreV2Metric ?? -9) - (a.coreV2Metric ?? -9)) || (b.step - a.step))[0];
        }
      }
      return [...evs].sort(
        (a, b) => (((b.coreNcMetric ?? b.coreMetric ?? -9) - (a.coreNcMetric ?? a.coreMetric ?? -9)) || (b.step - a.step))
      )[0];
    }

    function getBestCoreEval(run) {
      return pickBestCoreEvalFromList(getRunCoreEvals(run));
    }

    function resolveRunCoreSelection(run) {
      const evs = getRunCoreEvals(run);
      if (!evs.length) {
        return { selValue: "best", ev: null, bestEv: null, latestEv: null, evs: [], approxTarget: null };
      }
      const bestEv = pickBestCoreEvalFromList(evs);
      let latestEv = evs[evs.length - 1];
      if (isCoreV2Mode()) {
        const v2Evs = evs.filter(e => e.coreV2Metric != null);
        if (v2Evs.length) latestEv = v2Evs[v2Evs.length - 1];
      }
      const rawChoice = (state.coreStepByRun && state.coreStepByRun[run.name]) || "best";
      const approxTarget = (state.coreApproxTargetByRun && state.coreApproxTargetByRun[run.name]) || null;

      if (rawChoice === "latest") {
        return { selValue: "latest", ev: latestEv, bestEv, latestEv, evs, approxTarget: null };
      }
      if (rawChoice !== "best" && /^\d+$/.test(String(rawChoice))) {
        const targetStep = Number(rawChoice);
        const exact = evs.find(e => e.step === targetStep);
        if (exact) {
          return { selValue: String(exact.step), ev: exact, bestEv, latestEv, evs, approxTarget };
        }
      }
      return { selValue: "best", ev: bestEv, bestEv, latestEv, evs, approxTarget: null };
    }

    function computeClean20CoreMean(taskMap) {
      if (!taskMap || typeof taskMap !== "object") return null;
      let sum = 0.0, cnt = 0;
      Object.keys(taskMap).forEach(k => {
        if (CORE_NOISY_PRIOR_TASKS.has(k)) return;
        const v = taskMap[k];
        if (typeof v === "number" && Number.isFinite(v)) {
          sum += v;
          cnt += 1;
        }
      });
      return cnt > 0 ? (sum / cnt) : null;
    }

    function computeClean19SharedMean(taskMap) {
      if (!taskMap || typeof taskMap !== "object") return null;
      let sum = 0.0, cnt = 0;
      Object.keys(taskMap).forEach(k => {
        if (CORE_V2_SEMANTIC_TASKS.has(k)) return;
        const v = taskMap[k];
        if (typeof v === "number" && Number.isFinite(v)) {
          sum += v;
          cnt += 1;
        }
      });
      return cnt > 0 ? (sum / cnt) : null;
    }

    function fmtSelectEvalScore(e) {
      if (!e) return "—";
      if (isCoreV2Mode()) {
        if (e.coreV2Metric != null) return e.coreV2Metric.toFixed(4);
        const nc = getEvalCoreNcMetric(e);
        return nc != null ? `— (nc: ${nc.toFixed(4)})` : "—";
      }
      const nc = e.coreNcMetric != null ? e.coreNcMetric : e.coreMetric;
      return nc != null ? nc.toFixed(4) : "—";
    }

    function renderRunCoreStepSelectHtml(run, sel, compact = false) {
      if (!sel || !sel.evs || !sel.evs.length) {
        return `<div class="sub mono" style="font-weight:400;font-size:11px;">no CORE eval · ${esc(fmtParamsBadge(run))}</div>`;
      }
      const isCustom = sel.selValue !== "best";
      const modeName = isCoreV2Mode() ? "COREv2" : "CORE";
      const bestScore = fmtSelectEvalScore(sel.bestEv);
      const latestScore = fmtSelectEvalScore(sel.latestEv);
      const bestOpt = `<option value="best" ${sel.selValue === "best" ? "selected" : ""}>★ Best ${modeName} (@${sel.bestEv.step.toLocaleString()} · ${bestScore})</option>`;
      const latestOpt = `<option value="latest" ${sel.selValue === "latest" ? "selected" : ""}>Latest ${modeName} (@${sel.latestEv.step.toLocaleString()} · ${latestScore})</option>`;
      const stepOpts = sel.evs.map(e => {
        const sc = fmtSelectEvalScore(e);
        const starMark = (sel.bestEv && e.step === sel.bestEv.step) ? " ★" : "";
        return `<option value="${e.step}" ${sel.selValue === String(e.step) ? "selected" : ""}>@${e.step.toLocaleString()} · ${sc}${starMark}</option>`;
      }).join("");
      const approxHtml = sel.approxTarget != null && sel.ev && sel.ev.step !== sel.approxTarget
        ? ` <span class="core-approx-badge mono" title="Exact @${Number(sel.approxTarget).toLocaleString()} was not a CORE eval on ${esc(run.name)}; snapped to nearest CORE step @${sel.ev.step.toLocaleString()}">≈@${(sel.ev.step / 1000).toFixed(sel.ev.step % 1000 === 0 ? 0 : 1)}k</span>`
        : "";
      const pBadge = fmtParamsBadge(run);
      const bpbMeta = sel.ev && sel.ev.valBpb != null ? ` · ${sel.ev.valBpb.toFixed(4)} bpb` : "";
      if (compact) {
        return `<span style="display:inline-flex;align-items:center;gap:4px;margin-left:6px;">
          <select class="core-step-select mono ${isCustom ? "is-custom-step" : ""}" data-core-run-step="${esc(run.name)}" title="Choose CORE evaluation step for ${esc(run.name)} (${sel.evs.length} CORE checkpoints)">
            ${bestOpt}${latestOpt}<optgroup label="Evaluated CORE Steps (${sel.evs.length})">${stepOpts}</optgroup>
          </select>${approxHtml}
        </span>`;
      }
      return `<div style="margin-top:3px;display:flex;flex-direction:column;gap:2px;align-items:flex-start;">
        <div style="display:flex;align-items:center;gap:3px;flex-wrap:wrap;max-width:100%;">
          <select class="core-step-select mono ${isCustom ? "is-custom-step" : ""}" data-core-run-step="${esc(run.name)}" title="Choose CORE evaluation step for ${esc(run.name)} (${sel.evs.length} CORE checkpoints)">
            ${bestOpt}${latestOpt}<optgroup label="Evaluated CORE Steps (${sel.evs.length})">${stepOpts}</optgroup>
          </select>${approxHtml}
        </div>
        <div class="sub mono" style="font-weight:400;font-size:10.8px;">${esc(pBadge + bpbMeta)}</div>
      </div>`;
    }

    function applyGlobalCoreStepAlignment(mode) {
      if (mode === "best") {
        state.coreStepByRun = {};
        state.coreApproxTargetByRun = {};
        state.coreAlignMode = "best";
      } else if (mode === "latest") {
        const vis = visibleRuns();
        vis.forEach(r => {
          if (getRunCoreEvals(r).length) state.coreStepByRun[r.name] = "latest";
        });
        state.coreApproxTargetByRun = {};
        state.coreAlignMode = "latest";
      } else if (typeof mode === "string" && mode.startsWith("step:")) {
        const target = Number(mode.slice(5));
        if (!Number.isFinite(target) || target <= 0) return;
        const vis = visibleRuns();
        vis.forEach(r => {
          const evs = getRunCoreEvals(r);
          if (!evs.length) return;
          const exact = evs.find(e => e.step === target);
          if (exact) {
            state.coreStepByRun[r.name] = String(exact.step);
            delete state.coreApproxTargetByRun[r.name];
          } else {
            const le = evs.filter(e => e.step <= target);
            const chosen = le.length ? le[le.length - 1] : evs[0];
            state.coreStepByRun[r.name] = String(chosen.step);
            state.coreApproxTargetByRun[r.name] = target;
          }
        });
        state.coreAlignMode = mode;
      } else {
        state.coreAlignMode = "custom";
      }
      savePersistedState();
      renderCoreTable();
    }

    function syncCoreAlignmentControls(visOrdered, selByRun) {
      const alignSel = document.getElementById("core-align-select");
      const resetBtn = document.getElementById("core-reset-best-btn");
      const stepCounts = new Map();
      let visWithCore = 0;
      visOrdered.forEach(r => {
        const s = selByRun.get(r.name);
        if (!s || !s.evs.length) return;
        visWithCore += 1;
        s.evs.forEach(e => {
          stepCounts.set(e.step, (stepCounts.get(e.step) || 0) + 1);
        });
      });

      const anyCustom = Object.keys(state.coreStepByRun || {}).some(k => state.coreStepByRun[k] && state.coreStepByRun[k] !== "best");
      resetBtn.style.display = anyCustom ? "inline-flex" : "none";

      let milestoneSteps = Array.from(stepCounts.keys()).sort((a, b) => a - b);
      if (milestoneSteps.length > 42) {
        milestoneSteps = milestoneSteps.filter(
          st => (stepCounts.get(st) || 0) >= 2 || st % 4000 === 0 || st % 5000 === 0 || st % 6000 === 0
        );
      }

      let activeMode = anyCustom ? (state.coreAlignMode || "custom") : "best";
      if (activeMode.startsWith("step:")) {
        const tStep = Number(activeMode.slice(5));
        if (!stepCounts.has(tStep)) activeMode = "custom";
      }

      const stepOptionsHtml = milestoneSteps.map(st => {
        const val = `step:${st}`;
        const cnt = stepCounts.get(st) || 0;
        const suffix = visWithCore > 1 ? ` (${cnt}/${visWithCore} runs)` : "";
        return `<option value="${val}" ${activeMode === val ? "selected" : ""}>@${st.toLocaleString()}${suffix}</option>`;
      }).join("");

      alignSel.innerHTML =
        `<option value="best" ${activeMode === "best" ? "selected" : ""}>Per-Run: ★ Best CORE (Default)</option>` +
        (activeMode === "custom" ? `<option value="custom" selected>Per-Run: Custom Steps</option>` : "") +
        `<option value="latest" ${activeMode === "latest" ? "selected" : ""}>All → Latest CORE</option>` +
        (stepOptionsHtml ? `<optgroup label="Align Visible Runs to Step">${stepOptionsHtml}</optgroup>` : "");
    }

    function bindCoreStepSelects(tbl) {
      tbl.querySelectorAll("select[data-core-run-step]").forEach(selEl => {
        selEl.addEventListener("change", () => {
          const rName = selEl.dataset.coreRunStep;
          const val = selEl.value;
          if (!rName) return;
          if (val === "best") {
            delete state.coreStepByRun[rName];
          } else {
            state.coreStepByRun[rName] = val;
          }
          delete state.coreApproxTargetByRun[rName];
          const stillCustom = Object.keys(state.coreStepByRun).some(k => state.coreStepByRun[k] && state.coreStepByRun[k] !== "best");
          state.coreAlignMode = stillCustom ? "custom" : "best";
          savePersistedState();
          renderCoreTable();
        });
      });
    }

    function shortTaskLabel(t) {
      return t
        .replace(/^bigbench_/, "bb_")
        .replace(/^agi_eval_/, "agi_")
        .replace(/_zeroshot$/, "_0s")
        .replace(/_language_identification$/, "_lang_id")
        .replace(/_repeat_copy_logic$/, "_repeat_copy");
    }

    function renderCoreTable() {
      const tbl = document.getElementById("core-table");
      const banner = document.getElementById("core-ref-banner");
      const v2Mode = isCoreV2Mode();
      const coreLbl = activeCoreModeLabel();
      const tiers = activeGpt2TierThresholds();
      document.getElementById("core-matrix-title").textContent = v2Mode
        ? "DCLM 22-Task COREv2 (Semantic 25% Baseline) & COREnc Matrix"
        : "DCLM 22-Task COREnc (nanochat Parity) & COREv2 Matrix";

      const gpt2Refs = Array.isArray(DATA.gpt2CoreRefs) ? DATA.gpt2CoreRefs : [];
      const gpt2Small = gpt2Refs[0] || {
        label: "GPT-2 124M",
        coreMetric: DATA.gpt2CoreRef,
        coreV2Metric: DATA.gpt2CoreV2Ref,
        tasks: {},
        v2Tasks: {}
      };
      const gpt2SmallActiveTasks = getRefActiveTaskMap(gpt2Small);
      const gpt2SmallClean20 = computeClean20CoreMean(gpt2SmallActiveTasks);
      const gpt2SmallClean19 = computeClean19SharedMean(gpt2SmallActiveTasks);

      const visOrdered = orderedVisibleRuns();
      const selByRun = new Map();
      visOrdered.forEach(r => selByRun.set(r.name, resolveRunCoreSelection(r)));
      const anchor = getAnchorRun();
      if (anchor && !selByRun.has(anchor.name)) {
        selByRun.set(anchor.name, resolveRunCoreSelection(anchor));
      }

      syncCoreAlignmentControls(visOrdered, selByRun);

      const beat124Count = visOrdered.filter(r => {
        const ev = selByRun.get(r.name)?.ev;
        const cm = ev ? getEvalActiveCoreMetric(ev) : getRunActiveBestCore(r);
        return cm != null && cm >= tiers.small;
      }).length;
      const customVisCount = visOrdered.filter(r => (selByRun.get(r.name)?.selValue || "best") !== "best").length;
      const customNoteHtml = customVisCount > 0
        ? ` <span class="badge-warn-pill">${customVisCount} custom step${customVisCount === 1 ? "" : "s"} active</span>`
        : "";

      banner.innerHTML = `
        <div>
          <strong>OpenAI GPT-2 ${esc(coreLbl)} Reference Ladder:</strong>
          124M = <strong>${tiers.small.toFixed(4)}</strong> &middot;
          Medium 355M = <strong>${tiers.medium.toFixed(4)}</strong> &middot;
          Large 774M = <strong>${tiers.large.toFixed(4)}</strong> &middot;
          XL 1.5B = <strong>${tiers.xl.toFixed(4)}</strong>
        </div>
        <div>
          <span class="badge-hit">${beat124Count}/${visOrdered.length} visible runs ≥ GPT-2 124M (${esc(coreLbl)})</span>${customNoteHtml}
        </div>`;

      const allTasks = (DATA.coreTasks && DATA.coreTasks.length)
        ? [...DATA.coreTasks]
        : Object.keys(gpt2SmallActiveTasks || {}).sort();

      if (!allTasks.length) {
        tbl.innerHTML = `<tbody><tr><td class="sub" style="padding:18px;">No DCLM CORE tasks logged yet.</td></tr></tbody>`;
        return;
      }

      const anchorSel = anchor ? selByRun.get(anchor.name) : null;
      const anchorEv = anchorSel ? anchorSel.ev : null;
      const anchorV2Metric = anchorEv && anchorEv.coreV2Metric != null ? anchorEv.coreV2Metric : null;
      const anchorNcMetric = anchorEv ? (anchorEv.coreNcMetric ?? anchorEv.coreMetric ?? null) : null;
      const anchorMap = getEvalActiveTaskMap(anchorEv) || {};
      const anchorClean20 = computeClean20CoreMean(anchorMap);
      const anchorSharedMap = (anchorEv && anchorEv.coreV2Centered && Object.keys(anchorEv.coreV2Centered).length)
        ? anchorEv.coreV2Centered
        : (anchorEv && !anchorEv.isChatCore ? anchorEv.coreCentered : null);
      const anchorClean19 = computeClean19SharedMean(anchorSharedMap);

      let activeRunCols = visOrdered.map(r => {
        const sel = selByRun.get(r.name);
        return { r, ev: sel ? sel.ev : null, sel };
      });
      if (state.coreLayout === "top" && activeRunCols.length > 8) {
        const pinned = [];
        const seen = new Set();
        const pushUnique = item => {
          if (item && !seen.has(item.r.name)) { seen.add(item.r.name); pinned.push(item); }
        };
        pushUnique(activeRunCols.find(x => anchor && x.r.name === anchor.name));
        activeRunCols.filter(x => x.r.isActive).forEach(pushUnique);
        activeRunCols.filter(x => x.sel && x.sel.selValue !== "best").forEach(item => {
          if (pinned.length < 10) pushUnique(item);
        });
        [...activeRunCols]
          .sort((a, b) => ((b.ev ? getEvalActiveCoreMetric(b.ev) : null) ?? getRunActiveBestCore(b.r) ?? -9) - ((a.ev ? getEvalActiveCoreMetric(a.ev) : null) ?? getRunActiveBestCore(a.r) ?? -9))
          .slice(0, 8)
          .forEach(item => { if (pinned.length < 8) pushUnique(item); });
        activeRunCols = pinned;
      }

      // Sort tasks based on active per-run selected CORE evaluations
      const sortedTasks = [...allTasks].sort((ta, tb) => {
        if (state.coreTaskSort === "star_desc") {
          return (anchorMap[tb] ?? -9) - (anchorMap[ta] ?? -9);
        }
        if (state.coreTaskSort === "star_asc") {
          return (anchorMap[ta] ?? 9) - (anchorMap[tb] ?? 9);
        }
        if (state.coreTaskSort === "vs_gpt2") {
          const da = (anchorMap[ta] ?? -9) - (gpt2SmallActiveTasks[ta] ?? 0);
          const db = (anchorMap[tb] ?? -9) - (gpt2SmallActiveTasks[tb] ?? 0);
          return db - da;
        }
        if (state.coreTaskSort === "spread_desc") {
          const spread = t => {
            const vs = visOrdered
              .map(r => { const tm = getEvalActiveTaskMap(selByRun.get(r.name)?.ev); return tm ? tm[t] : null; })
              .filter(v => v != null);
            return vs.length > 1 ? (Math.max(...vs) - Math.min(...vs)) : 0;
          };
          return spread(tb) - spread(ta);
        }
        return ta.localeCompare(tb);
      });

      const isDelta = state.coreValMode === "delta" && anchorEv != null;
      const showRefs = state.showGpt2CoreRefs;
      const v2SmallThreshold = DATA.gpt2CoreV2Ref ?? 0.1102;
      const ncSmallThreshold = DATA.gpt2CoreRef ?? 0.1139;

      const buildRunV2Td = (r, ev, isStar) => {
        const cmV2 = ev && ev.coreV2Metric != null ? ev.coreV2Metric : null;
        if (cmV2 != null) {
          if (isDelta && !isStar && anchorV2Metric != null) {
            const d = cmV2 - anchorV2Metric;
            const cls = d >= 0 ? "delta-good" : "delta-bad";
            return `<td class="mono ${cls}"><strong>${d >= 0 ? "+" : ""}${d.toFixed(4)}</strong></td>`;
          }
          const beat = cmV2 >= v2SmallThreshold ? "heat-beat-gpt2" : "";
          return `<td class="mono ${beat}"><strong>${cmV2.toFixed(4)}</strong></td>`;
        }
        const ncOnly = (ev ? getEvalCoreNcMetric(ev) : null) ?? getRunBestCoreNc(r);
        if (ncOnly != null) {
          return `<td class="sub mono" title="${esc(UNBACKFILLED_CORE_V2_TIP)}">— (COREnc: ${ncOnly.toFixed(4)})</td>`;
        }
        return `<td class="sub mono">—</td>`;
      };

      const buildRunNcTd = (r, ev, isStar) => {
        const cmNc = ev ? (ev.coreNcMetric ?? ev.coreMetric ?? null) : null;
        if (cmNc == null) return `<td class="sub mono">—</td>`;
        if (isDelta && !isStar && anchorNcMetric != null) {
          const d = cmNc - anchorNcMetric;
          const cls = d >= 0 ? "delta-good" : "delta-bad";
          return `<td class="mono ${cls}"><strong>${d >= 0 ? "+" : ""}${d.toFixed(4)}</strong></td>`;
        }
        const beat = (!ev.isChatCore && cmNc >= ncSmallThreshold) ? "heat-beat-gpt2" : "";
        return `<td class="mono ${beat}"><strong>${cmNc.toFixed(4)}</strong></td>`;
      };

      if (state.coreLayout === "transposed") {
        // Runs (and optional GPT-2 refs) as rows × COREv2 Mean + COREnc Mean + Clean 20-Task Mean + 22 compact task columns
        const taskThs = sortedTasks.map(t => {
          const v2Sfx = (v2Mode && CORE_V2_SEMANTIC_TASKS.has(t)) ? " [v2 25%]" : "";
          return `<th class="mono" title="${esc(t + v2Sfx)}" style="font-size:10.5px;white-space:nowrap;">${esc(shortTaskLabel(t))}</th>`;
        }).join("");

        const runRowsHtml = visOrdered.map(r => {
          const sel = selByRun.get(r.name);
          const ev = sel ? sel.ev : null;
          const isStar = Boolean(anchor && r.name === anchor.name);
          const activeMap = getEvalActiveTaskMap(ev);
          const c20 = activeMap ? computeClean20CoreMean(activeMap) : null;
          const clean20Cell = c20 != null
            ? (isDelta && anchorClean20 != null && !isStar
                ? `<span class="${c20 - anchorClean20 >= 0 ? "delta-good" : "delta-bad"}">${c20 - anchorClean20 >= 0 ? "+" : ""}${(c20 - anchorClean20).toFixed(4)}</span>`
                : c20.toFixed(4))
            : "—";
          const stepLbl = ev ? `@${ev.step.toLocaleString()}` : "";
          const unbackfilledTip = (v2Mode && !activeMap && ((ev ? getEvalCoreNcMetric(ev) : null) ?? getRunBestCoreNc(r)) != null)
            ? ` title="${esc(UNBACKFILLED_CORE_V2_TIP)}"`
            : "";
          const cells = sortedTasks.map(t => {
            const v = activeMap ? activeMap[t] : null;
            if (v == null) return `<td class="sub mono"${unbackfilledTip}>—</td>`;
            const ref124 = gpt2SmallActiveTasks ? gpt2SmallActiveTasks[t] : null;
            if (isDelta && !isStar) {
              const av = anchorMap[t];
              if (av == null) return `<td class="sub mono">—</td>`;
              const d = v - av;
              const cls = d > 0.005 ? "delta-good" : (d < -0.005 ? "delta-bad" : "sub");
              return `<td class="mono ${cls}" title="${esc(r.name)} (${stepLbl}) · ${esc(t)}: ${v.toFixed(4)} (Δ=${d >= 0 ? "+" : ""}${d.toFixed(4)})">${d >= 0 ? "+" : ""}${d.toFixed(3)}</td>`;
            }
            const beatCls = (ref124 != null && v >= ref124) ? "heat-beat-gpt2" : "";
            return `<td class="mono ${beatCls}" title="${esc(r.name)} (${stepLbl}) · ${esc(t)}: ${v.toFixed(4)}">${v.toFixed(3)}</td>`;
          }).join("");

          return `<tr>
            <td class="sticky-col" style="white-space:nowrap;">
              <span class="run-dot" style="background:${runColor(r)};margin-right:5px;"></span>
              ${prBadgeHtml(r)}
              <strong style="margin-left:3px;">${isStar ? '<span style="color:var(--run-star)">★ </span>' : ""}${esc(r.name)}</strong>
              ${renderRunCoreStepSelectHtml(r, sel, true)}
            </td>
            ${buildRunV2Td(r, ev, isStar)}
            ${buildRunNcTd(r, ev, isStar)}
            <td class="mono ${c20 != null && gpt2SmallClean20 != null && c20 >= gpt2SmallClean20 ? "heat-beat-gpt2" : ""}"${c20 == null ? unbackfilledTip : ""}>${clean20Cell}</td>
            ${cells}
          </tr>`;
        }).join("");

        const refRowsHtml = showRefs ? gpt2Refs.map(ref => {
          const refActiveMap = getRefActiveTaskMap(ref);
          const refV2 = getRefCoreV2Metric(ref);
          const refNc = getRefCoreNcMetric(ref);
          const refC20 = computeClean20CoreMean(refActiveMap);
          const refV2Cell = refV2 == null
            ? "—"
            : ((isDelta && anchorV2Metric != null)
                ? `${refV2 - anchorV2Metric >= 0 ? "+" : ""}${(refV2 - anchorV2Metric).toFixed(4)}`
                : `<strong>${refV2.toFixed(4)}</strong>`);
          const refNcCell = refNc == null
            ? "—"
            : ((isDelta && anchorNcMetric != null)
                ? `${refNc - anchorNcMetric >= 0 ? "+" : ""}${(refNc - anchorNcMetric).toFixed(4)}`
                : `<strong>${refNc.toFixed(4)}</strong>`);
          const refCleanCell = refC20 == null
            ? "—"
            : ((isDelta && anchorClean20 != null)
                ? `${refC20 - anchorClean20 >= 0 ? "+" : ""}${(refC20 - anchorClean20).toFixed(4)}`
                : refC20.toFixed(4));
          const cells = sortedTasks.map(t => {
            const v = refActiveMap ? refActiveMap[t] : null;
            if (v == null) return `<td class="ref-col-td sub mono">—</td>`;
            if (isDelta && anchorMap[t] != null) {
              const d = v - anchorMap[t];
              return `<td class="ref-col-td mono sub" title="${esc(ref.label)} (${esc(coreLbl)}) · ${esc(t)}: ${v.toFixed(4)}">${d >= 0 ? "+" : ""}${d.toFixed(3)}</td>`;
            }
            return `<td class="ref-col-td mono" title="${esc(ref.label)} (${esc(coreLbl)}) · ${esc(t)}: ${v.toFixed(4)}">${v.toFixed(3)}</td>`;
          }).join("");
          return `<tr>
            <td class="sticky-col ref-col-td" style="white-space:nowrap;"><strong>◆ ${esc(ref.label)}</strong> <span class="sub mono">(OpenAI)</span></td>
            <td class="ref-col-td mono">${refV2Cell}</td>
            <td class="ref-col-td mono">${refNcCell}</td>
            <td class="ref-col-td mono">${refCleanCell}</td>
            ${cells}
          </tr>`;
        }).join("") : "";

        tbl.innerHTML = `<thead><tr>
          <th class="sticky-col">Run / Reference Model</th>
          <th title="COREv2: Corrected 22-Task Semantic Mean (25% 4-choice baseline)">COREv2 Mean${v2Mode ? " ★" : ""}</th>
          <th title="COREnc: Upstream nanochat Parity 22-Task Mean">COREnc Mean${!v2Mode ? " ★" : ""}</th>
          <th title="Clean 20-Task Mean (ex-BoolQ, ex-CSQA) in active ${esc(coreLbl)} mode">Clean 20 (ex-BQ/CSQA)</th>
          ${taskThs}
        </tr></thead><tbody>${runRowsHtml}${refRowsHtml}</tbody>`;
        bindCoreStepSelects(tbl);
        return;
      }

      // Standard Orientation: Tasks as Rows (sticky Col 1) × Selected/Top Runs + 4 GPT-2 Reference Tiers
      const runHdrs = activeRunCols.map(({ r, sel }) => {
        const isStar = Boolean(anchor && r.name === anchor.name);
        return `<th style="min-width:148px;">
          <div style="display:flex;align-items:center;gap:4px;flex-wrap:wrap;"><span class="run-dot" style="background:${runColor(r)};"></span>${isStar ? '<span style="color:var(--run-star)">★</span>' : ""}${prBadgeHtml(r)}<span>${esc(r.name)}</span></div>
          ${renderRunCoreStepSelectHtml(r, sel, false)}
        </th>`;
      }).join("");

      const refHdrs = showRefs ? gpt2Refs.map(ref => `
        <th class="ref-col-hdr" style="min-width:104px;">
          <div>◆ ${esc(ref.label)}</div>
          <div class="sub mono" style="font-weight:400;">OpenAI ${esc(coreLbl)}</div>
        </th>`).join("") : "";

      const v2RunTds = activeRunCols.map(({ r, ev }) => buildRunV2Td(r, ev, Boolean(anchor && r.name === anchor.name))).join("");
      const v2RefTds = showRefs ? gpt2Refs.map(ref => {
        const rv2 = getRefCoreV2Metric(ref);
        if (rv2 == null) return `<td class="ref-col-td sub mono">—</td>`;
        if (isDelta && anchorV2Metric != null) {
          const d = rv2 - anchorV2Metric;
          return `<td class="ref-col-td mono sub"><strong>${d >= 0 ? "+" : ""}${d.toFixed(4)}</strong></td>`;
        }
        return `<td class="ref-col-td mono"><strong>${rv2.toFixed(4)}</strong></td>`;
      }).join("") : "";

      const ncRunTds = activeRunCols.map(({ r, ev }) => buildRunNcTd(r, ev, Boolean(anchor && r.name === anchor.name))).join("");
      const ncRefTds = showRefs ? gpt2Refs.map(ref => {
        const rnc = getRefCoreNcMetric(ref);
        if (rnc == null) return `<td class="ref-col-td sub mono">—</td>`;
        if (isDelta && anchorNcMetric != null) {
          const d = rnc - anchorNcMetric;
          return `<td class="ref-col-td mono sub"><strong>${d >= 0 ? "+" : ""}${d.toFixed(4)}</strong></td>`;
        }
        return `<td class="ref-col-td mono"><strong>${rnc.toFixed(4)}</strong></td>`;
      }).join("") : "";

      const clean20RunTds = activeRunCols.map(({ r, ev }) => {
        const activeMap = getEvalActiveTaskMap(ev);
        const c20 = activeMap ? computeClean20CoreMean(activeMap) : null;
        if (c20 == null) {
          const unbackTip = (v2Mode && ((ev ? getEvalCoreNcMetric(ev) : null) ?? getRunBestCoreNc(r)) != null)
            ? ` title="${esc(UNBACKFILLED_CORE_V2_TIP)}"`
            : "";
          return `<td class="sub mono"${unbackTip}>—</td>`;
        }
        const isStar = Boolean(anchor && r.name === anchor.name);
        if (isDelta && !isStar && anchorClean20 != null) {
          const d = c20 - anchorClean20;
          const cls = d >= 0 ? "delta-good" : "delta-bad";
          return `<td class="mono ${cls}">${d >= 0 ? "+" : ""}${d.toFixed(4)}</td>`;
        }
        const beat = (gpt2SmallClean20 != null && c20 >= gpt2SmallClean20) ? "heat-beat-gpt2" : "";
        return `<td class="mono ${beat}">${c20.toFixed(4)}</td>`;
      }).join("");

      const clean20RefTds = showRefs ? gpt2Refs.map(ref => {
        const refC20 = computeClean20CoreMean(getRefActiveTaskMap(ref));
        if (refC20 == null) return `<td class="ref-col-td sub mono">—</td>`;
        if (isDelta && anchorClean20 != null) {
          const d = refC20 - anchorClean20;
          return `<td class="ref-col-td mono sub">${d >= 0 ? "+" : ""}${d.toFixed(4)}</td>`;
        }
        return `<td class="ref-col-td mono">${refC20.toFixed(4)}</td>`;
      }).join("") : "";

      const clean19RunTds = activeRunCols.map(({ r, ev }) => {
        const sharedSrc = (ev && ev.coreV2Centered && Object.keys(ev.coreV2Centered).length)
          ? ev.coreV2Centered
          : (ev && !ev.isChatCore ? ev.coreCentered : null);
        const c19 = sharedSrc ? computeClean19SharedMean(sharedSrc) : null;
        if (c19 == null) return `<td class="sub mono">—</td>`;
        const isStar = Boolean(anchor && r.name === anchor.name);
        if (isDelta && !isStar && anchorClean19 != null) {
          const d = c19 - anchorClean19;
          const cls = d >= 0 ? "delta-good" : "delta-bad";
          return `<td class="mono ${cls}">${d >= 0 ? "+" : ""}${d.toFixed(4)}</td>`;
        }
        const beat = (gpt2SmallClean19 != null && c19 >= gpt2SmallClean19) ? "heat-beat-gpt2" : "";
        return `<td class="mono ${beat}">${c19.toFixed(4)}</td>`;
      }).join("");

      const clean19RefTds = showRefs ? gpt2Refs.map(ref => {
        const refC19 = computeClean19SharedMean(getRefActiveTaskMap(ref));
        if (refC19 == null) return `<td class="ref-col-td sub mono">—</td>`;
        if (isDelta && anchorClean19 != null) {
          const d = refC19 - anchorClean19;
          return `<td class="ref-col-td mono sub">${d >= 0 ? "+" : ""}${d.toFixed(4)}</td>`;
        }
        return `<td class="ref-col-td mono">${refC19.toFixed(4)}</td>`;
      }).join("") : "";

      const beatCountTds = activeRunCols.map(({ r, ev }) => {
        const activeMap = getEvalActiveTaskMap(ev);
        if (!activeMap) {
          const unbackTip = (v2Mode && ((ev ? getEvalCoreNcMetric(ev) : null) ?? getRunBestCoreNc(r)) != null)
            ? ` title="${esc(UNBACKFILLED_CORE_V2_TIP)}"`
            : "";
          return `<td class="sub mono"${unbackTip}>—</td>`;
        }
        let wins = 0, tot = 0;
        sortedTasks.forEach(t => {
          if (activeMap[t] != null && gpt2SmallActiveTasks && gpt2SmallActiveTasks[t] != null) {
            tot += 1;
            if (activeMap[t] >= gpt2SmallActiveTasks[t]) wins += 1;
          }
        });
        return `<td class="mono sub">${tot ? `${wins}/${tot} tasks` : "—"}</td>`;
      }).join("");

      const beatCountRefTds = showRefs ? gpt2Refs.map((ref, idx) =>
        `<td class="ref-col-td mono sub">${idx === 0 ? "baseline" : "tier +" + idx}</td>`
      ).join("") : "";

      const taskRows = sortedTasks.map(task => {
        const vals = activeRunCols.map(({ ev }) => {
          const tm = getEvalActiveTaskMap(ev);
          return (tm && tm[task] != null) ? tm[task] : null;
        });
        const finite = vals.filter(v => v != null);
        const topRunVal = finite.length > 1 ? Math.max(...finite) : null;
        const ref124 = gpt2SmallActiveTasks ? gpt2SmallActiveTasks[task] : null;

        const runTds = activeRunCols.map(({ r, ev }, idx) => {
          const v = vals[idx];
          if (v == null) {
            const unbackTip = (v2Mode && ((ev ? getEvalCoreNcMetric(ev) : null) ?? getRunBestCoreNc(r)) != null)
              ? ` title="${esc(UNBACKFILLED_CORE_V2_TIP)}"`
              : "";
            return `<td class="sub mono"${unbackTip}>—</td>`;
          }
          const isStar = Boolean(anchor && r.name === anchor.name);
          if (isDelta && !isStar) {
            const av = anchorMap[task];
            if (av == null) return `<td class="sub mono">—</td>`;
            const d = v - av;
            const cls = d > 0.005 ? "delta-good" : (d < -0.005 ? "delta-bad" : "sub");
            return `<td class="mono ${cls}">${d >= 0 ? "+" : ""}${d.toFixed(4)}</td>`;
          }
          const isTop = topRunVal != null && Math.abs(v - topRunVal) < 1e-9;
          const cls = isTop ? "heat-top-task" : ((ref124 != null && v >= ref124) ? "heat-beat-gpt2" : "");
          return `<td class="mono ${cls}">${v.toFixed(4)}</td>`;
        }).join("");

        const refTds = showRefs ? gpt2Refs.map(ref => {
          const refMap = getRefActiveTaskMap(ref);
          const rv = refMap ? refMap[task] : null;
          if (rv == null) return `<td class="ref-col-td sub mono">—</td>`;
          if (isDelta && anchorMap[task] != null) {
            const d = rv - anchorMap[task];
            return `<td class="ref-col-td mono sub">${d >= 0 ? "+" : ""}${d.toFixed(4)}</td>`;
          }
          return `<td class="ref-col-td mono">${rv.toFixed(4)}</td>`;
        }).join("") : "";

        const v2TaskTag = (v2Mode && CORE_V2_SEMANTIC_TASKS.has(task))
          ? ' <span class="scale-tag mono" title="COREv2 semantic answer extraction at true 25.0% (1/4) baseline">v2 25%</span>'
          : "";
        return `<tr>
          <td class="sticky-col mono" style="white-space:nowrap;font-weight:550;">${esc(task)}${v2TaskTag}</td>
          ${runTds}${refTds}
        </tr>`;
      }).join("");

      const v2SummaryRow = `<tr><td class="sticky-col ${v2Mode ? "" : "sub"}" title="COREv2: Corrected 22-task DCLM CORE mean scoring extracted semantic answer strings at the true 25.0% (1/4) random baseline on commonsense_qa, bigbench_language_identification, and agi_eval_lsat_ar"><strong>COREv2 Mean (22-Task Semantic)</strong>${v2Mode ? ' <span class="pr-badge mono">ACTIVE</span>' : ""}</td>${v2RunTds}${v2RefTds}</tr>`;
      const ncSummaryRow = `<tr><td class="sticky-col ${!v2Mode ? "" : "sub"}" title="COREnc: Unmodified upstream karpathy/nanochat 22-task CORE mean (0% letter baseline on A/B/C/D tasks) for 1:1 external comparison"><strong>COREnc Mean (nanochat Upstream)</strong>${!v2Mode ? ' <span class="pr-badge mono">ACTIVE</span>' : ""}</td>${ncRunTds}${ncRefTds}</tr>`;
      const orderedSummaryRows = v2Mode ? `${v2SummaryRow}${ncSummaryRow}` : `${ncSummaryRow}${v2SummaryRow}`;

      tbl.innerHTML = `<thead><tr>
        <th class="sticky-col">DCLM Benchmark Task (${sortedTasks.length} · ${esc(coreLbl)})</th>
        ${runHdrs}${refHdrs}
      </tr></thead>
      <tbody>
        ${orderedSummaryRows}
        <tr class="clean20-row"><td class="sticky-col sub" title="Mean across the 20 DCLM CORE tasks excluding prior-sensitive boolq and commonsense_qa (under active ${esc(coreLbl)} mode)"><strong>Clean 20-Task Mean (ex-BoolQ, ex-CSQA)</strong></td>${clean20RunTds}${clean20RefTds}</tr>
        <tr class="clean20-row"><td class="sticky-col sub" title="Shared 19-task mean excluding the 3 A/B/C/D tasks (commonsense_qa, bigbench_language_identification, agi_eval_lsat_ar) — invariant across COREv2 and COREnc"><strong>Clean 19-Task Shared Mean (ex-ABCD)</strong></td>${clean19RunTds}${clean19RefTds}</tr>
        <tr><td class="sticky-col sub">Tasks ≥ OpenAI GPT-2 124M (${esc(coreLbl)})</td>${beatCountTds}${beatCountRefTds}</tr>
        ${taskRows}
      </tbody>`;
      bindCoreStepSelects(tbl);
    }

    /* TABS 3, 4, 5: Zero-Horizontal-Scroll Canary Completion Cards & Timelines */
    function catBadgeHtml(cat) {
      const low = String(cat || "General").toLowerCase();
      let cls = "";
      if (low.includes("fact")) cls = "cat-factual";
      else if (low.includes("reason")) cls = "cat-reasoning";
      else if (low.includes("math")) cls = "cat-math";
      else if (low.includes("code")) cls = "cat-code";
      else if (low.includes("synt")) cls = "cat-syntax";
      else if (low.includes("lex")) cls = "cat-lexical";
      return `<span class="cat-badge ${cls}">${esc(cat || "General")}</span>`;
    }

    function escapeRegex(str) {
      return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    }

    function findScopeEndIndex(raw, scopeMode) {
      if (scopeMode === "full") return raw.length;
      if (scopeMode === "first_line") {
        const nl = raw.indexOf("\n");
        return nl >= 0 ? nl : raw.length;
      }
      let i = 0;
      while (i < raw.length && /\s/.test(raw[i])) i++;
      for (; i < raw.length; i++) {
        const ch = raw[i];
        if (ch === "\n" || ch === "!" || ch === "?" || ch === ";") return i;
        if (ch === ".") {
          const prevDigit = i > 0 && raw[i - 1] >= "0" && raw[i - 1] <= "9";
          const nextDigit = i + 1 < raw.length && raw[i + 1] >= "0" && raw[i + 1] <= "9";
          if (!(prevDigit && nextDigit)) return i;
        }
      }
      return raw.length;
    }

    function highlightExpectedHtml(text, promptOrList, isHit = true) {
      const raw = String(text ?? "");
      if (!raw) return '<span class="sub">—</span>';
      if (!isHit) return esc(raw);
      const isObj = promptOrList && !Array.isArray(promptOrList) && typeof promptOrList === "object";
      const expectedList = isObj ? promptOrList.expected : promptOrList;
      const scopeMode = isObj && promptOrList.scope ? promptOrList.scope : "first_sentence";
      const caseSens = Boolean(isObj && promptOrList.caseSensitive);
      const needles = (expectedList || []).map(x => String(x || "").trim()).filter(Boolean);
      if (!needles.length) return esc(raw);

      const scopeEnd = findScopeEndIndex(raw, scopeMode);
      const activeText = raw.slice(0, scopeEnd);
      const rxFlags = caseSens ? "g" : "gi";
      const intervals = [];
      needles.forEach(needle => {
        let rx;
        if (/^\d+$/.test(needle)) {
          rx = new RegExp(`(?<![0-9])(?<!\\d\\.)${escapeRegex(needle)}(?![0-9])(?!\\.\\d)`, "g");
        } else if (/^[a-zA-Z0-9]+$/.test(needle)) {
          rx = new RegExp(`\\b${escapeRegex(needle)}\\b`, rxFlags);
        } else {
          rx = new RegExp(escapeRegex(needle), rxFlags);
        }
        let m;
        while ((m = rx.exec(activeText)) !== null) {
          if (m[0].length > 0) intervals.push([m.index, m.index + m[0].length]);
          if (rx.lastIndex === m.index) rx.lastIndex++;
        }
      });

      if (!intervals.length) return esc(raw);
      intervals.sort((a, b) => a[0] - b[0] || (b[1] - b[0]) - (a[1] - a[0]));
      const merged = [intervals[0]];
      for (let i = 1; i < intervals.length; i++) {
        const prev = merged[merged.length - 1];
        const cur = intervals[i];
        if (cur[0] < prev[1]) {
          if (cur[1] > prev[1]) prev[1] = cur[1];
        } else {
          merged.push(cur);
        }
      }

      let out = "", cursor = 0;
      merged.forEach(([s, e]) => {
        if (s > cursor) out += esc(raw.slice(cursor, s));
        out += `<mark class="kw-hit">${esc(raw.slice(s, e))}</mark>`;
        cursor = e;
      });
      if (cursor < raw.length) out += esc(raw.slice(cursor));
      return out;
    }

    function pickEvalWithCompletions(run, modeOrStep) {
      const evs = Object.values(run.evals || {})
        .filter(e => e.completions && Object.keys(e.completions).length > 0)
        .sort((a, b) => a.step - b.step);
      if (!evs.length) return null;
      if (modeOrStep === "latest") return evs[evs.length - 1];
      if (modeOrStep === "best") {
        if (run.bestValBpbStep != null) {
          const exact = evs.find(e => e.step === run.bestValBpbStep);
          if (exact) return exact;
        }
        return [...evs].sort((a, b) => (a.valBpb ?? 999) - (b.valBpb ?? 999))[0] || evs[evs.length - 1];
      }
      if (typeof modeOrStep === "number") {
        let chosen = null;
        evs.forEach(e => { if (e.step <= modeOrStep) chosen = e; });
        return chosen || evs[0];
      }
      return evs[evs.length - 1];
    }

    function promptMatchesFilters(prompt, runRecords) {
      if (state.catFilter !== "all" && prompt.category !== state.catFilter) return false;
      const q = state.search.trim().toLowerCase();
      if (q) {
        const hitMeta = prompt.id.toLowerCase().includes(q) ||
          prompt.category.toLowerCase().includes(q) ||
          prompt.prompt.toLowerCase().includes(q) ||
          (prompt.expected || []).some(e => e.toLowerCase().includes(q));
        const hitComp = runRecords.some(rec => String(rec.comp || "").toLowerCase().includes(q));
        if (!hitMeta && !hitComp) return false;
      }
      const present = runRecords.filter(rec => rec.comp != null);
      if (state.statusFilter === "pass") {
        if (!present.some(rec => rec.hit)) return false;
      } else if (state.statusFilter === "fail") {
        if (!present.some(rec => !rec.hit)) return false;
      } else if (state.statusFilter === "differs") {
        if (present.length > 1) {
          const hitsSet = new Set(present.map(rec => Boolean(rec.hit)));
          const txtSet = new Set(present.map(rec => String(rec.comp || "").trim()));
          if (hitsSet.size <= 1 && txtSet.size <= 1) return false;
        }
      }
      return true;
    }

    function renderPromptComparisonSet(containerId, runEvals, showJumpBtn = true) {
      const box = document.getElementById(containerId);
      const anchor = getAnchorRun();

      const matchingPrompts = [];
      DATA.prompts.forEach(p => {
        const recs = runEvals.map(({ r, ev }) => ({
          r,
          ev,
          comp: ev && ev.completions && p.id in ev.completions ? ev.completions[p.id] : null,
          hit: Boolean(ev && ev.hits && ev.hits[p.id])
        }));
        if (promptMatchesFilters(p, recs)) matchingPrompts.push({ p, recs });
      });

      if (containerId === "head2head-container") {
        document.getElementById("h2h-count-lbl").textContent =
          `${matchingPrompts.length}/${DATA.prompts.length} prompts × ${runEvals.length} runs`;
      }

      if (!matchingPrompts.length) {
        box.innerHTML = `<div class="card sub" style="text-align:center;padding:24px;">No canary prompts match the active category / status / search filter.</div>`;
        return;
      }

      if (state.canaryLayout === "cards") {
        box.innerHTML = matchingPrompts.map(({ p, recs }) => {
          const present = recs.filter(x => x.comp != null);
          const passCnt = present.filter(x => x.hit).length;
          const passCls = passCnt === present.length && present.length > 0
            ? "badge-hit"
            : (passCnt > 0 ? "badge-warn-pill" : "badge-miss");
          const expStr = (p.expected || []).join(" | ") || "open completion";

          const runCards = recs.map(({ r, ev, comp, hit }) => {
            const isStar = Boolean(anchor && r.name === anchor.name);
            const col = runColor(r);
            const metaStep = ev ? `@${(ev.step / 1000).toFixed(ev.step % 1000 === 0 ? 0 : 1)}k` : "—";
            const metaBpb = ev && ev.valBpb != null ? ` · ${ev.valBpb.toFixed(4)} bpb` : "";
            const statusBadge = comp == null
              ? `<span class="badge-miss">no eval</span>`
              : (hit ? `<span class="badge-hit">✓ PASS</span>` : `<span class="badge-miss">· FAIL</span>`);
            const bodyHtml = comp == null
              ? `<span class="sub">Not logged at this checkpoint</span>`
              : highlightExpectedHtml(comp, p, hit);
            return `<div class="run-comp-item ${isStar ? "is-star" : ""}">
              <div class="run-comp-meta">
                <span class="run-comp-name">
                  <span class="run-dot" style="background:${col};"></span>
                  ${isStar ? '<span style="color:var(--run-star)" title="★ Reference">★</span>' : ""}
                  ${prBadgeHtml(r)}
                  <span>${esc(r.name)}</span>
                  <span class="sub mono" style="font-weight:400;">(${esc(metaStep + metaBpb)})</span>
                </span>
                ${statusBadge}
              </div>
              <div class="run-comp-body">${bodyHtml}</div>
            </div>`;
          }).join("");

          const jumpBtn = showJumpBtn
            ? `<button type="button" class="mini-btn" data-jump-timeline="${esc(p.id)}" title="Inspect step-by-step completion timeline">Timeline →</button>`
            : "";

          return `<div class="prompt-card">
            <div class="prompt-card-head">
              <div style="min-width:0;flex:1;">
                <div class="prompt-card-title">
                  ${catBadgeHtml(p.category)}
                  <span class="mono">${esc(p.id)}</span>
                  <span class="target-pill mono">Target: ${esc(expStr)}</span>
                  <span class="${passCls} mono">${passCnt}/${present.length} passing</span>
                </div>
                <div class="prompt-text-line mono">"${esc(p.prompt)}"</div>
              </div>
              ${jumpBtn}
            </div>
            <div class="run-comp-grid">${runCards}</div>
          </div>`;
        }).join("");
      } else {
        // Optional Compact Matrix mode with sticky left column
        const hdr = runEvals.map(({ r, ev }) => {
          const isStar = Boolean(anchor && r.name === anchor.name);
          return `<th style="min-width:190px;">
            <div style="display:flex;align-items:center;gap:4px;flex-wrap:wrap;"><span class="run-dot" style="background:${runColor(r)};"></span>${isStar ? '<span style="color:var(--run-star)">★</span>' : ""}${prBadgeHtml(r)}<span>${esc(r.name)}</span></div>
            ${ev ? `<div class="sub mono" style="font-weight:400;">@${ev.step.toLocaleString()}${ev.valBpb != null ? " · " + ev.valBpb.toFixed(4) : ""}</div>` : ""}
          </th>`;
        }).join("");

        const rows = matchingPrompts.map(({ p, recs }) => {
          const expStr = (p.expected || []).join(" | ") || "—";
          const tds = recs.map(({ comp, hit }) => {
            if (comp == null) return `<td class="sub">—</td>`;
            const b = hit ? `<span class="badge-hit" style="margin-right:5px;">✓</span>` : `<span class="badge-miss" style="margin-right:5px;">·</span>`;
            return `<td class="mono" style="min-width:200px;white-space:pre-wrap;overflow-wrap:anywhere;">${b}${highlightExpectedHtml(comp, p, hit)}</td>`;
          }).join("");
          return `<tr>
            <td class="sticky-col" style="min-width:230px;max-width:290px;">
              <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                <strong>${esc(p.id)}</strong> ${catBadgeHtml(p.category)}
              </div>
              <div class="mono" style="margin-top:3px;overflow-wrap:anywhere;">"${esc(p.prompt)}"</div>
              <div class="sub mono" style="margin-top:2px;">Target: ${esc(expStr)}</div>
            </td>
            ${tds}
          </tr>`;
        }).join("");

        box.innerHTML = `<div class="section-box"><div class="table-scroll"><table>
          <thead><tr><th class="sticky-col">Canary Probe</th>${hdr}</tr></thead>
          <tbody>${rows}</tbody>
        </table></div></div>`;
      }

      box.querySelectorAll("button[data-jump-timeline]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.module = "timeline";
          state.timelinePromptId = btn.dataset.jumpTimeline;
          savePersistedState();
          syncControlsFromState();
          renderVisibleModules();
          window.scrollTo({ top: 0, behavior: "smooth" });
        });
      });
    }

    function renderHeadToHead() {
      const runs = orderedVisibleRuns();
      const runEvals = runs.map(r => ({ r, ev: pickEvalWithCompletions(r, state.h2hCkpt) }));
      renderPromptComparisonSet("head2head-container", runEvals, true);
    }

    function renderTimelinePills(filteredBase) {
      const bar = document.getElementById("timeline-prompt-pills");
      if (state.timelinePromptId !== "all" && !filteredBase.some(p => p.id === state.timelinePromptId)) {
        state.timelinePromptId = "all";
      }
      const curIdx = filteredBase.findIndex(p => p.id === state.timelinePromptId);
      const navHtml = filteredBase.length > 1 ? `
        <button type="button" class="mini-btn" data-tpnav="-1" title="Previous prompt">◀</button>
        <button type="button" class="mini-btn" data-tpnav="1" title="Next prompt">▶</button>` : "";
      const allBtn = `<button type="button" class="mini-btn ${state.timelinePromptId === "all" ? "active" : ""}" data-tpid="all">All (${filteredBase.length})</button>`;
      const pBtns = filteredBase.map((p, idx) =>
        `<button type="button" class="mini-btn mono ${state.timelinePromptId === p.id ? "active" : ""}" data-tpid="${esc(p.id)}" title="${esc(p.prompt)}">#${idx + 1} ${esc(p.id)}</button>`
      ).join("");
      bar.innerHTML = navHtml + allBtn + pBtns;

      bar.querySelectorAll("button[data-tpid]").forEach(b => {
        b.addEventListener("click", () => {
          state.timelinePromptId = b.dataset.tpid;
          savePersistedState();
          renderTimelines();
        });
      });
      bar.querySelectorAll("button[data-tpnav]").forEach(b => {
        b.addEventListener("click", () => {
          if (!filteredBase.length) return;
          const d = Number(b.dataset.tpnav);
          const next = curIdx < 0 ? (d > 0 ? 0 : filteredBase.length - 1) : (curIdx + d + filteredBase.length) % filteredBase.length;
          state.timelinePromptId = filteredBase[next].id;
          savePersistedState();
          renderTimelines();
        });
      });
    }

    function buildRunPromptTimeline(run, promptId) {
      const steps = Object.keys(run.evals || {}).map(Number).sort((a, b) => a - b);
      const raw = [];
      let passSteps = 0, firstPassStep = null;
      steps.forEach(s => {
        const ev = run.evals[String(s)];
        if (!ev || !ev.completions || !(promptId in ev.completions)) return;
        const comp = String(ev.completions[promptId] ?? "");
        const hit = Boolean(ev.hits && ev.hits[promptId]);
        if (hit) {
          passSteps += 1;
          if (firstPassStep == null) firstPassStep = s;
        }
        raw.push({
          startStep: s,
          endStep: s,
          count: 1,
          comp,
          hit,
          bpb: ev.valBpb
        });
      });

      let items = raw;
      if (state.timelineMode === "transitions" && raw.length > 1) {
        const collapsed = [{ ...raw[0] }];
        for (let i = 1; i < raw.length; i++) {
          const prev = collapsed[collapsed.length - 1];
          const cur = raw[i];
          if (cur.hit === prev.hit && cur.comp.trim() === prev.comp.trim()) {
            prev.endStep = cur.endStep;
            prev.count += 1;
            if (cur.bpb != null) prev.bpb = cur.bpb;
          } else {
            collapsed.push({ ...cur });
          }
        }
        items = collapsed;
      }
      return { rawCount: raw.length, passSteps, firstPassStep, items };
    }

    function renderTimelines() {
      const runs = orderedVisibleRuns();
      const anchor = getAnchorRun();
      const box = document.getElementById("timeline-container");

      const matchingBase = DATA.prompts.filter(p => {
        const latestRecs = runs.map(r => {
          const ev = pickEvalWithCompletions(r, "latest");
          const allComps = Object.values(r.evals || {})
            .map(e => e.completions ? e.completions[p.id] : null).filter(Boolean).join(" ");
          return {
            comp: allComps || null,
            hit: Boolean(ev && ev.hits && ev.hits[p.id])
          };
        });
        return promptMatchesFilters(p, latestRecs);
      });

      renderTimelinePills(matchingBase);
      const activePrompts = state.timelinePromptId === "all"
        ? matchingBase
        : matchingBase.filter(p => p.id === state.timelinePromptId);

      if (!activePrompts.length) {
        box.innerHTML = `<div class="card sub" style="text-align:center;padding:24px;">No canary timelines match the active filter.</div>`;
        return;
      }

      if (state.canaryLayout === "cards") {
        // Zero-horizontal-scroll stacked prompt cards with wrapping milestone transition chips per run
        box.innerHTML = activePrompts.map(p => {
          const expStr = (p.expected || []).join(" | ") || "open completion";
          const runRows = runs.map(r => {
            const isStar = Boolean(anchor && r.name === anchor.name);
            const col = runColor(r);
            const tl = buildRunPromptTimeline(r, p.id);
            if (!tl.rawCount) {
              return `<div class="timeline-run-row ${isStar ? "is-star" : ""}">
                <div class="timeline-run-hdr">
                  <span style="display:inline-flex;align-items:center;gap:5px;flex-wrap:wrap;"><span class="run-dot" style="background:${col};"></span>${prBadgeHtml(r)}<strong>${isStar ? "★ " : ""}${esc(r.name)}</strong></span>
                  <span class="sub mono">No completions logged</span>
                </div>
              </div>`;
            }
            const summaryBadge = tl.firstPassStep != null
              ? `<span class="badge-hit mono">1st ✓ @ ${(tl.firstPassStep / 1000).toFixed(tl.firstPassStep % 1000 === 0 ? 0 : 1)}k · ${tl.passSteps}/${tl.rawCount} evals</span>`
              : `<span class="badge-miss mono">0/${tl.rawCount} passing</span>`;
            const transNote = state.timelineMode === "transitions" && tl.rawCount > tl.items.length
              ? `<span class="sub mono" style="margin-left:6px;">(${tl.items.length} transitions)</span>`
              : "";

            const chips = tl.items.map(it => {
              const s0 = it.startStep >= 1000 ? `${(it.startStep / 1000).toFixed(it.startStep % 1000 === 0 ? 0 : 1)}k` : String(it.startStep);
              const s1 = it.endStep >= 1000 ? `${(it.endStep / 1000).toFixed(it.endStep % 1000 === 0 ? 0 : 1)}k` : String(it.endStep);
              const stepLbl = it.endStep > it.startStep ? `@${s0}–${s1} (${it.count}×)` : `@${s0}`;
              const bpbLbl = it.bpb != null ? ` · ${it.bpb.toFixed(4)}` : "";
              const badge = it.hit ? `<span class="badge-hit">✓ PASS</span>` : `<span class="badge-miss">· FAIL</span>`;
              return `<div class="step-chip-card ${it.hit ? "pass-card" : ""}">
                <div class="step-chip-top mono">
                  <span><strong>${esc(stepLbl)}</strong>${esc(bpbLbl)}</span>
                  ${badge}
                </div>
                <div class="run-comp-body">${highlightExpectedHtml(it.comp, p, it.hit)}</div>
              </div>`;
            }).join("");

            return `<div class="timeline-run-row ${isStar ? "is-star" : ""}">
              <div class="timeline-run-hdr">
                <span style="font-weight:650;display:inline-flex;align-items:center;gap:5px;flex-wrap:wrap;">
                  <span class="run-dot" style="background:${col};"></span>
                  ${isStar ? '<span style="color:var(--run-star)">★</span>' : ""}${prBadgeHtml(r)}<span>${esc(r.name)}</span>${transNote}
                </span>
                ${summaryBadge}
              </div>
              <div class="timeline-steps-wrap">${chips}</div>
            </div>`;
          }).join("");

          return `<div class="prompt-card">
            <div class="prompt-card-head">
              <div>
                <div class="prompt-card-title">
                  ${catBadgeHtml(p.category)}
                  <span class="mono">${esc(p.id)}</span>
                  <span class="target-pill mono">Target: ${esc(expStr)}</span>
                </div>
                <div class="prompt-text-line mono">"${esc(p.prompt)}"</div>
              </div>
            </div>
            <div class="timeline-run-list">${runRows}</div>
          </div>`;
        }).join("");
      } else {
        // Optional Compact Matrix timeline mode
        box.innerHTML = activePrompts.map(p => {
          const expStr = (p.expected || []).join(" | ") || "—";
          const hdr = runs.map(r =>
            `<th style="min-width:190px;"><span class="run-dot" style="background:${runColor(r)};margin-right:5px;"></span>${r.name === state.anchorRun ? "★ " : ""}${prBadgeHtml(r)} ${esc(r.name)}</th>`
          ).join("");
          const rawRows = [];
          DATA.allEvalSteps.forEach(s => {
            const cells = runs.map(r => {
              const ev = r.evals[String(s)];
              const comp = ev && ev.completions && (p.id in ev.completions) ? ev.completions[p.id] : null;
              const hit = Boolean(ev && ev.hits && ev.hits[p.id]);
              return { comp, hit };
            });
            if (cells.every(c => c.comp == null)) return;
            const sig = cells.map(c => `${c.hit ? 1 : 0}:${String(c.comp ?? "").trim()}`).join("\u0001");
            rawRows.push({ startStep: s, endStep: s, count: 1, cells, sig });
          });

          let entries = rawRows;
          if (state.timelineMode === "transitions" && rawRows.length > 1) {
            entries = [{ ...rawRows[0] }];
            for (let i = 1; i < rawRows.length; i++) {
              const prev = entries[entries.length - 1];
              if (rawRows[i].sig === prev.sig) {
                prev.endStep = rawRows[i].endStep;
                prev.count += 1;
              } else {
                entries.push({ ...rawRows[i] });
              }
            }
          }

          const trs = entries.map(ent => {
            const stepStr = ent.endStep > ent.startStep
              ? `${ent.startStep.toLocaleString()}..${ent.endStep.toLocaleString()} (${ent.count}×)`
              : ent.startStep.toLocaleString();
            const tds = ent.cells.map(c => {
              if (c.comp == null) return `<td class="sub">—</td>`;
              const b = c.hit ? `<span class="badge-hit" style="margin-right:5px;">✓</span>` : `<span class="badge-miss" style="margin-right:5px;">·</span>`;
              return `<td class="mono" style="white-space:pre-wrap;overflow-wrap:anywhere;">${b}${highlightExpectedHtml(c.comp, p, c.hit)}</td>`;
            }).join("");
            return `<tr><td class="sticky-col mono sub" style="white-space:nowrap;">${esc(stepStr)}</td>${tds}</tr>`;
          }).join("");

          return `<div class="prompt-card">
            <div class="prompt-card-head">
              <div>
                <div class="prompt-card-title">${catBadgeHtml(p.category)} <span class="mono">${esc(p.id)}</span> <span class="target-pill mono">Target: ${esc(expStr)}</span></div>
                <div class="prompt-text-line mono">"${esc(p.prompt)}"</div>
              </div>
            </div>
            <div class="table-scroll"><table>
              <thead><tr><th class="sticky-col">Step</th>${hdr}</tr></thead>
              <tbody>${trs || '<tr><td colspan="99" class="sub">No completions logged.</td></tr>'}</tbody>
            </table></div>
          </div>`;
        }).join("");
      }
    }

    function activeEvalStepsUnion() {
      const sSet = new Set();
      visibleRuns().forEach(r => {
        Object.values(r.evals || {}).forEach(e => {
          if (e.completions && Object.keys(e.completions).length > 0) sSet.add(e.step);
        });
      });
      const arr = Array.from(sSet).sort((a, b) => a - b);
      return arr.length ? arr : DATA.allEvalSteps;
    }

    function renderSnapshot() {
      const steps = activeEvalStepsUnion();
      const slider = document.getElementById("step-slider");
      const maxIdx = steps.length; // index == steps.length means "latest"
      slider.max = String(maxIdx);

      let curIdx = maxIdx;
      if (typeof state.snapshotStep === "number" && steps.length) {
        let bestI = 0, bestD = Infinity;
        steps.forEach((s, idx) => {
          const d = Math.abs(s - state.snapshotStep);
          if (d < bestD) { bestD = d; bestI = idx; }
        });
        curIdx = bestI;
      }
      slider.value = String(curIdx);

      const targetStep = curIdx >= steps.length ? "latest" : steps[curIdx];
      document.getElementById("step-slider-lbl").textContent =
        targetStep === "latest" ? "Latest Step" : `Step ${Number(targetStep).toLocaleString()}`;
      document.getElementById("snap-prev-btn").disabled = curIdx <= 0;
      document.getElementById("snap-next-btn").disabled = curIdx >= maxIdx;
      document.getElementById("snap-latest-btn").classList.toggle("active", targetStep === "latest");
      document.getElementById("snap-range-lbl").textContent = steps.length
        ? `${steps[0].toLocaleString()} .. ${steps[steps.length - 1].toLocaleString()} (${steps.length} milestones)`
        : "No steps";

      const runs = orderedVisibleRuns();
      const runEvals = runs.map(r => ({ r, ev: pickEvalWithCompletions(r, targetStep) }));

      const strip = document.getElementById("snapshot-metrics-strip");
      strip.innerHTML = runEvals.map(({ r, ev }) => {
        const isStar = r.name === state.anchorRun;
        const pBadge = prBadgeHtml(r) ? prBadgeHtml(r) + " " : "";
        if (!ev) return `<span><span class="run-dot" style="background:${runColor(r)};margin-right:4px;"></span>${pBadge}<strong>${esc(r.name)}</strong>: <span class="sub">no eval</span></span>`;
        const bits = [`@${ev.step.toLocaleString()}`];
        if (ev.valBpb != null) bits.push(`bpb=${ev.valBpb.toFixed(4)}`);
        const snapCoreVal = getEvalActiveCoreMetric(ev);
        if (snapCoreVal != null) {
          bits.push(`${activeCoreModeLabel()}=${snapCoreVal.toFixed(4)}`);
        } else if (isCoreV2Mode() && getEvalCoreNcMetric(ev) != null) {
          bits.push(`COREnc=${getEvalCoreNcMetric(ev).toFixed(4)}`);
        }
        if (ev.canaryPct != null) bits.push(`Can=${ev.canaryPct.toFixed(0)}%`);
        return `<span><span class="run-dot" style="background:${runColor(r)};margin-right:4px;"></span>${pBadge}<strong>${isStar ? "★ " : ""}${esc(r.name)}</strong>: ${bits.join(" · ")}</span>`;
      }).join(" &middot; ");

      renderPromptComparisonSet("snapshot-container", runEvals, true);
    }

    function initCategoryButtons() {
      const cats = Array.from(new Set(DATA.prompts.map(p => p.category)));
      const grp = document.getElementById("canary-cat-btns");
      grp.innerHTML = `<span class="sub" style="font-weight:600;">Category:</span>` +
        `<button type="button" data-ccat="all" class="mini-btn">All (${DATA.prompts.length})</button>` +
        cats.map(c => {
          const cnt = DATA.prompts.filter(p => p.category === c).length;
          return `<button type="button" data-ccat="${esc(c)}" class="mini-btn">${esc(c)} (${cnt})</button>`;
        }).join("");
      grp.querySelectorAll("button[data-ccat]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.catFilter = btn.dataset.ccat;
          savePersistedState();
          syncControlsFromState();
          renderVisibleModules();
        });
      });
    }

    function syncControlsFromState() {
      document.querySelectorAll("#module-tabs button[data-mod]").forEach(b =>
        b.classList.toggle("active", b.dataset.mod === state.module)
      );
      document.querySelectorAll("#xaxis-btns button[data-x]").forEach(b =>
        b.classList.toggle("active", b.dataset.x === state.xAxis)
      );
      document.querySelectorAll("#curve-mode-btns button[data-cmode]").forEach(b =>
        b.classList.toggle("active", b.dataset.cmode === state.curveMode)
      );
      document.querySelectorAll("#xwin-btns button[data-xwin]").forEach(b =>
        b.classList.toggle("active", b.dataset.xwin === state.xWinPreset)
      );
      const earlyBtn = document.getElementById("xwin-early-btn");
      const midBtn = document.getElementById("xwin-mid-btn");
      const contBtn = document.getElementById("xwin-cont-btn");
      if (earlyBtn && midBtn && contBtn) {
        if (state.xAxis === "tokens") {
          earlyBtn.textContent = "Early ≤ 200M";
          midBtn.textContent = "≤ 1.0B";
          contBtn.textContent = "≥ 650M";
        } else if (state.xAxis === "flops") {
          earlyBtn.textContent = "Early ≤ 0.3 EF";
          midBtn.textContent = "≤ 1.5 EF";
          contBtn.textContent = "≥ 1.0 EF";
        } else {
          earlyBtn.textContent = "Early ≤ 6k";
          midBtn.textContent = "≤ 26k";
          contBtn.textContent = "Continual ≥ 20k";
        }
      }
      document.querySelectorAll("#ycap-btns button[data-ycap]").forEach(b =>
        b.classList.toggle("active", b.dataset.ycap === state.yCap)
      );
      const stitchBtn = document.getElementById("stitch-lineage-btn");
      if (stitchBtn) stitchBtn.classList.toggle("active", Boolean(state.stitchLineage));
      document.getElementById("wheel-zoom-btn").classList.toggle("active", Boolean(state.wheelZoom));
      document.querySelectorAll("[data-coremode]").forEach(b =>
        b.classList.toggle("active", b.dataset.coremode === state.coreMetricMode)
      );
      const capCoreToggle = document.getElementById("cap-core-mode-btns");
      if (capCoreToggle) capCoreToggle.disabled = (state.capMode === "canary");
      document.querySelectorAll("#cap-btns button[data-cap]").forEach(b =>
        b.classList.toggle("active", b.dataset.cap === state.capMode)
      );
      document.getElementById("chart-gpt2-lines-btn").classList.toggle("active", Boolean(state.showGpt2ChartRefs));
      document.querySelectorAll("#telem-btns button[data-telem]").forEach(b =>
        b.classList.toggle("active", b.dataset.telem === state.telemKey)
      );
      document.querySelectorAll("#core-layout-btns button[data-clayout]").forEach(b =>
        b.classList.toggle("active", b.dataset.clayout === state.coreLayout)
      );
      document.getElementById("core-gpt2-btn").classList.toggle("active", Boolean(state.showGpt2CoreRefs));
      document.querySelectorAll("#core-valmode-btns button[data-cvmode]").forEach(b =>
        b.classList.toggle("active", b.dataset.cvmode === state.coreValMode)
      );
      document.getElementById("core-sort-select").value = state.coreTaskSort;
      document.querySelectorAll("#canary-cat-btns button[data-ccat]").forEach(b =>
        b.classList.toggle("active", b.dataset.ccat === state.catFilter)
      );
      document.querySelectorAll("#canary-status-btns button[data-cstatus]").forEach(b =>
        b.classList.toggle("active", b.dataset.cstatus === state.statusFilter)
      );
      document.querySelectorAll("#canary-layout-btns button[data-clayout-mode]").forEach(b =>
        b.classList.toggle("active", b.dataset.clayoutMode === state.canaryLayout)
      );
      document.querySelectorAll("#h2h-ckpt-btns button[data-hckpt]").forEach(b =>
        b.classList.toggle("active", b.dataset.hckpt === state.h2hCkpt)
      );
      document.querySelectorAll("#timeline-mode-btns button[data-tmode]").forEach(b =>
        b.classList.toggle("active", b.dataset.tmode === state.timelineMode)
      );
      const sb = document.getElementById("prompt-search");
      if (sb.value !== state.search) sb.value = state.search;
      updateZoomIndicators();
      syncHoverBarHeight();
    }

    function renderVisibleModules() {
      const m = state.module;
      const showOverview = m === "overview" || m === "all";
      const showCore = m === "core" || m === "all";
      const showH2H = m === "head2head" || m === "all";
      const showTimeline = m === "timeline" || m === "all";
      const showSnapshot = m === "snapshot" || m === "all";
      const showCanaryFilter = showH2H || showTimeline || showSnapshot;

      document.getElementById("sec-overview").style.display = showOverview ? "block" : "none";
      document.getElementById("sec-core").style.display = showCore ? "block" : "none";
      document.getElementById("canary-filter-bar").style.display = showCanaryFilter ? "flex" : "none";
      document.getElementById("sec-head2head").style.display = showH2H ? "block" : "none";
      document.getElementById("sec-timeline").style.display = showTimeline ? "block" : "none";
      document.getElementById("sec-snapshot").style.display = showSnapshot ? "block" : "none";

      if (showOverview) {
        renderLeaderboard();
        renderCards();
        renderCharts();
      }
      if (showCore) renderCoreTable();
      if (showH2H) renderHeadToHead();
      if (showTimeline) renderTimelines();
      if (showSnapshot) renderSnapshot();
    }

    function renderAll() {
      renderHeaderAndPills();
      renderVisibleModules();
    }

    function bindEvents() {
      document.getElementById("theme-btn").addEventListener("click", () => {
        state.theme = state.theme === "light" ? "dark" : "light";
        applyTheme();
        savePersistedState();
      });
      document.getElementById("reset-view-btn").addEventListener("click", resetPersistedView);

      document.querySelectorAll("#run-preset-group button[data-rpreset]").forEach(btn => {
        btn.addEventListener("click", () => applyRunPreset(btn.dataset.rpreset));
      });
      document.getElementById("add-lineage-btn").addEventListener("click", addSelectedLineages);
      document.getElementById("anchor-select").addEventListener("change", ev => {
        state.anchorRun = ev.target.value;
        savePersistedState();
        renderAll();
      });
      document.getElementById("toggle-pills-drawer").addEventListener("click", () => {
        state.showPillsDrawer = !state.showPillsDrawer;
        savePersistedState();
        renderHeaderAndPills();
      });
      document.getElementById("run-filter-search").addEventListener("input", ev => {
        state.runSearch = ev.target.value || "";
        renderSelectorGroupsList();
      });
      document.getElementById("run-filter-clear").addEventListener("click", () => {
        state.runSearch = "";
        document.getElementById("run-filter-search").value = "";
        renderSelectorGroupsList();
      });
      document.querySelectorAll("#run-group-mode-btns button[data-gmode]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.selectorMode = btn.dataset.gmode;
          savePersistedState();
          renderSelectorGroupsList();
        });
      });
      document.getElementById("toggle-all-pr-groups-btn").addEventListener("click", () => {
        const groups = buildSelectorGroups();
        const allFolded = groups.length > 0 && groups.every(g => state.collapsedGroups.has(g.key));
        if (allFolded) {
          groups.forEach(g => state.collapsedGroups.delete(g.key));
        } else {
          groups.forEach(g => state.collapsedGroups.add(g.key));
        }
        savePersistedState();
        renderSelectorGroupsList();
      });
      document.getElementById("toggle-cards-btn").addEventListener("click", () => {
        state.showCards = !state.showCards;
        savePersistedState();
        renderCards();
      });
      document.getElementById("toggle-telem-btn").addEventListener("click", () => {
        state.showTelemetry = !state.showTelemetry;
        savePersistedState();
        renderCharts();
      });

      document.querySelectorAll("#module-tabs button[data-mod]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.module = btn.dataset.mod;
          savePersistedState();
          syncControlsFromState();
          renderVisibleModules();
        });
      });

      document.querySelectorAll("#xaxis-btns button[data-x]").forEach(btn => {
        btn.addEventListener("click", () => {
          if (state.xAxis !== btn.dataset.x) {
            state.xAxis = btn.dataset.x;
            state.zoomState = {
              zoomX: null,
              zoomXAxis: state.xAxis,
              zoomYBpb: null,
              zoomYCap: null,
              zoomYTelem: null,
              zoomYNll: null
            };
            state.xWinPreset = "full";
          }
          savePersistedState();
          syncControlsFromState();
          renderCharts();
        });
      });
      document.querySelectorAll("#curve-mode-btns button[data-cmode]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.curveMode = btn.dataset.cmode;
          state.zoomState.zoomYBpb = null;
          state.zoomState.zoomYNll = null;
          savePersistedState();
          syncControlsFromState();
          renderCharts();
        });
      });
      document.querySelectorAll("#xwin-btns button[data-xwin]").forEach(btn => {
        btn.addEventListener("click", () => applyXWinPreset(btn.dataset.xwin));
      });
      document.querySelectorAll("#ycap-btns button[data-ycap]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.yCap = btn.dataset.ycap;
          state.zoomState.zoomYBpb = null;
          state.zoomState.zoomYNll = null;
          savePersistedState();
          syncControlsFromState();
          renderCharts();
        });
      });
      const stitchBtnEl = document.getElementById("stitch-lineage-btn");
      if (stitchBtnEl) {
        stitchBtnEl.addEventListener("click", () => {
          state.stitchLineage = !state.stitchLineage;
          if (state.xWinPreset !== "full" && state.xWinPreset !== "custom") {
            refreshPresetZoomX();
          }
          savePersistedState();
          syncControlsFromState();
          renderCharts();
        });
      }
      document.getElementById("wheel-zoom-btn").addEventListener("click", () => {
        state.wheelZoom = !state.wheelZoom;
        savePersistedState();
        syncControlsFromState();
      });
      document.getElementById("reset-zoom-btn").addEventListener("click", resetChartZoom);

      window.addEventListener("keydown", ev => {
        if (ev.key === "Escape") {
          const rfSearch = document.getElementById("run-filter-search");
          if (document.activeElement === rfSearch && state.runSearch) {
            state.runSearch = "";
            rfSearch.value = "";
            renderSelectorGroupsList();
            return;
          }
          if (isChartZoomed() && document.activeElement !== document.getElementById("prompt-search") && document.activeElement !== rfSearch) {
            resetChartZoom();
          }
        }
      });

      let _hoverResizeTimer = null;
      window.addEventListener("resize", () => {
        if (_hoverResizeTimer) clearTimeout(_hoverResizeTimer);
        _hoverResizeTimer = setTimeout(() => {
          if (state.module === "overview" || state.module === "all") {
            syncHoverBarHeight();
          }
        }, 90);
      });

      document.querySelectorAll("[data-action='toggle-coremode']").forEach(btn => {
        btn.addEventListener("click", () => {
          const nextMode = state.coreMetricMode === "v2" ? "nc" : "v2";
          setCoreMetricMode(nextMode, true);
        });
      });

      document.querySelectorAll("#cap-btns button[data-cap]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.capMode = btn.dataset.cap;
          state.zoomState.zoomYCap = null;
          savePersistedState();
          syncControlsFromState();
          renderCharts();
        });
      });
      document.getElementById("chart-gpt2-lines-btn").addEventListener("click", () => {
        state.showGpt2ChartRefs = !state.showGpt2ChartRefs;
        state.zoomState.zoomYCap = null;
        savePersistedState();
        syncControlsFromState();
        renderCharts();
      });
      document.querySelectorAll("#telem-btns button[data-telem]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.telemKey = btn.dataset.telem;
          state.zoomState.zoomYTelem = null;
          savePersistedState();
          syncControlsFromState();
          renderCharts();
        });
      });

      document.querySelectorAll("#core-layout-btns button[data-clayout]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.coreLayout = btn.dataset.clayout;
          savePersistedState();
          syncControlsFromState();
          renderCoreTable();
        });
      });
      document.getElementById("core-gpt2-btn").addEventListener("click", () => {
        state.showGpt2CoreRefs = !state.showGpt2CoreRefs;
        savePersistedState();
        syncControlsFromState();
        renderCoreTable();
      });
      document.querySelectorAll("#core-valmode-btns button[data-cvmode]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.coreValMode = btn.dataset.cvmode;
          savePersistedState();
          syncControlsFromState();
          renderCoreTable();
        });
      });
      document.getElementById("core-sort-select").addEventListener("change", ev => {
        state.coreTaskSort = ev.target.value;
        savePersistedState();
        renderCoreTable();
      });
      document.getElementById("core-align-select").addEventListener("change", ev => {
        applyGlobalCoreStepAlignment(ev.target.value);
      });
      document.getElementById("core-reset-best-btn").addEventListener("click", () => {
        applyGlobalCoreStepAlignment("best");
      });

      document.querySelectorAll("#canary-status-btns button[data-cstatus]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.statusFilter = btn.dataset.cstatus;
          savePersistedState();
          syncControlsFromState();
          renderVisibleModules();
        });
      });
      document.querySelectorAll("#canary-layout-btns button[data-clayout-mode]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.canaryLayout = btn.dataset.clayoutMode;
          savePersistedState();
          syncControlsFromState();
          renderVisibleModules();
        });
      });
      document.getElementById("prompt-search").addEventListener("input", ev => {
        state.search = ev.target.value;
        savePersistedState();
        renderVisibleModules();
      });
      document.querySelectorAll("#h2h-ckpt-btns button[data-hckpt]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.h2hCkpt = btn.dataset.hckpt;
          savePersistedState();
          syncControlsFromState();
          renderHeadToHead();
        });
      });
      document.querySelectorAll("#timeline-mode-btns button[data-tmode]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.timelineMode = btn.dataset.tmode;
          savePersistedState();
          syncControlsFromState();
          renderTimelines();
        });
      });

      const updateSnapByIdx = idx => {
        const steps = activeEvalStepsUnion();
        const clamped = Math.max(0, Math.min(steps.length, idx));
        state.snapshotStep = clamped >= steps.length ? "latest" : steps[clamped];
        savePersistedState();
        renderSnapshot();
      };
      document.getElementById("step-slider").addEventListener("input", ev => updateSnapByIdx(Number(ev.target.value)));
      document.getElementById("snap-prev-btn").addEventListener("click", () => {
        updateSnapByIdx(Number(document.getElementById("step-slider").value) - 1);
      });
      document.getElementById("snap-next-btn").addEventListener("click", () => {
        updateSnapByIdx(Number(document.getElementById("step-slider").value) + 1);
      });
      document.getElementById("snap-latest-btn").addEventListener("click", () => {
        const steps = activeEvalStepsUnion();
        updateSnapByIdx(steps.length);
      });
    }

    initCategoryButtons();
    loadPersistedState();
    applyTheme();
    syncControlsFromState();
    bindEvents();
    renderAll();
  </script>
</body>
</html>
"""


def render_llm_html_report(bundle: LLMComparisonBundle) -> str:
    """Render a standalone zero-dependency dark/light HTML/SVG dashboard for `polyglot-llm`."""
    payload = _bundle_to_json_dict(bundle)
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return _LLM_HTML_TEMPLATE.replace("__LLM_REPORT_DATA_JSON__", safe_json)


def generate_llm_reports(
    run_dirs: Sequence[str | Path] | None = None,
    *,
    root: str | Path = "checkpoints_llm",
    html_path: str | Path | None = "reports/llm_comparison.html",
    markdown_path: str | Path | None = "reports/llm_comparison.md",
    research_log_path: str | Path | None = None,
    backfill_core: bool = False,
    backfill_archived_steps: bool = False,
    device: str = "cpu",
    core_max_per_task: int = 250,
    archive_dir: str | Path | None = None,
    eval_bundle_dir: str | Path | None = None,
    include_sft_backfill: bool = False,
    progress_log: Callable[[str], None] | None = None,
) -> LLMComparisonBundle:
    """Build `LLMComparisonBundle` and write standalone HTML and Markdown comparison reports."""
    bundle = build_llm_comparison_bundle(
        run_dirs,
        root=root,
        research_log_path=research_log_path,
        backfill_core=backfill_core,
        backfill_archived_steps=backfill_archived_steps,
        device=device,
        core_max_per_task=core_max_per_task,
        archive_dir=archive_dir,
        eval_bundle_dir=eval_bundle_dir,
        include_sft_backfill=include_sft_backfill,
        progress_log=progress_log,
    )
    if html_path is not None:
        out_html = Path(html_path)
        out_html.parent.mkdir(parents=True, exist_ok=True)
        tmp_html = out_html.with_name(f".{out_html.name}.tmp")
        tmp_html.write_text(render_llm_html_report(bundle), encoding="utf-8")
        tmp_html.replace(out_html)
    if markdown_path is not None:
        out_md = Path(markdown_path)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        tmp_md = out_md.with_name(f".{out_md.name}.tmp")
        tmp_md.write_text(render_llm_markdown_report(bundle), encoding="utf-8")
        tmp_md.replace(out_md)
    return bundle
