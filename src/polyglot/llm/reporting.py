"""Multi-run interactive HTML/SVG & GitHub-Flavored Markdown reporting for `polyglot-llm`.

Scans `checkpoints_llm/*` (or explicit run directories), parses `config.yaml` and
deduplicated `metrics.jsonl` telemetry, and generates:
  1. `reports/llm_comparison.html` — zero-dependency standalone dark/light interactive
     dashboard with feature-badged Run Cards, synced SVG hover crosshairs, X-axis toggles
     (Steps, Tokens in M, Training PFLOPs), `★` anchor delta mode, DCLM 22-task `CORE`
     breakdown table (with GPT-2 124M `0.2565` reference), and interactive 16-prompt
     Canary Completion Evolution Timelines & Step Snapshot Slider.
  2. `reports/llm_comparison.md` — clean GitHub-Flavored Markdown leaderboard, run config
     summary, `CORE` task matrix, validation trajectory, and side-by-side canary completions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import datetime as dt
import json
import math
from pathlib import Path
import re
import time
from typing import Any

from polyglot.llm.config import PolyglotLLMConfig, default_llm_canaries

GPT2_124M_CORE_REF: float = 0.2565


@dataclass(frozen=True)
class LLMCanarySpec:
    """Canonical base-model completion canary prompt specification."""

    id: str
    category: str
    prompt: str
    expected: list[str] = field(default_factory=list)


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
    best_canary_pct: float | None = None
    best_canary_step: int | None = None
    is_active: bool = False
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


def _match_canary_expected(text: str, exp: str) -> bool:
    """Match `exp` against `text` with numeric/word boundaries for short alphanumeric targets."""
    needle = str(exp).strip()
    if not needle:
        return False
    if needle.isdigit():
        return (
            re.search(
                rf"(?<![0-9])(?<!\d\.){re.escape(needle)}(?![0-9])(?!\.\d)",
                text,
            )
            is not None
        )
    if needle.isalnum():
        return re.search(rf"\b{re.escape(needle)}\b", text, flags=re.IGNORECASE) is not None
    return needle.lower() in text.lower()


def score_canary_completion(completion: str, expected: Sequence[str]) -> bool:
    """Return True if `completion` matches any expected token/phrase (case-insensitive)."""
    if not expected:
        return bool(completion.strip())
    return any(_match_canary_expected(completion, str(exp)) for exp in expected if str(exp))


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
    ortho = f"{o.muon_ortho}({o.muon_ns_steps})" if o.muon_backend == "custom" else "torch.Muon"
    parts = [
        f"Muon lr={o.muon_lr:g} ({ortho}{', normuon' if o.muon_normuon else ''})",
        f"AdamW lr={o.adamw_lr:g}",
        f"sched={o.scheduler}",
    ]
    if t.carnot_control:
        parts.append(f"Carnot[{t.carnot_gap_min:g}..{t.carnot_gap_max:g}]")
    if t.ema_shadow_decay > 0:
        parts.append(f"EMA={t.ema_shadow_decay:g}")
    if t.homeostatic_muon_norm != 0 or t.homeostatic_adamw_norm != 0:
        parts.append(f"Homeo(W={t.homeostatic_muon_norm:g},E={t.homeostatic_adamw_norm:g})")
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
                    item.get("continuation", item.get("output", item.get("hyp", ""))),
                )
            )
            completions[spec.id] = comp
            if isinstance(item.get("passed"), bool):
                hits[spec.id] = bool(item["passed"])
            elif isinstance(item.get("matched"), bool):
                hits[spec.id] = bool(item["matched"])
            elif isinstance(item.get("hit"), bool):
                hits[spec.id] = bool(item["hit"])
            else:
                hits[spec.id] = score_canary_completion(comp, spec.expected)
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
                    val.get("completion", val.get("continuation", val.get("output", "")))
                )
                completions[spec.id] = comp
                if isinstance(val.get("passed"), bool):
                    hits[spec.id] = bool(val["passed"])
                elif isinstance(val.get("matched"), bool):
                    hits[spec.id] = bool(val["matched"])
                else:
                    hits[spec.id] = score_canary_completion(comp, spec.expected)
            else:
                if key_str in known_specs_by_id:
                    spec = known_specs_by_id[key_str]
                elif key_str in known_specs_by_prompt:
                    spec = known_specs_by_prompt[key_str]
                else:
                    spec = _register_spec(f"canary_{idx:02d}", key_str)
                comp = str(val)
                completions[spec.id] = comp
                hits[spec.id] = score_canary_completion(comp, spec.expected)

    return completions, hits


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
                spec = LLMCanarySpec(
                    id=pid,
                    category=str(item.get("category", "General")),
                    prompt=ptxt,
                    expected=[str(x) for x in item.get("expected", [])],
                )
                known_specs_by_id[spec.id] = spec
                known_specs_by_prompt[spec.prompt] = spec
                discovered_specs.append(spec)

    tokens_per_step = cfg.tokens_per_step if cfg is not None else 0
    est_params = _estimate_model_params(cfg)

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

            step = int(row.get("step", 0))
            rtype = row.get("type")
            tok_seen = int(row.get("tokens_seen") or (step * tokens_per_step))
            flops = _opt_float(row.get("flops_so_far"))
            if flops is None:
                flops = float(6 * est_params * tok_seen) if est_params > 0 else 0.0

            if rtype == "train":
                lr_m = _opt_float(row.get("lr_muon", row.get("muon")))
                lr_a = _opt_float(row.get("lr_adamw", row.get("adamw")))
                train_by_step[step] = LLMTrainPoint(
                    step=step,
                    tokens_seen=tok_seen,
                    flops_so_far=flops,
                    loss=_opt_float(row.get("loss")),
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

                mastery_pct = _opt_float(row.get("canary_mastery_pct"))
                if mastery_pct is None and merged_hits:
                    mastery_pct = round(
                        100.0 * sum(1 for v in merged_hits.values() if v) / len(merged_hits),
                        2,
                    )
                elif mastery_pct is None and prev_ev is not None:
                    mastery_pct = prev_ev.canary_mastery_pct

                raw_cat_scores = row.get("canary_category_scores")
                cat_scores: dict[str, float] = (
                    dict(prev_ev.canary_category_scores) if prev_ev is not None else {}
                )
                if isinstance(raw_cat_scores, dict):
                    for ck, cv in raw_cat_scores.items():
                        fv = _opt_float(cv)
                        if fv is not None:
                            cat_scores[str(ck)] = fv

                raw_core_centered = row.get("core_centered")
                core_centered: dict[str, float] = (
                    dict(prev_ev.core_centered) if prev_ev is not None else {}
                )
                if isinstance(raw_core_centered, dict):
                    for tk, tv in raw_core_centered.items():
                        fv = _opt_float(tv)
                        if fv is not None:
                            core_centered[str(tk)] = fv

                raw_gains = row.get("loop_gains")
                loop_gains = (
                    [float(g) for g in raw_gains if _opt_float(g) is not None]
                    if isinstance(raw_gains, list)
                    else (list(prev_ev.loop_gains) if prev_ev is not None else [])
                )

                tr_ref = train_by_step.get(step)
                lr_m = _opt_float(row.get("lr_muon", row.get("muon")))
                if lr_m is None and tr_ref is not None:
                    lr_m = tr_ref.lr_muon
                lr_a = _opt_float(row.get("lr_adamw", row.get("adamw")))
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
                    core_metric=_pick(
                        _opt_float(row.get("core_metric")),
                        prev_ev.core_metric if prev_ev else None,
                    ),
                    core_centered=core_centered,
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

    best_bpb: float | None = None
    best_bpb_step: int | None = None
    best_loss: float | None = None
    best_loss_step: int | None = None
    best_core: float | None = None
    best_core_step: int | None = None
    best_canary: float | None = None
    best_canary_step: int | None = None

    for step, ev in eval_by_step.items():
        if ev.val_bpb is not None and ev.val_bpb > 0 and (best_bpb is None or ev.val_bpb < best_bpb):
            best_bpb = ev.val_bpb
            best_bpb_step = step
        if ev.val_loss is not None and ev.val_loss > 0 and (best_loss is None or ev.val_loss < best_loss):
            best_loss = ev.val_loss
            best_loss_step = step
        if ev.core_metric is not None and (best_core is None or ev.core_metric > best_core):
            best_core = ev.core_metric
            best_core_step = step
        if ev.canary_mastery_pct is not None and (
            best_canary is None or ev.canary_mastery_pct > best_canary
        ):
            best_canary = ev.canary_mastery_pct
            best_canary_step = step

    final_lr_m: float | None = None
    if train_by_step:
        final_lr_m = train_by_step[max(train_by_step)].lr_muon

    is_active = False
    if 0 < latest_step < max_steps and metrics_path.is_file():
        try:
            is_active = (time.time() - metrics_path.stat().st_mtime) <= 900.0
        except OSError:
            is_active = False

    return LLMRunSummary(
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
        best_val_bpb=best_bpb,
        best_val_bpb_step=best_bpb_step,
        best_val_loss=best_loss,
        best_val_loss_step=best_loss_step,
        best_core_metric=best_core,
        best_core_step=best_core_step,
        best_canary_pct=best_canary,
        best_canary_step=best_canary_step,
        is_active=is_active,
        feature_tags=extract_llm_feature_tags(cfg, final_lr_muon=final_lr_m),
        train_points=train_by_step,
        evals=eval_by_step,
    )


def build_llm_comparison_bundle(
    run_dirs: Sequence[str | Path] | None = None,
    *,
    root: str | Path = "checkpoints_llm",
) -> LLMComparisonBundle:
    """Parse `config.yaml` and deduplicated `metrics.jsonl` across LLM training directories."""
    resolved_dirs = (
        [Path(p) for p in run_dirs] if run_dirs else discover_llm_run_dirs(root=root)
    )

    known_specs_by_id: dict[str, LLMCanarySpec] = {}
    known_specs_by_prompt: dict[str, LLMCanarySpec] = {}
    canonical_specs: list[LLMCanarySpec] = []

    for item in default_llm_canaries():
        spec = LLMCanarySpec(
            id=str(item["id"]),
            category=str(item.get("category", "General")),
            prompt=str(item["prompt"]),
            expected=[str(x) for x in item.get("expected", [])],
        )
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

    all_eval_steps_set: set[int] = set()
    core_tasks_set: set[str] = set()
    for run in runs:
        all_eval_steps_set.update(run.evals.keys())
        for ev in run.evals.values():
            core_tasks_set.update(ev.core_centered.keys())

    now_str = dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    return LLMComparisonBundle(
        generated_at=now_str,
        prompts=canonical_specs,
        runs=runs,
        all_eval_steps=sorted(all_eval_steps_set),
        core_tasks=sorted(core_tasks_set),
    )


def _md_esc(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ↵ ").strip()


def _latest_or_best_core_map(run: LLMRunSummary) -> tuple[int | None, float | None, dict[str, float]]:
    if run.best_core_step is not None and run.best_core_step in run.evals:
        ev = run.evals[run.best_core_step]
        if ev.core_centered:
            return ev.step, ev.core_metric, ev.core_centered
    for step in sorted(run.evals.keys(), reverse=True):
        ev = run.evals[step]
        if ev.core_centered:
            return step, ev.core_metric, ev.core_centered
    return None, None, {}


def render_llm_markdown_report(bundle: LLMComparisonBundle) -> str:
    """Render a clean GitHub-Flavored Markdown comparison report for `polyglot-llm` runs."""
    lines: list[str] = [
        "# Polyglot-LLM — Pretraining, DCLM `CORE` & Canary Completion Report",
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
            "| Run | Progress | Tokens | Best `val_bpb` | Best `val_loss` | Best `CORE` | Best Canary % | Speed (`MFU`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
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
        core_str = (
            f"**{r.best_core_metric:.4f}** (`@{r.best_core_step:,}`)"
            if r.best_core_metric is not None and r.best_core_step is not None
            else "—"
        )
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
            f"| **`{r.name}`** | `{r.latest_step:,}/{r.max_steps:,}` ({pct:.0f}%) | "
            f"{tok_m} | {bpb_str} | {loss_str} | {core_str} | {can_str} | {spd_str} |"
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
            f"| **`{r.name}`** | `{_md_esc(r.arch_desc)}` | `{_md_esc(r.optimizer_desc)}` | {badges} |"
        )
    lines.append("")

    # 3. DCLM 22-Task CORE Breakdown Table
    if bundle.core_tasks:
        lines.extend(
            [
                f"## 3. DCLM 22-Task `CORE` Centered Accuracy Breakdown *(GPT-2 124M ref: `{GPT2_124M_CORE_REF:.4f}`)*",
                "",
            ]
        )
        run_maps = [(r, *_latest_or_best_core_map(r)) for r in bundle.runs]
        hdr_cols = [
            f"`{r.name}` (`@{st:,}`)" if st is not None else f"`{r.name}`"
            for r, st, _, _ in run_maps
        ]
        lines.append("| Task | " + " | ".join(hdr_cols) + " |")
        lines.append("| :--- | " + " | ".join(":---:" for _ in hdr_cols) + " |")

        overall_cells = [
            f"**{cm:.4f}**" if cm is not None else "—" for _, _, cm, _ in run_maps
        ]
        lines.append("| **Overall `CORE` Mean** | " + " | ".join(overall_cells) + " |")

        for task_name in bundle.core_tasks:
            vals = [cmap.get(task_name) for _, _, _, cmap in run_maps]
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
            lines.append(f"| `{_md_esc(task_name)}` | " + " | ".join(cells) + " |")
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
        evals_dict: dict[str, Any] = {}
        for step, ev in r.evals.items():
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
                "coreCentered": ev.core_centered,
                "canaryPct": ev.canary_mastery_pct,
                "canaryCatScores": ev.canary_category_scores,
                "completions": ev.completions,
                "hits": ev.completion_hits,
                "loopGains": ev.loop_gains,
            }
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
                "bestCanaryPct": r.best_canary_pct,
                "bestCanaryStep": r.best_canary_step,
                "isActive": r.is_active,
                "featureTags": r.feature_tags,
                "trainPoints": train_list,
                "evals": evals_dict,
            }
        )

    return {
        "generatedAt": bundle.generated_at,
        "gpt2CoreRef": GPT2_124M_CORE_REF,
        "prompts": prompts_json,
        "runs": runs_json,
        "allEvalSteps": bundle.all_eval_steps,
        "coreTasks": bundle.core_tasks,
    }


_LLM_HTML_TEMPLATE = """<!DOCTYPE html>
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
      --border: #263147;
      --text: #e6edf7;
      --muted: #93a3bd;
      --accent: #38bdf8;
      --star: #ffe600;
      --good-bg: rgba(16, 185, 129, 0.16);
      --good-fg: #34d399;
      --warn-bg: rgba(245, 158, 11, 0.18);
      --warn-fg: #fbbf24;
      --info-bg: rgba(56, 189, 248, 0.16);
      --info-fg: #7dd3fc;
      --violet-bg: rgba(168, 85, 247, 0.16);
      --violet-fg: #d8b4fe;
      --code-bg: #0f1522;
    }
    html.light {
      --bg: #f6f8fc;
      --surface: #ffffff;
      --surface-2: #eef2f9;
      --border: #d7e0ee;
      --text: #0f172a;
      --muted: #52627a;
      --accent: #0284c7;
      --star: #ca8a04;
      --good-bg: rgba(5, 150, 105, 0.12);
      --good-fg: #047857;
      --warn-bg: rgba(217, 119, 6, 0.14);
      --warn-fg: #b45309;
      --info-bg: rgba(2, 132, 199, 0.12);
      --info-fg: #0369a1;
      --violet-bg: rgba(124, 58, 237, 0.12);
      --violet-fg: #6d28d9;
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
    .wrap { max-width: 1460px; margin: 0 auto; padding: 20px 24px 52px; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start;
      gap: 12px; padding-bottom: 14px; border-bottom: 1px solid var(--border); margin-bottom: 16px;
    }
    h1 { font-size: 20px; font-weight: 700; margin: 0 0 4px 0; }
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
    button { cursor: pointer; transition: background 0.12s, border-color 0.12s; }
    button:hover { background: var(--surface-2); }
    button.active {
      background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600;
    }
    .toolbar {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 10px; background: var(--surface); border: 1px solid var(--border);
      border-radius: 11px; padding: 10px 14px; margin-bottom: 14px;
    }
    .btn-group { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
    .run-pill {
      display: inline-flex; align-items: center; gap: 6px; border-radius: 999px;
      padding: 4px 11px; font-weight: 600; background: var(--surface-2);
    }
    .run-pill.off { opacity: 0.42; background: transparent; border-style: dashed; }
    .run-dot { display: inline-block; width: 9px; height: 9px; border-radius: 999px; }
    .cards-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr));
      gap: 13px; margin-bottom: 16px;
    }
    .card {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 11px; padding: 14px 16px;
    }
    .progress-track {
      height: 6px; background: var(--surface-2); border-radius: 999px;
      overflow: hidden; margin: 9px 0;
    }
    .progress-bar { height: 100%; border-radius: 999px; }
    .stat-grid {
      display: grid; grid-template-columns: repeat(3, 1fr); gap: 7px; margin-top: 8px;
    }
    .stat-box { background: var(--surface-2); border-radius: 7px; padding: 6px 8px; }
    .stat-label { color: var(--muted); font-size: 10.5px; display: block; }
    .stat-val { font-weight: 650; font-size: 12px; font-variant-numeric: tabular-nums; }
    .feat-tags { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 6px; }
    .feat-pill {
      font-size: 10.5px; font-weight: 600; padding: 2px 7px; border-radius: 5px; cursor: help;
    }
    .feat-pill.good { background: var(--good-bg); color: var(--good-fg); }
    .feat-pill.warn { background: var(--warn-bg); color: var(--warn-fg); }
    .feat-pill.info { background: var(--info-bg); color: var(--info-fg); }
    .feat-pill.violet { background: var(--violet-bg); color: var(--violet-fg); }
    .feat-pill.muted { background: var(--surface-2); color: var(--muted); border: 1px solid var(--border); }
    .live-badge {
      font-size: 10px; font-weight: 700; padding: 1px 6px; border-radius: 999px;
      background: var(--good-bg); color: var(--good-fg);
    }
    .charts-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(450px, 1fr));
      gap: 14px; margin-bottom: 18px;
    }
    .chart-head {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 8px; margin-bottom: 8px;
    }
    .chart-svg { width: 100%; height: auto; display: block; cursor: crosshair; user-select: none; }
    .hover-bar {
      background: var(--surface); border: 1px solid var(--border); border-radius: 9px;
      padding: 8px 13px; margin-bottom: 13px; min-height: 34px;
      display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    }
    .section-box {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 11px; margin-bottom: 18px; overflow: hidden;
    }
    .section-head {
      padding: 11px 15px; background: var(--surface-2); border-bottom: 1px solid var(--border);
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px;
    }
    .table-scroll { width: 100%; overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td { padding: 8px 12px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }
    th { font-size: 11.5px; font-weight: 600; color: var(--muted); background: var(--surface-2); }
    tr:last-child td { border-bottom: none; }
    .badge-hit {
      display: inline-block; padding: 1px 6px; border-radius: 999px; font-size: 10.5px;
      font-weight: 650; background: var(--good-bg); color: var(--good-fg); margin-right: 5px;
    }
    .badge-miss {
      display: inline-block; padding: 1px 6px; border-radius: 999px; font-size: 10.5px;
      font-weight: 650; background: var(--warn-bg); color: var(--warn-fg); margin-right: 5px;
    }
    .delta-good { color: var(--good-fg); font-weight: 650; }
    .delta-bad { color: var(--warn-fg); }
    .slider-bar {
      display: flex; align-items: center; gap: 12px; padding: 10px 15px;
      border-bottom: 1px solid var(--border); background: var(--surface);
    }
    .slider-bar input[type="range"] { flex: 1; accent-color: var(--accent); }
    .star-btn { padding: 1px 6px; border-color: transparent; background: transparent; color: var(--muted); }
    .star-btn.on { color: var(--star); border-color: rgba(255, 230, 0, 0.4); background: rgba(255, 230, 0, 0.12); }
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
        <button type="button" id="toggle-cards-btn">Hide Cards</button>
        <button type="button" id="theme-btn">Light / Dark</button>
      </div>
    </header>

    <div class="toolbar">
      <div class="btn-group" id="run-pills"></div>
      <div class="btn-group">
        <label class="sub" for="anchor-select">★ Δ Anchor:</label>
        <select id="anchor-select" class="mono"></select>
        <button type="button" id="show-all-runs-btn">Show All</button>
      </div>
    </div>

    <div class="cards-grid" id="run-cards"></div>

    <div class="section-box">
      <div class="section-head">
        <h2>Run Leaderboard <span class="sub" id="lb-anchor-lbl"></span></h2>
      </div>
      <div class="table-scroll">
        <table id="leaderboard-table"></table>
      </div>
    </div>

    <div class="toolbar">
      <div class="btn-group" id="xaxis-btns">
        <span class="sub" style="font-weight:600;">X-Axis:</span>
        <button type="button" data-x="step" class="active">Steps</button>
        <button type="button" data-x="tokens">Tokens (M)</button>
        <button type="button" data-x="pflops">Training PFLOPs</button>
      </div>
      <div class="btn-group" id="delta-btns">
        <span class="sub" style="font-weight:600;">Curve Mode:</span>
        <button type="button" data-mode="raw" class="active">Raw Metric</button>
        <button type="button" data-mode="delta">Δ vs ★ Anchor</button>
      </div>
      <div class="btn-group" id="telem-btns">
        <span class="sub" style="font-weight:600;">Chart 4 Telemetry:</span>
        <button type="button" data-telem="lrMuon" class="active">lr_muon</button>
        <button type="button" data-telem="carnotC">carnot_c</button>
        <button type="button" data-telem="muonFrob">||W||_F</button>
        <button type="button" data-telem="thermalGap">Thermal Gap</button>
      </div>
    </div>

    <div class="hover-bar mono" id="hover-bar">
      <span class="sub">Hover over any SVG chart to inspect synchronized run metrics and ★ anchor deltas.</span>
    </div>

    <div class="charts-grid">
      <div class="card">
        <div class="chart-head">
          <h2>1. Validation Bits-Per-Byte (val_bpb ↓)</h2>
          <span class="sub mono">Lower is better</span>
        </div>
        <div id="chart-bpb"></div>
      </div>
      <div class="card">
        <div class="chart-head">
          <h2>2. Validation Token NLL (val_loss ↓)</h2>
          <span class="sub mono">Lower is better</span>
        </div>
        <div id="chart-nll"></div>
      </div>
      <div class="card">
        <div class="chart-head">
          <h2>3. Canary Mastery % &amp; DCLM CORE (↑)</h2>
          <div class="btn-group" id="cap-btns">
            <button type="button" data-cap="both" class="active">Both</button>
            <button type="button" data-cap="canary">Canary %</button>
            <button type="button" data-cap="core">CORE (×100%)</button>
          </div>
        </div>
        <div id="chart-cap"></div>
      </div>
      <div class="card">
        <div class="chart-head">
          <h2 id="chart-telem-title">4. Optimizer &amp; Carnot Telemetry (lr_muon)</h2>
          <span class="sub mono">Live trajectory</span>
        </div>
        <div id="chart-telem"></div>
      </div>
    </div>

    <div class="section-box" id="core-section" style="display:none;">
      <div class="section-head">
        <h2>DCLM 22-Task CORE Centered Accuracy Breakdown</h2>
        <span class="sub mono">GPT-2 124M Reference: CORE ≈ 0.2565 (25.65%)</span>
      </div>
      <div class="table-scroll">
        <table id="core-table"></table>
      </div>
    </div>

    <div class="section-box">
      <div class="section-head">
        <div class="btn-group">
          <h2>16-Prompt Raw Base-Model Canary Completions</h2>
          <div class="btn-group" id="canary-view-btns" style="margin-left:8px;">
            <button type="button" data-cview="snapshot" class="active">Step Snapshot Slider</button>
            <button type="button" data-cview="timeline">Per-Prompt Evolution Timelines</button>
          </div>
        </div>
        <div class="btn-group">
          <select id="cat-filter"></select>
          <input type="search" id="prompt-search" placeholder="Search prompt, completion, expected..." />
        </div>
      </div>
      <div class="slider-bar" id="snapshot-bar">
        <span class="mono" style="font-weight:600;">Snapshot Step:</span>
        <input type="range" id="step-slider" min="0" max="0" value="0" />
        <span class="mono" id="step-slider-lbl" style="min-width:120px;text-align:right;">Latest</span>
      </div>
      <div id="canary-container"></div>
    </div>
  </div>

  <script>
    const DATA = __LLM_REPORT_DATA_JSON__;
    const PALETTE = [
      "#38bdf8", "#f59e0b", "#10b981", "#a855f7", "#f43f5e",
      "#22d3ee", "#84cc16", "#f97316", "#ec4899", "#818cf8"
    ];

    const state = {
      visibleRuns: new Set(DATA.runs.map(r => r.name)),
      anchorRun: DATA.runs.length ? DATA.runs[0].name : "",
      showCards: true,
      xAxis: "step",
      curveMode: "raw",
      capMode: "both",
      telemKey: "lrMuon",
      canaryView: "snapshot",
      sliderIdx: DATA.allEvalSteps.length, // length == "Latest"
      catFilter: "all",
      search: ""
    };

    function esc(s) {
      return String(s ?? "")
        .replace(/&/g, "&amp;").replace(/</g, "&lt;")
        .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
    }

    function runColor(run, idx) {
      if (run.name === state.anchorRun && DATA.runs.length > 1) return "var(--star)";
      const i = idx != null ? idx : DATA.runs.findIndex(r => r.name === run.name);
      return PALETTE[(i >= 0 ? i : 0) % PALETTE.length];
    }

    function visibleRuns() {
      return DATA.runs.filter(r => state.visibleRuns.has(r.name));
    }

    function pointX(pt, run) {
      if (state.xAxis === "tokens") {
        const tok = pt.tokens || (pt.step * (run.tokensPerStep || 0));
        return tok / 1e6;
      }
      if (state.xAxis === "pflops") {
        return (pt.flops || 0) / 1e15;
      }
      return pt.step;
    }

    function fmtX(val) {
      if (state.xAxis === "tokens") return `${val >= 100 ? val.toFixed(0) : val.toFixed(1)}M tok`;
      if (state.xAxis === "pflops") return `${val.toFixed(3)} PF`;
      return val >= 1000 ? `${(val / 1000).toFixed(val % 1000 === 0 ? 0 : 1)}k` : `${Math.round(val)}`;
    }

    function renderHeaderAndPills() {
      document.getElementById("gen-time").textContent = DATA.generatedAt;
      document.getElementById("run-count-lbl").textContent =
        `${state.visibleRuns.size}/${DATA.runs.length} runs · ${DATA.prompts.length} canary prompts`;

      const pills = document.getElementById("run-pills");
      pills.innerHTML = DATA.runs.map((r, i) => {
        const on = state.visibleRuns.has(r.name);
        const col = runColor(r, i);
        const star = r.name === state.anchorRun ? ' <span style="color:var(--star)">★</span>' : "";
        const live = r.isActive ? ' <span class="live-badge">● LIVE</span>' : "";
        return `<button type="button" class="run-pill ${on ? "" : "off"}" data-run="${esc(r.name)}" style="${on ? "border-color:" + col : ""}">
          <span class="run-dot" style="background:${col}"></span>${esc(r.name)}${live}${star}
        </button>`;
      }).join("");
      pills.querySelectorAll("button[data-run]").forEach(btn => {
        btn.addEventListener("click", ev => {
          const name = btn.dataset.run;
          if (ev.altKey) {
            state.visibleRuns = new Set([name]);
          } else if (state.visibleRuns.has(name)) {
            if (state.visibleRuns.size > 1) state.visibleRuns.delete(name);
          } else {
            state.visibleRuns.add(name);
          }
          renderAll();
        });
      });

      const sel = document.getElementById("anchor-select");
      sel.innerHTML = DATA.runs.map(r =>
        `<option value="${esc(r.name)}" ${r.name === state.anchorRun ? "selected" : ""}>${esc(r.name)}</option>`
      ).join("");
    }

    function renderCards() {
      const grid = document.getElementById("run-cards");
      document.getElementById("toggle-cards-btn").textContent = state.showCards ? "Hide Cards" : "Show Cards";
      if (!state.showCards) {
        grid.style.display = "none";
        return;
      }
      grid.style.display = "grid";
      grid.innerHTML = visibleRuns().map(r => {
        const col = runColor(r);
        const pct = Math.min(100, (100 * r.latestStep / Math.max(1, r.maxSteps))).toFixed(1);
        const badges = (r.featureTags || []).map(t =>
          `<span class="feat-pill ${esc(t.tone || "muted")}" title="${esc(t.tip || t.label)}">${esc(t.label)}</span>`
        ).join("");
        const bpb = r.bestValBpb != null ? `${r.bestValBpb.toFixed(4)} (@${r.bestValBpbStep})` : "—";
        const nll = r.bestValLoss != null ? `${r.bestValLoss.toFixed(4)} (@${r.bestValLossStep})` : "—";
        const core = r.bestCoreMetric != null ? `${r.bestCoreMetric.toFixed(4)} (${(r.bestCoreMetric * 100).toFixed(1)}%)` : "—";
        const can = r.bestCanaryPct != null ? `${r.bestCanaryPct.toFixed(1)}% (@${r.bestCanaryStep})` : "—";
        const spd = r.meanTokPerSec > 0 ? `${Math.round(r.meanTokPerSec).toLocaleString()} tok/s` : "—";
        const mfu = r.meanMfuPct > 0 ? `${r.meanMfuPct.toFixed(1)}% MFU` : `${(r.latestTokens / 1e6).toFixed(1)}M tok`;
        return `<div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
            <div style="font-weight:700;font-size:14.5px;">
              <span class="run-dot" style="background:${col};margin-right:6px;"></span>${esc(r.name)}
              ${r.isActive ? '<span class="live-badge">● LIVE</span>' : ""}
            </div>
            <span class="mono sub">${r.latestStep.toLocaleString()} / ${r.maxSteps.toLocaleString()} (${pct}%)</span>
          </div>
          <div class="feat-tags">${badges}</div>
          <div class="mono sub" style="margin-top:5px;">${esc(r.archDesc)}</div>
          <div class="mono sub">${esc(r.optimizerDesc)}</div>
          <div class="progress-track"><div class="progress-bar" style="width:${pct}%;background:${col};"></div></div>
          <div class="stat-grid">
            <div class="stat-box"><span class="stat-label">Best val_bpb</span><span class="stat-val mono">${esc(bpb)}</span></div>
            <div class="stat-box"><span class="stat-label">Best val_loss</span><span class="stat-val mono">${esc(nll)}</span></div>
            <div class="stat-box"><span class="stat-label">Best CORE</span><span class="stat-val mono">${esc(core)}</span></div>
            <div class="stat-box"><span class="stat-label">Canary Mastery</span><span class="stat-val mono">${esc(can)}</span></div>
            <div class="stat-box"><span class="stat-label">Avg Throughput</span><span class="stat-val mono">${esc(spd)}</span></div>
            <div class="stat-box"><span class="stat-label">MFU / Tokens</span><span class="stat-val mono">${esc(mfu)}</span></div>
          </div>
        </div>`;
      }).join("");
    }

    function renderLeaderboard() {
      const tbl = document.getElementById("leaderboard-table");
      const anchor = DATA.runs.find(r => r.name === state.anchorRun) || DATA.runs[0];
      document.getElementById("lb-anchor-lbl").textContent = anchor ? `(Δ vs ★ ${anchor.name})` : "";
      const rows = [...visibleRuns()].sort((a, b) => (a.bestValBpb ?? 999) - (b.bestValBpb ?? 999));
      const trs = rows.map(r => {
        const col = runColor(r);
        const isAnc = anchor && r.name === anchor.name;
        let dBpb = "—";
        if (isAnc) dBpb = '<span class="sub mono">★ anchor</span>';
        else if (r.bestValBpb != null && anchor && anchor.bestValBpb != null) {
          const d = r.bestValBpb - anchor.bestValBpb;
          const cls = d < -0.0002 ? "delta-good" : (d > 0.0002 ? "delta-bad" : "sub");
          dBpb = `<span class="mono ${cls}">${d >= 0 ? "+" : ""}${d.toFixed(4)}</span>`;
        }
        return `<tr>
          <td style="white-space:nowrap;">
            <button type="button" class="star-btn ${isAnc ? "on" : ""}" data-star="${esc(r.name)}" title="Set ★ anchor">★</button>
            <span class="run-dot" style="background:${col};margin:0 5px;"></span><strong>${esc(r.name)}</strong>
          </td>
          <td class="mono sub">${esc(r.archDesc)}</td>
          <td class="mono">${r.latestStep.toLocaleString()}/${r.maxSteps.toLocaleString()} (${(r.latestTokens / 1e6).toFixed(1)}M tok)</td>
          <td class="mono"><strong>${r.bestValBpb != null ? r.bestValBpb.toFixed(4) : "—"}</strong></td>
          <td>${dBpb}</td>
          <td class="mono">${r.bestValLoss != null ? r.bestValLoss.toFixed(4) : "—"}</td>
          <td class="mono">${r.bestCoreMetric != null ? r.bestCoreMetric.toFixed(4) : "—"}</td>
          <td class="mono">${r.bestCanaryPct != null ? r.bestCanaryPct.toFixed(1) + "%" : "—"}</td>
          <td class="mono sub">${r.meanTokPerSec > 0 ? Math.round(r.meanTokPerSec).toLocaleString() + " tok/s (" + r.meanMfuPct.toFixed(1) + "%)" : "—"}</td>
        </tr>`;
      }).join("");
      tbl.innerHTML = `<thead><tr>
        <th>Run</th><th>Architecture</th><th>Progress</th><th>Best val_bpb</th><th>Δ bpb</th>
        <th>Best val_loss</th><th>Best CORE</th><th>Best Canary %</th><th>Throughput (MFU)</th>
      </tr></thead><tbody>${trs}</tbody>`;
      tbl.querySelectorAll("button[data-star]").forEach(b => {
        b.addEventListener("click", () => { state.anchorRun = b.dataset.star; renderAll(); });
      });
    }

    const chartCrosshairs = [];

    function drawSvgChart(containerId, seriesList, opts = {}) {
      const el = document.getElementById(containerId);
      const W = 620, H = 250, padL = 56, padR = 18, padT = 16, padB = 34;
      const plotW = W - padL - padR, plotH = H - padT - padB;

      const allPts = seriesList.flatMap(s => s.points);
      if (!allPts.length) {
        el.innerHTML = `<div class="sub" style="padding:32px;text-align:center;">No telemetry logged yet for this metric.</div>`;
        return;
      }
      let minX = Math.min(...allPts.map(p => p.x));
      let maxX = Math.max(...allPts.map(p => p.x));
      if (maxX <= minX) { minX -= 1; maxX += 1; }

      let ys = allPts.map(p => p.y);
      if (opts.refLine != null) ys.push(opts.refLine);
      let minY = Math.min(...ys), maxY = Math.max(...ys);
      if (Math.abs(maxY - minY) < 1e-9) { minY -= 0.5; maxY += 0.5; }
      else { const pad = 0.08 * (maxY - minY); minY -= pad; maxY += pad; }

      const sx = x => padL + ((x - minX) / (maxX - minX)) * plotW;
      const sy = y => padT + plotH - ((y - minY) / (maxY - minY)) * plotH;

      let gridHtml = "";
      for (let i = 0; i <= 4; i++) {
        const yv = minY + (i / 4) * (maxY - minY);
        const py = sy(yv).toFixed(1);
        const lbl = opts.yFmt ? opts.yFmt(yv) : yv.toFixed(3);
        gridHtml += `<line x1="${padL}" y1="${py}" x2="${W - padR}" y2="${py}" stroke="var(--border)" stroke-dasharray="3,3" stroke-width="1"/>`;
        gridHtml += `<text x="${padL - 7}" y="${Number(py) + 4}" fill="var(--muted)" font-size="10.5" text-anchor="end" class="mono">${esc(lbl)}</text>`;
      }
      for (let i = 0; i <= 4; i++) {
        const xv = minX + (i / 4) * (maxX - minX);
        const px = sx(xv).toFixed(1);
        gridHtml += `<text x="${px}" y="${H - 9}" fill="var(--muted)" font-size="10.5" text-anchor="middle" class="mono">${esc(fmtX(xv))}</text>`;
      }

      if (opts.refLine != null) {
        const ry = sy(opts.refLine).toFixed(1);
        gridHtml += `<line x1="${padL}" y1="${ry}" x2="${W - padR}" y2="${ry}" stroke="#fbbf24" stroke-dasharray="5,4" stroke-width="1.3"/>`;
        gridHtml += `<text x="${W - padR - 4}" y="${Number(ry) - 5}" fill="#fbbf24" font-size="10" text-anchor="end" class="mono">${esc(opts.refLabel || "")}</text>`;
      }

      let pathsHtml = "";
      seriesList.forEach(s => {
        if (!s.points.length) return;
        const d = s.points.map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
        const dash = s.dashed ? 'stroke-dasharray="5,4"' : "";
        pathsHtml += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" ${dash}/>`;
        s.points.forEach(p => {
          pathsHtml += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="${s.dashed ? 2.6 : 3.2}" fill="${s.color}"/>`;
        });
      });

      el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" class="chart-svg">
        ${gridHtml}
        ${pathsHtml}
        <line class="xhair" x1="0" y1="${padT}" x2="0" y2="${padT + plotH}" stroke="var(--accent)" stroke-width="1.2" stroke-dasharray="3,3" visibility="hidden"/>
        <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="transparent" class="hit-rect"/>
      </svg>`;

      const svg = el.querySelector("svg");
      const xhair = el.querySelector(".xhair");
      const ctrl = {
        setX(targetX) {
          if (targetX < minX || targetX > maxX) { xhair.setAttribute("visibility", "hidden"); return; }
          const px = sx(targetX).toFixed(1);
          xhair.setAttribute("x1", px);
          xhair.setAttribute("x2", px);
          xhair.setAttribute("visibility", "visible");
        },
        hide() { xhair.setAttribute("visibility", "hidden"); }
      };
      chartCrosshairs.push(ctrl);

      svg.querySelector(".hit-rect").addEventListener("mousemove", ev => {
        const rect = svg.getBoundingClientRect();
        const relX = ((ev.clientX - rect.left) / rect.width) * W;
        const dataX = minX + Math.max(0, Math.min(1, (relX - padL) / plotW)) * (maxX - minX);
        chartCrosshairs.forEach(c => c.setX(dataX));
        updateHoverBar(dataX);
      });
      svg.querySelector(".hit-rect").addEventListener("mouseleave", () => {
        chartCrosshairs.forEach(c => c.hide());
      });
    }

    function interpAnchorAtStep(anchor, step, field) {
      if (!anchor || !anchor.evals) return null;
      const ev = anchor.evals[String(step)];
      if (ev && ev[field] != null) return ev[field];
      return null;
    }

    function updateHoverBar(dataX) {
      const bar = document.getElementById("hover-bar");
      const runs = visibleRuns();
      const parts = [];
      runs.forEach(r => {
        const evs = Object.values(r.evals || {});
        if (!evs.length) return;
        let best = evs[0], bestD = Math.abs(pointX(evs[0], r) - dataX);
        evs.forEach(e => {
          const d = Math.abs(pointX(e, r) - dataX);
          if (d < bestD) { bestD = d; best = e; }
        });
        const bits = [];
        if (best.valBpb != null) bits.push(`bpb=${best.valBpb.toFixed(4)}`);
        if (best.valLoss != null) bits.push(`NLL=${best.valLoss.toFixed(4)}`);
        if (best.coreMetric != null) bits.push(`CORE=${best.coreMetric.toFixed(4)}`);
        if (best.canaryPct != null) bits.push(`Can=${best.canaryPct.toFixed(0)}%`);
        if (best.carnotC != null) bits.push(`c=${best.carnotC.toFixed(2)}`);
        parts.push(`<span><span class="run-dot" style="background:${runColor(r)};margin-right:4px;"></span><strong>${esc(r.name)}</strong> (@${best.step}): ${bits.join(" · ")}</span>`);
      });
      if (parts.length) {
        bar.innerHTML = `<span style="color:var(--accent);font-weight:700;">@ ${esc(fmtX(dataX))}:</span> ` + parts.join(" &middot; ");
      }
    }

    function renderCharts() {
      chartCrosshairs.length = 0;
      const runs = visibleRuns();
      const anchor = DATA.runs.find(r => r.name === state.anchorRun) || runs[0];
      const isDelta = state.curveMode === "delta" && anchor;

      // Chart 1: val_bpb
      const bpbSeries = runs.map(r => {
        const pts = Object.values(r.evals).filter(e => e.valBpb != null).map(e => {
          let y = e.valBpb;
          if (isDelta) {
            const ay = interpAnchorAtStep(anchor, e.step, "valBpb");
            if (ay == null) return null;
            y = y - ay;
          }
          return { x: pointX(e, r), y };
        }).filter(Boolean);
        return { name: r.name, color: runColor(r), points: pts };
      });
      drawSvgChart("chart-bpb", bpbSeries, {
        yFmt: v => isDelta ? (v >= 0 ? "+" : "") + v.toFixed(4) : v.toFixed(3),
        refLine: isDelta ? 0.0 : null
      });

      // Chart 2: val_loss
      const nllSeries = runs.map(r => {
        const pts = Object.values(r.evals).filter(e => e.valLoss != null).map(e => {
          let y = e.valLoss;
          if (isDelta) {
            const ay = interpAnchorAtStep(anchor, e.step, "valLoss");
            if (ay == null) return null;
            y = y - ay;
          }
          return { x: pointX(e, r), y };
        }).filter(Boolean);
        return { name: r.name, color: runColor(r), points: pts };
      });
      drawSvgChart("chart-nll", nllSeries, {
        yFmt: v => isDelta ? (v >= 0 ? "+" : "") + v.toFixed(4) : v.toFixed(3),
        refLine: isDelta ? 0.0 : null
      });

      // Chart 3: Canary Mastery % & DCLM CORE (scaled x100% on shared [0, 100%] scale)
      const capSeries = [];
      runs.forEach(r => {
        const col = runColor(r);
        if (state.capMode === "both" || state.capMode === "canary") {
          const cPts = Object.values(r.evals).filter(e => e.canaryPct != null).map(e => ({
            x: pointX(e, r), y: e.canaryPct
          }));
          if (cPts.length) capSeries.push({ name: r.name + " Canary", color: col, points: cPts, dashed: false });
        }
        if (state.capMode === "both" || state.capMode === "core") {
          const corePts = Object.values(r.evals).filter(e => e.coreMetric != null).map(e => ({
            x: pointX(e, r), y: e.coreMetric * 100.0
          }));
          if (corePts.length) capSeries.push({ name: r.name + " CORE", color: col, points: corePts, dashed: state.capMode === "both" });
        }
      });
      const showCoreRef = (state.capMode === "both" || state.capMode === "core") &&
        runs.some(r => Object.values(r.evals).some(e => e.coreMetric != null));
      drawSvgChart("chart-cap", capSeries, {
        yFmt: v => v.toFixed(1) + "%",
        refLine: showCoreRef ? DATA.gpt2CoreRef * 100.0 : null,
        refLabel: `GPT-2 124M CORE (${DATA.gpt2CoreRef.toFixed(4)})`
      });

      // Chart 4: Optimizer & Carnot Telemetry
      const tLabels = {
        lrMuon: "lr_muon",
        carnotC: "carnot_c",
        muonFrob: "||W||_F (Muon Frobenius)",
        thermalGap: "Carnot Thermal Gap (L_live - L_EMA)"
      };
      document.getElementById("chart-telem-title").textContent =
        `4. Optimizer & Carnot Telemetry (${tLabels[state.telemKey] || state.telemKey})`;
      const telemSeries = runs.map(r => {
        const src = (r.trainPoints && r.trainPoints.length && state.telemKey !== "thermalGap")
          ? r.trainPoints
          : Object.values(r.evals);
        let pts = src.filter(p => p[state.telemKey] != null).map(p => ({
          x: pointX(p, r), y: p[state.telemKey]
        }));
        if (!pts.length) {
          pts = Object.values(r.evals).filter(p => p[state.telemKey] != null).map(p => ({
            x: pointX(p, r), y: p[state.telemKey]
          }));
        }
        return { name: r.name, color: runColor(r), points: pts };
      });
      drawSvgChart("chart-telem", telemSeries, {
        yFmt: v => state.telemKey === "lrMuon" ? v.toExponential(2) : v.toFixed(3)
      });
    }

    function renderCoreTable() {
      const sec = document.getElementById("core-section");
      if (!DATA.coreTasks || !DATA.coreTasks.length) {
        sec.style.display = "none";
        return;
      }
      sec.style.display = "block";
      const runs = visibleRuns();
      const latestCore = runs.map(r => {
        const evs = Object.values(r.evals).filter(e => e.coreCentered && Object.keys(e.coreCentered).length);
        const bestEv = evs.sort((a, b) => (b.coreMetric ?? -9) - (a.coreMetric ?? -9))[0] || null;
        return { r, ev: bestEv };
      });
      const hdr = latestCore.map(({ r, ev }) =>
        `<th><span class="run-dot" style="background:${runColor(r)};margin-right:5px;"></span>${esc(r.name)}${ev ? ` <span class="sub mono">@${ev.step}</span>` : ""}</th>`
      ).join("");
      const overallRow = `<tr><td><strong>Overall CORE Centered Mean</strong> <span class="sub mono">(GPT-2 124M = ${DATA.gpt2CoreRef})</span></td>` +
        latestCore.map(({ ev }) => `<td class="mono"><strong>${ev && ev.coreMetric != null ? ev.coreMetric.toFixed(4) : "—"}</strong></td>`).join("") +
        `</tr>`;
      const taskRows = DATA.coreTasks.map(task => {
        const vals = latestCore.map(({ ev }) => (ev && ev.coreCentered && ev.coreCentered[task] != null) ? ev.coreCentered[task] : null);
        const finite = vals.filter(v => v != null);
        const top = finite.length ? Math.max(...finite) : null;
        const tds = vals.map(v => {
          if (v == null) return `<td class="sub mono">—</td>`;
          const hi = top != null && finite.length > 1 && Math.abs(v - top) < 1e-9;
          return `<td class="mono" style="${hi ? "color:var(--good-fg);font-weight:700;" : ""}">${v.toFixed(4)}</td>`;
        }).join("");
        return `<tr><td class="mono">${esc(task)}</td>${tds}</tr>`;
      }).join("");
      document.getElementById("core-table").innerHTML =
        `<thead><tr><th>DCLM Benchmark Task</th>${hdr}</tr></thead><tbody>${overallRow}${taskRows}</tbody>`;
    }

    function initCanaryControls() {
      const cats = Array.from(new Set(DATA.prompts.map(p => p.category)));
      const sel = document.getElementById("cat-filter");
      sel.innerHTML = `<option value="all">All Categories (${DATA.prompts.length})</option>` +
        cats.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join("");
      const slider = document.getElementById("step-slider");
      slider.max = String(DATA.allEvalSteps.length);
      slider.value = String(state.sliderIdx);
    }

    function filteredPrompts() {
      const q = state.search.trim().toLowerCase();
      return DATA.prompts.filter(p => {
        if (state.catFilter !== "all" && p.category !== state.catFilter) return false;
        if (!q) return true;
        if (p.prompt.toLowerCase().includes(q) || p.id.toLowerCase().includes(q) || p.category.toLowerCase().includes(q)) return true;
        if ((p.expected || []).some(e => e.toLowerCase().includes(q))) return true;
        return visibleRuns().some(r => Object.values(r.evals).some(ev =>
          ev.completions && String(ev.completions[p.id] || "").toLowerCase().includes(q)
        ));
      });
    }

    function pickEvalForSnapshot(run, targetStep) {
      const evs = Object.values(run.evals).filter(e => e.completions && Object.keys(e.completions).length);
      if (!evs.length) return null;
      if (targetStep === "latest") return evs[evs.length - 1];
      let chosen = null;
      evs.forEach(e => { if (e.step <= targetStep) chosen = e; });
      return chosen || evs[0];
    }

    function renderCanaries() {
      const box = document.getElementById("canary-container");
      const bar = document.getElementById("snapshot-bar");
      const runs = visibleRuns();
      const prompts = filteredPrompts();

      const targetStep = state.sliderIdx >= DATA.allEvalSteps.length
        ? "latest"
        : DATA.allEvalSteps[state.sliderIdx];
      document.getElementById("step-slider-lbl").textContent =
        targetStep === "latest" ? "Latest Step" : `Step ${Number(targetStep).toLocaleString()}`;
      bar.style.display = state.canaryView === "snapshot" ? "flex" : "none";

      if (state.canaryView === "snapshot") {
        const snapEvals = runs.map(r => ({ r, ev: pickEvalForSnapshot(r, targetStep) }));
        const hdr = snapEvals.map(({ r, ev }) =>
          `<th><span class="run-dot" style="background:${runColor(r)};margin-right:5px;"></span>${esc(r.name)}${ev ? ` <span class="sub mono">@${ev.step}</span>` : ""}</th>`
        ).join("");
        const rows = prompts.map(p => {
          const exp = (p.expected || []).join(" | ");
          const tds = snapEvals.map(({ ev }) => {
            const comp = ev && ev.completions ? ev.completions[p.id] : null;
            if (comp == null) return `<td class="sub">—</td>`;
            const hit = ev.hits && ev.hits[p.id];
            const b = hit ? `<span class="badge-hit">✓</span>` : `<span class="badge-miss">✗</span>`;
            return `<td class="mono">${b}${esc(comp)}</td>`;
          }).join("");
          return `<tr>
            <td><strong>${esc(p.id)}</strong><div class="sub">${esc(p.category)}</div></td>
            <td class="mono">${esc(p.prompt)}<div class="sub">Expected: ${esc(exp || "—")}</div></td>
            ${tds}
          </tr>`;
        }).join("");
        box.innerHTML = `<div class="table-scroll"><table>
          <thead><tr><th>Probe</th><th>Raw Prompt &amp; Expected</th>${hdr}</tr></thead>
          <tbody>${rows}</tbody>
        </table></div>`;
      } else {
        // Per-prompt evolution timelines across all logged steps
        box.innerHTML = prompts.map(p => {
          const exp = (p.expected || []).join(" | ");
          const hdr = runs.map(r => `<th><span class="run-dot" style="background:${runColor(r)};margin-right:5px;"></span>${esc(r.name)}</th>`).join("");
          const stepRows = DATA.allEvalSteps.map(s => {
            const cells = runs.map(r => {
              const ev = r.evals[String(s)];
              const comp = ev && ev.completions ? ev.completions[p.id] : null;
              if (comp == null) return null;
              const hit = ev.hits && ev.hits[p.id];
              const b = hit ? `<span class="badge-hit">✓</span>` : `<span class="badge-miss">✗</span>`;
              return `<td class="mono">${b}${esc(comp)}</td>`;
            });
            if (cells.every(c => c === null)) return "";
            return `<tr><td class="mono sub">${s.toLocaleString()}</td>${cells.map(c => c || '<td class="sub">—</td>').join("")}</tr>`;
          }).join("");
          return `<div style="border-top:1px solid var(--border);padding:12px 15px;">
            <div style="margin-bottom:6px;">
              <strong>${esc(p.id)}</strong> <span class="feat-pill info">${esc(p.category)}</span>
              <span class="mono" style="margin-left:8px;">"${esc(p.prompt)}"</span>
              <span class="sub mono" style="margin-left:8px;">(Expected: ${esc(exp || "—")})</span>
            </div>
            <div class="table-scroll"><table>
              <thead><tr><th style="width:90px;">Step</th>${hdr}</tr></thead>
              <tbody>${stepRows || '<tr><td colspan="99" class="sub">No completions logged.</td></tr>'}</tbody>
            </table></div>
          </div>`;
        }).join("");
      }
    }

    function renderAll() {
      renderHeaderAndPills();
      renderCards();
      renderLeaderboard();
      renderCharts();
      renderCoreTable();
      renderCanaries();
    }

    document.getElementById("theme-btn").addEventListener("click", () => {
      document.documentElement.classList.toggle("light");
    });
    document.getElementById("toggle-cards-btn").addEventListener("click", () => {
      state.showCards = !state.showCards; renderCards();
    });
    document.getElementById("show-all-runs-btn").addEventListener("click", () => {
      state.visibleRuns = new Set(DATA.runs.map(r => r.name)); renderAll();
    });
    document.getElementById("anchor-select").addEventListener("change", ev => {
      state.anchorRun = ev.target.value; renderAll();
    });
    document.querySelectorAll("#xaxis-btns button").forEach(btn => {
      btn.addEventListener("click", () => {
        state.xAxis = btn.dataset.x;
        document.querySelectorAll("#xaxis-btns button").forEach(b => b.classList.toggle("active", b === btn));
        renderCharts();
      });
    });
    document.querySelectorAll("#delta-btns button").forEach(btn => {
      btn.addEventListener("click", () => {
        state.curveMode = btn.dataset.mode;
        document.querySelectorAll("#delta-btns button").forEach(b => b.classList.toggle("active", b === btn));
        renderCharts();
      });
    });
    document.querySelectorAll("#cap-btns button").forEach(btn => {
      btn.addEventListener("click", () => {
        state.capMode = btn.dataset.cap;
        document.querySelectorAll("#cap-btns button").forEach(b => b.classList.toggle("active", b === btn));
        renderCharts();
      });
    });
    document.querySelectorAll("#telem-btns button").forEach(btn => {
      btn.addEventListener("click", () => {
        state.telemKey = btn.dataset.telem;
        document.querySelectorAll("#telem-btns button").forEach(b => b.classList.toggle("active", b === btn));
        renderCharts();
      });
    });
    document.querySelectorAll("#canary-view-btns button").forEach(btn => {
      btn.addEventListener("click", () => {
        state.canaryView = btn.dataset.cview;
        document.querySelectorAll("#canary-view-btns button").forEach(b => b.classList.toggle("active", b === btn));
        renderCanaries();
      });
    });
    document.getElementById("step-slider").addEventListener("input", ev => {
      state.sliderIdx = Number(ev.target.value);
      renderCanaries();
    });
    document.getElementById("cat-filter").addEventListener("change", ev => {
      state.catFilter = ev.target.value;
      renderCanaries();
    });
    document.getElementById("prompt-search").addEventListener("input", ev => {
      state.search = ev.target.value;
      renderCanaries();
    });

    initCanaryControls();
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
) -> LLMComparisonBundle:
    """Build `LLMComparisonBundle` and write standalone HTML and Markdown comparison reports."""
    bundle = build_llm_comparison_bundle(run_dirs, root=root)
    if html_path is not None:
        out_html = Path(html_path)
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(render_llm_html_report(bundle), encoding="utf-8")
    if markdown_path is not None:
        out_md = Path(markdown_path)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(render_llm_markdown_report(bundle), encoding="utf-8")
    return bundle
