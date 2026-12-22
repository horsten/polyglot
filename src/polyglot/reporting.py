"""Multi-run canary & validation trajectory report generator (Markdown + standalone HTML).

Reads per-checkpoint `metrics.jsonl` logs and `config.yaml` files across two or more
Polyglot training directories (e.g. `checkpoints/default_60m` and
`checkpoints/polar_express_60m`), optionally evaluates any saved `.pt` checkpoints
(`best.pt`, `latest.pt`, `step_*.pt`) with beam search on the unified canary prompt set,
and exports:
  1. A GitHub-Flavored Markdown report (`canary_comparison.md`), and
  2. A zero-dependency interactive standalone HTML dashboard (`canary_comparison.html`).
"""

from __future__ import annotations

import bisect
import datetime as dt
import gc
import html
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from polyglot.checkpoint import load_checkpoint
from polyglot.config import InferenceConfig, PolyglotConfig, default_canary_prompts
from polyglot.hardware import configure_cuda_performance, resolve_device
from polyglot.inference import Translator

DEFAULT_ARCHIVE_DIR = Path("/run/media/th/Library/scratch/polyglot/checkpoints")
_STEP_CKPT_RE = re.compile(r"^step_(\d+)\.pt$")


@dataclass(frozen=True)
class CanaryPrompt:
    """Canonical diagnostic translation prompt tracked across checkpoints."""

    id: str
    title: str
    direction: str  # "da->en" or "en->da"
    target_lang: str  # "en" or "da"
    src: str
    note: str = ""

    @property
    def key(self) -> str:
        return f"{self.direction}::{self.src}"


@dataclass
class EvalRecord:
    """Logged validation metrics and greedy canary translations at a single step."""

    step: int
    val_loss: float
    val_ppl: float
    epoch: float | None = None
    da_en_bleu: float | None = None
    da_en_chrf2pp: float | None = None
    en_da_bleu: float | None = None
    en_da_chrf2pp: float | None = None
    translations: dict[str, str] = field(default_factory=dict)


@dataclass
class SavedCheckpointResult:
    """Beam-search (or greedy) canary translations generated from a saved `.pt` file."""

    label: str  # e.g. "best.pt" or "latest.pt"
    step: int
    beams: int
    best_val_loss: float | None
    translations: dict[str, str] = field(default_factory=dict)


@dataclass
class RunSummary:
    """Aggregated training telemetry, eval snapshots, and saved checkpoint translations."""

    name: str
    run_dir: Path
    optimizer_desc: str
    max_steps: int
    latest_step: int
    mean_tok_per_sec: float
    best_eval_step: int | None
    best_val_loss: float | None
    best_da_en_bleu: float | None
    best_en_da_bleu: float | None
    steps_per_epoch: float | None = None
    latest_epoch: float | None = None
    max_epochs: float | None = None
    default_visible: bool = True
    evals: dict[int, EvalRecord] = field(default_factory=dict)
    saved_checkpoints: list[SavedCheckpointResult] = field(default_factory=list)


@dataclass
class ComparisonBundle:
    """Complete multi-run comparison dataset ready for Markdown/HTML serialization."""

    generated_at: str
    prompts: list[CanaryPrompt]
    runs: list[RunSummary]
    all_steps: list[int]
    shared_steps: list[int]


_KNOWN_PROMPT_META: list[tuple[str, str, str, str]] = [
    (
        "nødt til at finde bilen",
        "car_da_en",
        "Car #1 (da→en): 'nødt til'",
        "OPUS-100 val[0] — tests modal obligation ('has to' / 'needs to') & subject agreement.",
    ),
    (
        "get to the car",
        "car_en_da",
        "Car #2 (en→da): 'hen' watch",
        "OPUS-100 val[0] — tests zero-trigger Danish directional particle ('hen til bilen') & 'nødt til'.",
    ),
    (
        "leave Copenhagen tonight",
        "copenhagen_en_da",
        "Copenhagen (en→da): clause & adverb",
        "Tests single 'desværre' placement (avoiding double-adverb repetition) & 'forlade København i aften'.",
    ),
    (
        "get over to the station",
        "station_en_da",
        "Station / Train (en→da): 'over til'",
        "Tests spatial particle 'over til stationen' & temporal 'før det sidste tog kører/går'.",
    ),
    (
        "rødgrød med fløde",
        "roedgroed_da_en",
        "Rødgrød med fløde (da→en): cultural OOV",
        "Tests Danish idiom 'Det kan da slet ikke passe' + culinary compound 'rødgrød med fløde'.",
    ),
    (
        "toget til Aarhus",
        "aarhus_da_en",
        "Aarhus / Weather (da→en): V2 & 'ellers'",
        "Tests Danish V2 inversion ('I morgen tager vi...') & conditional 'hvis vejret ellers tillader det'.",
    ),
    (
        "klassisk dansk smørrebrød",
        "smoerrebroed_da_en",
        "Smørrebrød & Aegean (da→en): compounds",
        "Tests cultural compound 'smørrebrød' & geographic proper noun 'Det Ægæiske Hav' ('the Aegean Sea').",
    ),
    (
        "Danish berry pudding with cream",
        "berry_pudding_en_da",
        "Berry pudding (en→da): culinary reverse",
        "Tests 'bærpudding / rødgrød med fløde' & compound 'sommeraften'.",
    ),
    (
        "as easy as it looked",
        "told_you_jo_en_da",
        "Presupposition 'jo' (en→da): 'sagde jo'",
        "Zero-trigger particle: English stress on 'I told you...' naturally elicits Danish 'Jeg sagde jo...'.",
    ),
    (
        "appointment tomorrow morning, have you",
        "tag_vel_en_da",
        "Epistemic tag 'vel' (en→da): 'have you?' → 'vel?'",
        "Non-isomorphic tag question: idiomatic Danish replaces English 'have you?' with 'vel?' (avoiding calque 'har du?').",
    ),
    (
        "quiet weekend at home",
        "weekend_glaeder_en_da",
        "Reflexive & locative (en→da): 'glæder mig' & 'derhjemme'",
        "Tests idiomatic Danish reflexive 'glæder mig til' (vs. 'ser frem til') & static locative '(der)hjemme' (vs. directional 'hjem').",
    ),
    (
        "back door is locked",
        "back_door_lige_en_da",
        "Minimizer 'lige' (en→da): 'Vent lige...'",
        "High-bar zero-trigger immediacy particle: idiomatic Danish inserts 'lige' ('Vent lige...') & compound 'bagdøren'.",
    ),
    (
        "slipper vi i det mindste for",
        "slippe_for_da_en",
        "Untranslatable 'slippe for' (da→en): 'don't have to'",
        "Danish 'slippe for at [V]' ('not have to / avoid') has no 1-to-1 English verb; literal traps yield 'get rid of' or 'let go'.",
    ),
    (
        "åbner vinduet et øjeblik",
        "vel_vinduet_da_en",
        "Modal 'vel' + 'gør ikke noget' (da→en): politeness",
        "Stacks 'Det gør ikke noget' ('doesn't matter / don't mind', not 'do anything') + epistemic particle 'vel' ('I guess / ...?').",
    ),
    (
        "bænken nede ved havnen og spillede skak",
        "sad_spillede_da_en",
        "Postural 'sad ... og spillede' (da→en): progressive & dropped 'og'",
        "Danish postural pseudo-coordination ('sad ... og spillede') maps best to English 'sitting ... playing chess' (dropping pseudo-coordinator 'og').",
    ),
    (
        "ingen kom noget til i ulykken",
        "kom_noget_til_da_en",
        "Idiom 'kom noget til' (da→en): 'got hurt'",
        "High-bar idiomatic inversion: 'ingen kom noget til' means 'no one got hurt/injured' (not 'came to the accident') + 'trods alt' ('after all').",
    ),
]


def _classify_prompt(direction: str, src: str, index: int) -> CanaryPrompt:
    target_lang = "en" if direction == "da->en" else "da"
    src_lower = src.lower()
    for needle, pid, title, note in _KNOWN_PROMPT_META:
        if needle.lower() in src_lower:
            return CanaryPrompt(
                id=pid,
                title=title,
                direction=direction,
                target_lang=target_lang,
                src=src,
                note=note,
            )
    short = src if len(src) <= 38 else (src[:35] + "...")
    return CanaryPrompt(
        id=f"prompt_{index}",
        title=f"{direction}: {short}",
        direction=direction,
        target_lang=target_lang,
        src=src,
        note="",
    )


def detect_milestones(direction: str, src: str, hyp: str) -> list[dict[str, str]]:
    """Return lightweight linguistic milestone badges for quick visual scanning."""
    if not hyp:
        return []
    badges: list[dict[str, str]] = []
    h_low = hyp.lower()
    s_low = src.lower()

    if "get to the car" in s_low and direction == "en->da":
        if re.search(r"\bhen\b", h_low):
            badges.append({"text": "✓ hen", "kind": "good"})
        if "nødt til" in h_low:
            badges.append({"text": "✓ nødt til", "kind": "good"})
        if "få fat i" in h_low:
            badges.append({"text": "✓ få fat i", "kind": "info"})

    elif "nødt til at finde bilen" in s_low and direction == "da->en":
        if re.search(r"\bone of us (has|needs) to\b", h_low):
            badges.append({"text": "✓ singular verb", "kind": "good"})
        elif "a of us" in h_low:
            badges.append({"text": "⚠ 'A of us'", "kind": "warn"})

    elif "leave copenhagen tonight" in s_low and direction == "en->da":
        n_desv = len(re.findall(r"\bdesværre\b", h_low))
        if n_desv == 1:
            badges.append({"text": "✓ 1× desværre", "kind": "good"})
        elif n_desv >= 2:
            badges.append({"text": f"⚠ {n_desv}× desværre", "kind": "warn"})
        if re.search(r"\bforlade\b", h_low):
            badges.append({"text": "✓ forlade", "kind": "good"})

    elif "get over to the station" in s_low and direction == "en->da":
        if "over til" in h_low:
            badges.append({"text": "✓ over til", "kind": "good"})
        if "kælling" in h_low:
            badges.append({"text": "⚠ subtitle slang", "kind": "warn"})
        if re.search(r"\bsidste tog\b", h_low):
            badges.append({"text": "✓ sidste tog", "kind": "info"})

    elif "rødgrød" in s_low and direction == "da->en":
        if any(w in h_low for w in ("rødgrød", "berry", "pudding", "porridge")):
            badges.append({"text": "✓ culinary", "kind": "good"})
        if "redhead" in h_low or "flushing redneed" in h_low:
            badges.append({"text": "🤣 flushing redneed!", "kind": "warn"})
        elif "red bread" in h_low:
            badges.append({"text": "🍞 red bread", "kind": "info"})
        if "with cream" in h_low:
            badges.append({"text": "✓ with cream", "kind": "good"})

    elif "aarhus" in s_low and direction == "da->en":
        if "weather" in h_low:
            badges.append({"text": "✓ weather", "kind": "good"})
        if "allow" in h_low or "permit" in h_low:
            badges.append({"text": "✓ allow(s)", "kind": "good"})

    elif "smørrebrød" in s_low and direction == "da->en":
        if "aegean" in h_low:
            badges.append({"text": "✓ Aegean Sea", "kind": "good"})
        elif "european sea" in h_low:
            badges.append({"text": "⚠ European Sea", "kind": "warn"})
        if any(w in h_low for w in ("smørrebrød", "open sandwich", "butter bread")):
            badges.append({"text": "✓ smørrebrød", "kind": "good"})

    elif "berry pudding" in s_low and direction == "en->da":
        if "fløde" in h_low:
            badges.append({"text": "✓ fløde", "kind": "good"})
        if "sommeraften" in h_low:
            badges.append({"text": "✓ sommeraften", "kind": "info"})

    elif "as easy as it looked" in s_low and direction == "en->da":
        if re.search(r"\bjo\b", h_low):
            badges.append({"text": "✓ jo", "kind": "good"})

    elif "appointment tomorrow morning, have you" in s_low and direction == "en->da":
        if re.search(r"\bvel\b", h_low):
            badges.append({"text": "✓ vel", "kind": "good"})
        if re.search(r"\bhar du\?", h_low):
            badges.append({"text": "⚠ 'har du?' calque", "kind": "warn"})
        if "i morgen tidlig" in h_low:
            badges.append({"text": "✓ i morgen tidlig", "kind": "info"})

    elif "quiet weekend at home" in s_low and direction == "en->da":
        if "glæder mig" in h_low:
            badges.append({"text": "✓ glæder mig", "kind": "good"})
        elif "ser" in h_low and "frem til" in h_low:
            badges.append({"text": "ℹ ser frem til", "kind": "info"})
        if re.search(r"\b(derhjemme|hjemme)\b", h_low):
            badges.append({"text": "✓ (der)hjemme", "kind": "good"})
        elif re.search(r"\bhjem\b", h_low):
            badges.append({"text": "⚠ 'hjem'", "kind": "warn"})

    elif "back door is locked" in s_low and direction == "en->da":
        if re.search(r"\blige\b", h_low):
            badges.append({"text": "✓ lige", "kind": "good"})
        if "bagdøren" in h_low:
            badges.append({"text": "✓ bagdøren", "kind": "info"})

    elif "slipper vi i det mindste for" in s_low and direction == "da->en":
        if re.search(
            r"\b((don't|don’t|do not|won't|won’t|will not) have to|avoid|spared|get away from|get out of driving)\b",
            h_low,
        ):
            badges.append({"text": "✓ avoidance", "kind": "good"})
        elif "get rid of" in h_low or "let us go" in h_low:
            badges.append({"text": "⚠ literal 'slippe'", "kind": "warn"})

    elif "åbner vinduet et øjeblik" in s_low and direction == "da->en":
        if re.search(
            r"\b((doesn't|doesn’t|does not|won't|won’t|will not) matter|(don't|don’t|wouldn't|wouldn’t) mind|be (okay|alright))\b",
            h_low,
        ):
            badges.append({"text": "✓ doesn't matter", "kind": "good"})
        elif "do anything" in h_low:
            badges.append({"text": "⚠ 'do anything'", "kind": "warn"})
        if re.search(r"\b(i guess|i suppose)\b", h_low) or h_low.rstrip().endswith("?"):
            badges.append({"text": "✓ 'vel' appeal", "kind": "info"})

    elif "spillede skak" in s_low and direction == "da->en":
        if re.search(r"\bsitting\b.*\bplaying\b", h_low):
            badges.append({"text": "✓ sitting ... playing", "kind": "good"})
            if not re.search(r"\bsitting\b.*\band\s+playing\b", h_low):
                badges.append({"text": "✓ dropped 'og'", "kind": "good"})
            else:
                badges.append({"text": "ℹ kept 'and'", "kind": "info"})
        elif re.search(r"\band played\b", h_low):
            badges.append({"text": "ℹ finite 'and played'", "kind": "info"})
        if "chess" in h_low:
            badges.append({"text": "✓ chess", "kind": "good"})

    elif "ingen kom noget til i ulykken" in s_low and direction == "da->en":
        if re.search(r"\b(hurt|injured|harmed)\b", h_low):
            badges.append({"text": "✓ got hurt", "kind": "good"})
        elif re.search(r"\bcame (in)?to the accident\b", h_low):
            badges.append({"text": "⚠ literal 'came to'", "kind": "warn"})
        if "after all" in h_low:
            badges.append({"text": "✓ after all", "kind": "info"})

    if len(hyp) > max(140, int(len(src) * 2.2)):
        badges.append({"text": "⚠ repetition loop", "kind": "warn"})

    return badges


_SUPERSEDED_RUN_NAMES: frozenset[str] = frozenset(
    {
        "polar_express_60m",
        "polar_express_60m_cooldown",
    }
)
_SCRATCH_RUN_PREFIXES: tuple[str, ...] = ("smoke_", "ablate_", ".")


def discover_run_dirs(
    checkpoints_root: Path = Path("checkpoints"),
    *,
    include_all: bool = True,
) -> list[Path]:
    """Auto-discover comparison run directories containing `metrics.jsonl`.

    Includes all real runs (`default_60m`, `augmented_60m`, new runs, and historical
    `polar_express_60m*` runs—the latter marked `default_visible=False` so they start
    toggled off in the HTML dashboard until clicked), while skipping temporary
    `smoke_*` / `ablate_*` / `.` scratch folders.
    """
    if not checkpoints_root.exists():
        return []
    all_candidates = [
        p
        for p in checkpoints_root.iterdir()
        if p.is_dir()
        and (p / "metrics.jsonl").exists()
        and not p.name.startswith(_SCRATCH_RUN_PREFIXES)
    ]
    if not include_all:
        filtered = [p for p in all_candidates if p.name not in _SUPERSEDED_RUN_NAMES]
        if filtered:
            all_candidates = filtered

    def _sort_key(p: Path) -> tuple[int, str]:
        if p.name == "default_60m":
            return (0, p.name)
        if p.name == "augmented_60m":
            return (1, p.name)
        if p.name in _SUPERSEDED_RUN_NAMES:
            return (3, p.name)
        return (2, p.name)

    return sorted(all_candidates, key=_sort_key)


def _describe_optimizer(cfg: PolyglotConfig | None) -> str:
    if cfg is None:
        return "Muon + AdamW"
    o = cfg.optim
    ortho = "torch.Muon" if o.muon_backend == "torch" else f"{o.muon_ortho}({o.muon_ns_steps})"
    parts = [ortho, f"lr={o.muon_lr:g}"]
    if o.muon_weight_decay != 0.01 or o.muon_wd_schedule != "constant":
        wd_tag = f"wd={o.muon_weight_decay:g}"
        if o.muon_wd_schedule == "coupled_lr":
            if o.muon_wd_min_ratio > 0.0:
                wd_tag += f"(iso>={o.muon_wd_min_ratio:g})"
            else:
                wd_tag += "(iso)"
        parts.append(wd_tag)
    if o.muon_normuon:
        parts.append(f"normuon(β2={o.muon_beta2:g})")
    if o.muon_cautious_wd:
        parts.append("cautious_wd")
    if abs(o.adamw_lr - 0.0006) > 1e-9 or abs(o.adamw_weight_decay - 0.01) > 1e-9:
        aw_tag = f"adamw={o.adamw_lr:g}"
        if abs(o.adamw_weight_decay - 0.01) > 1e-9:
            aw_tag += f"(wd={o.adamw_weight_decay:g})"
        parts.append(aw_tag)
    if o.scheduler == "wsd_power":
        parts.append(f"wsd_power(p={o.wsd_power:g},d={o.decay_ratio:g},min={o.min_lr_ratio:g})")
    elif o.scheduler != "wsd" or o.decay_ratio != 0.2 or o.min_lr_ratio != 0.1:
        parts.append(f"{o.scheduler}(d={o.decay_ratio:g},min={o.min_lr_ratio:g})")
    return ", ".join(parts)


def _estimate_steps_per_epoch(cfg: PolyglotConfig | None) -> float | None:
    """Estimate optimizer steps per dataset epoch from `manifest.json` without loading `train.pt`."""
    if cfg is None:
        return None
    cache_dir = Path(cfg.data.data_dir) / f"v{cfg.model.vocab_size}_len{cfg.model.max_seq_len}"
    manifest_path = cache_dir / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    eff_budget = float(
        max(1, cfg.training.max_tokens_per_batch * max(1, cfg.training.grad_accum_steps))
    )
    dir_mult = 2.0 if cfg.data.direction == "both" else 1.0

    cached_32k = manifest.get("steps_per_epoch_32k_both")
    if isinstance(cached_32k, (int, float)) and cached_32k > 0:
        return max(1.0, float(cached_32k) * (dir_mult / 2.0) * (32768.0 / eff_budget))

    da_tok = float(manifest.get("train_da_tokens", 0))
    en_tok = float(manifest.get("train_en_tokens", 0))
    n_pairs = float(manifest.get("train_pairs", 0))
    if n_pairs <= 0 or (da_tok + en_tok) <= 0:
        return None
    total_toks = dir_mult * (da_tok + en_tok + 3.0 * n_pairs)
    return max(1.0, total_toks / (0.86 * eff_budget))


def _build_epoch_interpolator(
    train_epochs_by_step: dict[int, int],
    steps_per_epoch: float | None,
):
    """Return `step -> fractional_epoch` interpolating observed epoch transitions + manifest fallback."""
    sorted_pairs = sorted(train_epochs_by_step.items())
    sorted_steps = [s for s, _ in sorted_pairs]
    ep_first_step: dict[int, int] = {0: 0}
    for s, ep in sorted_pairs:
        if ep not in ep_first_step:
            ep_first_step[ep] = s

    def _epoch_at(step: int, logged_int_epoch: int | None = None) -> float | None:
        if step <= 0:
            return 0.0
        if not sorted_pairs and logged_int_epoch is None:
            return round(step / steps_per_epoch, 3) if (steps_per_epoch and steps_per_epoch > 0) else None

        if sorted_pairs and step > sorted_steps[-1]:
            last_s = sorted_steps[-1]
            base_ep = _epoch_at(last_s)
            denom = steps_per_epoch
            if (denom is None or denom <= 0) and base_ep and base_ep > 0:
                denom = last_s / base_ep
            if denom and denom > 0 and base_ep is not None:
                return round(base_ep + (step - last_s) / denom, 3)
            return base_ep

        if logged_int_epoch is not None:
            ep = logged_int_epoch
        else:
            idx = bisect.bisect_right(sorted_steps, step) - 1
            ep = sorted_pairs[idx][1] if idx >= 0 else 0

        s0 = ep_first_step.get(ep, 0)
        if (ep + 1) in ep_first_step and ep_first_step[ep + 1] > s0:
            span = float(ep_first_step[ep + 1] - s0)
            return round(ep + min(0.999, max(0.0, (step - s0) / span)), 3)

        denom = steps_per_epoch
        if (denom is None or denom <= 0) and ep > 0 and s0 > 0:
            denom = float(s0) / float(ep)
        if denom and denom > 0:
            return round(ep + max(0.0, (step - s0) / denom), 3)
        return float(ep)

    return _epoch_at


_BACKFILL_CACHE_FILENAME = "backfill_cache.json"


def _load_backfill_cache(run_dir: Path) -> dict[str, Any]:
    cache_path = run_dir / _BACKFILL_CACHE_FILENAME
    if not cache_path.exists():
        return {"greedy_steps": {}, "saved_beams": {}}
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {
                "greedy_steps": dict(raw.get("greedy_steps", {})),
                "saved_beams": dict(raw.get("saved_beams", {})),
            }
    except (OSError, json.JSONDecodeError):
        pass
    return {"greedy_steps": {}, "saved_beams": {}}


def _save_backfill_cache(run_dir: Path, cache_obj: dict[str, Any]) -> None:
    cache_path = run_dir / _BACKFILL_CACHE_FILENAME
    tmp_path = run_dir / f".{_BACKFILL_CACHE_FILENAME}.tmp"
    try:
        tmp_path.write_text(
            json.dumps(cache_obj, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        tmp_path.replace(cache_path)
    except OSError:
        pass


def _parse_single_run_logs(
    run_dir: Path,
) -> tuple[RunSummary, PolyglotConfig | None, list[tuple[str, str]]]:
    cfg_path = run_dir / "config.yaml"
    cfg = PolyglotConfig.from_yaml(cfg_path) if cfg_path.exists() else None
    metrics_path = run_dir / "metrics.jsonl"

    evals_by_step: dict[int, EvalRecord] = {}
    eval_raw_epochs: dict[int, int] = {}
    train_epochs_by_step: dict[int, int] = {}
    discovered_prompts: list[tuple[str, str]] = []
    seen_prompts: set[tuple[str, str]] = set()
    latest_train_step = 0
    tok_rates: list[float] = []

    def _record_prompt(direction: str, src: str) -> str:
        pair = (direction, src)
        if pair not in seen_prompts:
            seen_prompts.add(pair)
            discovered_prompts.append(pair)
        return f"{direction}::{src}"

    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    row = json.loads(stripped)
                except json.JSONDecodeError:
                    continue

                step = int(row.get("step", 0))
                rtype = row.get("type")
                if rtype == "train":
                    latest_train_step = max(latest_train_step, step)
                    if "epoch" in row and row["epoch"] is not None:
                        train_epochs_by_step[step] = int(row["epoch"])
                    tps = float(row.get("tok_per_sec", 0.0))
                    if step > 100 and tps > 50_000:
                        tok_rates.append(tps)
                elif rtype == "eval":
                    latest_train_step = max(latest_train_step, step)
                    if "epoch" in row and row["epoch"] is not None:
                        eval_raw_epochs[step] = int(row["epoch"])
                    translations: dict[str, str] = {}
                    for sample_key, direction in (
                        ("sample_da_en", "da->en"),
                        ("sample_en_da", "en->da"),
                    ):
                        s_obj = row.get(sample_key)
                        if isinstance(s_obj, dict) and s_obj.get("src") and "hyp" in s_obj:
                            pkey = _record_prompt(direction, str(s_obj["src"]))
                            translations[pkey] = str(s_obj["hyp"])

                    for c_obj in row.get("canaries", []):
                        if (
                            isinstance(c_obj, dict)
                            and c_obj.get("dir") in ("da->en", "en->da")
                            and c_obj.get("src")
                            and "hyp" in c_obj
                        ):
                            pkey = _record_prompt(str(c_obj["dir"]), str(c_obj["src"]))
                            translations[pkey] = str(c_obj["hyp"])

                    evals_by_step[step] = EvalRecord(
                        step=step,
                        val_loss=float(row.get("val_loss", 0.0)),
                        val_ppl=float(row.get("val_ppl", 0.0)),
                        da_en_bleu=(
                            float(row["da_en_bleu"]) if "da_en_bleu" in row else None
                        ),
                        da_en_chrf2pp=(
                            float(row["da_en_chrf2pp"]) if "da_en_chrf2pp" in row else None
                        ),
                        en_da_bleu=(
                            float(row["en_da_bleu"]) if "en_da_bleu" in row else None
                        ),
                        en_da_chrf2pp=(
                            float(row["en_da_chrf2pp"]) if "en_da_chrf2pp" in row else None
                        ),
                        translations=translations,
                    )

    # Merge any previously persisted archive-backfilled greedy translations
    backfill_cache = _load_backfill_cache(run_dir)
    for step_str, cached_trans in backfill_cache.get("greedy_steps", {}).items():
        if not isinstance(cached_trans, dict):
            continue
        try:
            b_step = int(step_str)
        except ValueError:
            continue
        if b_step <= 0:
            continue
        rec = evals_by_step.get(b_step)
        if rec is None:
            rec = EvalRecord(step=b_step, val_loss=0.0, val_ppl=0.0, translations={})
            evals_by_step[b_step] = rec
        for pkey, hyp in cached_trans.items():
            if isinstance(pkey, str) and "::" in pkey and isinstance(hyp, str):
                d_str, s_str = pkey.split("::", 1)
                if d_str in ("da->en", "en->da") and s_str:
                    _record_prompt(d_str, s_str)
                    rec.translations.setdefault(pkey, hyp)

    steps_per_epoch = _estimate_steps_per_epoch(cfg)
    epoch_at = _build_epoch_interpolator(train_epochs_by_step, steps_per_epoch)
    for step, rec in evals_by_step.items():
        rec.epoch = epoch_at(step, eval_raw_epochs.get(step))

    max_steps = cfg.training.max_steps if cfg is not None else max(latest_train_step, 1)
    latest_epoch = epoch_at(latest_train_step) if latest_train_step > 0 else None
    max_epochs = epoch_at(max_steps) if max_steps > 0 else None
    if steps_per_epoch is None and latest_epoch and latest_epoch > 0 and latest_train_step > 0:
        steps_per_epoch = round(latest_train_step / latest_epoch, 1)

    best_step: int | None = None
    best_val_loss: float | None = None
    best_da_en_bleu: float | None = None
    best_en_da_bleu: float | None = None

    for step, rec in sorted(evals_by_step.items()):
        if best_val_loss is None or rec.val_loss < best_val_loss:
            best_val_loss = rec.val_loss
            best_step = step
        if rec.da_en_bleu is not None:
            best_da_en_bleu = max(best_da_en_bleu or 0.0, rec.da_en_bleu)
        if rec.en_da_bleu is not None:
            best_en_da_bleu = max(best_en_da_bleu or 0.0, rec.en_da_bleu)

    mean_tps = (sum(tok_rates) / len(tok_rates)) if tok_rates else 0.0
    summary = RunSummary(
        name=run_dir.name,
        run_dir=run_dir,
        optimizer_desc=_describe_optimizer(cfg),
        max_steps=max_steps,
        latest_step=latest_train_step,
        mean_tok_per_sec=round(mean_tps, 1),
        best_eval_step=best_step,
        best_val_loss=best_val_loss,
        best_da_en_bleu=best_da_en_bleu,
        best_en_da_bleu=best_en_da_bleu,
        steps_per_epoch=round(steps_per_epoch, 1) if steps_per_epoch else None,
        latest_epoch=latest_epoch,
        max_epochs=max_epochs,
        default_visible=(run_dir.name not in _SUPERSEDED_RUN_NAMES),
        evals=dict(sorted(evals_by_step.items())),
    )
    return summary, cfg, discovered_prompts


def _evaluate_saved_checkpoints_for_run(
    run: RunSummary,
    prompts: list[CanaryPrompt],
    *,
    beams: int,
    device_spec: str,
    archive_dir: Path | None = DEFAULT_ARCHIVE_DIR,
) -> None:
    """Evaluate `best.pt` / `latest.pt` and backfill missing canaries from local/archived `step_*.pt`."""
    if not prompts:
        return

    backfill_cache = _load_backfill_cache(run.run_dir)
    greedy_cache: dict[str, dict[str, str]] = backfill_cache.setdefault("greedy_steps", {})
    beam_cache: dict[str, dict[str, Any]] = backfill_cache.setdefault("saved_beams", {})
    cache_dirty = False

    resolved_dev: Any = None

    def _get_device() -> Any:
        nonlocal resolved_dev
        if resolved_dev is None:
            resolved_dev = resolve_device(device_spec)
            configure_cuda_performance(resolved_dev)
        return resolved_dev

    step_ckpt_map: dict[str, Path] = {}
    if archive_dir is not None:
        arch_run = archive_dir / run.name
        if arch_run.exists():
            for p in sorted(arch_run.glob("step_*.pt")):
                step_ckpt_map[p.name] = p
    for p in sorted(run.run_dir.glob("step_*.pt")):
        step_ckpt_map[p.name] = p
    step_ckpts = [step_ckpt_map[k] for k in sorted(step_ckpt_map)]
    named_ckpts = [p for name in ("best.pt", "latest.pt") if (p := run.run_dir / name).exists()]

    def _drop_file_page_cache(ckpt_path: Path) -> None:
        """Evict one-shot 590 MB checkpoint pages from Linux cgroup page cache after loading."""
        if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
            return
        try:
            fd = os.open(ckpt_path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass

    def _translate_subset(
        ckpt_path: Path,
        subset: list[CanaryPrompt],
        num_beams: int,
    ) -> tuple[dict[str, str], dict[str, Any]]:
        dev = _get_device()
        model, tokenizer, cfg, meta = load_checkpoint(
            ckpt_path,
            device=dev,
            include_optimizer=False,
        )
        _drop_file_page_cache(ckpt_path)
        precision = "fp32" if dev.type == "cpu" else cfg.training.precision
        translator = Translator(model, tokenizer, device=dev, precision=precision)
        icfg = InferenceConfig(
            max_new_tokens=min(128, cfg.inference.max_new_tokens),
            num_beams=num_beams,
            length_penalty=cfg.inference.length_penalty,
            batch_size=max(16, cfg.inference.batch_size),
        )
        out: dict[str, str] = {}
        for tgt_lang in ("en", "da"):
            group = [p for p in subset if p.target_lang == tgt_lang]
            if not group:
                continue
            hyps = translator.translate_batch(
                [p.src for p in group],
                target_lang=tgt_lang,  # type: ignore[arg-type]
                cfg=icfg,
            ).translations
            for prompt_obj, hyp_str in zip(group, hyps, strict=True):
                out[prompt_obj.key] = hyp_str
        del translator, model
        gc.collect()
        return out, meta

    # 1. Backfill any missing greedy (`beams=1`) step logs if local or archived `step_*.pt` exist
    for sckpt in step_ckpts:
        m_step = _STEP_CKPT_RE.match(sckpt.name)
        missing_prompts = prompts
        if m_step is not None:
            hint_step = int(m_step.group(1))
            existing = run.evals.get(hint_step)
            if existing is not None:
                missing_prompts = [p for p in prompts if p.key not in existing.translations]
                if not missing_prompts:
                    # Skip reading 590MB over USB when all canary prompts are already logged or cached!
                    continue
        try:
            greedy_map, meta = _translate_subset(sckpt, missing_prompts, num_beams=1)
        except Exception:
            continue
        step = int(meta.get("step", 0))
        if step <= 0:
            continue
        rec = run.evals.get(step)
        if rec is None:
            run.evals[step] = EvalRecord(
                step=step,
                val_loss=float(meta.get("best_val_loss", 0.0)),
                val_ppl=0.0,
                translations=dict(greedy_map),
            )
        else:
            for k, v in greedy_map.items():
                rec.translations.setdefault(k, v)
        step_bucket = greedy_cache.setdefault(str(step), {})
        step_changed = False
        for k, v in greedy_map.items():
            if step_bucket.get(k) != v:
                step_bucket[k] = v
                step_changed = True
                cache_dirty = True
        if step_changed:
            _save_backfill_cache(run.run_dir, backfill_cache)
            cache_dirty = False
    run.evals = dict(sorted(run.evals.items()))

    # 2. Evaluate `best.pt` (and `latest.pt` if at a newer step than `best.pt`) with `beams`
    seen_saved_steps: set[tuple[int, int]] = set()
    for ckpt_path in named_ckpts:
        try:
            st = ckpt_path.stat()
            bcache_key = f"{ckpt_path.name}::{st.st_mtime_ns}::{st.st_size}::{beams}"
        except OSError:
            continue

        cached_entry = beam_cache.get(bcache_key)
        cached_trans: dict[str, str] = (
            dict(cached_entry.get("translations", {}))
            if isinstance(cached_entry, dict)
            else {}
        )
        missing_beam_prompts = [p for p in prompts if p.key not in cached_trans]

        if missing_beam_prompts or not isinstance(cached_entry, dict):
            try:
                new_beam_map, meta = _translate_subset(
                    ckpt_path,
                    missing_beam_prompts if cached_trans else prompts,
                    num_beams=beams,
                )
            except Exception:
                continue
            cached_trans.update(new_beam_map)
            step = int(meta.get("step", 0))
            best_val_loss = (
                float(meta["best_val_loss"])
                if meta.get("best_val_loss") is not None
                else None
            )
            beam_cache[bcache_key] = {
                "step": step,
                "best_val_loss": best_val_loss,
                "translations": cached_trans,
            }
            cache_dirty = True
        else:
            step = int(cached_entry.get("step", 0))
            best_val_loss = (
                float(cached_entry["best_val_loss"])
                if cached_entry.get("best_val_loss") is not None
                else None
            )

        dedup_key = (step, beams)
        if ckpt_path.name == "latest.pt" and dedup_key in seen_saved_steps:
            continue
        seen_saved_steps.add(dedup_key)
        run.saved_checkpoints.append(
            SavedCheckpointResult(
                label=ckpt_path.name,
                step=step,
                beams=beams,
                best_val_loss=best_val_loss,
                translations={p.key: cached_trans[p.key] for p in prompts if p.key in cached_trans},
            )
        )

        # Also backfill greedy translations for that exact step if missing from metrics.jsonl
        rec = run.evals.get(step)
        if rec is not None:
            missing_greedy = [p for p in prompts if p.key not in rec.translations]
            if missing_greedy:
                if beams == 1:
                    g_sub = {p.key: cached_trans[p.key] for p in missing_greedy if p.key in cached_trans}
                else:
                    try:
                        g_sub, _ = _translate_subset(ckpt_path, missing_greedy, num_beams=1)
                    except Exception:
                        g_sub = {}
                step_bucket = greedy_cache.setdefault(str(step), {})
                for k, v in g_sub.items():
                    rec.translations.setdefault(k, v)
                    if step_bucket.get(k) != v:
                        step_bucket[k] = v
                        cache_dirty = True

    if cache_dirty:
        _save_backfill_cache(run.run_dir, backfill_cache)


def build_comparison_bundle(
    run_dirs: list[Path],
    *,
    eval_saved: bool = True,
    beams: int = 4,
    device: str = "cpu",
    archive_dir: Path | None = DEFAULT_ARCHIVE_DIR,
) -> ComparisonBundle:
    """Load run logs, unify canary prompts, optionally evaluate saved `.pt` files, and bundle."""
    runs: list[RunSummary] = []
    configs: list[PolyglotConfig | None] = []
    ordered_pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()

    def _add_pair(direction: str, src: str) -> None:
        key = (direction, src)
        if src and key not in seen_pairs:
            seen_pairs.add(key)
            ordered_pairs.append(key)

    for rdir in run_dirs:
        summary, cfg, run_prompts = _parse_single_run_logs(rdir)
        runs.append(summary)
        configs.append(cfg)
        for direction, src in run_prompts:
            _add_pair(direction, src)

    # Ensure both per-run configured prompts and the current canonical `default_canary_prompts()`
    # are always unified so newly added diagnostic prompts backfill across historical runs too.
    prompt_lists: list[list[dict[str, str]]] = [
        cfg.training.canary_prompts for cfg in configs if cfg is not None
    ]
    prompt_lists.append(default_canary_prompts())
    for plist in prompt_lists:
        for item in plist:
            to_lang = item.get("to")
            text = item.get("text", "")
            if to_lang in ("da", "en") and text:
                _add_pair("en->da" if to_lang == "da" else "da->en", text)

    if runs and not any(r.default_visible for r in runs):
        for r in runs:
            r.default_visible = True

    prompts = [
        _classify_prompt(direction, src, idx)
        for idx, (direction, src) in enumerate(ordered_pairs)
    ]

    if eval_saved:
        for run in runs:
            _evaluate_saved_checkpoints_for_run(
                run,
                prompts,
                beams=beams,
                device_spec=device,
                archive_dir=archive_dir,
            )

    all_steps_set: set[int] = set()
    step_sets: list[set[int]] = []
    for run in runs:
        rsteps = set(run.evals.keys())
        all_steps_set |= rsteps
        if rsteps:
            step_sets.append(rsteps)

    shared_steps = sorted(set.intersection(*step_sets)) if len(step_sets) >= 2 else sorted(all_steps_set)
    now_str = dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    return ComparisonBundle(
        generated_at=now_str,
        prompts=prompts,
        runs=runs,
        all_steps=sorted(all_steps_set),
        shared_steps=shared_steps,
    )


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def render_markdown_report(bundle: ComparisonBundle) -> str:
    """Render a clean GitHub-Flavored Markdown side-by-side canary & metric report."""
    lines: list[str] = []
    lines.append("# Polyglot Training Runs — Side-by-Side Canary & Checkpoint Report")
    lines.append("")
    lines.append(
        f"*Generated: `{bundle.generated_at}` — refresh anytime via `uv run polyglot report`*"
    )
    lines.append("")

    # 1. Run Overview Table
    lines.append("## 1. Run Overview")
    lines.append("")
    lines.append(
        "| Run | Muon Configuration | Progress | Epochs (Steps/Ep) | Mean Speed | Best Val NLL (Step) | Best `da->en` BLEU | Best `en->da` BLEU |"
    )
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in bundle.runs:
        pct = 100.0 * r.latest_step / max(1, r.max_steps)
        if r.latest_epoch is not None:
            ep_str = f"`{r.latest_epoch:.2f}`"
            if r.max_epochs is not None and abs(r.max_epochs - r.latest_epoch) >= 0.02:
                ep_str += f" / `{r.max_epochs:.2f}`"
            if r.steps_per_epoch:
                ep_str += f" (`{int(round(r.steps_per_epoch)):,}`/ep)"
        else:
            ep_str = "—"
        best_ep = (
            r.evals[r.best_eval_step].epoch
            if (r.best_eval_step is not None and r.best_eval_step in r.evals)
            else None
        )
        best_ep_tag = f", `ep={best_ep:.2f}`" if best_ep is not None else ""
        best_nll = (
            f"**{r.best_val_loss:.4f}** (`s={r.best_eval_step:,}`{best_ep_tag})"
            if r.best_val_loss is not None and r.best_eval_step is not None
            else "—"
        )
        b_da_en = f"{r.best_da_en_bleu:.2f}" if r.best_da_en_bleu is not None else "—"
        b_en_da = f"{r.best_en_da_bleu:.2f}" if r.best_en_da_bleu is not None else "—"
        tps = f"{r.mean_tok_per_sec:,.0f} tok/s" if r.mean_tok_per_sec > 0 else "—"
        lines.append(
            f"| **`{r.name}`** | `{_md_escape(r.optimizer_desc)}` | "
            f"`{r.latest_step:,} / {r.max_steps:,}` ({pct:.0f}%) | {ep_str} | {tps} | "
            f"{best_nll} | {b_da_en} | {b_en_da} |"
        )
    lines.append("")

    # 2. Saved Checkpoint Beam-Search Head-to-Head (`best.pt` / `latest.pt`)
    any_saved = any(r.saved_checkpoints for r in bundle.runs)
    if any_saved:
        lines.append("## 2. Saved Checkpoints Head-to-Head (Beam Search)")
        lines.append("")
        col_Specs: list[tuple[str, SavedCheckpointResult]] = []
        for r in bundle.runs:
            for sc in r.saved_checkpoints:
                col_Specs.append((f"`{r.name}/{sc.label}` (`s={sc.step:,}`, `beams={sc.beams}`)", sc))

        header = "| Prompt | Source | " + " | ".join(lbl for lbl, _ in col_Specs) + " |"
        sep = "| :--- | :--- | " + " | ".join(":---" for _ in col_Specs) + " |"
        lines.append(header)
        lines.append(sep)
        for p in bundle.prompts:
            cells = []
            for _, sc in col_Specs:
                hyp = sc.translations.get(p.key, "")
                badges = " ".join(
                    f"`{b['text']}`" for b in detect_milestones(p.direction, p.src, hyp)
                )
                cell = _md_escape(hyp) if hyp else "*—*"
                if badges:
                    cell = f"{cell} <br> {badges}"
                cells.append(cell)
            lines.append(
                f"| **{_md_escape(p.title)}** | {_md_escape(p.src)} | " + " | ".join(cells) + " |"
            )
        lines.append("")

    # 3. Overlapping Step Validation Metrics Comparison
    if bundle.all_steps:
        lines.append("## 3. Per-Checkpoint Validation Trajectory")
        lines.append("")
        run_headers = []
        for r in bundle.runs:
            run_headers.append(f"`{r.name}` NLL (PPL)")
            run_headers.append(f"`{r.name}` BLEU (`da->en` / `en->da`)")
        extra_delta = (
            [f"Δ NLL (`{bundle.runs[1].name}` - `{bundle.runs[0].name}`)"]
            if len(bundle.runs) >= 2
            else []
        )
        lines.append("| Step | " + " | ".join(run_headers + extra_delta) + " |")
        lines.append("| ---: | " + " | ".join(":---:" for _ in (run_headers + extra_delta)) + " |")
        for step in bundle.all_steps:
            row_cells: list[str] = []
            for r in bundle.runs:
                rec = r.evals.get(step)
                if rec is None:
                    row_cells.extend(["—", "—"])
                else:
                    row_cells.append(f"{rec.val_loss:.4f} ({rec.val_ppl:.2f})")
                    b1 = f"{rec.da_en_bleu:.1f}" if rec.da_en_bleu is not None else "—"
                    b2 = f"{rec.en_da_bleu:.1f}" if rec.en_da_bleu is not None else "—"
                    row_cells.append(f"{b1} / {b2}")
            if len(bundle.runs) >= 2:
                r0 = bundle.runs[0].evals.get(step)
                r1 = bundle.runs[1].evals.get(step)
                if r0 is not None and r1 is not None:
                    diff = r1.val_loss - r0.val_loss
                    marker = f"**{diff:+.4f}**" if diff < 0 else f"{diff:+.4f}"
                    row_cells.append(marker)
                else:
                    row_cells.append("—")
            lines.append(f"| `{step:,}` | " + " | ".join(row_cells) + " |")
        lines.append("")

    # 4. Per-Prompt Side-by-Side Evolution Across All Checkpoints
    lines.append("## 4. Per-Checkpoint Canary Translations (Greedy Eval Logs, `beams=1`)")
    lines.append("")
    for idx, p in enumerate(bundle.prompts, start=1):
        lines.append(f"### 4.{idx} {p.title}")
        lines.append(f"- **Direction**: `{p.direction}`")
        lines.append(f"- **Source**: `{p.src}`")
        if p.note:
            lines.append(f"- **Diagnostic Focus**: {p.note}")
        lines.append("")

        r_cols = [f"`{r.name}`" for r in bundle.runs]
        lines.append("| Step | " + " | ".join(r_cols) + " |")
        lines.append("| ---: | " + " | ".join(":---" for _ in r_cols) + " |")

        for step in bundle.all_steps:
            hyps = [r.evals[step].translations.get(p.key, "") if step in r.evals else "" for r in bundle.runs]
            if not any(hyps):
                continue
            formatted: list[str] = []
            for h in hyps:
                if not h:
                    formatted.append("*not logged*")
                else:
                    badges = " ".join(
                        f"`{b['text']}`" for b in detect_milestones(p.direction, p.src, h)
                    )
                    txt = _md_escape(h)
                    formatted.append(f"{txt} {badges}".strip())
            lines.append(f"| `{step:,}` | " + " | ".join(formatted) + " |")
        lines.append("")

    return "\n".join(lines)


def _bundle_to_json_dict(bundle: ComparisonBundle) -> dict[str, Any]:
    """Convert `ComparisonBundle` into a compact JSON-serializable payload for HTML UI."""
    prompts_json = [
        {
            "id": p.id,
            "key": p.key,
            "title": p.title,
            "direction": p.direction,
            "targetLang": p.target_lang,
            "src": p.src,
            "note": p.note,
        }
        for p in bundle.prompts
    ]
    runs_json = []
    for r in bundle.runs:
        evals_json: dict[str, Any] = {}
        for step, rec in r.evals.items():
            milestones_map = {
                pkey: detect_milestones(
                    pkey.split("::", 1)[0],
                    pkey.split("::", 1)[1],
                    hyp,
                )
                for pkey, hyp in rec.translations.items()
            }
            evals_json[str(step)] = {
                "step": rec.step,
                "epoch": rec.epoch,
                "valLoss": rec.val_loss,
                "valPpl": rec.val_ppl,
                "daEnBleu": rec.da_en_bleu,
                "daEnChrf": rec.da_en_chrf2pp,
                "enDaBleu": rec.en_da_bleu,
                "enDaChrf": rec.en_da_chrf2pp,
                "translations": rec.translations,
                "milestones": milestones_map,
            }

        saved_json = []
        for sc in r.saved_checkpoints:
            saved_milestones = {
                pkey: detect_milestones(
                    pkey.split("::", 1)[0],
                    pkey.split("::", 1)[1],
                    hyp,
                )
                for pkey, hyp in sc.translations.items()
            }
            saved_json.append(
                {
                    "label": sc.label,
                    "step": sc.step,
                    "beams": sc.beams,
                    "bestValLoss": sc.best_val_loss,
                    "translations": sc.translations,
                    "milestones": saved_milestones,
                }
            )

        runs_json.append(
            {
                "name": r.name,
                "runDir": str(r.run_dir),
                "optimizerDesc": r.optimizer_desc,
                "maxSteps": r.max_steps,
                "latestStep": r.latest_step,
                "stepsPerEpoch": r.steps_per_epoch,
                "latestEpoch": r.latest_epoch,
                "maxEpochs": r.max_epochs,
                "defaultVisible": r.default_visible,
                "meanTokPerSec": r.mean_tok_per_sec,
                "bestEvalStep": r.best_eval_step,
                "bestValLoss": r.best_val_loss,
                "bestDaEnBleu": r.best_da_en_bleu,
                "bestEnDaBleu": r.best_en_da_bleu,
                "evals": evals_json,
                "savedCheckpoints": saved_json,
            }
        )

    return {
        "generatedAt": bundle.generated_at,
        "prompts": prompts_json,
        "runs": runs_json,
        "allSteps": bundle.all_steps,
        "sharedSteps": bundle.shared_steps,
    }


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Polyglot — Canary & Checkpoint Comparison</title>
  <style>
    :root {
      --bg: #0b0f17;
      --surface: #121826;
      --surface-2: #1a2234;
      --border: #263147;
      --text: #e6edf7;
      --muted: #93a3bd;
      --accent: #38bdf8;
      --run-0: #f59e0b;
      --run-1: #38bdf8;
      --run-2: #34d399;
      --run-3: #c084fc;
      --run-4: #fb7185;
      --run-5: #facc15;
      --run-6: #22d3ee;
      --run-7: #f97316;
      --run-8: #a3e635;
      --run-9: #e879f9;
      --run-10: #60a5fa;
      --run-11: #f43f5e;
      --run-12: #2dd4bf;
      --run-13: #fbbf24;
      --run-14: #818cf8;
      --run-15: #fb923c;
      --good-bg: rgba(16, 185, 129, 0.16);
      --good-fg: #34d399;
      --warn-bg: rgba(245, 158, 11, 0.18);
      --warn-fg: #fbbf24;
      --info-bg: rgba(56, 189, 248, 0.16);
      --info-fg: #7dd3fc;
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
      --run-0: #d97706;
      --run-1: #0284c7;
      --run-2: #059669;
      --run-3: #7c3aed;
      --run-4: #e11d48;
      --run-5: #ca8a04;
      --run-6: #0891b2;
      --run-7: #ea580c;
      --run-8: #65a30d;
      --run-9: #c026d3;
      --run-10: #2563eb;
      --run-11: #be123c;
      --run-12: #0d9488;
      --run-13: #b45309;
      --run-14: #4f46e5;
      --run-15: #c2410c;
      --good-bg: rgba(5, 150, 105, 0.12);
      --good-fg: #047857;
      --warn-bg: rgba(217, 119, 6, 0.14);
      --warn-fg: #b45309;
      --info-bg: rgba(2, 132, 199, 0.12);
      --info-fg: #0369a1;
      --code-bg: #f1f5f9;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
      font-size: 14px;
      line-height: 1.5;
    }
    .wrap {
      max-width: 1440px;
      margin: 0 auto;
      padding: 20px 24px 48px;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      align-items: flex-start;
      justify-content: space-between;
      gap: 14px;
      padding-bottom: 16px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 20px;
    }
    h1 {
      font-size: 21px;
      font-weight: 700;
      margin: 0 0 4px 0;
      letter-spacing: -0.01em;
    }
    h2 {
      font-size: 15px;
      font-weight: 650;
      margin: 0 0 12px 0;
    }
    .sub {
      color: var(--muted);
      font-size: 12.5px;
    }
    code, .mono {
      font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
    }
    .cmd-pill {
      display: inline-block;
      background: var(--code-bg);
      border: 1px solid var(--border);
      padding: 2px 8px;
      border-radius: 6px;
      color: var(--accent);
    }
    button {
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 6px 11px;
      font-size: 12.5px;
      cursor: pointer;
      transition: background 0.12s, border-color 0.12s;
    }
    button:hover { background: var(--surface-2); }
    button.active {
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
      font-weight: 600;
    }
    .cards-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(310px, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 11px;
      padding: 15px 17px;
    }
    .run-dot {
      display: inline-block;
      width: 10px;
      height: 10px;
      border-radius: 999px;
      margin-right: 7px;
    }
    .progress-track {
      height: 6px;
      background: var(--surface-2);
      border-radius: 999px;
      overflow: hidden;
      margin: 10px 0;
    }
    .progress-bar { height: 100%; border-radius: 999px; }
    .stat-row {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 8px;
      margin-top: 8px;
      font-size: 12.5px;
    }
    .stat-box {
      background: var(--surface-2);
      border-radius: 7px;
      padding: 7px 9px;
    }
    .stat-label { color: var(--muted); font-size: 11px; display: block; }
    .stat-val { font-weight: 650; font-variant-numeric: tabular-nums; }
    .charts-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(430px, 1fr));
      gap: 14px;
      margin-bottom: 22px;
    }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 11px;
      padding: 11px 14px;
      margin-bottom: 14px;
    }
    .btn-group {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      align-items: center;
    }
    input[type="search"] {
      background: var(--code-bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 6px 10px;
      font-size: 12.5px;
      min-width: 210px;
    }
    .tabs {
      display: flex;
      gap: 6px;
      overflow-x: auto;
      padding-bottom: 6px;
      margin-bottom: 14px;
    }
    .tabs button { white-space: nowrap; }
    .prompt-block {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 11px;
      margin-bottom: 18px;
      overflow: hidden;
    }
    .prompt-head {
      padding: 12px 16px;
      background: var(--surface-2);
      border-bottom: 1px solid var(--border);
    }
    .prompt-title {
      font-weight: 650;
      font-size: 14.5px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    .dir-tag {
      font-size: 11px;
      font-weight: 600;
      padding: 1px 7px;
      border-radius: 5px;
      background: var(--info-bg);
      color: var(--info-fg);
    }
    .prompt-src {
      margin-top: 4px;
      font-weight: 500;
      color: var(--text);
    }
    .prompt-note {
      margin-top: 2px;
      font-size: 12px;
      color: var(--muted);
    }
    .table-scroll { width: 100%; max-height: 74vh; overflow: auto; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13.5px;
    }
    th, td {
      padding: 9px 13px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
      text-align: left;
    }
    th {
      font-size: 12px;
      font-weight: 600;
      color: var(--muted);
      background: var(--surface-2);
      position: sticky;
      top: 0;
      z-index: 3;
      box-shadow: 0 1px 0 var(--border);
    }
    thead th:first-child {
      left: 0;
      z-index: 4;
    }
    tr:last-child td { border-bottom: none; }
    tr:hover td { background: rgba(56, 189, 248, 0.04); }
    .step-cell {
      width: 96px;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
      color: var(--muted);
      position: sticky;
      left: 0;
      z-index: 2;
      background: var(--surface);
    }
    .missing { color: var(--muted); font-style: italic; font-size: 12.5px; }
    .badge {
      display: inline-block;
      font-size: 11px;
      font-weight: 600;
      padding: 1px 6px;
      border-radius: 999px;
      margin-left: 5px;
      vertical-align: middle;
      white-space: nowrap;
    }
    .badge-good { background: var(--good-bg); color: var(--good-fg); }
    .badge-warn { background: var(--warn-bg); color: var(--warn-fg); }
    .badge-info { background: var(--info-bg); color: var(--info-fg); }
    .step-meta {
      display: block;
      font-size: 11px;
      color: var(--muted);
      margin-top: 2px;
    }
    .slider-bar {
      display: flex;
      align-items: center;
      gap: 12px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 11px;
      padding: 12px 16px;
      margin-bottom: 16px;
    }
    .slider-bar input[type="range"] { flex: 1; accent-color: var(--accent); }
    .pt-hit { transition: fill-opacity 0.1s; cursor: crosshair; }
    .pt-hit:hover { fill-opacity: 1 !important; stroke: var(--bg); stroke-width: 1.5px; }
    .run-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      border-radius: 999px;
      padding: 5px 11px;
      font-size: 12.5px;
      font-weight: 550;
      border: 1.5px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
      cursor: pointer;
      transition: opacity 0.12s, border-color 0.12s, background 0.12s;
    }
    .run-pill.off {
      opacity: 0.48;
      background: transparent;
      border-style: dashed;
      color: var(--muted);
    }
    .run-pill:hover { opacity: 1; }
    .card-hide-btn {
      padding: 2px 7px;
      font-size: 11px;
      border-radius: 5px;
      color: var(--muted);
    }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Polyglot — Side-by-Side Canary &amp; Checkpoint Report</h1>
        <div class="sub">
          Generated <span class="mono" id="gen-time"></span> &middot;
          Refresh anytime with <code class="cmd-pill">uv run polyglot report</code>
        </div>
      </div>
      <div class="btn-group">
        <button id="theme-btn" type="button">Toggle Light / Dark</button>
      </div>
    </header>

    <div class="toolbar" id="run-toggle-bar" style="margin-bottom: 14px; padding: 9px 14px;">
      <div class="btn-group" id="run-pills" style="flex: 1;"></div>
      <div class="btn-group">
        <button type="button" id="runs-default-btn" title="Show default_60m, augmented_60m, and new runs">Default Runs</button>
        <button type="button" id="runs-all-btn" title="Show all runs">All Runs</button>
      </div>
    </div>

    <section class="cards-grid" id="run-cards"></section>

    <div class="toolbar" style="margin-bottom: 12px; padding: 9px 14px;">
      <div class="sub">
        <strong style="color:var(--text);">Validation Trajectories</strong>
        &middot; open rings mark epoch milestones (<code>1ep</code>, <code>5ep</code>, <code>10ep</code>, <code>20ep</code>); hover any point for exact step &amp; epoch
      </div>
      <div class="btn-group" id="xaxis-group">
        <span class="sub" style="margin-right:4px;">X-Axis:</span>
        <button type="button" data-xaxis="step" class="active">Steps (+ Epoch tags)</button>
        <button type="button" data-xaxis="epoch">Epochs (Linear)</button>
        <button type="button" data-xaxis="log_epoch">Epochs (Log₁₀)</button>
      </div>
    </div>

    <section class="charts-grid">
      <div class="card">
        <h2 id="loss-chart-title">Validation NLL Loss vs. Step (lower is better)</h2>
        <div id="loss-chart"></div>
      </div>
      <div class="card">
        <h2 id="bleu-chart-title">Validation SacreBLEU vs. Step (solid: da→en, dashed: en→da)</h2>
        <div id="bleu-chart"></div>
      </div>
    </section>

    <section id="saved-section" style="margin-bottom: 22px;"></section>

    <section>
      <div class="toolbar">
        <div class="btn-group">
          <span class="sub" style="margin-right:4px;">View:</span>
          <button type="button" id="view-timeline" class="active">By Prompt (Timeline)</button>
          <button type="button" id="view-snapshot">By Checkpoint Step</button>
        </div>
        <div class="btn-group" id="step-filter-group">
          <span class="sub" style="margin-right:4px;">Steps:</span>
          <button type="button" data-stepfilter="all" class="active">All Logged</button>
          <button type="button" data-stepfilter="shared">Shared Steps Only</button>
          <button type="button" data-stepfilter="5k">Every 5,000</button>
        </div>
        <div>
          <input type="search" id="search-box" placeholder="Filter translations (e.g. hen, cream, station)..." />
        </div>
      </div>

      <div class="tabs" id="prompt-tabs"></div>
      <div id="snapshot-controls" style="display:none;"></div>
      <div id="main-content"></div>
    </section>
  </div>

  <script>
    const DATA = __REPORT_JSON_PAYLOAD__;
    const RUN_COLORS = [
      "var(--run-0)", "var(--run-1)", "var(--run-2)", "var(--run-3)",
      "var(--run-4)", "var(--run-5)", "var(--run-6)", "var(--run-7)",
      "var(--run-8)", "var(--run-9)", "var(--run-10)", "var(--run-11)",
      "var(--run-12)", "var(--run-13)", "var(--run-14)", "var(--run-15)"
    ];
    DATA.runs.forEach((r, idx) => { r._idx = idx; });

    function defaultVisibleNames() {
      const pref = DATA.runs.filter(r => r.defaultVisible !== false).map(r => r.name);
      return pref.length ? pref : DATA.runs.map(r => r.name);
    }

    const STORAGE_KEY = "polyglot_report_ui_state_v1";

    const state = {
      view: "timeline",
      xAxis: "step",
      stepFilter: "all",
      promptId: "all",
      search: "",
      visibleRuns: new Set(defaultVisibleNames()),
      snapshotStep: "latest",
      snapshotIdx: Math.max(0, (DATA.sharedSteps.length || DATA.allSteps.length) - 1),
    };

    function loadPersistedState() {
      try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (!raw) return;
        const saved = JSON.parse(raw);
        if (!saved || typeof saved !== "object") return;

        if (saved.view === "timeline" || saved.view === "snapshot") {
          state.view = saved.view;
        }
        if (saved.xAxis === "step" || saved.xAxis === "epoch" || saved.xAxis === "log_epoch") {
          state.xAxis = saved.xAxis;
        }
        if (saved.stepFilter === "all" || saved.stepFilter === "shared" || saved.stepFilter === "5k") {
          state.stepFilter = saved.stepFilter;
        }
        if (typeof saved.promptId === "string") {
          const validPrompt = saved.promptId === "all" || DATA.prompts.some(p => p.id === saved.promptId);
          if (validPrompt) state.promptId = saved.promptId;
        }
        if (typeof saved.search === "string") {
          state.search = saved.search;
        }
        if (saved.snapshotStep === "latest" || typeof saved.snapshotStep === "number") {
          state.snapshotStep = saved.snapshotStep;
        }
        if (saved.runVisibility && typeof saved.runVisibility === "object") {
          const restored = new Set();
          DATA.runs.forEach(r => {
            if (typeof saved.runVisibility[r.name] === "boolean") {
              if (saved.runVisibility[r.name]) restored.add(r.name);
            } else if (r.defaultVisible !== false) {
              // Newly appeared runs (e.g. overnight sweep arms) default to visible automatically
              restored.add(r.name);
            }
          });
          if (restored.size > 0) {
            state.visibleRuns = restored;
          }
        }
      } catch (_err) {
        // Ignore malformed or unavailable localStorage
      }
    }

    function savePersistedState() {
      try {
        const runVisibility = {};
        DATA.runs.forEach(r => {
          runVisibility[r.name] = state.visibleRuns.has(r.name);
        });
        const payload = {
          view: state.view,
          xAxis: state.xAxis,
          stepFilter: state.stepFilter,
          promptId: state.promptId,
          search: state.search,
          snapshotStep: state.snapshotStep,
          runVisibility,
        };
        localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
      } catch (_err) {
        // Ignore quota / private-browsing storage errors
      }
    }

    function runColor(r) {
      return RUN_COLORS[(r._idx || 0) % RUN_COLORS.length];
    }

    function visibleRuns() {
      return DATA.runs.filter(r => state.visibleRuns.has(r.name));
    }

    function toggleRun(name) {
      if (state.visibleRuns.has(name)) {
        if (state.visibleRuns.size <= 1) return; // Keep at least 1 run visible
        state.visibleRuns.delete(name);
      } else {
        state.visibleRuns.add(name);
      }
      savePersistedState();
      renderAll();
    }

    function renderRunToggles() {
      const pillsEl = document.getElementById("run-pills");
      pillsEl.innerHTML = `<span class="sub" style="margin-right:4px;font-weight:600;">Runs:</span>` +
        DATA.runs.map(r => {
          const on = state.visibleRuns.has(r.name);
          const col = runColor(r);
          const epTag = r.latestEpoch != null ? ` <span class="mono" style="font-size:11px;opacity:0.8;">(${fmtEpoch(r.latestEpoch)}ep)</span>` : "";
          const dotStyle = on
            ? `background:${col};border:1.5px solid ${col};`
            : `background:transparent;border:1.5px solid ${col};`;
          const pillBorder = on ? `border-color:${col};` : "";
          return `<button type="button" class="run-pill ${on ? 'on' : 'off'}" data-rname="${esc(r.name)}" style="${pillBorder}" title="Click to toggle ${esc(r.name)}">` +
            `<span class="run-dot" style="margin-right:0;${dotStyle}"></span>` +
            `<span>${esc(r.name)}</span>${epTag}</button>`;
        }).join("");
      pillsEl.querySelectorAll("button[data-rname]").forEach(btn => {
        btn.addEventListener("click", () => toggleRun(btn.dataset.rname));
      });

      const defNames = defaultVisibleNames();
      const isDefault = state.visibleRuns.size === defNames.length && defNames.every(n => state.visibleRuns.has(n));
      const isAll = state.visibleRuns.size === DATA.runs.length;
      document.getElementById("runs-default-btn").classList.toggle("active", isDefault && !isAll);
      document.getElementById("runs-all-btn").classList.toggle("active", isAll);
    }

    function fmtEpoch(ep) {
      if (ep == null || Number.isNaN(ep)) return "—";
      return ep < 2 ? ep.toFixed(2) : ep.toFixed(1);
    }

    function esc(str) {
      return String(str ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function renderBadges(list) {
      if (!list || !list.length) return "";
      return list.map(b => {
        const cls = b.kind === "good" ? "badge-good" : (b.kind === "warn" ? "badge-warn" : "badge-info");
        return `<span class="badge ${cls}">${esc(b.text)}</span>`;
      }).join("");
    }

    function renderRunCards() {
      const el = document.getElementById("run-cards");
      const activeRuns = visibleRuns();
      el.innerHTML = activeRuns.map(r => {
        const color = runColor(r);
        const pct = Math.min(100, (100 * r.latestStep / Math.max(1, r.maxSteps))).toFixed(1);
        const bestEv = r.bestEvalStep != null ? r.evals[String(r.bestEvalStep)] : null;
        const bestEpStr = bestEv && bestEv.epoch != null ? `, ep ${fmtEpoch(bestEv.epoch)}` : "";
        const bestLoss = r.bestValLoss != null ? `${r.bestValLoss.toFixed(4)} (s=${r.bestEvalStep.toLocaleString()}${bestEpStr})` : "—";
        const bleuStr = (r.bestDaEnBleu != null || r.bestEnDaBleu != null)
          ? `${r.bestDaEnBleu != null ? r.bestDaEnBleu.toFixed(1) : "—"} / ${r.bestEnDaBleu != null ? r.bestEnDaBleu.toFixed(1) : "—"}`
          : "—";
        const tps = r.meanTokPerSec > 0 ? `${Math.round(r.meanTokPerSec).toLocaleString()} tok/s` : "—";
        let epLine = "";
        if (r.latestEpoch != null) {
          const maxEpPart = (r.maxEpochs != null && Math.abs(r.maxEpochs - r.latestEpoch) >= 0.02)
            ? ` / ${fmtEpoch(r.maxEpochs)} ep`
            : " ep";
          const spePart = r.stepsPerEpoch ? ` (${Math.round(r.stepsPerEpoch).toLocaleString()} steps/ep)` : "";
          epLine = `<div class="mono sub" style="margin-top:2px;color:var(--accent);">Epoch ${fmtEpoch(r.latestEpoch)}${maxEpPart}${spePart}</div>`;
        }
        const hideBtn = activeRuns.length > 1
          ? `<button type="button" class="card-hide-btn" data-hide-run="${esc(r.name)}" title="Hide ${esc(r.name)}">Hide</button>`
          : "";
        return `
          <div class="card">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
              <div style="font-weight:700;font-size:15.5px;">
                <span class="run-dot" style="background:${color}"></span>${esc(r.name)}
              </div>
              <div style="display:flex;align-items:center;gap:7px;">
                <span class="mono sub">${r.latestStep.toLocaleString()} / ${r.maxSteps.toLocaleString()} (${pct}%)</span>
                ${hideBtn}
              </div>
            </div>
            <div class="mono sub" style="margin-top:4px;">${esc(r.optimizerDesc)}</div>
            ${epLine}
            <div class="progress-track">
              <div class="progress-bar" style="width:${pct}%;background:${color};"></div>
            </div>
            <div class="stat-row">
              <div class="stat-box">
                <span class="stat-label">Best Val NLL</span>
                <span class="stat-val">${esc(bestLoss)}</span>
              </div>
              <div class="stat-box">
                <span class="stat-label">Peak BLEU (da→en / en→da)</span>
                <span class="stat-val">${esc(bleuStr)}</span>
              </div>
              <div class="stat-box">
                <span class="stat-label">Avg Throughput</span>
                <span class="stat-val">${esc(tps)}</span>
              </div>
            </div>
          </div>`;
      }).join("");
      el.querySelectorAll("button[data-hide-run]").forEach(btn => {
        btn.addEventListener("click", () => toggleRun(btn.dataset.hideRun));
      });
    }

    function renderLineChart(containerId, seriesList, yLabelFmt, opts = {}) {
      const container = document.getElementById(containerId);
      const ptsAll = seriesList.flatMap(s => s.points);
      if (!ptsAll.length) {
        container.innerHTML = `<div class="sub">No evaluation points logged yet.</div>`;
        return;
      }
      const mode = state.xAxis || "step";
      const showEndEpoch = Boolean(opts.showEndEpoch);
      const W = 620, H = 232, padL = 46, padR = showEndEpoch ? 58 : 20, padT = 14, padB = 34;
      let minX = Math.min(...ptsAll.map(p => p.x));
      let maxX = Math.max(...ptsAll.map(p => p.x));
      if (maxX <= minX) maxX = minX + (mode === "step" ? 1000 : 0.5);
      let minY = Math.min(...ptsAll.map(p => p.y));
      let maxY = Math.max(...ptsAll.map(p => p.y));
      const spanY = Math.max(0.05, maxY - minY);
      minY -= spanY * 0.08;
      maxY += spanY * 0.08;

      const sx = x => padL + ((x - minX) / (maxX - minX)) * (W - padL - padR);
      const sy = y => padT + (1 - (y - minY) / (maxY - minY)) * (H - padT - padB);

      let grid = "";
      for (let i = 0; i <= 4; i++) {
        const yv = minY + (i / 4) * (maxY - minY);
        const py = sy(yv).toFixed(1);
        grid += `<line x1="${padL}" y1="${py}" x2="${W - padR}" y2="${py}" stroke="var(--border)" stroke-dasharray="3,3" stroke-width="1"/>`;
        grid += `<text x="${padL - 6}" y="${Number(py) + 4}" text-anchor="end" fill="var(--muted)" font-size="11">${yLabelFmt(yv)}</text>`;
      }

      if (mode === "log_epoch") {
        const candidates = [0.02, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 40];
        candidates.forEach(epTick => {
          const lx = Math.log10(epTick);
          if (lx < minX - 0.02 || lx > maxX + 0.02) return;
          const px = sx(Math.min(maxX, Math.max(minX, lx))).toFixed(1);
          const isOne = epTick === 1;
          grid += `<line x1="${px}" y1="${padT}" x2="${px}" y2="${H - padB}" stroke="${isOne ? 'var(--accent)' : 'var(--border)'}" stroke-dasharray="${isOne ? '4,3' : '2,4'}" stroke-opacity="${isOne ? '0.65' : '0.45'}" stroke-width="${isOne ? '1.3' : '1'}"/>`;
          const lbl = epTick < 1 ? `${epTick}ep` : `${epTick}ep`;
          grid += `<text x="${px}" y="${H - 10}" text-anchor="middle" fill="${isOne ? 'var(--accent)' : 'var(--muted)'}" font-weight="${isOne ? '700' : '400'}" font-size="10.5">${lbl}</text>`;
        });
      } else {
        const xTicks = 5;
        for (let i = 0; i <= xTicks; i++) {
          const xv = minX + (i / xTicks) * (maxX - minX);
          const px = sx(xv).toFixed(1);
          const lbl = mode === "epoch"
            ? `${xv < 2 ? xv.toFixed(1) : Math.round(xv)}ep`
            : `${Math.round(xv / 1000)}k`;
          grid += `<text x="${px}" y="${H - 10}" text-anchor="middle" fill="var(--muted)" font-size="11">${lbl}</text>`;
        }
        if (mode === "epoch" && minX < 1.0 && maxX > 1.2) {
          const px1 = sx(1.0).toFixed(1);
          grid += `<line x1="${px1}" y1="${padT}" x2="${px1}" y2="${H - padB}" stroke="var(--accent)" stroke-dasharray="4,3" stroke-opacity="0.55" stroke-width="1.2"/>`;
          grid += `<text x="${Number(px1) + 3}" y="${padT + 10}" text-anchor="start" fill="var(--accent)" font-size="10" font-weight="600">1ep</text>`;
        }
      }

      const milestoneTargets = [1, 5, 10, 15, 20];
      const endLabels = [];

      const paths = seriesList.map(s => {
        if (!s.points.length) return "";
        const d = s.points.map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
        const dash = s.dashed ? `stroke-dasharray="5,4"` : "";

        // Open rings at integer epoch crossings (1ep, 5ep, 10ep, 15ep, 20ep) in Step view
        let rings = "";
        if (!s.dashed && mode === "step") {
          milestoneTargets.forEach(m => {
            for (let k = 1; k < s.points.length; k++) {
              const p0 = s.points[k - 1], p1 = s.points[k];
              if (p0.epoch != null && p1.epoch != null && p0.epoch < m && p1.epoch >= m) {
                const t = (m - p0.epoch) / Math.max(1e-6, p1.epoch - p0.epoch);
                const mx = sx(p0.x + t * (p1.x - p0.x)).toFixed(1);
                const my = sy(p0.y + t * (p1.y - p0.y)).toFixed(1);
                rings += `<circle cx="${mx}" cy="${my}" r="3.1" fill="var(--surface)" stroke="${s.color}" stroke-width="1.8"><title>${esc(s.label)}: reached epoch ${m} (~step ${Math.round(p0.step + t * (p1.step - p0.step)).toLocaleString()})</title></circle>`;
                break;
              }
            }
          });
        }

        const hits = s.points.map(p => {
          const epTxt = p.epoch != null ? `, ep ${fmtEpoch(p.epoch)}` : "";
          return `<circle class="pt-hit" cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3.8" fill="${s.color}" fill-opacity="${s.points.length <= 16 ? '0.85' : '0'}"><title>${esc(s.label)} @ step ${p.step.toLocaleString()}${epTxt}: ${yLabelFmt(p.y)}</title></circle>`;
        }).join("");

        if (showEndEpoch && !s.dashed) {
          const last = s.points[s.points.length - 1];
          if (last && last.epoch != null) {
            endLabels.push({
              x: sx(last.x),
              y: sy(last.y),
              color: s.color,
              text: `ep ${fmtEpoch(last.epoch)}`,
            });
          }
        }

        return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.1" ${dash}/>` + rings + hits;
      }).join("");

      // De-collide end-of-curve epoch tags vertically
      endLabels.sort((a, b) => a.y - b.y);
      const minGap = 11.5;
      for (let i = 1; i < endLabels.length; i++) {
        if (endLabels[i].y - endLabels[i - 1].y < minGap) {
          endLabels[i].y = endLabels[i - 1].y + minGap;
        }
      }
      const endTagsSvg = endLabels.map(lbl => {
        const clampedY = Math.min(H - padB + 2, Math.max(padT + 6, lbl.y));
        return `<circle cx="${lbl.x.toFixed(1)}" cy="${sy !== null ? lbl.y.toFixed(1) : clampedY}" r="0" fill="none"/>` +
          `<text x="${(lbl.x + 5).toFixed(1)}" y="${(clampedY + 3.5).toFixed(1)}" fill="${lbl.color}" font-size="10.2" font-weight="700" font-family="ui-monospace,monospace">${esc(lbl.text)}</text>`;
      }).join("");

      const legend = seriesList.map(s => `
        <span style="display:inline-flex;align-items:center;gap:5px;margin-right:12px;font-size:11.5px;color:var(--muted);">
          <span style="display:inline-block;width:14px;height:2.5px;background:${s.color};${s.dashed ? "border-top:2px dashed " + s.color + ";background:transparent;" : ""}"></span>
          ${esc(s.legendLabel || s.label)}
        </span>`).join("");

      container.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
          ${grid}
          ${paths}
          ${endTagsSvg}
        </svg>
        <div style="margin-top:6px;">${legend}</div>`;
    }

    function pointX(ev) {
      if (state.xAxis === "epoch") return ev.epoch != null ? ev.epoch : 0;
      if (state.xAxis === "log_epoch") return Math.log10(Math.max(0.015, ev.epoch != null ? ev.epoch : 0.015));
      return ev.step;
    }

    function renderCharts() {
      const axisTitle = state.xAxis === "epoch"
        ? "Dataset Epoch"
        : (state.xAxis === "log_epoch" ? "Dataset Epoch (log₁₀)" : "Step");
      document.getElementById("loss-chart-title").textContent =
        `Validation NLL Loss vs. ${axisTitle} (lower is better)`;
      document.getElementById("bleu-chart-title").textContent =
        `Validation SacreBLEU vs. ${axisTitle} (solid: da→en, dashed: en→da)`;

      const activeRuns = visibleRuns();
      const lossSeries = activeRuns.map(r => {
        const epSuffix = r.latestEpoch != null ? ` (${fmtEpoch(r.latestEpoch)} ep)` : "";
        const evs = Object.values(r.evals).sort((a, b) => a.step - b.step);
        return {
          label: r.name,
          legendLabel: `${r.name}${epSuffix}`,
          color: runColor(r),
          dashed: false,
          points: evs
            .filter(e => state.xAxis === "step" || e.epoch != null)
            .map(e => ({ x: pointX(e), y: e.valLoss, step: e.step, epoch: e.epoch })),
        };
      });
      renderLineChart("loss-chart", lossSeries, v => v.toFixed(2), { showEndEpoch: true });

      const bleuSeries = [];
      activeRuns.forEach(r => {
        const col = runColor(r);
        const epSuffix = r.latestEpoch != null ? ` [${fmtEpoch(r.latestEpoch)}ep]` : "";
        const evs = Object.values(r.evals)
          .sort((a, b) => a.step - b.step)
          .filter(e => state.xAxis === "step" || e.epoch != null);
        bleuSeries.push({
          label: `${r.name} (da→en)`,
          legendLabel: `${r.name} da→en${epSuffix}`,
          color: col,
          dashed: false,
          points: evs.filter(e => e.daEnBleu != null).map(e => ({ x: pointX(e), y: e.daEnBleu, step: e.step, epoch: e.epoch })),
        });
        bleuSeries.push({
          label: `${r.name} (en→da)`,
          legendLabel: `${r.name} en→da`,
          color: col,
          dashed: true,
          points: evs.filter(e => e.enDaBleu != null).map(e => ({ x: pointX(e), y: e.enDaBleu, step: e.step, epoch: e.epoch })),
        });
      });
      renderLineChart("bleu-chart", bleuSeries, v => v.toFixed(1), { showEndEpoch: false });
    }

    function renderSavedCheckpoints() {
      const cols = [];
      visibleRuns().forEach(r => {
        (r.savedCheckpoints || []).forEach(sc => {
          cols.push({ runName: r.name, color: runColor(r), sc });
        });
      });
      const sec = document.getElementById("saved-section");
      if (!cols.length) {
        sec.style.display = "none";
        return;
      }
      sec.style.display = "block";
      const ths = cols.map(c => `
        <th>
          <span class="run-dot" style="background:${c.color}"></span>
          ${esc(c.runName)}/${esc(c.sc.label)}
          <span class="mono">(s=${c.sc.step.toLocaleString()}, beams=${c.sc.beams})</span>
        </th>`).join("");

      const rows = DATA.prompts.map(p => {
        const tds = cols.map(c => {
          const hyp = c.sc.translations[p.key] || "";
          const ms = (c.sc.milestones && c.sc.milestones[p.key]) || [];
          return `<td>${hyp ? esc(hyp) : '<span class="missing">—</span>'}${renderBadges(ms)}</td>`;
        }).join("");
        return `
          <tr>
            <td style="width:240px;">
              <div style="font-weight:600;">${esc(p.title)}</div>
              <div class="sub" style="margin-top:2px;">${esc(p.src)}</div>
            </td>
            ${tds}
          </tr>`;
      }).join("");

      sec.innerHTML = `
        <div class="prompt-block">
          <div class="prompt-head">
            <div class="prompt-title">Saved Checkpoints Head-to-Head (Beam Search Evaluation)</div>
            <div class="prompt-note">Direct beam-search decoding across all ${DATA.prompts.length} canary prompts on each run's saved <code>.pt</code> checkpoint(s).</div>
          </div>
          <div class="table-scroll">
            <table>
              <thead><tr><th>Canary Prompt</th>${ths}</tr></thead>
              <tbody>${rows}</tbody>
            </table>
          </div>
        </div>`;
    }

    function renderPromptTabs() {
      const el = document.getElementById("prompt-tabs");
      if (state.view !== "timeline") {
        el.style.display = "none";
        return;
      }
      el.style.display = "flex";
      const items = [{ id: "all", title: `All Prompts (${DATA.prompts.length})` }, ...DATA.prompts];
      el.innerHTML = items.map(p => `
        <button type="button" data-pid="${esc(p.id)}" class="${state.promptId === p.id ? 'active' : ''}">
          ${esc(p.title)}
        </button>`).join("");
      el.querySelectorAll("button").forEach(btn => {
        btn.addEventListener("click", () => {
          state.promptId = btn.dataset.pid;
          savePersistedState();
          renderPromptTabs();
          renderMain();
        });
      });
    }

    function filteredSteps() {
      const activeRuns = visibleRuns();
      const stepSets = activeRuns
        .map(r => Object.keys(r.evals).map(Number))
        .filter(arr => arr.length > 0);
      const unionSet = new Set(stepSets.flat());
      const allActiveSteps = Array.from(unionSet).sort((a, b) => a - b);
      let sharedActiveSteps = allActiveSteps;
      if (stepSets.length >= 2) {
        sharedActiveSteps = stepSets[0]
          .filter(s => stepSets.every(arr => arr.includes(s)))
          .sort((a, b) => a - b);
      }

      let steps = allActiveSteps;
      if (state.stepFilter === "shared" && sharedActiveSteps.length) {
        steps = sharedActiveSteps;
      } else if (state.stepFilter === "5k") {
        steps = allActiveSteps.filter(s => s % 5000 === 0 || s === 1000);
      }
      return steps;
    }

    function matchesSearch(text) {
      if (!state.search) return true;
      return String(text || "").toLowerCase().includes(state.search);
    }

    function renderTimelineView() {
      const activeRuns = visibleRuns();
      const steps = filteredSteps();
      const prompts = state.promptId === "all"
        ? DATA.prompts
        : DATA.prompts.filter(p => p.id === state.promptId);

      const blocks = prompts.map(p => {
        const ths = activeRuns.map(r => `
          <th><span class="run-dot" style="background:${runColor(r)}"></span>${esc(r.name)}</th>`).join("");

        const rows = [];
        steps.forEach(step => {
          const cells = activeRuns.map(r => {
            const ev = r.evals[String(step)];
            const hyp = ev && ev.translations ? ev.translations[p.key] : "";
            const ms = ev && ev.milestones ? ev.milestones[p.key] : [];
            return { ev, hyp: hyp || "", ms: ms || [] };
          });
          if (!cells.some(c => c.hyp)) return;
          if (state.search && !matchesSearch(p.src) && !cells.some(c => matchesSearch(c.hyp))) return;

          const tds = cells.map(c => {
            if (!c.hyp) return `<td class="missing">not logged at step ${step.toLocaleString()}</td>`;
            const epBit = c.ev && c.ev.epoch != null ? `ep=${fmtEpoch(c.ev.epoch)} &middot; ` : "";
            const meta = c.ev
              ? `<span class="step-meta mono">${epBit}val_nll=${c.ev.valLoss.toFixed(4)} &middot; BLEU=${p.direction === 'da->en' ? (c.ev.daEnBleu ?? '—') : (c.ev.enDaBleu ?? '—')}</span>`
              : "";
            return `<td><div>${esc(c.hyp)}${renderBadges(c.ms)}</div>${meta}</td>`;
          }).join("");

          rows.push(`<tr><td class="step-cell mono">s=${step.toLocaleString()}</td>${tds}</tr>`);
        });

        if (!rows.length) return "";
        return `
          <div class="prompt-block">
            <div class="prompt-head">
              <div class="prompt-title">
                <span>${esc(p.title)}</span>
                <span class="dir-tag mono">${esc(p.direction)}</span>
              </div>
              <div class="prompt-src">SRC: ${esc(p.src)}</div>
              ${p.note ? `<div class="prompt-note">${esc(p.note)}</div>` : ""}
            </div>
            <div class="table-scroll">
              <table>
                <thead><tr><th>Step</th>${ths}</tr></thead>
                <tbody>${rows.join("")}</tbody>
              </table>
            </div>
          </div>`;
      }).filter(Boolean);

      document.getElementById("main-content").innerHTML =
        blocks.length ? blocks.join("") : `<div class="card sub">No canary rows match the current filter.</div>`;
    }

    function renderSnapshotView() {
      const activeRuns = visibleRuns();
      const steps = filteredSteps();
      const ctrl = document.getElementById("snapshot-controls");
      if (!steps.length) {
        ctrl.style.display = "none";
        document.getElementById("main-content").innerHTML = `<div class="card sub">No checkpoints available.</div>`;
        return;
      }
      if (state.snapshotStep === "latest") {
        state.snapshotIdx = steps.length - 1;
      } else if (typeof state.snapshotStep === "number") {
        let bestIdx = steps.length - 1;
        let bestDist = Infinity;
        steps.forEach((s, idx) => {
          const dist = Math.abs(s - state.snapshotStep);
          if (dist < bestDist) {
            bestDist = dist;
            bestIdx = idx;
          }
        });
        state.snapshotIdx = bestIdx;
      } else if (state.snapshotIdx >= steps.length) {
        state.snapshotIdx = steps.length - 1;
      }
      const activeStep = steps[state.snapshotIdx];
      ctrl.style.display = "block";
      ctrl.innerHTML = `
        <div class="slider-bar">
          <span class="mono" style="font-weight:700;min-width:120px;">Step ${activeStep.toLocaleString()}</span>
          <input type="range" id="step-slider" min="0" max="${steps.length - 1}" value="${state.snapshotIdx}" />
          <span class="sub mono">${steps[0].toLocaleString()} .. ${steps[steps.length - 1].toLocaleString()} (${steps.length} evals)</span>
        </div>`;
      document.getElementById("step-slider").addEventListener("input", e => {
        state.snapshotIdx = Number(e.target.value);
        state.snapshotStep = (state.snapshotIdx >= steps.length - 1) ? "latest" : steps[state.snapshotIdx];
        savePersistedState();
        renderSnapshotView();
      });

      const ths = activeRuns.map(r => {
        const ev = r.evals[String(activeStep)];
        const epPart = ev && ev.epoch != null ? `ep=${fmtEpoch(ev.epoch)}, ` : "";
        const sub = ev ? ` <span class="mono">(${epPart}NLL=${ev.valLoss.toFixed(4)}, PPL=${ev.valPpl.toFixed(2)})</span>` : " (not at this step)";
        return `<th><span class="run-dot" style="background:${runColor(r)}"></span>${esc(r.name)}${sub}</th>`;
      }).join("");

      const rows = DATA.prompts.filter(p => {
        if (!state.search) return true;
        return matchesSearch(p.src) || activeRuns.some(r => {
          const ev = r.evals[String(activeStep)];
          return ev && matchesSearch(ev.translations[p.key]);
        });
      }).map(p => {
        const tds = activeRuns.map(r => {
          const ev = r.evals[String(activeStep)];
          const hyp = ev && ev.translations ? ev.translations[p.key] : "";
          const ms = ev && ev.milestones ? ev.milestones[p.key] : [];
          if (!hyp) return `<td class="missing">not logged</td>`;
          return `<td>${esc(hyp)}${renderBadges(ms)}</td>`;
        }).join("");
        return `
          <tr>
            <td style="width:270px;">
              <div style="font-weight:600;">${esc(p.title)} <span class="dir-tag mono">${esc(p.direction)}</span></div>
              <div class="sub" style="margin-top:3px;">${esc(p.src)}</div>
            </td>
            ${tds}
          </tr>`;
      }).join("");

      document.getElementById("main-content").innerHTML = `
        <div class="prompt-block">
          <div class="prompt-head">
            <div class="prompt-title">Checkpoint Snapshot @ Step ${activeStep.toLocaleString()} (Greedy Eval, beams=1)</div>
          </div>
          <div class="table-scroll">
            <table>
              <thead><tr><th>Canary Prompt</th>${ths}</tr></thead>
              <tbody>${rows}</tbody>
            </table>
          </div>
        </div>`;
    }

    function renderMain() {
      document.getElementById("snapshot-controls").style.display = state.view === "snapshot" ? "block" : "none";
      if (state.view === "timeline") {
        renderTimelineView();
      } else {
        renderSnapshotView();
      }
    }

    function renderAll() {
      renderRunToggles();
      renderRunCards();
      renderCharts();
      renderSavedCheckpoints();
      renderPromptTabs();
      renderMain();
    }

    function syncControlButtonsFromState() {
      document.getElementById("view-timeline").classList.toggle("active", state.view === "timeline");
      document.getElementById("view-snapshot").classList.toggle("active", state.view === "snapshot");
      document.querySelectorAll("#xaxis-group button").forEach(b => {
        b.classList.toggle("active", b.dataset.xaxis === state.xAxis);
      });
      document.querySelectorAll("#step-filter-group button").forEach(b => {
        b.classList.toggle("active", b.dataset.stepfilter === state.stepFilter);
      });
      const sb = document.getElementById("search-box");
      if (sb.value !== state.search) {
        sb.value = state.search;
      }
    }

    function init() {
      document.getElementById("gen-time").textContent = DATA.generatedAt;
      if (localStorage.getItem("polyglot_report_theme") === "light") {
        document.documentElement.classList.add("light");
      }
      loadPersistedState();
      syncControlButtonsFromState();

      document.getElementById("theme-btn").addEventListener("click", () => {
        document.documentElement.classList.toggle("light");
        localStorage.setItem(
          "polyglot_report_theme",
          document.documentElement.classList.contains("light") ? "light" : "dark"
        );
      });

      document.getElementById("runs-default-btn").addEventListener("click", () => {
        state.visibleRuns = new Set(defaultVisibleNames());
        state.snapshotStep = "latest";
        savePersistedState();
        renderAll();
      });
      document.getElementById("runs-all-btn").addEventListener("click", () => {
        state.visibleRuns = new Set(DATA.runs.map(r => r.name));
        state.snapshotStep = "latest";
        savePersistedState();
        renderAll();
      });

      document.getElementById("view-timeline").addEventListener("click", () => {
        state.view = "timeline";
        savePersistedState();
        syncControlButtonsFromState();
        renderPromptTabs();
        renderMain();
      });
      document.getElementById("view-snapshot").addEventListener("click", () => {
        state.view = "snapshot";
        savePersistedState();
        syncControlButtonsFromState();
        renderPromptTabs();
        renderMain();
      });

      document.querySelectorAll("#xaxis-group button").forEach(btn => {
        btn.addEventListener("click", () => {
          state.xAxis = btn.dataset.xaxis;
          savePersistedState();
          syncControlButtonsFromState();
          renderCharts();
        });
      });

      document.querySelectorAll("#step-filter-group button").forEach(btn => {
        btn.addEventListener("click", () => {
          state.stepFilter = btn.dataset.stepfilter;
          state.snapshotStep = "latest";
          savePersistedState();
          syncControlButtonsFromState();
          renderMain();
        });
      });

      document.getElementById("search-box").addEventListener("input", e => {
        state.search = e.target.value.trim().toLowerCase();
        savePersistedState();
        renderMain();
      });

      renderAll();
    }

    init();
  </script>
</body>
</html>
"""


def render_html_report(bundle: ComparisonBundle) -> str:
    """Render a self-contained, zero-dependency interactive HTML comparison report."""
    payload = _bundle_to_json_dict(bundle)
    # Escape `</` so `</script>` inside any translated text can never break the inline script tag
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    title_escaped = html.escape("Polyglot — Canary & Checkpoint Comparison")
    return _HTML_TEMPLATE.replace(
        "<title>Polyglot — Canary & Checkpoint Comparison</title>",
        f"<title>{title_escaped}</title>",
    ).replace("__REPORT_JSON_PAYLOAD__", safe_json)


def write_comparison_reports(
    run_dirs: list[Path],
    *,
    html_out: Path | None = Path("reports/canary_comparison.html"),
    markdown_out: Path | None = Path("reports/canary_comparison.md"),
    eval_saved: bool = True,
    beams: int = 4,
    device: str = "cpu",
    archive_dir: Path | None = DEFAULT_ARCHIVE_DIR,
) -> ComparisonBundle:
    """Build the comparison bundle and write Markdown and/or HTML reports to disk."""
    bundle = build_comparison_bundle(
        run_dirs,
        eval_saved=eval_saved,
        beams=beams,
        device=device,
        archive_dir=archive_dir,
    )
    if markdown_out is not None:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(render_markdown_report(bundle), encoding="utf-8")
    if html_out is not None:
        html_out.parent.mkdir(parents=True, exist_ok=True)
        html_out.write_text(render_html_report(bundle), encoding="utf-8")
    return bundle
