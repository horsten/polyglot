#!/usr/bin/env python3
"""Offline Qualitative & Compositional Tiebreaker Suite Evaluator for Polyglot (`da <-> en`).

Evaluates one or more trained `.pt` checkpoints on the curated 8-category tiebreaker suite
(`configs/tiebreaker_probes.yaml`) — designed for head-to-head offline disambiguation when
candidate checkpoints are tied on validation NLL, SacreBLEU, or the 32-probe online canary set.

Hardware Safety Default:
    Defaults strictly to `--device cpu` (and masks `CUDA_VISIBLE_DEVICES=""` before importing
    PyTorch whenever `--device cpu` is active) so offline tiebreaking never allocates VRAM or
    disturbs active GPU training runs on RTX 5090 / RTX 4090.

Usage:
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/tiebreak.py \\
        checkpoints/flagship_neocortex_350k/best.pt \\
        checkpoints/flagship_evergreen_gold_v3/best.pt \\
        --device cpu --beams 4 --only-divergent \\
        --markdown reports/tiebreaker_comparison.md
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _preparse_cpu_guard(argv: list[str]) -> bool:
    """Detect whether `--device` defaults to or explicitly selects `cpu` before importing torch."""
    dev = "cpu"
    for i, tok in enumerate(argv):
        if tok == "--device" and i + 1 < len(argv):
            dev = argv[i + 1].strip().lower()
        elif tok.startswith("--device="):
            dev = tok.split("=", 1)[1].strip().lower()
    if dev == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return True
    return False


_IS_CPU_ONLY = _preparse_cpu_guard(sys.argv[1:])

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from rich.console import Console  # noqa: E402
from rich.markup import escape as rich_escape  # noqa: E402
from rich.panel import Panel  # noqa: E402
from rich.table import Table  # noqa: E402

from polyglot.chat import resolve_checkpoint_arg  # noqa: E402
from polyglot.checkpoint import load_checkpoint  # noqa: E402
from polyglot.config import InferenceConfig  # noqa: E402
from polyglot.hardware import configure_cuda_performance, resolve_device  # noqa: E402
from polyglot.inference import Translator  # noqa: E402

DEFAULT_PROBES_PATH = REPO_ROOT / "configs" / "tiebreaker_probes.yaml"

CAPABILITY_AXES: tuple[str, ...] = (
    "semantic",
    "syntactic",
    "pragmatic",
    "lexical",
    "morphology",
)

CATEGORY_TITLES: dict[str, str] = {
    "homograph_polysemy": "1. Homographs & Polysemy",
    "colloquial_pragmatics": "2. Colloquial & Pragmatics",
    "idioms_phrasal": "3. Idioms & Phrasal",
    "winograd_coreference": "4. Winograd & Coreference",
    "syntax_scope_negation": "5. Syntax, Scope & Negation",
    "temporal_numeric_logic": "6. Temporal & Numeric Logic",
    "cultural_regional": "7. Cultural & Regional",
    "register_morphology": "8. Register & Morphology",
}


@dataclass(frozen=True)
class CompiledRule:
    """Single compiled regex grading rule (`good`, `info`, or `warn`)."""

    kind: str  # "good" | "info" | "warn"
    label: str
    pattern: re.Pattern[str]
    skip_if_good: bool = False


@dataclass(frozen=True)
class TiebreakerProbe:
    """Single diagnostic probe loaded from `configs/tiebreaker_probes.yaml`."""

    id: str
    direction: str  # "da->en" | "en->da"
    category: str
    title: str
    src: str
    reference: str
    trap_note: str
    coverage_tier: str  # "COMMON" | "ATTESTED" | "RARE" | "ABSENT"
    coverage_detail: str = ""
    axes: dict[str, int] = field(default_factory=dict)
    rules: tuple[CompiledRule, ...] = ()

    @property
    def target_lang(self) -> str:
        return "en" if self.direction == "da->en" else "da"


@dataclass
class ProbeGrade:
    """Evaluated translation and matched diagnostic badges for one `(checkpoint, probe)` pair."""

    hyp: str
    credit: float  # 1.0 (good), 0.5 (info), or 0.0 (warn / unmatched)
    badges: list[tuple[str, str]]  # [(kind, label), ...]

    @property
    def has_good(self) -> bool:
        return self.credit >= 1.0

    @property
    def has_warn(self) -> bool:
        return any(k == "warn" for k, _ in self.badges)

    @property
    def status_symbol(self) -> str:
        if self.has_warn:
            return "⚠"
        if self.credit >= 1.0:
            return "✓"
        if self.credit >= 0.5:
            return "~"
        return "·"


@dataclass
class CheckpointEval:
    """Complete tiebreaker evaluation results for a single checkpoint."""

    label: str
    short_label: str
    path: Path
    step: int
    best_val_loss: float
    elapsed_sec: float
    tokens_per_sec: float
    grades: dict[str, ProbeGrade] = field(default_factory=dict)


def load_tiebreaker_probes(yaml_path: Path) -> list[TiebreakerProbe]:
    """Parse and compile all tiebreaker probes from `yaml_path`."""
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Tiebreaker YAML not found: {yaml_path}")
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("probes"), list):
        raise ValueError(f"Expected top-level 'probes' list in {yaml_path}")

    probes: list[TiebreakerProbe] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw["probes"]):
        if not isinstance(item, dict):
            raise ValueError(f"Probe #{idx} in {yaml_path} is not a mapping.")
        pid = str(item["id"]).strip()
        if pid in seen_ids:
            raise ValueError(f"Duplicate probe id {pid!r} in {yaml_path}")
        seen_ids.add(pid)

        direction = str(item["direction"]).strip()
        if direction not in ("da->en", "en->da"):
            raise ValueError(f"Invalid direction {direction!r} on probe {pid!r}")

        compiled_rules: list[CompiledRule] = []
        for r_spec in item.get("rules", []):
            if isinstance(r_spec, (list, tuple)) and len(r_spec) >= 3:
                kind = str(r_spec[0]).strip().lower()
                label = str(r_spec[1]).strip()
                pat_str = str(r_spec[2])
                skip_if_good = bool(r_spec[3]) if len(r_spec) >= 4 else (kind == "info")
            elif isinstance(r_spec, dict):
                kind = str(r_spec["kind"]).strip().lower()
                label = str(r_spec["label"]).strip()
                pat_str = str(r_spec["regex"])
                skip_if_good = bool(r_spec.get("skip_if_good", kind == "info"))
            else:
                raise ValueError(f"Malformed rule {r_spec!r} on probe {pid!r}")

            if kind not in ("good", "info", "warn"):
                raise ValueError(f"Unsupported rule kind {kind!r} on probe {pid!r}")
            compiled_rules.append(
                CompiledRule(
                    kind=kind,
                    label=label,
                    pattern=re.compile(pat_str, flags=re.IGNORECASE | re.UNICODE),
                    skip_if_good=skip_if_good,
                )
            )

        axes_raw = item.get("axes") or {}
        axes = {ax: int(axes_raw.get(ax, 1)) for ax in CAPABILITY_AXES}

        probes.append(
            TiebreakerProbe(
                id=pid,
                direction=direction,
                category=str(item["category"]).strip(),
                title=str(item["title"]).strip(),
                src=str(item["src"]).strip(),
                reference=str(item.get("reference", "")).strip(),
                trap_note=str(item.get("trap_note", "")).strip(),
                coverage_tier=str(item.get("coverage_tier", "COMMON")).strip().upper(),
                coverage_detail=str(item.get("coverage_detail", "")).strip(),
                axes=axes,
                rules=tuple(compiled_rules),
            )
        )
    return probes


def grade_hypothesis(probe: TiebreakerProbe, hyp: str) -> ProbeGrade:
    """Grade `hyp` against `probe.rules` (`1.0` good, `0.5` info, `0.0` warn/unmatched)."""
    cleaned = hyp.strip()
    if not cleaned:
        return ProbeGrade(hyp="", credit=0.0, badges=[("warn", "⚠ empty output")])

    badges: list[tuple[str, str]] = []
    has_good = False
    for rule in probe.rules:
        if rule.skip_if_good and has_good:
            continue
        if rule.pattern.search(cleaned):
            badges.append((rule.kind, rule.label))
            if rule.kind == "good":
                has_good = True

    if len(cleaned) > max(180, int(len(probe.src) * 2.3)):
        badges.append(("warn", "⚠ repetition loop"))

    if any(k == "warn" for k, _ in badges):
        credit = 0.0
    elif any(k == "good" for k, _ in badges):
        credit = 1.0
    elif any(k == "info" for k, _ in badges):
        credit = 0.5
    else:
        credit = 0.0

    return ProbeGrade(hyp=cleaned, credit=credit, badges=badges)


def _derive_short_labels(paths: list[Path]) -> list[str]:
    """Build compact, unique column headers from checkpoint paths."""
    raw_names: list[str] = []
    for p in paths:
        parent = p.parent.name
        if parent and parent != "checkpoints":
            if p.name == "best.pt":
                raw_names.append(parent)
            else:
                raw_names.append(f"{parent}/{p.stem}")
        else:
            raw_names.append(p.stem)

    # Disambiguate any duplicates
    counts: dict[str, int] = {}
    out: list[str] = []
    for name in raw_names:
        counts[name] = counts.get(name, 0) + 1
        out.append(name if counts[name] == 1 else f"{name}#{counts[name]}")
    return out


def _normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def is_probe_divergent(probe: TiebreakerProbe, evals: list[CheckpointEval]) -> tuple[bool, bool]:
    """Return `(any_divergent, grade_divergent)` across `evals`."""
    if len(evals) <= 1:
        g = evals[0].grades[probe.id]
        return True, (g.has_warn or not g.has_good)

    credits = {ev.grades[probe.id].credit for ev in evals}
    badge_sets = {tuple(ev.grades[probe.id].badges) for ev in evals}
    norm_hyps = {_normalize_text(ev.grades[probe.id].hyp) for ev in evals}
    grade_div = len(credits) > 1 or len(badge_sets) > 1
    any_div = grade_div or len(norm_hyps) > 1
    return any_div, grade_div


def compute_summary_metrics(
    probes: list[TiebreakerProbe],
    ev: CheckpointEval,
) -> dict[str, Any]:
    """Compute overall, directional, category, corpus-tier, and 5-axis scores for `ev`."""
    n = max(1, len(probes))
    total_credit = sum(ev.grades[p.id].credit for p in probes)
    wins = sum(1 for p in probes if ev.grades[p.id].credit >= 1.0)
    partials = sum(1 for p in probes if ev.grades[p.id].credit == 0.5)
    traps = sum(1 for p in probes if ev.grades[p.id].has_warn)

    da_en = [p for p in probes if p.direction == "da->en"]
    en_da = [p for p in probes if p.direction == "en->da"]
    da_en_pct = 100.0 * sum(ev.grades[p.id].credit for p in da_en) / max(1, len(da_en))
    en_da_pct = 100.0 * sum(ev.grades[p.id].credit for p in en_da) / max(1, len(en_da))

    by_cat: dict[str, dict[str, float]] = {}
    for cat in CATEGORY_TITLES:
        c_probes = [p for p in probes if p.category == cat]
        if c_probes:
            c_cred = sum(ev.grades[p.id].credit for p in c_probes)
            c_traps = sum(1 for p in c_probes if ev.grades[p.id].has_warn)
            by_cat[cat] = {
                "score_pct": 100.0 * c_cred / len(c_probes),
                "earned": c_cred,
                "count": float(len(c_probes)),
                "traps": float(c_traps),
            }

    reasoning_probes = [p for p in probes if p.coverage_tier in ("COMMON", "ATTESTED")]
    oov_probes = [p for p in probes if p.coverage_tier in ("RARE", "ABSENT")]
    reasoning_pct = (
        100.0 * sum(ev.grades[p.id].credit for p in reasoning_probes) / len(reasoning_probes)
        if reasoning_probes
        else 0.0
    )
    oov_pct = (
        100.0 * sum(ev.grades[p.id].credit for p in oov_probes) / len(oov_probes)
        if oov_probes
        else 0.0
    )

    axis_pct: dict[str, float] = {}
    for ax in CAPABILITY_AXES:
        earned = sum(float(p.axes.get(ax, 1)) * ev.grades[p.id].credit for p in probes)
        possible = sum(float(p.axes.get(ax, 1)) for p in probes)
        axis_pct[ax] = 100.0 * earned / max(1.0, possible)

    return {
        "overall_pct": 100.0 * total_credit / n,
        "earned": total_credit,
        "total": len(probes),
        "wins": wins,
        "partials": partials,
        "traps": traps,
        "da_en_pct": da_en_pct,
        "en_da_pct": en_da_pct,
        "reasoning_pct": reasoning_pct,
        "reasoning_count": len(reasoning_probes),
        "oov_pct": oov_pct,
        "oov_count": len(oov_probes),
        "by_category": by_cat,
        "axes": axis_pct,
    }


def _exact_two_sided_mcnemar_p(wins_b: int, wins_a: int) -> float:
    """Exact two-sided binomial McNemar/sign-test p-value on discordant probe pairs `(wins_b, wins_a)`."""
    m = wins_b + wins_a
    if m <= 0:
        return 1.0
    k = min(wins_b, wins_a)
    tail = sum(math.comb(m, i) * (0.5**m) for i in range(k + 1))
    return min(1.0, 2.0 * tail)


def compute_pairwise_significance(
    probes: list[TiebreakerProbe],
    ev_base: CheckpointEval,
    ev_cand: CheckpointEval,
    *,
    n_bootstrap: int = 5000,
    seed: int = 12345,
) -> dict[str, dict[str, Any]]:
    """Compute exact McNemar/sign-test p-values & paired bootstrap 95% CIs (`cand - base`).

    Evaluates both:
      - `"all"`: All evaluated probes (`n = 56` by default)
      - `"reasoning"`: `COMMON`/`ATTESTED` pure reasoning probes (`n = 37` by default)
    """
    rng = np.random.default_rng(seed)
    subsets = {
        "all": probes,
        "reasoning": [p for p in probes if p.coverage_tier in ("COMMON", "ATTESTED")],
    }
    results: dict[str, dict[str, Any]] = {}
    for key, sub in subsets.items():
        if not sub:
            continue
        a_cred = np.array([ev_base.grades[p.id].credit for p in sub], dtype=np.float64)
        b_cred = np.array([ev_cand.grades[p.id].credit for p in sub], dtype=np.float64)
        diffs_pct = 100.0 * (b_cred - a_cred)
        delta_pct = float(diffs_pct.mean())

        # Strict binary pass (`credit >= 1.0`) discordant pairs (exact McNemar)
        a_pass = a_cred >= 1.0
        b_pass = b_cred >= 1.0
        bin_b_only = int(np.sum(b_pass & (~a_pass)))
        bin_a_only = int(np.sum(a_pass & (~b_pass)))
        p_mcnemar_bin = _exact_two_sided_mcnemar_p(bin_b_only, bin_a_only)

        # Graded directional wins (`b > a` vs. `a > b`) exact sign test
        grad_b_wins = int(np.sum(b_cred > a_cred))
        grad_a_wins = int(np.sum(a_cred > b_cred))
        p_sign_graded = _exact_two_sided_mcnemar_p(grad_b_wins, grad_a_wins)

        # Paired bootstrap 95% CI & two-sided bootstrap p-value on `delta_pct`
        n_items = len(sub)
        idx = rng.integers(0, n_items, size=(n_bootstrap, n_items))
        boot_means = diffs_pct[idx].mean(axis=1)
        ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
        p_boot = float(
            min(
                1.0,
                2.0 * min(np.mean(boot_means <= 0.0), np.mean(boot_means >= 0.0)),
            )
        )

        results[key] = {
            "n_probes": n_items,
            "delta_pct": round(delta_pct, 2),
            "ci95_low": round(float(ci_low), 2),
            "ci95_high": round(float(ci_high), 2),
            "binary_wins_cand": bin_b_only,
            "binary_wins_base": bin_a_only,
            "p_mcnemar_binary": round(p_mcnemar_bin, 4),
            "graded_wins_cand": grad_b_wins,
            "graded_wins_base": grad_a_wins,
            "p_sign_graded": round(p_sign_graded, 4),
            "p_bootstrap": round(p_boot, 4),
        }
    return results


def _format_rich_badges(grade: ProbeGrade) -> str:
    if not grade.badges:
        return "[dim]· no rule hit[/dim]"
    parts: list[str] = []
    for kind, label in grade.badges:
        esc = rich_escape(label)
        if kind == "good":
            parts.append(f"[bold green]{esc}[/bold green]")
        elif kind == "warn":
            parts.append(f"[bold red]{esc}[/bold red]")
        else:
            parts.append(f"[cyan]{esc}[/cyan]")
    return " ".join(parts)


def print_rich_report(
    console: Console,
    probes: list[TiebreakerProbe],
    evals: list[CheckpointEval],
    *,
    beams: int,
    device_str: str,
    only_divergent: bool,
    show_all_probes: bool,
) -> None:
    """Render Rich executive leaderboard, per-category breakdown, and divergent probes."""
    summaries = {ev.short_label: compute_summary_metrics(probes, ev) for ev in evals}
    best_pct = max(s["overall_pct"] for s in summaries.values()) if summaries else 0.0

    # 1. Executive Tiebreaker Leaderboard
    lead = Table(
        title=(
            f"Polyglot Deep Tiebreaker Leaderboard ({len(probes)} probes | "
            f"beams={beams} | device={device_str})"
        ),
        border_style="cyan",
    )
    lead.add_column("Checkpoint", style="bold")
    lead.add_column("Step", justify="right")
    lead.add_column("Val NLL", justify="right")
    lead.add_column("Tiebreak %", justify="right")
    lead.add_column("da→en", justify="right")
    lead.add_column("en→da", justify="right")
    lead.add_column("✓ / ~ / ⚠", justify="center")
    lead.add_column("Reasoning (COMMON/ATT)", justify="right")
    if any(s["oov_count"] > 0 for s in summaries.values()):
        lead.add_column("Subword/Rare", justify="right")

    ranked_evals = sorted(
        evals,
        key=lambda e: (
            summaries[e.short_label]["overall_pct"],
            -summaries[e.short_label]["traps"],
            summaries[e.short_label]["wins"],
        ),
        reverse=True,
    )

    for ev in ranked_evals:
        s = summaries[ev.short_label]
        is_top = abs(s["overall_pct"] - best_pct) < 1e-6
        pct_str = f"{s['overall_pct']:.1f}% ({s['earned']:.1f}/{s['total']})"
        if is_top and len(evals) > 1:
            pct_str = f"[bold green]{pct_str} ★[/bold green]"
        nll_str = f"{ev.best_val_loss:.4f}" if ev.best_val_loss < 100 else "—"
        row = [
            rich_escape(ev.short_label),
            f"{ev.step:,}",
            nll_str,
            pct_str,
            f"{s['da_en_pct']:.1f}%",
            f"{s['en_da_pct']:.1f}%",
            f"[green]{s['wins']}✓[/green] / [cyan]{s['partials']}~[/cyan] / [red]{s['traps']}⚠[/red]",
            f"{s['reasoning_pct']:.1f}% ({s['reasoning_count']})",
        ]
        if any(sm["oov_count"] > 0 for sm in summaries.values()):
            row.append(f"{s['oov_pct']:.1f}% ({s['oov_count']})")
        lead.add_row(*row)
    console.print(lead)

    # 2. Per-Category Scoreboard
    cat_table = Table(title="Per-Category Tiebreaker Scoreboard (% Credit / ⚠ Traps)", border_style="blue")
    cat_table.add_column("Category", style="bold")
    cat_table.add_column("Probes", justify="right")
    for ev in evals:
        cat_table.add_column(rich_escape(ev.short_label), justify="right")

    for cat_key, cat_title in CATEGORY_TITLES.items():
        c_probes = [p for p in probes if p.category == cat_key]
        if not c_probes:
            continue
        cat_scores = [summaries[ev.short_label]["by_category"][cat_key]["score_pct"] for ev in evals]
        max_c = max(cat_scores) if cat_scores else 0.0
        row = [cat_title, str(len(c_probes))]
        for ev in evals:
            cs = summaries[ev.short_label]["by_category"][cat_key]
            cell = f"{cs['score_pct']:.0f}% ({int(cs['traps'])}⚠)"
            if len(evals) > 1 and abs(cs["score_pct"] - max_c) < 1e-6 and max_c > 0:
                cell = f"[bold green]{cell}[/bold green]"
            row.append(cell)
        cat_table.add_row(*row)
    console.print(cat_table)

    # 2b. Pairwise Statistical Significance vs. Anchor Checkpoint (`evals[0]`)
    if len(evals) >= 2:
        anchor = evals[0]
        sig_table = Table(
            title=(
                f"Pairwise Significance vs. Anchor ({rich_escape(anchor.short_label)}) — "
                "Exact Two-Sided McNemar & 5,000-Sample Paired Bootstrap"
            ),
            border_style="green",
        )
        sig_table.add_column("Candidate", style="bold")
        sig_table.add_column("Subset", justify="left")
        sig_table.add_column("Δ% (95% CI)", justify="right")
        sig_table.add_column("Binary + / −", justify="center")
        sig_table.add_column("Exact McNemar p", justify="right")
        sig_table.add_column("Graded + / − (Sign p)", justify="right")

        for cand in evals[1:]:
            psig = compute_pairwise_significance(probes, anchor, cand)
            for sub_key, sub_lbl in (("all", "All Probes"), ("reasoning", "Reasoning (COMMON/ATT)")):
                if sub_key not in psig:
                    continue
                st = psig[sub_key]
                pm = st["p_mcnemar_binary"]
                ps = st["p_sign_graded"]
                pm_str = f"[bold green]{pm:.4f}*[/bold green]" if pm < 0.05 else f"{pm:.4f}"
                ps_str = f"[bold green]{ps:.4f}*[/bold green]" if ps < 0.05 else f"{ps:.4f}"
                sig_table.add_row(
                    rich_escape(cand.short_label),
                    f"{sub_lbl} (n={st['n_probes']})",
                    f"{st['delta_pct']:+.1f}% [{st['ci95_low']:+.1f}, {st['ci95_high']:+.1f}]",
                    f"+{st['binary_wins_cand']} / -{st['binary_wins_base']}",
                    pm_str,
                    f"+{st['graded_wins_cand']} / -{st['graded_wins_base']} ({ps_str})",
                )
        console.print(sig_table)

    # 3. Divergent Probes Detail
    selected_rows: list[tuple[TiebreakerProbe, bool]] = []
    n_any_div = 0
    n_grade_div = 0
    for p in probes:
        any_div, grade_div = is_probe_divergent(p, evals)
        if any_div:
            n_any_div += 1
        if grade_div:
            n_grade_div += 1
        if show_all_probes:
            selected_rows.append((p, grade_div))
        elif only_divergent:
            if any_div:
                selected_rows.append((p, grade_div))
        else:
            if grade_div:
                selected_rows.append((p, grade_div))

    mode_desc = (
        f"all {len(selected_rows)} probes"
        if show_all_probes
        else (
            f"{len(selected_rows)} divergent probes ({n_grade_div} grade-divergent, {n_any_div} text-divergent)"
            if only_divergent
            else f"{len(selected_rows)} grade-divergent probes (pass --only-divergent for all {n_any_div} text-divergent or --all-probes)"
        )
    )
    console.print(
        f"\n[bold magenta]Tiebreaker Probe Comparisons[/bold magenta] [dim]— showing {mode_desc}[/dim]"
    )

    for p, grade_div in selected_rows:
        tag_style = "bold yellow" if grade_div else "dim"
        header = (
            f"[{tag_style}]{p.id}[/{tag_style}] · [cyan]{p.direction}[/cyan] · "
            f"[bold]{rich_escape(p.title)}[/bold] · [dim]tier={p.coverage_tier}[/dim]"
        )
        lines = [
            f"[dim]SRC:[/dim] {rich_escape(p.src)}",
            f"[dim]REF:[/dim] [italic]{rich_escape(p.reference)}[/italic]",
        ]
        if p.trap_note:
            lines.append(f"[dim]TRAP:[/dim] {rich_escape(p.trap_note)}")
        for ev in evals:
            g = ev.grades[p.id]
            sym_color = "green" if g.has_good and not g.has_warn else ("red" if g.has_warn else ("cyan" if g.credit == 0.5 else "dim"))
            lines.append(
                f"  [{sym_color}]{g.status_symbol}[/{sym_color}] [bold]{rich_escape(ev.short_label):22s}[/bold]: "
                f"{rich_escape(g.hyp)}  {_format_rich_badges(g)}"
            )
        console.print(Panel("\n".join(lines), title=header, border_style="yellow" if grade_div else "bright_black"))


def write_markdown_report(
    out_path: Path,
    probes: list[TiebreakerProbe],
    evals: list[CheckpointEval],
    *,
    beams: int,
    device_str: str,
    only_divergent: bool,
) -> None:
    """Write a complete GitHub-Flavored Markdown tiebreaker comparison report."""
    summaries = {ev.short_label: compute_summary_metrics(probes, ev) for ev in evals}
    ranked_evals = sorted(
        evals,
        key=lambda e: (
            summaries[e.short_label]["overall_pct"],
            -summaries[e.short_label]["traps"],
            summaries[e.short_label]["wins"],
        ),
        reverse=True,
    )

    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    md: list[str] = [
        "# Polyglot Qualitative & Compositional Tiebreaker Report",
        "",
        f"- **Generated**: `{ts}`",
        f"- **Probes Evaluated**: `{len(probes)}` (`{sum(1 for p in probes if p.direction == 'da->en')} da->en` + `{sum(1 for p in probes if p.direction == 'en->da')} en->da`)",
        f"- **Decoding**: Beam Search (`beams={beams}`, `device={device_str}`)",
        "",
        "## 1. Executive Tiebreaker Leaderboard",
        "",
        "| Rank | Checkpoint | Step | Best Val NLL | Tiebreak Score | `da->en` | `en->da` | Wins (`✓`) | Partial (`~`) | Traps (`⚠`) | Reasoning (`COMMON`/`ATTESTED`) |",
        "| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for rank, ev in enumerate(ranked_evals, start=1):
        s = summaries[ev.short_label]
        nll = f"`{ev.best_val_loss:.4f}`" if ev.best_val_loss < 100 else "—"
        md.append(
            f"| {rank} | **`{ev.short_label}`** | `{ev.step:,}` | {nll} | "
            f"**`{s['overall_pct']:.1f}%`** (`{s['earned']:.1f}/{s['total']}`) | "
            f"`{s['da_en_pct']:.1f}%` | `{s['en_da_pct']:.1f}%` | "
            f"`{s['wins']}` | `{s['partials']}` | `{s['traps']}` | "
            f"`{s['reasoning_pct']:.1f}%` (`n={s['reasoning_count']}`) |"
        )

    md.extend([
        "",
        "## 2. Per-Category Scoreboard",
        "",
        "| Category | Probes | " + " | ".join(f"`{ev.short_label}`" for ev in evals) + " |",
        "| :--- | ---: | " + " | ".join("---:" for _ in evals) + " |",
    ])
    for cat_key, cat_title in CATEGORY_TITLES.items():
        c_probes = [p for p in probes if p.category == cat_key]
        if not c_probes:
            continue
        cells = []
        for ev in evals:
            cs = summaries[ev.short_label]["by_category"][cat_key]
            cells.append(f"`{cs['score_pct']:.0f}%` (`{int(cs['traps'])}⚠`)")
        md.append(f"| **{cat_title}** | `{len(c_probes)}` | " + " | ".join(cells) + " |")

    if len(evals) >= 2:
        anchor = evals[0]
        md.extend([
            "",
            f"## 2b. Pairwise Statistical Significance (vs. Anchor `{anchor.short_label}`)",
            "",
            "| Candidate | Subset | Δ% (Paired Bootstrap 95% CI) | Binary `+ / -` | Exact McNemar `p` | Graded `+ / -` | Exact Sign `p` |",
            "| :--- | :--- | ---: | :---: | ---: | :---: | ---: |",
        ])
        for cand in evals[1:]:
            psig = compute_pairwise_significance(probes, anchor, cand)
            for sub_key, sub_lbl in (("all", "All Probes"), ("reasoning", "Reasoning (`COMMON`/`ATTESTED`)")):
                if sub_key not in psig:
                    continue
                st = psig[sub_key]
                md.append(
                    f"| **`{cand.short_label}`** | {sub_lbl} (`n={st['n_probes']}`) | "
                    f"`{st['delta_pct']:+.1f}%` (`[{st['ci95_low']:+.1f}%, {st['ci95_high']:+.1f}%]`) | "
                    f"`+{st['binary_wins_cand']} / -{st['binary_wins_base']}` | `{st['p_mcnemar_binary']:.4f}` | "
                    f"`+{st['graded_wins_cand']} / -{st['graded_wins_base']}` | `{st['p_sign_graded']:.4f}` |"
                )

    md.extend([
        "",
        "## 3. 5-Axis Capability Profile",
        "",
        "| Checkpoint | Semantic | Syntactic | Pragmatic | Lexical | Morphology |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for ev in ranked_evals:
        ax = summaries[ev.short_label]["axes"]
        md.append(
            f"| **`{ev.short_label}`** | `{ax['semantic']:.1f}%` | `{ax['syntactic']:.1f}%` | "
            f"`{ax['pragmatic']:.1f}%` | `{ax['lexical']:.1f}%` | `{ax['morphology']:.1f}%` |"
        )

    md.extend(["", "## 4. Probe-by-Probe Comparison", ""])
    for p in probes:
        any_div, grade_div = is_probe_divergent(p, evals)
        if only_divergent and not any_div:
            continue
        div_tag = "⚡ **GRADE-DIVERGENT**" if grade_div else ("↔ *Text-divergent*" if any_div else "≡ *Consensus*")
        md.append(f"### `{p.id}` — {p.title} (`{p.direction}` · `{p.category}` · `{p.coverage_tier}` · {div_tag})")
        md.append(f"- **Source**: {p.src}")
        md.append(f"- **Reference**: *{p.reference}*")
        if p.trap_note:
            md.append(f"- **Mechanism & Trap**: {p.trap_note}")
        if p.coverage_detail:
            md.append(f"- **Corpus Attestation**: `{p.coverage_detail}`")
        md.append("")
        md.append("| Checkpoint | Grade | Output | Matched Rules |")
        md.append("| :--- | :---: | :--- | :--- |")
        for ev in evals:
            g = ev.grades[p.id]
            safe_hyp = g.hyp.replace("|", "\\|")
            rules_str = ", ".join(f"`{lbl}`" for _, lbl in g.badges) if g.badges else "*none*"
            rules_str = rules_str.replace("|", "\\|")
            md.append(f"| `{ev.short_label}` | **{g.status_symbol}** (`{g.credit:.1f}`) | {safe_hyp} | {rules_str} |")
        md.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(md) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Polyglot checkpoints on the offline Qualitative & Compositional Tiebreaker Suite."
    )
    parser.add_argument(
        "checkpoints",
        nargs="+",
        help="One or more .pt checkpoint paths or run names under checkpoints/.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Inference device (defaults safely to 'cpu'; pass '4090' only when RTX 4090 is idle).",
    )
    parser.add_argument(
        "--beams",
        "-b",
        type=int,
        default=4,
        help="Beam width for decoding (1 = greedy, default: 4).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for batched beam search decoding (default: 32).",
    )
    parser.add_argument(
        "--probes",
        "-p",
        type=Path,
        default=DEFAULT_PROBES_PATH,
        help=f"Path to tiebreaker YAML suite (default: {DEFAULT_PROBES_PATH}).",
    )
    parser.add_argument(
        "--category",
        "-c",
        action="append",
        default=[],
        help="Filter by category (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--direction",
        "-d",
        choices=("all", "da->en", "en->da"),
        default="all",
        help="Filter by translation direction (default: all).",
    )
    parser.add_argument(
        "--tier",
        choices=("ALL", "COMMON", "ATTESTED", "RARE", "ABSENT"),
        default="ALL",
        help="Filter by corpus attestation tier (default: ALL).",
    )
    parser.add_argument(
        "--only-divergent",
        action="store_true",
        help="Show all probes where checkpoints diverge (and filter --markdown to divergent probes).",
    )
    parser.add_argument(
        "--all-probes",
        action="store_true",
        help="Print every evaluated probe in terminal output, even consensus ones.",
    )
    parser.add_argument(
        "--markdown",
        "--md",
        type=Path,
        default=None,
        help="Optional output path for full GitHub-Flavored Markdown tiebreaker report.",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Optional output path for machine-readable JSON tiebreaker bundle.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=8,
        help="Max PyTorch CPU intra-op threads when running on CPU (default: 8).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    console = Console()

    probes = load_tiebreaker_probes(args.probes)

    if args.category:
        wanted_cats = {
            tok.strip()
            for raw in args.category
            for tok in raw.split(",")
            if tok.strip()
        }
        unknown = wanted_cats - set(CATEGORY_TITLES)
        if unknown:
            console.print(
                f"[bold red]Unknown category filter(s):[/bold red] {sorted(unknown)}\n"
                f"Valid categories: {list(CATEGORY_TITLES)}"
            )
            return 2
        probes = [p for p in probes if p.category in wanted_cats]

    if args.direction != "all":
        probes = [p for p in probes if p.direction == args.direction]

    if args.tier != "ALL":
        probes = [p for p in probes if p.coverage_tier == args.tier]

    if not probes:
        console.print("[bold red]No probes matched the requested filters.[/bold red]")
        return 1

    ckpt_paths: list[Path] = []
    seen: set[Path] = set()
    for raw_ckpt in args.checkpoints:
        try:
            resolved = resolve_checkpoint_arg(raw_ckpt, checkpoint_root=REPO_ROOT / "checkpoints")
        except FileNotFoundError as exc:
            console.print(f"[bold red]{exc}[/bold red]")
            return 1
        key = resolved.resolve()
        if key not in seen:
            seen.add(key)
            ckpt_paths.append(resolved)

    resolved_dev = torch.device("cpu") if _IS_CPU_ONLY or args.device.strip().lower() == "cpu" else resolve_device(args.device)
    if resolved_dev.type == "cpu":
        torch.set_num_threads(max(1, args.threads))
    else:
        configure_cuda_performance(resolved_dev)

    short_labels = _derive_short_labels(ckpt_paths)
    da_en_probes = [p for p in probes if p.direction == "da->en"]
    en_da_probes = [p for p in probes if p.direction == "en->da"]

    console.print(
        f"[cyan]Evaluating[/cyan] [bold]{len(probes)}[/bold] tiebreaker probes "
        f"([dim]{len(da_en_probes)} da->en, {len(en_da_probes)} en->da[/dim]) across "
        f"[bold]{len(ckpt_paths)}[/bold] checkpoint(s) on [bold]{resolved_dev}[/bold] (beams={args.beams})..."
    )

    evals: list[CheckpointEval] = []
    for ckpt_path, short_lbl in zip(ckpt_paths, short_labels, strict=True):
        t0 = time.perf_counter()
        model, tokenizer, cfg, meta = load_checkpoint(
            ckpt_path,
            device=resolved_dev,
            include_optimizer=False,
        )
        precision = "fp32" if resolved_dev.type == "cpu" else cfg.training.precision
        translator = Translator(model, tokenizer, device=resolved_dev, precision=precision)
        icfg = InferenceConfig(
            max_new_tokens=cfg.inference.max_new_tokens,
            num_beams=max(1, args.beams),
            length_penalty=cfg.inference.length_penalty,
            do_sample=False,
            batch_size=max(1, args.batch_size),
        )

        grades: dict[str, ProbeGrade] = {}
        gen_tokens = 0
        decode_sec = 0.0

        if da_en_probes:
            res_en = translator.translate_batch(
                [p.src for p in da_en_probes], target_lang="en", cfg=icfg
            )
            gen_tokens += res_en.generated_tokens
            decode_sec += res_en.elapsed_sec
            for p, hyp in zip(da_en_probes, res_en.translations, strict=True):
                grades[p.id] = grade_hypothesis(p, hyp)

        if en_da_probes:
            res_da = translator.translate_batch(
                [p.src for p in en_da_probes], target_lang="da", cfg=icfg
            )
            gen_tokens += res_da.generated_tokens
            decode_sec += res_da.elapsed_sec
            for p, hyp in zip(en_da_probes, res_da.translations, strict=True):
                grades[p.id] = grade_hypothesis(p, hyp)

        elapsed = time.perf_counter() - t0
        tok_s = gen_tokens / max(1e-6, decode_sec)
        ev = CheckpointEval(
            label=str(ckpt_path),
            short_label=short_lbl,
            path=ckpt_path,
            step=int(meta["step"]),
            best_val_loss=float(meta.get("best_val_loss", float("inf"))),
            elapsed_sec=elapsed,
            tokens_per_sec=tok_s,
            grades=grades,
        )
        evals.append(ev)
        del translator, model
        console.print(
            f"  [green]✓[/green] [bold]{rich_escape(short_lbl)}[/bold] "
            f"(step {ev.step:,}) decoded in {elapsed:.1f}s ({tok_s:.0f} tok/s)"
        )

    print_rich_report(
        console,
        probes,
        evals,
        beams=max(1, args.beams),
        device_str=str(resolved_dev),
        only_divergent=args.only_divergent,
        show_all_probes=args.all_probes,
    )

    if args.markdown is not None:
        write_markdown_report(
            args.markdown,
            probes,
            evals,
            beams=max(1, args.beams),
            device_str=str(resolved_dev),
            only_divergent=args.only_divergent,
        )
        console.print(f"[bold green]✓ Markdown tiebreaker report written to:[/bold green] {args.markdown}")

    if args.json is not None:
        pairwise_sig = {}
        if len(evals) >= 2:
            anchor = evals[0]
            for cand in evals[1:]:
                pairwise_sig[f"{cand.short_label}_vs_{anchor.short_label}"] = compute_pairwise_significance(
                    probes, anchor, cand
                )
        payload = {
            "beams": max(1, args.beams),
            "device": str(resolved_dev),
            "probe_count": len(probes),
            "pairwise_significance": pairwise_sig,
            "checkpoints": [
                {
                    "short_label": ev.short_label,
                    "path": str(ev.path),
                    "step": ev.step,
                    "best_val_loss": ev.best_val_loss if ev.best_val_loss < 100 else None,
                    "summary": compute_summary_metrics(probes, ev),
                    "grades": {
                        pid: {
                            "hyp": g.hyp,
                            "credit": g.credit,
                            "badges": g.badges,
                        }
                        for pid, g in ev.grades.items()
                    },
                }
                for ev in evals
            ],
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        console.print(f"[bold green]✓ JSON tiebreaker bundle written to:[/bold green] {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
