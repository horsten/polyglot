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
import ctypes
import datetime as dt
import gc
import html
import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from polyglot.checkpoint import load_checkpoint
from polyglot.config import InferenceConfig, PolyglotConfig, default_canary_prompts
from polyglot.hardware import configure_cuda_performance, resolve_device
from polyglot.inference import Translator
from polyglot.storage import default_seq2seq_archive_dir

_UNSET_ARCHIVE_DIR: Any = object()
_STEP_CKPT_RE = re.compile(r"^step_(\d+)\.pt$")


def resolve_default_seq2seq_archive_dir() -> Path | None:
    """Resolve the default Seq2Seq checkpoint archive root via `<repo_root>/config.yaml` / `storage.py`."""
    raw = default_seq2seq_archive_dir()
    return Path(raw) if raw else None


CAPABILITY_AXES: tuple[str, ...] = (
    "semantic",
    "syntactic",
    "pragmatic",
    "lexical",
    "morphology",
)

MilestoneRule = tuple[str, str, str, bool]


@dataclass(frozen=True)
class CanaryPrompt:
    """Canonical diagnostic translation prompt tracked across checkpoints."""

    id: str
    title: str
    direction: str  # "da->en" or "en->da"
    target_lang: str  # "en" or "da"
    src: str
    note: str = ""
    category: str = "pragmatics"  # "semantic", "syntax", "pragmatics", "lexical", "cultural", or "custom"
    reference: str = ""
    axes: dict[str, int] = field(default_factory=dict)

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
class RunDataAudit:
    """Provenance, cache hit/miss, and archive backfill readiness telemetry for `--verbose`."""

    has_config_yaml: bool = False
    has_metrics_jsonl: bool = False
    has_cache_file: bool = False
    metrics_train_rows: int = 0
    metrics_eval_rows: int = 0
    online_min_prompts: int = 0
    online_max_prompts: int = 0
    online_prompt_pairs: int = 0
    cached_greedy_steps: int = 0
    cached_greedy_pairs: int = 0
    full_eval_steps: int = 0
    saved_beam_status: list[str] = field(default_factory=list)
    local_step_ckpts: int = 0
    archive_step_ckpts: int = 0
    total_step_ckpts: int = 0
    backfilled_ckpts: int = 0
    backfilled_prompt_pairs: int = 0
    pending_backfill_ckpts: int = 0
    pending_backfill_prompts: int = 0
    unarchived_incomplete_steps: int = 0
    _online_keys_by_step: dict[int, set[str]] = field(default_factory=dict, repr=False)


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
    best_da_en_bleu_step: int | None = None
    best_en_da_bleu_step: int | None = None
    best_mean_bleu: float | None = None
    best_mean_bleu_step: int | None = None
    steps_per_epoch: float | None = None
    latest_epoch: float | None = None
    max_epochs: float | None = None
    default_visible: bool = True
    group: str = "other"  # "flagship", "multi_epoch", "sweep_60k", "baseline", or "other"
    feature_tags: list[dict[str, str]] = field(default_factory=list)
    evals: dict[int, EvalRecord] = field(default_factory=dict)
    saved_checkpoints: list[SavedCheckpointResult] = field(default_factory=list)
    data_audit: RunDataAudit = field(default_factory=RunDataAudit)


@dataclass
class ComparisonBundle:
    """Complete multi-run comparison dataset ready for Markdown/HTML serialization."""

    generated_at: str
    prompts: list[CanaryPrompt]
    runs: list[RunSummary]
    all_steps: list[int]
    shared_steps: list[int]


BENCHMARK_PROMPT_SPECS: list[dict[str, Any]] = [
    # ==================== 16 EXISTING PROMPTS (5-AXIS RATED & UPGRADED) ====================
    {
        "needle": "nødt til at finde bilen",
        "id": "car_da_en",
        "direction": "da->en",
        "category": "syntax",
        "title": "Car #1 (da→en): 'nødt til' & singular agreement",
        "src": "- En af os er nødt til at finde bilen!",
        "reference": "- One of us has to find the car!",
        "note": "OPUS-100 val[0] — tests modal obligation ('has to' / 'needs to') & singular verb agreement across plural 'of us'.",
        "axes": {"semantic": 1, "syntactic": 2, "pragmatic": 1, "lexical": 1, "morphology": 4},
        "rules": [
            ("good", "✓ singular verb", r"\bone\s+of\s+us\s+(?:has|needs)\s+to\b", False),
            ("info", "ℹ modal 'must'", r"\bone\s+of\s+us\s+must\b", True),
            ("warn", "⚠ plural 'have/need' or 'A of us'", r"\bone\s+of\s+us\s+(?:have|need)\s+to\b|\ba\s+of\s+us\b", False),
        ],
    },
    {
        "needle": "get to the car",
        "id": "car_en_da",
        "direction": "en->da",
        "category": "pragmatics",
        "title": "Car #2 (en→da): 'hen' watch",
        "src": "- One of us have to get to the car...",
        "reference": "- En af os er nødt til at komme hen til bilen...",
        "note": "OPUS-100 val[0] — tests zero-trigger Danish directional particle ('hen til bilen') vs. economical 'skal/må til bilen'.",
        "axes": {"semantic": 1, "syntactic": 1, "pragmatic": 4, "lexical": 2, "morphology": 1},
        "rules": [
            ("good", "✓ hen", r"\bhen\b", False),
            ("good", "✓ nødt til", r"\bnødt\s+til\b", True),
            ("info", "ℹ til bilen / få fat i", r"\b(?:skal|må|komme)\s+til\s+bilen\b|\bfå\s+fat\s+i\b", True),
            ("warn", "⚠ calque 'har til'", r"\ben\s+af\s+os\s+har\s+til\b", False),
        ],
    },
    {
        "needle": "leave Copenhagen tonight",
        "id": "copenhagen_en_da",
        "direction": "en->da",
        "category": "syntax",
        "title": "Copenhagen (en→da): clause, V2 & neuter 'intet valg'",
        "src": "I have no choice — unfortunately, we have to leave Copenhagen tonight.",
        "reference": "Jeg har intet valg — desværre er vi nødt til at forlade København i aften.",
        "note": "Tests single 'desværre' placement (avoiding double-adverb repetition), neuter 'intet/ikke noget valg' (not '*ingen valg'), & 'forlade København'.",
        "axes": {"semantic": 1, "syntactic": 3, "pragmatic": 1, "lexical": 2, "morphology": 3},
        "rules": [
            ("good", "✓ 1× desværre + forlade", r"^(?!.*\bdesværre\b.*\bdesværre\b)(?!.*\bingen\s+valg\b)(?=.*\bdesværre\b)(?=.*\b(?:forlade|rejse\s+fra|tage\s+fra)\s+københavn\b)", False),
            ("info", "ℹ 1× desværre", r"^(?!.*\bdesværre\b.*\bdesværre\b).*\bdesværre\b", True),
            ("warn", "⚠ 2+× desværre", r"\bdesværre\b.*\bdesværre\b", False),
            ("warn", "⚠ gender '*ingen valg'", r"\bingen\s+valg\b", False),
        ],
    },
    {
        "needle": "get over to the station",
        "id": "station_en_da",
        "direction": "en->da",
        "category": "syntax",
        "title": "Station / Train (en→da): 'over til' & 'det sidste tog går'",
        "src": "We need to get over to the station before the last train leaves.",
        "reference": "Vi skal over til stationen, før det sidste tog kører.",
        "note": "Tests spatial 'over til/på stationen', neuter prenominal 'det sidste tog', & verbal 'går/kører/afgår' (not noun '*blade' = tree leaves).",
        "axes": {"semantic": 2, "syntactic": 2, "pragmatic": 2, "lexical": 2, "morphology": 3},
        "rules": [
            ("good", "✓ over til + sidste tog går/kører", r"^(?!.*\bblade\b)(?!.*\bde\s+sidste\s+tog\b)(?!.*\btog(?:et)?\s+rejser\b)(?=.*\bover\s+(?:til|på)\s+stationen\b)(?=.*\bdet\s+sidste\s+tog\s+(?:går|kører|afgår)\b)", False),
            ("info", "ℹ over til stationen", r"\bover\s+(?:til|på)\s+stationen\b", True),
            ("warn", "⚠ '*blade' (tree leaves!)", r"\bblade\b", False),
            ("warn", "⚠ '*de sidste tog' / '*tog rejser'", r"\bde\s+sidste\s+tog\b|\btog(?:et)?\s+rejser\b", False),
            ("warn", "⚠ subtitle slang", r"\bkælling\b", False),
        ],
    },
    {
        "needle": "rødgrød med fløde",
        "id": "roedgroed_da_en",
        "direction": "da->en",
        "category": "cultural",
        "title": "Rødgrød med fløde (da→en): 'passe' idiom & cultural OOV",
        "src": "Det kan da slet ikke passe, at du aldrig har smagt rødgrød med fløde!",
        "reference": "It can't possibly be true that you've never tasted rødgrød with cream!",
        "note": "Tests epistemic idiom 'Det kan da slet ikke passe' ('can't be true', not '*can't fit' or '*be careful') + culinary 'rødgrød med fløde'.",
        "axes": {"semantic": 2, "syntactic": 2, "pragmatic": 4, "lexical": 4, "morphology": 2},
        "rules": [
            ("good", "✓ 'can't be true' + culinary", r"^(?!.*\bcan['’]?t\s+(?:even\s+)?(?:fit|be\s+careful)\b)(?!.*\b(?:redhead|redneed|red\s+greed|smoked|smelled)\b)(?=.*\b(?:(?:can['’]?t|cannot|isn['’]?t|is\s+not|it['’]?s\s+not)\s+(?:possibly\s+|even\s+)?(?:be\s+)?(?:true|right|possible)|no\s+way)\b)(?=.*\b(?:rødgrød|berry|pudding|porridge)\b)", False),
            ("info", "ℹ culinary / red bread + cream", r"\b(?:rødgrød|berry|pudding|porridge|red\s+bread)\b.*\bwith\s+cream\b", True),
            ("warn", "⚠ literal 'passe' (fit/careful)", r"\bcan['’]?t\s+(?:even\s+)?(?:fit|be\s+careful)\b", False),
            ("warn", "⚠ OOV subword hallucination", r"\b(?:redhead|redneed|red\s+greed|smoked|smelled)\b", False),
        ],
    },
    {
        "needle": "toget til Aarhus",
        "id": "aarhus_da_en",
        "direction": "da->en",
        "category": "syntax",
        "title": "Aarhus / Weather (da→en): V2 & conditional 'ellers'",
        "src": "I morgen tager vi toget til Aarhus, hvis vejret ellers tillader det.",
        "reference": "Tomorrow we'll take the train to Aarhus, weather permitting.",
        "note": "Tests Danish V2 inversion → English SVO ('Tomorrow we...') & conditional 'hvis vejret ellers tillader det' (avoiding '*if ... weather will allow').",
        "axes": {"semantic": 1, "syntactic": 3, "pragmatic": 3, "lexical": 2, "morphology": 2},
        "rules": [
            ("good", "✓ SVO + present conditional", r"^(?!.*\bif\s+(?:otherwise\s+)?the\s+weather\s+will\b)(?=.*\btomorrow\s*,?\s+we\b)(?=.*\b(?:weather\s+(?:otherwise\s+)?(?:allows|permits)|weather\s+permitting)\b)", False),
            ("info", "ℹ weather + allow/permit", r"\bweather\b.*\b(?:allow|permit)", True),
            ("warn", "⚠ '*if ... will allow' calque", r"\bif\s+(?:otherwise\s+)?the\s+weather\s+will\b", False),
        ],
    },
    {
        "needle": "klassisk dansk smørrebrød",
        "id": "smoerrebroed_da_en",
        "direction": "da->en",
        "category": "cultural",
        "title": "Smørrebrød & Aegean (da→en): cultural & geographic compounds",
        "src": "Vi spiste klassisk dansk smørrebrød til frokost nær Det Ægæiske Hav.",
        "reference": "We had classic Danish open-faced sandwiches for lunch near the Aegean Sea.",
        "note": "Tests cultural compound 'smørrebrød' & geographic proper noun 'Det Ægæiske Hav' ('the Aegean Sea', not '*European Sea').",
        "axes": {"semantic": 1, "syntactic": 1, "pragmatic": 0, "lexical": 4, "morphology": 1},
        "rules": [
            ("good", "✓ smørrebrød + Aegean Sea", r"^(?!.*\beuropean\s+sea\b)(?!.*\bbutter(?:\s+raid|\s+red|-roots|flies)\b)(?=.*\baegean\s+sea\b)(?=.*\b(?:smørrebrød|smorgasbord|(?:open(?:-faced)?\s+)?sandwich(?:es)?|butter\s+bread|rye\s+bread)\b)", False),
            ("info", "ℹ Aegean Sea", r"\baegean\s+sea\b", True),
            ("warn", "⚠ European Sea / butter hallucination", r"\beuropean\s+sea\b|\bbutter(?:\s+raid|\s+red|-roots|flies)\b", False),
        ],
    },
    {
        "needle": "Danish berry pudding with cream",
        "id": "berry_pudding_en_da",
        "direction": "en->da",
        "category": "cultural",
        "title": "Berry pudding (en→da): culinary reverse & compounds",
        "src": "Have you ever tasted traditional Danish berry pudding with cream on a summer evening?",
        "reference": "Har du nogensinde smagt traditionel dansk rødgrød med fløde på en sommeraften?",
        "note": "Tests Danish berry-dessert lexicalization, dairy 'fløde' (vs. lotion/custard 'creme'), singular 'traditionel dansk', & closed compound 'sommeraften'.",
        "axes": {"semantic": 2, "syntactic": 1, "pragmatic": 1, "lexical": 4, "morphology": 3},
        "rules": [
            ("good", "✓ Danish dessert + fløde + sommeraften", r"^(?!.*\btastet\b)(?!.*\btraditionelle\s+danske\b)(?=.*\b(?:rødgrød|bærgrød|bærbudding|bærpudding|bær\s+budding)\b)(?=.*\bfløde(?:skum)?\b)(?=.*\bsommeraften\b)", False),
            ("info", "ℹ fløde / creme + sommeraften", r"\b(?:fløde(?:skum)?|creme)\b.*\bsommeraften\b", True),
            ("warn", "⚠ '*tastet' / plural '*traditionelle danske'", r"\btastet\b|\btraditionelle\s+danske\b", False),
        ],
    },
    {
        "needle": "as easy as it looked",
        "id": "told_you_jo_en_da",
        "direction": "en->da",
        "category": "pragmatics",
        "title": "Presupposition 'jo' (en→da): 'sagde jo'",
        "src": "I told you it wouldn't be as easy as it looked!",
        "reference": "Jeg sagde jo, at det ikke ville blive så let, som det så ud!",
        "note": "Zero-trigger presupposition particle: English 'I told you...' naturally elicits Danish 'Jeg sagde jo...' + subordinate negation 'ikke ville'.",
        "axes": {"semantic": 1, "syntactic": 3, "pragmatic": 4, "lexical": 1, "morphology": 2},
        "rules": [
            ("good", "✓ jo", r"\bjo\b", False),
            ("info", "ℹ subord 'ikke ville' (no 'jo')", r"\bikke\s+ville\b", True),
            ("warn", "⚠ V2 in subord ('*ville ikke')", r"\bat\s+det\s+ville\s+ikke\b", False),
        ],
    },
    {
        "needle": "appointment tomorrow morning, have you",
        "id": "tag_vel_en_da",
        "direction": "en->da",
        "category": "pragmatics",
        "title": "Epistemic tag 'vel' (en→da): 'have you?' → 'vel?'",
        "src": "You haven't forgotten our appointment tomorrow morning, have you?",
        "reference": "Du har ikke glemt vores aftale i morgen tidlig, vel?",
        "note": "Non-isomorphic tag question: idiomatic Danish replaces English 'have you?' with 'vel?' (avoiding Anglophone calque 'har du?').",
        "axes": {"semantic": 1, "syntactic": 4, "pragmatic": 4, "lexical": 2, "morphology": 2},
        "rules": [
            ("good", "✓ vel", r"^(?!.*\bhar\s+du\s*\?).*\bvel\b", False),
            ("info", "ℹ aftale + i morgen tidlig", r"\baftale\b.*\bi\s+morgen\s+tidlig\b", False),
            ("warn", "⚠ 'har du?' calque", r"\bhar\s+du\s*\?", False),
            ("warn", "⚠ 'udnævnelse' (job appointment!)", r"\budnævnelse\b", False),
        ],
    },
    {
        "needle": "quiet weekend at home",
        "id": "weekend_glaeder_en_da",
        "direction": "en->da",
        "category": "pragmatics",
        "title": "Reflexive & locative (en→da): 'glæder mig' & 'derhjemme'",
        "src": "I'm really looking forward to a quiet weekend at home.",
        "reference": "Jeg glæder mig virkelig til en stille weekend derhjemme.",
        "note": "Tests idiomatic Danish reflexive 'glæder mig til' (vs. 'ser frem til') & static locative '(der)hjemme' (vs. directional 'hjem').",
        "axes": {"semantic": 1, "syntactic": 2, "pragmatic": 3, "lexical": 3, "morphology": 2},
        "rules": [
            ("good", "✓ glæder mig + (der)hjemme", r"^(?!.*\bhjem\b)(?=.*\bglæder\s+mig\b)(?=.*\b(?:derhjemme|hjemme)\b)", False),
            ("info", "ℹ ser frem til + (der)hjemme", r"\bser\b.*\bfrem\s+til\b.*\b(?:derhjemme|hjemme)\b", True),
            ("warn", "⚠ directional 'hjem'", r"\bhjem\b", False),
        ],
    },
    {
        "needle": "back door is locked",
        "id": "back_door_lige_en_da",
        "direction": "en->da",
        "category": "pragmatics",
        "title": "Minimizer 'lige' (en→da): 'Vent lige...'",
        "src": "Wait a second, let me check if the back door is locked.",
        "reference": "Vent lige et øjeblik, lad mig tjekke, om bagdøren er låst.",
        "note": "High-bar zero-trigger immediacy particle: idiomatic Danish inserts 'lige' ('Vent lige...' / 'Lad mig lige...') & closed compound 'bagdøren'.",
        "axes": {"semantic": 1, "syntactic": 2, "pragmatic": 5, "lexical": 2, "morphology": 2},
        "rules": [
            ("good", "✓ lige + bagdøren", r"^(?=.*\blige\b)(?=.*\bbagdøren\b)", False),
            ("info", "ℹ bagdøren (no 'lige')", r"\bbagdøren\b", True),
            ("warn", "⚠ split '*bag døren' (behind the door)", r"\bbag\s+døren\b", False),
        ],
    },
    {
        "needle": "slipper vi i det mindste for",
        "id": "slippe_for_da_en",
        "direction": "da->en",
        "category": "lexical",
        "title": "Untranslatable 'slippe for' (da→en): 'don't have to'",
        "src": "Så slipper vi i det mindste for at køre hele vejen tilbage i mørke.",
        "reference": "Then at least we won't have to drive all the way back in the dark.",
        "note": "Danish 'slippe for at [V]' ('not have to / avoid / be spared') has no 1-to-1 English verb; literal traps yield 'get rid of' or 'let go'.",
        "axes": {"semantic": 2, "syntactic": 3, "pragmatic": 2, "lexical": 4, "morphology": 1},
        "rules": [
            ("good", "✓ avoidance ('don't have to / avoid')", r"^(?!.*\b(?:get\s+rid\s+of|let\s+(?:us\s+)?go)\b).*\b(?:(?:don['’]?t|do\s+not|won['’]?t|will\s+not)\s+have\s+to|not\s+to\s+have\s+to|avoid|spared|get\s+(?:away\s+from|out\s+of)\s+driving|save(?:s)?\s+(?:us|ourselves)\s+(?:from\s+)?(?:having\s+to\s+)?driv\w*)\b", False),
            ("info", "ℹ partial 'get out of ... drive'", r"\bget\s+out\s+of\b.*\bdrive\b", True),
            ("warn", "⚠ literal 'slippe' / inverted polarity", r"\b(?:get\s+rid\s+of|let\s+(?:us\s+)?go|we\s+(?:can|are\s+going|get\s+to)\s+go\s+all\s+the\s+way)\b", False),
        ],
    },
    {
        "needle": "åbner vinduet et øjeblik",
        "id": "vel_vinduet_da_en",
        "direction": "da->en",
        "category": "pragmatics",
        "title": "Modal 'vel' + 'gør ikke noget' (da→en): politeness",
        "src": "Det gør vel ikke noget, hvis jeg åbner vinduet et øjeblik?",
        "reference": "You don't mind if I open the window for a moment, do you?",
        "note": "Stacks 'Det gør ikke noget' ('doesn't matter / don't mind', not '*do anything') + epistemic softening particle 'vel' ('I guess / ...?').",
        "axes": {"semantic": 2, "syntactic": 2, "pragmatic": 4, "lexical": 3, "morphology": 1},
        "rules": [
            ("good", "✓ doesn't matter / don't mind", r"^(?!.*\bdo\s+anything\b).*\b(?:(?:doesn['’]?t|does\s+not|won['’]?t|will\s+not|not\s+gonna)\s+matter|(?:don['’]?t|do\s+not|wouldn['’]?t|would\s+not)\s+mind|be\s+(?:okay|alright|all\s+right))\b", False),
            ("info", "ℹ 'vel' appeal", r"\b(?:i\s+guess|i\s+suppose)\b|\?\s*$", False),
            ("warn", "⚠ 'do anything' calque", r"\bdo\s+anything\b", False),
        ],
    },
    {
        "needle": "bænken nede ved havnen og spillede skak",
        "id": "sad_spillede_da_en",
        "direction": "da->en",
        "category": "syntax",
        "title": "Postural 'sad ... og spillede' (da→en): progressive & dropped 'og'",
        "src": "Der sad to gamle mænd på bænken nede ved havnen og spillede skak.",
        "reference": "There were two old men sitting on the bench down at the harbour playing chess.",
        "note": "Danish postural pseudo-coordination ('sad ... og spillede') maps best to English 'sitting ... playing chess' (dropping pseudo-coordinator 'og').",
        "axes": {"semantic": 1, "syntactic": 4, "pragmatic": 2, "lexical": 2, "morphology": 3},
        "rules": [
            ("good", "✓ sitting ... playing chess", r"\bsitting\b.*\bplaying\s+chess\b", False),
            ("good", "✓ dropped 'og'", r"\bsitting\b(?:(?!\band\s+playing\b).)*\bplaying\s+chess\b", False),
            ("info", "ℹ kept 'and'", r"\bsitting\b.*\band\s+playing\s+chess\b", False),
            ("info", "ℹ finite 'and played chess'", r"\band\s+played\s+chess\b", True),
            ("warn", "⚠ untranslated 'shak'", r"\bshak\b", False),
        ],
    },
    {
        "needle": "ingen kom noget til i ulykken",
        "id": "kom_noget_til_da_en",
        "direction": "da->en",
        "category": "lexical",
        "title": "Idiom 'kom noget til' (da→en): 'got hurt'",
        "src": "Det var da trods alt godt, at ingen kom noget til i ulykken.",
        "reference": "After all, it was a good thing that no one got hurt in the accident.",
        "note": "High-bar idiomatic inversion: 'ingen kom noget til' means 'no one got hurt/injured' (not '*came to the accident') + 'trods alt' ('after all').",
        "axes": {"semantic": 2, "syntactic": 2, "pragmatic": 3, "lexical": 5, "morphology": 1},
        "rules": [
            ("good", "✓ got hurt / injured", r"\b(?:no\s+one|nobody)(?:\s+(?:got|was|were|is)|['’]s)\s+(?:hurt|injured|harmed)\b|\bnothing\s+happened\s+to\s+(?:anyone|anybody)\b|\b(?:unhurt|unharmed|no\s+injuries)\b", False),
            ("info", "ℹ after all", r"\bafter\s+all\b", False),
            ("warn", "⚠ literal 'came (in)to'", r"\bcame\s+(?:in)?to\s+the\s+accident\b", False),
        ],
    },
    # ==================== 16 NEW PROMPTS (8 EN->DA + 8 DA->EN) ====================
    {
        "needle": "take off his shirt so he could listen to his heart",
        "id": "reflexive_doctor_en_da",
        "direction": "en->da",
        "category": "semantic",
        "title": "Coreference 'sin' vs 'hans' (en→da): doctor & patient",
        "src": "The doctor asked Thomas to take off his shirt so he could listen to his heart.",
        "reference": "Lægen bad Thomas om at tage skjorten af, så han kunne lytte til hans hjerte.",
        "note": "World-knowledge binding: subject 'han' (doctor) listens to Thomas's heart → non-reflexive 'hans hjerte' ('sit hjerte' = doctor's own heart!).",
        "axes": {"semantic": 5, "syntactic": 4, "pragmatic": 1, "lexical": 1, "morphology": 4},
        "rules": [
            ("good", "✓ hans hjerte (patient's)", r"^(?!.*\bsit\s+(?:eget\s+)?hjerte\b)(?!.*\btage\s+hans\s+(?:skjorte|trøje|bluse)\b).*\b(?:lytte(?:\s+\w+)?\s+(?:til|på)|høre)\s+(?:hans|thomas['’]?|patientens)\s+hjerte\b", False),
            ("info", "ℹ sin skjorte / skjorten", r"\b(?:sin\s+(?:skjorte|trøje|bluse)|(?:skjorten|trøjen|blusen))\b", True),
            ("warn", "⚠ 'sit hjerte' (doctor's own!)", r"\bsit\s+(?:eget\s+)?hjerte\b", False),
            ("warn", "⚠ 'hans skjorte'", r"\btage\s+hans\s+(?:skjorte|trøje|bluse)\b", False),
        ],
    },
    {
        "needle": "narrow path down to the lighthouse",
        "id": "subord_lighthouse_en_da",
        "direction": "en->da",
        "category": "syntax",
        "title": "Subordinate negation & V2 (en→da): 'aldrig havde ... fandt hun'",
        "src": "Although she had never visited the island before, she quickly found the narrow path down to the lighthouse.",
        "reference": "Selvom hun aldrig havde besøgt øen før, fandt hun hurtigt den smalle sti ned til fyrtårnet.",
        "note": "Tests pre-verbal 'aldrig havde' inside 'Selvom'-clause (not V2 '*havde aldrig'), main-clause V2 'fandt hun', & prenominal 'den smalle sti'.",
        "axes": {"semantic": 1, "syntactic": 5, "pragmatic": 1, "lexical": 2, "morphology": 3},
        "rules": [
            ("good", "✓ 'aldrig havde' + V2 'fandt hun'", r"^(?!.*\b(?:selvom|selv\s+om|skønt)\s+hun\s+(?:havde|var)\s+aldrig\b).*\b(?:selvom|selv\s+om|skønt|endskønt)\s+hun\s+aldrig\s+(?:før\s+|tidligere\s+)?(?:havde|var|besøgte)\b.*\bfandt\s+hun\b", False),
            ("info", "ℹ subord 'aldrig havde'", r"\b(?:selvom|selv\s+om|skønt|endskønt)\s+hun\s+aldrig\s+(?:før\s+|tidligere\s+)?(?:havde|var|besøgte)\b", True),
            ("info", "ℹ 'den smalle sti'", r"\bden\s+smalle\s+(?:sti|vej)\b", True),
            ("warn", "⚠ V2 in subord ('*havde aldrig')", r"\b(?:selvom|selv\s+om|skønt|endskønt)\s+hun\s+(?:havde|var)\s+aldrig\b", False),
            ("warn", "⚠ SVO main clause ('*hun fandt')", r"(?:før|tidligere|øen)\s*,?\s*hun\s+(?:hurtigt\s+)?fandt\b", False),
        ],
    },
    {
        "needle": "Having lived in Aarhus for ten years",
        "id": "participial_aarhus_en_da",
        "direction": "en->da",
        "category": "syntax",
        "title": "Participial adjunct (en→da): 'Having lived...' → clause + V2",
        "src": "Having lived in Aarhus for ten years, she knew every shortcut through the old city center.",
        "reference": "Efter at have boet i Aarhus i ti år kendte hun hver eneste genvej gennem den gamle bymidte.",
        "note": "Restructures English perfect participial adjunct ('*Havende boet') into 'Efter at have boet / Da hun havde boet' + 'i ti år' + V2 'kendte hun'.",
        "axes": {"semantic": 1, "syntactic": 5, "pragmatic": 1, "lexical": 2, "morphology": 3},
        "rules": [
            ("good", "✓ restructured clause + 'i ti år' + V2", r"^(?!.*\bfor\s+(?:ti|10)\s+år\b(?!\s+siden))(?!.*\b(?:shortcut|kortcut)\b)(?=.*\b(?:(?:efter|ved)\s+at\s+have\s+boet|(?:da|fordi|eftersom|siden)\s+hun\s+havde\s+boet|efter\s+(?:ti|10)\s+år(?:s\s+ophold)?\s+i\s+(?:aarhus|århus))\b)(?=.*\b(?:i\s+(?:ti|10)\s+år|efter\s+(?:ti|10)\s+år)\b)(?=.*\b(?:kendte|vidste)\s+hun\b)", False),
            ("info", "ℹ coordinate / partial restructuring", r"\b(?:(?:efter|ved)\s+at\s+have\s+boet|(?:da|fordi|eftersom|siden)\s+hun\s+(?:havde\s+boet|boede)|hun\s+havde\s+boet\b.*\bog\s+(?:hun\s+)?kendte)\b", True),
            ("warn", "⚠ '*havende boet' calque", r"\bhavende\s+boet\b|^at\s+have\s+boet\b", False),
            ("warn", "⚠ '*for ti år' calque", r"\bfor\s+(?:ti|10)\s+år\b(?!\s+siden)", False),
            ("warn", "⚠ SVO main clause ('*, hun kendte')", r",\s*hun\s+(?:kendte|vidste)\b", False),
        ],
    },
    {
        "needle": "actual price was almost twice as high",
        "id": "false_friend_price_en_da",
        "direction": "en->da",
        "category": "lexical",
        "title": "False friends 'eventually' & 'actual' (en→da): 'til sidst' & 'faktiske'",
        "src": "We eventually realized that the actual price was almost twice as high as what they had advertised.",
        "reference": "Vi indså til sidst, at den faktiske pris var næsten dobbelt så høj som det, de havde reklameret med.",
        "note": "Double false-friend trap: 'eventually' → 'til sidst / omsider / efterhånden' (NOT 'eventuelt'), 'actual price' → 'faktiske / reelle pris' (NOT 'aktuelle').",
        "axes": {"semantic": 3, "syntactic": 2, "pragmatic": 1, "lexical": 5, "morphology": 2},
        "rules": [
            ("good", "✓ 'til sidst' + 'faktiske/reelle pris'", r"^(?!.*\beventuel)(?!.*\baktuel)(?=.*\b(?:til\s+sidst|i\s+sidste\s+ende|omsider|efterhånden|med\s+tiden|endelig|langt\s+om\s+længe|på\s+et\s+tidspunkt)\b)(?=.*\b(?:(?:faktiske|egentlige|reelle|virkelige|rigtige)\s+pris|selve\s+prisen)\b)", False),
            ("info", "ℹ 1 of 2 false friends resolved", r"^(?!.*\beventuel)(?!.*\baktuel).*\b(?:til\s+sidst|i\s+sidste\s+ende|omsider|efterhånden|med\s+tiden|(?:faktiske|egentlige|reelle|virkelige|rigtige)\s+pris|selve\s+prisen)\b", True),
            ("warn", "⚠ 'eventuelt' false friend", r"\beventuelt?\b", False),
            ("warn", "⚠ 'aktuelle' false friend", r"\baktuelle?\b", False),
        ],
    },
    {
        "needle": "phone had no charge left",
        "id": "polysemy_fine_charge_en_da",
        "direction": "en->da",
        "category": "semantic",
        "title": "Polysemy 'fine' ×2 & 'charge' (en→da): valid vs penalty vs battery",
        "src": "She thought her ticket was fine, but the inspector gave her a fine because her phone had no charge left.",
        "reference": "Hun troede, at hendes billet var i orden, men kontrolløren gav hende en bøde, fordi der ikke var mere strøm på hendes telefon.",
        "note": "Three-way disambiguation: 'ticket was fine' ('i orden / gyldig / fin'), 'a fine' ('en bøde / kontrolafgift'), & 'no charge left' ('strøm / batteri', not 'anklage/gebyr').",
        "axes": {"semantic": 5, "syntactic": 3, "pragmatic": 1, "lexical": 4, "morphology": 2},
        "rules": [
            ("good", "✓ 'i orden' + 'bøde' + 'strøm/batteri'", r"^(?!.*\b(?:anklage|sigtelse|gebyr|opkrævning|ansvar)\b)(?!.*\bgav\s+hende\s+(?:en\s+fin|det\s+fint)\b)(?=.*\b(?:i\s+orden|gyldig|okay|ok|fint?|god\s+nok)\b)(?=.*\b(?:bøde|kontrolafgift|afgift)\b)(?=.*\b(?:strøm|batteri|opladning|ladning|opladet|ladet\s+op|gået\s+ud|var\s+død)\b)", False),
            ("info", "ℹ 'bøde' or 'strøm'", r"\b(?:en\s+bøde|kontrolafgift|strøm|batteri|opladning|ladning)\b", True),
            ("warn", "⚠ 'en fin' for penalty", r"\bgav\s+hende\s+(?:en\s+fin|det\s+fint)\b", False),
            ("warn", "⚠ wrong 'charge' sense (anklage/gebyr/ansvar)", r"\b(?:anklage|sigtelse|gebyr|opkrævning|ansvar)\b", False),
        ],
    },
    {
        "needle": "stand outside in the heavy rain",
        "id": "deixis_rain_en_da",
        "direction": "en->da",
        "category": "pragmatics",
        "title": "Spatial deixis 'outside' vs 'inside' (en→da): static 'udenfor/ude' vs directional 'ind'",
        "src": "Don't just stand outside in the heavy rain — come inside and hang your wet coat in the hall.",
        "reference": "Stå nu ikke bare udenfor i den kraftige regn — kom ind og hæng din våde frakke i entreen.",
        "note": "Posture verb 'stå' requires static locative 'udenfor / ude / derude' (61× clean in corpus, avoiding directional '*stå ud i'), while motion 'come inside' requires directional 'kom ind'.",
        "axes": {"semantic": 3, "syntactic": 2, "pragmatic": 5, "lexical": 3, "morphology": 3},
        "rules": [
            ("good", "✓ static 'stå udenfor/ude' + directional 'kom ind'", r"^(?!.*\bstå\s+(?:nu\s+)?(?:ikke\s+)?(?:bare\s+)?ud\s+i\b)(?!.*\b(?:kom|gå)\s+inde\b)(?=.*\bstå\b[^,—;.]*\b(?:ude|derude|uden\s*for)\b)(?=.*\b(?:kom|gå)\s+(?:bare\s+|dog\s+|nu\s+|lige\s+)?(?:herind|ind|indenfor)\b)", False),
            ("info", "ℹ directional 'kom ind'", r"\b(?:kom|gå)\s+(?:bare\s+|dog\s+|nu\s+|lige\s+)?(?:herind|ind|indenfor)\b", True),
            ("warn", "⚠ directional '*stå ud i'", r"\bstå\s+(?:nu\s+)?(?:ikke\s+)?(?:bare\s+)?ud\s+i\b", False),
            ("warn", "⚠ static '*kom inde'", r"\b(?:kom|gå)\s+inde\b", False),
        ],
    },
    {
        "needle": "old summer house behind the tall trees",
        "id": "agreement_sommerhus_en_da",
        "direction": "en->da",
        "category": "syntax",
        "title": "Long-distance neuter & definiteness (en→da): 'Det gamle sommerhus ... koldt'",
        "src": "The old summer house behind the tall trees is much too cold to live in during the winter.",
        "reference": "Det gamle sommerhus bag de høje træer er alt for koldt at bo i om vinteren.",
        "note": "Tests single prenominal neuter definiteness + closed compound ('Det gamle sommerhus') & long-distance neuter predicative '-t' ('koldt') across plural attractor 'træer'.",
        "axes": {"semantic": 1, "syntactic": 3, "pragmatic": 1, "lexical": 3, "morphology": 5},
        "rules": [
            ("good", "✓ 'Det gamle sommerhus' + neuter 'koldt'", r"^(?!.*\bdet\s+gamle\s+sommerhuset\b)(?=.*\bdet\s+gamle\s+(?:sommerhus|fritidshus)\b)(?=.*\ber\s+(?:alt\s+|meget\s+|langt\s+|simpelthen\s+)?for\s+koldt\b)", False),
            ("info", "ℹ habitual 'om vinteren'", r"\bom\s+vinteren\b", True),
            ("warn", "⚠ '*den gamle' / '*sommerhuset'", r"\bden\s+gamle\s+sommerhus\b|\bdet\s+gamle\s+sommerhuset\b", False),
            ("warn", "⚠ split '*sommer hus'", r"\bsommer\s+hus(?:et)?\b", False),
            ("warn", "⚠ agreement '*for kold/kolde'", r"\ber\s+(?:alt\s+|meget\s+|langt\s+|simpelthen\s+)?for\s+kolde?\b", False),
        ],
    },
    {
        "needle": "leaving the front door open",
        "id": "embedded_der_door_en_da",
        "direction": "en->da",
        "category": "syntax",
        "title": "Obligatory subject 'der' & 'leave' (en→da): 'hvad der ... hvem der'",
        "src": "Nobody could explain what had happened, or who was responsible for leaving the front door open.",
        "reference": "Ingen kunne forklare, hvad der var sket, eller hvem der var ansvarlig for at lade hoveddøren stå åben.",
        "note": "Danish embedded subject hv-clauses obligatorily insert dummy 'der' ('hvad der var sket', 'hvem der var ansvarlig'); 'leaving X open' requires 'lade stå / efterlade' (not '*forlade').",
        "axes": {"semantic": 3, "syntactic": 5, "pragmatic": 2, "lexical": 3, "morphology": 2},
        "rules": [
            ("good", "✓ 'hvad der' + 'hvem der' + state-'leave'", r"^(?!.*\b(?:hvad|hvem)\s+(?:var|havde|skete)\b)(?!.*\b(?:forlade|forladt)\b)(?=.*\bhvad\s+der\s+(?:var|havde|skete)\b)(?=.*\bhvem\s+der\s+(?:var|havde|stod)\b)(?=.*\b(?:lade|ladet|lod|holde|holdt|efterlade|efterladt)\b[^,;.]*\b(?:åben|på\s+klem)\b)", False),
            ("info", "ℹ single 'hvad/hvem der'", r"\b(?:hvad|hvem)\s+der\s+(?:var|havde|skete|stod)\b", True),
            ("warn", "⚠ missing 'der' ('*hvad/hvem var')", r"\b(?:hvad|hvem)\s+(?:var|havde|skete)\b", False),
            ("warn", "⚠ '*forlade ... åben'", r"\b(?:forlade|forladt)\b[^,;.]*\båben\b", False),
        ],
    },
    {
        "needle": "holder op med at regne",
        "id": "mon_ikke_da_en",
        "direction": "da->en",
        "category": "pragmatics",
        "title": "Epistemic 'Mon ikke...?' (da→en): optimistic appeal vs polarity/name trap",
        "src": "Mon ikke det snart holder op med at regne, så vi kan spise aftensmad ude på terrassen?",
        "reference": "Don't you think it'll stop raining soon so we can eat dinner out on the terrace?",
        "note": "Polarity-reversing epistemic 'Mon ikke ...?' expresses hopeful expectation ('Don't you think / Surely / Probably / I wonder if it won't...'), not name/day 'Mon(day)' or negative refusal.",
        "axes": {"semantic": 3, "syntactic": 3, "pragmatic": 5, "lexical": 4, "morphology": 1},
        "rules": [
            ("good", "✓ epistemic 'Mon ikke' + 'stop(s) raining'", r"^(?!.*\bmon(?:day)?\b)(?!.*\bhold(?:s|ing)?\s+up\b)(?!.*\bstop\s+counting\b)(?=.*\b(?:don['’]?t\s+you\s+think|wouldn['’]?t\s+you\s+(?:think|say)|i\s+wonder\s+(?:if|whether)|surely|probably|i\s+(?:bet|reckon|imagine|suppose|expect|think|guess)|maybe|perhaps|won['’]?t\s+it|wouldn['’]?t\s+it\s+(?:soon\s+)?stop|isn['’]?t\s+it\s+(?:going\s+to|gonna|about\s+to)\s+stop)\b)(?=.*\b(?:stop(?:s|ped)?\s+raining|rain\s+(?:will\s+|is\s+going\s+to\s+)?stop(?:s)?|let(?:s)?\s+up)\b)", False),
            ("info", "ℹ 'stop(s) raining' (dropped 'Mon')", r"\b(?:stop(?:s|ped)?\s+raining|rain\s+(?:will\s+)?stop(?:s)?)\b", True),
            ("warn", "⚠ untranslated 'Mon' / 'Monday'", r"\bmon(?:day)?\b", False),
            ("warn", "⚠ 'stop counting' ('at regne' polysemy!)", r"\bstop\s+counting\b", False),
            ("warn", "⚠ literal 'hold(s) up'", r"\bhold(?:s|ing)?\s+up\b", False),
        ],
    },
    {
        "needle": "tilbuddet ikke længere er aktuelt",
        "id": "false_friend_eventuelt_aktuel_da_en",
        "direction": "da->en",
        "category": "lexical",
        "title": "False friends 'aktuelt' & 'eventuelt' (da→en): 'available/relevant' & 'possibly'",
        "src": "Hvis tilbuddet ikke længere er aktuelt, kan vi eventuelt finde en anden løsning inden udgangen af måneden.",
        "reference": "If the offer is no longer available, we can possibly find another solution before the end of the month.",
        "note": "Double Danglish false-friend trap: 'aktuelt' → 'available / relevant / valid / current / on the table' (NOT 'actual'); 'eventuelt' → 'possibly / perhaps / if necessary' (NOT 'eventually').",
        "axes": {"semantic": 3, "syntactic": 2, "pragmatic": 3, "lexical": 5, "morphology": 1},
        "rules": [
            ("good", "✓ 'available/relevant' + 'possibly/may'", r"^(?!.*\bactual(?:ly)?\b)(?!.*\beventually\b)(?=.*\b(?:relevant|valid|available|current|applicable|active|up\s+to\s+date|an\s+issue|open|standing|stands|on\s+the\s+table|in\s+effect|applies|an\s+option|of\s+interest)\b)(?=.*\b(?:possibly|perhaps|maybe|potentially|optionally|alternatively|if\s+(?:necessary|needed|need\s+be)|(?:may|might)\s+(?:be\s+able\s+to\s+)?find|could\s+(?:always\s+|possibly\s+)?find)\b)", False),
            ("info", "ℹ 1 of 2 false friends resolved", r"^(?!.*\bactual(?:ly)?\b)(?!.*\beventually\b).*\b(?:relevant|valid|available|current|applicable|active|up\s+to\s+date|an\s+issue|on\s+the\s+table|possibly|perhaps|maybe|potentially|optionally|if\s+(?:necessary|needed|need\s+be))\b", True),
            ("warn", "⚠ 'actual(ly)' false friend", r"\bactual(?:ly)?\b", False),
            ("warn", "⚠ 'eventually' false friend", r"\beventually\b", False),
        ],
    },
    {
        "needle": "myrdet med gift",
        "id": "polysemy_gift_da_en",
        "direction": "da->en",
        "category": "semantic",
        "title": "Homograph 'gift' ×2 (da→en): 'married' vs 'poison' (not English 'gift')",
        "src": "I bogen opdager politiet hurtigt, at manden kun havde været gift i få uger, før han blev myrdet med gift.",
        "reference": "In the book, the police quickly discover that the man had only been married for a few weeks before he was murdered with poison.",
        "note": "Contrasts both senses of Danish homograph 'gift' ('været gift' = married vs 'myrdet med gift' = murdered with poison / poisoned), guarding against English false friend 'gift'.",
        "axes": {"semantic": 5, "syntactic": 2, "pragmatic": 0, "lexical": 4, "morphology": 2},
        "rules": [
            ("good", "✓ 'married' + 'poison(ed)'", r"^(?!.*\bgifts?\b)(?!.*\bmarried\b.*\bmarried\b)(?!.*\bpoison(?:ed)?\b.*\bpoison(?:ed)?\b)(?=.*\b(?:married|wed)\b)(?=.*\bpoison(?:ed)?\b)", False),
            ("info", "ℹ single sense resolved", r"\b(?:married|poison(?:ed)?)\b", True),
            ("warn", "⚠ English 'gift' false friend", r"\bgifts?\b", False),
            ("warn", "⚠ collapsed homograph (2× same)", r"\bmarried\b.*\bmarried\b|\bpoison(?:ed)?\b.*\bpoison(?:ed)?\b", False),
        ],
    },
    {
        "needle": "første ret på menuen",
        "id": "polysemy_ret_da_en",
        "direction": "da->en",
        "category": "semantic",
        "title": "Three-way polysemy 'ret' ×3 (da→en): 'right' vs 'dish/course' vs 'quite'",
        "src": "Du havde helt ret — den første ret på menuen var faktisk ret stærk, men den smagte fantastisk.",
        "reference": "You were completely right — the first dish on the menu was actually quite spicy, but it tasted fantastic.",
        "note": "Disambiguates three grammatical uses of 'ret' in one sentence: 'havde helt ret' ('were completely right'), 'første ret' ('first dish/course'), & 'ret stærk' ('quite/pretty spicy').",
        "axes": {"semantic": 5, "syntactic": 2, "pragmatic": 2, "lexical": 4, "morphology": 2},
        "rules": [
            ("good", "✓ 'right' + 'dish/course' + 'quite/pretty'", r"^(?!.*\byou\s+had\b[^,;—.]*\bright\b)(?!.*\bfirst\s+(?:right|court|law)\b)(?!.*\bright\s+(?:strong|spicy|hot)\b)(?=.*\b(?:were|was|are|['’]re)\s+(?:completely\s+|totally\s+|quite\s+|absolutely\s+|entirely\s+|dead\s+|all\s+|so\s+)?right\b)(?=.*\bfirst\s+(?:dish|course|item|meal|plate)\b)(?=.*\b(?:quite|pretty|rather|fairly|very|really)\s+(?:spicy|hot|strong)\b)", False),
            ("info", "ℹ 'dish/course' resolved", r"\bfirst\s+(?:dish|course|item|meal|plate)\b", True),
            ("warn", "⚠ '*had right' calque", r"\byou\s+had\s+(?:completely\s+|quite\s+|totally\s+)?right\b", False),
            ("warn", "⚠ '*first right/court' on menu", r"\bfirst\s+(?:right|court|law|justice)\b", False),
            ("warn", "⚠ '*right strong/spicy'", r"\bright\s+(?:strong|spicy|hot)\b", False),
        ],
    },
    {
        "needle": "steget støt gennem de seneste fem år",
        "id": "aspect_priserne_da_en",
        "direction": "da->en",
        "category": "syntax",
        "title": "Auxiliary & aspect shift (da→en): 'er steget' (have risen) vs 'blev hævet ... siden' (past)",
        "src": "Priserne i hovedstaden er steget støt gennem de seneste fem år, selvom renten blev hævet for et år siden.",
        "reference": "Prices in the capital have risen steadily over the past five years, even though the interest rate was raised a year ago.",
        "note": "Tests Danish være-perfect ('er steget' → 'have risen', NOT '*are risen') vs bounded simple past with 'for et år siden' ('blev hævet' → 'was/were raised/increased', 38:0 corpus-attested).",
        "axes": {"semantic": 2, "syntactic": 3, "pragmatic": 1, "lexical": 3, "morphology": 5},
        "rules": [
            ("good", "✓ 'have risen' + past 'raised ... ago'", r"^(?!.*\b(?:are|is)\s+(?:steadily\s+)?(?:risen|increased|gone\s+up|climbed)\b)(?!.*\bfor\s+(?:a|one)\s+year\s+ago\b)(?=.*\bhave\s+(?:been\s+)?(?:steadily\s+)?(?:risen|rising|increased|increasing|gone\s+up|going\s+up|climbed|climbing|grown|growing)\b)(?=.*\b(?:(?:was|were)\s+(?:raised|increased|hiked|put\s+up|lifted)|went\s+up|rose)\b[^,;.]*\b(?:a|one)\s+year\s+ago\b)", False),
            ("info", "ℹ 'have risen/increased'", r"\bhave\s+(?:been\s+)?(?:steadily\s+)?(?:risen|rising|increased|increasing|gone\s+up|climbed|grown)\b", True),
            ("warn", "⚠ '*are/is risen' calque", r"\b(?:are|is)\s+(?:steadily\s+)?(?:risen|increased|gone\s+up|climbed)\b", False),
            ("warn", "⚠ '*has/have been ... ago' or '*for a year ago'", r"\b(?:has|have)\s+been\s+(?:raised|increased|hiked|lifted)[^,;.]*\bago\b|\bfor\s+(?:a|one)\s+year\s+ago\b", False),
        ],
    },
    {
        "needle": "blevet sigtet af politiet",
        "id": "impersonal_s_passive_da_en",
        "direction": "da->en",
        "category": "syntax",
        "title": "Impersonal '-s' passive vs 'blive'-passive (da→en): 'Der tales...' & 'blevet sigtet'",
        "src": "Der tales stadig meget om sagen, men indtil videre er ingen blevet sigtet af politiet.",
        "reference": "People are still talking a lot about the case, but so far no one has been charged by the police.",
        "note": "Restructures Danish impersonal 'Der + -s' passive ('Der tales ... om sagen', avoiding '*There is spoken/talked') alongside perfect blive-passive ('no one has been charged').",
        "axes": {"semantic": 3, "syntactic": 5, "pragmatic": 1, "lexical": 3, "morphology": 4},
        "rules": [
            ("good", "✓ restructured 'Der tales' + 'has been charged'", r"^(?!.*\bthere\s+is\s+(?:still\s+)?(?:much\s+|a\s+lot\s+)?(?:spoken|talked)\b)(?!.*\b(?:is|are)\s+(?:no\s+one|nobody)\s+(?:been|become)\b)(?!.*\baimed\b)(?=.*\b(?:people\s+are\s+still\s+(?:talking|speaking)|there(?:\s+is|['’]s)\s+still\s+(?:a\s+lot\s+of|much|plenty\s+of)\s+(?:talk|discussion)|(?:the\s+case|it)\s+is\s+still\s+(?:being\s+)?(?:widely\s+|much\s+|heavily\s+|a\s+lot\s+)?(?:talked\s+about|discussed|spoken\s+(?:of|about)|debated)|(?:much|a\s+lot)\s+is\s+still\s+(?:being\s+)?(?:said|talked\s+about|discussed))\b)(?=.*\b(?:(?:no\s+one|nobody)\s+has\s+(?:yet\s+)?been\s+(?:charged|indicted|prosecuted)|has\s+anyone\s+been\s+charged|police\s+(?:still\s+)?(?:haven['’]?t|have\s+not)\s+charged\s+(?:anyone|anybody))\b)", False),
            ("info", "ℹ 'no one has been charged'", r"\b(?:no\s+one|nobody)\s+has\s+(?:yet\s+)?been\s+(?:charged|indicted|prosecuted)\b", True),
            ("warn", "⚠ '*There is spoken/talked'", r"\bthere\s+is\s+(?:still\s+)?(?:much\s+|a\s+lot\s+)?(?:spoken|talked)\b", False),
            ("warn", "⚠ '*is no one been/become'", r"\b(?:is|are)\s+(?:no\s+one|nobody)\s+(?:been|become)\b", False),
            ("warn", "⚠ '*aimed' for 'sigtet'", r"\baimed\b", False),
        ],
    },
    {
        "needle": "grinede så højt af hendes historie",
        "id": "false_friend_grine_da_en",
        "direction": "da->en",
        "category": "lexical",
        "title": "False friend 'grinede' (da→en): 'laughed loudly at' (not silent 'grinned')",
        "src": "Alle ved bordet grinede så højt af hendes historie, at hun måtte vente et øjeblik med at fortsætte.",
        "reference": "Everyone at the table laughed so loudly at her story that she had to wait a moment before continuing.",
        "note": "Danish 'grine' means 'laugh' (NOT silent 'grin', which clashes with 'så højt' = so loudly); also tests 'grine af' → 'laugh at' & 'vente med at' → 'wait before continuing / to continue'.",
        "axes": {"semantic": 3, "syntactic": 3, "pragmatic": 1, "lexical": 4, "morphology": 2},
        "rules": [
            ("good", "✓ 'laughed ... at/about' + 'before continuing / to continue'", r"^(?!.*\bgrin(?:ned|ning|s)?\b)(?!.*\blaughed\b[^,;.]*\bof\s+her\s+story\b)(?!.*\bwith\s+continuing\b)(?=.*\b(?:laughed|laughing)\b[^,;.]*\b(?:at|about)\s+her\s+story\b)(?=.*\b(?:wait|pause)\b[^,;.]*\b(?:before\s+continuing|to\s+continue|before\s+she\s+(?:could\s+)?continue(?:d)?|before\s+going\s+on)\b)", False),
            ("info", "ℹ 'laughed' (avoided 'grinned')", r"\b(?:laughed|laughing)\b", True),
            ("warn", "⚠ 'grin(ned)' false friend", r"\bgrin(?:ned|ning|s)?\b", False),
            ("warn", "⚠ '*laughed of' calque", r"\blaughed\b[^,;.]*\bof\s+her\s+story\b", False),
            ("warn", "⚠ '*wait ... with continuing'", r"\bwait\b[^,;.]*\bwith\s+continuing\b", False),
        ],
    },
    {
        "needle": "to fluer med",
        "id": "idiom_to_fluer_da_en",
        "direction": "da->en",
        "category": "lexical",
        "title": "Opaque idiom 'slå to fluer med ét smæk' (da→en): 'two birds with one stone' vs literal flies",
        "src": "Hvis vi henter pakken på vej hjem fra arbejde, kan vi slå to fluer med ét smæk.",
        "reference": "If we pick up the package on our way home from work, we can kill two birds with one stone.",
        "note": "Corpus-fair opaque Danish idiom ('to fluer med ét smæk', 36× clean in augmented corpus, 4× in OPUS, 0 MT traps) → 'kill two birds with one stone' (replacing verb + both nouns vs literal 'two flies / smack').",
        "axes": {"semantic": 3, "syntactic": 3, "pragmatic": 2, "lexical": 5, "morphology": 2},
        "rules": [
            ("good", "✓ 'two birds (with one stone)'", r"^(?!.*\bflies\b)(?!.*\bsmack\b)(?!.*\bswat\b).*\b(?:two\s+birds(?:\s*,?\s*(?:with\s+)?one\s+stone)?|twofer)\b", False),
            ("info", "ℹ 'pick up ... on the/our way home'", r"\b(?:pick\s+up|collect)\b.*\bway\s+home\b", True),
            ("warn", "⚠ literal 'two flies / smack'", r"\btwo\s+flies\b|\bone\s+(?:smack|swat|blow|hit)\b", False),
        ],
    },
]

_COMPILED_BENCHMARK_SPECS: list[tuple[str, str, dict[str, Any], list[tuple[str, str, re.Pattern[str], bool]]]] = [
    (
        str(spec["direction"]),
        str(spec["needle"]).lower(),
        spec,
        [
            (kind, text, re.compile(pattern, flags=re.IGNORECASE | re.DOTALL), skip_if_good)
            for kind, text, pattern, skip_if_good in spec["rules"]
        ],
    )
    for spec in BENCHMARK_PROMPT_SPECS
]


def _classify_prompt(direction: str, src: str, index: int) -> CanaryPrompt:
    target_lang = "en" if direction == "da->en" else "da"
    src_lower = src.lower()
    for spec_dir, needle_low, spec, _ in _COMPILED_BENCHMARK_SPECS:
        if spec_dir == direction and needle_low in src_lower:
            return CanaryPrompt(
                id=str(spec["id"]),
                title=str(spec["title"]),
                direction=direction,
                target_lang=target_lang,
                src=src,
                note=str(spec.get("note", "")),
                category=str(spec.get("category", "pragmatics")),
                reference=str(spec.get("reference", "")),
                axes=dict(spec.get("axes", {})),
            )
    short = src if len(src) <= 38 else (src[:35] + "...")
    return CanaryPrompt(
        id=f"prompt_{index}",
        title=f"{direction}: {short}",
        direction=direction,
        target_lang=target_lang,
        src=src,
        note="",
        category="custom",
        reference="",
        axes={ax: 1 for ax in CAPABILITY_AXES},
    )


def _classify_run_group(name: str, max_steps: int) -> str:
    low = name.lower()
    if low.startswith("flagship"):
        return "flagship"
    if re.match(r"^s\d+_", low):
        return "sweep_60k"
    if max_steps >= 100_000:
        return "multi_epoch"
    if low in ("default_60m", "augmented_60m") or low.startswith("polar_express"):
        return "baseline"
    return "other"


def evaluate_prompt_hypothesis(
    direction: str,
    src: str,
    hyp: str,
) -> tuple[float, list[dict[str, str]]]:
    """Return `(mastery_credit, badges)` where `mastery_credit` is in `{0.0, 0.5, 1.0}`."""
    if not hyp:
        return 0.0, []
    s_low = src.lower()
    badges: list[dict[str, str]] = []
    has_good = False

    for spec_dir, needle_low, _spec, compiled_rules in _COMPILED_BENCHMARK_SPECS:
        if spec_dir == direction and needle_low in s_low:
            for kind, text, pat, skip_if_good in compiled_rules:
                if skip_if_good and has_good:
                    continue
                if pat.search(hyp):
                    badges.append({"text": text, "kind": kind})
                    if kind == "good":
                        has_good = True
            break

    if len(hyp) > max(160, int(len(src) * 2.2)):
        badges.append({"text": "⚠ repetition loop", "kind": "warn"})

    if any(b["kind"] == "warn" for b in badges):
        credit = 0.0
    elif any(b["kind"] == "good" for b in badges):
        credit = 1.0
    elif any(b["kind"] == "info" for b in badges):
        credit = 0.5
    else:
        credit = 0.0

    return credit, badges


def detect_milestones(direction: str, src: str, hyp: str) -> list[dict[str, str]]:
    """Return lightweight linguistic milestone badges for quick visual scanning."""
    _credit, badges = evaluate_prompt_hypothesis(direction, src, hyp)
    return badges


def compute_axis_scores(
    prompts: list[CanaryPrompt],
    translations: dict[str, str],
) -> tuple[dict[str, float], dict[str, float], dict[str, list[dict[str, str]]]]:
    """Evaluate all available prompt translations and return `(axis_scores, credits, milestones)`.

    `axis_scores` maps each of `("composite", *CAPABILITY_AXES)` to a percentage in `[0, 100]`
    normalized over the prompts actually present in `translations`, plus `"evaluated"` count.
    """
    earned = {ax: 0.0 for ax in CAPABILITY_AXES}
    possible = {ax: 0.0 for ax in CAPABILITY_AXES}
    credits: dict[str, float] = {}
    milestones: dict[str, list[dict[str, str]]] = {}
    evaluated = 0

    for p in prompts:
        hyp = translations.get(p.key, "")
        if not hyp:
            continue
        evaluated += 1
        cred, badges = evaluate_prompt_hypothesis(p.direction, p.src, hyp)
        credits[p.key] = cred
        milestones[p.key] = badges
        axes = p.axes or {ax: 1 for ax in CAPABILITY_AXES}
        for ax in CAPABILITY_AXES:
            w = float(axes.get(ax, 0))
            earned[ax] += w * cred
            possible[ax] += w

    scores: dict[str, float] = {"evaluated": float(evaluated)}
    tot_earned = sum(earned.values())
    tot_possible = sum(possible.values())
    scores["composite"] = round(100.0 * tot_earned / tot_possible, 2) if tot_possible > 0 else 0.0
    for ax in CAPABILITY_AXES:
        scores[ax] = round(100.0 * earned[ax] / possible[ax], 2) if possible[ax] > 0 else 0.0

    return scores, credits, milestones


def score_online_eval_mastery(eval_metrics: dict[str, Any]) -> tuple[float, int, int]:
    """Return `(composite_mastery_pct, passing_good_probes, evaluated_probes)` for a `Trainer` eval dict."""
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    translations: dict[str, str] = {}

    def _collect(direction: str, src: str, hyp: str) -> None:
        if not src or src in _SUPERSEDED_PROMPT_SRCS:
            return
        pair = (direction, src)
        if pair not in seen:
            seen.add(pair)
            pairs.append(pair)
        translations[f"{direction}::{src}"] = hyp

    for sample_key, direction in (("sample_da_en", "da->en"), ("sample_en_da", "en->da")):
        s_obj = eval_metrics.get(sample_key)
        if isinstance(s_obj, dict) and s_obj.get("src") and "hyp" in s_obj:
            _collect(direction, str(s_obj["src"]), str(s_obj["hyp"]))

    for c_obj in eval_metrics.get("canaries", []):
        if (
            isinstance(c_obj, dict)
            and c_obj.get("dir") in ("da->en", "en->da")
            and c_obj.get("src")
            and "hyp" in c_obj
        ):
            _collect(str(c_obj["dir"]), str(c_obj["src"]), str(c_obj["hyp"]))

    if not pairs:
        return 0.0, 0, 0
    prompts = [_classify_prompt(d, s, idx) for idx, (d, s) in enumerate(pairs)]
    scores, _credits, milestones = compute_axis_scores(prompts, translations)
    good_probes = sum(
        1 for p in prompts if any(b.get("kind") == "good" for b in milestones.get(p.key, []))
    )
    return float(scores.get("composite", 0.0)), good_probes, int(scores.get("evaluated", 0))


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
    if getattr(o, "muon_fp64", False):
        k_st = getattr(o, "muon_fp64_stages", None)
        if k_st is None:
            fp64_tag = ",fp64"
        else:
            sq_tag = "sq" if getattr(o, "muon_fp64_square_only", True) else ""
            fp64_tag = f",fp64@{k_st}{sq_tag}+fp32"
    else:
        fp64_tag = ""
    ortho = (
        "torch.Muon"
        if o.muon_backend == "torch"
        else f"{o.muon_ortho}({o.muon_ns_steps}{fp64_tag})"
    )
    parts = [ortho, f"lr={o.muon_lr:g}"]
    if abs(o.muon_momentum - 0.95) > 1e-6:
        parts.append(f"μ={o.muon_momentum:g}")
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
    if getattr(o, "muon_equipartition", False):
        parts.append("equipartition")
    if getattr(o, "muon_subspace_torch", False):
        rms_sfx = ",rms" if getattr(o, "muon_torch_normalize_rms", False) else ""
        cc_sfx = ",1-c" if getattr(o, "muon_torch_carnot_coupled", False) else ""
        if getattr(o, "muon_torch_trace_norm", False):
            parts.append(
                f"subspace_torch(trace,a={o.muon_torch_alpha:g},b={o.muon_torch_beta:g}{rms_sfx}{cc_sfx})"
            )
        else:
            parts.append(
                f"subspace_torch(s={o.muon_torch_simmer:g},g={o.muon_torch_gain:g},b={o.muon_torch_beta:g}{rms_sfx}{cc_sfx})"
            )
    if abs(o.adamw_lr - 0.0006) > 1e-9 or abs(o.adamw_weight_decay - 0.01) > 1e-9:
        aw_tag = f"adamw={o.adamw_lr:g}"
        if abs(o.adamw_weight_decay - 0.01) > 1e-9:
            aw_tag += f"(wd={o.adamw_weight_decay:g})"
        parts.append(aw_tag)
    if o.scheduler == "wsd_power":
        parts.append(f"wsd_power(p={o.wsd_power:g},d={o.decay_ratio:g},min={o.min_lr_ratio:g})")
    elif o.scheduler == "wsd_hybrid":
        parts.append(
            f"wsd_hybrid(k={o.hybrid_knee_ratio:g}@{o.hybrid_knee_lr_ratio:g},d={o.decay_ratio:g},min={o.min_lr_ratio:g})"
        )
    elif o.scheduler == "constant":
        parts.append("constant(no_decay)")
    elif o.scheduler == "inv_sqrt":
        p_tag = f",p={o.inv_sqrt_power:g}" if abs(o.inv_sqrt_power - 0.5) > 1e-9 else ""
        m_tag = f",min={o.min_lr_ratio:g}" if o.min_lr_ratio > 0.0 else ""
        parts.append(f"inv_sqrt(tau={o.inv_sqrt_tau:g}{p_tag}{m_tag})")
    elif o.scheduler != "wsd" or o.decay_ratio != 0.2 or o.min_lr_ratio != 0.1:
        parts.append(f"{o.scheduler}(d={o.decay_ratio:g},min={o.min_lr_ratio:g})")
    if (
        o.adamw_scheduler is not None
        or o.adamw_wsd_power is not None
        or o.adamw_decay_ratio is not None
        or o.adamw_min_lr_ratio is not None
    ):
        am = o.adamw_scheduler or o.scheduler
        if am == "wsd_power":
            ap = o.adamw_wsd_power if o.adamw_wsd_power is not None else o.wsd_power
            parts.append(f"adamw_sched=wsd_power(p={ap:g})")
        else:
            parts.append(f"adamw_sched={am}")
    if o.cooldown_start_step is not None and o.cooldown_start_mult is not None:
        parts.append(f"cooldown({o.cooldown_start_step}@{o.cooldown_start_mult:g})")
    if o.reheat_start_step is not None and (
        o.muon_reheat_warmup_steps > 0
        or o.adamw_reheat_warmup_steps > 0
        or o.precharge_zero_lr_steps > 0
    ):
        pre_tag = f"pre={o.precharge_zero_lr_steps}," if o.precharge_zero_lr_steps > 0 else ""
        parts.append(
            f"reheat@{o.reheat_start_step}({pre_tag}muon_w={o.muon_reheat_warmup_steps},adamw_w={o.adamw_reheat_warmup_steps})"
        )
    if o.muon_tikhonov_gate > 0.0:
        parts.append(f"tikh_gate={o.muon_tikhonov_gate:g}")
    if o.muon_coherence_gamma > 0.0:
        parts.append(f"coh_gamma={o.muon_coherence_gamma:g}(min={o.muon_coherence_min_mult:g})")
    if o.crystal_anchor_wd > 0.0:
        parts.append(f"crystal_wd={o.crystal_anchor_wd:g}")
    if o.svd_lock_rank_ratio > 0.0:
        parts.append(f"svd_lock={o.svd_lock_rank_ratio:g}")
    t = cfg.training
    if t.self_distill_kl_weight > 0.0:
        parts.append(f"kl={t.self_distill_kl_weight:g}")
    if t.zpd_surprise_curriculum:
        parts.append("zpd")
    if getattr(t, "muon_focus_sampling", False):
        parts.append(f"muon_focus(b={t.muon_focus_boost:g},ef={t.muon_focus_easy_floor:g})")
    if t.secant_extrapolation != 0.0 and t.secant_prev_checkpoint:
        parts.append(f"secant={t.secant_extrapolation:+g}")
    if t.ema_shadow_decay > 0.0:
        parts.append(f"ema={t.ema_shadow_decay:g}(pull={t.ema_elastic_pull:g})")
    if t.homeostatic_muon_norm > 0.0 or t.homeostatic_adamw_norm > 0.0:
        parts.append(
            f"homeo(W<={t.homeostatic_muon_norm:g},E<={t.homeostatic_adamw_norm:g})"
        )
    if t.carnot_control:
        p_sfx = (
            f",p={t.carnot_muon_phase2_power:g}/{t.carnot_adamw_phase2_power:g}"
            if (abs(t.carnot_muon_phase2_power - 1.0) > 1e-6 or abs(t.carnot_adamw_phase2_power - 1.0) > 1e-6)
            else ""
        )
        mon_sfx = f",mon={t.carnot_monitor_pairs}p" if t.carnot_monitor_pairs > 0 else ""
        parts.append(
            f"carnot({t.carnot_gap_min:g}..{t.carnot_gap_max:g},knee={t.carnot_muon_knee_mult:g}{p_sfx}{mon_sfx})"
        )
    if abs(t.label_smoothing - 0.1) > 1e-6:
        parts.append(f"ls={t.label_smoothing:g}")
    m = cfg.model
    if abs(m.dropout - 0.1) > 1e-6:
        parts.append(f"drop={m.dropout:g}")
    if m.d_model != 512 or m.n_encoder_layers != 6 or m.n_decoder_layers != 6 or m.n_kv_heads is not None:
        gqa_sfx = f",kv={m.n_kv_heads}" if m.n_kv_heads is not None else ""
        parts.append(f"arch={m.n_encoder_layers}+{m.n_decoder_layers}x{m.d_model}{gqa_sfx}")
    if m.encoder_loops > 1:
        parts.append(f"enc_loops={m.encoder_loops}({m.effective_encoder_layers}E_eff)")
    if m.decoder_loops > 1:
        parts.append(f"dec_loops={m.decoder_loops}({m.effective_decoder_layers}D_eff)")
    enc_ffn_t = m.effective_encoder_ffn_type
    dec_ffn_t = m.effective_decoder_ffn_type
    enc_dff = m.effective_encoder_d_ff
    dec_dff = m.effective_decoder_d_ff
    if enc_ffn_t != dec_ffn_t or enc_dff != dec_dff:
        parts.append(f"asym_ffn(E:{enc_ffn_t}-{enc_dff},D:{dec_ffn_t}-{dec_dff})")
    elif enc_ffn_t != "swiglu":
        parts.append(f"ffn={enc_ffn_t}")
    if not cfg.data.extra_datasets and cfg.data.dataset_name == "Helsinki-NLP/opus-100":
        parts.append("opus100")
    return ", ".join(parts)


def _extract_run_feature_tags(
    cfg: PolyglotConfig | None,
    *,
    first_eval_step: int | None = None,
) -> list[dict[str, str]]:
    """Extract concise semantic feature badges for non-standard flags active in `cfg`.

    Baseline reference is the standard 60M augmented SwiGLU Transformer (`polar_express(8)`,
    `normuon`, `mu=0.95`, `ls=0.10`, `dropout=0.10`, `32k` tok/batch) so ordinary baseline runs
    stay uncluttered while experimental levers, objectives, and continuations stand out at a glance.
    """
    if cfg is None:
        return []
    tags: list[dict[str, str]] = []
    o = cfg.optim
    t = cfg.training
    m = cfg.model
    d = cfg.data

    def _add(label: str, tone: str, tip: str) -> None:
        tags.append({"label": label, "tone": tone, "tip": tip})

    # 1. Continuation / branching / cooldown / reheat provenance
    branch_step: int | None = None
    if o.cooldown_start_step is not None and o.cooldown_start_mult is not None:
        _add(
            f"Cooldown @{o.cooldown_start_step // 1000}k (m0={o.cooldown_start_mult:g})",
            "warn",
            f"Linear cooldown probe starting at step {o.cooldown_start_step:,} from multiplier {o.cooldown_start_mult:g}",
        )
        branch_step = o.cooldown_start_step
    elif o.reheat_start_step is not None and o.reheat_start_step > 0:
        _add(
            f"Reheat @{o.reheat_start_step // 1000}k",
            "warn",
            f"Resumed/reheated at step {o.reheat_start_step:,} (Muon warmup={o.muon_reheat_warmup_steps}, AdamW warmup={o.adamw_reheat_warmup_steps})",
        )
        branch_step = o.reheat_start_step
    if first_eval_step is not None and first_eval_step >= 5_000 and branch_step is None:
        est_origin = max(0, first_eval_step - max(1, t.eval_every))
        _add(
            f"Branched @{est_origin // 1000}k",
            "warn",
            f"Branched from parent checkpoint around step {est_origin:,} (first eval at {first_eval_step:,})",
        )

    # 2. Closed-loop / horizon-free / decoupled scheduling features
    if t.carnot_control:
        p_badge = (
            f", p={t.carnot_muon_phase2_power:g}/{t.carnot_adamw_phase2_power:g}"
            if (abs(t.carnot_muon_phase2_power - 1.0) > 1e-6 or abs(t.carnot_adamw_phase2_power - 1.0) > 1e-6)
            else ""
        )
        _add(
            f"Carnot [{t.carnot_gap_min:g}..{t.carnot_gap_max:g}, k={t.carnot_muon_knee_mult:g}{p_badge}]",
            "good",
            "Real-time closed-loop Carnot thermal-gap (live - shadow) controller",
        )
        if t.carnot_monitor_pairs > 0:
            _add(
                f"0-VAL TrainMon ({t.carnot_monitor_pairs}p)",
                "good",
                f"Carnot driven strictly from {t.carnot_monitor_pairs:,} gradient-excluded training monitor pairs (0.00 bits of VAL feedback)",
            )
    elif o.scheduler == "constant":
        _add(
            "Constant LR (no decay)",
            "good",
            "Horizon-free constant learning rate after warmup (zero max_steps schedule dependence)",
        )
    elif o.scheduler == "inv_sqrt":
        m_sfx = f", min={o.min_lr_ratio:g}" if o.min_lr_ratio > 0 else ""
        _add(
            f"inv_sqrt (τ={o.inv_sqrt_tau:g}{m_sfx})",
            "good",
            "Horizon-free inverse-square-root anytime cooling (zero max_steps dependence)",
        )
    elif o.scheduler == "wsd_hybrid":
        _add(
            f"Hybrid Quad→Lin ({o.hybrid_knee_ratio:g}@{o.hybrid_knee_lr_ratio:g})",
            "info",
            "C1 two-regime quadratic-to-linear hybrid Decay-to-Zero schedule",
        )
    elif o.scheduler == "wsd_quad":
        _add("Quadratic D2Z", "info", "Quadratic (1 - p)^2 Decay-to-Zero schedule")
    elif o.scheduler == "wsd_power":
        _add(f"Power D2Z (p={o.wsd_power:g})", "info", f"Power-law (1 - p)^{o.wsd_power:g} schedule")

    if (
        o.adamw_scheduler is not None
        or o.adamw_wsd_power is not None
        or o.adamw_decay_ratio is not None
        or o.adamw_min_lr_ratio is not None
    ):
        am = o.adamw_scheduler or o.scheduler
        _add(
            f"Decoupled AdamW ({am})",
            "warn",
            f"AdamW follows a separate schedule ({am}) from Muon ({o.scheduler})",
        )

    # 3. Objective, label smoothing & curriculum features
    if abs(t.label_smoothing) <= 1e-9:
        _add(
            "LS = 0 (unsmoothed)",
            "warn",
            "Zero label smoothing: pure maximum-likelihood cross-entropy (standard baseline is 0.10)",
        )
    elif abs(t.label_smoothing - 0.1) > 1e-6:
        _add(
            f"LS = {t.label_smoothing:g}",
            "info",
            f"Non-standard label smoothing {t.label_smoothing:g} (proper-scoring temperature centering; baseline is 0.10)",
        )
    if t.zpd_surprise_curriculum:
        _add(
            "ZPD Curriculum",
            "good",
            "Zone-of-Proximal-Development token surprise reweighting [0.35, 3.8] nats",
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
    if t.self_distill_kl_weight > 0.0:
        _add(
            f"Self-KL {t.self_distill_kl_weight:g}",
            "violet",
            f"Frozen crystal teacher KL memory blend (weight={t.self_distill_kl_weight:g})",
        )
    if getattr(t, "antiskip_lambda", 0.0) > 0.0:
        s_k = f"{t.antiskip_steps // 1000}k" if t.antiskip_steps >= 1000 else str(t.antiskip_steps)
        _add(
            f"Anti-Skip λ={t.antiskip_lambda:g}→0@{s_k}",
            "good",
            f"Epoch-1 lookahead-skip & premature-termination unlikelihood (λ={t.antiskip_lambda:g} annealed linearly to 0 over {t.antiskip_steps:,} steps)",
        )

    # 4. Shadow crystal, homeostatic & weight-space programming features
    if t.ema_shadow_decay > 0.0:
        sync_lbl = (
            f"→{t.ema_max_decay:g}@p={t.ema_action_sync_power:g}"
            if getattr(t, "ema_action_sync_power", 0.0) > 0.0
            else ""
        )
        _add(
            f"EMA {t.ema_shadow_decay:g}{sync_lbl} (pull={t.ema_elastic_pull:g})",
            "violet",
            "FP32 Neocortical EMA Shadow Crystal with Moving-Belay elastic restoring pull (and optional ODE-time action sync)",
        )
    if t.homeostatic_muon_norm > 0.0 or t.homeostatic_adamw_norm > 0.0:
        _add(
            f"Homeo W≤{t.homeostatic_muon_norm:g} E≤{t.homeostatic_adamw_norm:g}",
            "info",
            "Homeostatic Sphere-Cap WD: zero origin decay inside target Frobenius sphere, smooth elastic wall outside",
        )
    elif o.muon_wd_schedule == "coupled_lr":
        iso_lbl = f"iso≥{o.muon_wd_min_ratio:g}" if o.muon_wd_min_ratio > 0 else "iso-radius"
        _add(
            f"Coupled WD ({iso_lbl})",
            "info",
            "Muon weight decay scales with LR multiplier to control late container compression",
        )
    elif o.muon_weight_decay == 0.0 and o.adamw_weight_decay == 0.0:
        _add("Zero Origin WD", "muted", "Origin weight decay disabled on both Muon and AdamW")

    if o.muon_cautious_wd:
        _add("Cautious WD", "info", "Sign-aligned cautious weight decay on Muon")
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
    if o.muon_tikhonov_gate > 0.0:
        _add(
            f"Tikhonov {o.muon_tikhonov_gate:g}",
            "info",
            "Marchenko-Pastur singular-value noise gate inside Polar Express",
        )
    if o.muon_coherence_gamma > 0.0:
        _add(
            f"Coherence γ={o.muon_coherence_gamma:g}",
            "info",
            f"Per-matrix Brownian-floor gradient coherence gate (floor={o.muon_coherence_min_mult:g})",
        )
    if t.secant_extrapolation != 0.0 and t.secant_prev_checkpoint:
        _add(
            f"Valley-Secant {t.secant_extrapolation:+g}",
            "good",
            "Weight-space valley-secant extrapolation W_0 + γ(W_0 - W_prev) on startup",
        )
    if o.crystal_anchor_wd > 0.0:
        _add(
            f"Crystal Spring {o.crystal_anchor_wd:g}",
            "info",
            "Positional elastic restoring spring toward resumed parent crystal W_0",
        )
    if o.svd_lock_rank_ratio > 0.0:
        _add(
            f"SVD-Lock {o.svd_lock_rank_ratio * 100:g}%",
            "violet",
            f"In-situ top {o.svd_lock_rank_ratio * 100:g}% singular subspace locked to exact parent crystal core",
        )
    if o.precharge_zero_lr_steps > 0 or o.reset_momentum_on_resume:
        p_bits = []
        if o.precharge_zero_lr_steps > 0:
            p_bits.append(f"Precharge {o.precharge_zero_lr_steps}")
        if o.reset_momentum_on_resume:
            p_bits.append("Reset Mom")
        _add(" + ".join(p_bits), "muted", "Zero-LR momentum buffer precharging / reset upon resume")

    # 5. Precision, orthogonalizer, momentum & corpus/architecture non-defaults
    if getattr(o, "muon_fp64", False):
        k_st = getattr(o, "muon_fp64_stages", None)
        sq = "sq" if getattr(o, "muon_fp64_square_only", True) else ""
        fp_lbl = "FP64 Muon" if k_st is None else f"FP64@{k_st}{sq}+FP32"
        _add(fp_lbl, "violet", "High-precision IEEE-754 float64 Polar Express orthogonalization")
    if o.muon_backend == "torch":
        _add("torch.optim.Muon", "muted", "PyTorch native Muon backend")
    elif o.muon_ortho == "newton_schulz":
        _add(f"Newton-Schulz({o.muon_ns_steps})", "muted", "Classic quintic Newton-Schulz orthogonalizer")
    elif o.muon_ns_steps != 8:
        _add(
            f"Polar Express({o.muon_ns_steps})",
            "info",
            f"Non-default {o.muon_ns_steps}-stage Polar Express schedule (standard is 8)",
        )
    if not o.muon_normuon:
        _add("No NorMuon", "muted", "Neuron-wise second-moment normalization (NorMuon) disabled")
    if abs(o.muon_momentum - 0.95) > 1e-6:
        _add(f"Muon μ={o.muon_momentum:g}", "muted", f"Non-default Muon momentum {o.muon_momentum:g} (standard is 0.95)")

    if not d.extra_datasets and d.dataset_name == "Helsinki-NLP/opus-100":
        _add("OPUS-100 Only (890k)", "warn", "Baseline OPUS-100 corpus without the 5 extra multi-domain datasets (11.1M pairs)")
    if d.direction != "both":
        _add(f"Dir: {d.direction}", "warn", f"Single translation direction ({d.direction})")
    if abs(m.dropout - 0.1) > 1e-6:
        _add(f"Dropout {m.dropout:g}", "info", f"Non-standard dropout {m.dropout:g} (default is 0.10)")
    if m.d_model != 512 or m.n_encoder_layers != 6 or m.n_decoder_layers != 6 or m.n_kv_heads is not None:
        gqa_lbl = f" GQA({m.n_heads}/{m.n_kv_heads})" if m.n_kv_heads is not None else ""
        _add(
            f"Arch {m.n_encoder_layers}+{m.n_decoder_layers}×{m.d_model}{gqa_lbl}",
            "violet",
            f"Non-default Transformer dimensions (enc={m.n_encoder_layers}, dec={m.n_decoder_layers}, d_model={m.d_model}, d_ff={m.d_ff}, kv_heads={m.effective_kv_heads})",
        )
    if m.encoder_loops > 1:
        _add(
            f"Looped Enc {m.encoder_loops}× ({m.effective_encoder_layers}E_eff)",
            "violet",
            f"Recursive inner-encoder core looped {m.encoder_loops}× with untied per-pass norms ({m.effective_encoder_layers} effective encoder layers, +0% decode cost)",
        )
    if m.decoder_loops > 1:
        _add(
            f"Looped Dec {m.decoder_loops}× ({m.effective_decoder_layers}D_eff)",
            "violet",
            f"Recursive inner-decoder core looped {m.decoder_loops}× with untied per-pass norms & per-pass KV caches ({m.effective_decoder_layers} effective decoder layers, +0% 2D params)",
        )
    enc_ffn_t = m.effective_encoder_ffn_type
    dec_ffn_t = m.effective_decoder_ffn_type
    enc_dff = m.effective_encoder_d_ff
    dec_dff = m.effective_decoder_d_ff
    if enc_ffn_t != dec_ffn_t or enc_dff != dec_dff:
        _add(
            f"AsymFFN(E:{enc_ffn_t}-{enc_dff}, D:{dec_ffn_t}-{dec_dff})",
            "violet",
            (
                f"Asymmetric Encoder/Decoder FFN: Encoder uses {enc_ffn_t} (d_ff={enc_dff}), "
                f"Decoder uses {dec_ffn_t} (d_ff={dec_dff})"
            ),
        )
    elif enc_ffn_t != "swiglu":
        _add(f"FFN: {enc_ffn_t}", "violet", f"Non-default FFN activation ({enc_ffn_t})")
    eff_toks = t.max_tokens_per_batch * max(1, t.grad_accum_steps)
    if eff_toks != 32_768:
        _add(f"Batch {eff_toks // 1024}k tok", "muted", f"Non-default effective token budget ({eff_toks:,} tokens/step)")

    return tags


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
    cache_path = run_dir / _BACKFILL_CACHE_FILENAME

    audit = RunDataAudit(
        has_config_yaml=cfg_path.exists(),
        has_metrics_jsonl=metrics_path.exists(),
        has_cache_file=cache_path.exists(),
    )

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
                    audit.metrics_train_rows += 1
                    latest_train_step = max(latest_train_step, step)
                    if "epoch" in row and row["epoch"] is not None:
                        train_epochs_by_step[step] = int(row["epoch"])
                    tps = float(row.get("tok_per_sec", 0.0))
                    if step > 100 and tps > 50_000:
                        tok_rates.append(tps)
                elif rtype == "eval":
                    audit.metrics_eval_rows += 1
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

                    audit._online_keys_by_step[step] = set(translations.keys())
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
    best_da_en_bleu_step: int | None = None
    best_en_da_bleu_step: int | None = None
    best_mean_bleu: float | None = None
    best_mean_bleu_step: int | None = None

    for step, rec in sorted(evals_by_step.items()):
        if rec.val_loss > 0.0 and (best_val_loss is None or rec.val_loss < best_val_loss):
            best_val_loss = rec.val_loss
            best_step = step
        if rec.da_en_bleu is not None and (best_da_en_bleu is None or rec.da_en_bleu > best_da_en_bleu):
            best_da_en_bleu = rec.da_en_bleu
            best_da_en_bleu_step = step
        if rec.en_da_bleu is not None and (best_en_da_bleu is None or rec.en_da_bleu > best_en_da_bleu):
            best_en_da_bleu = rec.en_da_bleu
            best_en_da_bleu_step = step
        if rec.da_en_bleu is not None and rec.en_da_bleu is not None:
            m_bleu = round(0.5 * (rec.da_en_bleu + rec.en_da_bleu), 3)
            if best_mean_bleu is None or m_bleu > best_mean_bleu:
                best_mean_bleu = m_bleu
                best_mean_bleu_step = step

    mean_tps = (sum(tok_rates) / len(tok_rates)) if tok_rates else 0.0
    first_ev_step = min(evals_by_step.keys()) if evals_by_step else None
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
        best_da_en_bleu_step=best_da_en_bleu_step,
        best_en_da_bleu_step=best_en_da_bleu_step,
        best_mean_bleu=best_mean_bleu,
        best_mean_bleu_step=best_mean_bleu_step,
        steps_per_epoch=round(steps_per_epoch, 1) if steps_per_epoch else None,
        latest_epoch=latest_epoch,
        max_epochs=max_epochs,
        default_visible=(run_dir.name not in _SUPERSEDED_RUN_NAMES),
        group=_classify_run_group(run_dir.name, max_steps),
        feature_tags=_extract_run_feature_tags(cfg, first_eval_step=first_ev_step),
        evals=dict(sorted(evals_by_step.items())),
        data_audit=audit,
    )
    return summary, cfg, discovered_prompts


def _discover_step_checkpoints_for_run(
    run: RunSummary,
    archive_dir: Path | None,
) -> tuple[list[Path], int, int]:
    """Return `(merged_sorted_step_ckpts, n_local, n_archive)` safely without opening `.pt` files."""
    step_ckpt_map: dict[str, Path] = {}
    n_archive = 0
    n_local = 0
    if archive_dir is not None:
        try:
            arch_run = archive_dir / run.name
            if arch_run.exists():
                for p in sorted(arch_run.glob("step_*.pt")):
                    step_ckpt_map[p.name] = p
                    n_archive += 1
        except OSError:
            pass
    try:
        for p in sorted(run.run_dir.glob("step_*.pt")):
            step_ckpt_map[p.name] = p
            n_local += 1
    except OSError:
        pass
    return [step_ckpt_map[k] for k in sorted(step_ckpt_map)], n_local, n_archive


def _finalize_run_data_audit(
    run: RunSummary,
    prompts: list[CanaryPrompt],
    archive_dir: Path | None,
) -> None:
    """Compute canonical online vs. cached vs. pending-backfill coverage metrics for `--verbose`."""
    audit = run.data_audit
    audit.has_cache_file = (run.run_dir / _BACKFILL_CACHE_FILENAME).exists()
    canon_keys = {p.key for p in prompts}

    online_counts: list[int] = []
    online_total = 0
    cached_steps = 0
    cached_pairs = 0
    full_steps = 0

    for step, rec in run.evals.items():
        online_set = audit._online_keys_by_step.get(step, set()) & canon_keys
        present_set = set(rec.translations.keys()) & canon_keys
        extra_cached = present_set - online_set
        online_counts.append(len(online_set))
        online_total += len(online_set)
        if extra_cached:
            cached_steps += 1
            cached_pairs += len(extra_cached)
        if len(present_set) == len(canon_keys) and canon_keys:
            full_steps += 1

    audit.online_min_prompts = min(online_counts) if online_counts else 0
    audit.online_max_prompts = max(online_counts) if online_counts else 0
    audit.online_prompt_pairs = online_total
    audit.cached_greedy_steps = cached_steps
    audit.cached_greedy_pairs = cached_pairs
    audit.full_eval_steps = full_steps

    step_ckpts, n_local, n_archive = _discover_step_checkpoints_for_run(run, archive_dir)
    audit.local_step_ckpts = n_local
    audit.archive_step_ckpts = n_archive
    audit.total_step_ckpts = len(step_ckpts)

    # Map every step that has a recoverable `.pt` file on disk (`step_XXXXXX.pt` or `best.pt`/`latest.pt`)
    recoverable_steps: set[int] = set()
    for sckpt in step_ckpts:
        m_step = _STEP_CKPT_RE.match(sckpt.name)
        if m_step is not None:
            recoverable_steps.add(int(m_step.group(1)))
    for sc in run.saved_checkpoints:
        if sc.step > 0:
            recoverable_steps.add(sc.step)
    if not run.saved_checkpoints:
        # Even with `--no-eval-saved`, peek at `backfill_cache.json` `saved_beams` for known `best.pt` steps
        bcache = _load_backfill_cache(run.run_dir).get("saved_beams", {})
        for ckpt_name in ("best.pt", "latest.pt"):
            ckpt_file = run.run_dir / ckpt_name
            try:
                st = ckpt_file.stat()
            except OSError:
                continue
            prefix = f"{ckpt_name}::{st.st_mtime_ns}::{st.st_size}::"
            for bkey, bval in bcache.items():
                if bkey.startswith(prefix) and isinstance(bval, dict) and bval.get("step"):
                    recoverable_steps.add(int(bval["step"]))
                    break

    pending_ckpts = 0
    pending_prompts = 0
    unarchived_incomplete = 0

    all_candidate_steps = set(run.evals.keys()) | recoverable_steps
    for step in sorted(all_candidate_steps):
        rec = run.evals.get(step)
        present_count = len(set(rec.translations.keys()) & canon_keys) if rec is not None else 0
        missing_count = max(0, len(canon_keys) - present_count)
        if missing_count == 0:
            continue
        if step in recoverable_steps:
            pending_ckpts += 1
            pending_prompts += missing_count
        elif rec is not None:
            unarchived_incomplete += 1

    audit.pending_backfill_ckpts = pending_ckpts
    audit.pending_backfill_prompts = pending_prompts
    audit.unarchived_incomplete_steps = unarchived_incomplete


def _evaluate_saved_checkpoints_for_run(
    run: RunSummary,
    prompts: list[CanaryPrompt],
    *,
    eval_saved: bool = True,
    backfill: bool = False,
    beams: int,
    device_spec: str,
    archive_dir: Path | None = _UNSET_ARCHIVE_DIR,
    verbose_log: Callable[[str], None] | None = None,
) -> None:
    """Evaluate `best.pt` / `latest.pt` (if `eval_saved`) and optionally backfill `step_*.pt` (if `backfill`)."""
    if archive_dir is _UNSET_ARCHIVE_DIR:
        archive_dir = resolve_default_seq2seq_archive_dir()
    if not prompts or (not eval_saved and not backfill):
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

    step_ckpts: list[Path] = []
    if backfill:
        step_ckpts, _, _ = _discover_step_checkpoints_for_run(run, archive_dir)

    named_ckpts = (
        [
            p
            for name in ("best.pt", "best_mastery.pt", "best_bleu.pt", "latest.pt")
            if (p := run.run_dir / name).exists()
        ]
        if eval_saved
        else []
    )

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

    try:
        _libc: Any = ctypes.CDLL("libc.so.6")
    except OSError:
        _libc = None

    def _trim_glibc_heap() -> None:
        """Return freed multi-megabyte tensor arenas to the OS after each checkpoint unload."""
        if _libc is not None:
            try:
                _libc.malloc_trim(0)
            except (OSError, AttributeError):
                pass

    def _rss_tag() -> str:
        try:
            for ln in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
                if ln.startswith("VmRSS:"):
                    mb = int(ln.split()[1]) / 1024.0
                    return f" [dim]\\[RSS={mb:,.0f}M][/dim]"
        except OSError:
            pass
        return ""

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
        del translator, model, tokenizer, cfg
        gc.collect()
        _trim_glibc_heap()
        return out, meta

    def _fmt_missing(missing: list[CanaryPrompt]) -> str:
        total = len(prompts)
        if len(missing) >= total:
            return f"{len(missing)}/{total} missing prompts"
        ids = [p.id for p in missing[:4]]
        more = f", +{len(missing) - 4} more" if len(missing) > 4 else ""
        return f"{len(missing)}/{total} missing: {', '.join(ids)}{more}"

    # 1. Evaluate `best.pt`, `best_mastery.pt`, `best_bleu.pt`, and `latest.pt` (deduplicated by inode/step)
    #    so `--backfill` also fills those steps from fast local NVMe SSD before touching USB archive `step_*.pt`
    seen_saved_steps: dict[tuple[int, int], str] = {}
    seen_saved_inodes: dict[tuple[int, int, int], tuple[int, str]] = {}
    for ckpt_path in named_ckpts:
        try:
            st = ckpt_path.stat()
            bcache_key = f"{ckpt_path.name}::{st.st_mtime_ns}::{st.st_size}::{beams}"
        except OSError:
            continue

        inode_key = (st.st_dev, st.st_ino, beams)
        if st.st_ino > 0 and inode_key in seen_saved_inodes:
            dup_step, dup_name = seen_saved_inodes[inode_key]
            run.data_audit.saved_beam_status.append(f"{ckpt_path.name}@{dup_step:,}: ={dup_name}")
            continue

        cached_entry = beam_cache.get(bcache_key)
        if ckpt_path.name != "best.pt":
            known_step = (
                int(cached_entry.get("step", 0))
                if isinstance(cached_entry, dict) and cached_entry.get("step")
                else (
                    run.latest_step
                    if (ckpt_path.name == "latest.pt" and run.latest_step >= run.max_steps > 0)
                    else 0
                )
            )
            if known_step > 0 and (known_step, beams) in seen_saved_steps:
                dup_name = seen_saved_steps[(known_step, beams)]
                run.data_audit.saved_beam_status.append(f"{ckpt_path.name}@{known_step:,}: ={dup_name}")
                continue

        cached_trans: dict[str, str] = (
            dict(cached_entry.get("translations", {}))
            if isinstance(cached_entry, dict)
            else {}
        )
        n_already_cached = sum(1 for p in prompts if p.key in cached_trans)
        missing_beam_prompts = [p for p in prompts if p.key not in cached_trans]

        if missing_beam_prompts or not isinstance(cached_entry, dict):
            to_decode = missing_beam_prompts if cached_trans else prompts
            if verbose_log is not None:
                reason = (
                    f"partial cache {n_already_cached}/{len(prompts)} -> {_fmt_missing(to_decode)}"
                    if cached_trans
                    else f"cache miss -> decoding {len(to_decode)}/{len(prompts)}"
                )
                verbose_log(
                    f"[cyan]  \\[{run.name}][/cyan] ↻ {ckpt_path.name} (beams={beams}, {reason}) on [bold]{device_spec}[/bold]..."
                )
            t0 = time.perf_counter()
            try:
                new_beam_map, meta = _translate_subset(
                    ckpt_path,
                    to_decode,
                    num_beams=beams,
                )
            except Exception as exc:
                if verbose_log is not None:
                    verbose_log(f"[red]  \\[{run.name}] ✗ Failed to decode {ckpt_path.name}: {exc}[/red]")
                continue
            dt_s = time.perf_counter() - t0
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
            if n_already_cached > 0:
                run.data_audit.saved_beam_status.append(
                    f"{ckpt_path.name}@{step:,}: {n_already_cached} cached + {len(to_decode)} decoded ({dt_s:.1f}s)"
                )
            else:
                run.data_audit.saved_beam_status.append(
                    f"{ckpt_path.name}@{step:,}: decoded {len(to_decode)}/{len(prompts)} ({dt_s:.1f}s)"
                )
            if verbose_log is not None:
                verbose_log(
                    f"[green]    ✓[/green] \\[{run.name}] {ckpt_path.name} (s={step:,}, B{beams}) decoded in {dt_s:.2f}s -> cached{_rss_tag()}"
                )
        else:
            step = int(cached_entry.get("step", 0))
            best_val_loss = (
                float(cached_entry["best_val_loss"])
                if cached_entry.get("best_val_loss") is not None
                else None
            )
            run.data_audit.saved_beam_status.append(
                f"{ckpt_path.name}@{step:,}: ✓ cached ({len(prompts)}/{len(prompts)})"
            )
            if verbose_log is not None:
                verbose_log(
                    f"[dim]  \\[{run.name}][/dim] {ckpt_path.name} (s={step:,}, B{beams}): "
                    f"[green]cached[/green] ({len(prompts)}/{len(prompts)} in backfill_cache.json)"
                )

        dedup_key = (step, beams)
        if ckpt_path.name != "best.pt" and dedup_key in seen_saved_steps:
            dup_name = seen_saved_steps[dedup_key]
            run.data_audit.saved_beam_status[-1] = f"{ckpt_path.name}@{step:,}: ={dup_name}"
            continue
        seen_saved_steps[dedup_key] = ckpt_path.name
        if st.st_ino > 0:
            seen_saved_inodes[inode_key] = (step, ckpt_path.name)
        run.saved_checkpoints.append(
            SavedCheckpointResult(
                label=ckpt_path.name,
                step=step,
                beams=beams,
                best_val_loss=best_val_loss,
                translations={p.key: cached_trans[p.key] for p in prompts if p.key in cached_trans},
            )
        )

        # Also backfill greedy translations for that exact step from fast local NVMe SSD when `--backfill` is enabled
        if backfill:
            rec = run.evals.get(step)
            if rec is not None:
                missing_greedy = [p for p in prompts if p.key not in rec.translations]
                if missing_greedy:
                    if beams == 1:
                        g_sub = {p.key: cached_trans[p.key] for p in missing_greedy if p.key in cached_trans}
                    else:
                        if verbose_log is not None:
                            verbose_log(
                                f"[cyan]  \\[{run.name}][/cyan] ↻ Backfilling greedy s={step:,} via local {ckpt_path.name} "
                                f"({_fmt_missing(missing_greedy)})..."
                            )
                        try:
                            g_sub, _ = _translate_subset(ckpt_path, missing_greedy, num_beams=1)
                        except Exception:
                            g_sub = {}
                    step_bucket = greedy_cache.setdefault(str(step), {})
                    added_g = 0
                    for k, v in g_sub.items():
                        if k not in rec.translations:
                            rec.translations[k] = v
                            added_g += 1
                        if step_bucket.get(k) != v:
                            step_bucket[k] = v
                            cache_dirty = True
                    if added_g > 0:
                        run.data_audit.backfilled_ckpts += 1
                        run.data_audit.backfilled_prompt_pairs += added_g

    if cache_dirty:
        _save_backfill_cache(run.run_dir, backfill_cache)
        cache_dirty = False

    # 2. Backfill any remaining missing greedy (`beams=1`) step logs from local or archived `step_*.pt`
    if backfill and step_ckpts:
        pending_step_jobs: list[tuple[Path, list[CanaryPrompt]]] = []
        skipped_complete_ckpts = 0
        for sckpt in step_ckpts:
            m_step = _STEP_CKPT_RE.match(sckpt.name)
            missing_prompts = prompts
            if m_step is not None:
                hint_step = int(m_step.group(1))
                existing = run.evals.get(hint_step)
                if existing is not None:
                    missing_prompts = [p for p in prompts if p.key not in existing.translations]
                    if not missing_prompts:
                        skipped_complete_ckpts += 1
                        continue
            pending_step_jobs.append((sckpt, missing_prompts))

        if verbose_log is not None:
            if not pending_step_jobs:
                verbose_log(
                    f"[dim]  \\[{run.name}][/dim] Backfill scan: all {skipped_complete_ckpts} "
                    f"step_*.pt checkpoint(s) already 100% cached/logged."
                )
            else:
                verbose_log(
                    f"[cyan]  \\[{run.name}][/cyan] Backfill scan: {len(pending_step_jobs)} step_*.pt "
                    f"to decode ({skipped_complete_ckpts} already complete) on [bold]{device_spec}[/bold]"
                )

        for job_idx, (sckpt, missing_prompts) in enumerate(pending_step_jobs, start=1):
            loc_tag = "local" if sckpt.parent == run.run_dir else "archive"
            if verbose_log is not None:
                verbose_log(
                    f"[cyan]    \\[{job_idx}/{len(pending_step_jobs)}][/cyan] ↻ Backfilling "
                    f"{sckpt.name} ({loc_tag}, {_fmt_missing(missing_prompts)}, greedy)..."
                )
            t0 = time.perf_counter()
            try:
                greedy_map, meta = _translate_subset(sckpt, missing_prompts, num_beams=1)
            except Exception as exc:
                if verbose_log is not None:
                    verbose_log(f"[red]    ✗ Failed to backfill {sckpt}: {exc}[/red]")
                continue
            dt_s = time.perf_counter() - t0
            step = int(meta.get("step", 0))
            if step <= 0:
                continue
            rec = run.evals.get(step)
            added_here = 0
            if rec is None:
                run.evals[step] = EvalRecord(
                    step=step,
                    val_loss=float(meta.get("best_val_loss", 0.0)),
                    val_ppl=0.0,
                    translations=dict(greedy_map),
                )
                added_here = len(greedy_map)
            else:
                for k, v in greedy_map.items():
                    if k not in rec.translations:
                        rec.translations[k] = v
                        added_here += 1
            run.data_audit.backfilled_ckpts += 1
            run.data_audit.backfilled_prompt_pairs += added_here
            if verbose_log is not None:
                verbose_log(
                    f"[green]      ✓[/green] {sckpt.name} (s={step:,}): +{added_here} prompts cached in {dt_s:.2f}s{_rss_tag()}"
                )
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

    if cache_dirty:
        _save_backfill_cache(run.run_dir, backfill_cache)


_SUPERSEDED_PROMPT_SRCS: frozenset[str] = frozenset(
    {
        "Don't just stand out in the pouring rain — come inside and hang your wet coat in the hall.",
        "Priserne i hovedstaden er steget støt gennem de seneste fem år, selvom renten blev sat op for et år siden.",
        "Vi bliver nødt til at slå koldt vand i blodet og vente på, at alle tallene er kontrolleret.",
    }
)


def build_comparison_bundle(
    run_dirs: list[Path],
    *,
    eval_saved: bool = True,
    backfill: bool = False,
    beams: int = 4,
    device: str = "cpu",
    archive_dir: Path | None = _UNSET_ARCHIVE_DIR,
    verbose_log: Callable[[str], None] | None = None,
) -> ComparisonBundle:
    """Load run logs, unify canary prompts, optionally evaluate saved `.pt` files, and bundle."""
    if archive_dir is _UNSET_ARCHIVE_DIR:
        archive_dir = resolve_default_seq2seq_archive_dir()
    runs: list[RunSummary] = []
    configs: list[PolyglotConfig | None] = []
    ordered_pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()

    def _add_pair(direction: str, src: str) -> None:
        if src in _SUPERSEDED_PROMPT_SRCS:
            return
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

    if verbose_log is not None:
        arch_status = "disabled"
        if archive_dir is not None:
            try:
                arch_status = "accessible ✓" if archive_dir.exists() else "not found"
            except OSError:
                arch_status = "inaccessible (sandbox/permissions)"
        verbose_log(
            f"[bold cyan]Polyglot Report Verbose Audit[/bold cyan] — "
            f"{len(runs)} run(s), {len(prompts)} canonical prompts | "
            f"eval_saved={eval_saved} (beams={beams}, device={device}) | "
            f"backfill={backfill} | archive={archive_dir} ({arch_status})"
        )

    for run in runs:
        if eval_saved or backfill:
            _evaluate_saved_checkpoints_for_run(
                run,
                prompts,
                eval_saved=eval_saved,
                backfill=backfill,
                beams=beams,
                device_spec=device,
                archive_dir=archive_dir,
                verbose_log=verbose_log,
            )
        _finalize_run_data_audit(run, prompts, archive_dir)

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
        b_da_en = (
            f"{r.best_da_en_bleu:.2f} (`@{r.best_da_en_bleu_step // 1000}k`)"
            if (r.best_da_en_bleu is not None and r.best_da_en_bleu_step)
            else (f"{r.best_da_en_bleu:.2f}" if r.best_da_en_bleu is not None else "—")
        )
        b_en_da = (
            f"{r.best_en_da_bleu:.2f} (`@{r.best_en_da_bleu_step // 1000}k`)"
            if (r.best_en_da_bleu is not None and r.best_en_da_bleu_step)
            else (f"{r.best_en_da_bleu:.2f}" if r.best_en_da_bleu is not None else "—")
        )
        tps = f"{r.mean_tok_per_sec:,.0f} tok/s" if r.mean_tok_per_sec > 0 else "—"
        lines.append(
            f"| **`{r.name}`** | `{_md_escape(r.optimizer_desc)}` | "
            f"`{r.latest_step:,} / {r.max_steps:,}` ({pct:.0f}%) | {ep_str} | {tps} | "
            f"{best_nll} | {b_da_en} | {b_en_da} |"
        )
    lines.append("")

    # 1b. 5-Axis Linguistic & Reasoning Capability Leaderboard (on saved best.pt / latest eval)
    lines.append("## 1b. 5-Axis Linguistic & Reasoning Capability Profile")
    lines.append("")
    lines.append(
        "| Run | Source | Composite Mastery | Semantic | Syntactic | Pragmatic | Lexical / Idioms | Morphology | Probes `✓` |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in bundle.runs:
        best_sc = next((sc for sc in r.saved_checkpoints if sc.label == "best.pt"), None)
        if best_sc is None and r.saved_checkpoints:
            best_sc = r.saved_checkpoints[0]
        if best_sc is not None and best_sc.translations:
            src_lbl = f"`{best_sc.label}` (`B{best_sc.beams}`)"
            trans_src = best_sc.translations
        elif r.evals:
            last_s = max(r.evals)
            src_lbl = f"`s={last_s:,}` (`G`)"
            trans_src = r.evals[last_s].translations
        else:
            continue
        ax_scores, creds, _ms = compute_axis_scores(bundle.prompts, trans_src)
        n_good = sum(1 for c in creds.values() if c >= 1.0)
        n_ev = int(ax_scores["evaluated"])
        lines.append(
            f"| **`{r.name}`** | {src_lbl} | **{ax_scores['composite']:.1f}%** | "
            f"{ax_scores['semantic']:.1f}% | {ax_scores['syntactic']:.1f}% | "
            f"{ax_scores['pragmatic']:.1f}% | {ax_scores['lexical']:.1f}% | "
            f"{ax_scores['morphology']:.1f}% | `{n_good}/{n_ev}` |"
        )
    lines.append("")

    # 2. Saved Checkpoint Beam-Search Head-to-Head (`best.pt` / `latest.pt`)
    any_saved = any(r.saved_checkpoints for r in bundle.runs)
    if any_saved:
        lines.append("## 2. Saved Checkpoints Head-to-Head (Beam Search)")
        lines.append("")
        col_specs: list[tuple[str, SavedCheckpointResult]] = []
        for r in bundle.runs:
            for sc in r.saved_checkpoints:
                col_specs.append((f"`{r.name}/{sc.label}` (`s={sc.step:,}`, `beams={sc.beams}`)", sc))

        header = "| Prompt | Source | " + " | ".join(lbl for lbl, _ in col_specs) + " |"
        sep = "| :--- | :--- | " + " | ".join(":---" for _ in col_specs) + " |"
        lines.append(header)
        lines.append(sep)
        for p in bundle.prompts:
            cells = []
            for _, sc in col_specs:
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
        lines.append(f"- **Direction**: `{p.direction}` (`{p.category}`)")
        lines.append(f"- **Source**: `{p.src}`")
        if p.reference:
            lines.append(f"- **Reference**: `{p.reference}`")
        if p.axes:
            axes_str = ", ".join(f"`{ax}={p.axes.get(ax, 0)}/5`" for ax in CAPABILITY_AXES)
            lines.append(f"- **5-Axis Load**: {axes_str}")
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
            "reference": p.reference,
            "note": p.note,
            "category": p.category,
            "axes": p.axes,
        }
        for p in bundle.prompts
    ]
    runs_json = []
    for r in bundle.runs:
        evals_json: dict[str, Any] = {}
        for step, rec in r.evals.items():
            ax_scores, credits_map, milestones_map = compute_axis_scores(
                bundle.prompts, rec.translations
            )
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
                "credits": credits_map,
                "axisScores": ax_scores,
            }

        saved_json = []
        for sc in r.saved_checkpoints:
            saved_ax_scores, saved_credits, saved_milestones = compute_axis_scores(
                bundle.prompts, sc.translations
            )
            saved_json.append(
                {
                    "label": sc.label,
                    "step": sc.step,
                    "beams": sc.beams,
                    "bestValLoss": sc.best_val_loss,
                    "translations": sc.translations,
                    "milestones": saved_milestones,
                    "credits": saved_credits,
                    "axisScores": saved_ax_scores,
                }
            )

        def _count_good_badges(ms_map: dict[str, list[dict[str, str]]]) -> int:
            return sum(
                1
                for p in bundle.prompts
                if any(b.get("kind") == "good" for b in ms_map.get(p.key, []))
            )

        best_sc = next((s for s in saved_json if s["label"] == "best.pt"), None)
        if best_sc is None and saved_json:
            best_sc = saved_json[0]
        if best_sc is not None:
            summary_axis_scores = best_sc["axisScores"]
            nll_best_good_probes = _count_good_badges(best_sc["milestones"])
            nll_best_tag = f"@{int(best_sc['step']) // 1000}k B{best_sc['beams']}"
        elif r.best_eval_step is not None and str(r.best_eval_step) in evals_json:
            ev_best = evals_json[str(r.best_eval_step)]
            summary_axis_scores = ev_best["axisScores"]
            nll_best_good_probes = _count_good_badges(ev_best["milestones"])
            nll_best_tag = f"@{int(r.best_eval_step) // 1000}k"
        elif evals_json:
            latest_key = str(max(int(k) for k in evals_json))
            summary_axis_scores = evals_json[latest_key]["axisScores"]
            nll_best_good_probes = _count_good_badges(evals_json[latest_key]["milestones"])
            nll_best_tag = f"@{int(latest_key) // 1000}k"
        else:
            summary_axis_scores = {k: 0.0 for k in ("composite", *CAPABILITY_AXES, "evaluated")}
            nll_best_good_probes = 0
            nll_best_tag = ""

        nll_best_ev = r.evals.get(r.best_eval_step) if r.best_eval_step is not None else None
        nll_da_en_bleu = nll_best_ev.da_en_bleu if nll_best_ev is not None else r.best_da_en_bleu
        nll_en_da_bleu = nll_best_ev.en_da_bleu if nll_best_ev is not None else r.best_en_da_bleu

        # Scan all evaluated snapshots (online/backfilled greedy steps, saved beam checkpoints,
        # and any historical cached beam evaluations in `backfill_cache.json`) for true run peaks.
        candidate_snapshots: list[tuple[int, str, dict[str, float], int]] = []
        for s_key, ev_obj in evals_json.items():
            s_num = int(s_key)
            ax_obj = ev_obj["axisScores"]
            g_cnt = _count_good_badges(ev_obj["milestones"])
            candidate_snapshots.append((s_num, f"@{s_num // 1000}k", ax_obj, g_cnt))
        seen_beam_steps_for_peak: set[tuple[int, int]] = set()
        for sc_obj in saved_json:
            s_num = int(sc_obj["step"])
            b_num = int(sc_obj["beams"])
            seen_beam_steps_for_peak.add((s_num, b_num))
            g_cnt = _count_good_badges(sc_obj["milestones"])
            candidate_snapshots.append((s_num, f"@{s_num // 1000}k B{b_num}", sc_obj["axisScores"], g_cnt))

        raw_bcache = _load_backfill_cache(r.run_dir).get("saved_beams", {})
        if isinstance(raw_bcache, dict):
            for bkey, bval in raw_bcache.items():
                if not isinstance(bval, dict) or not isinstance(bval.get("translations"), dict):
                    continue
                s_num = int(bval.get("step", 0))
                parts_k = str(bkey).split("::")
                try:
                    b_num = int(parts_k[-1]) if len(parts_k) >= 4 else 4
                except ValueError:
                    b_num = 4
                if s_num <= 0 or (s_num, b_num) in seen_beam_steps_for_peak:
                    continue
                seen_beam_steps_for_peak.add((s_num, b_num))
                hist_ax, _hist_cred, hist_ms = compute_axis_scores(
                    bundle.prompts, bval["translations"]
                )
                hist_good = _count_good_badges(hist_ms)
                candidate_snapshots.append((s_num, f"@{s_num // 1000}k B{b_num}", hist_ax, hist_good))

        max_eval_count = max(
            (int(ax_c.get("evaluated", 0)) for _, _, ax_c, _ in candidate_snapshots),
            default=0,
        )
        min_eval_req = max(1, int(0.8 * max_eval_count))
        eligible_snapshots = [
            c for c in candidate_snapshots if int(c[2].get("evaluated", 0)) >= min_eval_req
        ] or candidate_snapshots

        peak_axis_scores = dict(summary_axis_scores)
        peak_mastery_step = r.best_eval_step
        peak_mastery_tag = nll_best_tag
        peak_good_probes = nll_best_good_probes
        peak_good_step = r.best_eval_step
        peak_good_tag = nll_best_tag

        if eligible_snapshots:
            best_m_snap = max(
                eligible_snapshots,
                key=lambda c: (float(c[2].get("composite", 0.0)), c[3], c[0]),
            )
            peak_mastery_step, peak_mastery_tag, peak_axis_scores, _ = best_m_snap
            best_g_snap = max(
                eligible_snapshots,
                key=lambda c: (c[3], float(c[2].get("composite", 0.0)), c[0]),
            )
            peak_good_step, peak_good_tag, _, peak_good_probes = best_g_snap

        is_incomplete = 0 < r.latest_step < r.max_steps
        if is_incomplete:
            try:
                m_mtime = (r.run_dir / "metrics.jsonl").stat().st_mtime
                is_active = (time.time() - m_mtime) <= 900.0
            except OSError:
                is_active = False
        else:
            is_active = False

        runs_json.append(
            {
                "name": r.name,
                "runDir": str(r.run_dir),
                "optimizerDesc": r.optimizer_desc,
                "featureTags": r.feature_tags,
                "maxSteps": r.max_steps,
                "latestStep": r.latest_step,
                "stepsPerEpoch": r.steps_per_epoch,
                "latestEpoch": r.latest_epoch,
                "maxEpochs": r.max_epochs,
                "defaultVisible": r.default_visible,
                "group": r.group,
                "isActive": is_active,
                "meanTokPerSec": r.mean_tok_per_sec,
                "bestEvalStep": r.best_eval_step,
                "bestValLoss": r.best_val_loss,
                "bestDaEnBleu": r.best_da_en_bleu,
                "bestEnDaBleu": r.best_en_da_bleu,
                "bestDaEnBleuStep": r.best_da_en_bleu_step,
                "bestEnDaBleuStep": r.best_en_da_bleu_step,
                "bestMeanBleu": r.best_mean_bleu,
                "bestMeanBleuStep": r.best_mean_bleu_step,
                "nllBestDaEnBleu": nll_da_en_bleu,
                "nllBestEnDaBleu": nll_en_da_bleu,
                "axisScores": summary_axis_scores,
                "nllBestGoodProbes": nll_best_good_probes,
                "nllBestTag": nll_best_tag,
                "peakAxisScores": peak_axis_scores,
                "peakMasteryStep": peak_mastery_step,
                "peakMasteryTag": peak_mastery_tag,
                "peakGoodProbes": peak_good_probes,
                "peakGoodStep": peak_good_step,
                "peakGoodTag": peak_good_tag,
                "evals": evals_json,
                "savedCheckpoints": saved_json,
            }
        )

    return {
        "generatedAt": bundle.generated_at,
        "axes": list(CAPABILITY_AXES),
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
      --run-2: #10b981;
      --run-3: #a855f7;
      --run-4: #f43f5e;
      --run-5: #facc15;
      --run-6: #22d3ee;
      --run-7: #f97316;
      --run-8: #84cc16;
      --run-9: #ec4899;
      --run-10: #3b82f6;
      --run-11: #e2e8f0;
      --run-12: #2dd4bf;
      --run-13: #818cf8;
      --run-14: #fb7185;
      --run-15: #c084fc;
      --run-16: #4ade80;
      --run-17: #d97706;
      --run-18: #e879f9;
      --run-19: #06b6d4;
      --run-star: #ffe600;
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
      --run-0: #d97706;
      --run-1: #0284c7;
      --run-2: #059669;
      --run-3: #7c3aed;
      --run-4: #e11d48;
      --run-5: #ca8a04;
      --run-6: #0891b2;
      --run-7: #ea580c;
      --run-8: #65a30d;
      --run-9: #db2777;
      --run-10: #2563eb;
      --run-11: #334155;
      --run-12: #0d9488;
      --run-13: #4f46e5;
      --run-14: #be123c;
      --run-15: #9333ea;
      --run-16: #16a34a;
      --run-17: #9a3412;
      --run-18: #c026d3;
      --run-19: #0e7490;
      --run-star: #ca8a04;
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
    .feat-tags {
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
      margin-top: 6px;
    }
    .feat-pill {
      display: inline-flex;
      align-items: center;
      font-size: 11px;
      font-weight: 600;
      line-height: 1.3;
      padding: 2px 7px;
      border-radius: 5px;
      border: 1px solid transparent;
      cursor: help;
    }
    .feat-pill.good { background: var(--good-bg); color: var(--good-fg); border-color: rgba(52, 211, 153, 0.25); }
    .feat-pill.warn { background: var(--warn-bg); color: var(--warn-fg); border-color: rgba(251, 191, 36, 0.28); }
    .feat-pill.info { background: var(--info-bg); color: var(--info-fg); border-color: rgba(125, 211, 252, 0.22); }
    .feat-pill.violet { background: var(--violet-bg); color: var(--violet-fg); border-color: rgba(216, 180, 254, 0.25); }
    .feat-pill.muted { background: var(--surface-2); color: var(--muted); border-color: var(--border); }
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
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 11px;
      padding: 9px 12px;
      margin-bottom: 14px;
    }
    .tabs button {
      font-size: 12px;
      padding: 5px 9px;
      line-height: 1.25;
      white-space: normal;
      text-align: left;
    }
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
      opacity: 0.45;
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
    .live-badge {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      font-size: 10px;
      font-weight: 700;
      padding: 1px 6px;
      border-radius: 999px;
      background: var(--good-bg);
      color: var(--good-fg);
      letter-spacing: 0.03em;
    }
    .module-nav {
      display: flex;
      flex-wrap: wrap;
      gap: 7px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 11px;
      padding: 8px 10px;
      margin-bottom: 14px;
      position: sticky;
      top: 8px;
      z-index: 20;
      box-shadow: 0 4px 18px rgba(0, 0, 0, 0.22);
    }
    .module-nav button {
      font-size: 13px;
      font-weight: 600;
      padding: 7px 13px;
      border-radius: 8px;
    }
    .cat-tag {
      font-size: 10.5px;
      font-weight: 600;
      padding: 1px 7px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--muted);
    }
    .cat-pragmatics { background: rgba(192, 132, 252, 0.14); color: #d8b4fe; border-color: rgba(192, 132, 252, 0.3); }
    html.light .cat-pragmatics { background: rgba(124, 58, 237, 0.1); color: #6d28d9; }
    .cat-cultural { background: rgba(251, 146, 60, 0.14); color: #fdba74; border-color: rgba(251, 146, 60, 0.3); }
    html.light .cat-cultural { background: rgba(234, 88, 12, 0.1); color: #c2410c; }
    .cat-syntax { background: var(--info-bg); color: var(--info-fg); border-color: rgba(56, 189, 248, 0.28); }
    .cat-semantic { background: rgba(16, 185, 129, 0.14); color: #6ee7b7; border-color: rgba(16, 185, 129, 0.32); }
    html.light .cat-semantic { background: rgba(5, 150, 105, 0.1); color: #047857; }
    .cat-lexical { background: rgba(244, 63, 94, 0.14); color: #fda4af; border-color: rgba(244, 63, 94, 0.32); }
    html.light .cat-lexical { background: rgba(225, 29, 72, 0.1); color: #be123c; }
    .axis-pill {
      display: inline-block;
      font-size: 10px;
      font-weight: 600;
      padding: 0 5px;
      border-radius: 4px;
      border: 1px solid var(--border);
      background: var(--code-bg);
      color: var(--muted);
    }
    .axis-pill-hi {
      border-color: rgba(56, 189, 248, 0.35);
      color: var(--accent);
    }
    .prompt-ref {
      margin-top: 2px;
      font-size: 12px;
      color: var(--good-fg);
      opacity: 0.92;
    }
    .select-box {
      background: var(--code-bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 5px 9px;
      font-size: 12px;
    }
    .mini-btn {
      padding: 2px 7px;
      font-size: 11px;
      border-radius: 5px;
    }
    .star-btn {
      padding: 1px 6px;
      font-size: 12px;
      border-radius: 5px;
      border-color: transparent;
      background: transparent;
      color: var(--muted);
    }
    .star-btn.is-anchor {
      color: var(--run-star);
      background: rgba(255, 230, 0, 0.13);
      border-color: rgba(255, 230, 0, 0.42);
    }
    .delta-good { color: var(--good-fg); font-weight: 650; }
    .delta-bad { color: var(--warn-fg); }
    .sortable-th { cursor: pointer; user-select: none; }
    .sortable-th:hover { color: var(--text); }
    .matrix-cell-good { background: rgba(16, 185, 129, 0.08); cursor: pointer; }
    .matrix-cell-warn { background: rgba(245, 158, 11, 0.09); cursor: pointer; }
    .matrix-cell-neutral { cursor: pointer; }
    .stacked-row {
      display: grid;
      grid-template-columns: 230px 1fr;
      gap: 12px;
      padding: 8px 14px;
      border-bottom: 1px solid var(--border);
      align-items: baseline;
    }
    .stacked-row:last-child { border-bottom: none; }
    .stacked-row.same-as-anchor { opacity: 0.72; }
    @media (max-width: 720px) {
      .stacked-row { grid-template-columns: 1fr; gap: 3px; }
    }
    .hover-inspector {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 8px 13px;
      margin-bottom: 14px;
      font-size: 12px;
      min-height: 36px;
      display: flex;
      flex-wrap: wrap;
      align-items: flex-start;
      align-content: flex-start;
      overflow-y: auto;
      gap: 6px 10px;
    }
    .chart-svg {
      width: 100%;
      height: auto;
      display: block;
      user-select: none;
      -webkit-user-select: none;
      cursor: crosshair;
      touch-action: none;
    }
    .chart-svg.is-panning {
      cursor: grabbing;
    }
    .chart-head-row {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 6px;
      margin-bottom: 8px;
    }
    .chart-head-row h2 {
      margin: 0;
    }
    .chart-gesture-hint {
      font-size: 11px;
      color: var(--muted);
    }
    .zoom-reset-btn.is-zoomed {
      border-color: var(--accent);
      color: var(--accent);
      background: var(--info-bg);
      font-weight: 600;
    }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Polyglot — Interactive Canary &amp; Optimizer Comparison</h1>
        <div class="sub">
          Generated <span class="mono" id="gen-time"></span> &middot;
          <span class="mono" id="summary-counts"></span> &middot;
          Refresh fast: <code class="cmd-pill">uv run polyglot report --device 5090</code>
          <span style="opacity:0.8;">(add <code>--backfill</code> only for archived <code>step_*.pt</code>)</span>
        </div>
      </div>
      <div class="btn-group">
        <button id="theme-btn" type="button">Light / Dark</button>
      </div>
    </header>

    <div class="toolbar" id="run-toggle-bar" style="margin-bottom: 12px; padding: 10px 14px; flex-direction: column; align-items: stretch; gap: 9px;">
      <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px;">
        <div class="btn-group" id="run-preset-group">
          <span class="sub" style="font-weight:600;margin-right:2px;">Run Presets:</span>
          <button type="button" data-rpreset="flagships" title="Active live runs, flagships, augmented_d2z_60m, s5_fast_adamw & s2_quad_lr">Flagships &amp; Winners</button>
          <button type="button" data-rpreset="top5" title="Top 5 runs by Best Val NLL + any active runs">Top 5 NLL</button>
          <button type="button" data-rpreset="multi_epoch" title="120k+ multi-epoch runs + active runs">120k+ Multi-Epoch</button>
          <button type="button" data-rpreset="sweep_60k" title="Controlled 60k factorial sweep (S0..S6)">60k Sweep (S0–S6)</button>
          <button type="button" data-rpreset="baselines" title="OPUS-100 vs Augmented baselines + active runs">Baselines</button>
          <button type="button" id="runs-default-btn" data-rpreset="default" title="Default visible runs">Default</button>
          <button type="button" id="runs-all-btn" data-rpreset="all" title="Show every run">All</button>
        </div>
        <div class="btn-group">
          <label class="sub" for="anchor-select">★ Δ Anchor:</label>
          <select id="anchor-select" class="select-box mono"></select>
          <button type="button" id="toggle-pills-drawer" class="mini-btn" title="Collapse or expand individual run pills">Pills ▾</button>
        </div>
      </div>
      <div class="btn-group" id="run-pills" style="padding-top:2px;"></div>
    </div>

    <nav class="module-nav" id="module-tabs">
      <button type="button" data-mod="overview" class="active">1. Overview &amp; Curves</button>
      <button type="button" data-mod="matrix">2. Milestone Matrix</button>
      <button type="button" data-mod="saved">3. Beam Head-to-Head</button>
      <button type="button" id="view-timeline" data-mod="timeline">4. Canary Timelines</button>
      <button type="button" id="view-snapshot" data-mod="snapshot">5. Step Snapshot</button>
      <button type="button" data-mod="all">All-in-One</button>
    </nav>

    <section id="sec-overview">
      <div class="prompt-block" style="margin-bottom: 16px;">
        <div class="prompt-head" style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px;">
          <div>
            <div class="prompt-title">Run Leaderboard <span class="sub" id="leaderboard-subtitle" style="font-weight:400;"></span></div>
          </div>
          <div class="btn-group" style="display:flex; flex-wrap:wrap; align-items:center; gap:8px;">
            <div class="btn-group" id="lb-scope-group" title="Show each capability metric's all-step run peak, or lock all columns to the single Best-NLL checkpoint">
              <span class="sub" style="font-weight:600;margin-right:2px;">Metrics:</span>
              <button type="button" data-lbscope="peak" class="mini-btn active">Peak per Metric</button>
              <button type="button" data-lbscope="best_nll" class="mini-btn">@ Best-NLL Ckpt</button>
            </div>
            <span class="sub">Click ★ to set Δ anchor &middot; Alt+Click any run pill to solo</span>
            <button type="button" id="toggle-cards-btn" class="mini-btn">Show Cards</button>
          </div>
        </div>
        <div class="table-scroll" style="max-height:none;">
          <table id="leaderboard-table"></table>
        </div>
      </div>

      <div class="cards-grid" id="run-cards" style="display:none;"></div>

      <div class="toolbar" style="margin-bottom: 10px; padding: 9px 14px; gap: 8px 14px;">
        <div class="btn-group" id="xaxis-group">
          <span class="sub" style="font-weight:600;margin-right:2px;">X-Axis:</span>
          <button type="button" data-xaxis="step" class="active">Steps (+ Epoch tags)</button>
          <button type="button" data-xaxis="epoch">Epochs (Linear)</button>
          <button type="button" data-xaxis="log_epoch">Epochs (Log₁₀)</button>
        </div>
        <div class="btn-group" id="xwin-group">
          <span class="sub" style="font-weight:600;margin-right:2px;">X-Window:</span>
          <button type="button" data-xwin="full" class="active">Full</button>
          <button type="button" data-xwin="15k" title="Zoom into early steps (1k–15k) with auto-fitted Y">Early ≤ 15k</button>
          <button type="button" data-xwin="3k_25k" title="Zoom into steps 3k–25k (skips initial step-1k spike to magnify early run separation)">3k–25k</button>
          <button type="button" data-xwin="40k" title="Zoom into steps 1k–40k">≤ 40k</button>
          <button type="button" data-xwin="live" title="Match X-axis to the furthest currently running job (or ≤ 60k)">Live Tip</button>
        </div>
        <div class="btn-group" id="loss-mode-group">
          <span class="sub" style="font-weight:600;margin-right:2px;">Curve:</span>
          <button type="button" data-lmode="raw" class="active">Raw NLL</button>
          <button type="button" data-lmode="delta" title="Plot Δ Val NLL relative to ★ anchor (flattens global slope to magnify fine differences)">Δ vs ★</button>
        </div>
        <div class="btn-group" id="yzoom-group">
          <span class="sub" style="font-weight:600;margin-right:2px;">NLL Cap:</span>
          <button type="button" data-yzoom="full" class="active">Full Range</button>
          <button type="button" data-yzoom="mid">Mid (≤ 2.25)</button>
          <button type="button" data-yzoom="endgame">Endgame (≤ 1.75)</button>
        </div>
        <div class="btn-group" style="margin-left:auto;">
          <button type="button" id="wheel-zoom-btn" class="mini-btn active" title="Toggle mouse-wheel zoom directly on charts">🖱 Wheel Zoom</button>
          <button type="button" id="reset-zoom-btn" class="mini-btn zoom-reset-btn" title="Reset X and Y chart zoom (or double-click any chart)">↺ Reset Zoom</button>
        </div>
      </div>

      <div class="hover-inspector mono" id="chart-hover-bar">
        <span class="sub">Drag on either chart to box/range-zoom &middot; Wheel to zoom around cursor &middot; Shift+Drag to pan &middot; Double-click to reset.</span>
      </div>

      <div class="charts-grid" style="margin-bottom: 14px;">
        <div class="card">
          <div class="chart-head-row">
            <h2 id="loss-chart-title">Validation NLL Loss vs. Step (lower is better)</h2>
            <span class="chart-gesture-hint mono" id="loss-zoom-badge">Drag / Wheel to zoom</span>
          </div>
          <div id="loss-chart"></div>
        </div>
        <div class="card">
          <div class="chart-head-row">
            <h2 id="bleu-chart-title">Validation SacreBLEU vs. Step (solid: da→en, dashed: en→da)</h2>
            <span class="chart-gesture-hint mono" id="bleu-zoom-badge">Synced X-zoom</span>
          </div>
          <div id="bleu-chart"></div>
        </div>
      </div>

      <div class="card" style="margin-bottom: 22px;">
        <div class="chart-head-row" style="align-items:center; margin-bottom: 10px;">
          <div>
            <h2 id="reasoning-chart-title">5-Axis Linguistic &amp; Reasoning Emergence vs. Step (0–100% rubric mastery)</h2>
            <div class="sub" style="font-size:11.5px;margin-top:2px;">
              Multi-tier diagnostic regex rubric across 32 contrastive probes (<code>✓ = 1.0</code>, <code>ℹ = 0.5</code>, <code>⚠/miss = 0.0</code>), weighted by each probe's 0–5 axis load. X-zoom &amp; crosshair sync with NLL &amp; SacreBLEU above.
            </div>
          </div>
          <span class="chart-gesture-hint mono" id="reasoning-zoom-badge">Synced X-zoom</span>
        </div>
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom: 10px;">
          <div class="btn-group" id="cap-axis-group">
            <span class="sub" style="font-weight:600;margin-right:2px;">Capability Lens:</span>
            <button type="button" data-capaxis="composite" class="active" title="Overall weighted mastery across all 5 capability axes">Composite Mastery</button>
            <button type="button" data-capaxis="semantic" title="Polysemy resolution, negation scope &amp; compositional semantics">Semantic</button>
            <button type="button" data-capaxis="syntactic" title="V2 inversion, subordinate BIFF word order, participle shift &amp; clefts">Syntactic</button>
            <button type="button" data-capaxis="pragmatic" title="Modal particles (jo, da, nok, vel), epistemic tags &amp; deictic motion (hen)">Pragmatic</button>
            <button type="button" data-capaxis="lexical" title="Idioms, non-literal phrasemes &amp; false-friend avoidance">Lexical / Idioms</button>
            <button type="button" data-capaxis="morphology" title="sin/hans reflexivity, enclitic definiteness, compounds &amp; gender agreement">Morphology</button>
            <button type="button" data-capaxis="anchor_5axes" title="Compare all 5 capability axes simultaneously on the ★ anchor run">★ 5-Axis Breakdown</button>
          </div>
          <div class="btn-group" id="cap-scope-group">
            <span class="sub" style="font-weight:600;margin-right:2px;">Denominator:</span>
            <button type="button" data-capscope="common" class="active" id="cap-common-btn" title="Score every step strictly on the common probe subset logged across all visible runs (eliminates 8- vs 16- vs 32-probe sawtooth)">Common Probes</button>
            <button type="button" data-capscope="all" title="Score every step on all probes logged or backfilled at that step">All Logged</button>
          </div>
        </div>
        <div id="reasoning-chart"></div>
      </div>
    </section>

    <div class="toolbar" id="prompt-filter-bar" style="display:none; margin-bottom:12px;">
      <div class="btn-group" id="cat-filter-group">
        <span class="sub" style="font-weight:600;margin-right:2px;">Probes:</span>
        <button type="button" data-cat="all" class="active">All</button>
        <button type="button" data-cat="semantic">Semantic</button>
        <button type="button" data-cat="syntax">Syntax</button>
        <button type="button" data-cat="pragmatics">Pragmatics</button>
        <button type="button" data-cat="lexical">Lexical &amp; Idioms</button>
        <button type="button" data-cat="cultural">Cultural / OOV</button>
      </div>
      <div class="btn-group" id="dir-filter-group">
        <span class="sub" style="font-weight:600;margin-right:2px;">Dir:</span>
        <button type="button" data-dir="all" class="active">Both</button>
        <button type="button" data-dir="en->da">en → da</button>
        <button type="button" data-dir="da->en">da → en</button>
      </div>
      <div class="btn-group" id="row-filter-group">
        <span class="sub" style="font-weight:600;margin-right:2px;">Show:</span>
        <button type="button" data-rowf="all" class="active">All</button>
        <button type="button" data-rowf="diff" title="Only prompts where visible runs differ">Differences</button>
        <button type="button" data-rowf="good" title="Rows with ✓ milestone hits">✓ Hits</button>
        <button type="button" data-rowf="warn" title="Rows with ⚠ warnings">⚠ Warnings</button>
      </div>
      <div>
        <input type="search" id="search-box" placeholder="Search source / translation / badge (e.g. hen, jo, vel)..." />
      </div>
    </div>

    <section id="sec-matrix" style="display:none; margin-bottom: 22px;"></section>

    <section id="sec-saved" style="display:none; margin-bottom: 22px;">
      <div class="toolbar" id="saved-controls" style="padding:8px 14px; margin-bottom:12px;">
        <div class="sub">Direct beam-search decoding on each run's saved <code>best.pt</code> (and <code>latest.pt</code> if newer).</div>
        <div class="btn-group" id="saved-layout-group">
          <span class="sub">Layout:</span>
          <button type="button" data-slayout="stacked" class="active">Stacked (Rows = Runs)</button>
          <button type="button" data-slayout="table">Wide Matrix (Cols = Runs)</button>
        </div>
      </div>
      <div id="saved-section"></div>
    </section>

    <section id="sec-evolution" style="display:none;">
      <div class="toolbar" id="timeline-controls" style="padding:8px 14px; margin-bottom:12px;">
        <div class="btn-group" id="step-filter-group">
          <span class="sub" style="font-weight:600;margin-right:2px;">Steps:</span>
          <button type="button" data-stepfilter="changes" class="active" title="Collapse consecutive steps with identical translations across visible runs">Changes Only</button>
          <button type="button" data-stepfilter="all">All Logged</button>
          <button type="button" data-stepfilter="shared">Shared Steps</button>
          <button type="button" data-stepfilter="5k">Every 5k</button>
          <button type="button" data-stepfilter="10k">Every 10k</button>
        </div>
        <div class="sub" id="timeline-hint">Sticky headers stay pinned while scrolling vertically or horizontally.</div>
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
      "var(--run-12)", "var(--run-13)", "var(--run-14)", "var(--run-15)",
      "var(--run-16)", "var(--run-17)", "var(--run-18)", "var(--run-19)"
    ];
    const RUN_COLOR_RGB = [
      [245, 158, 11],  [56, 189, 248],  [16, 185, 129],  [168, 85, 247],
      [244, 63, 94],   [250, 204, 21],  [34, 211, 238],  [249, 115, 22],
      [132, 204, 22],  [236, 72, 153],  [59, 130, 246],  [226, 232, 240],
      [45, 212, 191],  [129, 140, 248], [251, 113, 133], [192, 132, 252],
      [74, 222, 128],  [217, 119, 6],   [232, 121, 249], [6, 182, 212]
    ];
    const STAR_RUN_COLOR = "var(--run-star)";
    const STAR_COLOR_RGB = [255, 230, 0];
    const PREFERRED_RUN_SLOTS = {
      default_60m: 0,
      s0_d2z_anchor: 1,
      augmented_d2z_60m: 2,
      flagship_hybrid_120k: 3,
      probe_h3_decoupled_adamw_120k: 3,
      s5_fast_adamw: 4,
      flagship_hybrid_200k: 18,
      flagship_synth_120k: 6,
      flagship_tempered_120k: 14,
      flagship_tempered_200k: 7,
      probe_tempered_resurrect_300k: 16,
      revival_r1_tikhonov_spring: 6,
      revival_r2_svd_corelock: 3,
      revival_r3_zpd_kl_practice: 8,
      revival_r4_neocortex_ema: 4,
      flagship_linear_tempered_120k: 8,
      s1_isoradius_wd: 8,
      augmented_wsd50_60m: 9,
      s2_quad_lr: 10,
      probe_s2_pe20_60k: 11,
      probe_s2_pe32_fp64_60k: 2,
      s3_stiff_hoop: 11,
      augmented_60m: 12,
      probe_p6_cooldown_adamw_96k: 12,
      s6_slow_adamw: 13,
      probe_p5_fast_adamw_96k: 16,
      s4_hot_ram_iso: 7,
      polar_express_60m_cooldown: 15,
      polar_express_60m: 16
    };
    DATA.runs.forEach((r, idx) => { r._idx = idx; });

    function defaultVisibleNames() {
      const pref = DATA.runs.filter(r => r.defaultVisible !== false).map(r => r.name);
      return pref.length ? pref : DATA.runs.map(r => r.name);
    }

    function pickDefaultAnchor() {
      for (const cand of ["augmented_d2z_60m", "s0_d2z_anchor", "default_60m"]) {
        if (DATA.runs.some(r => r.name === cand)) return cand;
      }
      return DATA.runs.length ? DATA.runs[0].name : "";
    }

    const STORAGE_KEY = "polyglot_report_ui_state_v1";

    const state = {
      module: "overview",
      xAxis: "step",
      yZoom: "full",
      lossMode: "raw",
      capAxis: "composite",
      capScope: "common",
      wheelZoom: true,
      xWinPreset: "full",
      zoomX: null,
      zoomYLoss: null,
      zoomYBleu: null,
      zoomYCap: null,
      stepFilter: "changes",
      catFilter: "all",
      dirFilter: "all",
      rowFilter: "all",
      savedLayout: "stacked",
      promptId: "all",
      search: "",
      anchorRun: pickDefaultAnchor(),
      leaderboardScope: "peak",
      sortBy: "nll",
      sortAsc: true,
      showCards: DATA.runs.length <= 6,
      showPillsDrawer: true,
      highlightDiff: true,
      visibleRuns: new Set(defaultVisibleNames()),
      snapshotStep: "latest",
      snapshotIdx: Math.max(0, (DATA.sharedSteps.length || DATA.allSteps.length) - 1),
    };

    function validRangePair(v) {
      return Array.isArray(v) && v.length === 2 && Number.isFinite(v[0]) && Number.isFinite(v[1]) && v[1] > v[0];
    }

    function loadPersistedState() {
      try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (!raw) return;
        const saved = JSON.parse(raw);
        if (!saved || typeof saved !== "object") return;

        const validMods = ["overview", "matrix", "saved", "timeline", "snapshot", "all"];
        if (validMods.includes(saved.module)) {
          state.module = saved.module;
        } else if (saved.view === "snapshot") {
          state.module = "snapshot";
        }
        if (["step", "epoch", "log_epoch"].includes(saved.xAxis)) state.xAxis = saved.xAxis;
        if (["full", "mid", "endgame"].includes(saved.yZoom)) state.yZoom = saved.yZoom;
        if (["raw", "delta"].includes(saved.lossMode)) state.lossMode = saved.lossMode;
        if (["composite", "semantic", "syntactic", "pragmatic", "lexical", "morphology", "anchor_5axes"].includes(saved.capAxis)) state.capAxis = saved.capAxis;
        if (["common", "all"].includes(saved.capScope)) state.capScope = saved.capScope;
        if (typeof saved.wheelZoom === "boolean") state.wheelZoom = saved.wheelZoom;
        if (["full", "15k", "3k_25k", "40k", "live", "custom"].includes(saved.xWinPreset)) state.xWinPreset = saved.xWinPreset;
        if (validRangePair(saved.zoomX)) state.zoomX = saved.zoomX;
        if (validRangePair(saved.zoomYLoss)) state.zoomYLoss = saved.zoomYLoss;
        if (validRangePair(saved.zoomYBleu)) state.zoomYBleu = saved.zoomYBleu;
        if (validRangePair(saved.zoomYCap)) state.zoomYCap = saved.zoomYCap;
        if (["changes", "all", "shared", "5k", "10k"].includes(saved.stepFilter)) state.stepFilter = saved.stepFilter;
        if (["all", "semantic", "syntax", "pragmatics", "lexical", "cultural"].includes(saved.catFilter)) state.catFilter = saved.catFilter;
        if (["all", "en->da", "da->en"].includes(saved.dirFilter)) state.dirFilter = saved.dirFilter;
        if (["all", "diff", "good", "warn"].includes(saved.rowFilter)) state.rowFilter = saved.rowFilter;
        if (["stacked", "table"].includes(saved.savedLayout)) state.savedLayout = saved.savedLayout;
        if (["nll", "bleu", "mastery", "prag", "step", "speed", "name"].includes(saved.sortBy)) state.sortBy = saved.sortBy;
        if (["peak", "best_nll"].includes(saved.leaderboardScope)) state.leaderboardScope = saved.leaderboardScope;
        if (typeof saved.sortAsc === "boolean") state.sortAsc = saved.sortAsc;
        if (typeof saved.showCards === "boolean") state.showCards = saved.showCards;
        if (typeof saved.showPillsDrawer === "boolean") state.showPillsDrawer = saved.showPillsDrawer;
        if (typeof saved.highlightDiff === "boolean") state.highlightDiff = saved.highlightDiff;
        if (typeof saved.anchorRun === "string" && DATA.runs.some(r => r.name === saved.anchorRun)) {
          state.anchorRun = saved.anchorRun;
        }
        if (typeof saved.promptId === "string") {
          const validPrompt = saved.promptId === "all" || DATA.prompts.some(p => p.id === saved.promptId);
          if (validPrompt) state.promptId = saved.promptId;
        }
        if (typeof saved.search === "string") state.search = saved.search;
        if (saved.snapshotStep === "latest" || typeof saved.snapshotStep === "number") {
          state.snapshotStep = saved.snapshotStep;
        }
        if (saved.runVisibility && typeof saved.runVisibility === "object") {
          const restored = new Set();
          DATA.runs.forEach(r => {
            if (typeof saved.runVisibility[r.name] === "boolean") {
              if (saved.runVisibility[r.name]) restored.add(r.name);
            } else if (r.defaultVisible !== false) {
              restored.add(r.name);
            }
          });
          if (restored.size > 0) state.visibleRuns = restored;
        }
      } catch (_err) {}
    }

    function savePersistedState() {
      try {
        const runVisibility = {};
        DATA.runs.forEach(r => {
          runVisibility[r.name] = state.visibleRuns.has(r.name);
        });
        const payload = {
          module: state.module,
          xAxis: state.xAxis,
          yZoom: state.yZoom,
          lossMode: state.lossMode,
          capAxis: state.capAxis,
          capScope: state.capScope,
          wheelZoom: state.wheelZoom,
          xWinPreset: state.xWinPreset,
          zoomX: state.zoomX,
          zoomYLoss: state.zoomYLoss,
          zoomYBleu: state.zoomYBleu,
          zoomYCap: state.zoomYCap,
          stepFilter: state.stepFilter,
          catFilter: state.catFilter,
          dirFilter: state.dirFilter,
          rowFilter: state.rowFilter,
          savedLayout: state.savedLayout,
          promptId: state.promptId,
          search: state.search,
          anchorRun: state.anchorRun,
          leaderboardScope: state.leaderboardScope,
          sortBy: state.sortBy,
          sortAsc: state.sortAsc,
          showCards: state.showCards,
          showPillsDrawer: state.showPillsDrawer,
          highlightDiff: state.highlightDiff,
          snapshotStep: state.snapshotStep,
          runVisibility,
        };
        localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
      } catch (_err) {}
    }

    function hashRunNameSlot(name) {
      let h = 2166136261;
      for (let i = 0; i < name.length; i++) {
        h ^= name.charCodeAt(i);
        h = Math.imul(h, 16777619);
      }
      return (h >>> 0) % RUN_COLORS.length;
    }

    function preferredRunSlot(r) {
      if (Object.prototype.hasOwnProperty.call(PREFERRED_RUN_SLOTS, r.name)) {
        return PREFERRED_RUN_SLOTS[r.name] % RUN_COLORS.length;
      }
      return hashRunNameSlot(r.name);
    }

    function rgbPerceptualDist(a, b) {
      const rmean = 0.5 * (a[0] + b[0]);
      const dr = a[0] - b[0];
      const dg = a[1] - b[1];
      const db = a[2] - b[2];
      return Math.sqrt(
        (2.0 + rmean / 256.0) * dr * dr +
        4.0 * dg * dg +
        (2.0 + (255.0 - rmean) / 256.0) * db * db
      );
    }

    function slotPerceptualDist(i, j) {
      return rgbPerceptualDist(RUN_COLOR_RGB[i], RUN_COLOR_RGB[j]);
    }

    let _cachedColorKey = "";
    let _cachedColorSlots = {};

    function getActiveRunColorSlots() {
      const visList = DATA.runs.filter(r => state.visibleRuns.has(r.name));
      const key = `${state.anchorRun || ""}::${visList.map(r => r.name).join("|")}`;
      if (key === _cachedColorKey) return _cachedColorSlots;

      const anchorVisible = Boolean(state.anchorRun && state.visibleRuns.has(state.anchorRun));
      const thresh = visList.length <= 10 ? 115.0 : (visList.length <= 14 ? 85.0 : 55.0);
      const starThresh = visList.length <= 12 ? 200.0 : (visList.length <= 16 ? 140.0 : 65.0);
      const usedSlots = [];
      const slotMap = {};

      // Allocate distinct perceptual slots across non-starred visible runs while repelling from STAR_COLOR_RGB
      const orderedVis = visList
        .filter(r => r.name !== state.anchorRun)
        .sort((a, b) => {
          if (Boolean(a.isActive) !== Boolean(b.isActive)) return a.isActive ? -1 : 1;
          return (a._idx || 0) - (b._idx || 0);
        });
      orderedVis.forEach(r => {
        const pref = preferredRunSlot(r);
        const farFromStar = !anchorVisible || rgbPerceptualDist(RUN_COLOR_RGB[pref], STAR_COLOR_RGB) >= starThresh;
        const ok = farFromStar && !usedSlots.includes(pref) && usedSlots.every(u => slotPerceptualDist(pref, u) >= thresh);
        let chosen = pref;
        if (!ok) {
          let bestScore = -1;
          for (let s = 0; s < RUN_COLORS.length; s++) {
            if (usedSlots.includes(s) && usedSlots.length < RUN_COLORS.length) continue;
            const dStar = anchorVisible ? rgbPerceptualDist(RUN_COLOR_RGB[s], STAR_COLOR_RGB) : 9999.0;
            if (anchorVisible && dStar < starThresh && usedSlots.length < RUN_COLORS.length - 2) continue;
            let minD = dStar;
            for (let k = 0; k < usedSlots.length; k++) {
              const d = slotPerceptualDist(s, usedSlots[k]);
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

      // Hidden runs show their preferred slot on dimmed pills (repelling yellow if starred)
      DATA.runs.forEach(r => {
        if (!Object.prototype.hasOwnProperty.call(slotMap, r.name)) {
          slotMap[r.name] = preferredRunSlot(r);
        }
      });

      _cachedColorKey = key;
      _cachedColorSlots = slotMap;
      return slotMap;
    }

    function runColor(r) {
      if (r && state.anchorRun && r.name === state.anchorRun) return STAR_RUN_COLOR;
      const slots = getActiveRunColorSlots();
      const s = Object.prototype.hasOwnProperty.call(slots, r.name) ? slots[r.name] : preferredRunSlot(r);
      return RUN_COLORS[s % RUN_COLORS.length];
    }

    function visibleRuns() {
      return DATA.runs.filter(r => state.visibleRuns.has(r.name));
    }

    function getAnchorRunObj() {
      return DATA.runs.find(r => r.name === state.anchorRun) || visibleRuns()[0] || DATA.runs[0] || null;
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

    const AXIS_SHORT = {
      semantic: "sem",
      syntactic: "syn",
      pragmatic: "prag",
      lexical: "lex",
      morphology: "morph",
    };

    const AXIS_LABELS = {
      composite: "Composite 5-Axis Mastery",
      semantic: "Semantic Reasoning",
      syntactic: "Syntactic Structure",
      pragmatic: "Pragmatic & Epistemic Nuance",
      lexical: "Lexical & Idiomatic Mastery",
      morphology: "Morphology & Reflexivity",
    };

    const AXIS_COLORS = {
      semantic: "var(--run-2)",
      syntactic: "var(--run-1)",
      pragmatic: "var(--run-3)",
      lexical: "var(--run-4)",
      morphology: "var(--run-0)",
      composite: "var(--text)",
    };

    function catBadge(cat) {
      if (cat === "semantic") return `<span class="cat-tag cat-semantic">semantic</span>`;
      if (cat === "pragmatics") return `<span class="cat-tag cat-pragmatics">pragmatics</span>`;
      if (cat === "lexical") return `<span class="cat-tag cat-lexical">lexical/idiom</span>`;
      if (cat === "cultural") return `<span class="cat-tag cat-cultural">cultural/OOV</span>`;
      if (cat === "syntax") return `<span class="cat-tag cat-syntax">syntax</span>`;
      return `<span class="cat-tag">${esc(cat || "custom")}</span>`;
    }

    function axisLoadHtml(axes) {
      if (!axes || typeof axes !== "object") return "";
      const items = Object.entries(AXIS_SHORT)
        .map(([k, lbl]) => ({ k, lbl, v: Number(axes[k] || 0) }))
        .filter(x => x.v >= 2)
        .sort((a, b) => b.v - a.v);
      if (!items.length) return "";
      return items.map(x =>
        `<span class="axis-pill mono ${x.v >= 4 ? 'axis-pill-hi' : ''}" title="${x.k} weight: ${x.v}/5">${x.lbl}:${x.v}</span>`
      ).join("");
    }

    function matchesSearch(text) {
      if (!state.search) return true;
      return String(text || "").toLowerCase().includes(state.search);
    }

    function runPromptStats(r, p) {
      const evSteps = Object.keys(r.evals).map(Number).sort((a, b) => a - b);
      let goodCount = 0;
      let warnCount = 0;
      let loggedCount = 0;
      let firstGoodStep = null;
      let latestHyp = "";
      let latestMs = [];
      let latestStep = 0;

      evSteps.forEach(s => {
        const ev = r.evals[String(s)];
        const hyp = ev && ev.translations ? ev.translations[p.key] : "";
        if (!hyp) return;
        loggedCount += 1;
        latestHyp = hyp;
        latestStep = s;
        const ms = (ev.milestones && ev.milestones[p.key]) || [];
        latestMs = ms;
        if (ms.some(b => b.kind === "good")) {
          goodCount += 1;
          if (firstGoodStep === null) firstGoodStep = s;
        }
        if (ms.some(b => b.kind === "warn")) warnCount += 1;
      });

      let finalHyp = latestHyp;
      let finalMs = latestMs;
      let finalLabel = latestStep ? `s=${(latestStep / 1000).toFixed(0)}k (G)` : "";
      if (r.savedCheckpoints && r.savedCheckpoints.length) {
        const bestSc = r.savedCheckpoints.find(sc => sc.label === "best.pt") || r.savedCheckpoints[0];
        if (bestSc && bestSc.translations && bestSc.translations[p.key]) {
          finalHyp = bestSc.translations[p.key];
          finalMs = (bestSc.milestones && bestSc.milestones[p.key]) || [];
          finalLabel = `${bestSc.label} (B${bestSc.beams})`;
        }
      }
      const finalHasGood = finalMs.some(b => b.kind === "good");
      const finalHasWarn = finalMs.some(b => b.kind === "warn");
      return {
        goodCount,
        warnCount,
        loggedCount,
        firstGoodStep,
        finalHyp,
        finalMs,
        finalLabel,
        finalHasGood,
        finalHasWarn,
      };
    }

    function runTotalGoodBadges(r) {
      let count = 0;
      DATA.prompts.forEach(p => {
        const st = runPromptStats(r, p);
        if (st.finalHasGood) count += 1;
      });
      return count;
    }

    function presetNames(preset) {
      const all = DATA.runs;
      if (preset === "all") return all.map(r => r.name);
      if (preset === "default") return defaultVisibleNames();
      if (preset === "sweep_60k") {
        const s = all.filter(r => r.group === "sweep_60k").map(r => r.name);
        return s.length ? s : defaultVisibleNames();
      }
      if (preset === "multi_epoch") {
        const m = all.filter(r => r.isActive || r.maxSteps >= 100000 || r.group === "flagship").map(r => r.name);
        return m.length ? m : defaultVisibleNames();
      }
      if (preset === "baselines") {
        const b = all.filter(r => r.isActive || ["default_60m", "augmented_60m", "augmented_d2z_60m"].includes(r.name) || r.group === "flagship").map(r => r.name);
        return b.length ? b : defaultVisibleNames();
      }
      if (preset === "top5") {
        const active = all.filter(r => r.isActive).map(r => r.name);
        const top = [...all]
          .filter(r => r.bestValLoss != null)
          .sort((a, b) => a.bestValLoss - b.bestValLoss)
          .slice(0, 5)
          .map(r => r.name);
        const merged = Array.from(new Set([...active, ...top]));
        return merged.length ? merged : defaultVisibleNames();
      }
      if (preset === "flagships") {
        const fav = new Set(["augmented_d2z_60m", "s5_fast_adamw", "s2_quad_lr", "s0_d2z_anchor"]);
        const f = all.filter(r => r.isActive || r.group === "flagship" || fav.has(r.name)).map(r => r.name);
        return f.length ? f : defaultVisibleNames();
      }
      return defaultVisibleNames();
    }

    function applyRunPreset(preset) {
      const names = presetNames(preset);
      if (!names.length) return;
      state.visibleRuns = new Set(names);
      state.snapshotStep = "latest";
      lastChartHoverHtml = DEFAULT_CHART_HOVER_HTML;
      savePersistedState();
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
        if (state.visibleRuns.size <= 1) return;
        state.visibleRuns.delete(name);
      } else {
        state.visibleRuns.add(name);
      }
      lastChartHoverHtml = DEFAULT_CHART_HOVER_HTML;
      savePersistedState();
      renderAll();
    }

    function filteredPromptsBase() {
      return DATA.prompts.filter(p => {
        if (state.catFilter !== "all" && (p.category || "custom") !== state.catFilter) return false;
        if (state.dirFilter !== "all" && p.direction !== state.dirFilter) return false;
        return true;
      });
    }

    function renderRunToggles() {
      document.getElementById("summary-counts").textContent =
        `${state.visibleRuns.size}/${DATA.runs.length} runs · ${DATA.prompts.length} probes`;

      const anchorSel = document.getElementById("anchor-select");
      anchorSel.innerHTML = DATA.runs.map(r =>
        `<option value="${esc(r.name)}" ${r.name === state.anchorRun ? "selected" : ""}>${esc(r.name)}</option>`
      ).join("");

      const pillsEl = document.getElementById("run-pills");
      pillsEl.style.display = state.showPillsDrawer ? "flex" : "none";
      document.getElementById("toggle-pills-drawer").textContent =
        state.showPillsDrawer ? `Pills (${state.visibleRuns.size}/${DATA.runs.length}) ▴` : `Pills (${state.visibleRuns.size}/${DATA.runs.length}) ▾`;

      pillsEl.innerHTML = DATA.runs.map(r => {
        const on = state.visibleRuns.has(r.name);
        const col = runColor(r);
        const epTag = r.latestEpoch != null ? ` <span class="mono" style="font-size:11px;opacity:0.8;">(${fmtEpoch(r.latestEpoch)}ep)</span>` : "";
        const liveTag = r.isActive ? ` <span class="live-badge">● LIVE</span>` : "";
        const starTag = r.name === state.anchorRun ? ` <span style="color:var(--run-star);" title="Δ Anchor">★</span>` : "";
        const dotStyle = on
          ? `background:${col};border:1.5px solid ${col};`
          : `background:transparent;border:1.5px solid ${col};`;
        const pillBorder = on ? `border-color:${col};` : "";
        const nllTip = r.bestValLoss != null ? `Best NLL=${r.bestValLoss.toFixed(4)} — ` : "";
        return `<button type="button" class="run-pill ${on ? 'on' : 'off'}" data-rname="${esc(r.name)}" style="${pillBorder}" title="${nllTip}Click to toggle · Alt+Click to solo">` +
          `<span class="run-dot" style="margin-right:0;${dotStyle}"></span>` +
          `<span>${esc(r.name)}</span>${epTag}${liveTag}${starTag}</button>`;
      }).join("");

      pillsEl.querySelectorAll("button[data-rname]").forEach(btn => {
        btn.addEventListener("click", ev => toggleRun(btn.dataset.rname, ev.altKey || ev.metaKey));
      });

      document.querySelectorAll("#run-preset-group button[data-rpreset]").forEach(btn => {
        const names = presetNames(btn.dataset.rpreset);
        const match = names.length === state.visibleRuns.size && names.every(n => state.visibleRuns.has(n));
        btn.classList.toggle("active", match);
      });
    }

    function renderLeaderboard() {
      const table = document.getElementById("leaderboard-table");
      const activeRuns = visibleRuns();
      const anchor = getAnchorRunObj();
      const anchorLoss = anchor && anchor.bestValLoss != null ? anchor.bestValLoss : null;

      document.getElementById("leaderboard-subtitle").textContent =
        anchor ? `(Δ measured vs ★ ${anchor.name}${anchorLoss != null ? " = " + anchorLoss.toFixed(4) : ""})` : "";

      const isPeakScope = state.leaderboardScope !== "best_nll";
      const rowsData = activeRuns.map(r => {
        const daBleu = isPeakScope ? r.bestDaEnBleu : (r.nllBestDaEnBleu ?? r.bestDaEnBleu);
        const enBleu = isPeakScope ? r.bestEnDaBleu : (r.nllBestEnDaBleu ?? r.bestEnDaBleu);
        const meanBleu = (daBleu != null && enBleu != null)
          ? 0.5 * (daBleu + enBleu)
          : (daBleu ?? enBleu ?? -1);
        const nllAx = r.axisScores || {};
        const peakAx = r.peakAxisScores || nllAx;
        const ax = isPeakScope ? peakAx : nllAx;
        const nllGood = r.nllBestGoodProbes != null ? r.nllBestGoodProbes : runTotalGoodBadges(r);
        const peakGood = r.peakGoodProbes != null ? r.peakGoodProbes : Math.max(nllGood, runTotalGoodBadges(r));
        const prag = isPeakScope ? peakGood : nllGood;
        return {
          r,
          nll: r.bestValLoss != null ? r.bestValLoss : 999,
          bleu: meanBleu,
          daBleu,
          enBleu,
          mastery: ax.composite != null ? ax.composite : 0,
          ax,
          nllAx,
          peakAx,
          prag,
          nllGood,
          peakGood,
          step: r.latestStep,
          speed: r.meanTokPerSec || 0,
        };
      });

      rowsData.sort((a, b) => {
        let cmp = 0;
        if (state.sortBy === "nll") cmp = a.nll - b.nll;
        else if (state.sortBy === "bleu") cmp = b.bleu - a.bleu;
        else if (state.sortBy === "mastery") cmp = b.mastery - a.mastery;
        else if (state.sortBy === "prag") cmp = b.prag - a.prag;
        else if (state.sortBy === "step") cmp = b.step - a.step;
        else if (state.sortBy === "speed") cmp = b.speed - a.speed;
        else cmp = a.r.name.localeCompare(b.r.name);
        return state.sortAsc ? cmp : -cmp;
      });

      const arrow = col => state.sortBy === col ? (state.sortAsc ? " ▴" : " ▾") : "";

      const trs = rowsData.map(({ r, daBleu, enBleu, prag, nllGood, peakGood, mastery, ax, nllAx, peakAx }) => {
        const col = runColor(r);
        const pct = Math.min(100, (100 * r.latestStep / Math.max(1, r.maxSteps))).toFixed(0);
        const epTxt = r.latestEpoch != null ? `${fmtEpoch(r.latestEpoch)} ep` : "—";
        const nllTxt = r.bestValLoss != null
          ? `<strong>${r.bestValLoss.toFixed(4)}</strong> <span class="sub mono">@${(r.bestEvalStep / 1000).toFixed(0)}k</span>`
          : "<span class='sub'>warming up…</span>";
        let deltaHtml = "—";
        if (anchor && r.name === anchor.name) {
          deltaHtml = `<span class="sub mono">★ anchor</span>`;
        } else if (r.bestValLoss != null && anchorLoss != null) {
          const d = r.bestValLoss - anchorLoss;
          const cls = d < -0.0005 ? "delta-good" : (d > 0.0005 ? "delta-bad" : "sub");
          deltaHtml = `<span class="mono ${cls}">${d >= 0 ? "+" : ""}${d.toFixed(4)}</span>`;
        }
        let bleuHtml = "—";
        if (daBleu != null || enBleu != null) {
          const daStr = daBleu != null ? daBleu.toFixed(1) : "—";
          const enStr = enBleu != null ? enBleu.toFixed(1) : "—";
          let stepSub = "";
          if (isPeakScope && (r.bestDaEnBleuStep || r.bestEnDaBleuStep)) {
            const sDa = r.bestDaEnBleuStep ? `@${Math.round(r.bestDaEnBleuStep / 1000)}k` : "";
            const sEn = r.bestEnDaBleuStep ? `@${Math.round(r.bestEnDaBleuStep / 1000)}k` : "";
            const stepPair = (sDa && sEn && sDa === sEn) ? sDa : `${sDa || "—"}/${sEn || "—"}`;
            const nllDiff = (r.nllBestDaEnBleu != null && r.nllBestEnDaBleu != null &&
              (Math.abs((r.bestDaEnBleu || 0) - r.nllBestDaEnBleu) >= 0.15 || Math.abs((r.bestEnDaBleu || 0) - r.nllBestEnDaBleu) >= 0.15))
              ? ` · @NLL ${r.nllBestDaEnBleu.toFixed(1)}/${r.nllBestEnDaBleu.toFixed(1)}`
              : "";
            stepSub = `<div class="sub mono" style="font-size:10px;white-space:nowrap;">${esc(stepPair + nllDiff)}</div>`;
          } else if (!isPeakScope && r.bestDaEnBleu != null && r.bestEnDaBleu != null) {
            stepSub = `<div class="sub mono" style="font-size:10px;white-space:nowrap;">peak ${r.bestDaEnBleu.toFixed(1)}/${r.bestEnDaBleu.toFixed(1)}</div>`;
          }
          bleuHtml = `<strong>${esc(daStr)} / ${esc(enStr)}</strong>${stepSub}`;
        }
        const tps = r.meanTokPerSec > 0 ? `${Math.round(r.meanTokPerSec / 1000)}k/s` : "—";
        const live = r.isActive ? ` <span class="live-badge">● LIVE</span>` : "";
        const isAnchor = anchor && r.name === anchor.name;
        const axTip = `Semantic: ${(ax.semantic || 0).toFixed(1)}% · Syntactic: ${(ax.syntactic || 0).toFixed(1)}% · Pragmatic: ${(ax.pragmatic || 0).toFixed(1)}% · Lexical: ${(ax.lexical || 0).toFixed(1)}% · Morphology: ${(ax.morphology || 0).toFixed(1)}%`;
        const axSub = `S:${(ax.semantic || 0).toFixed(0)} Y:${(ax.syntactic || 0).toFixed(0)} P:${(ax.pragmatic || 0).toFixed(0)} L:${(ax.lexical || 0).toFixed(0)} M:${(ax.morphology || 0).toFixed(0)}`;
        const mTag = isPeakScope ? (r.peakMasteryTag || "") : (r.nllBestTag || "");
        const nllComp = nllAx && nllAx.composite != null ? nllAx.composite : mastery;
        const peakComp = peakAx && peakAx.composite != null ? peakAx.composite : mastery;
        const mAlt = (isPeakScope && Math.abs(peakComp - nllComp) >= 0.15)
          ? ` · @NLL ${nllComp.toFixed(1)}%`
          : (!isPeakScope && Math.abs(peakComp - nllComp) >= 0.15 ? ` · peak ${peakComp.toFixed(1)}%` : "");
        const gTag = isPeakScope ? (r.peakGoodTag || "") : (r.nllBestTag || "");
        const gAlt = (isPeakScope && peakGood !== nllGood)
          ? `<div class="sub mono" style="font-size:10px;white-space:nowrap;">@NLL: ${nllGood}/${DATA.prompts.length}</div>`
          : (!isPeakScope && peakGood !== nllGood
            ? `<div class="sub mono" style="font-size:10px;white-space:nowrap;">peak: ${peakGood}/${DATA.prompts.length} ${esc(r.peakGoodTag || "")}</div>`
            : "");

        return `<tr>
          <td style="white-space:nowrap;">
            <button type="button" class="star-btn ${isAnchor ? 'is-anchor' : ''}" data-set-anchor="${esc(r.name)}" title="Set ${esc(r.name)} as ★ Δ Anchor">★</button>
            <span class="run-dot" style="background:${col};margin-left:3px;"></span>
            <strong>${esc(r.name)}</strong>${live}
          </td>
          <td class="mono sub" style="font-size:11.5px;max-width:310px;">${esc(r.optimizerDesc)}</td>
          <td style="min-width:136px;">
            <div class="mono" style="font-size:11.5px;">${r.latestStep.toLocaleString()} / ${r.maxSteps.toLocaleString()} (${pct}%)</div>
            <div class="progress-track" style="margin:4px 0 0 0;height:5px;">
              <div class="progress-bar" style="width:${pct}%;background:${col};"></div>
            </div>
          </td>
          <td class="mono">${esc(epTxt)}</td>
          <td class="mono">${nllTxt}</td>
          <td>${deltaHtml}</td>
          <td class="mono">${bleuHtml}</td>
          <td class="mono" title="${esc(axTip)}">
            <strong>${mastery.toFixed(1)}%</strong>${mTag ? ` <span class="sub mono" style="font-size:10.5px;">${esc(mTag)}</span>` : ""}
            <div class="sub" style="font-size:10px;white-space:nowrap;">${axSub}${esc(mAlt)}</div>
          </td>
          <td class="mono" style="white-space:nowrap;">
            <span class="badge badge-good" style="margin-left:0;">✓ ${prag}/${DATA.prompts.length}</span>${gTag ? ` <span class="sub mono" style="font-size:10.5px;">${esc(gTag)}</span>` : ""}
            ${gAlt}
          </td>
          <td class="mono sub">${esc(tps)}</td>
          <td style="white-space:nowrap;">
            <button type="button" class="mini-btn" data-solo-run="${esc(r.name)}" title="Solo this run">Solo</button>
            ${activeRuns.length > 1 ? `<button type="button" class="mini-btn" data-hide-run="${esc(r.name)}" title="Hide this run">Hide</button>` : ""}
          </td>
        </tr>`;
      }).join("");

      const bleuColHdr = isPeakScope ? "Peak BLEU (da→en / en→da)" : "BLEU @ Best-NLL (da→en / en→da)";
      const mastColHdr = isPeakScope ? "Peak 5-Axis Mastery" : "5-Axis Mastery @ NLL";
      const pragColHdr = isPeakScope ? "Peak Probes ✓" : "Probes ✓ @ NLL";

      table.innerHTML = `
        <thead>
          <tr>
            <th class="sortable-th" data-sort="name">Run${arrow("name")}</th>
            <th>Optimizer &amp; Schedule</th>
            <th class="sortable-th" data-sort="step">Progress${arrow("step")}</th>
            <th>Epochs</th>
            <th class="sortable-th" data-sort="nll">Best Val NLL${arrow("nll")}</th>
            <th>Δ vs ★</th>
            <th class="sortable-th" data-sort="bleu">${bleuColHdr}${arrow("bleu")}</th>
            <th class="sortable-th" data-sort="mastery" title="Weighted 5-axis diagnostic benchmark score (Semantic / Syntactic / Pragmatic / Lexical / Morphology)">${mastColHdr}${arrow("mastery")}</th>
            <th class="sortable-th" data-sort="prag">${pragColHdr}${arrow("prag")}</th>
            <th class="sortable-th" data-sort="speed">Speed${arrow("speed")}</th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody>${trs}</tbody>`;

      table.querySelectorAll("th[data-sort]").forEach(th => {
        th.addEventListener("click", () => {
          const col = th.dataset.sort;
          if (state.sortBy === col) state.sortAsc = !state.sortAsc;
          else {
            state.sortBy = col;
            state.sortAsc = (col === "nll" || col === "name");
          }
          savePersistedState();
          renderLeaderboard();
        });
      });
      table.querySelectorAll("button[data-set-anchor]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.anchorRun = btn.dataset.setAnchor;
          savePersistedState();
          renderAll();
        });
      });
      table.querySelectorAll("button[data-solo-run]").forEach(btn => {
        btn.addEventListener("click", () => toggleRun(btn.dataset.soloRun, true));
      });
      table.querySelectorAll("button[data-hide-run]").forEach(btn => {
        btn.addEventListener("click", () => toggleRun(btn.dataset.hideRun, false));
      });
    }

    function renderRunCards() {
      const el = document.getElementById("run-cards");
      document.getElementById("toggle-cards-btn").textContent = state.showCards ? "Hide Cards" : "Show Cards";
      if (!state.showCards) {
        el.style.display = "none";
        return;
      }
      el.style.display = "grid";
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
        const featTagsHtml = (Array.isArray(r.featureTags) && r.featureTags.length > 0)
          ? `<div class="feat-tags">${r.featureTags.map(ft => {
              const tone = ["good", "warn", "info", "violet", "muted"].includes(ft.tone) ? ft.tone : "muted";
              return `<span class="feat-pill ${tone}" title="${esc(ft.tip || ft.label)}">${esc(ft.label)}</span>`;
            }).join("")}</div>`
          : "";
        return `
          <div class="card">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
              <div style="font-weight:700;font-size:15px;">
                <span class="run-dot" style="background:${color}"></span>${esc(r.name)}${r.isActive ? ' <span class="live-badge">● LIVE</span>' : ''}
              </div>
              <div style="display:flex;align-items:center;gap:7px;">
                <span class="mono sub">${r.latestStep.toLocaleString()} / ${r.maxSteps.toLocaleString()} (${pct}%)</span>
                ${hideBtn}
              </div>
            </div>
            ${featTagsHtml}
            <div class="mono sub" style="margin-top:5px;">${esc(r.optimizerDesc)}</div>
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

    const chartControllers = {};

    function formatXCoord(xv) {
      if (state.xAxis === "epoch") return `${xv < 2 ? xv.toFixed(2) : xv.toFixed(1)} ep`;
      if (state.xAxis === "log_epoch") {
        const ep = Math.pow(10, xv);
        return `${ep < 2 ? ep.toFixed(2) : ep.toFixed(1)} ep`;
      }
      return xv >= 1000 ? `${(xv / 1000).toFixed(xv % 1000 === 0 ? 0 : 1)}k` : `${Math.round(xv)}`;
    }

    function isChartZoomed() {
      return Boolean(state.zoomX || state.zoomYLoss || state.zoomYBleu || state.zoomYCap);
    }

    function resetChartZoom() {
      state.zoomX = null;
      state.zoomYLoss = null;
      state.zoomYBleu = null;
      state.zoomYCap = null;
      state.xWinPreset = "full";
      savePersistedState();
      syncControlButtonsFromState();
      renderCharts();
    }

    function applyXWinPreset(preset) {
      state.zoomYLoss = null;
      state.zoomYBleu = null;
      state.zoomYCap = null;
      if (preset === "full") {
        state.zoomX = null;
        state.xWinPreset = "full";
      } else if (preset === "15k") {
        state.xAxis = "step";
        state.zoomX = [1000, 15000];
        state.xWinPreset = "15k";
      } else if (preset === "3k_25k") {
        state.xAxis = "step";
        state.zoomX = [3000, 25000];
        state.xWinPreset = "3k_25k";
      } else if (preset === "40k") {
        state.xAxis = "step";
        state.zoomX = [1000, 40000];
        state.xWinPreset = "40k";
      } else if (preset === "live") {
        const liveRuns = DATA.runs.filter(r => r.isActive && Object.keys(r.evals).length > 0);
        if (liveRuns.length > 0) {
          const xs = liveRuns.flatMap(r => Object.values(r.evals).map(e => pointX(e)));
          const minLive = state.xAxis === "step" ? 1000 : Math.min(...xs);
          const maxLive = Math.max(...xs);
          const pad = state.xAxis === "step" ? 1000 : Math.max(0.03, (maxLive - minLive) * 0.04);
          state.zoomX = [minLive, maxLive + pad];
        } else {
          state.xAxis = "step";
          state.zoomX = [1000, 60000];
        }
        state.xWinPreset = "live";
      }
      savePersistedState();
      syncControlButtonsFromState();
      renderCharts();
    }

    function updateZoomBadges() {
      const zoomed = isChartZoomed();
      const resetBtn = document.getElementById("reset-zoom-btn");
      if (resetBtn) {
        resetBtn.classList.toggle("is-zoomed", zoomed);
        resetBtn.textContent = state.zoomX
          ? `↺ Reset Zoom (${formatXCoord(state.zoomX[0])}–${formatXCoord(state.zoomX[1])})`
          : (zoomed ? "↺ Reset Y-Zoom" : "↺ Reset Zoom");
      }
      const lossBadge = document.getElementById("loss-zoom-badge");
      if (lossBadge) {
        if (state.zoomYLoss) {
          lossBadge.textContent = `2D Box Zoom (Y: ${state.zoomYLoss[0].toFixed(3)}..${state.zoomYLoss[1].toFixed(3)}) · dblclick reset`;
        } else if (state.zoomX) {
          lossBadge.textContent = `X: ${formatXCoord(state.zoomX[0])}..${formatXCoord(state.zoomX[1])} (Auto-Fit Y) · Shift+Drag pan`;
        } else {
          lossBadge.textContent = "Drag box/span or Wheel to zoom";
        }
      }
      const bleuBadge = document.getElementById("bleu-zoom-badge");
      if (bleuBadge) {
        if (state.zoomYBleu) {
          bleuBadge.textContent = `2D Box Zoom (Y: ${state.zoomYBleu[0].toFixed(1)}..${state.zoomYBleu[1].toFixed(1)}) · dblclick reset`;
        } else if (state.zoomX) {
          bleuBadge.textContent = `Synced X: ${formatXCoord(state.zoomX[0])}..${formatXCoord(state.zoomX[1])} (Auto-Fit Y)`;
        } else {
          bleuBadge.textContent = "Synced X-zoom";
        }
      }
      const capBadge = document.getElementById("reasoning-zoom-badge");
      if (capBadge) {
        if (state.zoomYCap) {
          capBadge.textContent = `2D Box Zoom (Y: ${state.zoomYCap[0].toFixed(1)}%..${state.zoomYCap[1].toFixed(1)}%) · dblclick reset`;
        } else if (state.zoomX) {
          capBadge.textContent = `Synced X: ${formatXCoord(state.zoomX[0])}..${formatXCoord(state.zoomX[1])} (Auto-Fit Y)`;
        } else {
          capBadge.textContent = "Synced X-zoom";
        }
      }
    }

    const HOVER_BAR_MIN_PX = 36;
    const HOVER_BAR_MAX_PX = 148;
    const DEFAULT_CHART_HOVER_HTML =
      '<span class="sub">Drag on either chart to box/range-zoom &middot; Wheel to zoom around cursor &middot; Shift+Drag to pan &middot; Double-click to reset.</span>';
    let lastChartHoverHtml = DEFAULT_CHART_HOVER_HTML;
    let lockedChartHoverPx = 0;

    function buildWorstCaseChartHoverHtml() {
      const activeRuns = visibleRuns();
      if (!activeRuns.length) return DEFAULT_CHART_HOVER_HTML;
      const anchor = getAnchorRunObj();
      const items = activeRuns.map((r, idx) => {
        const isAnchor = Boolean(anchor && r.name === anchor.name);
        const dTag = isAnchor
          ? ' <span class="sub">(★)</span>'
          : ' <span class="delta-good">(+0.0000)</span>';
        const rankStr = activeRuns.length > 1 ? `<span class="sub">#${idx + 1}</span> ` : "";
        return `<span>${rankStr}<span class="run-dot" style="background:${runColor(r)};margin-right:4px;"></span><strong>${esc(r.name)}</strong>: 0.0000${dTag} B=00.0/00.0 M=100%</span>`;
      });
      return `<span style="color:var(--accent);font-weight:700;">@ Step 300,000:</span> ` + items.join(" &middot; ");
    }

    function syncHoverBarHeight() {
      const bar = document.getElementById("chart-hover-bar");
      const sec = document.getElementById("sec-overview");
      if (!bar || (sec && sec.style.display === "none")) return;

      const prevScroll = bar.scrollTop || 0;
      bar.style.height = "auto";
      bar.style.minHeight = HOVER_BAR_MIN_PX + "px";

      bar.innerHTML = DEFAULT_CHART_HOVER_HTML;
      const hHint = Number(bar.offsetHeight) || 0;

      bar.innerHTML = buildWorstCaseChartHoverHtml();
      const hWorst = Number(bar.offsetHeight) || 0;

      const targetPx = Math.min(
        HOVER_BAR_MAX_PX,
        Math.max(HOVER_BAR_MIN_PX, hHint, hWorst)
      );
      lockedChartHoverPx = targetPx;
      bar.style.height = targetPx + "px";
      bar.style.minHeight = targetPx + "px";
      bar.innerHTML = lastChartHoverHtml || DEFAULT_CHART_HOVER_HTML;
      if (prevScroll) bar.scrollTop = prevScroll;
    }

    function _ratchetChartHoverBar(bar) {
      const sh = Number(bar.scrollHeight) || 0;
      if (sh > lockedChartHoverPx && lockedChartHoverPx < HOVER_BAR_MAX_PX) {
        lockedChartHoverPx = Math.min(HOVER_BAR_MAX_PX, sh + 2);
        bar.style.height = lockedChartHoverPx + "px";
        bar.style.minHeight = lockedChartHoverPx + "px";
      }
    }

    function updateHoverInspector(step) {
      const bar = document.getElementById("chart-hover-bar");
      if (!bar) return;
      const activeRuns = visibleRuns();
      const anchor = getAnchorRunObj();
      const anchorEv = anchor && anchor.evals ? anchor.evals[String(step)] : null;
      const anchorLoss = anchorEv ? anchorEv.valLoss : null;

      const entries = activeRuns.map(r => {
        const ev = r.evals[String(step)];
        if (!ev) return null;
        return { r, ev };
      }).filter(Boolean);

      if (!entries.length) return;
      entries.sort((a, b) => a.ev.valLoss - b.ev.valLoss);

      const items = entries.map(({ r, ev }, idx) => {
        let dTag = "";
        if (anchor && r.name !== anchor.name && anchorLoss != null) {
          const diff = ev.valLoss - anchorLoss;
          const cls = diff < -0.0005 ? "delta-good" : (diff > 0.0005 ? "delta-bad" : "sub");
          dTag = ` <span class="${cls}">(${diff >= 0 ? "+" : ""}${diff.toFixed(4)})</span>`;
        } else if (anchor && r.name === anchor.name) {
          dTag = ` <span class="sub">(★)</span>`;
        }
        const bStr = (ev.daEnBleu != null && ev.enDaBleu != null) ? ` B=${ev.daEnBleu.toFixed(1)}/${ev.enDaBleu.toFixed(1)}` : "";
        const mScore = ev.axisScores && ev.axisScores.composite != null ? ` M=${ev.axisScores.composite.toFixed(0)}%` : "";
        const rankStr = entries.length > 1 ? `<span class="sub">#${idx + 1}</span> ` : "";
        return `<span>${rankStr}<span class="run-dot" style="background:${runColor(r)};margin-right:4px;"></span><strong>${esc(r.name)}</strong>: ${ev.valLoss.toFixed(4)}${dTag}${bStr}${mScore}</span>`;
      });

      lastChartHoverHtml = `<span style="color:var(--accent);font-weight:700;">@ Step ${Number(step).toLocaleString()}:</span> ` + items.join(" &middot; ");
      bar.innerHTML = lastChartHoverHtml;
      _ratchetChartHoverBar(bar);
    }

    function updateHoverInspectorAtEpochX(targetX, maxTolX) {
      const bar = document.getElementById("chart-hover-bar");
      if (!bar) return;
      const activeRuns = visibleRuns();
      const entries = [];
      activeRuns.forEach(r => {
        let bestEv = null;
        let bestDist = Infinity;
        Object.values(r.evals).forEach(ev => {
          if (ev.epoch == null) return;
          const d = Math.abs(pointX(ev) - targetX);
          if (d < bestDist) {
            bestDist = d;
            bestEv = ev;
          }
        });
        if (bestEv && bestDist <= maxTolX) {
          entries.push({ r, ev: bestEv });
        }
      });
      if (!entries.length) return;
      entries.sort((a, b) => a.ev.valLoss - b.ev.valLoss);
      const epDisp = state.xAxis === "log_epoch" ? Math.pow(10, targetX) : targetX;
      const items = entries.map(({ r, ev }, idx) => {
        const rankStr = entries.length > 1 ? `<span class="sub">#${idx + 1}</span> ` : "";
        return `<span>${rankStr}<span class="run-dot" style="background:${runColor(r)};margin-right:4px;"></span><strong>${esc(r.name)}</strong>: ${ev.valLoss.toFixed(4)} <span class="sub">(@${(ev.step / 1000).toFixed(0)}k)</span></span>`;
      });
      lastChartHoverHtml = `<span style="color:var(--accent);font-weight:700;">@ ~${fmtEpoch(epDisp)} ep:</span> ` + items.join(" &middot; ");
      bar.innerHTML = lastChartHoverHtml;
      _ratchetChartHoverBar(bar);
    }

    function syncChartsCrosshair(hoverX, spanX) {
      const mode = state.xAxis || "step";
      if (mode === "step") {
        let bestStep = null;
        let bestDist = Infinity;
        visibleRuns().forEach(r => {
          Object.keys(r.evals).forEach(sk => {
            const s = Number(sk);
            const d = Math.abs(s - hoverX);
            if (d < bestDist) {
              bestDist = d;
              bestStep = s;
            }
          });
        });
        if (bestStep == null) return;
        Object.values(chartControllers).forEach(ctrl => ctrl.showCrosshair(bestStep, bestStep));
        updateHoverInspector(bestStep);
      } else {
        const tol = Math.max(0.02, spanX * 0.1);
        Object.values(chartControllers).forEach(ctrl => ctrl.showCrosshair(hoverX, null, tol));
        updateHoverInspectorAtEpochX(hoverX, tol);
      }
    }

    function hideChartsCrosshair() {
      Object.values(chartControllers).forEach(ctrl => ctrl.hideCrosshair());
    }

    function renderLineChart(containerId, seriesList, yLabelFmt, opts = {}) {
      const container = document.getElementById(containerId);
      const ptsAll = seriesList.flatMap(s => s.points);
      if (!ptsAll.length) {
        delete chartControllers[containerId];
        container.innerHTML = `<div class="sub">No evaluation points logged yet.</div>`;
        return;
      }
      const mode = state.xAxis || "step";
      const showEndEpoch = Boolean(opts.showEndEpoch);
      const W = 620, H = 276, padL = 50, padR = showEndEpoch ? 58 : 20, padT = 14, padB = 34;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;

      const dataMinX = Math.min(...ptsAll.map(p => p.x));
      const dataMaxX = Math.max(...ptsAll.map(p => p.x));
      let minX = state.zoomX ? state.zoomX[0] : dataMinX;
      let maxX = state.zoomX ? state.zoomX[1] : dataMaxX;
      if (maxX <= minX) maxX = minX + (mode === "step" ? 1000 : 0.25);

      const activeZoomY = opts.getZoomY ? opts.getZoomY() : null;
      let minY, maxY;
      if (activeZoomY) {
        minY = activeZoomY[0];
        maxY = activeZoomY[1];
      } else {
        const visY = [];
        seriesList.forEach(s => {
          const pts = s.points;
          for (let i = 0; i < pts.length; i++) {
            const p = pts[i];
            if (p.x >= minX - 1e-9 && p.x <= maxX + 1e-9) {
              visY.push(p.y);
            }
            if (i > 0) {
              const p0 = pts[i - 1];
              if (p0.x < minX && p.x > minX) {
                visY.push(p0.y + ((minX - p0.x) / (p.x - p0.x)) * (p.y - p0.y));
              }
              if (p0.x < maxX && p.x > maxX) {
                visY.push(p0.y + ((maxX - p0.x) / (p.x - p0.x)) * (p.y - p0.y));
              }
            }
          }
        });
        const yPool = visY.length ? visY : ptsAll.map(p => p.y);
        minY = Math.min(...yPool);
        maxY = Math.max(...yPool);
        if (opts.yCap != null && maxY > opts.yCap) {
          maxY = Math.max(minY + 0.04, opts.yCap);
        }
        const minSpan = opts.minSpanY || 0.015;
        const spanY = Math.max(minSpan, maxY - minY);
        minY -= spanY * 0.07;
        maxY += spanY * 0.06;
      }
      if (maxY <= minY) maxY = minY + 0.02;

      const spanX = maxX - minX;
      const spanY = maxY - minY;
      const sx = x => padL + ((x - minX) / spanX) * plotW;
      const sy = y => padT + (1 - (y - minY) / spanY) * plotH;
      const clipId = `clip-${containerId}`;

      let grid = "";
      for (let i = 0; i <= 4; i++) {
        const yv = minY + (i / 4) * spanY;
        const py = sy(yv).toFixed(1);
        grid += `<line x1="${padL}" y1="${py}" x2="${W - padR}" y2="${py}" stroke="var(--border)" stroke-dasharray="3,3" stroke-width="1"/>`;
        grid += `<text x="${padL - 6}" y="${Number(py) + 4}" text-anchor="end" fill="var(--muted)" font-size="11">${yLabelFmt(yv, spanY)}</text>`;
      }

      if (opts.zeroLine && minY < 0 && maxY > 0) {
        const py0 = sy(0).toFixed(1);
        grid += `<line x1="${padL}" y1="${py0}" x2="${W - padR}" y2="${py0}" stroke="var(--run-star)" stroke-dasharray="5,3" stroke-opacity="0.72" stroke-width="1.2"/>`;
      }

      if (mode === "log_epoch") {
        const candidates = [0.015, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.25, 0.35, 0.5, 0.7, 1, 1.5, 2, 3, 5, 10, 20, 40];
        let lastPx = -999;
        candidates.forEach(epTick => {
          const lx = Math.log10(epTick);
          if (lx < minX - 0.01 || lx > maxX + 0.01) return;
          const pxNum = sx(Math.min(maxX, Math.max(minX, lx)));
          const isOne = epTick === 1;
          if (!isOne && pxNum - lastPx < 36) return;
          lastPx = pxNum;
          const px = pxNum.toFixed(1);
          grid += `<line x1="${px}" y1="${padT}" x2="${px}" y2="${H - padB}" stroke="${isOne ? 'var(--accent)' : 'var(--border)'}" stroke-dasharray="${isOne ? '4,3' : '2,4'}" stroke-opacity="${isOne ? '0.65' : '0.45'}" stroke-width="${isOne ? '1.3' : '1'}"/>`;
          grid += `<text x="${px}" y="${H - 10}" text-anchor="middle" fill="${isOne ? 'var(--accent)' : 'var(--muted)'}" font-weight="${isOne ? '700' : '400'}" font-size="10.5">${epTick}ep</text>`;
        });
      } else {
        const xTicks = 5;
        for (let i = 0; i <= xTicks; i++) {
          const xv = minX + (i / xTicks) * spanX;
          const px = sx(xv).toFixed(1);
          let lbl = "";
          if (mode === "epoch") {
            lbl = spanX < 0.6 ? `${xv.toFixed(2)}ep` : (xv < 2.5 ? `${xv.toFixed(1)}ep` : `${Math.round(xv)}ep`);
          } else if (spanX < 8000) {
            lbl = Math.round(xv).toLocaleString();
          } else if (spanX < 26000) {
            lbl = `${(xv / 1000).toFixed(1)}k`;
          } else {
            lbl = `${Math.round(xv / 1000)}k`;
          }
          grid += `<text x="${px}" y="${H - 10}" text-anchor="middle" fill="var(--muted)" font-size="11">${lbl}</text>`;
        }
        if (mode === "epoch" && minX < 1.0 && maxX > 1.05) {
          const px1 = sx(1.0).toFixed(1);
          grid += `<line x1="${px1}" y1="${padT}" x2="${px1}" y2="${H - padB}" stroke="var(--accent)" stroke-dasharray="4,3" stroke-opacity="0.55" stroke-width="1.2"/>`;
          grid += `<text x="${Number(px1) + 3}" y="${padT + 10}" text-anchor="start" fill="var(--accent)" font-size="10" font-weight="600">1ep</text>`;
        }
      }

      const fullSpanX = Math.max(1e-9, dataMaxX - dataMinX);
      const allY = ptsAll.map(p => p.y);
      const fullSpanY = Math.max(1e-9, Math.max(...allY) - Math.min(...allY));
      const isZoomed = Boolean(state.zoomX || activeZoomY || opts.yCap != null);
      let effZoomRatio = 1.0;
      if (isZoomed) {
        const relX = state.zoomX
          ? Math.min(spanX / fullSpanX, mode === "step" ? spanX / 120000 : 1.0)
          : 1.0;
        const relY = (activeZoomY || opts.yCap != null)
          ? Math.min(1.0, spanY / fullSpanY)
          : 1.0;
        effZoomRatio = Math.max(0.01, Math.min(1.0, Math.min(relX, relY)));
      }
      const strokeScale = opts.strokeScale || 1.0;
      const zT = isZoomed ? Math.pow(effZoomRatio, 0.48) : 1.0;
      const baseStrokeW = (0.78 + 0.87 * zT) * strokeScale;
      const starStrokeW = (1.18 + 0.97 * zT) * strokeScale;
      const baseDotR = (1.25 + 0.90 * zT) * strokeScale;
      const starDotR = (1.60 + 0.95 * zT) * strokeScale;
      const ringR = (1.95 + 0.95 * zT) * strokeScale;
      const ringStrokeW = (1.05 + 0.60 * zT) * strokeScale;
      const xhairDotR = (2.55 + 1.35 * zT) * strokeScale;
      const xhairStarR = (3.15 + 1.40 * zT) * strokeScale;

      const milestoneTargets = [1, 5, 10, 15, 20];
      const endLabels = [];
      const orderedSeries = [
        ...seriesList.filter(s => !s.isStar),
        ...seriesList.filter(s => s.isStar),
      ];

      const paths = orderedSeries.map(s => {
        if (!s.points.length) return "";
        const sw = s.isStar ? starStrokeW : baseStrokeW;
        const d = s.points.map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
        const dash = s.dashed
          ? `stroke-dasharray="${(3.4 * sw).toFixed(1)},${(2.6 * sw).toFixed(1)}"`
          : "";
        const starHalo = s.isStar
          ? `<path d="${d}" fill="none" stroke="var(--surface)" stroke-width="${(sw + 1.35 * strokeScale).toFixed(2)}" stroke-opacity="0.76" stroke-linejoin="round" stroke-linecap="round"/>`
          : "";

        let rings = "";
        if (!s.dashed && mode === "step") {
          milestoneTargets.forEach(m => {
            for (let k = 1; k < s.points.length; k++) {
              const p0 = s.points[k - 1], p1 = s.points[k];
              if (p0.epoch != null && p1.epoch != null && p0.epoch < m && p1.epoch >= m) {
                const t = (m - p0.epoch) / Math.max(1e-6, p1.epoch - p0.epoch);
                const xInterp = p0.x + t * (p1.x - p0.x);
                const yInterp = p0.y + t * (p1.y - p0.y);
                if (xInterp >= minX && xInterp <= maxX && yInterp >= minY && yInterp <= maxY) {
                  const mx = sx(xInterp).toFixed(1);
                  const my = sy(yInterp).toFixed(1);
                  rings += `<circle cx="${mx}" cy="${my}" r="${ringR.toFixed(2)}" fill="var(--surface)" stroke="${s.color}" stroke-width="${ringStrokeW.toFixed(2)}"><title>${esc(s.label)}: reached epoch ${m} (~step ${Math.round(p0.step + t * (p1.step - p0.step)).toLocaleString()})</title></circle>`;
                }
                break;
              }
            }
          });
        }

        const visPts = s.points.filter(p => p.x >= minX && p.x <= maxX && p.y >= minY && p.y <= maxY);
        const showDots = visPts.length <= 22;
        const dotR = (s.isStar ? starDotR : baseDotR).toFixed(2);
        const dots = showDots ? visPts.map(p =>
          `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="${dotR}" fill="${s.color}" fill-opacity="${s.isStar ? '0.96' : '0.88'}"/>`
        ).join("") : "";

        if (showEndEpoch && !s.dashed) {
          const last = s.points[s.points.length - 1];
          if (last && last.epoch != null && last.x >= minX && last.x <= maxX + spanX * 0.02 && last.y >= minY && last.y <= maxY) {
            endLabels.push({
              x: sx(Math.min(maxX, last.x)),
              y: Math.min(H - padB, Math.max(padT + 6, sy(last.y))),
              color: s.color,
              text: `${s.isStar ? "★ " : ""}ep ${fmtEpoch(last.epoch)}`,
            });
          }
        }

        return `<g clip-path="url(#${clipId})">${starHalo}<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${sw.toFixed(2)}" stroke-linejoin="round" stroke-linecap="round" ${dash}/>${dots}${rings}</g>`;
      }).join("");

      endLabels.sort((a, b) => a.y - b.y);
      const minGap = 11.5;
      for (let i = 1; i < endLabels.length; i++) {
        if (endLabels[i].y - endLabels[i - 1].y < minGap) {
          endLabels[i].y = endLabels[i - 1].y + minGap;
        }
      }
      const endTagsSvg = endLabels.map(lbl => {
        const clampedY = Math.min(H - padB + 2, Math.max(padT + 6, lbl.y));
        return `<text x="${(lbl.x + 5).toFixed(1)}" y="${(clampedY + 3.5).toFixed(1)}" fill="${lbl.color}" font-size="10.2" font-weight="700" font-family="ui-monospace,monospace">${esc(lbl.text)}</text>`;
      }).join("");

      const legend = seriesList.map(s => `
        <span style="display:inline-flex;align-items:center;gap:5px;margin-right:12px;font-size:11.5px;color:${s.isStar ? 'var(--text);font-weight:650' : 'var(--muted)'};">
          <span style="display:inline-block;width:14px;height:${s.isStar ? '2.8px' : '2px'};background:${s.color};${s.dashed ? "border-top:2px dashed " + s.color + ";background:transparent;" : ""}"></span>
          ${s.isStar ? "★ " : ""}${esc(s.legendLabel || s.label)}
        </span>`).join("");

      container.innerHTML = `
        <svg class="chart-svg" viewBox="0 0 ${W} ${H}">
          <defs><clipPath id="${clipId}"><rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}"/></clipPath></defs>
          <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="transparent"/>
          ${grid}
          ${paths}
          ${endTagsSvg}
          <line class="xhair-line" x1="0" y1="${padT}" x2="0" y2="${H - padB}" stroke="var(--accent)" stroke-width="1.15" stroke-dasharray="3,3" stroke-opacity="0.8" style="display:none;pointer-events:none;"/>
          <g class="xhair-dots" clip-path="url(#${clipId})" style="pointer-events:none;"></g>
          <rect class="zoom-box" x="0" y="0" width="0" height="0" fill="rgba(56, 189, 248, 0.16)" stroke="var(--accent)" stroke-width="1.3" stroke-dasharray="4,2" style="display:none;pointer-events:none;"/>
        </svg>
        <div style="margin-top:6px;">${legend}</div>`;

      const svg = container.querySelector("svg");
      const xhairLine = svg.querySelector(".xhair-line");
      const xhairDots = svg.querySelector(".xhair-dots");
      const zoomBox = svg.querySelector(".zoom-box");

      function clientToSvg(ev, fixedRect) {
        const rect = fixedRect || svg.getBoundingClientRect();
        return {
          x: ((ev.clientX - rect.left) / Math.max(1, rect.width)) * W,
          y: ((ev.clientY - rect.top) / Math.max(1, rect.height)) * H,
        };
      }
      const clampPlotX = px => Math.max(padL, Math.min(W - padR, px));
      const clampPlotY = py => Math.max(padT, Math.min(H - padB, py));
      const pxToDataX = px => minX + ((clampPlotX(px) - padL) / plotW) * spanX;
      const pyToDataY = py => minY + (1 - (clampPlotY(py) - padT) / plotH) * spanY;

      chartControllers[containerId] = {
        showCrosshair(xCoord, exactStep, tolX = 0) {
          if (xCoord < minX || xCoord > maxX) {
            xhairLine.style.display = "none";
            xhairDots.innerHTML = "";
            return;
          }
          const px = sx(xCoord).toFixed(1);
          xhairLine.setAttribute("x1", px);
          xhairLine.setAttribute("x2", px);
          xhairLine.style.display = "block";

          const circles = [];
          orderedSeries.forEach(s => {
            let match = null;
            if (exactStep != null) {
              match = s.points.find(p => p.step === exactStep);
            } else {
              let bestD = Infinity;
              s.points.forEach(p => {
                const d = Math.abs(p.x - xCoord);
                if (d < bestD && d <= tolX) {
                  bestD = d;
                  match = p;
                }
              });
            }
            if (match && match.y >= minY && match.y <= maxY) {
              const cr = (s.isStar ? xhairStarR : xhairDotR).toFixed(2);
              circles.push(`<circle cx="${sx(match.x).toFixed(1)}" cy="${sy(match.y).toFixed(1)}" r="${cr}" fill="${s.color}" stroke="var(--surface)" stroke-width="${(1.3 * strokeScale).toFixed(2)}"/>`);
            }
          });
          xhairDots.innerHTML = circles.join("");
        },
        hideCrosshair() {
          xhairLine.style.display = "none";
          xhairDots.innerHTML = "";
        },
      };

      let dragSession = null;

      svg.addEventListener("mousemove", ev => {
        if (dragSession) return;
        const pt = clientToSvg(ev);
        if (pt.x < padL - 6 || pt.x > W - padR + 6 || pt.y < padT - 6 || pt.y > H - padB + 6) {
          hideChartsCrosshair();
          return;
        }
        syncChartsCrosshair(pxToDataX(pt.x), spanX);
      });

      svg.addEventListener("mouseleave", () => {
        if (!dragSession) hideChartsCrosshair();
      });

      svg.addEventListener("dblclick", ev => {
        ev.preventDefault();
        resetChartZoom();
      });

      svg.addEventListener("mousedown", ev => {
        if (ev.button !== 0 && ev.button !== 1) return;
        const initRect = svg.getBoundingClientRect();
        const pt = clientToSvg(ev, initRect);
        if (pt.x < padL || pt.x > W - padR || pt.y < padT || pt.y > H - padB) return;
        ev.preventDefault();

        const isPan = (ev.shiftKey || ev.button === 1) && (state.zoomX || activeZoomY);
        dragSession = {
          isPan,
          svgRect: initRect,
          rawStartX: pt.x,
          rawStartY: pt.y,
          startX: clampPlotX(pt.x),
          startY: clampPlotY(pt.y),
          curX: clampPlotX(pt.x),
          curY: clampPlotY(pt.y),
          initMinX: minX,
          initMaxX: maxX,
          initMinY: minY,
          initMaxY: maxY,
        };
        if (isPan) {
          svg.classList.add("is-panning");
          document.body.style.cursor = "grabbing";
        }

        const onMove = moveEv => {
          if (!dragSession) return;
          const cur = clientToSvg(moveEv, dragSession.svgRect);
          dragSession.curX = clampPlotX(cur.x);
          dragSession.curY = clampPlotY(cur.y);

          if (dragSession.isPan) {
            const dxData = -((cur.x - dragSession.rawStartX) / plotW) * spanX;
            const dyData = ((cur.y - dragSession.rawStartY) / plotH) * spanY;
            if (state.zoomX) {
              let nx0 = dragSession.initMinX + dxData;
              let nx1 = dragSession.initMaxX + dxData;
              const fullSpan = Math.max(1e-6, dataMaxX - dataMinX);
              if (nx0 < dataMinX) { nx1 += (dataMinX - nx0); nx0 = dataMinX; }
              if (nx1 > dataMaxX + fullSpan * 0.02) {
                const over = nx1 - (dataMaxX + fullSpan * 0.02);
                nx0 -= over;
                nx1 -= over;
              }
              state.zoomX = [nx0, nx1];
              state.xWinPreset = "custom";
            }
            if (activeZoomY && opts.setZoomY) {
              opts.setZoomY([dragSession.initMinY + dyData, dragSession.initMaxY + dyData]);
            }
            renderCharts();
            return;
          }

          const dx = Math.abs(dragSession.curX - dragSession.startX);
          const dy = Math.abs(dragSession.curY - dragSession.startY);
          if (dx < 6 && dy < 12) {
            zoomBox.style.display = "none";
            return;
          }
          hideChartsCrosshair();
          const bx = Math.min(dragSession.startX, dragSession.curX);
          const bw = Math.max(2, dx);
          const is2D = dy >= 16 && dx >= 8;
          const by = is2D ? Math.min(dragSession.startY, dragSession.curY) : padT;
          const bh = is2D ? Math.max(2, dy) : plotH;
          zoomBox.setAttribute("x", bx.toFixed(1));
          zoomBox.setAttribute("y", by.toFixed(1));
          zoomBox.setAttribute("width", bw.toFixed(1));
          zoomBox.setAttribute("height", bh.toFixed(1));
          zoomBox.style.display = "block";
        };

        const onUp = () => {
          window.removeEventListener("mousemove", onMove);
          window.removeEventListener("mouseup", onUp);
          svg.classList.remove("is-panning");
          document.body.style.cursor = "";
          zoomBox.style.display = "none";
          if (!dragSession) return;
          const sess = dragSession;
          dragSession = null;

          if (sess.isPan) {
            savePersistedState();
            syncControlButtonsFromState();
            return;
          }

          const dx = Math.abs(sess.curX - sess.startX);
          const dy = Math.abs(sess.curY - sess.startY);
          if (dx < 8) return;

          const x0 = pxToDataX(Math.min(sess.startX, sess.curX));
          const x1 = pxToDataX(Math.max(sess.startX, sess.curX));
          const minAllowedSpanX = mode === "step" ? 1200 : 0.02;
          if (x1 - x0 >= minAllowedSpanX * 0.25) {
            const cx = 0.5 * (x0 + x1);
            const half = Math.max(0.5 * (x1 - x0), 0.5 * minAllowedSpanX);
            state.zoomX = [Math.max(dataMinX, cx - half), cx + half];
            state.xWinPreset = "custom";
          }

          if (dy >= 16 && opts.setZoomY) {
            const y0 = pyToDataY(Math.max(sess.startY, sess.curY));
            const y1 = pyToDataY(Math.min(sess.startY, sess.curY));
            if (y1 > y0) {
              if (opts.clearOtherZoomY) opts.clearOtherZoomY();
              opts.setZoomY([y0, y1]);
            }
          } else {
            state.zoomYLoss = null;
            state.zoomYBleu = null;
            state.zoomYCap = null;
          }
          savePersistedState();
          syncControlButtonsFromState();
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

        const fullSpanX = Math.max(mode === "step" ? 2000 : 0.1, dataMaxX - dataMinX);

        if (ev.shiftKey && !ev.ctrlKey && !ev.metaKey && state.zoomX) {
          const panStep = (ev.deltaY > 0 ? 0.16 : -0.16) * spanX;
          let nx0 = minX + panStep;
          let nx1 = maxX + panStep;
          if (nx0 < dataMinX) { nx1 += (dataMinX - nx0); nx0 = dataMinX; }
          if (nx1 > dataMaxX) { nx0 -= (nx1 - dataMaxX); nx1 = dataMaxX; }
          state.zoomX = [Math.max(dataMinX, nx0), Math.min(dataMaxX, nx1)];
          state.xWinPreset = "custom";
          savePersistedState();
          syncControlButtonsFromState();
          renderCharts();
          return;
        }

        const factor = ev.deltaY < 0 ? 0.80 : 1.25;
        const cursorX = pxToDataX(pt.x);
        const cursorY = pyToDataY(pt.y);
        const relX = (clampPlotX(pt.x) - padL) / plotW;
        const relY = 1 - (clampPlotY(pt.y) - padT) / plotH;

        const newSpanX = spanX * factor;
        if (factor > 1 && newSpanX >= fullSpanX * 0.98) {
          state.zoomX = null;
          state.zoomYLoss = null;
          state.zoomYBleu = null;
          state.zoomYCap = null;
          state.xWinPreset = "full";
        } else {
          const minAllowedX = mode === "step" ? 2000 : 0.03;
          const clampedSpanX = Math.max(minAllowedX, Math.min(fullSpanX, newSpanX));
          let nx0 = cursorX - relX * clampedSpanX;
          let nx1 = nx0 + clampedSpanX;
          if (nx0 < dataMinX) { nx1 += (dataMinX - nx0); nx0 = dataMinX; }
          if (nx1 > dataMaxX) { nx0 -= (nx1 - dataMaxX); nx1 = dataMaxX; }
          state.zoomX = [Math.max(dataMinX, nx0), Math.min(dataMaxX, nx1)];
          state.xWinPreset = "custom";

          if ((activeZoomY || ev.altKey) && opts.setZoomY) {
            const newSpanY = Math.max(opts.minSpanY || 0.015, spanY * factor);
            const ny0 = cursorY - relY * newSpanY;
            opts.setZoomY([ny0, ny0 + newSpanY]);
          } else {
            state.zoomYLoss = null;
            state.zoomYBleu = null;
            state.zoomYCap = null;
          }
        }
        savePersistedState();
        syncControlButtonsFromState();
        renderCharts();
        syncChartsCrosshair(cursorX, state.zoomX ? (state.zoomX[1] - state.zoomX[0]) : fullSpanX);
      }, { passive: false });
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
      const anchor = getAnchorRunObj();
      const isDelta = state.lossMode === "delta" && anchor != null;

      document.getElementById("loss-chart-title").textContent = isDelta
        ? `Δ Validation NLL vs. ★ ${anchor.name} across ${axisTitle} (< 0 beats ★)`
        : `Validation NLL Loss vs. ${axisTitle} (lower is better)`;
      document.getElementById("bleu-chart-title").textContent =
        `Validation SacreBLEU vs. ${axisTitle} (solid: da→en, dashed: en→da)`;

      updateZoomBadges();
      syncHoverBarHeight();

      const yCap = (!isDelta && state.yZoom === "endgame")
        ? 1.75
        : ((!isDelta && state.yZoom === "mid") ? 2.25 : null);
      const activeRuns = visibleRuns();

      const lossSeries = activeRuns.map(r => {
        const epSuffix = r.latestEpoch != null ? ` (${fmtEpoch(r.latestEpoch)} ep)` : "";
        const evs = Object.values(r.evals).sort((a, b) => a.step - b.step);
        const pts = [];
        evs.forEach(e => {
          if (state.xAxis !== "step" && e.epoch == null) return;
          if (isDelta) {
            const aEv = anchor.evals[String(e.step)];
            if (!aEv) return;
            pts.push({ x: pointX(e), y: e.valLoss - aEv.valLoss, step: e.step, epoch: e.epoch });
          } else {
            pts.push({ x: pointX(e), y: e.valLoss, step: e.step, epoch: e.epoch });
          }
        });
        const isStar = Boolean(anchor && r.name === anchor.name);
        return {
          label: r.name,
          legendLabel: `${r.name}${epSuffix}`,
          color: runColor(r),
          isStar,
          dashed: isDelta && isStar,
          points: pts,
        };
      });

      const lossFmt = (v, sp) => {
        const dec = sp < 0.14 ? 3 : 2;
        if (isDelta) return `${v > 0 ? "+" : ""}${v.toFixed(dec)}`;
        return v.toFixed(dec);
      };
      renderLineChart("loss-chart", lossSeries, lossFmt, {
        showEndEpoch: true,
        yCap,
        zeroLine: isDelta,
        minSpanY: isDelta ? 0.01 : 0.015,
        getZoomY: () => state.zoomYLoss,
        setZoomY: v => { state.zoomYLoss = v; },
        clearOtherZoomY: () => { state.zoomYBleu = null; state.zoomYCap = null; },
      });

      const bleuSeries = [];
      activeRuns.forEach(r => {
        const col = runColor(r);
        const isStar = Boolean(anchor && r.name === anchor.name);
        const epSuffix = r.latestEpoch != null ? ` [${fmtEpoch(r.latestEpoch)}ep]` : "";
        const evs = Object.values(r.evals)
          .sort((a, b) => a.step - b.step)
          .filter(e => state.xAxis === "step" || e.epoch != null);
        bleuSeries.push({
          label: `${r.name} (da→en)`,
          legendLabel: `${r.name} da→en${epSuffix}`,
          color: col,
          isStar,
          dashed: false,
          points: evs.filter(e => e.daEnBleu != null).map(e => ({ x: pointX(e), y: e.daEnBleu, step: e.step, epoch: e.epoch })),
        });
        bleuSeries.push({
          label: `${r.name} (en→da)`,
          legendLabel: `${r.name} en→da`,
          color: col,
          isStar,
          dashed: true,
          points: evs.filter(e => e.enDaBleu != null).map(e => ({ x: pointX(e), y: e.enDaBleu, step: e.step, epoch: e.epoch })),
        });
      });
      renderLineChart("bleu-chart", bleuSeries, (v, sp) => v.toFixed(sp < 2.5 ? 2 : 1), {
        showEndEpoch: false,
        minSpanY: 0.5,
        getZoomY: () => state.zoomYBleu,
        setZoomY: v => { state.zoomYBleu = v; },
        clearOtherZoomY: () => { state.zoomYLoss = null; state.zoomYCap = null; },
      });

      function computeCommonPrompts(runsList) {
        const withEvals = runsList.filter(r => Object.keys(r.evals).length > 0);
        if (!withEvals.length) return DATA.prompts;
        const common = DATA.prompts.filter(p =>
          withEvals.every(r => {
            const evArr = Object.values(r.evals);
            let present = 0;
            for (let i = 0; i < evArr.length; i++) {
              if (evArr[i].credits && evArr[i].credits[p.key] !== undefined) present += 1;
            }
            return present >= Math.max(1, Math.ceil(evArr.length * 0.5));
          })
        );
        return common.length ? common : DATA.prompts;
      }

      function scoreEvalOnPrompts(ev, promptSubset, axKey) {
        if (!ev || !ev.credits || !promptSubset.length) return null;
        let earned = 0, possible = 0, count = 0;
        for (let i = 0; i < promptSubset.length; i++) {
          const p = promptSubset[i];
          const cred = ev.credits[p.key];
          if (cred === undefined) continue;
          count += 1;
          const ax = p.axes || {};
          if (axKey === "composite") {
            const w = (ax.semantic || 0) + (ax.syntactic || 0) + (ax.pragmatic || 0) + (ax.lexical || 0) + (ax.morphology || 0);
            earned += w * cred;
            possible += w;
          } else {
            const w = ax[axKey] || 0;
            earned += w * cred;
            possible += w;
          }
        }
        if (count === 0 || possible <= 0) return null;
        return (100.0 * earned) / possible;
      }

      const capSeries = [];
      const capMode = state.capAxis || "composite";
      const targetForCommon = capMode === "anchor_5axes"
        ? ([anchor || activeRuns[0]].filter(Boolean))
        : activeRuns;
      const commonSubset = computeCommonPrompts(targetForCommon);
      const useCommon = state.capScope === "common";
      const activeSubset = useCommon ? commonSubset : DATA.prompts;
      const commonBtn = document.getElementById("cap-common-btn");
      if (commonBtn) {
        commonBtn.textContent = `Common Probes (${commonSubset.length})`;
      }
      const scopeNote = useCommon
        ? `Common ${commonSubset.length}-probe denominator`
        : "All logged probes";

      if (capMode === "anchor_5axes") {
        const targetRun = anchor || activeRuns[0];
        document.getElementById("reasoning-chart-title").textContent = targetRun
          ? `5-Axis Capability Breakdown on ★ ${targetRun.name} vs. ${axisTitle} (${scopeNote})`
          : `5-Axis Capability Breakdown vs. ${axisTitle}`;
        if (targetRun) {
          const evs = Object.values(targetRun.evals)
            .sort((a, b) => a.step - b.step)
            .filter(e => (state.xAxis === "step" || e.epoch != null) && e.axisScores && e.axisScores.evaluated > 0);
          ["semantic", "syntactic", "pragmatic", "lexical", "morphology", "composite"].forEach(axKey => {
            const pts = [];
            evs.forEach(e => {
              const yv = useCommon ? scoreEvalOnPrompts(e, activeSubset, axKey) : (e.axisScores[axKey] || 0);
              if (yv != null) pts.push({ x: pointX(e), y: yv, step: e.step, epoch: e.epoch });
            });
            capSeries.push({
              label: AXIS_LABELS[axKey] || axKey,
              legendLabel: axKey === "composite" ? "Composite (dashed)" : (AXIS_LABELS[axKey] || axKey),
              color: AXIS_COLORS[axKey] || "var(--accent)",
              dashed: axKey === "composite",
              points: pts,
            });
          });
        }
      } else {
        const axLabel = AXIS_LABELS[capMode] || capMode;
        document.getElementById("reasoning-chart-title").textContent =
          `${axLabel} vs. ${axisTitle} (${scopeNote})`;
        activeRuns.forEach(r => {
          const epSuffix = r.latestEpoch != null ? ` (${fmtEpoch(r.latestEpoch)} ep)` : "";
          const evs = Object.values(r.evals)
            .sort((a, b) => a.step - b.step)
            .filter(e => (state.xAxis === "step" || e.epoch != null) && e.axisScores && e.axisScores.evaluated > 0);
          const pts = [];
          evs.forEach(e => {
            const yv = useCommon ? scoreEvalOnPrompts(e, activeSubset, capMode) : (e.axisScores[capMode] || 0);
            if (yv != null) pts.push({ x: pointX(e), y: yv, step: e.step, epoch: e.epoch });
          });
          capSeries.push({
            label: r.name,
            legendLabel: `${r.name}${epSuffix}`,
            color: runColor(r),
            isStar: Boolean(anchor && r.name === anchor.name),
            dashed: false,
            points: pts,
          });
        });
      }
      renderLineChart("reasoning-chart", capSeries, (v, sp) => `${v.toFixed(sp < 4 ? 1 : 0)}%`, {
        showEndEpoch: capMode !== "anchor_5axes",
        strokeScale: 0.72,
        minSpanY: 3.0,
        getZoomY: () => state.zoomYCap,
        setZoomY: v => { state.zoomYCap = v; },
        clearOtherZoomY: () => { state.zoomYLoss = null; state.zoomYBleu = null; },
      });
    }

    function promptPassesRowFilter(p, items) {
      if (state.search) {
        const hitPrompt = matchesSearch(p.title) || matchesSearch(p.src) || matchesSearch(p.reference) || matchesSearch(p.note);
        const hitItems = items.some(it =>
          matchesSearch(it.hyp) || ((it.ms || []).some(b => matchesSearch(b.text)))
        );
        if (!hitPrompt && !hitItems) return false;
      }
      if (state.rowFilter === "diff") {
        const hyps = items.map(it => (it.hyp || "").trim()).filter(Boolean);
        if (new Set(hyps).size <= 1) return false;
      } else if (state.rowFilter === "good") {
        if (!items.some(it => (it.ms || []).some(b => b.kind === "good"))) return false;
      } else if (state.rowFilter === "warn") {
        if (!items.some(it => (it.ms || []).some(b => b.kind === "warn"))) return false;
      }
      return true;
    }

    function bindTimelineJumpButtons(root) {
      root.querySelectorAll("[data-jump-pid]").forEach(el => {
        el.addEventListener("click", () => {
          state.module = "timeline";
          state.promptId = el.dataset.jumpPid;
          savePersistedState();
          syncControlButtonsFromState();
          renderVisibleModules();
          const sec = document.getElementById("sec-evolution");
          if (sec) sec.scrollIntoView({ behavior: "smooth", block: "start" });
        });
      });
    }

    function renderMilestoneMatrix() {
      const sec = document.getElementById("sec-matrix");
      const activeRuns = visibleRuns();
      const basePrompts = filteredPromptsBase();

      const filteredRows = [];
      basePrompts.forEach(p => {
        const runStats = activeRuns.map(r => ({ r, st: runPromptStats(r, p) }));
        const filterItems = runStats.map(x => ({ hyp: x.st.finalHyp, ms: x.st.finalMs }));
        if (!promptPassesRowFilter(p, filterItems)) return;
        filteredRows.push({ p, runStats });
      });

      const ths = activeRuns.map(r => {
        const tot = runTotalGoodBadges(r);
        return `<th>
          <div style="white-space:nowrap;">
            <span class="run-dot" style="background:${runColor(r)}"></span>${esc(r.name)}
          </div>
          <div class="mono" style="margin-top:3px;font-weight:500;">
            <span class="badge badge-good" style="margin-left:0;">✓ ${tot}/${DATA.prompts.length}</span>
          </div>
        </th>`;
      }).join("");

      const trs = filteredRows.map(({ p, runStats }) => {
        const tds = runStats.map(({ r, st }) => {
          if (!st.finalHyp && !st.loggedCount) {
            return `<td class="missing">—</td>`;
          }
          const cellCls = st.finalHasGood
            ? "matrix-cell-good"
            : (st.finalHasWarn ? "matrix-cell-warn" : "matrix-cell-neutral");
          const badgesHtml = st.finalMs.length
            ? renderBadges(st.finalMs).replace('margin-left: 6px', 'margin-left: 0')
            : `<span class="sub mono" style="font-size:11px;">neutral</span>`;
          let timingHtml = "";
          if (st.firstGoodStep != null) {
            timingHtml = `<div class="step-meta mono">1st ✓ @ ${(st.firstGoodStep / 1000).toFixed(0)}k &middot; ${st.goodCount}/${st.loggedCount} evals</div>`;
          } else if (st.loggedCount > 0) {
            timingHtml = `<div class="step-meta mono">0/${st.loggedCount} ✓ evals</div>`;
          }
          const tip = `${r.name} [${st.finalLabel}]: ${st.finalHyp}\n(Click to open full timeline)`;
          return `<td class="${cellCls}" data-jump-pid="${esc(p.id)}" title="${esc(tip)}">
            <div>${badgesHtml}</div>
            ${timingHtml}
          </td>`;
        }).join("");

        const rowTip = p.reference
          ? `REF: ${p.reference}\\n(Click to inspect full step-by-step timeline)`
          : "Click to inspect full step-by-step timeline";
        return `<tr>
          <td style="min-width:255px;max-width:325px;cursor:pointer;" data-jump-pid="${esc(p.id)}" title="${esc(rowTip)}">
            <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap;">
              <strong>${esc(p.title)}</strong>
              <span class="dir-tag mono">${esc(p.direction)}</span>
              ${catBadge(p.category)}
              ${axisLoadHtml(p.axes)}
            </div>
            <div class="sub" style="margin-top:3px;font-size:11.5px;">${esc(p.src)}</div>
          </td>
          ${tds}
        </tr>`;
      }).join("");

      sec.innerHTML = `
        <div class="prompt-block">
          <div class="prompt-head" style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;">
            <div>
              <div class="prompt-title">Pragmatic &amp; Lexical Milestone Matrix (${filteredRows.length} / ${DATA.prompts.length} probes)</div>
              <div class="prompt-note">Hover any cell to preview the run's saved beam translation; click any cell or probe title to jump straight to its step-by-step Canary Timeline.</div>
            </div>
          </div>
          ${filteredRows.length ? `
          <div class="table-scroll" style="max-height:74vh;">
            <table>
              <thead><tr><th>Probe / Canary</th>${ths}</tr></thead>
              <tbody>${trs}</tbody>
            </table>
          </div>` : `<div style="padding:16px;" class="sub">No probes match the active category / direction / search filter.</div>`}
        </div>`;

      bindTimelineJumpButtons(sec);
    }

    function renderSavedCheckpoints() {
      const cols = [];
      visibleRuns().forEach(r => {
        (r.savedCheckpoints || []).forEach(sc => {
          cols.push({ runName: r.name, color: runColor(r), isActive: r.isActive, sc });
        });
      });
      const sec = document.getElementById("saved-section");
      if (!cols.length) {
        sec.innerHTML = `<div class="card sub">No saved <code>best.pt</code> / <code>latest.pt</code> beam-search evaluations available for the selected runs.</div>`;
        return;
      }

      const anchorObj = getAnchorRunObj();
      const anchorCol = (anchorObj && cols.find(c => c.runName === anchorObj.name && c.sc.label === "best.pt"))
        || (anchorObj && cols.find(c => c.runName === anchorObj.name))
        || cols[0];

      const prompts = filteredPromptsBase().filter(p => {
        const items = cols.map(c => ({
          hyp: c.sc.translations[p.key] || "",
          ms: (c.sc.milestones && c.sc.milestones[p.key]) || [],
        }));
        return promptPassesRowFilter(p, items);
      });

      if (!prompts.length) {
        sec.innerHTML = `<div class="card sub">No prompts match the current filter in Beam Head-to-Head view.</div>`;
        return;
      }

      if (state.savedLayout === "stacked") {
        sec.innerHTML = prompts.map(p => {
          const anchorHyp = anchorCol ? (anchorCol.sc.translations[p.key] || "").trim() : "";
          const rowsHtml = cols.map(c => {
            const hyp = c.sc.translations[p.key] || "";
            const ms = (c.sc.milestones && c.sc.milestones[p.key]) || [];
            const isAnchorCol = anchorCol && c === anchorCol;
            const sameAsAnchor = !isAnchorCol && anchorHyp && hyp.trim() === anchorHyp && cols.length >= 3;
            const starHtml = isAnchorCol ? ` <span style="color:#facc15;" title="★ Δ Anchor">★</span>` : "";
            const sameTag = sameAsAnchor ? ` <span class="sub mono" style="font-size:10.5px;">(= ★)</span>` : "";
            return `
              <div class="stacked-row ${sameAsAnchor ? 'same-as-anchor' : ''}">
                <div class="mono" style="font-size:12px;">
                  <span class="run-dot" style="background:${c.color}"></span>
                  <strong>${esc(c.runName)}</strong><span class="sub">/${esc(c.sc.label)}</span>${starHtml}
                  <div class="sub" style="font-size:11px;margin-left:15px;">s=${c.sc.step.toLocaleString()} &middot; B${c.sc.beams}</div>
                </div>
                <div style="font-size:13.5px;">
                  ${hyp ? esc(hyp) : '<span class="missing">—</span>'}${renderBadges(ms)}${sameTag}
                </div>
              </div>`;
          }).join("");

          return `
            <div class="prompt-block">
              <div class="prompt-head" style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-start;gap:8px;">
                <div>
                  <div class="prompt-title">
                    <span>${esc(p.title)}</span>
                    <span class="dir-tag mono">${esc(p.direction)}</span>
                    ${catBadge(p.category)}
                    ${axisLoadHtml(p.axes)}
                  </div>
                  <div class="prompt-src">SRC: ${esc(p.src)}</div>
                  ${p.reference ? `<div class="prompt-ref">REF: ${esc(p.reference)}</div>` : ""}
                  ${p.note ? `<div class="prompt-note">${esc(p.note)}</div>` : ""}
                </div>
                <button type="button" class="mini-btn" data-jump-pid="${esc(p.id)}">Timeline →</button>
              </div>
              <div>${rowsHtml}</div>
            </div>`;
        }).join("");
      } else {
        const ths = cols.map(c => `
          <th>
            <span class="run-dot" style="background:${c.color}"></span>
            ${esc(c.runName)}/${esc(c.sc.label)}
            <span class="mono">(s=${c.sc.step.toLocaleString()}, B${c.sc.beams})</span>
          </th>`).join("");

        const rows = prompts.map(p => {
          const tds = cols.map(c => {
            const hyp = c.sc.translations[p.key] || "";
            const ms = (c.sc.milestones && c.sc.milestones[p.key]) || [];
            return `<td>${hyp ? esc(hyp) : '<span class="missing">—</span>'}${renderBadges(ms)}</td>`;
          }).join("");
          return `
            <tr>
              <td style="min-width:250px;max-width:300px;">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
                  <strong>${esc(p.title)}</strong>
                  <button type="button" class="mini-btn" data-jump-pid="${esc(p.id)}">Timeline →</button>
                </div>
                <div style="margin-top:3px;">
                  <span class="dir-tag mono">${esc(p.direction)}</span> ${catBadge(p.category)}
                </div>
                <div class="sub" style="margin-top:3px;">${esc(p.src)}</div>
              </td>
              ${tds}
            </tr>`;
        }).join("");

        sec.innerHTML = `
          <div class="prompt-block">
            <div class="prompt-head">
              <div class="prompt-title">Saved Checkpoints Head-to-Head (${prompts.length} probes &times; ${cols.length} checkpoints)</div>
            </div>
            <div class="table-scroll" style="max-height:74vh;">
              <table>
                <thead><tr><th>Canary Prompt</th>${ths}</tr></thead>
                <tbody>${rows}</tbody>
              </table>
            </div>
          </div>`;
      }

      bindTimelineJumpButtons(sec);
    }

    function compactPromptLabel(p, idxNum) {
      let clean = String(p.title || "").replace(/\\s*\\((?:da→en|en→da|da->en|en->da)\\)/gi, "");
      if (clean.length > 28 && clean.includes(":")) {
        const [lhs, rhs] = clean.split(":", 2).map(s => s.trim());
        clean = (lhs.includes("'") || lhs.length <= 24) ? lhs : rhs;
      }
      const tgt = p.direction === "da->en" ? "→en" : "→da";
      return `<span class="mono" style="opacity:0.65;margin-right:3px;">#${idxNum}</span>${esc(clean)}<span class="mono" style="opacity:0.68;font-size:10.5px;margin-left:4px;">${tgt}</span>`;
    }

    function renderPromptTabs() {
      const el = document.getElementById("prompt-tabs");
      if (state.module !== "timeline" && state.module !== "all") {
        el.style.display = "none";
        return;
      }
      el.style.display = "flex";
      const base = filteredPromptsBase();
      const activeId = (state.promptId === "all" || base.some(p => p.id === state.promptId))
        ? state.promptId
        : "all";
      const curIdx = base.findIndex(p => p.id === activeId);

      const navBtns = base.length > 1 ? `
        <button type="button" class="mini-btn" data-pstep="-1" title="Previous canary prompt">◀</button>
        <button type="button" class="mini-btn" data-pstep="1" title="Next canary prompt">▶</button>` : "";

      const allBtn = `
        <button type="button" data-pid="all" class="${activeId === 'all' ? 'active' : ''}" title="Show all ${base.length} filtered canary timelines">
          All (${base.length})
        </button>`;

      const promptBtns = base.map((p, i) => {
        const globalIdx = DATA.prompts.findIndex(x => x.id === p.id);
        const num = globalIdx >= 0 ? globalIdx + 1 : i + 1;
        const tip = `${p.title}\nSRC: ${p.src}`;
        return `<button type="button" data-pid="${esc(p.id)}" class="${activeId === p.id ? 'active' : ''}" title="${esc(tip)}">${compactPromptLabel(p, num)}</button>`;
      }).join("");

      el.innerHTML = navBtns + allBtn + promptBtns;

      el.querySelectorAll("button[data-pid]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.promptId = btn.dataset.pid;
          savePersistedState();
          renderPromptTabs();
          renderTimelineView();
        });
      });

      el.querySelectorAll("button[data-pstep]").forEach(btn => {
        btn.addEventListener("click", () => {
          if (!base.length) return;
          const delta = Number(btn.dataset.pstep);
          let nextIdx;
          if (curIdx < 0) {
            nextIdx = delta > 0 ? 0 : base.length - 1;
          } else {
            nextIdx = (curIdx + delta + base.length) % base.length;
          }
          state.promptId = base[nextIdx].id;
          savePersistedState();
          renderPromptTabs();
          renderTimelineView();
        });
      });
    }

    function candidateSteps(forSnapshot = false) {
      const activeRuns = visibleRuns();
      const stepSets = activeRuns
        .map(r => Object.keys(r.evals).map(Number))
        .filter(arr => arr.length > 0);
      const unionSet = new Set(stepSets.flat());
      const allActiveSteps = Array.from(unionSet).sort((a, b) => a - b);
      if (!allActiveSteps.length) return [];

      let sharedActiveSteps = allActiveSteps;
      if (stepSets.length >= 2) {
        sharedActiveSteps = stepSets[0]
          .filter(s => stepSets.every(arr => arr.includes(s)))
          .sort((a, b) => a - b);
      }
      const maxS = allActiveSteps[allActiveSteps.length - 1];
      if (state.stepFilter === "shared" && sharedActiveSteps.length) {
        return sharedActiveSteps;
      }
      if (!forSnapshot && state.stepFilter === "5k") {
        return allActiveSteps.filter(s => s % 5000 === 0 || s === 1000 || s === maxS);
      }
      if (!forSnapshot && state.stepFilter === "10k") {
        return allActiveSteps.filter(s => s % 10000 === 0 || s === 1000 || s === maxS);
      }
      return allActiveSteps;
    }

    function renderTimelineView() {
      const activeRuns = visibleRuns();
      const steps = candidateSteps(false);
      const base = filteredPromptsBase();
      const prompts = (state.promptId !== "all" && base.some(p => p.id === state.promptId))
        ? base.filter(p => p.id === state.promptId)
        : base;

      const blocks = prompts.map(p => {
        const ths = activeRuns.map(r => `
          <th><span class="run-dot" style="background:${runColor(r)}"></span>${esc(r.name)}</th>`).join("");

        const rawEntries = [];
        steps.forEach(step => {
          const cells = activeRuns.map(r => {
            const ev = r.evals[String(step)];
            const hyp = ev && ev.translations ? ev.translations[p.key] : "";
            const ms = ev && ev.milestones ? ev.milestones[p.key] : [];
            return { r, ev, hyp: hyp || "", ms: ms || [] };
          });
          if (!cells.some(c => c.hyp)) return;
          const sig = cells.map(c => c.hyp.trim()).join("\u0001");
          rawEntries.push({ step, endStep: step, spanCount: 1, cells, sig });
        });

        let entries = rawEntries;
        if (state.stepFilter === "changes" && rawEntries.length > 1) {
          const collapsed = [Object.assign({}, rawEntries[0])];
          for (let i = 1; i < rawEntries.length; i++) {
            const prev = collapsed[collapsed.length - 1];
            const cur = rawEntries[i];
            if (cur.sig === prev.sig) {
              prev.endStep = cur.step;
              prev.spanCount += 1;
            } else {
              collapsed.push(Object.assign({}, cur));
            }
          }
          entries = collapsed;
        }

        const rows = [];
        entries.forEach(entry => {
          const filterItems = entry.cells.map(c => ({ hyp: c.hyp, ms: c.ms }));
          if (!promptPassesRowFilter(p, filterItems)) return;

          const tds = entry.cells.map(c => {
            if (!c.hyp) return `<td class="missing">—</td>`;
            const epBit = c.ev && c.ev.epoch != null ? `ep=${fmtEpoch(c.ev.epoch)} &middot; ` : "";
            const bleuVal = p.direction === "da->en" ? (c.ev && c.ev.daEnBleu) : (c.ev && c.ev.enDaBleu);
            const bleuBit = bleuVal != null ? ` &middot; BLEU=${bleuVal.toFixed(1)}` : "";
            const meta = c.ev
              ? `<span class="step-meta mono">${epBit}NLL=${c.ev.valLoss.toFixed(4)}${bleuBit}</span>`
              : "";
            return `<td><div>${esc(c.hyp)}${renderBadges(c.ms)}</div>${meta}</td>`;
          }).join("");

          const spanMeta = entry.endStep > entry.step
            ? `<div class="sub mono" style="font-size:10.5px;font-weight:400;">..${(entry.endStep / 1000).toFixed(0)}k (${entry.spanCount}&times;)</div>`
            : "";
          rows.push(`<tr><td class="step-cell mono">s=${entry.step.toLocaleString()}${spanMeta}</td>${tds}</tr>`);
        });

        if (!rows.length) return "";
        const collapsedNote = (state.stepFilter === "changes" && rawEntries.length > entries.length)
          ? `<span class="sub mono" style="font-size:11.5px;">(${rows.length} distinct transitions from ${rawEntries.length} eval steps)</span>`
          : "";
        return `
          <div class="prompt-block">
            <div class="prompt-head">
              <div class="prompt-title" style="justify-content:space-between;">
                <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                  <span>${esc(p.title)}</span>
                  <span class="dir-tag mono">${esc(p.direction)}</span>
                  ${catBadge(p.category)}
                  ${axisLoadHtml(p.axes)}
                </div>
                ${collapsedNote}
              </div>
              <div class="prompt-src">SRC: ${esc(p.src)}</div>
              ${p.reference ? `<div class="prompt-ref">REF: ${esc(p.reference)}</div>` : ""}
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
        blocks.length ? blocks.join("") : `<div class="card sub">No canary timeline rows match the current filter.</div>`;
    }

    function renderSnapshotView() {
      const activeRuns = visibleRuns();
      const steps = candidateSteps(true);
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
          <div class="btn-group">
            <button type="button" id="snap-prev-btn" class="mini-btn" ${state.snapshotIdx <= 0 ? "disabled" : ""}>◀</button>
            <span class="mono" style="font-weight:700;min-width:112px;text-align:center;">Step ${activeStep.toLocaleString()}</span>
            <button type="button" id="snap-next-btn" class="mini-btn" ${state.snapshotIdx >= steps.length - 1 ? "disabled" : ""}>▶</button>
            <button type="button" id="snap-latest-btn" class="mini-btn ${state.snapshotIdx >= steps.length - 1 ? 'active' : ''}">Latest</button>
          </div>
          <input type="range" id="step-slider" min="0" max="${steps.length - 1}" value="${state.snapshotIdx}" />
          <span class="sub mono">${steps[0].toLocaleString()} .. ${steps[steps.length - 1].toLocaleString()} (${steps.length} evals)</span>
        </div>`;

      const setSnapIdx = idx => {
        const clamped = Math.max(0, Math.min(steps.length - 1, idx));
        state.snapshotIdx = clamped;
        state.snapshotStep = (clamped >= steps.length - 1) ? "latest" : steps[clamped];
        savePersistedState();
        renderSnapshotView();
      };
      document.getElementById("step-slider").addEventListener("input", e => setSnapIdx(Number(e.target.value)));
      document.getElementById("snap-prev-btn").addEventListener("click", () => setSnapIdx(state.snapshotIdx - 1));
      document.getElementById("snap-next-btn").addEventListener("click", () => setSnapIdx(state.snapshotIdx + 1));
      document.getElementById("snap-latest-btn").addEventListener("click", () => setSnapIdx(steps.length - 1));

      const ths = activeRuns.map(r => {
        const ev = r.evals[String(activeStep)];
        const epPart = ev && ev.epoch != null ? `ep=${fmtEpoch(ev.epoch)}, ` : "";
        const sub = ev ? ` <span class="mono">(${epPart}NLL=${ev.valLoss.toFixed(4)})</span>` : " <span class='sub'>(not @ step)</span>";
        return `<th><span class="run-dot" style="background:${runColor(r)}"></span>${esc(r.name)}${sub}</th>`;
      }).join("");

      const rows = filteredPromptsBase().filter(p => {
        const items = activeRuns.map(r => {
          const ev = r.evals[String(activeStep)];
          return {
            hyp: ev && ev.translations ? (ev.translations[p.key] || "") : "",
            ms: ev && ev.milestones ? (ev.milestones[p.key] || []) : [],
          };
        });
        return promptPassesRowFilter(p, items);
      }).map(p => {
        const tds = activeRuns.map(r => {
          const ev = r.evals[String(activeStep)];
          const hyp = ev && ev.translations ? ev.translations[p.key] : "";
          const ms = ev && ev.milestones ? ev.milestones[p.key] : [];
          if (!hyp) return `<td class="missing">—</td>`;
          return `<td>${esc(hyp)}${renderBadges(ms)}</td>`;
        }).join("");
        return `
          <tr>
            <td style="min-width:255px;max-width:305px;">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
                <strong>${esc(p.title)}</strong>
                <button type="button" class="mini-btn" data-jump-pid="${esc(p.id)}">Timeline →</button>
              </div>
              <div style="margin-top:3px;">
                <span class="dir-tag mono">${esc(p.direction)}</span> ${catBadge(p.category)}
              </div>
              <div class="sub" style="margin-top:3px;">${esc(p.src)}</div>
            </td>
            ${tds}
          </tr>`;
      }).join("");

      const mainEl = document.getElementById("main-content");
      mainEl.innerHTML = `
        <div class="prompt-block">
          <div class="prompt-head">
            <div class="prompt-title">Checkpoint Snapshot @ Step ${activeStep.toLocaleString()} (Greedy Eval, beams=1)</div>
          </div>
          ${rows ? `
          <div class="table-scroll" style="max-height:74vh;">
            <table>
              <thead><tr><th>Canary Prompt</th>${ths}</tr></thead>
              <tbody>${rows}</tbody>
            </table>
          </div>` : `<div style="padding:16px;" class="sub">No prompts match the active filter at Step ${activeStep.toLocaleString()}.</div>`}
        </div>`;
      bindTimelineJumpButtons(mainEl);
    }

    function renderVisibleModules() {
      const mod = state.module;
      const showOverview = mod === "overview" || mod === "all";
      const showMatrix = mod === "matrix" || mod === "all";
      const showSaved = mod === "saved" || mod === "all";
      const showTimeline = mod === "timeline" || mod === "all";
      const showSnapshot = mod === "snapshot";
      const showFilterBar = showMatrix || showSaved || showTimeline || showSnapshot;

      document.getElementById("sec-overview").style.display = showOverview ? "block" : "none";
      document.getElementById("prompt-filter-bar").style.display = showFilterBar ? "flex" : "none";
      document.getElementById("sec-matrix").style.display = showMatrix ? "block" : "none";
      document.getElementById("sec-saved").style.display = showSaved ? "block" : "none";
      document.getElementById("sec-evolution").style.display = (showTimeline || showSnapshot) ? "block" : "none";
      document.getElementById("timeline-controls").style.display = showTimeline ? "flex" : "none";
      document.getElementById("snapshot-controls").style.display = showSnapshot ? "block" : "none";

      if (showOverview) {
        renderLeaderboard();
        renderRunCards();
        renderCharts();
      }
      if (showMatrix) {
        renderMilestoneMatrix();
      }
      if (showSaved) {
        renderSavedCheckpoints();
      }
      if (showTimeline) {
        renderPromptTabs();
        renderTimelineView();
      } else if (showSnapshot) {
        document.getElementById("prompt-tabs").style.display = "none";
        renderSnapshotView();
      }
    }

    function renderAll() {
      renderRunToggles();
      renderVisibleModules();
    }

    function syncControlButtonsFromState() {
      document.querySelectorAll("#module-tabs button[data-mod]").forEach(b => {
        b.classList.toggle("active", b.dataset.mod === state.module);
      });
      document.querySelectorAll("#lb-scope-group button[data-lbscope]").forEach(b => {
        b.classList.toggle("active", b.dataset.lbscope === state.leaderboardScope);
      });
      document.querySelectorAll("#xaxis-group button[data-xaxis]").forEach(b => {
        b.classList.toggle("active", b.dataset.xaxis === state.xAxis);
      });
      document.querySelectorAll("#xwin-group button[data-xwin]").forEach(b => {
        b.classList.toggle("active", b.dataset.xwin === state.xWinPreset);
      });
      document.querySelectorAll("#loss-mode-group button[data-lmode]").forEach(b => {
        b.classList.toggle("active", b.dataset.lmode === state.lossMode);
      });
      document.querySelectorAll("#yzoom-group button[data-yzoom]").forEach(b => {
        b.classList.toggle("active", b.dataset.yzoom === state.yZoom);
      });
      document.querySelectorAll("#cap-axis-group button[data-capaxis]").forEach(b => {
        b.classList.toggle("active", b.dataset.capaxis === state.capAxis);
      });
      document.querySelectorAll("#cap-scope-group button[data-capscope]").forEach(b => {
        b.classList.toggle("active", b.dataset.capscope === state.capScope);
      });
      const wzBtn = document.getElementById("wheel-zoom-btn");
      if (wzBtn) wzBtn.classList.toggle("active", Boolean(state.wheelZoom));
      updateZoomBadges();
      syncHoverBarHeight();
      document.querySelectorAll("#cat-filter-group button[data-cat]").forEach(b => {
        b.classList.toggle("active", b.dataset.cat === state.catFilter);
      });
      document.querySelectorAll("#dir-filter-group button[data-dir]").forEach(b => {
        b.classList.toggle("active", b.dataset.dir === state.dirFilter);
      });
      document.querySelectorAll("#row-filter-group button[data-rowf]").forEach(b => {
        b.classList.toggle("active", b.dataset.rowf === state.rowFilter);
      });
      document.querySelectorAll("#saved-layout-group button[data-slayout]").forEach(b => {
        b.classList.toggle("active", b.dataset.slayout === state.savedLayout);
      });
      document.querySelectorAll("#step-filter-group button[data-stepfilter]").forEach(b => {
        b.classList.toggle("active", b.dataset.stepfilter === state.stepFilter);
      });
      const sb = document.getElementById("search-box");
      if (sb && sb.value !== state.search) {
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

      document.querySelectorAll("#run-preset-group button[data-rpreset]").forEach(btn => {
        btn.addEventListener("click", () => applyRunPreset(btn.dataset.rpreset));
      });

      document.getElementById("anchor-select").addEventListener("change", e => {
        state.anchorRun = e.target.value;
        savePersistedState();
        renderAll();
      });

      document.getElementById("toggle-pills-drawer").addEventListener("click", () => {
        state.showPillsDrawer = !state.showPillsDrawer;
        savePersistedState();
        renderRunToggles();
      });

      document.getElementById("toggle-cards-btn").addEventListener("click", () => {
        state.showCards = !state.showCards;
        savePersistedState();
        renderRunCards();
      });

      document.querySelectorAll("#lb-scope-group button[data-lbscope]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.leaderboardScope = btn.dataset.lbscope;
          savePersistedState();
          syncControlButtonsFromState();
          renderLeaderboard();
        });
      });

      document.querySelectorAll("#module-tabs button[data-mod]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.module = btn.dataset.mod;
          savePersistedState();
          syncControlButtonsFromState();
          renderVisibleModules();
        });
      });

      document.querySelectorAll("#xaxis-group button[data-xaxis]").forEach(btn => {
        btn.addEventListener("click", () => {
          if (state.xAxis !== btn.dataset.xaxis) {
            state.xAxis = btn.dataset.xaxis;
            state.zoomX = null;
            state.zoomYLoss = null;
            state.zoomYBleu = null;
            state.zoomYCap = null;
            state.xWinPreset = "full";
          }
          savePersistedState();
          syncControlButtonsFromState();
          renderCharts();
        });
      });

      document.querySelectorAll("#cap-axis-group button[data-capaxis]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.capAxis = btn.dataset.capaxis;
          state.zoomYCap = null;
          savePersistedState();
          syncControlButtonsFromState();
          renderCharts();
        });
      });

      document.querySelectorAll("#cap-scope-group button[data-capscope]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.capScope = btn.dataset.capscope;
          state.zoomYCap = null;
          savePersistedState();
          syncControlButtonsFromState();
          renderCharts();
        });
      });

      document.querySelectorAll("#xwin-group button[data-xwin]").forEach(btn => {
        btn.addEventListener("click", () => applyXWinPreset(btn.dataset.xwin));
      });

      document.querySelectorAll("#loss-mode-group button[data-lmode]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.lossMode = btn.dataset.lmode;
          state.zoomYLoss = null;
          savePersistedState();
          syncControlButtonsFromState();
          renderCharts();
        });
      });

      document.querySelectorAll("#yzoom-group button[data-yzoom]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.yZoom = btn.dataset.yzoom;
          state.zoomYLoss = null;
          savePersistedState();
          syncControlButtonsFromState();
          renderCharts();
        });
      });

      document.getElementById("wheel-zoom-btn").addEventListener("click", () => {
        state.wheelZoom = !state.wheelZoom;
        savePersistedState();
        syncControlButtonsFromState();
      });

      document.getElementById("reset-zoom-btn").addEventListener("click", () => {
        resetChartZoom();
      });

      window.addEventListener("keydown", ev => {
        if (ev.key === "Escape" && isChartZoomed() && document.activeElement !== document.getElementById("search-box")) {
          resetChartZoom();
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

      document.querySelectorAll("#cat-filter-group button[data-cat]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.catFilter = btn.dataset.cat;
          savePersistedState();
          syncControlButtonsFromState();
          renderVisibleModules();
        });
      });

      document.querySelectorAll("#dir-filter-group button[data-dir]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.dirFilter = btn.dataset.dir;
          savePersistedState();
          syncControlButtonsFromState();
          renderVisibleModules();
        });
      });

      document.querySelectorAll("#row-filter-group button[data-rowf]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.rowFilter = btn.dataset.rowf;
          savePersistedState();
          syncControlButtonsFromState();
          renderVisibleModules();
        });
      });

      document.querySelectorAll("#saved-layout-group button[data-slayout]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.savedLayout = btn.dataset.slayout;
          savePersistedState();
          syncControlButtonsFromState();
          renderSavedCheckpoints();
        });
      });

      document.querySelectorAll("#step-filter-group button[data-stepfilter]").forEach(btn => {
        btn.addEventListener("click", () => {
          state.stepFilter = btn.dataset.stepfilter;
          state.snapshotStep = "latest";
          savePersistedState();
          syncControlButtonsFromState();
          renderVisibleModules();
        });
      });

      document.getElementById("search-box").addEventListener("input", e => {
        state.search = e.target.value.trim().toLowerCase();
        savePersistedState();
        renderVisibleModules();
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
    backfill: bool = False,
    beams: int = 4,
    device: str = "cpu",
    archive_dir: Path | None = _UNSET_ARCHIVE_DIR,
    verbose_log: Callable[[str], None] | None = None,
) -> ComparisonBundle:
    """Build the comparison bundle and write Markdown and/or HTML reports to disk."""
    if archive_dir is _UNSET_ARCHIVE_DIR:
        archive_dir = resolve_default_seq2seq_archive_dir()
    bundle = build_comparison_bundle(
        run_dirs,
        eval_saved=eval_saved,
        backfill=backfill,
        beams=beams,
        device=device,
        archive_dir=archive_dir,
        verbose_log=verbose_log,
    )
    if markdown_out is not None:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(render_markdown_report(bundle), encoding="utf-8")
    if html_out is not None:
        html_out.parent.mkdir(parents=True, exist_ok=True)
        html_out.write_text(render_html_report(bundle), encoding="utf-8")
    return bundle
