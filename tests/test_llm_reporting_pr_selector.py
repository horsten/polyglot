"""CPU unit & integration tests for `polyglot.llm.reporting` PR-grouped selector and lineage graph."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import pytest

from polyglot.config import OptimConfig
from polyglot.llm.config import LLMModelConfig, LLMTrainingConfig, PolyglotLLMConfig
from polyglot.llm.reporting import (
    LLMComparisonBundle,
    LLMEvalPoint,
    _bundle_to_json_dict,
    _discover_pr_metadata_from_research_log,
    _expand_shell_braces,
    build_llm_comparison_bundle,
    generate_llm_reports,
    render_llm_html_report,
    render_llm_markdown_report,
)

REAL_WORKSPACE_CKPT_DIR = Path("/home/th/src/polyglot/checkpoints_llm")
REAL_WORKSPACE_RESEARCH_LOG = Path("/home/th/src/polyglot/docs/RESEARCH_LOG.md")


def _write_synthetic_run(
    runs_root: Path,
    name: str,
    *,
    d_model: int = 1024,
    n_layers: int = 16,
    n_loops: int = 2,
    ffn_type: str = "relu_sq",
    max_steps: int = 60_000,
    train_steps: list[int] | None = None,
    eval_points: list[tuple[int, float, float]] | None = None,
    equimuon: bool = False,
    is_live: bool = False,
) -> Path:
    """Create a synthetic `checkpoints_llm/<name>` directory with `config.yaml` and `metrics.jsonl`."""
    rdir = runs_root / name
    rdir.mkdir(parents=True, exist_ok=True)
    n_heads = max(4, d_model // 64)
    PolyglotLLMConfig(
        model=LLMModelConfig(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            n_loops=n_loops,
            d_ff=d_model * 3,
            ffn_type=ffn_type,
        ),
        optim=OptimConfig(
            scheduler="constant",
            muon_equipartition=equimuon,
        ),
        training=LLMTrainingConfig(
            output_dir=str(rdir),
            max_steps=max_steps,
            carnot_control=True,
            ema_shadow_decay=0.995,
        ),
    ).save_yaml(rdir / "config.yaml")

    rows: list[str] = []
    for s in train_steps or []:
        rows.append(
            json.dumps(
                {
                    "type": "train",
                    "step": s,
                    "tokens_seen": s * 32_768,
                    "flops_so_far": float(s) * 4.5e13,
                    "loss": 2.90,
                    "lr_muon": 3.0e-4,
                    "muon_frob": 695.0,
                }
            )
        )
    for s, bpb, core in eval_points or []:
        rows.append(
            json.dumps(
                {
                    "type": "eval",
                    "step": s,
                    "tokens_seen": s * 32_768,
                    "flops_so_far": float(s) * 4.5e13,
                    "val_bpb": bpb,
                    "val_loss": bpb * 3.283,
                    "core_metric": core,
                    "core_centered": {
                        "arc_easy": core + 0.05,
                        "hellaswag_zeroshot": core - 0.05,
                    },
                    "samples": [
                        {
                            "id": "fact_paris",
                            "category": "Factual",
                            "prompt": "The capital of France is",
                            "completion": "Paris, France.",
                            "expected": ["Paris"],
                        }
                    ],
                }
            )
        )
    metrics_file = rdir / "metrics.jsonl"
    metrics_file.write_text("\n".join(rows) + "\n", encoding="utf-8")
    if not is_live:
        stale_ts = time.time() - 3600.0
        os.utime(metrics_file, (stale_ts, stale_ts))
    return rdir


def test_research_log_pr_parser_single_multi_arm_braces_and_absent_fallback(
    tmp_path: Path,
) -> None:
    """Verify PR metadata parser handles single PRs, multi-arm sub-IDs, brace expansion, and missing file."""
    # 1. Graceful empty fallback when RESEARCH_LOG.md does not exist
    missing_log = tmp_path / "nonexistent" / "RESEARCH_LOG.md"
    assert _discover_pr_metadata_from_research_log(missing_log) == {}
    assert (
        _discover_pr_metadata_from_research_log(
            checkpoints_dir=tmp_path / "isolated_ckpts"
        )
        == {}
    )

    # 2. Shell brace pattern expansion unit checks (including spaces & Cartesian products)
    expanded = _expand_shell_braces(
        "Runs: `llm_235m_d16_condense_{a_control,b_cool_carnot,c_fractional_muon,d_full_snap}_solid_191k` "
        "and `llm_47m_seed{42, 43, 44}_6k` plus `grid_{x,y}_{1,2}`."
    )
    for expected_tok in (
        "llm_235m_d16_condense_a_control_solid_191k",
        "llm_235m_d16_condense_b_cool_carnot_solid_191k",
        "llm_235m_d16_condense_c_fractional_muon_solid_191k",
        "llm_235m_d16_condense_d_full_snap_solid_191k",
        "llm_47m_seed42_6k",
        "llm_47m_seed43_6k",
        "llm_47m_seed44_6k",
        "grid_x_1",
        "grid_y_2",
    ):
        assert expected_tok in expanded

    # 3. Synthetic RESEARCH_LOG.md covering single-PR, multi-arm range, brace list, and `--resume` guard
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True)
    log_file = docs_dir / "RESEARCH_LOG.md"
    log_file.write_text(
        """# Synthetic Research Log

### `PR-70` — Seamless Continual Flagship Extension (`0 → 60,000` Steps on RTX 5090) — **`[PRE-REG]`**
- Config: `configs/llm_235m_d16_unified_looped_relusq_carnot_60k.yaml`.

### `PR-84a .. PR-84d` — 4-Way Wake-Consolidate Condensation Matrix (`184k → 191k`) — **`[PRE-REG]`**
- Brace-expanded solidification arms: `llm_235m_d16_condense_{a_control,b_cool_carnot,c_fractional_muon,d_full_snap}_solid_191k` (`--resume checkpoints_llm/llm_235m_d16_unified_looped_relusq_carnot_60k/latest.pt`).

### `PR-98` — Cross-Scale `235M d16 K* = 2` From-Scratch `EquiMuon` (`0 → 60k`) — **`[PRE-REG]`**
- Config: `configs/llm_235m_d16_k2_equimuon_carnot_60k.yaml` vs. Control `PR-70` (`configs/llm_235m_d16_unified_looped_relusq_carnot_60k.yaml`).

### `PR-99a .. PR-99g` — Zero-Diff `n = 3` Paired Multi-Seed & `SwiGLU` vs. `ReLU²` Suite — **`[PRE-REG]`**
- **`PR-99a` (`configs/llm_47m_k3_global_cap_stdmuon_s42_6k.yaml`)**: seed 42 control.
- **`PR-99b` (`configs/llm_47m_k3_global_cap_stdmuon_s43_6k.yaml`)** vs. **`PR-99c` (`configs/llm_47m_k3_global_cap_equimuon_s43_6k.yaml`)**: seed 43 pair.
| **`PR-99g`** | `llm_47m_k3_global_cap_swiglu_equimuon_s42_6k` | SwiGLU EquiMuon |
""",
        encoding="utf-8",
    )

    meta = _discover_pr_metadata_from_research_log(log_file)

    assert meta["llm_235m_d16_unified_looped_relusq_carnot_60k"]["pr_group"] == "PR-70"
    assert meta["llm_235m_d16_unified_looped_relusq_carnot_60k"]["pr_id"] == "PR-70"
    assert meta["llm_235m_d16_unified_looped_relusq_carnot_60k"]["pr_num"] == 70

    assert meta["llm_235m_d16_k2_equimuon_carnot_60k"]["pr_group"] == "PR-98"
    assert meta["llm_235m_d16_k2_equimuon_carnot_60k"]["pr_id"] == "PR-98"
    assert meta["llm_235m_d16_k2_equimuon_carnot_60k"]["pr_num"] == 98
    assert "EquiMuon" in meta["llm_235m_d16_k2_equimuon_carnot_60k"]["pr_title"]
    assert "[PRE-REG]" not in meta["llm_235m_d16_k2_equimuon_carnot_60k"]["pr_title"]

    # Brace-expanded 4-way arms paired cleanly to PR-84a..d
    for arm_tok, sub_id in (
        ("a_control", "PR-84a"),
        ("b_cool_carnot", "PR-84b"),
        ("c_fractional_muon", "PR-84c"),
        ("d_full_snap", "PR-84d"),
    ):
        rname = f"llm_235m_d16_condense_{arm_tok}_solid_191k"
        assert meta[rname]["pr_group"] == "PR-84"
        assert meta[rname]["pr_id"] == sub_id
        assert meta[rname]["pr_num"] == 84

    # Multi-arm sub-ID pairing inside PR-99a .. PR-99g
    assert meta["llm_47m_k3_global_cap_stdmuon_s42_6k"]["pr_id"] == "PR-99a"
    assert meta["llm_47m_k3_global_cap_stdmuon_s43_6k"]["pr_id"] == "PR-99b"
    assert meta["llm_47m_k3_global_cap_equimuon_s43_6k"]["pr_id"] == "PR-99c"
    assert meta["llm_47m_k3_global_cap_equimuon_s43_6k"]["pr_group"] == "PR-99"
    assert meta["llm_47m_k3_global_cap_swiglu_equimuon_s42_6k"]["pr_id"] == "PR-99g"


def test_continuation_lineage_resolution_presets_and_html_js_harness(
    tmp_path: Path,
) -> None:
    """Verify 4-stage `0 -> 360k` lineage chaining, PR inheritance, Markdown tags, and JS selector UI."""
    runs_root = tmp_path / "checkpoints_llm"
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True)

    # Write RESEARCH_LOG.md next to checkpoints_llm (leaving one scratch run unregistered)
    (docs_dir / "RESEARCH_LOG.md").write_text(
        """# Synthetic Workspace Research Log

### `PR-70` — Base 235M d16 Horizon-Free Flagship (`0 → 60k`) — **`[PRE-REG]`**
- Config: `configs/llm_235m_d16_root_60k.yaml`

### `PR-76` — Gold Continual Extension (`60k → 180k`) — **`[PRE-REG]`**
- Config: `configs/llm_235m_d16_gold_180k.yaml` (`--resume checkpoints_llm/llm_235m_d16_root_60k/latest.pt`)

### `PR-85a / PR-85b` — Hybrid Cool-Carnot + Fractional Condensation (`184k → 196k`) — **`[PRE-REG]`**
- **`PR-85a` (`configs/llm_235m_d16_hybrid_2k_196k.yaml`)**: 2k cadence.
- **`PR-85b` (`configs/llm_235m_d16_hybrid_1k_196k.yaml`)**: 1k cadence.

### `PR-86` — Law 12k Asymptotic Marathon (`196k → 360k`) — **`[PRE-REG]`**
- Config: `configs/llm_235m_d16_marathon_360k.yaml`

### `PR-98` — From-Scratch `235M d16` EquiMuon Live Probe (`0 → 60k`) — **`[PRE-REG]`**
- Config: `configs/llm_235m_d16_equimuon_live_60k.yaml`

### `PR-99a .. PR-99c` — Paired Multi-Seed `47M d8` EquiMuon Suite — **`[PRE-REG]`**
- **`PR-99a` (`configs/llm_47m_d8_std_s42_6k.yaml`)** vs. **`PR-99c` (`configs/llm_47m_d8_equi_s43_6k.yaml`)**
""",
        encoding="utf-8",
    )

    # 4-segment `0 -> 60k -> 180k -> (4k bridge) -> 184k..196k -> 196k..360k` flagship chain
    _write_synthetic_run(
        runs_root,
        "llm_235m_d16_root_60k",
        train_steps=[1, 60_000],
        eval_points=[(1000, 1.2100, 0.0800), (30_000, 0.8700, 0.1350), (60_000, 0.84800, 0.1631)],
        max_steps=60_000,
    )
    _write_synthetic_run(
        runs_root,
        "llm_235m_d16_gold_180k",
        train_steps=[60_001, 180_000],
        eval_points=[(60_000, 0.84800, 0.1631), (120_000, 0.83440, 0.1750), (180_000, 0.82393, 0.1806)],
        max_steps=180_000,
    )
    # 180k -> 184k bridge was retired; PR-85a & PR-85b start at 184,001 with ev[184000] = 0.82331
    _write_synthetic_run(
        runs_root,
        "llm_235m_d16_hybrid_2k_196k",
        train_steps=[184_001, 196_000],
        eval_points=[(184_000, 0.82331, 0.1883), (190_000, 0.82175, 0.1873), (196_000, 0.82075, 0.1886)],
        max_steps=196_000,
    )
    _write_synthetic_run(
        runs_root,
        "llm_235m_d16_hybrid_1k_196k",
        train_steps=[184_001, 196_000],
        eval_points=[(184_000, 0.82330, 0.1883), (196_000, 0.82069, 0.1888)],
        max_steps=196_000,
    )
    _write_synthetic_run(
        runs_root,
        "llm_235m_d16_marathon_360k",
        train_steps=[196_001, 360_000],
        eval_points=[(196_000, 0.82075, 0.1886), (300_000, 0.81474, 0.1877), (360_000, 0.81296, 0.1921)],
        max_steps=360_000,
    )
    # Live d16 EquiMuon probe (step 30,000 / 60,000, recent mtime => is_active=True)
    _write_synthetic_run(
        runs_root,
        "llm_235m_d16_equimuon_live_60k",
        train_steps=[1, 30_000],
        eval_points=[(1000, 1.2050, 0.0850), (30_000, 0.8675, 0.1420)],
        max_steps=60_000,
        equimuon=True,
        is_live=True,
    )
    # Two d8 PR-99 runs + one unregistered scratch d8 run
    _write_synthetic_run(
        runs_root,
        "llm_47m_d8_std_s42_6k",
        d_model=512,
        n_layers=8,
        n_loops=3,
        train_steps=[1, 6000],
        eval_points=[(6000, 1.0333, 0.0740)],
        max_steps=6000,
    )
    _write_synthetic_run(
        runs_root,
        "llm_47m_d8_equi_s43_6k",
        d_model=512,
        n_layers=8,
        n_loops=3,
        train_steps=[1, 6000],
        eval_points=[(6000, 1.0293, 0.0780)],
        max_steps=6000,
        equimuon=True,
    )
    _write_synthetic_run(
        runs_root,
        "llm_47m_d8_scratch_unregistered_6k",
        d_model=512,
        n_layers=8,
        n_loops=1,
        train_steps=[1, 6000],
        eval_points=[(6000, 1.0850, 0.0520)],
        max_steps=6000,
    )
    # Unregistered resumed child of PR-99c -> must automatically inherit PR-99 / PR-99c via lineage!
    _write_synthetic_run(
        runs_root,
        "llm_47m_d8_unlisted_resume_7k",
        d_model=512,
        n_layers=8,
        n_loops=3,
        train_steps=[6001, 7000],
        eval_points=[(6000, 1.0293, 0.0780), (7000, 1.0220, 0.0810)],
        max_steps=7000,
        equimuon=True,
    )

    html_out = tmp_path / "out" / "llm_comparison.html"
    md_out = tmp_path / "out" / "llm_comparison.md"
    bundle = generate_llm_reports(
        root=runs_root,
        html_path=html_out,
        markdown_path=md_out,
    )

    by_name = {r.name: r for r in bundle.runs}
    assert bundle.best_flagship_name == "llm_235m_d16_marathon_360k"
    expected_chain = [
        "llm_235m_d16_root_60k",
        "llm_235m_d16_gold_180k",
        "llm_235m_d16_hybrid_2k_196k",
        "llm_235m_d16_marathon_360k",
    ]
    assert bundle.best_flagship_lineage == expected_chain
    assert by_name["llm_235m_d16_marathon_360k"].parent_run == "llm_235m_d16_hybrid_2k_196k"
    assert by_name["llm_235m_d16_hybrid_2k_196k"].parent_run == "llm_235m_d16_gold_180k"
    assert by_name["llm_235m_d16_gold_180k"].parent_run == "llm_235m_d16_root_60k"
    assert by_name["llm_235m_d16_root_60k"].parent_run is None

    assert by_name["llm_47m_d8_equi_s43_6k"].pr_id == "PR-99c"
    assert by_name["llm_47m_d8_equi_s43_6k"].pr_group == "PR-99"
    assert by_name["llm_47m_d8_unlisted_resume_7k"].parent_run == "llm_47m_d8_equi_s43_6k"
    assert by_name["llm_47m_d8_unlisted_resume_7k"].pr_group == "PR-99"
    assert by_name["llm_47m_d8_unlisted_resume_7k"].pr_id == "PR-99c"
    assert by_name["llm_47m_d8_scratch_unregistered_6k"].pr_group == "Unregistered"
    assert by_name["llm_47m_d8_scratch_unregistered_6k"].pr_id == ""

    # Verify JSON bundle fields
    payload = _bundle_to_json_dict(bundle)
    assert payload["bestFlagshipName"] == "llm_235m_d16_marathon_360k"
    assert payload["bestFlagshipLineage"] == expected_chain
    p_marathon = next(r for r in payload["runs"] if r["name"] == "llm_235m_d16_marathon_360k")
    assert p_marathon["prGroup"] == "PR-86"
    assert p_marathon["prId"] == "PR-86"
    assert p_marathon["prNum"] == 86
    assert p_marathon["startStep"] == 196_000
    assert p_marathon["parentRun"] == "llm_235m_d16_hybrid_2k_196k"
    assert p_marathon["lineageChain"] == expected_chain

    # Verify Markdown report includes PR-XX tags alongside run names
    md_text = md_out.read_text(encoding="utf-8")
    assert "`PR-86` **`llm_235m_d16_marathon_360k`**" in md_text
    assert "`PR-99c` **`llm_47m_d8_equi_s43_6k`**" in md_text
    assert "**`llm_47m_d8_scratch_unregistered_6k`**" in md_text

    # Verify HTML presets & selector controls
    html_text = html_out.read_text(encoding="utf-8")
    assert 'data-rpreset="best_flagship"' in html_text
    assert 'data-rpreset="live_vs_best"' in html_text
    assert 'id="add-lineage-btn"' in html_text
    assert 'id="run-filter-search"' in html_text
    assert 'data-gmode="pr"' in html_text
    assert 'data-gmode="scale"' in html_text
    assert 'data-gmode="selected"' in html_text

    if shutil.which("node") is None:
        return

    m_script = re.search(r"<script>([\s\S]*?)</script>", html_text)
    assert m_script is not None
    script_src = m_script.group(1)

    js_syntax = tmp_path / "pr_selector_syntax.js"
    js_syntax.write_text(script_src, encoding="utf-8")
    proc_chk = subprocess.run(
        ["node", "--check", str(js_syntax)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_chk.returncode == 0, proc_chk.stderr

    # Execute interactive PR-selector & preset assertions inside Node
    harness = tmp_path / "pr_selector_behavior.js"
    harness.write_text(
        r"""
const assert = require("assert");
let savedStore = null;
global.localStorage = {
  getItem: () => savedStore,
  setItem: (_k, v) => { savedStore = v; },
  removeItem: () => { savedStore = null; }
};
const els = {};
function makeEl(id = "") {
  return {
    id, _html: "", textContent: "", value: "", max: "0", disabled: false, scrollTop: 0,
    style: {}, dataset: {},
    get innerHTML() { return this._html; },
    set innerHTML(v) { this._html = String(v); },
    get offsetHeight() { return 44; },
    get scrollHeight() { return 44; },
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    addEventListener() {}, setAttribute() {},
    querySelector: () => makeEl(), querySelectorAll: () => [],
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 640, height: 258 })
  };
}
global.document = {
  documentElement: makeEl("html"), body: makeEl("body"), activeElement: null,
  getElementById(id) { if (!els[id]) els[id] = makeEl(id); return els[id]; },
  querySelectorAll: () => []
};
global.window = { addEventListener() {}, removeEventListener() {}, scrollTo() {} };
"""
        + script_src
        + r"""
// 1. Default By-PR group ordering: Live PR-98 pinned first, then PR-99, PR-86, PR-85, PR-76, PR-70, Unregistered!
const prGroups = buildSelectorGroups();
const groupBadges = prGroups.map(g => g.badge);
assert.deepStrictEqual(
  groupBadges,
  ["PR-98", "PR-99", "PR-86", "PR-85", "PR-76", "PR-70", "Unregistered"],
  `Unexpected PR group order: ${JSON.stringify(groupBadges)}`
);

// 2. 1-Click `🏆 Best Flagship` preset selects ONLY the 4-run lineage and sets ★ anchor to bestFlagshipName
applyRunPreset("best_flagship");
assert.strictEqual(state.anchorRun, "llm_235m_d16_marathon_360k");
assert.deepStrictEqual(
  Array.from(state.visibleRuns).sort(),
  [
    "llm_235m_d16_gold_180k",
    "llm_235m_d16_hybrid_2k_196k",
    "llm_235m_d16_marathon_360k",
    "llm_235m_d16_root_60k"
  ]
);
// With all 4 segments visible, missingLineageNames() is empty (⛓ +Lineage disabled)
assert.strictEqual(missingLineageNames().length, 0);

// 3. 1-Click `⚡ Live + Best Flagship` adds the live PR-98 run alongside the 4-run flagship lineage
applyRunPreset("live_vs_best");
assert.strictEqual(state.visibleRuns.size, 5);
assert(state.visibleRuns.has("llm_235m_d16_equimuon_live_60k"));
assert(state.visibleRuns.has("llm_235m_d16_marathon_360k"));

// 3b. When 0 runs are live, `live_vs_best` falls back to newest PR group (PR-99) + bestFlagshipLineage
DATA.runs.forEach(r => { r.isActive = false; });
applyRunPreset("live_vs_best");
assert(state.visibleRuns.has("llm_47m_d8_equi_s43_6k"), "Expected newest PR-99 in 0-live fallback");
assert(state.visibleRuns.has("llm_235m_d16_marathon_360k"));
RUN_BY_NAME["llm_235m_d16_equimuon_live_60k"].isActive = true;
applyRunPreset("best_flagship");

// 4. Stitched anchor lineage allows Δ vs ★ curve on early-step PR-98 (0..30k) against PR-86 (196k..360k)!
const stitchedBpb = buildAnchorLineageSeries(getAnchorRun(), "valBpb");
assert(stitchedBpb[0].x <= 1000 && stitchedBpb[stitchedBpb.length - 1].x >= 360000);

// 5. Solo PR-86 alone -> missingLineageNames() detects its 3 missing ancestors -> `⛓ +Lineage` restores all 4!
toggleRun("llm_235m_d16_marathon_360k", true);
assert.strictEqual(state.visibleRuns.size, 1);
assert.strictEqual(missingLineageNames().length, 3);
addSelectedLineages();
assert.strictEqual(state.visibleRuns.size, 4);

// 6. Search filtering & grouping modes (`By Scale`, `Selected Only`)
state.runSearch = "equi_s43";
renderSelectorGroupsList();
const filtered = buildSelectorGroups();
assert.strictEqual(filtered.length, 1);
assert.strictEqual(filtered[0].badge, "PR-99");
assert.strictEqual(filtered[0].runs.length, 1);
assert.strictEqual(filtered[0].runs[0].name, "llm_47m_d8_equi_s43_6k");
state.runSearch = "";

state.selectorMode = "scale";
assert.deepStrictEqual(buildSelectorGroups().map(g => g.badge), ["d16", "d8"]);

state.selectorMode = "selected";
assert.strictEqual(buildSelectorGroups()[0].runs.length, 4);

// 7. Verify PR-XX badges render across Leaderboard, CORE Matrix (both orientations), and Canary Cards
state.module = "all";
renderAll();
assert(document.getElementById("leaderboard-table").innerHTML.includes("PR-86"));
assert(document.getElementById("core-table").innerHTML.includes("PR-86"));
state.coreLayout = "transposed";
renderCoreTable();
assert(document.getElementById("core-table").innerHTML.includes("PR-86"));
assert(document.getElementById("head2head-container").innerHTML.includes("PR-86"));
assert(document.getElementById("timeline-container").innerHTML.includes("PR-86"));
assert(document.getElementById("snapshot-container").innerHTML.includes("PR-86"));

// 8. Verify localStorage persistence of selectorMode, showPillsDrawer, and collapsedGroups
state.selectorMode = "pr";
state.showPillsDrawer = false;
state.collapsedGroups.add("pr_PR-99");
savePersistedState();
state.selectorMode = "scale";
state.showPillsDrawer = true;
state.collapsedGroups.clear();
loadPersistedState();
assert.strictEqual(state.selectorMode, "pr");
assert.strictEqual(state.showPillsDrawer, false);
assert(state.collapsedGroups.has("pr_PR-99"));
""",
        encoding="utf-8",
    )
    proc_run = subprocess.run(
        ["node", str(harness)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_run.returncode == 0, f"STDOUT:\n{proc_run.stdout}\nSTDERR:\n{proc_run.stderr}"


@pytest.mark.skipif(
    not (REAL_WORKSPACE_CKPT_DIR.is_dir() and REAL_WORKSPACE_RESEARCH_LOG.is_file()),
    reason="Real workspace /home/th/src/polyglot/checkpoints_llm not present",
)
def test_real_workspace_checkpoints_llm_pr_coverage_and_flagship_lineage(
    tmp_path: Path,
) -> None:
    """Read-only integration check against `/home/th/src/polyglot/checkpoints_llm` writing into `tmp_path`."""
    html_out = tmp_path / "real_llm_comparison.html"
    md_out = tmp_path / "real_llm_comparison.md"

    bundle = generate_llm_reports(
        root=REAL_WORKSPACE_CKPT_DIR,
        html_path=html_out,
        markdown_path=md_out,
    )

    assert len(bundle.runs) >= 69
    unregistered = [
        r.name
        for r in bundle.runs
        if not r.pr_group.startswith("PR-")
        and not r.is_sft
        and not r.name.startswith("_")
    ]
    assert unregistered == [], f"Expected 100% of real workspace runs to match PR-*, missed: {unregistered}"

    # Verify specific sub-arm IDs in multi-arm PRs (e.g. PR-99c, PR-84a..d, PR-85a..b, PR-77a..c)
    by_name = {r.name: r for r in bundle.runs}
    assert by_name["llm_47m_k3_global_cap_equimuon_s43_6k"].pr_id == "PR-99c"
    assert by_name["llm_47m_k3_global_cap_equimuon_s43_6k"].pr_group == "PR-99"
    assert by_name["llm_235m_d16_condense_a_control_solid_191k"].pr_group == "PR-84"
    assert by_name["llm_235m_d16_condense_e_hybrid_cool_2k_196k"].pr_id == "PR-85a"

    # Verify exact 4-segment `0 -> 360k` Best Flagship lineage recovery
    assert bundle.best_flagship_name == "llm_235m_d16_unified_gold_cool_condense_360k"
    assert bundle.best_flagship_lineage == [
        "llm_235m_d16_unified_looped_relusq_carnot_60k",
        "llm_235m_d16_unified_gold_180k",
        "llm_235m_d16_condense_e_hybrid_cool_2k_196k",
        "llm_235m_d16_unified_gold_cool_condense_360k",
    ]
    assert html_out.is_file() and html_out.stat().st_size > 100_000
    assert md_out.is_file() and md_out.stat().st_size > 10_000


def test_core_matrix_per_run_step_selector_clean20_alignment_and_persistence(
    tmp_path: Path,
) -> None:
    """Verify true CORE step tracking (no val_bpb-only forward-fills), per-run selector, Clean-20 row, global alignment, and persistence."""
    runs_root = tmp_path / "checkpoints_llm"

    def _write_mixed_eval_run(name: str, eval_rows: list[dict[str, object]]) -> Path:
        rdir = runs_root / name
        rdir.mkdir(parents=True, exist_ok=True)
        PolyglotLLMConfig(
            model=LLMModelConfig(
                d_model=512,
                n_heads=8,
                n_layers=8,
                n_loops=2,
                d_ff=1536,
                ffn_type="relu_sq",
            ),
            optim=OptimConfig(scheduler="constant"),
            training=LLMTrainingConfig(output_dir=str(rdir), max_steps=12_000),
        ).save_yaml(rdir / "config.yaml")
        lines = [
            json.dumps(
                {
                    "type": "train",
                    "step": 12_000,
                    "tokens_seen": 12_000 * 32_768,
                    "flops_so_far": 12_000 * 2.0e13,
                    "loss": 2.95,
                    "lr_muon": 3.0e-4,
                }
            )
        ]
        for row in eval_rows:
            lines.append(json.dumps({"type": "eval", **row}))
        mpath = rdir / "metrics.jsonl"
        mpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
        stale_ts = time.time() - 3600.0
        os.utime(mpath, (stale_ts, stale_ts))
        return rdir

    # run_alpha_12k:
    # - val_bpb-only steps at 1000, 2000, 3000 (no core), plus 5000, 6000, 10000 with stale forward-filled core_centered & core_metric=None
    # - true CORE steps at 4000 (0.0805), 8000 (Best = 0.1650, split across two same-step eval rows!), and 12000 (Latest = 0.1450)
    stale_cc = {
        "arc_easy": 0.1200,
        "hellaswag_zeroshot": 0.1000,
        "boolq": -0.0500,
        "commonsense_qa": 0.1520,
    }
    _write_mixed_eval_run(
        "run_alpha_12k",
        [
            {"step": 1000, "val_bpb": 1.2500, "val_loss": 4.10},
            {"step": 2000, "val_bpb": 1.1800, "val_loss": 3.87, "core_metric": None},
            {"step": 3000, "val_bpb": 1.1200, "val_loss": 3.68, "core_metric": None, "core_centered": None},
            {
                "step": 4000,
                "val_bpb": 1.0800,
                "val_loss": 3.55,
                "core_metric": 0.0805,
                "core_centered": stale_cc,
            },
            # Intermediate val_bpb-only steps that must NOT register as CORE evals even if core_centered was forward-filled
            {"step": 5000, "val_bpb": 1.0550, "val_loss": 3.46, "core_metric": None, "core_centered": stale_cc},
            {"step": 6000, "val_bpb": 1.0350, "val_loss": 3.40, "core_metric": None, "core_centered": stale_cc},
            # Step 8000 (Best CORE = 0.1650, Clean-20 = (0.2400 + 0.2000)/2 = 0.2200) followed by duplicate-step canary row
            {
                "step": 8000,
                "val_bpb": 1.0050,
                "val_loss": 3.30,
                "core_metric": 0.1650,
                "core_centered": {
                    "arc_easy": 0.2400,
                    "hellaswag_zeroshot": 0.2000,
                    "boolq": 0.0400,
                    "commonsense_qa": 0.1800,
                },
            },
            {
                "step": 8000,
                "val_bpb": 1.0050,
                "core_metric": None,
                "samples": [
                    {
                        "id": "fact_paris",
                        "category": "Factual",
                        "prompt": "The capital of France is",
                        "completion": "Paris.",
                        "expected": ["Paris"],
                    }
                ],
            },
            {"step": 10000, "val_bpb": 0.9920, "val_loss": 3.26, "core_metric": None},
            # Step 12000 (Latest CORE = 0.1450 < Best 0.1650, Clean-20 = (0.2000 + 0.1800)/2 = 0.1900)
            {
                "step": 12000,
                "val_bpb": 0.9800,
                "val_loss": 3.22,
                "core_metric": 0.1450,
                "core_centered": {
                    "arc_easy": 0.2000,
                    "hellaswag_zeroshot": 0.1800,
                    "boolq": 0.0200,
                    "commonsense_qa": 0.1800,
                },
            },
        ],
    )

    # run_beta_12k: CORE evaluated on a 6k cadence (steps 6000 and 12000 only; step 8000 is val_bpb-only!)
    _write_mixed_eval_run(
        "run_beta_12k",
        [
            {"step": 2000, "val_bpb": 1.1900, "val_loss": 3.91},
            {"step": 4000, "val_bpb": 1.0950, "val_loss": 3.59},
            {
                "step": 6000,
                "val_bpb": 1.0400,
                "val_loss": 3.41,
                "core_metric": 0.1100,
                "core_centered": {
                    "arc_easy": 0.1500,
                    "hellaswag_zeroshot": 0.1300,
                    "boolq": 0.0100,
                    "commonsense_qa": 0.1500,
                },
            },
            {"step": 8000, "val_bpb": 1.0120, "val_loss": 3.32},
            {"step": 10000, "val_bpb": 0.9980, "val_loss": 3.27},
            {
                "step": 12000,
                "val_bpb": 0.9850,
                "val_loss": 3.23,
                "core_metric": 0.1500,
                "core_centered": {
                    "arc_easy": 0.1900,
                    "hellaswag_zeroshot": 0.1600,
                    "boolq": 0.0900,
                    "commonsense_qa": 0.1600,
                },
            },
        ],
    )

    html_out = tmp_path / "out" / "core_step_selector.html"
    bundle = generate_llm_reports(
        root=runs_root,
        html_path=html_out,
        markdown_path=None,
    )
    by_name = {r.name: r for r in bundle.runs}
    alpha = by_name["run_alpha_12k"]
    beta = by_name["run_beta_12k"]

    # 1. Verify has_core_eval flags ONLY genuine CORE steps (and preserves merged step 8000)
    alpha_core_steps = [s for s, ev in alpha.evals.items() if ev.has_core_eval]
    beta_core_steps = [s for s, ev in beta.evals.items() if ev.has_core_eval]
    assert alpha_core_steps == [4000, 8000, 12000]
    assert beta_core_steps == [6000, 12000]
    assert alpha.evals[5000].has_core_eval is False
    assert alpha.evals[5000].core_centered == {}

    payload = _bundle_to_json_dict(bundle)
    p_alpha = next(r for r in payload["runs"] if r["name"] == "run_alpha_12k")
    p_beta = next(r for r in payload["runs"] if r["name"] == "run_beta_12k")
    assert [snap["step"] for snap in p_alpha["coreSnapshots"]] == [4000, 8000, 12000]
    assert [snap["step"] for snap in p_beta["coreSnapshots"]] == [6000, 12000]
    assert p_alpha["evals"]["5000"]["hasCore"] is False
    assert p_alpha["evals"]["5000"]["coreCentered"] == {}
    assert p_alpha["evals"]["8000"]["hasCore"] is True

    # 1b. Verify legacy unflagged fallback deduplicates forward-filled CORE dicts cleanly
    legacy_run = by_name["run_beta_12k"]
    legacy_evals = {
        4000: LLMEvalPoint(
            step=4000,
            core_metric=0.0900,
            core_centered={"arc_easy": 0.0900},
            has_core_eval=False,
        ),
        5000: LLMEvalPoint(
            step=5000,
            core_metric=0.0900,
            core_centered={"arc_easy": 0.0900},
            has_core_eval=False,
        ),
        6000: LLMEvalPoint(
            step=6000,
            core_metric=0.0900,
            core_centered={"arc_easy": 0.0900},
            has_core_eval=False,
        ),
        8000: LLMEvalPoint(
            step=8000,
            core_metric=0.1250,
            core_centered={"arc_easy": 0.1250},
            has_core_eval=False,
        ),
        9000: LLMEvalPoint(
            step=9000,
            core_metric=0.1250,
            core_centered={"arc_easy": 0.1250},
            has_core_eval=False,
        ),
    }
    saved_evals = legacy_run.evals
    try:
        legacy_run.evals = legacy_evals
        legacy_payload = _bundle_to_json_dict(
            LLMComparisonBundle(
                generated_at="2026-12-30",
                runs=[legacy_run],
                prompts=[],
                all_eval_steps=sorted(legacy_evals.keys()),
                core_tasks=["arc_easy"],
            )
        )
        assert [s["step"] for s in legacy_payload["runs"][0]["coreSnapshots"]] == [4000, 8000]
    finally:
        legacy_run.evals = saved_evals

    # 2. Verify HTML elements & Node.js behavioral checks
    html_text = html_out.read_text(encoding="utf-8")
    assert 'id="core-align-select"' in html_text
    assert 'id="core-reset-best-btn"' in html_text
    assert "Clean 20-Task Mean (ex-BoolQ, ex-CSQA)" in html_text
    assert "Clean 20 (ex-BQ/CSQA)" in html_text
    assert "data-core-run-step=" in html_text
    assert "coreStepByRun" in html_text

    if shutil.which("node") is None:
        return

    m_script = re.search(r"<script>([\s\S]*?)</script>", html_text)
    assert m_script is not None
    script_src = m_script.group(1)

    js_syntax = tmp_path / "core_step_syntax.js"
    js_syntax.write_text(script_src, encoding="utf-8")
    proc_chk = subprocess.run(
        ["node", "--check", str(js_syntax)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_chk.returncode == 0, proc_chk.stderr

    harness = tmp_path / "core_step_behavior.js"
    harness.write_text(
        r"""
const assert = require("assert");
let savedStore = null;
global.localStorage = {
  getItem: () => savedStore,
  setItem: (_k, v) => { savedStore = v; },
  removeItem: () => { savedStore = null; }
};
const els = {};
function makeEl(id = "") {
  return {
    id, _html: "", textContent: "", value: "", max: "0", disabled: false, scrollTop: 0,
    style: {}, dataset: {},
    get innerHTML() { return this._html; },
    set innerHTML(v) { this._html = String(v); },
    get offsetHeight() { return 44; },
    get scrollHeight() { return 44; },
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    addEventListener() {}, setAttribute() {},
    querySelector: () => makeEl(), querySelectorAll: () => [],
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 640, height: 258 })
  };
}
global.document = {
  documentElement: makeEl("html"), body: makeEl("body"), activeElement: null,
  getElementById(id) { if (!els[id]) els[id] = makeEl(id); return els[id]; },
  querySelectorAll: () => []
};
global.window = { addEventListener() {}, removeEventListener() {}, scrollTo() {} };
"""
        + script_src
        + r"""
const alpha = RUN_BY_NAME["run_alpha_12k"];
const beta = RUN_BY_NAME["run_beta_12k"];

// 1. getRunCoreEvals returns ONLY true CORE evaluation steps (no val_bpb-only steps)
assert.deepStrictEqual(getRunCoreEvals(alpha).map(e => e.step), [4000, 8000, 12000]);
assert.deepStrictEqual(getRunCoreEvals(beta).map(e => e.step), [6000, 12000]);

// 2. Default "best" selection renders Peak CORE (@8,000 -> 0.1650, Clean-20 -> 0.2200) for alpha
state.anchorRun = "run_alpha_12k";
state.coreLayout = "all_cols";
renderCoreTable();
let tblHtml = document.getElementById("core-table").innerHTML;
assert(tblHtml.includes('data-core-run-step="run_alpha_12k"'), "Missing per-run <select> for run_alpha_12k");
assert(tblHtml.includes('data-core-run-step="run_beta_12k"'), "Missing per-run <select> for run_beta_12k");
assert(tblHtml.includes("★ Best CORE (@8,000 · 0.1650)"));
assert(tblHtml.includes("Latest CORE (@12,000 · 0.1450)"));
assert(tblHtml.includes("@4,000 · 0.0805"));
assert(!tblHtml.includes("@5,000"), "Forward-filled val_bpb step @5,000 must not appear in CORE dropdown");
assert(tblHtml.includes("Clean 20-Task Mean (ex-BoolQ, ex-CSQA)"));
assert(tblHtml.includes("0.2200"), "Expected Clean-20 mean 0.2200 for alpha @8,000");
assert(tblHtml.includes("0.1750"), "Expected Clean-20 mean 0.1750 for beta @12,000");
assert.strictEqual(document.getElementById("core-reset-best-btn").style.display, "none");

// 3. Selecting custom step "4000" on run_alpha_12k updates Overall CORE (0.0805), Clean-20 (0.1100), tasks, and reset button
state.coreStepByRun["run_alpha_12k"] = "4000";
state.coreAlignMode = "custom";
renderCoreTable();
tblHtml = document.getElementById("core-table").innerHTML;
assert(tblHtml.includes("<strong>0.0805</strong>"), "Expected Overall CORE 0.0805 at @4,000");
assert(tblHtml.includes("0.1100"), "Expected Clean-20 0.1100 at @4,000");
assert(tblHtml.includes("0.1200"), "Expected arc_easy 0.1200 at @4,000");
assert(document.getElementById("core-ref-banner").innerHTML.includes("1 custom step active"));
assert.strictEqual(document.getElementById("core-reset-best-btn").style.display, "inline-flex");

// 4. Transposed layout ("Runs as Rows") renders per-run <select> and Clean 20 (ex-BQ/CSQA) column accurately
state.coreLayout = "transposed";
renderCoreTable();
const transHtml = document.getElementById("core-table").innerHTML;
assert(transHtml.includes('data-core-run-step="run_alpha_12k"'));
assert(transHtml.includes('data-core-run-step="run_beta_12k"'));
assert(transHtml.includes("Clean 20 (ex-BQ/CSQA)"));
assert(transHtml.includes("0.1100"));
assert(transHtml.includes("0.1750"));

// 5. Δ vs ★ mode dynamically computes deltas against ★'s currently selected step!
state.coreLayout = "all_cols";
state.coreValMode = "delta";
renderCoreTable();
const deltaAt4k = document.getElementById("core-table").innerHTML;
// beta @12,000 (0.1500, Clean-20 0.1750, arc_easy 0.1900) minus ★ alpha @4,000 (0.0805, Clean-20 0.1100, arc_easy 0.1200)
assert(deltaAt4k.includes("+0.0695"), "Expected Overall CORE delta +0.0695 vs ★ @4,000");
assert(deltaAt4k.includes("+0.0650"), "Expected Clean-20 delta +0.0650 vs ★ @4,000");
assert(deltaAt4k.includes("+0.0700"), "Expected arc_easy delta +0.0700 vs ★ @4,000");

// Switching ★ alpha to "latest" (@12,000: Overall 0.1450) updates beta's delta to +0.0050!
state.coreStepByRun["run_alpha_12k"] = "latest";
renderCoreTable();
assert(document.getElementById("core-table").innerHTML.includes("+0.0050"));
state.coreValMode = "raw";

// 6. Global step alignment ("step:8000") aligns alpha to exact @8,000 and snaps beta to nearest <= 8,000 (@6,000 with ≈@6k badge)
applyGlobalCoreStepAlignment("step:8000");
assert.strictEqual(state.coreStepByRun["run_alpha_12k"], "8000");
assert.strictEqual(state.coreStepByRun["run_beta_12k"], "6000");
assert.strictEqual(state.coreApproxTargetByRun["run_beta_12k"], 8000);
assert(document.getElementById("core-table").innerHTML.includes("≈@6k"), "Expected ≈@6k snap badge on beta");

applyGlobalCoreStepAlignment("latest");
assert.strictEqual(state.coreStepByRun["run_alpha_12k"], "latest");
assert.strictEqual(state.coreStepByRun["run_beta_12k"], "latest");

applyGlobalCoreStepAlignment("best");
assert.deepStrictEqual(state.coreStepByRun, {});
assert.strictEqual(document.getElementById("core-reset-best-btn").style.display, "none");

// 7. localStorage persistence & graceful fallback to "best" for nonexistent saved step numbers
state.coreStepByRun = { run_alpha_12k: "4000", run_beta_12k: "latest" };
state.coreAlignMode = "custom";
savePersistedState();
state.coreStepByRun = {};
state.coreAlignMode = "best";
loadPersistedState();
assert.strictEqual(state.coreStepByRun["run_alpha_12k"], "4000");
assert.strictEqual(state.coreStepByRun["run_beta_12k"], "latest");

// Corrupt / retired step number ("999999") falls back cleanly to "best"
const parsedPayload = JSON.parse(savedStore);
parsedPayload.coreStepByRun = { run_alpha_12k: "999999" };
savedStore = JSON.stringify(parsedPayload);
loadPersistedState();
assert.strictEqual(state.coreStepByRun["run_alpha_12k"], undefined);
assert.strictEqual(resolveRunCoreSelection(alpha).selValue, "best");
assert.strictEqual(resolveRunCoreSelection(alpha).ev.step, 8000);
""",
        encoding="utf-8",
    )
    proc_run = subprocess.run(
        ["node", str(harness)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_run.returncode == 0, f"STDOUT:\n{proc_run.stdout}\nSTDERR:\n{proc_run.stderr}"



def test_sft_run_telemetry_and_group_isolation(tmp_path: Path) -> None:
    """SFT runs render full train/eval/ChatCORE/sample telemetry without hijacking Best Flagship."""
    pre = tmp_path / "llm_47m_pretrain_6k"
    pre.mkdir()
    (pre / "metrics.jsonl").write_text(
        json.dumps({"type": "train", "step": 100, "loss": 3.4, "lr_muon": 0.01, "tok_per_sec": 150000})
        + "\n"
        + json.dumps(
            {
                "type": "eval",
                "step": 100,
                "val_loss": 2.85,
                "val_bpb": 0.865,
                "core_metric": 0.14,
                "core_centered": {"arc_easy": 0.14},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    sft = tmp_path / "sft_llm_47m_chat_quick"
    sft.mkdir()
    (sft / "sft_config.yaml").write_text("data: {}\n", encoding="utf-8")
    (sft / "metrics.jsonl").write_text(
        json.dumps(
            {
                "type": "train",
                "phase": "sft",
                "step": 20,
                "train_loss": 1.62,
                "muon_lr": 0.0025,
                "adamw_lr": 0.00025,
                "supervised_tokens_seen": 180000,
                "tok_per_sec": 95000,
            }
        )
        + "\n"
        + json.dumps(
            {
                "type": "eval",
                "phase": "sft",
                "step": 100,
                "val_loss": 1.55,
                "val_bpb": 0.495,
                "chatcore": 0.312,
                "chatcore_centered": {"ARC-Easy": 0.42, "GSM8K": 0.204},
                "samples": [
                    {
                        "id": "math_calc",
                        "prompt": "16*48+125?",
                        "response": "893 passengers [calc: 16*48+125 = 893]",
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    bundle = build_llm_comparison_bundle(root=tmp_path)
    assert bundle.best_flagship_name == "llm_47m_pretrain_6k"
    sft_r = next(r for r in bundle.runs if r.name == "sft_llm_47m_chat_quick")
    assert sft_r.is_sft is True
    assert sft_r.pr_group == "SFT"
    assert sft_r.train_points[20].loss == 1.62
    assert sft_r.train_points[20].lr_muon == 0.0025
    assert sft_r.evals[100].core_metric == 0.312
    assert "893 passengers" in sft_r.evals[100].completions["math_calc"]
    html = render_llm_html_report(bundle)
    assert 'data-rpreset="sft"' in html
