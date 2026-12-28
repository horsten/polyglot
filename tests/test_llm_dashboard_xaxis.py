"""CPU unit tests for `polyglot.llm.reporting` interactive SVG X-axis scaling, ticks, and zoom persistence."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from polyglot.config import OptimConfig
from polyglot.llm.config import LLMModelConfig, LLMTrainingConfig, PolyglotLLMConfig
from polyglot.llm.reporting import build_llm_comparison_bundle, render_llm_html_report


def _build_synthetic_multi_scale_html(tmp_path: Path, *, tip_step: int = 200_000) -> str:
    """Render standalone LLM dashboard HTML with a 6k d8 run and a 200k–360k 235M d16 K=2 run."""
    runs_root = tmp_path / f"runs_{tip_step}"

    # Run 1: Short 6k 47M d8 baseline (~480 PF max)
    r_short = runs_root / "llm_47m_d8_short_6k"
    r_short.mkdir(parents=True)
    PolyglotLLMConfig(
        model=LLMModelConfig(d_model=512, n_heads=8, n_layers=8, n_loops=1, d_ff=1536),
        optim=OptimConfig(scheduler="wsd_linear"),
        training=LLMTrainingConfig(output_dir=str(r_short), max_steps=6000),
    ).save_yaml(r_short / "config.yaml")
    short_rows = [
        json.dumps(
            {
                "type": "eval",
                "step": s,
                "tokens_seen": s * 65_536,
                "flops_so_far": float(s) * 8.0e13,  # 480 PF at 6k
                "val_bpb": 1.15 - 0.02 * (s / 1000.0),
                "val_loss": 3.50 - 0.06 * (s / 1000.0),
            }
        )
        for s in (1000, 3000, 6000)
    ]
    (r_short / "metrics.jsonl").write_text("\n".join(short_rows) + "\n", encoding="utf-8")

    # Run 2: Live ExaFLOP-scale 235M d16 K=2 flagship (~1.85e19 FLOPs = 18.54 EF at 200k steps)
    r_long = runs_root / "llm_235m_d16_k2_live"
    r_long.mkdir(parents=True)
    PolyglotLLMConfig(
        model=LLMModelConfig(d_model=1024, n_heads=16, n_layers=16, n_loops=2, d_ff=3072),
        optim=OptimConfig(scheduler="constant"),
        training=LLMTrainingConfig(
            output_dir=str(r_long),
            max_steps=360_000,
            carnot_control=True,
            ema_shadow_decay=0.995,
        ),
    ).save_yaml(r_long / "config.yaml")

    eval_steps = sorted({1000, 20_000, 60_000, 120_000, 172_000, 184_000, tip_step})
    long_rows = [
        json.dumps(
            {
                "type": "eval",
                "step": s,
                "tokens_seen": s * 65_536,
                "flops_so_far": float(s) * 9.2715e13,  # 18,543 PF (18.543 EF) at 200k steps
                "val_bpb": 0.98 - 0.12 * (s / 360_000.0),
                "val_loss": 2.95 - 0.35 * (s / 360_000.0),
                "core_metric": 0.18 + 0.11 * (s / 360_000.0),
            }
        )
        for s in eval_steps
    ]
    (r_long / "metrics.jsonl").write_text("\n".join(long_rows) + "\n", encoding="utf-8")

    bundle = build_llm_comparison_bundle([r_short, r_long])
    return render_llm_html_report(bundle)


def _extract_inline_script(html_text: str) -> str:
    match = re.search(r"<script>([\s\S]*?)</script>", html_text)
    assert match is not None, "Expected inline <script> block in rendered LLM dashboard HTML"
    return match.group(1)


def test_llm_dashboard_html_contains_exaflop_nice_ticks_and_zoom_guards(tmp_path: Path) -> None:
    """Verify rendered HTML/JS contains Training FLOPs label, EF scaling, nice ticks, and zoom guards."""
    html_text = _build_synthetic_multi_scale_html(tmp_path)

    # 1. Updated toolbar label & ExaFLOP formatting hooks
    assert '<button type="button" data-x="flops">Training FLOPs</button>' in html_text
    assert "Training PFLOPs" not in html_text
    assert " EF`" in html_text
    assert '"999.999 EF"' in html_text

    # 2. Nice ticks, increased right padding, edge anti-clipping & tighter minSpanX
    assert "function computeNiceTicks(" in html_text
    assert "padR = 24" in html_text
    assert 'anchor = "end"' in html_text
    assert 'anchor = "start"' in html_text
    assert "fullSpanX * 0.003" in html_text

    # 3. zoomXAxis cross-unit guard, preset recomputation & active X-unit badge
    assert "zoomXAxis" in html_text
    assert "function refreshPresetZoomX(" in html_text
    assert "[X: FLOPs]" in html_text
    assert "[X: Tokens]" in html_text


@pytest.mark.skipif(shutil.which("node") is None, reason="node runtime required for JS harness")
def test_llm_dashboard_js_exaflop_ticks_clipping_and_zoom_persistence(tmp_path: Path) -> None:
    """Execute rendered dashboard JS in Node to verify EF formatting, zero clipping, and zoom state fixes."""
    html_200k = _build_synthetic_multi_scale_html(tmp_path, tip_step=200_000)
    script_200k = _extract_inline_script(html_200k)
    html_360k = _build_synthetic_multi_scale_html(tmp_path, tip_step=360_000)
    script_360k = _extract_inline_script(html_360k)

    js_check_file = tmp_path / "syntax_check.js"
    js_check_file.write_text(script_200k, encoding="utf-8")
    proc_syntax = subprocess.run(
        ["node", "--check", str(js_check_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_syntax.returncode == 0, proc_syntax.stderr

    harness = tmp_path / "xaxis_behavior_harness.js"
    harness.write_text(
        r"""
const assert = require("assert");

let persistedRaw = JSON.stringify({
  xAxis: "step",
  xWinPreset: "cont20k",
  // Stale persisted zoomX from an earlier 183.6k snapshot — must be recomputed to include 200k!
  zoomState: { zoomX: [20000, 183600], zoomXAxis: "step" }
});

global.localStorage = {
  getItem: () => persistedRaw,
  setItem: (_k, v) => { persistedRaw = v; },
  removeItem: () => { persistedRaw = null; }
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
        + script_200k
        + r"""
// --- A. Verify stale preset zoomX was recomputed on startup against fresh 200k DATA.runs ---
assert.strictEqual(state.xWinPreset, "cont20k");
assert(Array.isArray(state.zoomState.zoomX), "Expected cont20k zoomX array");
assert(
  state.zoomState.zoomX[1] > 200000,
  `Expected recomputed cont20k upper bound > 200000, got ${state.zoomState.zoomX[1]}`
);

// --- B. Verify toggleRun / applyRunPreset recompute non-custom xWinPreset ---
state.xWinPreset = "live";
refreshPresetZoomX();
const liveMaxWith235m = state.zoomState.zoomX[1];
assert(liveMaxWith235m > 200000);
// Solo the short 6k run: live window must shrink to ~6k instead of staying at 200k!
toggleRun("llm_47m_d8_short_6k", true);
assert(
  state.zoomState.zoomX[1] < 7000,
  `Expected live preset after soloing 6k run to < 7000, got ${state.zoomState.zoomX[1]}`
);
// Restore all runs via preset
applyRunPreset("all");
assert(state.zoomState.zoomX[1] > 200000);

// --- C. Verify cross-unit zoomXAxis guard discards mismatched zoomX on reload ---
persistedRaw = JSON.stringify({
  xAxis: "step",
  xWinPreset: "custom",
  zoomState: { zoomX: [16861.0, 18629.3], zoomXAxis: "flops" }
});
loadPersistedState();
assert.strictEqual(state.zoomState.zoomX, null, "Cross-unit zoomX must be discarded");
assert.strictEqual(state.xWinPreset, "full", "Cross-unit custom preset must reset to full");

// --- D. Verify ExaFLOP & PFLOP formatting across span regimes ---
state.xAxis = "flops";
assert.strictEqual(fmtX(0, 18500), "0 PF");
assert.strictEqual(fmtX(4.25, 10), "4.25 PF");
assert.strictEqual(fmtX(42.5, 100), "42.5 PF");
assert.strictEqual(fmtX(480, 500), "480 PF");
assert.strictEqual(fmtX(120.25, 1.2), "120.250 PF");
assert.strictEqual(fmtX(18543, 18500), "18.5 EF");
assert.strictEqual(fmtX(18543, 800), "18.54 EF");
assert.strictEqual(fmtX(18543, 80), "18.543 EF");
assert(buildWorstCaseHoverHtml().includes("999.999 EF"));

// --- E. Verify active X-axis unit badge in #bpb-zoom-badge ---
resetChartZoom();
state.xAxis = "flops";
updateZoomIndicators();
assert(
  document.getElementById("bpb-zoom-badge").textContent.includes("[X: FLOPs]"),
  "Expected [X: FLOPs] in #bpb-zoom-badge"
);
state.xAxis = "tokens";
updateZoomIndicators();
assert(
  document.getElementById("bpb-zoom-badge").textContent.includes("[X: Tokens]"),
  "Expected [X: Tokens] in #bpb-zoom-badge"
);
state.xAxis = "step";
updateZoomIndicators();
assert(!document.getElementById("bpb-zoom-badge").textContent.includes("[X:"));

// --- F. Verify computeNiceTicks produces human-rounded multiples ---
const ticksFlops = computeNiceTicks(16861.0, 18629.3, 5);
assert.deepStrictEqual(ticksFlops, [17000, 17500, 18000, 18500]);
const ticksSteps = computeNiceTicks(172600, 183600, 5);
assert.deepStrictEqual(ticksSteps, [174000, 176000, 178000, 180000, 182000]);
const ticksTiny = computeNiceTicks(100, 100, 5);
assert.strictEqual(ticksTiny.length, 1);

// --- G. Parse rendered SVG X-ticks across axes & zoom windows to verify ZERO edge clipping ---
function assertNoClippedXTicks(label) {
  const svgHtml = document.getElementById("chart-bpb").innerHTML;
  const rx = /<text x="([^"]+)" y="249"[^>]*text-anchor="([^"]+)"[^>]*>([^<]+)<\/text>/g;
  const ticks = [];
  let m;
  while ((m = rx.exec(svgHtml)) !== null) {
    const tx = parseFloat(m[1]);
    const anchor = m[2];
    const txt = m[3];
    const wEst = txt.length * 6.3;
    const boxL = anchor === "start" ? tx : (anchor === "end" ? tx - wEst : tx - 0.5 * wEst);
    const boxR = anchor === "start" ? tx + wEst : (anchor === "end" ? tx : tx + 0.5 * wEst);
    assert(
      boxL >= 8 - 1e-6 && boxR <= 634 + 1e-6,
      `Tick '${txt}' (${anchor} @ x=${tx}) clipped outside [8, 634]: [${boxL.toFixed(1)}, ${boxR.toFixed(1)}] in ${label}`
    );
    ticks.push({ tx, anchor, txt, boxL, boxR });
  }
  assert(ticks.length >= 2, `Expected >= 2 X-ticks in ${label}, got ${ticks.length}`);
  for (let i = 1; i < ticks.length; i++) {
    assert(
      ticks[i].boxL >= ticks[i - 1].boxR + 2,
      `Adjacent ticks overlapped in ${label}: '${ticks[i - 1].txt}' and '${ticks[i].txt}'`
    );
  }
}

for (const axis of ["step", "tokens", "flops"]) {
  state.xAxis = axis;
  state.zoomState.zoomX = null;
  state.zoomState.zoomXAxis = axis;
  renderCharts();
  assertNoClippedXTicks(`${axis}:unzoomed`);
}

// Check the exact two failure windows from the user screenshots
state.xAxis = "flops";
state.zoomState.zoomX = [16861.0, 18629.3];
state.zoomState.zoomXAxis = "flops";
renderCharts();
assertNoClippedXTicks("flops:16861..18629.3");

state.xAxis = "step";
state.zoomState.zoomX = [172600, 183600];
state.zoomState.zoomXAxis = "step";
renderCharts();
assertNoClippedXTicks("step:172.6k..183.6k");

// Check right-edge tick landing right near W - padR (e.g. [0, 200100])
state.xAxis = "step";
state.zoomState.zoomX = [0, 200100];
state.zoomState.zoomXAxis = "step";
renderCharts();
assertNoClippedXTicks("step:0..200100");

// --- H. Verify unzoomed right-side breathing margin keeps rightmost dot away from W - padR (616) ---
state.xAxis = "step";
state.zoomState.zoomX = null;
toggleRun("llm_235m_d16_k2_live", true);
const unzoomedSvg = document.getElementById("chart-bpb").innerHTML;
const circleXs = [...unzoomedSvg.matchAll(/<circle cx="([^"]+)"/g)].map(m => parseFloat(m[1]));
assert(circleXs.length > 0, "Expected rendered data circles on 7-point series");
const maxCircleX = Math.max(...circleXs);
assert(
  maxCircleX < 616 - 5,
  `Expected rightmost dot cx < 611 (breathing margin from W-padR=616), got ${maxCircleX}`
);

// --- I. Verify disjoint zoomX falls back to data domain instead of rendering an empty plot ---
// Keep soloed 6k run ([1000..6000]) while forcing a disjoint custom zoomX [250000, 300000]
toggleRun("llm_47m_d8_short_6k", true);
state.xAxis = "step";
state.xWinPreset = "custom";
state.zoomState.zoomX = [250000, 300000];
state.zoomState.zoomXAxis = "step";
renderCharts();
const fallbackSvg = document.getElementById("chart-bpb").innerHTML;
const fallbackCircles = [...fallbackSvg.matchAll(/<circle cx="([^"]+)"/g)];
assert(
  fallbackCircles.length === 3,
  `Expected disjoint zoomX fallback to show all 3 visible points of 6k run, got ${fallbackCircles.length}`
);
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

    # Verify tighter minSpanX wheel-zoom on a 360k-step run reaches a 500-step window (< 1k steps)
    harness_360k = tmp_path / "xaxis_360k_wheel_harness.js"
    harness_360k.write_text(
        r"""
const assert = require("assert");
global.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
const els = {};
let lastWheelHandler = null;
function makeSvgChild() {
  return {
    style: {}, innerHTML: "", setAttribute() {}, classList: { add() {}, remove() {} }
  };
}
function makeEl(id = "") {
  const svgMock = {
    classList: { add() {}, remove() {} },
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 640, height: 258 }),
    querySelector: () => makeSvgChild(),
    addEventListener(evName, fn) {
      if (id === "chart-bpb" && evName === "wheel") lastWheelHandler = fn;
    }
  };
  return {
    id, _html: "", textContent: "", value: "", max: "0", disabled: false, scrollTop: 0,
    style: {}, dataset: {},
    get innerHTML() { return this._html; },
    set innerHTML(v) { this._html = String(v); },
    get offsetHeight() { return 44; },
    get scrollHeight() { return 44; },
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    addEventListener() {}, setAttribute() {},
    querySelector: sel => (sel === "svg" ? svgMock : makeSvgChild()),
    querySelectorAll: () => [],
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
        + script_360k
        + r"""
assert(typeof lastWheelHandler === "function", "Expected SVG wheel handler on chart-bpb");
for (let i = 0; i < 36; i++) {
  lastWheelHandler({
    deltaY: -120,
    clientX: 420,
    clientY: 120,
    ctrlKey: false,
    metaKey: false,
    altKey: false,
    shiftKey: false,
    preventDefault() {}
  });
}
assert(Array.isArray(state.zoomState.zoomX), "Expected zoomed X domain after wheel-in");
const finalSpanSteps = state.zoomState.zoomX[1] - state.zoomState.zoomX[0];
assert(
  Math.abs(finalSpanSteps - 500) < 1e-3,
  `Expected 360k run tight wheel-zoom floor = 500 steps (not 5400), got ${finalSpanSteps}`
);
""",
        encoding="utf-8",
    )
    proc_360k = subprocess.run(
        ["node", str(harness_360k)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_360k.returncode == 0, f"STDOUT:\n{proc_360k.stdout}\nSTDERR:\n{proc_360k.stderr}"
