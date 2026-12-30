#!/usr/bin/env bash
# Reproducible GPU Training Pipeline & 13-Sub-Phase Optimizer Profiler Sweep
# Strictly pinned to PCI_BUS_ID=1 (RTX 4090, 24 GB) by default so active RTX 5090 flagship runs remain untouched.
#
# Profiles all 3 canonical Polyglot-LLM scale brackets with full `--ablate` A/B sweeps + `loss_chunk_tokens=8192`
# and Chrome/Perfetto Kineto traces, writing JSON + Markdown digests to `reports/gpu_profile/`:
#   1. 47M  (PR-105b : configs/llm_47m_k3_equimuon_subspace_torch_tracenorm_carnot_6k.yaml)   [16 x 1024 x 2]
#   2. 110M (PR-97   : configs/llm_110m_d12_k3_equimuon_carnot_24k.yaml)                      [ 8 x 1024 x 4]
#   3. 235M (PR-107  : configs/llm_235m_d16_k2_equimuon_chefs_torch_60k.yaml)                 [ 8 x 1024 x 4, ~13.9 GB VRAM]
#
# Optional environment overrides:
#   CUDA_VISIBLE_DEVICES=1   (default: 1 = RTX 4090 in PCI_BUS_ID order; set 0 for RTX 5090 when idle)
#   PROFILE_DEVICE=cuda:0    (resolved inside the visible CUDA mask; overrides YAML `training.device: "5090"`)
#   WARMUP_STEPS=10          (compile + warmup steps per variant)
#   BASELINE_STEPS=15        (un-instrumented wall-clock baseline steps per variant)
#   PROFILE_STEPS=25         (steady-state 13-sub-phase CUDA-Event timing steps per variant)
#   TRACE_STEPS=5            (torch.profiler Top-20 kernel & launch-count steps per variant)
#   LOW_VRAM_235M=0          (set to 1 to override 235M from 8x4 -> 4x8 if sharing 24 GB VRAM)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

OUT_DIR="${1:-${REPO_ROOT}/reports/gpu_profile}"
mkdir -p "$OUT_DIR"
LOG_FILE="${OUT_DIR}/gpu_profile_run.log"

PROFILE_DEVICE="${PROFILE_DEVICE:-cuda:0}"
WARMUP_STEPS="${WARMUP_STEPS:-10}"
BASELINE_STEPS="${BASELINE_STEPS:-15}"
PROFILE_STEPS="${PROFILE_STEPS:-25}"
TRACE_STEPS="${TRACE_STEPS:-5}"
LOW_VRAM_235M="${LOW_VRAM_235M:-0}"

if command -v uv >/dev/null 2>&1; then
  CLI_CMD=(uv run polyglot-llm)
else
  CLI_CMD=("${REPO_ROOT}/.venv/bin/polyglot-llm")
fi

PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"

echo "=== [$(date -Is)] Starting Polyglot-LLM GPU Pipeline & Optimizer Profile Sweep ===" | tee -a "$LOG_FILE"
echo "CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER} | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} | PROFILE_DEVICE=${PROFILE_DEVICE}" | tee -a "$LOG_FILE"

"$PYTHON_BIN" - <<'PY' | tee -a "$LOG_FILE"
import os
import torch

if not torch.cuda.is_available():
    raise SystemExit(
        "ERROR: torch.cuda.is_available() is False. Run this script when an RTX 4090 / 5090 slot is open."
    )
for idx in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(idx)
    free_b, total_b = torch.cuda.mem_get_info(idx)
    print(
        f"Visible cuda:{idx} -> {props.name} (sm_{props.major}{props.minor}) | "
        f"free={free_b / (1024**3):.2f} GiB / total={total_b / (1024**3):.2f} GiB "
        f"(PCI mask CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})"
    )
PY

run_scale_profile() {
  local tag="$1"
  local cfg="$2"
  shift 2
  local extra_args=("$@")

  local json_out="${OUT_DIR}/profile_${tag}.json"
  local md_out="${OUT_DIR}/profile_${tag}.md"
  local trace_out="${OUT_DIR}/profile_${tag}.trace.json.gz"

  echo "" | tee -a "$LOG_FILE"
  echo "--- [$(date -Is)] Profiling ${tag} (${cfg}) ---" | tee -a "$LOG_FILE"
  "${CLI_CMD[@]}" profile \
    --config "$cfg" \
    --device "$PROFILE_DEVICE" \
    --warmup-steps "$WARMUP_STEPS" \
    --baseline-steps "$BASELINE_STEPS" \
    --profile-steps "$PROFILE_STEPS" \
    --trace-steps "$TRACE_STEPS" \
    --ablate \
    --variant "chunk8192:profiler.loss_chunk_tokens=8192" \
    --chrome-trace "$trace_out" \
    --json-out "$json_out" \
    --markdown-out "$md_out" \
    "${extra_args[@]}" 2>&1 | tee -a "$LOG_FILE"
}

# 1. 47M (PR-105b: d_model=512, n_layers=8, K=3 -> 20 eff layers, 48 Muon matrices, B=16 x T=1024 x accum=2)
run_scale_profile \
  "47m_pr105b" \
  "configs/llm_47m_k3_equimuon_subspace_torch_tracenorm_carnot_6k.yaml"

# 2. 110M (PR-97: d_model=768, n_layers=12, K=3 -> 32 eff layers, 72 Muon matrices, B=8 x T=1024 x accum=4)
run_scale_profile \
  "110m_pr97" \
  "configs/llm_110m_d12_k3_equimuon_carnot_24k.yaml"

# 3. 235M (PR-107: d_model=1024, n_layers=16, K=2 -> 30 eff layers, 96 Muon matrices, B=8 x T=1024 x accum=4 = ~13.9 GB VRAM)
EXTRA_235M=()
if [[ "$LOW_VRAM_235M" == "1" ]]; then
  EXTRA_235M=(
    --set "training.device_batch_size=4"
    --set "training.grad_accum_steps=8"
  )
fi
run_scale_profile \
  "235m_pr107" \
  "configs/llm_235m_d16_k2_equimuon_chefs_torch_60k.yaml" \
  "${EXTRA_235M[@]}"

# Synthesize cross-scale Markdown roll-up table
"$PYTHON_BIN" - "$OUT_DIR" <<'PY' | tee -a "$LOG_FILE"
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
tags = [
    ("47M (PR-105b)", out_dir / "profile_47m_pr105b.json"),
    ("110M (PR-97)", out_dir / "profile_110m_pr97.json"),
    ("235M (PR-107)", out_dir / "profile_235m_pr107.json"),
]

lines = [
    "# Cross-Scale GPU Training Pipeline & Optimizer Profile Summary",
    "",
    "| Scale | GPU | Baseline ms/step | tok/s | MFU % | VRAM (GiB) | Data ms | Fwd (Backbone+Loss) ms | Bwd ms | Muon (5a..5d) ms | AdamW ms | Post-Step (6a..6c) ms | Launches/Step |",
    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
]

for title, jp in tags:
    if not jp.is_file():
        continue
    payload = json.loads(jp.read_text(encoding="utf-8"))
    b = payload["base"]
    ph = b["phases"]
    fwd = ph["forward_backbone"]["mean_ms"] + ph["forward_loss"]["mean_ms"]
    post = (
        ph["homeostatic_audit"]["mean_ms"]
        + ph["ema_belay"]["mean_ms"]
        + ph["bookkeeping"]["mean_ms"]
    )
    mfu = f"{b['baseline_mfu_pct']:.2f}%" if b.get("baseline_mfu_pct") is not None else "N/A"
    lnch = (
        f"{b['trace']['total_kernel_launches_per_step']:.0f}"
        if b.get("trace") is not None
        else "—"
    )
    lines.append(
        f"| **{title}** | `{b['device_name']}` | **{b['baseline_ms_per_step']:.2f}** | "
        f"**{b['baseline_tok_per_sec']:,.0f}** | **{mfu}** | {b['peak_vram_gib']:.2f} | "
        f"{ph['data_h2d']['mean_ms']:.2f} | {fwd:.2f} ({ph['forward_backbone']['mean_ms']:.2f}+{ph['forward_loss']['mean_ms']:.2f}) | "
        f"{ph['backward']['mean_ms']:.2f} | **{b['muon_total_ms']:.2f}** | {ph['adamw_step']['mean_ms']:.2f} | "
        f"{post:.2f} | {lnch} |"
    )

summary_md = out_dir / "SUMMARY.md"
summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Wrote cross-scale summary -> {summary_md}")
PY

echo "=== [$(date -Is)] Completed GPU Profile Sweep -> ${OUT_DIR} ===" | tee -a "$LOG_FILE"
