#!/usr/bin/env bash
# Overnight RTX 4090 Law-Discovery Sweep (~6h 35m total across 3 x 60,000-step / 1.57-epoch runs)
#
# Arms on RTX 4090:
#   1. s4_hot_ram_iso  : Law 1C — Iso-Radius Higher Violence (lr=0.025, wd=0.036 -> same lr/wd ratio as S0, 1.43x faster twist)
#   2. s5_fast_adamw   : Law 3A — 2.5x Faster AdamW Valves + Matched Emb WD (adamw_lr=0.0015, adamw_wd=0.025)
#   3. s6_slow_adamw   : Law 3B — 2.5x Slower AdamW Valves (adamw_lr=0.00024, bracketing 6e-4)

set -euo pipefail
cd "$(dirname "$0")/.."

export TRITON_CACHE_DIR="/tmp/triton_4090"
export TORCHINDUCTOR_CACHE_DIR="/tmp/inductor_4090"

run_arm() {
  local name="$1"
  shift
  echo "========================================================================"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting RTX 4090 arm: ${name}"
  echo "========================================================================"
  uv run polyglot train \
    --config configs/sweep_60k_base.yaml \
    --device 4090 \
    --set "training.output_dir=checkpoints/${name}" \
    "$@"

  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Completed ${name} — refreshing comparison report..."
  flock /tmp/polyglot_report.lock uv run polyglot report --device cpu --beams 4 || true
}

# 1. S4: Hot Ram at Matched Container Radius (0.025 / 0.03571 == 0.0175 / 0.025)
run_arm "s4_hot_ram_iso" \
  --set optim.muon_lr=0.025 \
  --set optim.muon_weight_decay=0.035714

# 2. S5: Fast AdamW Thermostats & Matched Embedding WD (adamw_lr = 1.5e-3, adamw_wd = 0.025)
run_arm "s5_fast_adamw" \
  --set optim.adamw_lr=0.0015 \
  --set optim.adamw_weight_decay=0.025

# 3. S6: Slow AdamW Thermostats (adamw_lr = 2.4e-4, bracketing S0's 6e-4)
run_arm "s6_slow_adamw" \
  --set optim.adamw_lr=0.00024

echo "========================================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] All 3 RTX 4090 overnight sweep arms finished!"
echo "========================================================================"
