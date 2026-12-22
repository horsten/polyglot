#!/usr/bin/env bash
# Overnight RTX 5090 Law-Discovery Sweep (~6h 48m total across 4 x 60,000-step / 1.57-epoch runs)
#
# Arms on RTX 5090:
#   1. s0_d2z_anchor   : 60k Control Anchor (lr=0.0175, wd=0.025 constant, linear D2Z -> 0)
#   2. s1_isoradius_wd : Law 1A — Iso-Radius WD (wd_t = wd_0 * m_t -> constant ||W*||_F + linear d_theta)
#   3. s2_quad_lr      : Law 2  — Quadratic D2Z (m_t = (1-p)^2 -> linear d_theta with shrinking ||W*||_F)
#   4. s3_stiff_hoop   : Law 1B — Stiffer Hoop (wd=0.045 vs 0.025)

set -euo pipefail
cd "$(dirname "$0")/.."

export TRITON_CACHE_DIR="/tmp/triton_5090"
export TORCHINDUCTOR_CACHE_DIR="/tmp/inductor_5090"

run_arm() {
  local name="$1"
  shift
  echo "========================================================================"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting RTX 5090 arm: ${name}"
  echo "========================================================================"
  uv run polyglot train \
    --config configs/sweep_60k_base.yaml \
    --device 5090 \
    --set "training.output_dir=checkpoints/${name}" \
    "$@"

  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Completed ${name} — refreshing comparison report..."
  flock /tmp/polyglot_report.lock uv run polyglot report --device cpu --beams 4 || true
}

# 1. S0: 60k D2Z Control Anchor
run_arm "s0_d2z_anchor"

# 2. S1: Iso-Radius Weight Decay (wd_t = 0.025 * m_t -> constant lr/wd ratio!)
run_arm "s1_isoradius_wd" \
  --set optim.muon_wd_schedule=coupled_lr

# 3. S2: Quadratic LR Decay (m_t = (1 - p)^2 -> linear angular cooling under constant wd)
run_arm "s2_quad_lr" \
  --set optim.scheduler=wsd_quad

# 4. S3: Stiffer Hoop (muon_weight_decay = 0.045)
run_arm "s3_stiff_hoop" \
  --set optim.muon_weight_decay=0.045

echo "========================================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] All 4 RTX 5090 overnight sweep arms finished!"
echo "========================================================================"
