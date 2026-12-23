#!/usr/bin/env bash
# Single-Arm RTX 5090 Revival Probe Launcher + Automatic Report Refresh
#
# Runs a single revival probe config branched from `checkpoints/flagship_tempered_200k/best.pt`
# (or resumes in-place if `latest.pt` already exists in its output_dir) and updates
# `reports/canary_comparison.{html,md}` immediately on completion so adaptive analysis
# and monograph updates can occur before the next arm launches.
#
# Usage:
#   bash scripts/run_revival_arm_5090.sh configs/revival_r1_tikhonov_spring.yaml

set -euo pipefail

cd "$(dirname "$0")/.."

if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/run_revival_arm_5090.sh <config.yaml> [extra polyglot train args...]" >&2
  exit 1
fi

CFG="$1"
shift
BASE_CKPT="${BASE_CKPT:-checkpoints/flagship_tempered_200k/best.pt}"
RUN_NAME="$(basename "$CFG" .yaml)"
OUT_DIR="checkpoints/${RUN_NAME}"

echo "========================================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Launching Revival Arm: ${RUN_NAME} (${CFG})"
echo "========================================================================"

if [[ -f "${OUT_DIR}/latest.pt" ]]; then
  echo "  -> Resuming existing ${OUT_DIR}/latest.pt..."
  uv run polyglot train --config "$CFG" --resume "${OUT_DIR}/latest.pt" --device 5090 "$@"
else
  uv run polyglot train --config "$CFG" --resume "$BASE_CKPT" --device 5090 "$@"
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Refreshing reports/canary_comparison.{html,md}..."
uv run polyglot report --device 5090 --beams 4

echo "========================================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Completed Revival Arm: ${RUN_NAME}"
echo "========================================================================"
