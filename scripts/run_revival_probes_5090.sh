#!/usr/bin/env bash
# Sequential RTX 5090 Overnight Non-Melting Crystal Revival Suite (R1 -> R2 -> R3 -> R4)
#
# Branches all 4 substrate-hack probes cleanly from `checkpoints/flagship_tempered_200k/best.pt`
# (`s = 199,000`, `val_nll = 1.3754`) for `25,000` steps each (`199k -> 224k`, ~38-44 min/arm,
# ~2h 45m total) and refreshes `reports/canary_comparison.{html,md}` after each arm finishes.
#
# Usage:
#   bash scripts/run_revival_probes_5090.sh

set -euo pipefail

cd "$(dirname "$0")/.."

BASE_CKPT="checkpoints/flagship_tempered_200k/best.pt"
if [[ ! -f "$BASE_CKPT" ]]; then
  echo "ERROR: Base crystal checkpoint $BASE_CKPT not found!" >&2
  exit 1
fi

ARMS=(
  "configs/revival_r1_tikhonov_spring.yaml"
  "configs/revival_r2_svd_corelock.yaml"
  "configs/revival_r3_zpd_kl_practice.yaml"
  "configs/revival_r4_neocortex_ema.yaml"
)

echo "========================================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting 4-Arm Non-Melting Revival Suite on RTX 5090"
echo "Base Crystal: $BASE_CKPT (s=199,000, val_nll=1.3754)"
echo "========================================================================"

for idx in "${!ARMS[@]}"; do
  cfg="${ARMS[$idx]}"
  num=$((idx + 1))
  run_name="$(basename "$cfg" .yaml)"
  out_dir="checkpoints/${run_name}"

  echo ""
  echo "------------------------------------------------------------------------"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] [${num}/${#ARMS[@]}] Launching ${run_name} (${cfg})"
  echo "------------------------------------------------------------------------"

  if [[ -f "${out_dir}/latest.pt" ]]; then
    echo "  -> Existing ${out_dir}/latest.pt detected; resuming in-place..."
    uv run polyglot train --config "$cfg" --resume "${out_dir}/latest.pt" --device 5090
  else
    uv run polyglot train --config "$cfg" --resume "$BASE_CKPT" --device 5090
  fi

  echo "[$(date '+%Y-%m-%d %H:%M:%S')] [${num}/${#ARMS[@]}] Refreshing canary_comparison.{html,md}..."
  uv run polyglot report --device 5090 --beams 4
done

echo ""
echo "========================================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] All 4 RTX 5090 Revival Probes (R1-R4) Completed!"
echo "========================================================================"
