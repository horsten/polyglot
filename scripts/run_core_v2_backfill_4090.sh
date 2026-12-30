#!/usr/bin/env bash
# Two-stage historical COREv2 + COREnc backfill on RTX 4090 (tmux %3):
#   Stage 1: all saved best.pt / latest.pt (pretrain + SFT) -> immediate report refresh
#   Stage 2: incremental archived step_XXXXXX.pt sweep -> full trajectory curves
set -euo pipefail
cd /home/th/src/polyglot
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export PYTHONDONTWRITEBYTECODE=1

echo "=== [Stage 1/2] Backfilling saved best.pt / latest.pt across all runs (RTX 4090) ==="
.venv/bin/polyglot-llm report --backfill-core --include-sft-backfill --device cuda:0

echo "=== [Stage 2/2] Backfilling archived step_XXXXXX.pt checkpoints (RTX 4090) ==="
.venv/bin/polyglot-llm report --backfill-core --backfill-archived-steps --device cuda:0
