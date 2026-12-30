#!/usr/bin/env bash
# Reproducible SFT Pipeline for PR-107 (234.94M d16 K=2 Chef's Torch Flagship @ 60,000) on RTX 5090
# Stage 1 (~5-6 min): configs/sft_chat_quick.yaml -> fast conversational checkpoint ready for immediate chat
# Stage 2 (~45 min) : configs/sft_full_nanochat_mix.yaml -> full 1:1 nanochat-parity SFT + Python calculator + ChatCORE
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export PYTHONDONTWRITEBYTECODE=1

BASE_CKPT="checkpoints_llm/llm_235m_d16_k2_equimuon_chefs_torch_60k/best.pt"
LOG_DIR="${REPO_ROOT}/reports/sft_pr107"
mkdir -p "$LOG_DIR"
LOG="${LOG_DIR}/sft_pr107_5090.log"

echo "=== [$(date -Is)] Launching SFT Stage 1 (sft_chat_quick.yaml) on PR-107 (${BASE_CKPT}) ===" | tee -a "$LOG"
df -h . /run/media/th/Library | tee -a "$LOG"

uv run polyglot-llm sft \
  --base "$BASE_CKPT" \
  --config configs/sft_chat_quick.yaml \
  --device cuda:0 \
  --overwrite 2>&1 | tee -a "$LOG"

CUDA_VISIBLE_DEVICES="" uv run polyglot-llm report >/dev/null 2>&1 || true
echo "=== [$(date -Is)] Completed SFT Stage 1 -> checkpoints_llm/sft_llm_235m_d16_k2_equimuon_chefs_torch_60k_chat_quick/best.pt ===" | tee -a "$LOG"

echo "=== [$(date -Is)] Launching SFT Stage 2 (sft_full_nanochat_mix.yaml) on PR-107 (${BASE_CKPT}) ===" | tee -a "$LOG"
uv run polyglot-llm sft \
  --base "$BASE_CKPT" \
  --config configs/sft_full_nanochat_mix.yaml \
  --device cuda:0 \
  --overwrite 2>&1 | tee -a "$LOG"

CUDA_VISIBLE_DEVICES="" uv run polyglot-llm report >/dev/null 2>&1 || true
echo "=== [$(date -Is)] Completed SFT Stage 2 -> checkpoints_llm/sft_llm_235m_d16_k2_equimuon_chefs_torch_60k_full_nanochat_mix/best.pt ===" | tee -a "$LOG"
