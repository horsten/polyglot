#!/usr/bin/env bash
# PR-113: Seamless 60,000 -> 180,000 (1.97B -> 5.90B unique ClimbMix-400B tokens)
# Chef's Torch 234.94M d16 K*=2 Flagship Continuation on RTX 5090 (tmux %1).
set -euo pipefail
cd /home/th/src/polyglot
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export PYTHONDONTWRITEBYTECODE=1

RESUME_CKPT="checkpoints_llm/llm_235m_d16_k2_equimuon_chefs_torch_60k/latest.pt"
if [[ -f "checkpoints_llm/llm_235m_d16_k2_equimuon_chefs_torch_gold_180k/latest.pt" ]]; then
  RESUME_CKPT="checkpoints_llm/llm_235m_d16_k2_equimuon_chefs_torch_gold_180k/latest.pt"
fi

exec .venv/bin/polyglot-llm train \
  --config configs/llm_235m_d16_k2_equimuon_chefs_torch_gold_180k.yaml \
  --resume "${RESUME_CKPT}" \
  --device cuda:0
