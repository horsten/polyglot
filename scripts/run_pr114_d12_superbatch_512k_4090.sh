#!/usr/bin/env bash
# PR-114: Short d12 (110.15M, K=3 -> 32L_eff) 512k-token (524,288 tok/step) superbatch probe on RTX 4090 (tmux %3).
# Strict PCI_BUS_ID=1 isolation so active RTX 5090 flagship run PR-113 (tmux %1) is never touched.
set -euo pipefail

cd /home/th/src/polyglot
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export PYTHONDONTWRITEBYTECODE=1

exec .venv/bin/polyglot-llm train \
  --config configs/llm_110m_d12_k3_equimuon_superbatch_512k_197m.yaml \
  --device 4090
