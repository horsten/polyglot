#!/usr/bin/env bash
set -euo pipefail

cd /home/th/src/polyglot
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1

echo "=== [PR-77a] 8.1-Epoch Repetitive ClimbMix Control: dropout=0.0, Uniform CE (RTX 4090) ==="
uv run polyglot-llm train --config configs/llm_47m_rep8ep_nodrop_6k.yaml --device cuda:0

echo "=== [PR-77b] 8.1-Epoch Repetitive ClimbMix Arm B: dropout=0.10, Uniform CE (RTX 4090) ==="
uv run polyglot-llm train --config configs/llm_47m_rep8ep_drop01_6k.yaml --device cuda:0

echo "=== [PR-77c] 8.1-Epoch Repetitive ClimbMix Arm C: dropout=0.0 + EpistemicScoreboard (RTX 4090) ==="
uv run polyglot-llm train --config configs/llm_47m_rep8ep_epistemic_6k.yaml --device cuda:0

echo "=== Refreshing LLM Comparison Dashboard on CPU ==="
CUDA_VISIBLE_DEVICES="" uv run polyglot-llm report
echo "=== [PR-77a/b/c] ALL 3 ARMS COMPLETE ==="
