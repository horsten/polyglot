#!/usr/bin/env bash
# PR-110 Reproducible Seq2Seq INT8/INT4 & Physical Gracemont N100-Class Edge-CPU Benchmark Driver
# Pre-registered in `commit 6d21a2e` (`docs/RESEARCH_LOG.md` & `ARCHITECTURE.md` §9).
#
# Usage:
#   bash scripts/run_pr110_seq2seq_quant.sh [OUT_DIR]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONDONTWRITEBYTECODE=1

OUT_DIR="${1:-${REPO_ROOT}/reports/pr110_quant_audit}"
mkdir -p "$OUT_DIR"
SCRIPT="${REPO_ROOT}/scripts/bench_pr110_seq2seq_quant.py"
LOG="${OUT_DIR}/pr110_quant.log"

echo "=== [$(date -Is)] Launching PR-110 Seq2Seq Quantization & Gracemont N100-Class Edge-CPU Study ===" | tee "$LOG"

# 1. Full 1,951-pair Held-Out TEST & 56-Probe Tiebreaker Audit on RTX 4090 (PCI_BUS_ID=1, leaving RTX 5090 untouched)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  .venv/bin/python "$SCRIPT" --phase gpu --out-dir "$OUT_DIR" 2>&1 | tee -a "$LOG"

# 2. Physical 1-Core Gracemont E-Core (CPU 28) Real C++ AVX-VNNI INT8 Benchmark
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 28 .venv/bin/python "$SCRIPT" --phase cpu --threads 1 --tag 1_ecore --out-dir "$OUT_DIR" 2>&1 | tee -a "$LOG"

# 3. Physical 4-Core Gracemont E-Core Cluster (CPUs 28-31 = Intel N100 Mini-PC Equivalent) Benchmark
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  taskset -c 28-31 .venv/bin/python "$SCRIPT" --phase cpu --threads 4 --tag 4_ecores_n100 --out-dir "$OUT_DIR" 2>&1 | tee -a "$LOG"

echo "=== [$(date -Is)] Completed PR-110 All Phases ===" | tee -a "$LOG"
