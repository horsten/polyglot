#!/usr/bin/env bash
# Incremental Mechanistic & Cooldown-Probe Queue for RTX 4090 (~3h 40m total)
#
# Designed to run in parallel on the RTX 4090 (`--device 4090`) while the RTX 5090 runs
# `configs/flagship_tempered_200k.yaml` (~4h 40m). Executes three surgical experiments
# recommended by the Law 6 peer review (`reviews/01_Law_6/REVIEW_NOTES.md` §6):
#
#   1. [P5: ~31 min, 16k steps] `probe_p5_tempered_80to96k`:
#      Resumes archived `flagship_tempered_120k/step_080000.pt` (m0 = 0.197364) and linearly
#      quenches to 0 at step 96,000.
#   2. [P6: ~31 min, 16k steps] `probe_p6_hybrid200_80to96k`:
#      Resumes archived `flagship_hybrid_200k/step_080000.pt` (m0 = 0.178228) and linearly
#      quenches to 0 at step 96,000 — pinning down the exact mid-run crossover between 68k
#      (where hybrid led by -0.022) and 120k (where tempered led by -0.015).
#   3. [H3-Branch: ~2h 38m, 80k steps] `probe_h3_decoupled_adamw_40to120k`:
#      Resumes archived `flagship_tempered_120k/step_040000.pt` (right after Epoch 1, eliminating
#      all early seed-divergence noise!) with Muon unchanged (`wsd_power(1.5)` + `coupled_lr(0.35)`)
#      and AdamW decoupled onto `wsd_linear` (`1.21x -> 3.4x` higher AdamW LR across 40k..120k),
#      directly testing Hypothesis H3 against `flagship_tempered_120k` (`1.4061`)!

set -euo pipefail

ARCHIVE_ROOT="/run/media/th/Library/scratch/polyglot/checkpoints"

echo "========================================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting RTX 4090 Incremental Review Queue"
echo "========================================================================"

# 1. Cooldown Probe P5: tempered_120k @ 80k -> 96k (16k linear quench from m0=0.197364)
CKPT_P5="${ARCHIVE_ROOT}/flagship_tempered_120k/step_080000.pt"
if [[ -f "${CKPT_P5}" ]]; then
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] [1/3] Running Cooldown Probe P5 (tempered_120k 80k -> 96k)..."
  uv run polyglot train \
    --config configs/flagship_tempered_120k.yaml \
    --resume "${CKPT_P5}" \
    --device 4090 \
    --set training.output_dir=checkpoints/probe_p5_tempered_80to96k \
    --set training.archive_dir=null \
    --set training.max_steps=96000 \
    --set training.eval_every=2000 \
    --set training.save_every=8000 \
    --set optim.cooldown_start_step=80000 \
    --set optim.cooldown_start_mult=0.197364
else
  echo "[WARN] ${CKPT_P5} not found; skipping P5."
fi

# 2. Cooldown Probe P6: hybrid_200k @ 80k -> 96k (16k linear quench from m0=0.178228)
CKPT_P6="${ARCHIVE_ROOT}/flagship_hybrid_200k/step_080000.pt"
if [[ -f "${CKPT_P6}" ]]; then
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] [2/3] Running Cooldown Probe P6 (hybrid_200k 80k -> 96k)..."
  uv run polyglot train \
    --config configs/flagship_hybrid_200k.yaml \
    --resume "${CKPT_P6}" \
    --device 4090 \
    --set training.output_dir=checkpoints/probe_p6_hybrid200_80to96k \
    --set training.archive_dir=null \
    --set training.max_steps=96000 \
    --set training.eval_every=2000 \
    --set training.save_every=8000 \
    --set optim.cooldown_start_step=80000 \
    --set optim.cooldown_start_mult=0.178228
else
  echo "[WARN] ${CKPT_P6} not found; skipping P6."
fi

# 3. Mechanistic H3 Test: Decoupled Linear AdamW branched from tempered_120k @ 40k -> 120k (80k steps)
CKPT_H3="${ARCHIVE_ROOT}/flagship_tempered_120k/step_040000.pt"
if [[ -f "${CKPT_H3}" ]]; then
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] [3/3] Running H3 Decoupled-AdamW Branch (40k -> 120k)..."
  uv run polyglot train \
    --config configs/flagship_tempered_decoupled_120k.yaml \
    --resume "${CKPT_H3}" \
    --device 4090 \
    --set training.output_dir=checkpoints/probe_h3_decoupled_adamw_120k
else
  echo "[WARN] ${CKPT_H3} not found; falling back to full 0 -> 120k decoupled run..."
  uv run polyglot train \
    --config configs/flagship_tempered_decoupled_120k.yaml \
    --device 4090
fi

echo "========================================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] All 3 RTX 4090 incremental experiments finished!"
echo "========================================================================"
