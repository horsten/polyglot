#!/usr/bin/env bash
# PR-112 Reproducible RTX 4090 Driver: Seamless Horizon-Free Continuous Carnot + Chef's Torch SFT (Arm B)
# vs. nanochat-Style Reheated WSD SFT (Arm A, running on RTX 5090).
#
# Uses device_batch_size=4, grad_accum_steps=8 (32,768 packed tok/step = 1:1 global batch parity with 8x4,
# while capping VRAM at ~12.5 GiB so concurrent interactive `polyglot-llm chat --web` on RTX 4090 never OOMs).
#
# Usage:
#   bash scripts/run_pr112_seamless_sft_4090.sh phase1   # 500-step chat_quick_seamless + 22-task Base CORE Alignment-Tax audit
#   bash scripts/run_pr112_seamless_sft_4090.sh phase2   # 2,400-step full_nanochat_mix_seamless + A2 vs B2 ChatCORE & Base CORE audit
#   bash scripts/run_pr112_seamless_sft_4090.sh all
set -euo pipefail

PHASE="${1:-all}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export PYTHONDONTWRITEBYTECODE=1

BASE_CKPT="checkpoints_llm/llm_235m_d16_k2_equimuon_chefs_torch_60k/best.pt"
OUT_DIR="${REPO_ROOT}/reports/pr112_seamless_sft"
mkdir -p "$OUT_DIR"
LOG="${OUT_DIR}/pr112_4090.log"

run_phase1() {
  echo "=== [$(date -Is)] PR-112a Phase 1: Training Arm B1 (sft_chat_quick_seamless.yaml, 500 steps) on RTX 4090 ===" | tee -a "$LOG"
  df -h . /run/media/th/Library | tee -a "$LOG"

  uv run polyglot-llm sft \
    --base "$BASE_CKPT" \
    --config configs/sft_chat_quick_seamless.yaml \
    --device cuda:0 \
    --set training.device_batch_size=4 \
    --set training.grad_accum_steps=8 \
    --overwrite 2>&1 | tee -a "$LOG"

  CUDA_VISIBLE_DEVICES="" uv run polyglot-llm report >/dev/null 2>&1 || true

  echo "--- [$(date -Is)] Running PR-112a Phase-1 22-Task Base CORE Retention ('Alignment Tax') & Probe Audit (Pretrain vs Arm A1 WSD vs Arm B1 Seamless) ---" | tee -a "$LOG"
  .venv/bin/python - "$OUT_DIR" << 'EOF' | tee -a "$LOG"
import json, sys, torch
from pathlib import Path
from polyglot.llm.chat import LLMChatEngine
from polyglot.llm.checkpoint import load_llm_checkpoint
from polyglot.llm.eval import evaluate_core_benchmark
from polyglot.llm.trainer import resolve_llm_tokenizer

out_dir = Path(sys.argv[1])
dev = torch.device("cuda:0")

arms = [
    ("base_pr107_60k", "checkpoints_llm/llm_235m_d16_k2_equimuon_chefs_torch_60k/best.pt", False),
    ("arm_a1_wsd_quick", "checkpoints_llm/sft_llm_235m_d16_k2_equimuon_chefs_torch_60k_chat_quick/best.pt", True),
    ("arm_b1_seamless_quick", "checkpoints_llm/sft_llm_235m_d16_k2_equimuon_chefs_torch_60k_chat_quick_seamless/best.pt", True),
]

probes = [
    ("newton_identity", "Who are you, and can you explain in two sentences how Newton's first law works?"),
    ("birthday_52_to_53", "I wonder how old I am when I was 52 years old on September 1st and my birthday is December 1st and today is December 30th."),
]

summary = {}
for tag, p_str, run_chat in arms:
    p = Path(p_str)
    m, cfg, meta = load_llm_checkpoint(p, device=dev, include_optimizer=False)
    tok = resolve_llm_tokenizer(cfg, meta)
    m.eval()
    core_res = evaluate_core_benchmark(
        m,
        tok,
        Path(cfg.data.eval_bundle_dir),
        device=dev,
        precision="bf16",
        max_per_task=250,
    )
    tasks = core_res.centered_results
    c22 = float(core_res.core_metric)
    c20 = sum(v for k, v in tasks.items() if k not in ("boolq", "commonsense_qa")) / 20.0

    chat_outs = {}
    if run_chat:
        eng = LLMChatEngine(m, tok, device=dev, precision="bf16")
        for pid, prompt_txt in probes:
            chunks = []
            for evt in eng.stream_reply([{"role": "user", "content": prompt_txt}], temperature=0.0, top_k=1, max_new_tokens=200, seed=42):
                if evt["kind"] == "text":
                    chunks.append(evt["text"])
                elif evt["kind"] == "python_expr":
                    chunks.append(f" [calc: {evt['text']}")
                elif evt["kind"] == "python_output":
                    chunks.append(f" = {evt['text']}] ")
            chat_outs[pid] = "".join(chunks).strip()

    sft_ev = {}
    mp = p.parent / "metrics.jsonl"
    if mp.is_file() and run_chat:
        evs = [json.loads(ln) for ln in mp.read_text().splitlines() if ln.strip() and json.loads(ln).get("type") == "eval"]
        if evs:
            sft_ev = {k: evs[-1].get(k) for k in ("step", "val_loss", "val_bpb", "chatcore", "chatcore_cat", "carnot_c", "carnot_thermal_gap")}

    summary[tag] = {
        "step": meta.get("step"),
        "base_core_22": c22,
        "base_clean_20": c20,
        "arc_easy": tasks.get("arc_easy"),
        "arc_challenge": tasks.get("arc_challenge"),
        "piqa": tasks.get("piqa"),
        "hellaswag_zs": tasks.get("hellaswag_zeroshot"),
        "winogrande": tasks.get("winogrande"),
        "sft_final_eval": sft_ev,
        "chat_probes_greedy": chat_outs,
    }
    print(f"[{tag:22s}] step={meta.get('step')} | Base CORE22={c22:.5f} | Base Clean20={c20:.5f} | ARC-E={tasks.get('arc_easy'):.4f} ARC-C={tasks.get('arc_challenge'):.4f} PIQA={tasks.get('piqa'):.4f} | SFT={sft_ev}", flush=True)
    for pid, resp in chat_outs.items():
        print(f"  -> [{pid}]: {resp[:260].replace(chr(10), ' ')}", flush=True)
    del m
    torch.cuda.empty_cache()

base_c = summary["base_pr107_60k"]["base_core_22"]
a1_c = summary["arm_a1_wsd_quick"]["base_core_22"]
b1_c = summary["arm_b1_seamless_quick"]["base_core_22"]
summary["deltas"] = {
    "a1_alignment_tax_core22": a1_c - base_c,
    "b1_alignment_tax_core22": b1_c - base_c,
    "b1_minus_a1_core22": b1_c - a1_c,
    "b1_minus_a1_clean20": summary["arm_b1_seamless_quick"]["base_clean_20"] - summary["arm_a1_wsd_quick"]["base_clean_20"],
}
print("DELTAS:", json.dumps(summary["deltas"], indent=2), flush=True)
(out_dir / "phase1_500step_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
EOF
}

run_phase2() {
  echo "=== [$(date -Is)] PR-112b Phase 2: Training Arm B2 (sft_full_nanochat_mix_seamless.yaml, 2,400 steps) on RTX 4090 ===" | tee -a "$LOG"
  uv run polyglot-llm sft \
    --base "$BASE_CKPT" \
    --config configs/sft_full_nanochat_mix_seamless.yaml \
    --device cuda:0 \
    --max-steps 2400 \
    --set training.device_batch_size=4 \
    --set training.grad_accum_steps=8 \
    --overwrite 2>&1 | tee -a "$LOG"

  CUDA_VISIBLE_DEVICES="" uv run polyglot-llm report >/dev/null 2>&1 || true
  echo "=== [$(date -Is)] Completed PR-112b Phase 2 (Arm B2 @ 2,400 steps) ===" | tee -a "$LOG"
}

case "$PHASE" in
  phase1) run_phase1 ;;
  phase2) run_phase2 ;;
  all)    run_phase1 && run_phase2 ;;
  *) echo "Unknown phase: $PHASE (expected phase1, phase2, or all)" >&2; exit 2 ;;
esac
