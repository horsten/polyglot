#!/usr/bin/env bash
# ==============================================================================
# Deterministic Fused Pipeline Validation on Real 235M PR-107 (RTX 5090, tmux %1)
# ==============================================================================
# 1. Check A (~50s): 0-ULP bit-for-bit stop/resume parity on real 235M PR-107
#    `step_056000.pt` (56,000 -> 56,020 uninterrupted vs 56,000 -> 56,010 + 56,010 -> 56,020).
# 2. Check B (~36m): Full 4,000-step replay `step_056000.pt -> 60,000` comparing
#    `val_bpb`, `val_loss`, `COREnc`, `COREv2`, and post-fusion `tok/s` & `MFU%`
#    against the original pre-fusion PR-107 run (`metrics.jsonl`).
# All active `output_dir` checkpoints (`latest.pt` + same-FS `best.pt` hardlinks)
# run on fast silent local NVMe (`.cache/polyglot/val_replays`) so the GPU never
# blocks on synchronous USB magnetic-disk writes or contends with `tmux %3` reads;
# temporary `.pt` files are cleaned up automatically once `validation_summary.json`
# is recorded.
# ==============================================================================
set -euo pipefail

cd /home/th/src/polyglot
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export PYTHONDONTWRITEBYTECODE=1

ARCHIVE_SRC_CKPT="/run/media/th/Library/scratch/polyglot/checkpoints_llm/llm_235m_d16_k2_equimuon_chefs_torch_60k/step_056000.pt"
REPLAY_ROOT="/home/th/src/polyglot/.cache/polyglot/val_replays"
SRC_CKPT="${REPLAY_ROOT}/step_056000_nvme.pt"
DIR_FULL="${REPLAY_ROOT}/pr107_56000_56020_full"
DIR_SPLIT="${REPLAY_ROOT}/pr107_56000_56020_split"
DIR_60K="${REPLAY_ROOT}/pr107_56k_60k_fused"

rm -rf "${DIR_FULL}" "${DIR_SPLIT}" "${DIR_60K}" /run/media/th/Library/scratch/polyglot/val_replays
mkdir -p "${REPLAY_ROOT}"
if [[ ! -f "${SRC_CKPT}" ]]; then
  echo "[Staging] Copying step_056000.pt once sequentially to local NVMe scratch..."
  cp -f "${ARCHIVE_SRC_CKPT}" "${SRC_CKPT}"
fi

echo "======================================================================"
echo "[Check A] 0-ULP Fused Stop/Resume Bit-Parity on 235M PR-107 (56000->56020)"
echo "======================================================================"

.venv/bin/polyglot-llm train \
  --config configs/llm_235m_d16_k2_equimuon_chefs_torch_60k.yaml \
  --resume "${SRC_CKPT}" \
  --output-dir "${DIR_FULL}" \
  --max-steps 56020 \
  --device cuda:0 \
  --set training.archive_dir=null \
  --set training.eval_every=10 \
  --set training.core_every=0 \
  --set training.sample_every=0 \
  --set training.save_every=20 \
  --set training.log_every=10

.venv/bin/polyglot-llm train \
  --config configs/llm_235m_d16_k2_equimuon_chefs_torch_60k.yaml \
  --resume "${SRC_CKPT}" \
  --output-dir "${DIR_SPLIT}" \
  --max-steps 56010 \
  --device cuda:0 \
  --set training.archive_dir=null \
  --set training.eval_every=10 \
  --set training.core_every=0 \
  --set training.sample_every=0 \
  --set training.save_every=10 \
  --set training.log_every=10

.venv/bin/polyglot-llm train \
  --config configs/llm_235m_d16_k2_equimuon_chefs_torch_60k.yaml \
  --resume "${DIR_SPLIT}/latest.pt" \
  --output-dir "${DIR_SPLIT}" \
  --max-steps 56020 \
  --device cuda:0 \
  --set training.archive_dir=null \
  --set training.eval_every=10 \
  --set training.core_every=0 \
  --set training.sample_every=0 \
  --set training.save_every=10 \
  --set training.log_every=10

.venv/bin/python - << 'PYEOF'
from pathlib import Path
import torch

root = Path("/home/th/src/polyglot/.cache/polyglot/val_replays")
a = torch.load(root / "pr107_56000_56020_full" / "latest.pt", map_location="cpu", weights_only=False)
b = torch.load(root / "pr107_56000_56020_split" / "latest.pt", map_location="cpu", weights_only=False)
assert a["step"] == b["step"] == 56020, (a["step"], b["step"])
checked = 0
for sec in ("model_state_dict", "live_model_state_dict", "ema_shadow_fp32"):
    sa, sb = a[sec], b[sec]
    assert set(sa.keys()) == set(sb.keys())
    for k in sa:
        assert torch.equal(sa[k], sb[k]), f"ULP mismatch in {sec}[{k}]!"
        checked += 1
print(f"[PASS] Check A: 0-ULP bit-exact stop/resume parity across {checked} tensors at step 56,020!")
PYEOF

rm -rf "${DIR_FULL}" "${DIR_SPLIT}"

echo "======================================================================"
echo "[Check B] Full 4,000-Step Replay (56,000 -> 60,000) vs Pre-Fusion PR-107"
echo "======================================================================"

.venv/bin/polyglot-llm train \
  --config configs/llm_235m_d16_k2_equimuon_chefs_torch_60k.yaml \
  --resume "${SRC_CKPT}" \
  --output-dir "${DIR_60K}" \
  --max-steps 60000 \
  --device cuda:0 \
  --set training.archive_dir=null

.venv/bin/python - << 'PYEOF'
import json
from pathlib import Path

orig_p = Path("checkpoints_llm/llm_235m_d16_k2_equimuon_chefs_torch_60k/metrics.jsonl")
rep_p = Path("/home/th/src/polyglot/.cache/polyglot/val_replays/pr107_56k_60k_fused/metrics.jsonl")

def load_evals(p: Path):
    ev = {}
    mfus = []
    toks = []
    for ln in p.read_text().splitlines():
        r = json.loads(ln)
        s = int(r.get("step", 0))
        if r.get("type") == "eval" and s >= 56000:
            ev[s] = r
        elif r.get("type") == "train" and s > 56100:
            if r.get("mfu_pct") is not None:
                mfus.append(float(r["mfu_pct"]))
            if r.get("tok_per_s") is not None:
                toks.append(float(r["tok_per_s"]))
    return ev, (sum(mfus) / len(mfus) if mfus else None), (sum(toks) / len(toks) if toks else None)

orig_ev, orig_mfu, _ = load_evals(orig_p)
rep_ev, rep_mfu, rep_toks = load_evals(rep_p)

summary = {
    "orig_mean_mfu_pct": orig_mfu,
    "fused_mean_mfu_pct": rep_mfu,
    "fused_mean_tok_per_s": rep_toks,
    "steps": {},
}
print("\n=== PR-107 56k -> 60k Fused Replay vs Original Pre-Fusion Telemetry ===")
print(f"Mean MFU%: pre-fusion={orig_mfu:.2f}% -> post-fusion={rep_mfu:.2f}% (tok/s={rep_toks})")
for s in sorted(set(orig_ev) & set(rep_ev)):
    o, n = orig_ev[s], rep_ev[s]
    dbpb = float(n["val_bpb"]) - float(o["val_bpb"])
    dnll = float(n["val_loss"]) - float(o["val_loss"])
    summary["steps"][str(s)] = {
        "orig_val_bpb": o.get("val_bpb"),
        "fused_val_bpb": n.get("val_bpb"),
        "delta_val_bpb": dbpb,
        "orig_val_loss": o.get("val_loss"),
        "fused_val_loss": n.get("val_loss"),
        "delta_val_loss": dnll,
        "orig_core_nc": o.get("core_metric"),
        "fused_core_nc": n.get("core_nc_metric", n.get("core_metric")),
        "fused_core_v2": n.get("core_v2_metric"),
    }
    print(
        f"  step {s:,}: orig_bpb={o['val_bpb']:.6f} vs fused_bpb={n['val_bpb']:.6f} (Δ={dbpb:+.6f}) | "
        f"orig_COREnc={o.get('core_metric')} vs fused_COREnc={n.get('core_nc_metric', n.get('core_metric'))} | "
        f"fused_COREv2={n.get('core_v2_metric')}"
    )

out_json = rep_p.parent / "validation_summary.json"
out_json.write_text(json.dumps(summary, indent=2) + "\n")
rep_report_dir = Path("reports/pr107_fused_replay")
rep_report_dir.mkdir(parents=True, exist_ok=True)
(rep_report_dir / "validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(f"[DONE] Saved validation summary to {rep_report_dir / 'validation_summary.json'}")
PYEOF

rm -f "${SRC_CKPT}" "${DIR_60K}/best.pt" "${DIR_60K}/best_core.pt" "${DIR_60K}/latest.pt"
echo "[CLEANUP] Removed temporary NVMe .pt weights; metrics.jsonl & validation_summary.json preserved."
