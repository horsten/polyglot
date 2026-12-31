#!/usr/bin/env bash
# Committed Reproducible Runner for Pre-Registered `PR-115a .. PR-115c` on RTX 4090 (`PCI_BUS_ID=1`):
# Stage 1 (~2.1h):
#   - `PR-115a`: `235M d16 K=2` `128k` superbatch (`p = 0.50`) `0 -> 1,500` steps (`196.61M` tok)
#   - `PR-115b`: `235M d16 K=2` `128k` superbatch (`p = 0.65`) `0 -> 1,500` steps (`196.61M` tok)
# Stage 2 (~4.9h):
#   - Deterministically selects `argmin val_bpb(1,500)` (`tie-break`: higher `core_v2_metric(1,500)`),
#     retires the non-winning Stage-1 `.pt` weights to Library with local symlinks if NVMe < 42 GB free,
#     records `reports/pr115_stage1_selection.json`, and seamlessly resumes the Stage-1 winner
#     from `step 1,500 -> 10,000` (`1,310.72M` tokens = `PR-107 @ step 40,000`)!

set -euo pipefail

cd /home/th/src/polyglot

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1

echo "=== [PR-115a] Launching 128k Superbatch Action-Horizon Similitude Arm A (p=0.50, 0 -> 1,500 steps = 196.61M tok) ==="
if [ ! -f "checkpoints_llm/llm_235m_d16_k2_chefs_torch_sb128k_p50_197m/latest.pt" ]; then
  uv run polyglot-llm train \
    -c configs/llm_235m_d16_k2_chefs_torch_sb128k_p50_197m.yaml \
    --device cuda:0
else
  uv run polyglot-llm train \
    -c configs/llm_235m_d16_k2_chefs_torch_sb128k_p50_197m.yaml \
    --resume checkpoints_llm/llm_235m_d16_k2_chefs_torch_sb128k_p50_197m/latest.pt \
    --device cuda:0
fi

echo "=== [PR-115b] Launching 128k Superbatch Power-Lines Geodesic Arm B (p=0.65, 0 -> 1,500 steps = 196.61M tok) ==="
if [ ! -f "checkpoints_llm/llm_235m_d16_k2_chefs_torch_sb128k_p65_197m/latest.pt" ]; then
  uv run polyglot-llm train \
    -c configs/llm_235m_d16_k2_chefs_torch_sb128k_p65_197m.yaml \
    --device cuda:0
else
  uv run polyglot-llm train \
    -c configs/llm_235m_d16_k2_chefs_torch_sb128k_p65_197m.yaml \
    --resume checkpoints_llm/llm_235m_d16_k2_chefs_torch_sb128k_p65_197m/latest.pt \
    --device cuda:0
fi

echo "=== [PR-115 Stage-1 Gate] Scoring PR-115a vs PR-115b at step=1,500 (196.61M tok) ==="
read -r WINNER_CFG WINNER_RESUME LOSER_DIR < <(
  CUDA_VISIBLE_DEVICES="" uv run python - <<'PY'
import json
from pathlib import Path

arms = [
    (
        "PR-115a",
        0.50,
        Path("checkpoints_llm/llm_235m_d16_k2_chefs_torch_sb128k_p50_197m"),
        "configs/llm_235m_d16_k2_chefs_torch_sb128k_p50_1311m.yaml",
    ),
    (
        "PR-115b",
        0.65,
        Path("checkpoints_llm/llm_235m_d16_k2_chefs_torch_sb128k_p65_197m"),
        "configs/llm_235m_d16_k2_chefs_torch_sb128k_p65_1311m.yaml",
    ),
]

records = []
for arm_id, p_val, run_dir, cont_cfg in arms:
    rows = [
        json.loads(ln)
        for ln in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    ev1500 = [r for r in rows if r.get("type") == "eval" and int(r.get("step", -1)) == 1500]
    if not ev1500:
        raise RuntimeError(f"Missing step=1500 eval in {run_dir}/metrics.jsonl")
    ev = ev1500[-1]
    records.append(
        {
            "arm": arm_id,
            "power": p_val,
            "run_dir": str(run_dir),
            "cont_cfg": cont_cfg,
            "resume_ckpt": str(run_dir / "latest.pt"),
            "val_bpb_1500": float(ev["val_bpb"]),
            "val_loss_1500": float(ev["val_loss"]),
            "core_v2_1500": float(ev.get("core_v2_metric") or -9.0),
            "core_nc_1500": float(ev.get("core_nc_metric", ev.get("core_metric")) or -9.0),
        }
    )

records.sort(key=lambda r: (r["val_bpb_1500"], -r["core_v2_1500"]))
winner, loser = records[0], records[1]
out_json = Path("reports/pr115_stage1_selection.json")
out_json.parent.mkdir(parents=True, exist_ok=True)
out_json.write_text(
    json.dumps({"winner": winner, "runner_up": loser}, indent=2) + "\n",
    encoding="utf-8",
)
print(f"{winner['cont_cfg']} {winner['resume_ckpt']} {loser['run_dir']}")
PY
)

echo "Selected Stage-1 Winner -> config=${WINNER_CFG} resume=${WINNER_RESUME} (archiving runner-up ${LOSER_DIR} weights to Library)"
ARCH_LOSER="/run/media/th/Library/scratch/polyglot/${LOSER_DIR}"
mkdir -p "${ARCH_LOSER}"
for pt in best.pt best_core.pt latest.pt; do
  if [ -f "${LOSER_DIR}/${pt}" ] && [ ! -L "${LOSER_DIR}/${pt}" ]; then
    ionice -c 3 mv -f "${LOSER_DIR}/${pt}" "${ARCH_LOSER}/${pt}"
    ln -s "${ARCH_LOSER}/${pt}" "${LOSER_DIR}/${pt}"
  fi
done

echo "=== [PR-115c] Seamlessly Resuming Stage-1 Winner (1,500 -> 10,000 steps = 1.311B tokens) ==="
uv run polyglot-llm train \
  -c "${WINNER_CFG}" \
  --resume "${WINNER_RESUME}" \
  --device cuda:0

echo "=== [PR-115 Complete] Refreshing reports/llm_comparison.{html,md} ==="
CUDA_VISIBLE_DEVICES="" uv run polyglot-llm report
