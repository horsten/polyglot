#!/usr/bin/env bash
# Committed Reproducible Runner for Pre-Registered `PR-116a .. PR-116c` on RTX 5090 (`PCI_BUS_ID=0`, `tmux %1`):
# Forks cleanly off archived `PR-113 @ step_092000.pt` (`3,014.66M` tok, keeping `PR-113` untouched!)
# across `PR-113`'s recorded `92,000 -> 102,000` (`3,014.66M -> 3,342.34M` tok) overlap window:
#   - Stage 1a (~42 min): `PR-116a` (`128k` superbatch, `bf16_weights: true`, `max-autotune`, `PE-12 l0=1e-4`,
#     Wiener-toned `batch_ema_scale_power: 1.00`, `muon_polar_notch_kappa: 0.0`), `92,000 -> 94,500` steps.
#   - Stage 1b (~42 min): `PR-116b` (single isolated variable `muon_polar_notch_kappa: 0.45, power: 2`),
#     `92,000 -> 94,500` steps (`3,342.34M` tok).
#   - Stage 2 Gate (`reports/pr116_stage1_selection.json`):
#     1. Non-regression guard vs. `PR-113 @ 102,000`: eligible iff `val_bpb(94,500) <= val_bpb(PR-113 @ 102,000) + 0.00100`.
#     2. If neither `128k` arm passes, archives both forks' `.pt` weights to `Library` with symlinks and
#        automatically `--resume`s `PR-113` from `checkpoints_llm/llm_235m_d16_k2_equimuon_chefs_torch_gold_180k/latest.pt`!
#     3. If eligible, promotes `PR-116b` when `mean_COREv2(116b, 92.5k..94.5k) > mean_COREv2(116a, 92.5k..94.5k)`
#        and `val_bpb(116b, 94.5k) <= val_bpb(116a, 94.5k) + 0.00050`, otherwise promotes `argmin val_bpb(94,500)`
#        (tie-break: higher `mean_COREv2`) seamlessly from `94,500 -> 114,000` (`5,898.24M` tok = `PR-113 @ 180,000`)!

set -euo pipefail

cd /home/th/src/polyglot

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0

FORK_ORIGIN="/run/media/th/Library/scratch/polyglot/checkpoints_llm/llm_235m_d16_k2_equimuon_chefs_torch_gold_180k/step_092000.pt"
CTRL_DIR="checkpoints_llm/llm_235m_d16_k2_chefs_torch_sb128k_fork92k_ctrl_94k5"
NOTCH_DIR="checkpoints_llm/llm_235m_d16_k2_chefs_torch_sb128k_fork92k_notch45_94k5"

check_nvme_headroom() {
  local free_gb
  free_gb=$(df -BG --output=avail . | tail -n 1 | tr -dc '0-9')
  echo "[NVMe Circuit Breaker] Local / free headroom: ${free_gb} GB (floor: 35 GB)"
  if [ "${free_gb}" -lt 35 ]; then
    echo "ERROR: Local NVMe free space (${free_gb} GB) dropped below 35 GB circuit-breaker floor!" >&2
    exit 1
  fi
}

archive_run_weights() {
  local run_dir="$1"
  local arch_dir="/run/media/th/Library/scratch/polyglot/${run_dir}"
  mkdir -p "${arch_dir}"
  for pt in best.pt best_core.pt latest.pt; do
    if [ -f "${run_dir}/${pt}" ] && [ ! -L "${run_dir}/${pt}" ]; then
      ionice -c 3 mv -f "${run_dir}/${pt}" "${arch_dir}/${pt}"
      ln -s "${arch_dir}/${pt}" "${run_dir}/${pt}"
    fi
  done
}

check_nvme_headroom

echo "=== [PR-116a] Launching 128k Superbatch Fork Control (kappa=0.0, 92,000 -> 94,500 steps = 3,014.66M -> 3,342.34M tok) ==="
if [ ! -f "${CTRL_DIR}/latest.pt" ]; then
  uv run polyglot-llm train \
    -c configs/llm_235m_d16_k2_chefs_torch_sb128k_fork92k_ctrl_94k5.yaml \
    --resume "${FORK_ORIGIN}" \
    --device 5090
else
  uv run polyglot-llm train \
    -c configs/llm_235m_d16_k2_chefs_torch_sb128k_fork92k_ctrl_94k5.yaml \
    --resume "${CTRL_DIR}/latest.pt" \
    --device 5090
fi

echo "Staging PR-116a .pt weights to Library (with local symlinks) to preserve >40 GB NVMe headroom during PR-116b..."
archive_run_weights "${CTRL_DIR}"
check_nvme_headroom

echo "=== [PR-116b] Launching 128k Superbatch Apochromatic Polar Notch Fork (kappa=0.45, p=2, 92,000 -> 94,500 steps) ==="
if [ ! -f "${NOTCH_DIR}/latest.pt" ]; then
  uv run polyglot-llm train \
    -c configs/llm_235m_d16_k2_chefs_torch_sb128k_fork92k_notch45_94k5.yaml \
    --resume "${FORK_ORIGIN}" \
    --device 5090
else
  uv run polyglot-llm train \
    -c configs/llm_235m_d16_k2_chefs_torch_sb128k_fork92k_notch45_94k5.yaml \
    --resume "${NOTCH_DIR}/latest.pt" \
    --device 5090
fi

echo "=== [PR-116 Stage-1 Gate] Scoring PR-116a vs PR-116b vs PR-113 @ 3,342.34M tokens ==="
read -r ACTION NEXT_CFG NEXT_RESUME ARCHIVE_A ARCHIVE_B < <(
  CUDA_VISIBLE_DEVICES="" uv run python - <<'PY'
import json
from pathlib import Path

base_dir = Path("checkpoints_llm/llm_235m_d16_k2_equimuon_chefs_torch_gold_180k")
base_rows = [
    json.loads(ln)
    for ln in (base_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    if ln.strip()
]
base_ev102k = [r for r in base_rows if r.get("type") == "eval" and int(r.get("step", -1)) == 102000]
if not base_ev102k:
    raise RuntimeError("Missing step=102000 eval in PR-113 metrics.jsonl")
b102 = base_ev102k[-1]
base_core_steps = {94000, 96000, 98000, 100000, 102000}
base_cores_by_step = {}
for r in base_rows:
    if r.get("type") == "eval" and int(r.get("step", -1)) in base_core_steps and r.get("core_v2_metric") is not None:
        base_cores_by_step[int(r["step"])] = float(r["core_v2_metric"])
base_mean_core_v2 = sum(base_cores_by_step.values()) / max(1, len(base_cores_by_step))
base_bpb_102k = float(b102["val_bpb"])
non_reg_ceiling = base_bpb_102k + 0.00100

arms = [
    (
        "PR-116a",
        0.0,
        Path("checkpoints_llm/llm_235m_d16_k2_chefs_torch_sb128k_fork92k_ctrl_94k5"),
        "configs/llm_235m_d16_k2_chefs_torch_sb128k_fork92k_ctrl_114k.yaml",
    ),
    (
        "PR-116b",
        0.45,
        Path("checkpoints_llm/llm_235m_d16_k2_chefs_torch_sb128k_fork92k_notch45_94k5"),
        "configs/llm_235m_d16_k2_chefs_torch_sb128k_fork92k_notch45_114k.yaml",
    ),
]

fork_core_steps = {92500, 93000, 93500, 94000, 94500}
rec_map = {}
for arm_id, kappa, run_dir, cont_cfg in arms:
    rows = [
        json.loads(ln)
        for ln in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    ev_end = [r for r in rows if r.get("type") == "eval" and int(r.get("step", -1)) == 94500]
    if not ev_end:
        raise RuntimeError(f"Missing step=94500 eval in {run_dir}/metrics.jsonl")
    ev = ev_end[-1]
    c_by_step = {}
    cnc_by_step = {}
    for r in rows:
        st = int(r.get("step", -1))
        if r.get("type") == "eval" and st in fork_core_steps and r.get("core_v2_metric") is not None:
            c_by_step[st] = float(r["core_v2_metric"])
            cnc_by_step[st] = float(r.get("core_nc_metric", r.get("core_metric")) or 0.0)
    mean_c2 = sum(c_by_step.values()) / max(1, len(c_by_step))
    mean_cnc = sum(cnc_by_step.values()) / max(1, len(cnc_by_step))
    val_bpb = float(ev["val_bpb"])
    rec_map[arm_id] = {
        "arm": arm_id,
        "kappa": kappa,
        "run_dir": str(run_dir),
        "cont_cfg": cont_cfg,
        "resume_ckpt": str(run_dir / "latest.pt"),
        "val_bpb_94500": val_bpb,
        "val_loss_94500": float(ev["val_loss"]),
        "core_v2_94500": float(ev.get("core_v2_metric") or -9.0),
        "core_nc_94500": float(ev.get("core_nc_metric", ev.get("core_metric")) or -9.0),
        "mean_core_v2_5eval": round(mean_c2, 6),
        "mean_core_nc_5eval": round(mean_cnc, 6),
        "eligible_vs_pr113": bool(val_bpb <= non_reg_ceiling),
    }

ra, rb = rec_map["PR-116a"], rec_map["PR-116b"]
eligible = [r for r in (ra, rb) if r["eligible_vs_pr113"]]

if not eligible:
    decision = "fallback_pr113_32k"
    next_cfg = "configs/llm_235m_d16_k2_equimuon_chefs_torch_gold_180k.yaml"
    next_resume = str(base_dir / "latest.pt")
    arch_a, arch_b = ra["run_dir"], rb["run_dir"]
    winner_id = "PR-113_fallback"
else:
    if len(eligible) == 2:
        if (
            rb["mean_core_v2_5eval"] > ra["mean_core_v2_5eval"]
            and rb["val_bpb_94500"] <= ra["val_bpb_94500"] + 0.00050
        ):
            win, lose = rb, ra
        else:
            ordered = sorted([ra, rb], key=lambda r: (r["val_bpb_94500"], -r["mean_core_v2_5eval"]))
            win, lose = ordered[0], ordered[1]
    else:
        win = eligible[0]
        lose = rb if win["arm"] == "PR-116a" else ra
    decision = f"promote_{win['arm']}_to_114k"
    next_cfg = win["cont_cfg"]
    next_resume = win["resume_ckpt"]
    arch_a, arch_b = lose["run_dir"], "NONE"
    winner_id = win["arm"]

summary = {
    "decision": decision,
    "winner": winner_id,
    "pr113_ref_102k": {
        "val_bpb_102000": base_bpb_102k,
        "val_loss_102000": float(b102["val_loss"]),
        "core_v2_102000": float(b102.get("core_v2_metric") or -9.0),
        "core_nc_102000": float(b102.get("core_nc_metric", b102.get("core_metric")) or -9.0),
        "mean_core_v2_94k_102k": round(base_mean_core_v2, 6),
        "non_regression_bpb_ceiling": round(non_reg_ceiling, 6),
    },
    "PR-116a": ra,
    "PR-116b": rb,
}
out_p = Path("reports/pr116_stage1_selection.json")
out_p.parent.mkdir(parents=True, exist_ok=True)
out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(f"{decision} {next_cfg} {next_resume} {arch_a} {arch_b}")
PY
)

echo "Stage-1 Gate Decision: ${ACTION} -> config=${NEXT_CFG} resume=${NEXT_RESUME}"
if [ "${ARCHIVE_A}" != "NONE" ]; then
  echo "Archiving non-promoted weights from ${ARCHIVE_A} to Library..."
  archive_run_weights "${ARCHIVE_A}"
fi
if [ "${ARCHIVE_B}" != "NONE" ]; then
  echo "Archiving non-promoted weights from ${ARCHIVE_B} to Library..."
  archive_run_weights "${ARCHIVE_B}"
fi

check_nvme_headroom
CUDA_VISIBLE_DEVICES="" uv run polyglot-llm report || true

echo "=== [PR-116c / Stage 2] Launching Promoted Continuation (${ACTION}) on RTX 5090 ==="
uv run polyglot-llm train \
  -c "${NEXT_CFG}" \
  --resume "${NEXT_RESUME}" \
  --device 5090

echo "=== [PR-116 Complete] Refreshing reports/llm_comparison.{html,md} ==="
CUDA_VISIBLE_DEVICES="" uv run polyglot-llm report
