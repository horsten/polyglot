#!/usr/bin/env bash
# PR-111a & PR-111b Reproducible RTX 4090 Multi-Seed Replication Driver (n=3, seeds 42, 43, 44)
# Tests `(1 - c)` Trace-Normalized Convex Subspace-Torch (`beta=0.997, alpha=0.65`) on `47.21M d8 K=3`
# paired 1:1 against EquiMuon controls `PR-96b` (`seed=42`), `PR-99c` (`seed=43`), and `PR-99e` (`seed=44`),
# followed by unified 2.10M-token VAL + 48-matrix SVD + same-GPU 5,500-item (250/task) CORE audit across all 6 checkpoints.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export PYTHONDONTWRITEBYTECODE=1

OUT_DIR="${1:-${REPO_ROOT}/reports/pr111_torch_multiseed}"
mkdir -p "$OUT_DIR"
LOG="${OUT_DIR}/pr111_4090.log"

echo "=== [$(date -Is)] Launching PR-111a (seed=43) & PR-111b (seed=44) on PCI_BUS_ID=1 (RTX 4090) ===" | tee -a "$LOG"
df -h . /run/media/th/Library | tee -a "$LOG"

for CFG in \
  "configs/llm_47m_k3_equimuon_subspace_torch_tracenorm_carnot_s43_6k.yaml" \
  "configs/llm_47m_k3_equimuon_subspace_torch_tracenorm_carnot_s44_6k.yaml"; do
  RUN_NAME="$(basename "$CFG" .yaml)"
  CKPT_DIR="checkpoints_llm/${RUN_NAME}"
  ARCH_DIR="/run/media/th/Library/scratch/polyglot/checkpoints_llm/${RUN_NAME}"

  if [ ! -e "${CKPT_DIR}/best.pt" ]; then
    echo "--- [$(date -Is)] Training ${RUN_NAME} ---" | tee -a "$LOG"
    uv run polyglot-llm train --config "$CFG" --device cuda:0 2>&1 | tee -a "$LOG"
  else
    echo "--- [$(date -Is)] Skipping already-completed ${RUN_NAME} (${CKPT_DIR}/best.pt exists) ---" | tee -a "$LOG"
  fi

  mkdir -p "$ARCH_DIR"
  for PT in best.pt latest.pt best_core.pt; do
    if [ -f "${CKPT_DIR}/${PT}" ] && [ ! -L "${CKPT_DIR}/${PT}" ]; then
      ionice -c 3 cp -f "${CKPT_DIR}/${PT}" "${ARCH_DIR}/${PT}"
      rm -f "${CKPT_DIR}/${PT}"
      ln -s "${ARCH_DIR}/${PT}" "${CKPT_DIR}/${PT}"
    fi
  done
done

echo "--- [$(date -Is)] Running Unified Same-GPU 2.10M VAL + 48-Matrix SVD + 5,500-Item (250/task) CORE Audit Across All 6 Checkpoints ---" | tee -a "$LOG"
.venv/bin/python - "$OUT_DIR" << 'EOF' | tee -a "$LOG"
import json, math, sys, torch
from pathlib import Path
from polyglot.llm.checkpoint import load_llm_checkpoint
from polyglot.llm.data import build_fixed_eval_batches, discover_climbmix_shards
from polyglot.llm.eval import evaluate_core_benchmark, evaluate_nll_and_bpb
from polyglot.llm.trainer import resolve_llm_tokenizer

out_dir = Path(sys.argv[1])
dev = torch.device("cuda:0")

pairs = [
    (42, "checkpoints_llm/llm_47m_k3_global_cap_equimuon_6k/best.pt", "checkpoints_llm/llm_47m_k3_equimuon_subspace_torch_tracenorm_carnot_6k/best.pt"),
    (43, "checkpoints_llm/llm_47m_k3_global_cap_equimuon_s43_6k/best.pt", "checkpoints_llm/llm_47m_k3_equimuon_subspace_torch_tracenorm_carnot_s43_6k/best.pt"),
    (44, "checkpoints_llm/llm_47m_k3_global_cap_equimuon_s44_6k/best.pt", "checkpoints_llm/llm_47m_k3_equimuon_subspace_torch_tracenorm_carnot_s44_6k/best.pt"),
]

_, cfg0, meta0 = load_llm_checkpoint(Path(pairs[0][1]), device="cpu", include_optimizer=False)
tok0 = resolve_llm_tokenizer(cfg0, meta0)
_, val_shard = discover_climbmix_shards(cfg0.data.data_dir, cfg0.data.extra_data_dirs)
num_seqs = 2_097_152 // int(cfg0.data.seq_len)
val_2m = build_fixed_eval_batches(
    [val_shard],
    tok0,
    num_sequences=num_seqs,
    seq_len=int(cfg0.data.seq_len),
    batch_size=16,
    seed=0,
)
token_bytes = tok0.compute_token_bytes(dev)

def audit_ckpt(p_str: str) -> dict:
    p = Path(p_str)
    m, cfg, meta = load_llm_checkpoint(p, device=dev, include_optimizer=False)
    tok = resolve_llm_tokenizer(cfg, meta)
    m.eval()
    bpb_res = evaluate_nll_and_bpb(
        m,
        val_2m,
        token_bytes,
        device=dev,
        precision="bf16",
        fit_temperature=True,
    )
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

    sd = {k: v.detach().cpu() for k, v in m.state_dict().items()}
    tot_sq, inj_sq, win_sq = 0.0, 0.0, 0.0
    sranks = []
    for k, v in sd.items():
        if v.ndim == 2 and "embedding" not in k and "lm_head" not in k:
            w = v.float()
            sq = float(w.double().square().sum())
            tot_sq += sq
            if k.endswith(("o_proj.weight", "w_out.weight", "w_down.weight")):
                inj_sq += sq
            if k.endswith(("w_in.weight", "w_gate.weight", "w_up.weight")):
                win_sq += sq
            s = torch.linalg.svdvals(w)
            sranks.append(float(s.square().sum() / s[0].square()))
    del m
    torch.cuda.empty_cache()
    return {
        "step": meta["step"],
        "val_bpb_2m": float(bpb_res.bpb),
        "val_nll_2m": float(bpb_res.nll),
        "t_star": float(bpb_res.t_star) if bpb_res.t_star is not None else 1.0,
        "core_22": c22,
        "clean_20": c20,
        "boolq": float(tasks["boolq"]),
        "csqa": float(tasks["commonsense_qa"]),
        "inj_sq_pct": 100.0 * inj_sq / tot_sq,
        "w_in_sq_pct": 100.0 * win_sq / tot_sq,
        "srank_48": sum(sranks) / len(sranks),
    }

def paired_t_df2(diffs):
    n = len(diffs)
    mean = sum(diffs) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1))
    se = sd / math.sqrt(n)
    t = mean / max(1e-12, se)
    # Exact analytical Student-t CDF for df=2: 2 * tail = 1 - |t| / sqrt(2 + t^2)
    p = 1.0 - abs(t) / math.sqrt(2.0 + t * t)
    return mean, se, t, p

summary = {"seeds": {}}
for seed, ctrl_p, trt_p in pairs:
    rc = audit_ckpt(ctrl_p)
    rt = audit_ckpt(trt_p)
    dnll = (rt["val_nll_2m"] - rc["val_nll_2m"]) * 1000.0
    dc22 = rt["core_22"] - rc["core_22"]
    dc20 = rt["clean_20"] - rc["clean_20"]
    summary["seeds"][str(seed)] = {"equimuon": rc, "torch": rt, "dnll_2m_mnat": dnll, "dcore_22": dc22, "dclean_20": dc20}
    print(
        f"[seed={seed}] Equi_2.1M={rc['val_bpb_2m']:.5f} ({rc['val_nll_2m']:.5f}) -> Torch_2.1M={rt['val_bpb_2m']:.5f} ({rt['val_nll_2m']:.5f}) | "
        f"dNLL_2.1M={dnll:+.2f} mnat | CORE22: {rc['core_22']:.4f}->{rt['core_22']:.4f} ({dc22:+.4f}) | "
        f"Clean20: {rc['clean_20']:.4f}->{rt['clean_20']:.4f} ({dc20:+.4f}) | inj={rt['inj_sq_pct']:.2f}% w_in={rt['w_in_sq_pct']:.2f}% SRank={rt['srank_48']:.2f}",
        flush=True,
    )

for key in ("dnll_2m_mnat", "dcore_22", "dclean_20"):
    diffs = [summary["seeds"][str(s)][key] for s, _, _ in pairs]
    m, se, t, p = paired_t_df2(diffs)
    summary[f"stats_{key}"] = {"diffs": diffs, "mean": m, "se": se, "t2": t, "p_two_sided": p}
    print(f"[n=3 {key:14s}] diffs={[round(x, 5) for x in diffs]} | mean={m:+.5f} ± {se:.5f} | t_2={t:+.3f} | 2-sided p={p:.5f}", flush=True)

(out_dir / "pr111_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
EOF

CUDA_VISIBLE_DEVICES="" uv run polyglot-llm report >/dev/null 2>&1 || true
echo "=== [$(date -Is)] Completed PR-111a & PR-111b on RTX 4090 ===" | tee -a "$LOG"
