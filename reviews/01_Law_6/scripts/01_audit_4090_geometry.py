"""01_audit_4090_geometry.py — SVD/Frobenius/AdamW geometry & sub-surface 'hen' logit audit.

Safely defaults to `--device 4090` (resolved via `polyglot.hardware.resolve_device` to the
RTX 4090, `cuda:0` in PyTorch FASTEST_FIRST order) so active training on the RTX 5090 (`cuda:1`)
is never disturbed.

Usage (read-only):
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python reviews/01_Law_6/scripts/01_audit_4090_geometry.py
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from polyglot.checkpoint import load_checkpoint
from polyglot.config import InferenceConfig
from polyglot.hardware import resolve_device
from polyglot.inference import Translator

DEFAULT_RUNS = [
    "s0_d2z_anchor",
    "s1_isoradius_wd",
    "s2_quad_lr",
    "s3_stiff_hoop",
    "s4_hot_ram_iso",
    "s5_fast_adamw",
    "s6_slow_adamw",
    "augmented_d2z_60m",
    "augmented_wsd50_60m",
    "flagship_synth_120k",
    "flagship_tempered_120k",
    "flagship_hybrid_120k",
    "flagship_hybrid_200k",
]


def audit_run(run_name: str, dev: torch.device, checkpoints_root: Path) -> None:
    run_dir = checkpoints_root / run_name
    ckpt = run_dir / "best.pt"
    if not ckpt.exists():
        print(f"[SKIP] {ckpt} not found")
        return

    model, tok, _cfg, meta = load_checkpoint(ckpt, device=dev, include_optimizer=False)
    sd = {k: v.float() for k, v in model.state_dict().items()}

    gns: list[float] = []
    hen_steps: list[int] = []
    eval_count = 0
    metrics_path = run_dir / "metrics.jsonl"
    if metrics_path.exists():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("type") == "train" and int(row["step"]) > 100:
                gns.append(float(row.get("grad_norm", 0.0)))
            elif row.get("type") == "eval":
                eval_count += 1
                s_en_da = row.get("sample_en_da", {})
                hyp_str = str(s_en_da.get("hyp", "")).lower() if isinstance(s_en_da, dict) else ""
                if re.search(r"\bhen\b", hyp_str):
                    hen_steps.append(int(row["step"]))
    mean_gn = sum(gns) / max(1, len(gns))

    qk, vo, ffn_in, ffn_dn = [], [], [], []
    spec_all, srank_all = [], []
    attn_g, ffn_g = [], []
    for name, w in sd.items():
        if w.ndim == 2 and "embedding" not in name and "lm_head" not in name:
            frob = float(w.norm().item())
            sv = torch.linalg.svdvals(w)
            smax = float(sv[0].item())
            spec_all.append(smax)
            srank_all.append((frob * frob) / max(1e-12, smax * smax))
            if any(x in name for x in ("q_proj", "k_proj")):
                qk.append(frob)
            elif any(x in name for x in ("v_proj", "o_proj")):
                vo.append(frob)
            elif any(x in name for x in ("w_gate", "w_up", "w_in")):
                ffn_in.append(frob)
            elif any(x in name for x in ("w_down", "w_out")):
                ffn_dn.append(frob)
        elif w.ndim == 1 and "norm" in name:
            if name.startswith("decoder_norm"):
                continue
            if "ffn_norm" in name:
                ffn_g.append(float(w.mean().item()))
            else:
                attn_g.append(float(w.mean().item()))

    emb = sd["shared_embedding.weight"]
    emb_frob = float(emb.norm().item())
    row_norms = emb.norm(dim=-1)
    freq_l2 = float(row_norms[6:1006].mean().item())
    rare_l2 = float(row_norms[14000:16384].mean().item())
    mean_row = float(row_norms.mean().item())
    dec_g = sd["decoder_norm.weight"]
    dec_mean = float(dec_g.mean().item())
    dec_std = float(dec_g.std().item())
    beta_out = mean_row * dec_mean

    # Sub-surface teacher-forced probability & sequence log-likelihood probe on Car #2
    src_text = "- One of us have to get to the car..."
    src_ids = torch.tensor([tok.encode_source(src_text, "da")], device=dev)
    prefix_ids = [tok.bos_id, *tok.encode("- En af os skal", max_tokens=64)]
    tgt_in = torch.tensor([prefix_ids], device=dev)
    with torch.no_grad():
        out = model(src_ids, tgt_in)
        probs = F.softmax(out.logits[0, -1].float(), dim=-1)
    id_hen = tok.encode(" hen")[0]
    id_til = tok.encode(" til")[0]
    p_hen = 100.0 * float(probs[id_hen].item())
    p_til = 100.0 * float(probs[id_til].item())

    def seq_logp(cand_text: str) -> float:
        c_ids = [*tok.encode(cand_text, max_tokens=64), tok.eos_id]
        tin = torch.tensor([[tok.bos_id, *c_ids[:-1]]], device=dev)
        with torch.no_grad():
            o_c = model(src_ids, tin)
            lp = F.log_softmax(o_c.logits[0].float(), dim=-1)
            return sum(float(lp[i, tok_id].item()) for i, tok_id in enumerate(c_ids))

    lp_skal_til = seq_logp("- En af os skal til bilen...")
    lp_skal_hen = seq_logp("- En af os skal hen til bilen...")
    lp_maa_til = seq_logp("- En af os må til bilen...")
    lp_maa_hen = seq_logp("- En af os må hen til bilen...")

    precision = "bf16" if dev.type == "cuda" else "fp32"
    tr = Translator(model, tok, device=dev, precision=precision)
    b4_06 = tr.translate_batch(
        [src_text],
        target_lang="da",
        cfg=InferenceConfig(max_new_tokens=64, num_beams=4, length_penalty=0.6),
    ).translations[0]
    b4_10 = tr.translate_batch(
        [src_text],
        target_lang="da",
        cfg=InferenceConfig(max_new_tokens=64, num_beams=4, length_penalty=1.0),
    ).translations[0]

    last15_start = max(1, eval_count * 1000 - 14000)
    hen_last15 = sum(1 for s in hen_steps if s >= last15_start)

    print(f"=== {run_name} (best.pt @ s={int(meta['step']):,d}) ===")
    print(
        f"  Muon Frob (QK/VO/FFNin/FFNdn): "
        f"{sum(qk)/len(qk):.1f} / {sum(vo)/len(vo):.1f} / "
        f"{sum(ffn_in)/len(ffn_in):.1f} / {sum(ffn_dn)/len(ffn_dn):.1f}"
    )
    print(
        f"  Spectral={sum(spec_all)/len(spec_all):.2f} | "
        f"StableRank={sum(srank_all)/len(srank_all):.1f} | MeanGNorm={mean_gn:.2f}"
    )
    print(
        f"  EmbFrob={emb_frob:.1f} (freq={freq_l2:.3f} / rare={rare_l2:.3f}) | "
        f"HiddenRMS={sum(attn_g)/len(attn_g):.3f} / {sum(ffn_g)/len(ffn_g):.3f} | "
        f"dec_norm={dec_mean:.3f}+/-{dec_std:.2f} | beta_out={beta_out:.2f}"
    )
    print(
        f"  hen greedy: {len(hen_steps)}/{eval_count} "
        f"(first={hen_steps[0] if hen_steps else None}, last15={hen_last15}/15) | "
        f"P(hen|skal)={p_hen:.1f}% vs P(til|skal)={p_til:.1f}%"
    )
    print(
        f"  logP skal_til={lp_skal_til:.3f} vs skal_hen={lp_skal_hen:.3f} | "
        f"maa_til={lp_maa_til:.3f} vs maa_hen={lp_maa_hen:.3f}"
    )
    print(f"  B4(a=0.6)={b4_06!r} | B4(a=1.0)={b4_10!r}")

    del tr, model, sd
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="4090", help="Target device (default: 4090; NEVER 5090 while training)")
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    args = parser.parse_args()

    if str(args.device).strip().lower() in ("5090", "cuda:1", "auto"):
        raise ValueError("Refusing to run audit on RTX 5090 (`cuda:1`) while training is active; pass `--device 4090` or `cpu`.")

    dev = resolve_device(args.device)
    print(f"Resolved device `{args.device}` -> `{dev}`" + (f" ({torch.cuda.get_device_name(dev)})" if dev.type == "cuda" else ""))
    for r in args.runs:
        audit_run(r, dev=dev, checkpoints_root=args.checkpoints_dir)


if __name__ == "__main__":
    main()
