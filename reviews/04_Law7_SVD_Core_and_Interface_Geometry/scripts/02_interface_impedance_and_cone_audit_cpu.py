"""02_interface_impedance_and_cone_audit_cpu.py — Law 3 Interface Impedance & Tied-Embedding Cone Leak Audit.

100% CPU-only diagnostic script (`device="cpu"`) auditing:
  1. Law 3 Cross-Optimizer Back-Pressure & Output Inverse-Temperature Authority:
     - Compares `s6_slow_adamw` (`adamw_lr=2.4e-4`), `s0_d2z_anchor` (`6.0e-4`), `s5_fast_adamw` (`1.5e-3`),
       `flagship_tempered_200k`, `flagship_hybrid_200k`, `flagship_neocortex_350k`, and `evergreen_carnot_v3`.
     - Measures Muon 108-matrix Frobenius norms, Spectral Norm, Stable Rank (`||W||_F^2 / sigma_1^2`),
       Shannon Effective Rank, and run mean `grad_norm` (`metrics.jsonl`), alongside AdamW tied-embedding
       Frobenius norm, frequent/rare BPE row L2 norms, `decoder_norm.weight`, raw composite logit scale
       `beta_out = mean(||e_v||_2) * mean(gamma_dec)`, and centered semantic logit scale
       `beta_semantic = mean(||delta e_v||_2) * mean(gamma_dec)`.
  2. Tied-Embedding Common-Mode Readout Cone (`e_bar`) & Input `RMSNorm` Leak Into `E0 / D0`:
     - Quantifies common-mode cone energy `(V-1)||e_bar||^2 / ||E||_F^2`, `sigma_1(E)^2 / ||E||_F^2`,
       exact off-diagonal pairwise token cosine similarity BEFORE and AFTER `E0 / D0` Pre-Norm `RMSNorm`,
       and channel-wise correlation between `gamma_0^2` and `e_bar^2`.
     - Tests whether `E0` and `D0` projections (`W_Q, W_K, W_V, w_gate, w_up`) amplify, pass isotropically
       (`rho_cone = 1.0`), or project out / annihilate (`rho_cone << 1.0`) the post-`RMSNorm` cone direction
       `c_hat_0` in their right-singular nullspace!
  3. Real-Sentence Forward-Pass Attention Logit Std & Normalized Entropy (`E0..E5` and `D0..D5` with RoPE):
     - Runs 32 real validation sentence pairs on CPU to test whether `E0 / D0`'s `4-5x` nominal
       `QK_temp = gamma^2 ||W_Q||_F ||W_K||_F / d` translates into hot pre-softmax `QK` logits and
       sharp/saturated post-softmax attention entropies on real tokens, or whether right-singular cone
       rejection + RoPE relative-position rotation reshapes Layer-0 attention!

Usage (strictly CPU-only, zero GPU allocation, zero repo side effects):
    CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
        reviews/04_Law7_SVD_Core_and_Interface_Geometry/scripts/02_interface_impedance_and_cone_audit_cpu.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from polyglot.checkpoint import load_checkpoint
from polyglot.model.positional import apply_rotary_pos_emb

DEFAULT_RUNS = [
    "s6_slow_adamw",
    "s0_d2z_anchor",
    "s5_fast_adamw",
    "flagship_tempered_200k",
    "flagship_hybrid_200k",
    "flagship_neocortex_350k",
    "evergreen_carnot_v3",
]

DEEP_CONE_RUNS = [
    "s6_slow_adamw",
    "s5_fast_adamw",
    "flagship_tempered_200k",
    "flagship_hybrid_200k",
    "flagship_neocortex_350k",
    "evergreen_carnot_v3",
]


def shannon_and_stable_rank(sv: torch.Tensor) -> tuple[float, int, float]:
    p = sv.double().square()
    tot = float(p.sum().item())
    if tot <= 1e-15:
        return 0.0, 0, 0.0
    p_norm = p / tot
    ent = -float((p_norm * (p_norm + 1e-30).log()).sum().item())
    r_eff = math.exp(ent)
    csum = torch.cumsum(p_norm, dim=0)
    r_95 = int(torch.searchsorted(csum, 0.95).item()) + 1
    srank = tot / max(1e-15, float(sv[0].double().square().item()))
    return r_eff, r_95, srank


def exact_offdiag_mean_cosine(rows: torch.Tensor) -> float:
    """Exact mean pairwise cosine over all `N * (N - 1)` off-diagonal pairs in O(N * d) time."""
    unit = F.normalize(rows.float(), p=2, dim=-1)
    n = unit.size(0)
    if n <= 1:
        return 1.0
    sum_vec_sq = float(unit.double().sum(dim=0).square().sum().item())
    return (sum_vec_sq - float(n)) / (float(n) * float(n - 1))


def cone_gain_ratio(w: torch.Tensor, u_hat: torch.Tensor) -> float:
    """Return `||W u_hat||_2 / (||W||_F / sqrt(d_in))` (`1.000` = isotropic random baseline)."""
    d_in = w.size(1)
    iso_norm = float(w.double().norm().item()) / math.sqrt(float(d_in))
    proj_norm = float((w.float() @ u_hat.float()).double().norm().item())
    return proj_norm / max(1e-12, iso_norm)


def load_sample_val_pairs(checkpoints_root: Path, n_pairs: int = 32) -> list[tuple[str, str]]:
    val_jsonl = Path("data/augmented_da_en/v16384_len256/val_pairs.jsonl")
    pairs: list[tuple[str, str]] = []
    if val_jsonl.exists():
        with val_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if isinstance(obj, list) and len(obj) >= 2:
                    pairs.append((str(obj[0]), str(obj[1])))
                elif isinstance(obj, dict) and "da" in obj and "en" in obj:
                    pairs.append((str(obj["da"]), str(obj["en"])))
                if len(pairs) >= n_pairs:
                    break
    if not pairs:
        # Fallback synthetic bilingual sentence pairs if cache dir is absent
        pairs = [
            ("Det kan da slet ikke passe, at du aldrig har smagt rødgrød med fløde!",
             "It can't possibly be true that you've never tasted berry pudding with cream!"),
            ("Vi skal over til stationen, før det sidste tog kører i aften.",
             "We need to get over to the station before the last train leaves tonight."),
        ] * 8
    return pairs


@torch.no_grad()
def measure_real_attention_stats(
    model: torch.nn.Module,
    tok: Any,
    pairs: list[tuple[str, str]],
) -> dict[str, tuple[float, float]]:
    """Run teacher-forced CPU forward pass on `pairs` and measure realized pre-softmax QK std & normalized entropy."""
    model.eval()
    src_seqs: list[list[int]] = []
    tgt_seqs: list[list[int]] = []
    for da_txt, en_txt in pairs:
        src_seqs.append(tok.encode_source(da_txt, "en"))
        t_ids = tok.encode(en_txt, max_tokens=128)
        tgt_seqs.append([tok.bos_id, *t_ids])
        src_seqs.append(tok.encode_source(en_txt, "da"))
        t_da = tok.encode(da_txt, max_tokens=128)
        tgt_seqs.append([tok.bos_id, *t_da])

    pad_id = tok.pad_id
    max_s = max(len(s) for s in src_seqs)
    max_t = max(len(t) for t in tgt_seqs)
    bsz = len(src_seqs)
    src_ids = torch.full((bsz, max_s), pad_id, dtype=torch.long)
    tgt_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    tgt_valid = torch.zeros((bsz, max_t), dtype=torch.bool)
    for i, (s, t) in enumerate(zip(src_seqs, tgt_seqs)):
        src_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt_ids[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        tgt_valid[i, : len(t)] = True
    src_mask = src_ids.ne(pad_id)

    stats: dict[str, tuple[float, float]] = {}
    rope = model.rope  # type: ignore[attr-defined]
    scale = 1.0 / math.sqrt(float(model.cfg.head_dim))  # type: ignore[attr-defined]

    # Step through Encoder manually to capture exact Q, K after RoPE
    x_enc = model.encoder_embedding(src_ids) * model.embed_scale  # type: ignore[attr-defined]
    for l_idx, layer in enumerate(model.encoder_layers):  # type: ignore[attr-defined]
        h_in = layer.self_attn_norm(x_enc)
        attn = layer.self_attn
        q = attn.q_proj(h_in).view(bsz, max_s, attn.n_heads, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(h_in).view(bsz, max_s, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        if rope is not None:
            cos, sin = rope(max_s, offset=0)
            q = apply_rotary_pos_emb(q, cos, sin)
            k = apply_rotary_pos_emb(k, cos, sin)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale  # (B, H, S, S)
        pair_valid = src_mask[:, None, :, None] & src_mask[:, None, None, :]
        valid_scores = scores.masked_select(pair_valid.expand_as(scores))
        logit_std = float(valid_scores.std().item())

        masked_scores = scores.masked_fill(~src_mask[:, None, None, :], -1e9)
        probs = F.softmax(masked_scores, dim=-1)
        ent = -(probs * (probs + 1e-30).log()).sum(dim=-1)  # (B, H, S)
        lengths = src_mask.sum(dim=-1).clamp_min(2).float()[:, None, None]  # (B, 1, 1)
        norm_ent = (ent / lengths.log()).masked_select(src_mask[:, None, :].expand_as(ent))
        stats[f"E{l_idx}.self"] = (logit_std, float(norm_ent.mean().item()))

        x_enc = layer(x_enc, src_mask=src_mask, rope=rope)
    enc_out = model.encoder_norm(x_enc)  # type: ignore[attr-defined]

    # Step through Decoder manually to capture causal self-attn & cross-attn QK stats
    x_dec = model.decoder_embedding(tgt_ids) * model.embed_scale  # type: ignore[attr-defined]
    causal_tril = torch.tril(torch.ones((max_t, max_t), dtype=torch.bool))
    for l_idx, layer in enumerate(model.decoder_layers):  # type: ignore[attr-defined]
        # 1. Causal self-attention
        h_s = layer.self_attn_norm(x_dec)
        sa = layer.self_attn
        qs = sa.q_proj(h_s).view(bsz, max_t, sa.n_heads, sa.head_dim).transpose(1, 2)
        ks = sa.k_proj(h_s).view(bsz, max_t, sa.n_kv_heads, sa.head_dim).transpose(1, 2)
        if rope is not None:
            cos_t, sin_t = rope(max_t, offset=0)
            qs = apply_rotary_pos_emb(qs, cos_t, sin_t)
            ks = apply_rotary_pos_emb(ks, cos_t, sin_t)
        sc_s = torch.matmul(qs.float(), ks.float().transpose(-2, -1)) * scale
        valid_s_mat = tgt_valid[:, None, :, None] & tgt_valid[:, None, None, :] & causal_tril[None, None, :, :]
        s_logit_std = float(sc_s.masked_select(valid_s_mat.expand_as(sc_s)).std().item())

        # Normalized entropy only over query positions `t >= 1` (since `t = 0` has only 1 key!)
        q_ge1 = tgt_valid.clone()
        q_ge1[:, 0] = False
        masked_s = sc_s.masked_fill(~causal_tril[None, None, :, :], -1e9)
        p_s = F.softmax(masked_s, dim=-1)
        ent_s = -(p_s * (p_s + 1e-30).log()).sum(dim=-1)  # (B, H, T)
        t_counts = torch.arange(1, max_t + 1, dtype=torch.float32).clamp_min(2)[None, None, :]
        nent_s = (ent_s / t_counts.log()).masked_select(q_ge1[:, None, :].expand_as(ent_s))
        stats[f"D{l_idx}.self"] = (s_logit_std, float(nent_s.mean().item()))

        # Advance x_dec through self-attn to get exact input to cross-attn
        self_out, _ = sa(h_s, rope=rope, use_cache=False)
        x_mid = x_dec + self_out

        # 2. Cross-attention
        h_c = layer.cross_attn_norm(x_mid)
        ca = layer.cross_attn
        qc = ca.q_proj(h_c).view(bsz, max_t, ca.n_heads, ca.head_dim).transpose(1, 2)
        kc = ca.k_proj(enc_out).view(bsz, max_s, ca.n_kv_heads, ca.head_dim).transpose(1, 2)
        sc_c = torch.matmul(qc.float(), kc.float().transpose(-2, -1)) * scale
        valid_c_mat = tgt_valid[:, None, :, None] & src_mask[:, None, None, :]
        c_logit_std = float(sc_c.masked_select(valid_c_mat.expand_as(sc_c)).std().item())

        masked_c = sc_c.masked_fill(~src_mask[:, None, None, :], -1e9)
        p_c = F.softmax(masked_c, dim=-1)
        ent_c = -(p_c * (p_c + 1e-30).log()).sum(dim=-1)
        src_lens = src_mask.sum(dim=-1).clamp_min(2).float()[:, None, None]
        nent_c = (ent_c / src_lens.log()).masked_select(tgt_valid[:, None, :].expand_as(ent_c))
        stats[f"D{l_idx}.cross"] = (c_logit_std, float(nent_c.mean().item()))

        x_dec, _, _ = layer(x_dec, encoder_out=enc_out, src_mask=src_mask, rope=rope, use_cache=False)

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    root = args.checkpoints_dir
    val_pairs = load_sample_val_pairs(root, n_pairs=32)

    print("=============================================================================================")
    print("  PACKAGE 04 — SCRIPT 02: INTERFACE IMPEDANCE (LAW 3) & TIED-EMBEDDING CONE LEAK AUDIT")
    print("  Execution Mode: 100% CPU-Only (Exact SVD + Vocabulary Cone Geometry + 32-Pair RoPE Probe)")
    print("=============================================================================================")

    run_records: list[dict[str, Any]] = []
    deep_models: dict[str, tuple[Any, Any, dict[str, torch.Tensor], dict[str, Any]]] = {}

    for rname in args.runs:
        ckpt = root / rname / "best.pt"
        if not ckpt.exists():
            print(f"[SKIP] {ckpt} not found")
            continue

        model, tok, cfg, meta = load_checkpoint(ckpt, device="cpu", include_optimizer=False)
        sd = {k: v.detach().float() for k, v in model.state_dict().items()}

        # Parse run mean grad_norm from metrics.jsonl
        gns: list[float] = []
        mpath = root / rname / "metrics.jsonl"
        if mpath.exists():
            for ln in mpath.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                if row.get("type") == "train" and int(row.get("step", 0)) > 100 and "grad_norm" in row:
                    gns.append(float(row["grad_norm"]))
        mean_gn = sum(gns) / max(1, len(gns))

        muon_sq = 0.0
        qk_l, vo_l, fi_l, fd_l = [], [], [], []
        spec_l, srank_l, reff_l = [], [], []
        attn_g_l, ffn_g_l = [], []

        for name, w in sd.items():
            if w.ndim == 2 and "embedding" not in name and "lm_head" not in name:
                frob = float(w.double().norm().item())
                muon_sq += frob * frob
                sv = torch.linalg.svdvals(w)
                reff, _r95, srank = shannon_and_stable_rank(sv)
                spec_l.append(float(sv[0].item()))
                srank_l.append(srank)
                reff_l.append(reff)
                if any(x in name for x in ("q_proj", "k_proj")):
                    qk_l.append(frob)
                elif any(x in name for x in ("v_proj", "o_proj")):
                    vo_l.append(frob)
                elif any(x in name for x in ("w_gate", "w_up", "w_in")):
                    fi_l.append(frob)
                elif any(x in name for x in ("w_down", "w_out")):
                    fd_l.append(frob)
            elif w.ndim == 1 and "norm" in name and not name.startswith("decoder_norm"):
                if "ffn_norm" in name:
                    ffn_g_l.append(float(w.mean().item()))
                else:
                    attn_g_l.append(float(w.mean().item()))

        emb_all = sd["shared_embedding.weight"]
        emb = emb_all[1:]  # exclude pad_id = 0
        n_tok = emb.size(0)
        emb_frob = float(emb.double().norm().item())
        sv_e = torch.linalg.svdvals(emb)
        sig1_e = float(sv_e[0].item())
        sig1_pct = 100.0 * (sig1_e * sig1_e) / max(1e-12, emb_frob * emb_frob)

        row_norms = emb.norm(dim=-1)
        freq_l2 = float(emb_all[6:1006].norm(dim=-1).mean().item())
        rare_l2 = float(emb_all[14000:16384].norm(dim=-1).mean().item())
        mean_ev = float(row_norms.mean().item())

        e_bar = emb.mean(dim=0, keepdim=True)
        ebar_norm = float(e_bar.norm().item())
        cone_mean_pct = 100.0 * (float(n_tok) * ebar_norm * ebar_norm) / max(1e-12, emb_frob * emb_frob)
        pair_cos_raw = exact_offdiag_mean_cosine(emb)

        de = emb - e_bar
        de_frob = float(de.double().norm().item())
        mean_dev = float(de.norm(dim=-1).mean().item())
        sv_de = torch.linalg.svdvals(de)
        de_reff, de_r95, _ = shannon_and_stable_rank(sv_de)

        dec_g = sd["decoder_norm.weight"]
        dec_mean = float(dec_g.mean().item())
        dec_std = float(dec_g.std().item())
        beta_out = mean_ev * dec_mean
        beta_sem = mean_dev * dec_mean

        rec = {
            "run": rname,
            "step": int(meta["step"]),
            "val_loss": float(meta["best_val_loss"]),
            "adamw_lr": float(cfg.optim.adamw_lr),
            "muon_frob": math.sqrt(muon_sq),
            "qk": sum(qk_l) / len(qk_l),
            "vo": sum(vo_l) / len(vo_l),
            "ffnin": sum(fi_l) / len(fi_l),
            "ffndn": sum(fd_l) / len(fd_l),
            "spec": sum(spec_l) / len(spec_l),
            "srank": sum(srank_l) / len(srank_l),
            "reff": sum(reff_l) / len(reff_l),
            "gnorm": mean_gn,
            "emb_frob": emb_frob,
            "freq_l2": freq_l2,
            "rare_l2": rare_l2,
            "sig1_e": sig1_e,
            "sig1_pct": sig1_pct,
            "cone_mean_pct": cone_mean_pct,
            "pair_cos_raw": pair_cos_raw,
            "de_frob": de_frob,
            "de_reff": de_reff,
            "de_r95": de_r95,
            "hid_ag": sum(attn_g_l) / len(attn_g_l),
            "hid_fg": sum(ffn_g_l) / len(ffn_g_l),
            "dec_g": dec_mean,
            "dec_std": dec_std,
            "beta_out": beta_out,
            "beta_sem": beta_sem,
        }
        run_records.append(rec)

        if rname in DEEP_CONE_RUNS:
            deep_models[rname] = (model, tok, sd, rec)
        else:
            del model, sd

    print("\n[1] LAW 3 — CROSS-OPTIMIZER IMPEDANCE, MUON STABLE-RANK BACK-PRESSURE & READOUT THERMOSTATS:")
    print(
        "  Run (Step)                    | ValNLL | AdamW_LR | ||W||_F (QK/FFNin) | Spec | SRank (rEff) | GNorm | ||E||_F (freq/rare) | dec_g  | beta_out | beta_sem"
    )
    print("  " + "-" * 155)
    for r in run_records:
        tag = f"{r['run']} ({r['step']//1000}k)"
        print(
            f"  {tag:29s} | {r['val_loss']:6.4f} | {r['adamw_lr']:8.1e} | "
            f"{r['muon_frob']:5.1f} ({r['qk']:4.1f}/{r['ffnin']:5.1f}) | {r['spec']:4.2f} | "
            f"{r['srank']:5.1f} ({r['reff']:5.1f}) | {r['gnorm']:5.2f} | "
            f"{r['emb_frob']:5.1f} ({r['freq_l2']:4.2f}/{r['rare_l2']:4.2f}) | "
            f"{r['dec_g']:6.3f} |  {r['beta_out']:6.3f}  |  {r['beta_sem']:6.3f}"
        )

    print("\n[2] TIED-EMBEDDING COMMON-MODE CONE (`e_bar`) & POST-`RMSNorm` / POST-`LayerNorm` SURVIVAL AT `E0 / D0`:")
    print(
        "  Run (Step)                    | ||E||_F | sig1(E) (sig1^2%) | MeanCone% | RawPairCos | Post-LayerNorm(g=1) Cos | Post-E0_RMS Cos | Post-D0_RMS Cos | corr(g_E0^2, e_bar^2)"
    )
    print("  " + "-" * 179)
    for r in run_records:
        rname = r["run"]
        if rname in deep_models:
            _m, _t, sd, _ = deep_models[rname]
        else:
            m_tmp, _, _, _ = load_checkpoint(root / rname / "best.pt", device="cpu", include_optimizer=False)
            sd = {k: v.detach().float() for k, v in m_tmp.state_dict().items()}
            del m_tmp
        emb = sd["shared_embedding.weight"][1:]
        e_bar = emb.mean(dim=0)
        g_e0 = sd["encoder_layers.0.self_attn_norm.weight"]
        g_d0 = sd["decoder_layers.0.self_attn_norm.weight"]
        # Feature-axis LayerNorm (`x - x.mean(dim=-1)`) vs. learned Pre-Norm RMSNorm:
        x_ln = F.layer_norm(emb, (emb.size(-1),), eps=1e-6)
        x_e0 = F.rms_norm(emb, (emb.size(-1),), g_e0, 1e-6)
        x_d0 = F.rms_norm(emb, (emb.size(-1),), g_d0, 1e-6)
        cos_ln = exact_offdiag_mean_cosine(x_ln)
        cos_e0 = exact_offdiag_mean_cosine(x_e0)
        cos_d0 = exact_offdiag_mean_cosine(x_d0)

        # Pearson correlation between g_e0^2 and e_bar^2 across 512 channels
        a = g_e0.double().square()
        b = e_bar.double().square()
        a_c, b_c = a - a.mean(), b - b.mean()
        corr_ge = float((a_c * b_c).sum().item() / max(1e-15, float((a_c.norm() * b_c.norm()).item())))

        tag = f"{r['run']} ({r['step']//1000}k)"
        print(
            f"  {tag:29s} | {r['emb_frob']:7.1f} | {r['sig1_e']:6.1f} ({r['sig1_pct']:6.2f}%)  | "
            f" {r['cone_mean_pct']:6.2f}%  |   {r['pair_cos_raw']:6.4f}   | "
            f"         {cos_ln:6.4f}         |     {cos_e0:7.4f}     |     {cos_d0:7.4f}     |       {corr_ge:+7.4f}"
        )

    print("\n=============================================================================================")
    print("[3] FORENSIC CONE-NULLING & REAL-TOKEN ATTENTION TEMPERATURE AUDIT (`E0..E5` & `D0..D5`)")
    print("    Adversarial Question: Does Layer-0 `W_Q, W_K` amplify the post-`RMSNorm` cone `c_hat_0`,")
    print("    or project out `c_hat_0` (`rho_cone = ||W c_hat_0|| / (||W||_F/sqrt(512)) << 1`), and what")
    print("    are the ACTUAL pre-softmax QK logit std & normalized attention entropies on 32 val pairs?")
    print("=============================================================================================")

    for rname in DEEP_CONE_RUNS:
        if rname not in deep_models:
            continue
        model, tok, sd, rec = deep_models[rname]
        emb = sd["shared_embedding.weight"][1:]

        # Exact post-RMSNorm mean cone unit vectors entering E0 and D0
        g_e0 = sd["encoder_layers.0.self_attn_norm.weight"]
        g_d0 = sd["decoder_layers.0.self_attn_norm.weight"]
        x_e0_all = F.rms_norm(emb, (512,), g_e0, 1e-6)
        x_d0_all = F.rms_norm(emb, (512,), g_d0, 1e-6)
        c_e0 = F.normalize(x_e0_all.mean(dim=0), p=2, dim=0)
        c_d0 = F.normalize(x_d0_all.mean(dim=0), p=2, dim=0)
        e_hat_raw = F.normalize(emb.mean(dim=0), p=2, dim=0)

        # Vocabulary-wide post-projection common-mode energy fraction for E0 & D0 Q, K, V
        def post_proj_cone_share(w: torch.Tensor, x_all: torch.Tensor) -> float:
            y = x_all @ w.T  # (V-1, d_out)
            y_bar = y.mean(dim=0, keepdim=True)
            return 100.0 * float(y.size(0) * y_bar.double().square().sum().item()) / max(1e-12, float(y.double().square().sum().item()))

        attn_stats = measure_real_attention_stats(model, tok, val_pairs)

        print(
            f"\n--- {rname} (step={rec['step']:,d}, RawPairCos={rec['pair_cos_raw']:.4f}, "
            f"MeanConeEnergy={rec['cone_mean_pct']:.2f}%, beta_out={rec['beta_out']:.2f}, beta_sem={rec['beta_sem']:.2f}) ---"
        )
        e0_wq = sd["encoder_layers.0.self_attn.q_proj.weight"]
        e0_wk = sd["encoder_layers.0.self_attn.k_proj.weight"]
        e0_wv = sd["encoder_layers.0.self_attn.v_proj.weight"]
        e0_wg = sd["encoder_layers.0.ffn.w_gate.weight"]
        d0_wq = sd["decoder_layers.0.self_attn.q_proj.weight"]
        d0_wk = sd["decoder_layers.0.self_attn.k_proj.weight"]
        d0_wv = sd["decoder_layers.0.self_attn.v_proj.weight"]
        print(
            f"    E0 Cone Gain rho(W, c_hat_E0) [1.00 = isotropic]: "
            f"W_Q={cone_gain_ratio(e0_wq, c_e0):.3f} (PostProjCone={post_proj_cone_share(e0_wq, x_e0_all):.1f}%), "
            f"W_K={cone_gain_ratio(e0_wk, c_e0):.3f} (PostProjCone={post_proj_cone_share(e0_wk, x_e0_all):.1f}%), "
            f"W_V={cone_gain_ratio(e0_wv, c_e0):.3f} (PostProjCone={post_proj_cone_share(e0_wv, x_e0_all):.1f}%), "
            f"W_gate(raw_e)={cone_gain_ratio(e0_wg, e_hat_raw):.3f}"
        )
        print(
            f"    D0 Cone Gain rho(W, c_hat_D0) [1.00 = isotropic]: "
            f"W_Q={cone_gain_ratio(d0_wq, c_d0):.3f} (PostProjCone={post_proj_cone_share(d0_wq, x_d0_all):.1f}%), "
            f"W_K={cone_gain_ratio(d0_wk, c_d0):.3f} (PostProjCone={post_proj_cone_share(d0_wk, x_d0_all):.1f}%), "
            f"W_V={cone_gain_ratio(d0_wv, c_d0):.3f} (PostProjCone={post_proj_cone_share(d0_wv, x_d0_all):.1f}%)"
        )

        print(
            "    Layer | Enc attn_g | Enc Nom QK_temp | Enc Real QK_std | Enc NormEnt | "
            "Dec self_g | Dec Self NomTemp | Dec Self RealStd | Dec Self Ent | Dec Cross RealStd (Ent)"
        )
        print("    " + "-" * 146)
        for l_idx in range(6):
            epfx = f"encoder_layers.{l_idx}"
            dpfx = f"decoder_layers.{l_idx}"
            e_ag = float(sd[f"{epfx}.self_attn_norm.weight"].mean().item())
            e_wq = sd[f"{epfx}.self_attn.q_proj.weight"]
            e_wk = sd[f"{epfx}.self_attn.k_proj.weight"]
            e_nom = (e_ag * e_ag) * float(e_wq.norm().item() * e_wk.norm().item()) / 512.0
            e_std, e_ent = attn_stats[f"E{l_idx}.self"]

            d_sg = float(sd[f"{dpfx}.self_attn_norm.weight"].mean().item())
            d_wq = sd[f"{dpfx}.self_attn.q_proj.weight"]
            d_wk = sd[f"{dpfx}.self_attn.k_proj.weight"]
            d_nom = (d_sg * d_sg) * float(d_wq.norm().item() * d_wk.norm().item()) / 512.0
            ds_std, ds_ent = attn_stats[f"D{l_idx}.self"]
            dc_std, dc_ent = attn_stats[f"D{l_idx}.cross"]

            print(
                f"      L{l_idx}  |   {e_ag:6.3f}   |      {e_nom:6.2f}     |      {e_std:6.3f}     |    {e_ent:6.3f}   | "
                f"  {d_sg:6.3f}   |       {d_nom:6.2f}     |      {ds_std:6.3f}      |    {ds_ent:6.3f}    |     {dc_std:6.3f} ({dc_ent:5.3f})"
            )

        del model, sd


if __name__ == "__main__":
    main()
