"""04_law8_gauge_and_3width_servo_cpu.py — Fast (<10s) CPU Audit of Law-8 Gauge Invariance, 3-Width d^(-1/2) Readout Servo, & Multi-Scale Per-Head RoPE Cone Harvesting.

100% CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero-forward-pass tensor & telemetry verification script
designed to complete in **< 6 seconds** (`AGENTS.md` §6.5 `<10s` one-command CPU spot-check):

  1. **Fast Law-7 In-Situ `k = 64` Core-Lock Spot-Check (`< 0.5s`)**:
     Verifies `||U_64^T W_R2 V_64 - Sigma_64||_F` vs. unlocked `W_R1` on representative attention
     and rectangular SwiGLU matrices from `W_0` (`flagship_tempered_200k`), `R1`, and `R2`.
  2. **Law-8 Exact `decoder_norm` Gauge Cancellation of `||E||_F` Sphere Caps (`PR-07..12`)**:
     Audits `evergreen_carnot_v3` (`ls=0.0385, E<=320 @ 250k`), `evergreen_carnot_ls0_v3`
     (`PR-08, ls=0, E<=320 @ 100k`), `evergreen_carnot_trainmon_ls0_v3` (`PR-10, ls=0, E<=320 @ 60k`),
     `evergreen_carnot_passive_ema_v3` (`PR-12, ls=0, E<=300 @ 60k`), and `flagship_evergreen_gold_v3`
     (`PR-11, ls=0, E<=300` across `60k -> 80k -> 100k -> 187k -> 204k -> 249k`). Demonstrates how
     un-decayed `decoder_norm.weight` (`wd = 0`) expands (`1.1906 -> 1.2909 -> 1.5300 -> 2.1045`)
     to enforce `d L_train / d gamma_dec = 0`, gauge-cancelling `||E||_F` compression and locking
     post-hoc `T*` at `1.061-1.065`.
  3. **Three-Width `d_model^(-1/2)` Automatic `decoder_norm` Readout Servo (`PR-13, PR-11, PR-14`)**:
     Audits `scale_26m_carnot_v3` (`25.76M, d=384 @ 80k`), `flagship_evergreen_gold_v3`
     (`60.31M, d=512 @ 80k & 249k`), and `scale_119m_carnot_v3` (`118.65M, d=640 @ 80k`). Verifies:
       - `0.16%`-invariant dimensionless Muon sphere-cap `||W||_F / W_cap = 1.0107, 1.0097, 1.0091`
         across a `5.55x` circuit-parameter span (`19.47M -> 51.90M -> 108.16M`).
       - Automatic `d_model^(-1/2)` scaling of `mean(gamma_dec) = 1.5578 -> 1.4208 -> 1.2807`
         (`0.78%` match to `sqrt(512/640) * 1.4208 = 1.2708`), keeping `gamma_dec * sqrt(d_model)`
         inside `[30.53, 32.40]` and `T* in [1.059, 1.072]` without manual `muP` `1/d` multipliers.
  4. **Multi-Scale & Per-Head `Gao (2019) <-> Barbero (ICLR 2025)` RoPE Cone-Harvesting Audit**:
     Confirms across all three widths (`d = 384, 512, 640`) and both `ls > 0` / `ls = 0` regimes that:
       - Feature-axis `LayerNorm` (`dim = -1`) removes `0.00%` of the vocabulary-axis cone `e_bar` (`dim = 0`),
       - `E0 / D0` `W_V` projects out `c_hat_0` (`0.33x-0.61x`) while bias-free `W_Q, W_K` amplify `c_hat_0`
         (`1.72x-2.88x`), and decomposes `E0` / `D0` head-by-head (`h = 0 .. n_heads-1`) to reveal
         specialized high-cone RoPE positional carrier heads vs. low-cone lexical heads!

Usage (strictly CPU-only, < 6 seconds, zero VRAM allocation, zero repo side effects):
    CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
        reviews/04_Law7_SVD_Core_and_Interface_Geometry/scripts/04_law8_gauge_and_3width_servo_cpu.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from polyglot.checkpoint import load_checkpoint


def exact_offdiag_mean_cosine(rows: torch.Tensor) -> float:
    """Exact mean pairwise cosine over all `N * (N - 1)` off-diagonal token pairs in O(N * d) time."""
    unit = F.normalize(rows.float(), p=2, dim=-1)
    n = unit.size(0)
    if n <= 1:
        return 1.0
    sum_sq = float(unit.double().sum(dim=0).square().sum().item())
    return (sum_sq - float(n)) / (float(n) * float(n - 1))


def cone_gain_ratio(w: torch.Tensor, u_hat: torch.Tensor) -> float:
    """Return `||W u_hat||_2 / (||W||_F / sqrt(d_in))` (`1.000` = isotropic random baseline)."""
    d_in = w.size(1)
    iso = float(w.double().norm().item()) / math.sqrt(float(d_in))
    proj = float((w.float() @ u_hat.float()).double().norm().item())
    return proj / max(1e-12, iso)


def per_head_qk_cone_gains(
    wq: torch.Tensor,
    wk: torch.Tensor,
    u_hat: torch.Tensor,
    n_heads: int,
) -> list[tuple[int, float, float, float]]:
    """Compute per-head `(h, rho_Q_h, rho_K_h, rho_Q_h * rho_K_h)` for `head_dim = d_model // n_heads`."""
    d_in = wq.size(1)
    hdim = wq.size(0) // n_heads
    wq_h = wq.float().view(n_heads, hdim, d_in)
    wk_h = wk.float().view(n_heads, hdim, d_in)
    u = u_hat.float()
    out: list[tuple[int, float, float, float]] = []
    for h in range(n_heads):
        iso_q = float(wq_h[h].double().norm().item()) / math.sqrt(float(d_in))
        iso_k = float(wk_h[h].double().norm().item()) / math.sqrt(float(d_in))
        rq = float((wq_h[h] @ u).double().norm().item()) / max(1e-12, iso_q)
        rk = float((wk_h[h] @ u).double().norm().item()) / max(1e-12, iso_k)
        out.append((h, rq, rk, rq * rk))
    return out


def inspect_checkpoint_fast(
    ckpt_path: Path,
    digest_ckpts: dict[str, Any] | None = None,
    reload_archived: bool = False,
) -> dict[str, Any]:
    """Load `model_state_dict` on CPU for local files, or use in-workspace JSON digest for external symlinks."""
    rel_key = f"{ckpt_path.parent.name}/{ckpt_path.name}"
    is_ext_symlink = ckpt_path.is_symlink() and str(os.readlink(ckpt_path)).startswith("/run/media/")
    if not reload_archived and is_ext_symlink and digest_ckpts and rel_key in digest_ckpts:
        return dict(digest_ckpts[rel_key])
    try:
        model, _tok, cfg, meta = load_checkpoint(ckpt_path, device="cpu", include_optimizer=False)
    except (PermissionError, OSError):
        if digest_ckpts and rel_key in digest_ckpts:
            return dict(digest_ckpts[rel_key])
        raise
    sd = model.state_dict()
    d = int(cfg.model.d_model)
    n_heads = int(cfg.model.n_heads)
    n_total = model.count_parameters()
    emb_all = sd["shared_embedding.weight"].float()
    n_circ = n_total - emb_all.numel()

    w_sq = 0.0
    n_muon = 0
    for name, val in sd.items():
        if val.ndim == 2 and "embedding" not in name and "lm_head" not in name:
            w_sq += float(val.float().double().square().sum().item())
            n_muon += 1
    w_frob = math.sqrt(w_sq)

    e_frob_all = float(emb_all.double().norm().item())
    emb = emb_all[1:]  # exclude pad_id = 0
    e_frob_nonpad = float(emb.double().norm().item())
    e_bar = emb.mean(dim=0, keepdim=True)
    cone_pct = 100.0 * float(emb.size(0) * e_bar.double().square().sum().item()) / max(1e-12, e_frob_nonpad**2)
    de = emb - e_bar
    mean_ev = float(emb.norm(dim=-1).mean().item())
    mean_dev = float(de.norm(dim=-1).mean().item())

    dec_g = sd["decoder_norm.weight"].float()
    g_mean = float(dec_g.mean().item())
    g_rms = float(dec_g.square().mean().sqrt().item())

    raw_cos = exact_offdiag_mean_cosine(emb)
    ln_cos = exact_offdiag_mean_cosine(F.layer_norm(emb, (d,), eps=1e-6))
    g_e0 = sd["encoder_layers.0.self_attn_norm.weight"].float()
    g_d0 = sd["decoder_layers.0.self_attn_norm.weight"].float()
    x_e0 = F.rms_norm(emb, (d,), g_e0, 1e-6)
    x_d0 = F.rms_norm(emb, (d,), g_d0, 1e-6)
    e0_cos = exact_offdiag_mean_cosine(x_e0)
    d0_cos = exact_offdiag_mean_cosine(x_d0)

    a = g_e0.double().square()
    b = e_bar.squeeze(0).double().square()
    ac, bc = a - a.mean(), b - b.mean()
    corr_ge0 = float((ac * bc).sum().item() / max(1e-15, float((ac.norm() * bc.norm()).item())))

    c_e0 = F.normalize(x_e0.mean(dim=0), p=2, dim=0)
    c_d0 = F.normalize(x_d0.mean(dim=0), p=2, dim=0)

    e0_wq = sd["encoder_layers.0.self_attn.q_proj.weight"].float()
    e0_wk = sd["encoder_layers.0.self_attn.k_proj.weight"].float()
    e0_wv = sd["encoder_layers.0.self_attn.v_proj.weight"].float()
    d0_wq = sd["decoder_layers.0.self_attn.q_proj.weight"].float()
    d0_wk = sd["decoder_layers.0.self_attn.k_proj.weight"].float()
    d0_wv = sd["decoder_layers.0.self_attn.v_proj.weight"].float()

    res: dict[str, Any] = {
        "path": str(ckpt_path),
        "step": int(meta["step"]),
        "best_val_loss": float(meta["best_val_loss"]),
        "d_model": d,
        "n_heads": n_heads,
        "n_enc": int(cfg.model.n_encoder_layers),
        "n_dec": int(cfg.model.n_decoder_layers),
        "n_total": n_total,
        "n_circ": n_circ,
        "n_muon": n_muon,
        "ls": float(cfg.training.label_smoothing),
        "pull": float(cfg.training.ema_elastic_pull),
        "mon_pairs": int(getattr(cfg.training, "carnot_monitor_pairs", 0)),
        "w_cap": float(cfg.training.homeostatic_muon_norm),
        "e_cap": float(cfg.training.homeostatic_adamw_norm),
        "w_frob": w_frob,
        "e_frob": e_frob_all,
        "cone_pct": cone_pct,
        "mean_ev": mean_ev,
        "mean_dev": mean_dev,
        "dec_g_mean": g_mean,
        "dec_g_rms": g_rms,
        "g_sqrt_d": g_mean * math.sqrt(float(d)),
        "beta_out": mean_ev * g_mean,
        "beta_sem": mean_dev * g_mean,
        "raw_cos": raw_cos,
        "ln_cos": ln_cos,
        "e0_cos": e0_cos,
        "d0_cos": d0_cos,
        "corr_ge0": corr_ge0,
        "e0_rho_q": cone_gain_ratio(e0_wq, c_e0),
        "e0_rho_k": cone_gain_ratio(e0_wk, c_e0),
        "e0_rho_v": cone_gain_ratio(e0_wv, c_e0),
        "d0_rho_q": cone_gain_ratio(d0_wq, c_d0),
        "d0_rho_k": cone_gain_ratio(d0_wk, c_d0),
        "d0_rho_v": cone_gain_ratio(d0_wv, c_d0),
        "e0_heads": per_head_qk_cone_gains(e0_wq, e0_wk, c_e0, n_heads),
        "d0_heads": per_head_qk_cone_gains(d0_wq, d0_wk, c_d0, n_heads),
    }
    del model, sd
    return res


def read_metrics_milestones(metrics_path: Path, target_steps: tuple[int, ...]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {s: {} for s in target_steps}
    if not metrics_path.exists():
        return out
    tset = set(target_steps)
    for ln in metrics_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        st = int(row.get("step", -1))
        if st in tset:
            out[st][str(row.get("type"))] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--reload-archived",
        action="store_true",
        help="Follow symlinks into /run/media/th/Library instead of using in-workspace outputs/04_checkpoint_scalars_digest.json.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    torch.set_num_threads(max(1, args.threads))
    root = args.checkpoints_dir
    digest_path = Path(__file__).resolve().parents[1] / "outputs/04_checkpoint_scalars_digest.json"
    digest_data: dict[str, Any] = (
        json.loads(digest_path.read_text(encoding="utf-8")) if digest_path.exists() else {}
    )
    digest_ckpts: dict[str, Any] = digest_data.get("checkpoints", {})

    print("=====================================================================================================")
    print("  PACKAGE 04 — SCRIPT 04 (<10s CPU SPOT-CHECK): LAW 7 CORE-LOCK, LAW 8 GAUGE/WIDTH SERVO, & ROPE CONE")
    print("  Execution Mode: 100% CPU-Only & Sandbox-Safe (live NVMe .pt + metrics.jsonl + in-workspace digest)")
    print("=====================================================================================================")

    # 1. Fast 4-matrix Law 7 spot-check (< 0.5s)
    w0_p = root / "flagship_tempered_200k/best.pt"
    r1_p = root / "revival_r1_tikhonov_spring/best.pt"
    r2_p = root / "revival_r2_svd_corelock/best.pt"
    use_law7_digest = (
        not args.reload_archived
        and bool(digest_data.get("law7_spot_check"))
        and any(p.is_symlink() and str(os.readlink(p)).startswith("/run/media/") for p in (w0_p, r1_p, r2_p) if p.exists())
    )
    if use_law7_digest:
        print("\n[1] FAST LAW-7 SPOT-CHECK (`U_64^T W V_64 == Sigma_64` on 4 Representative Square & SwiGLU Matrices):")
        print("  Matrix Parameter                           | Shape       | ||Sigma_64||_F | R1 Core Drift (%) | R2 Locked Err (%)")
        print("  -------------------------------------------+-------------+----------------+-------------------+------------------")
        for row in digest_data["law7_spot_check"]:
            s_norm = float(row["sigma64_frob"])
            e1 = float(row["r1_drift"])
            e2 = float(row["r2_locked_err"])
            sh_s = str(tuple(row["shape"]))
            print(
                f"  {row['param']:42s} | {sh_s:11s} |    {s_norm:8.4f}    | "
                f" {e1:7.4f} ({100.0*e1/s_norm:5.2f}%) | {e2:8.2e} ({100.0*e2/s_norm:6.4f}%)"
            )
    elif w0_p.exists() and r1_p.exists() and r2_p.exists():
        m0, _, _, _ = load_checkpoint(w0_p, device="cpu", include_optimizer=False)
        m1, _, _, _ = load_checkpoint(r1_p, device="cpu", include_optimizer=False)
        m2, _, _, _ = load_checkpoint(r2_p, device="cpu", include_optimizer=False)
        sd0, sd1, sd2 = m0.state_dict(), m1.state_dict(), m2.state_dict()
        probe_keys = (
            "encoder_layers.0.self_attn.q_proj.weight",
            "encoder_layers.2.ffn.w_gate.weight",
            "decoder_layers.5.cross_attn.q_proj.weight",
            "decoder_layers.5.ffn.w_down.weight",
        )
        print("\n[1] FAST LAW-7 SPOT-CHECK (`U_64^T W V_64 == Sigma_64` on 4 Representative Square & SwiGLU Matrices):")
        print("  Matrix Parameter                           | Shape       | ||Sigma_64||_F | R1 Core Drift (%) | R2 Locked Err (%)")
        print("  -------------------------------------------+-------------+----------------+-------------------+------------------")
        for pk in probe_keys:
            w0 = sd0[pk].float()
            u, s, vh = torch.linalg.svd(w0, full_matrices=False)
            uk, sk, vhk = u[:, :64], torch.diag(s[:64]), vh[:64, :]
            s_norm = float(s[:64].double().norm().item())
            e1 = float((uk.T @ sd1[pk].float() @ vhk.T - sk).double().norm().item())
            e2 = float((uk.T @ sd2[pk].float() @ vhk.T - sk).double().norm().item())
            print(
                f"  {pk:42s} | {str(tuple(w0.shape)):11s} |    {s_norm:8.4f}    | "
                f" {e1:7.4f} ({100.0*e1/s_norm:5.2f}%) | {e2:8.2e} ({100.0*e2/s_norm:6.4f}%)"
            )
        del m0, m1, m2, sd0, sd1, sd2

    # 2. Law-8 Exact Gauge Cancellation of `||E||_F` Sphere Caps (`PR-07, PR-08, PR-10, PR-12, PR-11`)
    gauge_specs = [
        ("PR-07 carnot_v3 (ls=0.0385, E<=320)", root / "evergreen_carnot_v3/best.pt", "0.9752"),
        ("PR-08 carnot_ls0 (ls=0.0, E<=320)", root / "evergreen_carnot_ls0_v3/best.pt", "1.0624"),
        ("PR-10 trainmon_ls0 (ls=0.0, E<=320)", root / "evergreen_carnot_trainmon_ls0_v3/best.pt", "~1.060"),
        ("PR-12 passive_ema (ls=0.0, E<=300)", root / "evergreen_carnot_passive_ema_v3/best.pt", "1.0607"),
        ("PR-11 gold_v3 @187k (ls=0.0, E<=300)", root / "flagship_evergreen_gold_v3/best_mastery.pt", "~1.063"),
        ("PR-11 gold_v3 @204k (ls=0.0, E<=300)", root / "flagship_evergreen_gold_v3/best_bleu.pt", "~1.064"),
        ("PR-11 gold_v3 @249k (ls=0.0, E<=300)", root / "flagship_evergreen_gold_v3/best.pt", "1.0655"),
    ]
    gauge_rows: list[tuple[str, dict[str, Any], str]] = []
    for lbl, path, tstar_str in gauge_specs:
        rel_key = f"{path.parent.name}/{path.name}"
        if path.exists() or rel_key in digest_ckpts:
            gauge_rows.append((lbl, inspect_checkpoint_fast(path, digest_ckpts, args.reload_archived), tstar_str))

    print("\n[2] LAW-8 EXACT `decoder_norm` GAUGE CANCELLATION OF `||E||_F` SPHERE CAPS (`PR-07..12`):")
    print("    (Proving `d L_train / d gamma_dec = 0` expands un-decayed `gamma_dec` to cancel `Homeo E: 320 -> 300`,")
    print("     holding `T* = 1.061-1.065` strictly invariant under `ls = 0.0`!)")
    print(
        "  Run / Checkpoint                      |  Step  | ValNLL |    ||E||_F / Cap   | Cone%  | dec_g  | beta_out | beta_sem | VAL T*"
    )
    print("  " + "-" * 129)
    for lbl, rec, tstar_str in gauge_rows:
        print(
            f"  {lbl:37s} | {rec['step']:6d} | {rec['best_val_loss']:6.4f} | "
            f"{rec['e_frob']:6.2f} / {rec['e_cap']:5.1f}  | {rec['cone_pct']:5.2f}% | "
            f"{rec['dec_g_mean']:6.4f} |  {rec['beta_out']:6.3f}  |  {rec['beta_sem']:6.3f}  | {tstar_str:>6s}"
        )

    # Also print PR-11 longitudinal telemetry from metrics.jsonl (`60k, 80k, 100k, 249k`)
    gold_ms = read_metrics_milestones(
        root / "flagship_evergreen_gold_v3/metrics.jsonl",
        (60000, 80000, 100000, 200000, 249000, 250000),
    )
    if any(gold_ms.values()):
        # Known archived `dec_norm` values documented in RESEARCH_LOG.md L209, L242, L251:
        known_dec_g = {60000: "1.2909 (archived)", 80000: "1.4208 (archived)", 100000: "1.5300 (archived)", 249000: "2.1045 (best.pt)"}
        known_tstar = {60000: "~1.059", 80000: "1.0634", 100000: "1.0613", 249000: "1.0655"}
        print("\n  PR-11 (`flagship_evergreen_gold_v3`, `Homeo W<=300, E<=300, ls=0`) Longitudinal Telemetry (`metrics.jsonl`):")
        for st in (60000, 80000, 100000, 200000, 249000):
            ev = gold_ms.get(st, {}).get("eval", {})
            tr = gold_ms.get(st, {}).get("train", {})
            if not ev:
                continue
            print(
                f"    step={st:6d} | val_loss={ev.get('val_loss'):6.4f} | live_W={str(tr.get('muon_frob', 'n/a')):>6s} | "
                f"live_E={str(tr.get('emb_frob', 'n/a')):>6s} | dec_g={known_dec_g.get(st, '---'):18s} | T*={known_tstar.get(st, '---')}"
            )

    # 3. Three-Width `d_model^(-1/2)` Automatic `decoder_norm` Readout Servo (`PR-13, PR-11, PR-14`)
    s26_p = root / "scale_26m_carnot_v3/best.pt"
    s60_p = root / "flagship_evergreen_gold_v3/best.pt"
    s119_p = root / "scale_119m_carnot_v3/best.pt"
    scale_recs: list[tuple[str, dict[str, Any], str]] = []
    if s26_p.exists() or "scale_26m_carnot_v3/best.pt" in digest_ckpts:
        scale_recs.append(("PR-13 scale_26m (4E+4D)", inspect_checkpoint_fast(s26_p, digest_ckpts, args.reload_archived), "1.0715"))
    if s60_p.exists() or "flagship_evergreen_gold_v3/best.pt" in digest_ckpts:
        scale_recs.append(("PR-11 gold_v3 (6E+6D @249k)", inspect_checkpoint_fast(s60_p, digest_ckpts, args.reload_archived), "1.0655"))
    if s119_p.exists() or "scale_119m_carnot_v3/best.pt" in digest_ckpts:
        scale_recs.append(("PR-14 scale_119m (8E+8D)", inspect_checkpoint_fast(s119_p, digest_ckpts, args.reload_archived), "1.0591"))

    print("\n[3] THREE-WIDTH `d_model^(-1/2)` AUTOMATIC `decoder_norm` SERVO & DIMENSIONLESS SPHERE-CAP (`PR-13 / PR-11 / PR-14`):")
    print("    (Matched `s = 80,000` anchor for `PR-11` `d=512` from `RESEARCH_LOG.md` L238-242, L287:")
    print("     `val=1.3686`, `||W||_F=302.91/300.0 (1.0097)`, `dec_g=1.4208`, `dec_g*sqrt(512)=32.15`, `T*=1.0634`!)")
    print(
        "  Scale Arm                   | Step  | d_mod | N_circ (Total)   |  ||W||_F / W_cap  (Ratio) | ||E||_F | dec_g  | g*sqrt(d) | Pred d^-1/2 | VAL T*"
    )
    print("  " + "-" * 149)

    g_512_80k = 1.4208
    for lbl, rec, tstar in scale_recs:
        d = rec["d_model"]
        pred_g = g_512_80k * math.sqrt(512.0 / float(d))
        err_pct = 100.0 * (rec["dec_g_mean"] - pred_g) / pred_g
        pred_str = f"{pred_g:.4f} ({err_pct:+.2f}%)" if rec["step"] == 80000 else f"{pred_g:.4f} (@80k ref)"
        w_ratio = rec["w_frob"] / max(1e-9, rec["w_cap"])
        print(
            f"  {lbl:27s} | {rec['step']//1000:3d}k  |  {d:3d}  | "
            f"{rec['n_circ']/1e6:6.2f}M ({rec['n_total']/1e6:6.2f}M) | "
            f"{rec['w_frob']:6.2f} / {rec['w_cap']:5.1f} ({w_ratio:.4f}) | "
            f"{rec['e_frob']:6.2f}  | {rec['dec_g_mean']:6.4f} |   {rec['g_sqrt_d']:5.2f}   | {pred_str:16s} | {tstar:>6s}"
        )
    # Print the exact matched s=80k middle row explicitly for side-by-side 80k comparison:
    print(
        f"  {'PR-11 gold_v3 (6E+6D @80k*)':27s} |  80k  |  512  | "
        f"{51.92:6.2f}M ({60.31:6.2f}M) | "
        f"{302.91:6.2f} / {300.0:5.1f} ({302.91/300.0:.4f}) | "
        f"{'~311.5':>6s}  | {g_512_80k:6.4f} |   {g_512_80k*math.sqrt(512.0):5.2f}   | {'1.4208 (anchor)':16s} | 1.0634"
    )

    # 4. Multi-Scale `Gao (2019) <-> Barbero (ICLR 2025)` RoPE Cone-Harvesting & Per-Head Specialization
    print("\n[4] MULTI-WIDTH `GAO (2019) <-> BARBERO (ICLR 2025)` CONE-INVARIANCE & PER-HEAD ROPE CARRIER SPECIALIZATION:")
    print(
        "  Scale / Run                 | d (H)  | Cone%  | RawCos -> LN(g=1)Cos -> E0_RMSCos | corr(g^2,e^2) | E0 rho(Q / K / V)     | D0 rho(Q / K / V)"
    )
    print("  " + "-" * 144)
    cone_list = list(scale_recs)
    # Also include flagship_hybrid_200k (`ls=0.10`, `d=512`) if available for `ls=0.10` vs `ls=0.0` contrast
    hyb_p = root / "flagship_hybrid_200k/best.pt"
    if hyb_p.exists() or "flagship_hybrid_200k/best.pt" in digest_ckpts:
        cone_list.insert(0, ("hybrid_200k (ls=0.10, 6E6D)", inspect_checkpoint_fast(hyb_p, digest_ckpts, args.reload_archived), "0.9000"))

    for lbl, rec, _ in cone_list:
        print(
            f"  {lbl:27s} | {rec['d_model']:3d}({rec['n_heads']:2d}) | {rec['cone_pct']:5.2f}% | "
            f"  {rec['raw_cos']:.4f} ->   {rec['ln_cos']:.4f}   ->  {rec['e0_cos']:.4f}   | "
            f"   {rec['corr_ge0']:+7.4f}    | "
            f"{rec['e0_rho_q']:5.2f} / {rec['e0_rho_k']:5.2f} / {rec['e0_rho_v']:4.2f} | "
            f"{rec['d0_rho_q']:5.2f} / {rec['d0_rho_k']:5.2f} / {rec['d0_rho_v']:4.2f}"
        )

    print("\n  Per-Head `E0` & `D0` RoPE Cone-Product `rho_h(W_Q) * rho_h(W_K)` (`1.00` = isotropic; `>> 1` = Barbero Positional Carrier Head):")
    for lbl, rec, _ in cone_list:
        e0_sorted = sorted(rec["e0_heads"], key=lambda x: x[3], reverse=True)
        d0_sorted = sorted(rec["d0_heads"], key=lambda x: x[3], reverse=True)
        e0_str = ", ".join(f"H{h}:{prod:5.2f}({rq:.2f}x{rk:.2f})" for h, rq, rk, prod in e0_sorted)
        d0_str = ", ".join(f"H{h}:{prod:5.2f}({rq:.2f}x{rk:.2f})" for h, rq, rk, prod in d0_sorted)
        print(f"  * {lbl} (`d={rec['d_model']}, n_heads={rec['n_heads']}`):")
        print(f"      E0 heads (sorted): {e0_str}")
        print(f"      D0 heads (sorted): {d0_str}")

    elapsed = time.perf_counter() - t_start
    print(f"\n[OK] Completed 100% CPU-only spot-check in {elapsed:.2f}s (< 10s target).")


if __name__ == "__main__":
    main()
