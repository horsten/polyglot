"""01_svd_four_quadrant_audit_cpu.py — Four-Quadrant SVD Displacement & Law 8 RMSNorm Homeostasis Audit.

100% CPU-only diagnostic script (`device="cpu"`) auditing:
  1. Exact Four-Quadrant Singular-Subspace Decomposition of post-annealing weight displacements
     `Delta W = W_revived - W_0` in the singular basis of `W_0` (`flagship_tempered_200k/best.pt`):
       - `Core<->Core` (`P_k Delta W Q_k`, rank `k x k`) — further split into diagonal singular-value
         inflation/deflation `diag(U_k^T Delta W V_k)` vs. off-diagonal internal core shear/rotation!
       - `Core<->Tail` (`P_k Delta W Q_perp`)
       - `Tail<->Core` (`P_perp Delta W Q_k`)
       - `Tail<->Tail` (`P_perp Delta W Q_perp`, further split on rectangular `1792x512` / `512x1792`
         SwiGLU matrices into in-span `k+1..512` vs. `1280`-dim orthogonal nullspace `513..1792`).
     Evaluated across `k in {16, 32, 64, 128, 256}` for `R1` (`revival_r1_tikhonov_spring`),
     `R2` (`revival_r2_svd_corelock`), `R3` (`revival_r3_zpd_kl_practice`), `R4` (`revival_r4_neocortex_ema`),
     and un-gated control `probe_tempered_resurrect_300k`.
  2. Exact Machine-Precision Verification of `R2`'s In-Situ Top-64 SVD Core-Lock (`U_64^T W_R2 V_64 == Sigma_64`),
     plus exact accounting of locked degrees of freedom (`0.8523%` of all `51.90M` Muon parameters vs.
     `1.5625%` of the `512x512` active singular core).
  3. Direct Forensic Test of Law 8 (`RMSNorm` Homeostatic Compensation Under `eps = 0.10` Label Smoothing):
     Per-sublayer comparison of all `32` `RMSNorm` gain vectors `gamma_l`, `decoder_norm.weight`,
     tied-embedding norms `||E||_F`, Muon singular values `sigma_{1..64}`, and composite effective
     sublayer gains `gamma_l * sigma_1(W_l)` and `gamma_l * ||W_l||_F` between `W_0`, `R1`, `R2`, and `R4`.

Usage (strictly CPU-only, zero GPU allocation, zero repo side effects):
    CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
        reviews/04_Law7_SVD_Core_and_Interface_Geometry/scripts/01_svd_four_quadrant_audit_cpu.py
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import torch

from polyglot.checkpoint import load_checkpoint

K_RANKS = (16, 32, 64, 128, 256)


def _resolve_ckpt(checkpoints_root: Path, candidates: tuple[str, ...]) -> Path | None:
    for rel in candidates:
        p = checkpoints_root / rel
        if p.exists():
            return p
    return None


def _is_muon_matrix(name: str, tensor: torch.Tensor) -> bool:
    return (
        tensor.ndim == 2
        and "embedding" not in name
        and "lm_head" not in name
    )


def _family_of(name: str) -> str:
    if any(x in name for x in ("q_proj", "k_proj")):
        return "QK (512x512)"
    if any(x in name for x in ("v_proj", "o_proj")):
        return "VO (512x512)"
    if any(x in name for x in ("w_gate", "w_up", "w_in")):
        return "FFNin (1792x512)"
    if any(x in name for x in ("w_down", "w_out")):
        return "FFNdn (512x1792)"
    return "Other2D"


def _predecessor_norm_name(muon_param_name: str) -> str | None:
    """Map each Muon 2D weight matrix to its immediately preceding Pre-Norm RMSNorm parameter."""
    parts = muon_param_name.split(".")
    if len(parts) < 4:
        return None
    stack, layer_idx, subblock = parts[0], parts[1], parts[2]
    prefix = f"{stack}.{layer_idx}"
    if subblock == "self_attn":
        return f"{prefix}.self_attn_norm.weight"
    if subblock == "cross_attn":
        # Note: cross_attn q_proj reads cross_attn_norm(x); k_proj/v_proj read encoder_norm(enc_out)
        proj = parts[3]
        if proj in ("k_proj", "v_proj"):
            return "encoder_norm.weight"
        return f"{prefix}.cross_attn_norm.weight"
    if subblock == "ffn":
        return f"{prefix}.ffn_norm.weight"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--threads", type=int, default=8, help="CPU threads for PyTorch SVD")
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    root = args.checkpoints_dir

    w0_path = _resolve_ckpt(root, ("flagship_tempered_200k/best.pt",))
    if w0_path is None:
        raise FileNotFoundError(f"Base crystal checkpoint not found under {root}/flagship_tempered_200k/best.pt")

    target_specs: list[tuple[str, tuple[str, ...]]] = [
        ("R1_tikhonov_spring", ("revival_r1_tikhonov_spring/best.pt",)),
        ("R2_svd_corelock_k64", ("revival_r2_svd_corelock/best.pt", "revival_r2_svd_core_lock/best.pt")),
        ("R3_zpd_kl_practice", ("revival_r3_zpd_kl_practice/best.pt",)),
        ("R4_neocortex_ema", ("revival_r4_neocortex_ema/best.pt",)),
        ("resurrect_300k_ungated", ("probe_tempered_resurrect_300k/latest.pt", "probe_tempered_resurrect_300k/best.pt")),
    ]

    print("=========================================================================================")
    print("  PACKAGE 04 — SCRIPT 01: FOUR-QUADRANT SVD SUBSPACE & LAW 8 RMSNORM HOMEOSTASIS AUDIT")
    print("  Execution Mode: 100% CPU-Only (FP32/FP64 exact orthogonal projections)")
    print("=========================================================================================")

    model_0, _tok, _cfg, meta_0 = load_checkpoint(w0_path, device="cpu", include_optimizer=False)
    sd_0 = {k: v.detach().float() for k, v in model_0.state_dict().items()}
    del model_0

    muon_names = [k for k, v in sd_0.items() if _is_muon_matrix(k, v)]
    norm_names = [k for k, v in sd_0.items() if v.ndim == 1 and "norm" in k]

    total_muon_params = sum(sd_0[k].numel() for k in muon_names)
    w0_total_sq = sum(float(sd_0[k].double().square().sum().item()) for k in muon_names)
    w0_total_frob = math.sqrt(w0_total_sq)

    print(f"\n[1] BASE CRYSTAL REFERENCE: {w0_path} (step={meta_0['step']:,d}, best_val_loss={meta_0['best_val_loss']:.4f})")
    print(f"    Muon 2D Matrices : {len(muon_names)} tensors | {total_muon_params:,d} parameters | ||W_0||_F = {w0_total_frob:.4f}")
    print(f"    RMSNorm Vectors  : {len(norm_names)} tensors | {sum(sd_0[k].numel() for k in norm_names):,d} parameters")
    print(f"    Tied Embedding   : {tuple(sd_0['shared_embedding.weight'].shape)} | ||E_0||_F = {sd_0['shared_embedding.weight'].double().norm().item():.4f}")

    # Precompute reduced SVD (`U_512, S_512, Vh_512`) of every W_0 Muon matrix once in FP32
    print("\n    Computing exact reduced SVDs (r = 512) for all 108 base crystal matrices W_0...")
    svd_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for name in muon_names:
        u, s, vh = torch.linalg.svd(sd_0[name], full_matrices=False)
        svd_cache[name] = (u, s, vh)

    # Report exact DOF accounting across k in K_RANKS
    print("\n[2] EXACT LOCKED DEGREES-OF-FREEDOM & SPECTRAL ENERGY ACCOUNTING ON W_0:")
    print("    (Note: `Trainer` locks `k = round(min(m, n) * ratio)` per matrix; for rectangular `1792x512`")
    print("     SwiGLU matrices, `min(m, n) = 512`, so `k = 64` locks `64x64 = 4,096` of `917,504` entries = `0.4464%`!)")
    print("    k   | ratio | Locked Core<->Core Entries | % of 512x512 Span | % of All 51.90M Params | % of ||W_0||_F^2 Energy")
    print("  ------+-------+----------------------------+-------------------+------------------------+------------------------")
    for k in K_RANKS:
        locked_dof = len(muon_names) * (k * k)
        pct_span = 100.0 * (k * k) / (512.0 * 512.0)
        pct_all = 100.0 * locked_dof / float(total_muon_params)
        core_sq_0 = sum(float(svd_cache[n][1][:k].double().square().sum().item()) for n in muon_names)
        pct_energy = 100.0 * core_sq_0 / w0_total_sq
        print(
            f"  {k:4d}  | {k/512.0:5.3f} | {locked_dof:13,d} / {total_muon_params:10,d} | "
            f"     {pct_span:6.3f}%      |        {pct_all:6.4f}%         |        {pct_energy:6.2f}%"
        )

    # Load target checkpoints and run 4-quadrant audits
    loaded_sds: dict[str, dict[str, torch.Tensor]] = {}
    loaded_metas: dict[str, dict[str, Any]] = {}
    for label, cands in target_specs:
        p = _resolve_ckpt(root, cands)
        if p is None:
            print(f"\n[SKIP] {label}: none of {cands} found")
            continue
        m_i, _, _, meta_i = load_checkpoint(p, device="cpu", include_optimizer=False)
        loaded_sds[label] = {k: v.detach().float() for k, v in m_i.state_dict().items()}
        loaded_metas[label] = {"path": str(p), **meta_i}
        del m_i

    print("\n=========================================================================================")
    print("[3] FOUR-QUADRANT SINGULAR-SUBSPACE DISPLACEMENT AUDIT (`Delta W = W_run - W_0`)")
    print("    Orthogonal Projectors: P_k = U_k U_k^T, P_perp = I_m - P_k; Q_k = V_k V_k^T, Q_perp = I_n - Q_k")
    print("    Exact Identity: ||Delta W||_F^2 == ||Core<->Core||_F^2 + ||Core<->Tail||_F^2 + ||Tail<->Core||_F^2 + ||Tail<->Tail||_F^2")
    print("=========================================================================================")

    for label, sd_t in loaded_sds.items():
        meta_t = loaded_metas[label]
        w_sq = 0.0
        dw_sq = 0.0
        dot_w0_dw = 0.0
        in_span_512_sq = 0.0
        for name in muon_names:
            w0 = sd_0[name]
            wt = sd_t[name]
            dw = wt - w0
            w_sq += float(wt.double().square().sum().item())
            dw_sq += float(dw.double().square().sum().item())
            dot_w0_dw += float((w0.double() * dw.double()).sum().item())
            u512, _, vh512 = svd_cache[name]
            # Full projection inside W_0's 512x512 active singular span
            c512 = u512.T @ dw @ vh512.T
            in_span_512_sq += float(c512.double().square().sum().item())

        w_frob = math.sqrt(w_sq)
        dw_frob = math.sqrt(dw_sq)
        cos_w0_wt = (w0_total_sq + w_sq - dw_sq) / max(1e-12, 2.0 * w0_total_frob * w_frob)
        cos_w0_wt = min(1.0, max(-1.0, cos_w0_wt))
        chord_deg = math.degrees(math.acos(cos_w0_wt))
        nullspace_1280_pct = 100.0 * max(0.0, dw_sq - in_span_512_sq) / max(1e-15, dw_sq)

        print(
            f"\n--- {label} ({meta_t['path']} @ step={meta_t['step']:,d}, best_val={meta_t['best_val_loss']:.4f}) ---\n"
            f"    ||W||_F = {w_frob:.3f} (vs W_0 {w0_total_frob:.3f}) | ||Delta W||_F = {dw_frob:.4f} | "
            f"Global Chord = {chord_deg:.3f} deg | 1280-D FFN Nullspace Share = {nullspace_1280_pct:.2f}%"
        )
        print(
            "    k   | Core<->Core (Diag% / Shear%) | Core<->Tail | Tail<->Core | Tail<->Tail | Plastic Complement | Mean dSigma_1..k/Sigma"
        )
        print(
            "  ------+------------------------------+-------------+-------------+-------------+--------------------+-----------------------"
        )

        for k in K_RANKS:
            cc_sq = 0.0
            cc_diag_sq = 0.0
            cc_off_sq = 0.0
            ct_sq = 0.0
            tc_sq = 0.0
            tt_sq = 0.0
            rel_dsigma_sum = 0.0
            rel_dsigma_cnt = 0

            for name in muon_names:
                dw = sd_t[name] - sd_0[name]
                u_all, s_all, vh_all = svd_cache[name]
                uk = u_all[:, :k]       # (m, k)
                vhk = vh_all[:k, :]     # (k, n)
                sk = s_all[:k]          # (k,)

                a_mat = uk.T @ dw       # (k, n) -> ||P_k dw||_F^2
                b_mat = dw @ vhk.T      # (m, k) -> ||dw Q_k||_F^2
                c_mat = a_mat @ vhk.T   # (k, k) -> ||P_k dw Q_k||_F^2

                dw_i = float(dw.double().square().sum().item())
                a_i = float(a_mat.double().square().sum().item())
                b_i = float(b_mat.double().square().sum().item())
                c_i = float(c_mat.double().square().sum().item())

                diag_c = torch.diagonal(c_mat)
                cd_i = float(diag_c.double().square().sum().item())
                co_i = max(0.0, c_i - cd_i)

                ct_i = max(0.0, a_i - c_i)
                tc_i = max(0.0, b_i - c_i)
                tt_i = max(0.0, dw_i - a_i - b_i + c_i)

                cc_sq += c_i
                cc_diag_sq += cd_i
                cc_off_sq += co_i
                ct_sq += ct_i
                tc_sq += tc_i
                tt_sq += tt_i

                rel_dsigma_sum += float((diag_c / sk.clamp_min(1e-8)).sum().item())
                rel_dsigma_cnt += k

            denom = max(1e-15, dw_sq)
            cc_pct = 100.0 * cc_sq / denom
            cd_pct = 100.0 * cc_diag_sq / denom
            co_pct = 100.0 * cc_off_sq / denom
            ct_pct = 100.0 * ct_sq / denom
            tc_pct = 100.0 * tc_sq / denom
            tt_pct = 100.0 * tt_sq / denom
            comp_pct = ct_pct + tc_pct + tt_pct
            mean_rel_dsig = 100.0 * rel_dsigma_sum / max(1, rel_dsigma_cnt)

            print(
                f"  {k:4d}  | {cc_pct:6.2f}% ({cd_pct:5.2f}% / {co_pct:5.2f}%)   | "
                f"  {ct_pct:6.2f}%   |   {tc_pct:6.2f}%   |   {tt_pct:6.2f}%   | "
                f"      {comp_pct:6.2f}%      |       {mean_rel_dsig:+7.3f}%"
            )

    # Exact Machine-Precision Verification of R2's In-Situ Top-64 Core-Lock
    if "R2_svd_corelock_k64" in loaded_sds:
        sd_r2 = loaded_sds["R2_svd_corelock_k64"]
        print("\n=========================================================================================")
        print("[4] EXACT MACHINE-PRECISION VERIFICATION OF R2 IN-SITU TOP-64 SVD CORE-LOCK")
        print("    Testing Invariant: ||U_64^T W_R2 V_64 - Sigma_64||_F across all 108 Muon matrices")
        print("=========================================================================================")
        errs_r2: list[tuple[float, float, str]] = []
        errs_r1: list[tuple[float, float, str]] = []
        sd_r1 = loaded_sds.get("R1_tikhonov_spring")
        for name in muon_names:
            u_all, s_all, vh_all = svd_cache[name]
            uk, sk_vec, vhk = u_all[:, :64], s_all[:64], vh_all[:64, :]
            sk_mat = torch.diag(sk_vec)
            core_r2 = uk.T @ sd_r2[name] @ vhk.T
            err2 = float((core_r2 - sk_mat).double().norm().item())
            sig_norm = float(sk_vec.double().norm().item())
            errs_r2.append((err2, err2 / max(1e-12, sig_norm), name))
            if sd_r1 is not None:
                core_r1 = uk.T @ sd_r1[name] @ vhk.T
                err1 = float((core_r1 - sk_mat).double().norm().item())
                errs_r1.append((err1, err1 / max(1e-12, sig_norm), name))

        tot_err_r2 = math.sqrt(sum(e[0] ** 2 for e in errs_r2))
        max_err_r2 = max(errs_r2, key=lambda x: x[0])
        mean_err_r2 = sum(e[0] for e in errs_r2) / len(errs_r2)
        tot_sig64 = math.sqrt(sum(float(svd_cache[n][1][:64].double().square().sum().item()) for n in muon_names))

        print(f"    Total 108-Matrix ||Sigma_64(W_0)||_F          : {tot_sig64:.4f}")
        if errs_r1:
            tot_err_r1 = math.sqrt(sum(e[0] ** 2 for e in errs_r1))
            print(f"    Unlocked R1 ||U_64^T W_R1 V_64 - Sigma_64||_F : {tot_err_r1:.6f} (relative = {100.0 * tot_err_r1 / tot_sig64:.4f}%)")
        print(
            f"    Locked   R2 ||U_64^T W_R2 V_64 - Sigma_64||_F : {tot_err_r2:.6e} "
            f"(relative = {100.0 * tot_err_r2 / tot_sig64:.6e}%)"
        )
        print(
            f"    Per-Matrix R2 Core Error: mean = {mean_err_r2:.6e} | "
            f"max = {max_err_r2[0]:.6e} ({max_err_r2[2]}, rel={100.0 * max_err_r2[1]:.6e}%)"
        )
        print(f"    Stored tensor dtype in R2 best.pt             : {sd_r2[muon_names[0]].dtype} (note: FP32 single-precision SVD floor ~ 1e-5..1e-3)")

    # Detailed Family Breakdown & Law 8 Forensic Test (R1 vs R2 vs W_0 vs R4)
    if "R1_tikhonov_spring" in loaded_sds and "R2_svd_corelock_k64" in loaded_sds:
        sd_r1 = loaded_sds["R1_tikhonov_spring"]
        sd_r2 = loaded_sds["R2_svd_corelock_k64"]
        sd_r4 = loaded_sds.get("R4_neocortex_ema")

        print("\n=========================================================================================")
        print("[5] DIRECT FORENSIC TEST OF LAW 8: PRE-NORM `RMSNorm` HOMEOSTASIS & CROSS-TERM ABSORPTION")
        print("    Comparing W_0 (199k) vs. R1 (Free Core, 224k) vs. R2 (Locked k=64 Core, 224k) [vs. R4]")
        print("=========================================================================================")

        # 5A. All 32 RMSNorm Vectors side-by-side
        print("\n  [5A] All 32 `RMSNorm` Gain Vectors (Mean across 512 channels):")
        hdr = f"  {'RMSNorm Parameter':42s} | {'W_0 (199k)':>10s} | {'R1 (Free)':>10s} | {'R2 (k=64)':>10s} | {'d(R2-R1)%':>10s} | {'d(R1-W0)%':>10s}"
        if sd_r4 is not None:
            hdr += f" | {'R4 (EMA)':>10s}"
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))

        r2_gt_r1_count = 0
        hidden_deltas_pct: list[float] = []
        for nname in norm_names:
            g0 = float(sd_0[nname].mean().item())
            g1 = float(sd_r1[nname].mean().item())
            g2 = float(sd_r2[nname].mean().item())
            d21 = 100.0 * (g2 - g1) / max(1e-12, g1)
            d10 = 100.0 * (g1 - g0) / max(1e-12, g0)
            if g2 > g1:
                r2_gt_r1_count += 1
            if nname != "decoder_norm.weight":
                hidden_deltas_pct.append(d21)
            line = f"  {nname:42s} | {g0:10.5f} | {g1:10.5f} | {g2:10.5f} | {d21:+9.4f}% | {d10:+9.4f}%"
            if sd_r4 is not None:
                g4 = float(sd_r4[nname].mean().item())
                line += f" | {g4:10.5f}"
            print(line)

        mean_hid_d21 = sum(hidden_deltas_pct) / max(1, len(hidden_deltas_pct))
        print(f"\n  Summary across 32 RMSNorms: R2 > R1 in {r2_gt_r1_count}/{len(norm_names)} layers | Mean hidden d(R2 - R1) = {mean_hid_d21:+.4f}%")

        # 5B. Effective Block Gain Compensation (`gamma_pre * sigma_1(W)` and `gamma_pre * ||W||_F`)
        # PLUS Off-Diagonal / Tail Energy Absorption Comparison (`||Delta W||_perp` in R2 vs R1)!
        print("\n  [5B] Sublayer Gain & Off-Core Energy Absorption (Testing Law 8 Servo vs. Tail Absorption):")
        print("  Family           | W_0: sig1 / Frob / g*sig1 | R1: sig1 / Frob / g*sig1  | R2: sig1 / Frob / g*sig1  | d(sig1) R2-R1 | d(g*sig1) R2-R1 | R1->R2 NonCore ||dW_perp||_F")
        print("  -----------------+---------------------------+---------------------------+---------------------------+---------------+-----------------+-----------------------------")
        fams = ("QK (512x512)", "VO (512x512)", "FFNin (1792x512)", "FFNdn (512x1792)")
        for fam in fams:
            f_names = [n for n in muon_names if _family_of(n) == fam]
            s0_l, s1_l, s2_l = [], [], []
            f0_l, f1_l, f2_l = [], [], []
            gs0_l, gs1_l, gs2_l = [], [], []
            perp1_sq, perp2_sq = 0.0, 0.0

            for n in f_names:
                pnorm = _predecessor_norm_name(n)
                g0 = float(sd_0[pnorm].mean().item()) if pnorm else 1.0
                g1 = float(sd_r1[pnorm].mean().item()) if pnorm else 1.0
                g2 = float(sd_r2[pnorm].mean().item()) if pnorm else 1.0

                sig0 = float(svd_cache[n][1][0].item())
                sig1 = float(torch.linalg.svdvals(sd_r1[n])[0].item())
                sig2 = float(torch.linalg.svdvals(sd_r2[n])[0].item())

                fr0 = float(sd_0[n].norm().item())
                fr1 = float(sd_r1[n].norm().item())
                fr2 = float(sd_r2[n].norm().item())

                s0_l.append(sig0)
                s1_l.append(sig1)
                s2_l.append(sig2)
                f0_l.append(fr0)
                f1_l.append(fr1)
                f2_l.append(fr2)
                gs0_l.append(g0 * sig0)
                gs1_l.append(g1 * sig1)
                gs2_l.append(g2 * sig2)

                uk = svd_cache[n][0][:, :64]
                vhk = svd_cache[n][2][:64, :]
                dw1 = sd_r1[n] - sd_0[n]
                dw2 = sd_r2[n] - sd_0[n]
                c1 = uk.T @ dw1 @ vhk.T
                c2 = uk.T @ dw2 @ vhk.T
                perp1_sq += max(0.0, float(dw1.double().square().sum().item() - c1.double().square().sum().item()))
                perp2_sq += max(0.0, float(dw2.double().square().sum().item() - c2.double().square().sum().item()))

            ms0, ms1, ms2 = sum(s0_l) / len(s0_l), sum(s1_l) / len(s1_l), sum(s2_l) / len(s2_l)
            mf0, mf1, mf2 = sum(f0_l) / len(f0_l), sum(f1_l) / len(f1_l), sum(f2_l) / len(f2_l)
            mgs0, mgs1, mgs2 = sum(gs0_l) / len(gs0_l), sum(gs1_l) / len(gs1_l), sum(gs2_l) / len(gs2_l)
            dsig_21 = 100.0 * (ms2 - ms1) / ms1
            dgs_21 = 100.0 * (mgs2 - mgs1) / mgs1
            p1_f, p2_f = math.sqrt(perp1_sq), math.sqrt(perp2_sq)
            dp_pct = 100.0 * (p2_f - p1_f) / max(1e-12, p1_f)

            print(
                f"  {fam:16s} | {ms0:5.2f} / {mf0:5.1f} / {mgs0:6.3f}    | "
                f"{ms1:5.2f} / {mf1:5.1f} / {mgs1:6.3f}    | "
                f"{ms2:5.2f} / {mf2:5.1f} / {mgs2:6.3f}    | "
                f"  {dsig_21:+8.3f}%   |    {dgs_21:+8.3f}%    | "
                f"{p1_f:6.2f} -> {p2_f:6.2f} ({dp_pct:+.2f}%)"
            )

        # 5C. Output Readout Thermostat Comparison (`||E||_F`, `||delta E||_F`, `dec_norm_gamma`, `beta_out`, `beta_semantic`)
        print("\n  [5C] Output Readout Thermostat (`shared_embedding` + `decoder_norm.weight`):")
        print("  Checkpoint           | ||E||_F  | Mean ||e_v|| | ||e_bar|| | ||dE||_F | Mean ||de_v|| | dec_norm_g | beta_out | beta_semantic")
        print("  ---------------------+----------+--------------+-----------+----------+---------------+------------+----------+--------------")
        check_list: list[tuple[str, dict[str, torch.Tensor]]] = [
            ("W_0 (tempered_200k)", sd_0),
            ("R1 (free core)", sd_r1),
            ("R2 (locked k=64)", sd_r2),
        ]
        if "R3_zpd_kl_practice" in loaded_sds:
            check_list.append(("R3 (ZPD + KL)", loaded_sds["R3_zpd_kl_practice"]))
        if sd_r4 is not None:
            check_list.append(("R4 (neocortex EMA)", sd_r4))

        for cname, csd in check_list:
            emb = csd["shared_embedding.weight"][1:]  # exclude pad_id=0
            e_frob = float(emb.double().norm().item())
            mean_ev = float(emb.norm(dim=-1).mean().item())
            e_bar = emb.mean(dim=0, keepdim=True)
            ebar_norm = float(e_bar.norm().item())
            de = emb - e_bar
            de_frob = float(de.double().norm().item())
            mean_dev = float(de.norm(dim=-1).mean().item())
            dec_g = float(csd["decoder_norm.weight"].mean().item())
            b_out = mean_ev * dec_g
            b_sem = mean_dev * dec_g
            print(
                f"  {cname:20s} | {e_frob:8.3f} |   {mean_ev:8.4f}   | {ebar_norm:9.4f} | "
                f"{de_frob:8.3f} |    {mean_dev:8.4f}   |  {dec_g:8.5f}  | {b_out:8.4f} |    {b_sem:8.4f}"
            )


if __name__ == "__main__":
    main()
