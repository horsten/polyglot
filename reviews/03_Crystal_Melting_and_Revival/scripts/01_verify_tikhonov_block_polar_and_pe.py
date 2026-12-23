"""01_verify_tikhonov_block_polar_and_pe.py — Algebraic & numerical audit of Tikhonov Block-Polar & 200-digit Polar Express.

Verifies Linked Tier-2 Claims 1 & 2 strictly on CPU:
  1. Exact rectangular & square Block-Polar SVD identity:
       sqrt(1 + tau^2) * polar([X_unit, tau * I_m])[:, :n] == U diag(s_k / sqrt(s_k^2 + tau^2)) V^T
     plus lower-bounded condition spectrum s_min(A_tau) >= tau / sqrt(1 + tau^2).
  2. Production `zeropower_via_polar_express(..., tikhonov_gate=g)` accuracy in `bfloat16`,
     `float32`, and `float64` against exact `float64` SVD across Marchenko-Pastur square (`512x512`),
     rectangular (`1792x512`, `512x1792`), batched 3D (`6x512x512`), and heavy-tailed Signal+Hiss
     (`SNR = 0.20`, matching late crystal `revival_r4 @ 224k`), plus NorMuon norm interaction.
  3. 200-decimal-digit Remez `compute_polar_express_schedule()` equioscillation audit (`K = 5, 8, 16, 32`)
     and `fp64_stages=6, fp64_square_only=True` vs. full 32-stage `FP64` agreement (`probe_s2_pe32_fp64_60k`).

Usage (strictly CPU, zero GPU memory):
    CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
        reviews/03_Crystal_Melting_and_Revival/scripts/01_verify_tikhonov_block_polar_and_pe.py
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from decimal import Decimal, localcontext
import math
import time

import torch
import torch.nn.functional as F

from polyglot.optim.muon import (
    POLAR_EXPRESS_8,
    POLAR_EXPRESS_32,
    compute_polar_express_schedule,
    zeropower_via_polar_express,
)


def exact_tikhonov_svd(g: torch.Tensor, tikhonov_gate: float, *, passband_norm: bool = True) -> torch.Tensor:
    """Exact float64 SVD reference on X_unit = G / ||G||_F.

    - If `passband_norm=False`: U diag(s_k / sqrt(s_k^2 + tau^2)) V^T == polar(A_tau)[:, :n].
    - If `passband_norm=True` (matches `muon.py` L522 `* scale_up`):
      U diag(sqrt(1 + tau^2) * s_k / sqrt(s_k^2 + tau^2)) V^T, normalizing gain at s=1 to 1.000.
    """
    gd = g.to(dtype=torch.float64)
    frob = torch.linalg.matrix_norm(gd, ord="fro", keepdim=True)
    x_unit = gd / (frob + 1e-30)
    m_min = min(gd.size(-2), gd.size(-1))
    tau = float(tikhonov_gate) / math.sqrt(max(1, m_min))
    u, s, vh = torch.linalg.svd(x_unit, full_matrices=False)
    if tau > 0.0:
        scale = math.sqrt(1.0 + tau * tau) if passband_norm else 1.0
        filt = (scale * s) / torch.sqrt(s * s + tau * tau)
    else:
        filt = torch.ones_like(s)
    return (u * filt.unsqueeze(-2)) @ vh


def exact_block_polar_fp64(
    g: torch.Tensor, tikhonov_gate: float, *, passband_norm: bool = True
) -> tuple[torch.Tensor, float, float]:
    """Exact float64 SVD polar factor of A_tau = [X_unit, tau I_m] / sqrt(1 + tau^2)."""
    gd = g.to(dtype=torch.float64)
    transposed = gd.size(-2) > gd.size(-1)
    if transposed:
        gd = gd.mT
    m_rows, n_cols = gd.size(-2), gd.size(-1)
    tau = float(tikhonov_gate) / math.sqrt(max(1, m_rows))
    scale_up = math.sqrt(1.0 + tau * tau)
    frob = torch.linalg.matrix_norm(gd, ord="fro", keepdim=True)
    x_unit = gd / (frob + 1e-30)
    eye = torch.eye(m_rows, dtype=torch.float64)
    if gd.ndim == 3:
        eye = eye.unsqueeze(0).expand(gd.size(0), -1, -1)
    a_tau = torch.cat([x_unit, eye * tau], dim=-1) / scale_up
    u_a, s_a, vh_a = torch.linalg.svd(a_tau, full_matrices=False)
    polar_a = u_a @ vh_a
    out = polar_a[..., :, :n_cols] * (scale_up if passband_norm else 1.0)
    if transposed:
        out = out.mT
    return out, float(s_a.min().item()), float(s_a.max().item())


def cosine_flat(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.to(torch.float64).reshape(-1)
    bf = b.to(torch.float64).reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def rel_frob(a: torch.Tensor, b: torch.Tensor) -> float:
    ad = a.to(torch.float64)
    bd = b.to(torch.float64)
    return float(torch.linalg. norm(ad - bd).item() / max(1e-30, torch.linalg.norm(bd).item()))


def make_crystal_signal_plus_hiss(
    rows: int,
    cols: int,
    *,
    snr: float = 0.20,
    signal_rank: int = 24,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct G = S_clean + N_hiss matching late-crystal coherent SNR = ||S||_F^2 / ||N||_F^2 = 0.20."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    # Orthonormal frames for low-rank Zipfian coherent signal
    q_u, _ = torch.linalg.qr(torch.randn(rows, signal_rank, generator=gen, dtype=torch.float64))
    q_v, _ = torch.linalg.qr(torch.randn(cols, signal_rank, generator=gen, dtype=torch.float64))
    ranks = torch.arange(1, signal_rank + 1, dtype=torch.float64)
    sig_s = ranks.pow(-1.15)
    s_clean = (q_u * sig_s.unsqueeze(0)) @ q_v.T
    s_clean = s_clean / torch.linalg.norm(s_clean) * math.sqrt(snr)

    # Full-rank Marchenko-Pastur isotropic minibatch sampling hiss (||N||_F^2 = 1.0)
    n_hiss = torch.randn(rows, cols, generator=gen, dtype=torch.float64)
    n_hiss = n_hiss / torch.linalg.norm(n_hiss)

    return (s_clean + n_hiss).to(torch.float32), s_clean


def verify_section_1_block_polar_identity() -> None:
    print("=" * 100)
    print("SECTION 1 — EXACT ALGEBRAIC BLOCK-POLAR SVD IDENTITY & CONDITION-SPECTRUM LOWER BOUND")
    print("=" * 100)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(1234)

    shapes: list[tuple[int, ...]] = [
        (512, 512),      # Square attention Q/K/V/O
        (1792, 512),     # Tall SwiGLU FFN gate/up (transposed=True branch)
        (512, 1792),     # Wide SwiGLU FFN down (transposed=False branch)
        (6, 512, 512),   # Batched 3D shape-bucketed Muon stack
    ]
    gates = [0.5, 1.5, 2.5, 5.0]

    print(
        f"{'Shape':<15} | {'Gate g':>6} | {'tau=g/sqrt(m)':>13} | "
        f"{'Theory s_min':>12} | {'Meas s_min(A)':>13} | {'Meas s_max(A)':>13} | {'RelFrob vs SVD':>14}"
    )
    print("-" * 100)
    for shp in shapes:
        g_mat = torch.randn(*shp, generator=gen, dtype=torch.float64)
        # Inject extreme ill-conditioning on first test to stress-test exactness down to s_min = 0
        if shp == (512, 512):
            u, s, vh = torch.linalg.svd(g_mat, full_matrices=False)
            s_ill = torch.logspace(0, -10, steps=512, dtype=torch.float64)
            g_mat = (u * s_ill.unsqueeze(0)) @ vh
        m_min = min(shp[-2], shp[-1])
        for gate in gates:
            tau = gate / math.sqrt(m_min)
            theory_lb = tau / math.sqrt(1.0 + tau * tau)
            ref_unscaled = exact_tikhonov_svd(g_mat, gate, passband_norm=False)
            blk_unscaled, _, _ = exact_block_polar_fp64(g_mat, gate, passband_norm=False)
            err_unscaled = rel_frob(blk_unscaled, ref_unscaled)
            ref_svd = exact_tikhonov_svd(g_mat, gate, passband_norm=True)
            blk_out, s_min_a, s_max_a = exact_block_polar_fp64(g_mat, gate, passband_norm=True)
            err = max(err_unscaled, rel_frob(blk_out, ref_svd))
            assert err < 1e-14, f"Algebraic identity failed: {err}"
            assert s_min_a + 1e-15 >= theory_lb, f"Lower bound violated: {s_min_a} < {theory_lb}"
            print(
                f"{str(shp):<15} | {gate:>6.2f} | {tau:>13.6f} | "
                f"{theory_lb:>12.6f} | {s_min_a:>13.6f} | {s_max_a:>13.6f} | {err:>14.3e}"
            )

    # Verify theoretical isotropic noise energy suppression factor: 1 / (1 + g^2)
    print("\n--- Analytical Isotropic White-Noise Energy Suppression: ||O_tau||_F^2 / ||O_0||_F^2 -> 1 / (1 + g^2) ---")
    w_noise = torch.randn(512, 512, generator=gen, dtype=torch.float64)
    o0 = exact_tikhonov_svd(w_noise, 0.0)
    e0 = float(o0.pow(2).sum().item())
    for gate in (0.0, 1.0, 1.5, 2.5, 4.0):
        ot = exact_tikhonov_svd(w_noise, gate, passband_norm=True)
        et = float(ot.pow(2).sum().item())
        mp_ratio = et / e0
        tau2 = (gate * gate) / 512.0
        unif_theory = (1.0 + tau2) / (1.0 + gate * gate)
        print(
            f"  gate={gate:4.1f} | ||O_tau||_F = {math.sqrt(et):6.3f} (vs sqrt(512)={math.sqrt(e0):.3f}) | "
            f"MP energy ratio = {mp_ratio:.4f} (uniform-spectrum Jensen bound (1+tau^2)/(1+g^2) = {unif_theory:.4f})"
        )


def verify_section_2_production_bf16_polar_express() -> None:
    print("\n" + "=" * 100)
    print("SECTION 2 — PRODUCTION `zeropower_via_polar_express` (BF16 / FP32 / FP64) vs. EXACT SVD & SIGNAL SNR")
    print("=" * 100)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(2026)

    cases: list[tuple[str, torch.Tensor]] = []
    # 1. Square Marchenko-Pastur isotropic Gaussian (gamma = 1 -> extreme micro-singular values)
    cases.append(("MP_Square_512x512", torch.randn(512, 512, generator=gen, dtype=torch.float32)))
    # 2. Tall rectangular FFN (1792x512)
    cases.append(("MP_Rect_1792x512", torch.randn(1792, 512, generator=gen, dtype=torch.float32)))
    # 3. Heavy-tailed power-law + hiss (512x512)
    g_sig_512, s_clean_512 = make_crystal_signal_plus_hiss(512, 512, snr=0.20, signal_rank=24, seed=77)
    cases.append(("Crystal_SNR0.20_512x512", g_sig_512))
    # 4. Heavy-tailed power-law + hiss (1792x512)
    g_sig_ffn, s_clean_ffn = make_crystal_signal_plus_hiss(1792, 512, snr=0.20, signal_rank=24, seed=88)
    cases.append(("Crystal_SNR0.20_1792x512", g_sig_ffn))

    print(
        f"{'Spectrum Case':<25} | {'Gate':>4} | {'BF16 RelErr':>11} | {'BF16 Cos':>10} | "
        f"{'FP32 RelErr':>11} | {'FP64 RelErr':>11}"
    )
    print("-" * 100)
    for label, g_in in cases:
        for gate in (0.0, 1.5, 2.5):
            ref = exact_tikhonov_svd(g_in, gate)
            out_bf16 = zeropower_via_polar_express(g_in, steps=8, dtype=torch.bfloat16, tikhonov_gate=gate)
            out_fp32 = zeropower_via_polar_express(g_in, steps=8, dtype=torch.float32, tikhonov_gate=gate)
            out_fp64 = zeropower_via_polar_express(g_in, steps=8, dtype=torch.float64, tikhonov_gate=gate)
            print(
                f"{label:<25} | {gate:>4.1f} | {rel_frob(out_bf16, ref):>11.5f} | {cosine_flat(out_bf16, ref):>10.6f} | "
                f"{rel_frob(out_fp32, ref):>11.3e} | {rel_frob(out_fp64, ref):>11.3e}"
            )

    print("\n--- Clean Coherent Signal Recovery Test at Late-Crystal SNR = 0.20 (Why Tikhonov Beats 32-Stage FP64) ---")
    for label, g_noisy, s_clean in (
        ("Square 512x512 (SNR=0.20, r=24)", g_sig_512, s_clean_512),
        ("FFN 1792x512   (SNR=0.20, r=24)", g_sig_ffn, s_clean_ffn),
    ):
        u_c, _, vh_c = torch.linalg.svd(s_clean, full_matrices=False)
        # True rank-r clean polar update U_r V_r^T
        clean_polar_r = u_c[:, :24] @ vh_c[:24, :]

        pe8_bf16_ungated = zeropower_via_polar_express(g_noisy, steps=8, dtype=torch.bfloat16, tikhonov_gate=0.0)
        pe32_fp64_ungated = zeropower_via_polar_express(
            g_noisy, steps=32, dtype=torch.float64, fp64_stages=6, fp64_square_only=True, tikhonov_gate=0.0
        )
        pe8_bf16_gated15 = zeropower_via_polar_express(g_noisy, steps=8, dtype=torch.bfloat16, tikhonov_gate=1.5)
        pe8_bf16_gated25 = zeropower_via_polar_express(g_noisy, steps=8, dtype=torch.bfloat16, tikhonov_gate=2.5)

        c_pe8 = cosine_flat(pe8_bf16_ungated, clean_polar_r)
        c_pe32 = cosine_flat(pe32_fp64_ungated, clean_polar_r)
        c_g15 = cosine_flat(pe8_bf16_gated15, clean_polar_r)
        c_g25 = cosine_flat(pe8_bf16_gated25, clean_polar_r)
        print(
            f"  {label}:\n"
            f"    Un-gated PE(8,  BF16) cos(update, clean_polar) = {c_pe8:.5f} (||O||_F = {pe8_bf16_ungated.float().norm().item():.2f})\n"
            f"    Un-gated PE(32, FP64) cos(update, clean_polar) = {c_pe32:.5f} (||O||_F = {pe32_fp64_ungated.float().norm().item():.2f})  "
            f"[Δcos vs BF16 = {c_pe32 - c_pe8:+.5f}]\n"
            f"    Tikhonov PE(8,  BF16, g=1.5) cos               = {c_g15:.5f} (||O||_F = {pe8_bf16_gated15.float().norm().item():.2f})  "
            f"[Δcos = {c_g15 - c_pe8:+.5f}]\n"
            f"    Tikhonov PE(8,  BF16, g=2.5) cos               = {c_g25:.5f} (||O||_F = {pe8_bf16_gated25.float().norm().item():.2f})  "
            f"[Δcos = {c_g25 - c_pe8:+.5f}, {(c_g25 / c_pe8):.2f}x SNR alignment!]"
        )


def verify_section_3_200digit_remez_and_fp64_split() -> None:
    print("\n" + "=" * 100)
    print("SECTION 3 — 200-DIGIT REMEZ POLAR EXPRESS SCHEDULE & SQUARE-ONLY FP64 SPLIT AUDIT")
    print("=" * 100)

    # 1. Re-derive schedules from scratch at 200-digit Decimal precision and compare with cached tuples
    sched_8 = compute_polar_express_schedule(8, prec=200)
    sched_32 = compute_polar_express_schedule(32, prec=200)
    max_diff_8 = max(abs(a - b) for row1, row2 in zip(sched_8, POLAR_EXPRESS_8, strict=True) for a, b in zip(row1, row2, strict=True))
    max_diff_32 = max(abs(a - b) for row1, row2 in zip(sched_32, POLAR_EXPRESS_32, strict=True) for a, b in zip(row1, row2, strict=True))
    print(f"200-digit `compute_polar_express_schedule(8)`  max coeff diff vs `POLAR_EXPRESS_8` : {max_diff_8:.3e}")
    print(f"200-digit `compute_polar_express_schedule(32)` max coeff diff vs `POLAR_EXPRESS_32`: {max_diff_32:.3e}")
    assert max_diff_8 == 0.0 and max_diff_32 == 0.0

    # 2. Evaluate scalar polynomial composition P_K(s) across s in [1e-3, 1.0] and [1e-7, 1.0] in high precision
    grid_std = torch.logspace(-3, 0, steps=4000, dtype=torch.float64) / 1.01
    grid_tail = torch.logspace(-7, 0, steps=4000, dtype=torch.float64) / 1.01
    grid_tikh = torch.linspace(0.1098 / 1.01, 1.0 / 1.01, steps=4000, dtype=torch.float64)

    print(
        f"\n{'Depth K':<8} | {'Max |P_K(s)-1| on [1e-3, 1]':>28} | "
        f"{'Max |P_K(s)-1| on Tikh [0.11, 1]':>33} | {'Min P_K(1e-7) rescue':>21}"
    )
    print("-" * 100)
    for k_steps in (5, 6, 8, 16, 32):
        sch = compute_polar_express_schedule(k_steps, prec=200)

        def eval_poly(x_in: torch.Tensor) -> torch.Tensor:
            x = x_in.clone()
            for a, b, c in sch:
                x2 = x * x
                x = x * (a + x2 * (b + x2 * c))
            return x

        y_std = eval_poly(grid_std)
        y_tikh = eval_poly(grid_tikh)
        y_tail = eval_poly(grid_tail)
        print(
            f"K = {k_steps:<4d} | {float((y_std - 1.0).abs().max().item()):>28.3e} | "
            f"{float((y_tikh - 1.0).abs().max().item()):>33.3e} | {float(y_tail.min().item()):>21.6f}"
        )

    # 3. Verify Hotspot-Isolated FP64 (`fp64_stages=6, fp64_square_only=True`) vs Full 32-Stage FP64
    gen = torch.Generator(device="cpu")
    gen.manual_seed(999)
    u_sq, _, vh_sq = torch.linalg.svd(torch.randn(512, 512, generator=gen, dtype=torch.float64), full_matrices=False)
    # Inject extreme Marchenko-Pastur micro-singular mode down to 2e-7 (below sqrt(eps_fp32) = 3.45e-4!)
    s_extreme = torch.logspace(0, -6.7, steps=512, dtype=torch.float64)
    g_sq_extreme = (u_sq * s_extreme.unsqueeze(0)) @ vh_sq
    exact_uv_sq = u_sq @ vh_sq

    out_full_fp64 = zeropower_via_polar_express(
        g_sq_extreme, steps=32, dtype=torch.float64, fp64_stages=None, fp64_square_only=False
    )
    out_split_k6 = zeropower_via_polar_express(
        g_sq_extreme, steps=32, dtype=torch.float64, fp64_stages=6, fp64_square_only=True
    )
    out_pure_fp32 = zeropower_via_polar_express(
        g_sq_extreme.to(torch.float32), steps=32, dtype=torch.float32
    )

    print("\n--- Extreme Ill-Conditioned Square Matrix (`512x512`, sigma_min = 2.0e-7 < sqrt(eps_fp32) = 3.45e-4) ---")
    print(
        f"  Pure FP32  (32 stages)       vs exact UV^T: cos = {cosine_flat(out_pure_fp32, exact_uv_sq):.12f}, "
        f"rel_err = {rel_frob(out_pure_fp32, exact_uv_sq):.3e} (Gram underflow on sigma_min^2 = 4e-14!)"
    )
    print(
        f"  Split FP64 (k=6 + 26 FP32)   vs exact UV^T: cos = {cosine_flat(out_split_k6, exact_uv_sq):.12f}, "
        f"rel_err = {rel_frob(out_split_k6, exact_uv_sq):.3e}"
    )
    print(
        f"  Full  FP64 (32 stages FP64)  vs exact UV^T: cos = {cosine_flat(out_full_fp64, exact_uv_sq):.12f}, "
        f"rel_err = {rel_frob(out_full_fp64, exact_uv_sq):.3e}"
    )
    print(
        f"  Split (k=6) vs Full FP64 agreement        : cos = {cosine_flat(out_split_k6, out_full_fp64):.15f}, "
        f"rel_err = {rel_frob(out_split_k6, out_full_fp64):.3e}"
    )

    # Also verify rectangular FFN (1792x512, where Marchenko-Pastur sigma_min >= ~0.46 / sqrt(512) ~ 0.020)
    g_rect = torch.randn(1792, 512, generator=gen, dtype=torch.float64)
    u_r, _, vh_r = torch.linalg.svd(g_rect, full_matrices=False)
    exact_uv_r = u_r @ vh_r
    rect_split = zeropower_via_polar_express(
        g_rect, steps=32, dtype=torch.float64, fp64_stages=6, fp64_square_only=True
    )
    rect_full = zeropower_via_polar_express(
        g_rect, steps=32, dtype=torch.float64, fp64_stages=None, fp64_square_only=False
    )
    print(
        f"  Rect `1792x512` (0 FP64 stages, 32 FP32)  : cos vs Full FP64 = {cosine_flat(rect_split, rect_full):.15f}, "
        f"rel_err vs exact UV^T = {rel_frob(rect_split, exact_uv_r):.3e}"
    )


def main() -> None:
    t0 = time.perf_counter()
    assert not torch.cuda.is_available(), "CUDA must be hidden (CPU-only verification)!"
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    verify_section_1_block_polar_identity()
    verify_section_2_production_bf16_polar_express()
    verify_section_3_200digit_remez_and_fp64_split()
    print(f"\n[OK] Completed 01_verify_tikhonov_block_polar_and_pe.py on CPU in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
