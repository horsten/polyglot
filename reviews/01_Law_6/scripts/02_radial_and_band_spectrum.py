"""02_radial_and_band_spectrum.py — Exact discrete radial recurrence, survival horizon & 4-band angular spectrum.

Verifies Law 6.1 and Law 6.3 across all 13 augmented runs and sweeps power-law schedules
`wsd_power(p)` for `p in [0.80, 2.00]` under `coupled_lr(0.35)` at `T = 120,000`.

Also prints the exact single-step vs. momentum-coherent step-norm decomposition (`C_0` vs `C_eff`).

Usage (CPU-only, <1s):
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python reviews/01_Law_6/scripts/02_radial_and_band_spectrum.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from polyglot.config import OptimConfig, load_config
from polyglot.optim.scheduler import LRSchedule

MEASURED_FFNIN_BEST: dict[str, tuple[int, float]] = {
    "s0_d2z_anchor": (60000, 59.5),
    "s1_isoradius_wd": (60000, 136.4),
    "s2_quad_lr": (59000, 53.0),
    "s3_stiff_hoop": (60000, 39.4),
    "s4_hot_ram_iso": (60000, 50.8),
    "s5_fast_adamw": (60000, 59.6),
    "s6_slow_adamw": (60000, 59.6),
    "augmented_d2z_60m": (120000, 51.4),
    "augmented_wsd50_60m": (120000, 61.0),
    "flagship_synth_120k": (120000, 45.3),
    "flagship_tempered_120k": (120000, 81.3),
    "flagship_hybrid_120k": (59000, 92.3),
    "flagship_hybrid_200k": (129000, 77.6),
}

STEPS_PER_EPOCH = 38226.0
C_EFF_FFNIN = 240.0
C_SINGLE_FFNIN = math.sqrt(3.5) * math.sqrt(512.0)  # spectral scale sqrt(1792/512) * ||O||_F = sqrt(1792) = 42.332


def integrate_schedule(o: OptimConfig, T: int, stop_step: int | None = None) -> dict[str, object]:
    horizon = T if stop_step is None else min(T, stop_step)
    sch = LRSchedule(o, T)
    lrs = np.zeros(horizon, dtype=np.float64)
    wds = np.zeros(horizon, dtype=np.float64)
    radii = np.zeros(horizon, dtype=np.float64)
    dth_deg = np.zeros(horizon, dtype=np.float64)

    R2 = 1.0  # Normalized R_0 / C_eff = 1.0
    for s in range(horizon):
        m = sch.multiplier(s)
        lr_s = o.muon_lr * m
        if o.muon_wd_schedule == "coupled_lr":
            wd_m = o.muon_wd_min_ratio + (1.0 - o.muon_wd_min_ratio) * m
        else:
            wd_m = 1.0
        wd_s = o.muon_weight_decay * wd_m
        R_now = math.sqrt(R2)
        lrs[s] = lr_s
        wds[s] = wd_s
        radii[s] = R_now
        dth_deg[s] = math.degrees(lr_s / R_now)
        R2 = ((1.0 - lr_s * wd_s) ** 2) * R2 + (lr_s ** 2)

    R_end = math.sqrt(R2)
    eta_lam = lrs * wds
    rem_decay = np.cumsum(eta_lam[::-1])[::-1]
    surv = np.exp(-rem_decay)

    s_01 = int(np.searchsorted(surv, 0.01))
    s_10 = int(np.searchsorted(surv, 0.10))
    s_50 = int(np.searchsorted(surv, 0.50))
    dth_rad = np.radians(dth_deg)

    mask_hot = dth_deg > 1.15
    mask_mid = (dth_deg <= 1.15) & (dth_deg > 0.55)
    mask_fine = (dth_deg <= 0.55) & (dth_deg > 0.15)
    mask_quench = dth_deg <= 0.15

    return {
        "horizon": horizon,
        "T": T,
        "R_end": R_end,
        "int_lr": float(np.sum(lrs)),
        "int_eta_lam": float(np.sum(eta_lam)),
        "theta_tot": float(np.sum(dth_rad)),
        "s_01": s_01,
        "s_10": s_10,
        "s_50": s_50,
        "span_10_steps": horizon - s_10,
        "span_10_ep": (horizon - s_10) / STEPS_PER_EPOCH,
        "steps_bands": (
            int(np.sum(mask_hot)),
            int(np.sum(mask_mid)),
            int(np.sum(mask_fine)),
            int(np.sum(mask_quench)),
        ),
        "rad_bands": (
            float(np.sum(dth_rad[mask_hot])),
            float(np.sum(dth_rad[mask_mid])),
            float(np.sum(dth_rad[mask_fine])),
            float(np.sum(dth_rad[mask_quench])),
        ),
    }


def main() -> None:
    print("=== 0. SINGLE-STEP ORTHOGONAL NORM vs. MOMENTUM-COHERENT EFFECTIVE DIFFUSION CONSTANT ===")
    ratio = C_EFF_FFNIN / C_SINGLE_FFNIN
    kappa = ratio * ratio
    rho_implied = (kappa - 1.0) / (kappa + 1.0)
    print(
        f"  FFNin (1792x512): single-step C_0 = sqrt(3.5)*sqrt(512) = {C_SINGLE_FFNIN:.3f} | "
        f"empirical C_eff = {C_EFF_FFNIN:.1f} ({ratio:.2f}x)"
    )
    print(
        f"  Implied Green-Kubo autocorrelation factor kappa = (C_eff/C_0)^2 = {kappa:.2f} "
        f"-> AR(1) rho_eff = {rho_implied:.4f} (vs. Muon momentum mu = 0.9500)\n"
    )

    print("=== 1. ZERO-PARAMETER RADIAL RECURRENCE vs. MEASURED `best.pt` FFNin FROBENIUS NORMS ===")
    print(
        f"{'Run':24s} | {'Step':>7s} | {'R_t/C':>6s} | {'Pred FFNin':>10s} | "
        f"{'Meas FFNin':>10s} | {'Rel Err':>8s} | {'∫η dt':>7s} | {'∫ηλ dt':>6s} | {'Best NLL':>8s}"
    )
    print("-" * 108)
    rel_errs = []
    for r, (ckpt_step, meas_ffn) in MEASURED_FFNIN_BEST.items():
        run_dir = Path("checkpoints") / r
        cfg = load_config(run_dir / "config.yaml")
        evs = [
            float(json.loads(line)["val_loss"])
            for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if json.loads(line).get("type") == "eval"
        ]
        res = integrate_schedule(cfg.optim, cfg.training.max_steps, stop_step=ckpt_step)
        pred_ffn = C_EFF_FFNIN * float(res["R_end"])
        rel_err = 100.0 * (pred_ffn - meas_ffn) / meas_ffn
        rel_errs.append(abs(rel_err))
        print(
            f"{r:24s} | {ckpt_step:7,d} | {float(res['R_end']):6.3f} | {pred_ffn:10.1f} | "
            f"{meas_ffn:10.1f} | {rel_err:+7.2f}% | {float(res['int_lr']):7.1f} | "
            f"{float(res['int_eta_lam']):6.2f} | {min(evs):8.4f}"
        )
    print(f"Mean |Rel Err| across all {len(rel_errs)} runs: {sum(rel_errs)/len(rel_errs):.2f}% (max {max(rel_errs):.2f}%)\n")

    print("=== 2. FULL-HORIZON SURVIVAL WINDOW & 4-BAND ANGULAR SPECTRUM (Table in Law 6.3) ===")
    table_runs = [
        "augmented_wsd50_60m",
        "augmented_d2z_60m",
        "s0_d2z_anchor",
        "s2_quad_lr",
        "s5_fast_adamw",
        "flagship_synth_120k",
        "flagship_tempered_120k",
        "flagship_hybrid_120k",
        "flagship_hybrid_200k",
    ]
    for r in table_runs:
        cfg = load_config(Path("checkpoints") / r / "config.yaml")
        res = integrate_schedule(cfg.optim, cfg.training.max_steps, stop_step=None)
        sb = res["steps_bands"]
        rb = res["rad_bands"]
        print(
            f"{r:24s} (T={int(res['T']):6,d}) | 10% surv span={int(res['span_10_steps'])//1000:3d}k "
            f"({float(res['span_10_ep']):.2f} ep) | "
            f"Steps[Hot/Mid/Fine/Q]={sb[0]/1000:5.1f}k / {sb[1]/1000:5.1f}k / {sb[2]/1000:5.1f}k / {sb[3]/1000:4.1f}k | "
            f"Rad={rb[0]:6.0f} / {rb[1]:5.0f} / {rb[2]:5.0f} / {rb[3]:4.1f}"
        )

    cfg_lin_temp = load_config(Path("configs/flagship_linear_tempered_120k.yaml"))
    res_lt = integrate_schedule(cfg_lin_temp.optim, cfg_lin_temp.training.max_steps)
    sb_lt, rb_lt = res_lt["steps_bands"], res_lt["rad_bands"]
    print(
        f"{'linear_tempered_120k*':24s} (T={int(res_lt['T']):6,d}) | 10% surv span={int(res_lt['span_10_steps'])//1000:3d}k "
        f"({float(res_lt['span_10_ep']):.2f} ep) | "
        f"Steps[Hot/Mid/Fine/Q]={sb_lt[0]/1000:5.1f}k / {sb_lt[1]/1000:5.1f}k / {sb_lt[2]/1000:5.1f}k / {sb_lt[3]/1000:4.1f}k | "
        f"Rad={rb_lt[0]:6.0f} / {rb_lt[1]:5.0f} / {rb_lt[2]:5.0f} / {rb_lt[3]:4.1f}\n"
    )

    print("=== 3. VARIATIONAL 4-BAND SCAN OVER `wsd_power(p)` WITH `coupled_lr(0.35)` AT T=120,000 ===")
    for p_exp in [0.80, 1.00, 1.15, 1.25, 1.35, 1.50, 1.75, 2.00]:
        o = OptimConfig(
            muon_lr=0.0175,
            muon_weight_decay=0.025,
            muon_wd_schedule="coupled_lr",
            muon_wd_min_ratio=0.35,
            adamw_lr=0.0015,
            adamw_weight_decay=0.025,
            scheduler="wsd_power",
            wsd_power=p_exp,
            warmup_steps=2000,
            decay_ratio=1.0,
            min_lr_ratio=0.0,
        )
        res = integrate_schedule(o, 120000)
        sb, rb = res["steps_bands"], res["rad_bands"]
        print(
            f"  p={p_exp:4.2f} | ∫η={float(res['int_lr']):6.1f} | R_end={float(res['R_end']):.3f} "
            f"(FFNin~{C_EFF_FFNIN*float(res['R_end']):4.1f}) | surv10%={float(res['span_10_ep']):.2f}ep "
            f"({int(res['span_10_steps'])//1000:2d}k) | "
            f"Steps={sb[0]//1000:2d}k/{sb[1]//1000:2d}k/{sb[2]//1000:2d}k/{sb[3]//1000:2d}k | "
            f"Rad={rb[0]:5.0f}/{rb[1]:4.0f}/{rb[2]:4.0f}/{rb[3]:4.1f}"
        )


if __name__ == "__main__":
    main()
