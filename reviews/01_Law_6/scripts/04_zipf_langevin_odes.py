"""04_zipf_langevin_odes.py — Global 1,050-checkpoint NNLS ODE comparison & leave-one-run-out diagnostics.

Compares BOTH global ODE models analyzed during the Law 6 deep-dive across all 13 augmented runs
(1,050 evaluation checkpoints with `step >= 3,000`):

  - Model A (Pure Independent-Mode Zipf-Langevin Learning-vs-Forgetting ODE):
      Each Zipfian frequency tier `f_k` learns at rate `alpha * f_k * dtheta_t` toward `0` and
      decays via weight-decay forgetting `beta * eta_t * lambda_t`.
      Global fit: R^2 = 0.99030, RMSE = 0.0237 NLL.
      Crucial failure mode exposed here: predicts `wsd_hybrid(0.36, 0.22)` reaches `1.3813` at 120k!

  - Model B (Cascaded Hierarchical Zipf-Langevin ODE):
      Conditions Zipfian feature learning on upstream hidden-subspace alignment
      `u(t) = 1 - exp(-Theta(t) / Theta_0)` (`Theta_0 = 900 rad` coupling + `350 rad` direct mode).
      Global fit: R^2 = 0.99143, RMSE = 0.0222 NLL.
      Fixes `wsd_hybrid` over-optimism (`1.4287` at 120k) and shifts `q_LR*` to `~1.00-1.10`,
      while still leaving `-0.05` to `-0.09` endpoint optimism on constant-WD `s0`/`d2z`/`wsd50`.

  - Diagnostic 3 (Endgame-Only `step >= 30,000` & Leave-One-Run-Out Cross-Validation):
      Quantifies how much early steep loss descent (`3k..30k`, `val_nll ~ 2.8 -> 1.8`) dominates
      unweighted all-checkpoint NNLS versus endgame (`>= 30k`) residuals.

Usage (CPU-only, ~12s):
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python reviews/01_Law_6/scripts/04_zipf_langevin_odes.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from polyglot.config import OptimConfig, load_config
from polyglot.optim.scheduler import LRSchedule

RUNS = [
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


def nnls_np(A: np.ndarray, b: np.ndarray, iters: int = 6000) -> np.ndarray:
    """Coordinate-descent Non-Negative Least Squares (`min_{x >= 0} ||Ax - b||_2^2`)."""
    ATA = A.T @ A
    ATb = A.T @ b
    x = np.zeros(A.shape[1], dtype=np.float64)
    diag = np.maximum(1e-12, np.diag(ATA))
    for _ in range(iters):
        x_old = x.copy()
        for j in range(len(x)):
            r_j = ATb[j] - (ATA[j] @ x - ATA[j, j] * x[j])
            x[j] = max(0.0, r_j / diag[j])
        if np.max(np.abs(x - x_old)) < 1e-12:
            break
    return x


def load_all_runs(min_step: int = 3000) -> list[tuple[str, OptimConfig, int, dict[int, float]]]:
    all_data = []
    for r in RUNS:
        p = Path("checkpoints") / r
        cfg = load_config(p / "config.yaml")
        evs: dict[int, float] = {}
        for line in (p / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("type") == "eval" and int(row["step"]) >= min_step:
                evs[int(row["step"])] = float(row["val_loss"])
        all_data.append((r, cfg.optim, cfg.training.max_steps, evs))
    return all_data


FREQS_A = np.geomspace(2.0e-5, 4.0e-2, 12)
ADAM_FREQS_A = np.geomspace(5.0e-5, 2.0e-2, 5)


def simulate_model_a(
    o: OptimConfig,
    T: int,
    want_steps: set[int],
    alpha: float = 35.0,
    beta: float = 0.4,
    dt_block: int = 50,
) -> dict[int, np.ndarray]:
    """Model A: Pure Independent-Mode Zipf-Langevin Learning-vs-Forgetting ODE."""
    sch = LRSchedule(o, T)
    e = np.ones(len(FREQS_A), dtype=np.float64)
    e_adam = np.ones(len(ADAM_FREQS_A), dtype=np.float64)
    R2 = 1.0
    scar = 0.0
    dth_crit = math.radians(1.75)
    out: dict[int, np.ndarray] = {}

    for s0 in range(0, T, dt_block):
        dt = min(dt_block, T - s0)
        m = sch.multiplier(s0 + dt // 2)
        lr_s = o.muon_lr * m
        wd_s = (
            o.muon_weight_decay * (o.muon_wd_min_ratio + (1.0 - o.muon_wd_min_ratio) * m)
            if o.muon_wd_schedule == "coupled_lr"
            else o.muon_weight_decay
        )
        R = math.sqrt(R2)
        dth = lr_s / R
        if dth > dth_crit:
            scar += dt * ((dth - dth_crit) ** 2)

        learn = alpha * FREQS_A * dth
        forget = beta * (lr_s * wd_s)
        rate = learn + forget
        decay = np.exp(-rate * dt)
        eq_err = forget / np.maximum(1e-15, rate)
        e = decay * e + (1.0 - decay) * eq_err

        alr = o.adamw_lr * m
        awd = o.adamw_weight_decay
        alearn = 250.0 * ADAM_FREQS_A * alr
        aforget = alr * awd
        arate = alearn + aforget
        adecay = np.exp(-arate * dt)
        e_adam = adecay * e_adam + (1.0 - adecay) * (aforget / np.maximum(1e-15, arate))

        q = (1.0 - lr_s * wd_s) ** 2
        if abs(1.0 - q) > 1e-12:
            q_dt = q ** dt
            R2 = q_dt * R2 + (lr_s ** 2) * (1.0 - q_dt) / (1.0 - q)
        else:
            R2 = R2 + dt * (lr_s ** 2)

        step1 = s0 + dt
        if step1 in want_steps:
            R_now = math.sqrt(R2)
            dth_now = lr_s / R_now
            out[step1] = np.concatenate(
                [
                    [1.0],
                    e,
                    e_adam,
                    [math.sqrt(max(0.0, dth_now)), dth_now, scar, max(0.0, 0.23 - R_now), max(0.0, R_now - 0.45)],
                ]
            )
    return out


FREQS_B = np.geomspace(2.0e-5, 4.0e-2, 10)
ADAM_FREQS_B = np.geomspace(5.0e-5, 2.0e-2, 4)
UPSTREAM_SCALES = np.array([1.0 / 350.0, 1.0 / 900.0, 1.0 / 2200.0])


def simulate_model_b(
    o: OptimConfig,
    T: int,
    want_steps: set[int],
    alpha: float = 30.0,
    beta: float = 0.45,
    dt_block: int = 50,
) -> dict[int, np.ndarray]:
    """Model B: Cascaded Hierarchical Zipf-Langevin ODE with upstream subspace alignment u(t)."""
    sch = LRSchedule(o, T)
    u_err = np.ones(len(UPSTREAM_SCALES), dtype=np.float64)
    e = np.ones(len(FREQS_B), dtype=np.float64)
    e_adam = np.ones(len(ADAM_FREQS_B), dtype=np.float64)
    R2 = 1.0
    scar = 0.0
    dth_crit = math.radians(1.75)
    out: dict[int, np.ndarray] = {}

    for s0 in range(0, T, dt_block):
        dt = min(dt_block, T - s0)
        m = sch.multiplier(s0 + dt // 2)
        lr_s = o.muon_lr * m
        wd_s = (
            o.muon_weight_decay * (o.muon_wd_min_ratio + (1.0 - o.muon_wd_min_ratio) * m)
            if o.muon_wd_schedule == "coupled_lr"
            else o.muon_weight_decay
        )
        R = math.sqrt(R2)
        dth = lr_s / R
        if dth > dth_crit:
            scar += dt * ((dth - dth_crit) ** 2)

        u_err *= np.exp(-UPSTREAM_SCALES * (dth * dt))
        learn = alpha * FREQS_B * dth
        forget = beta * (lr_s * wd_s)
        rate = learn + forget
        decay = np.exp(-rate * dt)
        eq_err = (forget + learn * u_err[1]) / np.maximum(1e-15, rate)
        e = decay * e + (1.0 - decay) * eq_err

        alr = o.adamw_lr * m
        awd = o.adamw_weight_decay
        alearn = 250.0 * ADAM_FREQS_B * alr
        aforget = alr * awd
        arate = alearn + aforget
        adecay = np.exp(-arate * dt)
        e_adam = adecay * e_adam + (1.0 - adecay) * (aforget / np.maximum(1e-15, arate))

        q = (1.0 - lr_s * wd_s) ** 2
        if abs(1.0 - q) > 1e-12:
            q_dt = q ** dt
            R2 = q_dt * R2 + (lr_s ** 2) * (1.0 - q_dt) / (1.0 - q)
        else:
            R2 = R2 + dt * (lr_s ** 2)

        step1 = s0 + dt
        if step1 in want_steps:
            R_now = math.sqrt(R2)
            dth_now = lr_s / R_now
            out[step1] = np.concatenate(
                [
                    [1.0],
                    u_err,
                    e,
                    e_adam,
                    [math.sqrt(max(0.0, dth_now)), dth_now, scar, max(0.0, 0.23 - R_now), max(0.0, R_now - 0.45)],
                ]
            )
    return out


VARIATIONAL_CANDIDATES_120K = [
    ("wsd50 plateau (dr=0.50)", "wsd_linear", 1.00, 0.50, 0.36, 0.22),
    ("wsd25 plateau (dr=0.75)", "wsd_linear", 1.00, 0.75, 0.36, 0.22),
    ("wsd_power p=0.75 (concave)", "wsd_power", 0.75, 1.00, 0.36, 0.22),
    ("wsd_power p=0.90", "wsd_power", 0.90, 1.00, 0.36, 0.22),
    ("wsd_linear p=1.00 [linear_tempered]", "wsd_linear", 1.00, 1.00, 0.36, 0.22),
    ("wsd_power p=1.10", "wsd_power", 1.10, 1.00, 0.36, 0.22),
    ("wsd_power p=1.20", "wsd_power", 1.20, 1.00, 0.36, 0.22),
    ("wsd_power p=1.35", "wsd_power", 1.35, 1.00, 0.36, 0.22),
    ("wsd_power p=1.50 [tempered_120k]", "wsd_power", 1.50, 1.00, 0.36, 0.22),
    ("wsd_power p=1.65", "wsd_power", 1.65, 1.00, 0.36, 0.22),
    ("wsd_quad  p=2.00", "wsd_quad", 2.00, 1.00, 0.36, 0.22),
    ("wsd_hybrid (0.36, 0.22) [hybrid_120k]", "wsd_hybrid", 1.50, 1.00, 0.36, 0.22),
]


def evaluate_model(label: str, sim_fn, all_data) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[str, int]]]:
    rows_X, rows_y, tags = [], [], []
    for r, o, T, evs in all_data:
        sim = sim_fn(o, T, set(evs.keys()))
        for s in sorted(evs):
            rows_X.append(sim[s])
            rows_y.append(evs[s])
            tags.append((r, s))
    X = np.array(rows_X)
    y = np.array(rows_y)
    w = nnls_np(X, y)
    pred = X @ w

    rmse_all = float(np.sqrt(np.mean((y - pred) ** 2)))
    r2_all = 1.0 - float(np.sum((y - pred) ** 2) / np.sum((y - np.mean(y)) ** 2))

    endgame_mask = np.array([s >= 30000 for _, s in tags])
    rmse_endgame = float(np.sqrt(np.mean((y[endgame_mask] - pred[endgame_mask]) ** 2)))

    # Leave-one-run-out cross-validation on terminal checkpoints!
    loro_errs = []
    for hold_r, _, _, hold_evs in all_data:
        tr_mask = np.array([rn != hold_r for rn, _ in tags])
        w_cv = nnls_np(X[tr_mask], y[tr_mask])
        last_s = max(hold_evs)
        idx = tags.index((hold_r, last_s))
        loro_errs.append((hold_r, last_s, float(y[idx]), float(X[idx] @ w_cv)))
    loro_rmse = math.sqrt(sum((a - p) ** 2 for _, _, a, p in loro_errs) / len(loro_errs))

    print(f"=== {label} ===")
    print(
        f"  All {len(y)} checkpoints (>=3k): R^2 = {r2_all:.5f} | RMSE = {rmse_all:.4f} NLL | "
        f"Endgame (>=30k, N={int(np.sum(endgame_mask))}) RMSE = {rmse_endgame:.4f} | "
        f"Leave-One-Run-Out Endpoint RMSE = {loro_rmse:.4f} NLL"
    )
    print(f"  Non-zero NNLS parameters: {int(np.sum(w > 1e-5))} / {len(w)}")
    print(f"  {'Run':24s} | {'Step':>7s} | {'Actual':>7s} | {'In-Sample':>9s} | {'In-Err':>8s} | {'LORO-CV':>8s} | {'CV-Err':>8s}")
    for (r, ls, act, cv_p) in loro_errs:
        idx = tags.index((r, ls))
        ins_p = float(pred[idx])
        print(
            f"  {r:24s} | {ls:7,d} | {act:7.4f} | {ins_p:9.4f} | {ins_p - act:+8.4f} | "
            f"{cv_p:8.4f} | {cv_p - act:+8.4f}"
        )
    print()
    return w, X, y, tags


def main() -> None:
    all_data = load_all_runs(min_step=3000)
    w_a, _, _, _ = evaluate_model("MODEL A: Pure Independent-Mode Zipf-Langevin ODE (alpha=35.0, beta=0.40)", simulate_model_a, all_data)
    w_b, _, _, _ = evaluate_model("MODEL B: Cascaded Hierarchical Zipf-Langevin ODE (alpha=30.0, beta=0.45)", simulate_model_b, all_data)

    print("=== SIDE-BY-SIDE VARIATIONAL PREDICTIONS AT T=120,000 (coupled_lr=0.35, adamw=1.5e-3) ===")
    print(f"  {'Schedule Candidate':40s} | {'Model A (Indep)':>15s} | {'Model B (Cascaded)':>18s} | {'Disagreement':>12s}")
    print("  " + "-" * 94)
    for label, sched, p_exp, dr, kr, klr in VARIATIONAL_CANDIDATES_120K:
        o_t = OptimConfig(
            muon_lr=0.0175,
            muon_weight_decay=0.025,
            muon_wd_schedule="coupled_lr",
            muon_wd_min_ratio=0.35,
            adamw_lr=0.0015,
            adamw_weight_decay=0.025,
            scheduler=sched,
            wsd_power=p_exp,
            hybrid_knee_ratio=kr,
            hybrid_knee_lr_ratio=klr,
            warmup_steps=2000,
            decay_ratio=dr,
            min_lr_ratio=0.0,
        )
        pa = float(simulate_model_a(o_t, 120000, {120000})[120000] @ w_a)
        pb = float(simulate_model_b(o_t, 120000, {120000})[120000] @ w_b)
        print(f"  {label:40s} | {pa:15.4f} | {pb:18.4f} | {pb - pa:+12.4f}")


if __name__ == "__main__":
    main()
