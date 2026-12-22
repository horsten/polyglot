"""03_two_state_coupled_regression.py — Local two-state odometer + thermal jitter decomposition & out-of-family failure test.

1. Reproduces the R^2 = 0.9964 (`RMSE = 0.0091` NLL) OLS decomposition across all 248 post-10k
   checkpoints of the 3 coupled-WD fast-AdamW runs (`flagship_tempered_120k`, `flagship_hybrid_120k`,
   `flagship_hybrid_200k`):
       L_val(t) ≈ c_0 - a*ln(∫_0^t η ds) - b*ln(t) + c_1*sqrt(η_t) + c_2*η_t
2. Explicitly stress-tests this naive unweighted-odometer formula out-of-family on `augmented_wsd50_60m`,
   `augmented_d2z_60m`, `s0_d2z_anchor`, `s2_quad_lr`, and `s5_fast_adamw` to demonstrate WHY unweighted
   `∫η dt` fails when weight-decay forgetting and hot plateaus vary.

Usage (CPU-only, <1s):
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python reviews/01_Law_6/scripts/03_two_state_coupled_regression.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from polyglot.config import load_config
from polyglot.optim.scheduler import LRSchedule

COUPLED_FAMILY = [
    "flagship_tempered_120k",
    "flagship_hybrid_120k",
    "flagship_hybrid_200k",
]

OUT_OF_FAMILY = [
    "augmented_wsd50_60m",
    "augmented_d2z_60m",
    "flagship_synth_120k",
    "s5_fast_adamw",
    "s2_quad_lr",
    "s0_d2z_anchor",
]


def extract_features(run_name: str, min_step: int = 10000) -> list[tuple[int, float, np.ndarray]]:
    p = Path("checkpoints") / run_name
    cfg = load_config(p / "config.yaml")
    o = cfg.optim
    T = cfg.training.max_steps
    sch = LRSchedule(o, T)

    evs: dict[int, float] = {}
    for line in (p / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("type") == "eval" and int(row["step"]) >= min_step:
            evs[int(row["step"])] = float(row["val_loss"])

    S_euc = 0.0
    rows: list[tuple[int, float, np.ndarray]] = []
    max_s = max(evs) if evs else 0
    for s in range(max_s):
        lr_s = o.muon_lr * sch.multiplier(s)
        S_euc += lr_s
        step1 = s + 1
        if step1 in evs:
            feat = np.array(
                [1.0, math.log(max(1e-9, S_euc)), math.log(float(step1)), math.sqrt(max(0.0, lr_s)), lr_s],
                dtype=np.float64,
            )
            rows.append((step1, evs[step1], feat))
    return rows


def main() -> None:
    X_list, y_list, meta = [], [], []
    for r in COUPLED_FAMILY:
        for s, vl, feat in extract_features(r, min_step=10000):
            X_list.append(feat)
            y_list.append(vl)
            meta.append((r, s))

    X = np.array(X_list)
    y = np.array(y_list)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    r2 = 1.0 - float(np.sum((y - pred) ** 2) / np.sum((y - np.mean(y)) ** 2))

    print(f"=== 1. WITHIN-FAMILY TWO-STATE OLS FIT ({len(y)} checkpoints >= 10k across {COUPLED_FAMILY}) ===")
    print(f"  R^2 = {r2:.5f} | RMSE = {rmse:.4f} NLL")
    print(
        f"  L_val(t) ≈ {coef[0]:.4f} {coef[1]:+.4f}*ln(∫η ds) {coef[2]:+.4f}*ln(t) "
        f"{coef[3]:+.4f}*sqrt(η_t) {coef[4]:+.4f}*η_t"
    )
    peak_thermal = coef[3] * math.sqrt(0.0175) + coef[4] * 0.0175
    knee_lr = 0.0175 * 0.22
    knee_thermal = coef[3] * math.sqrt(knee_lr) + coef[4] * knee_lr
    print(
        f"  Implied peak thermal elevation @ η=0.0175: +{peak_thermal:.3f} NLL | "
        f"@ 22% knee (η={knee_lr:.5f}): +{knee_thermal:.3f} NLL "
        f"({100.0*(peak_thermal - knee_thermal)/peak_thermal:.1f}% cashed in by knee!)\n"
    )

    for r in COUPLED_FAMILY:
        r_pts = [(s, y[i], pred[i]) for i, (rn, s) in enumerate(meta) if rn == r]
        s_end, y_end, p_end = r_pts[-1]
        r_rmse = math.sqrt(sum((yi - pi) ** 2 for _, yi, pi in r_pts) / len(r_pts))
        print(f"  {r:24s} (N={len(r_pts):3d}, RMSE={r_rmse:.4f}) | last s={s_end:7,d}: actual={y_end:.4f} vs pred={p_end:.4f}")

    print("\n=== 2. OUT-OF-FAMILY STRESS TEST (Demonstrating failure of naive unweighted `∫η dt`!) ===")
    print("  Note: `wsd50` has larger `∫η dt` (1,557.5) than `d2z` (1,050.0), and `s0` (525.0) > `s2` (354.4).")
    print("  A naive unweighted odometer wrongly predicts `wsd50 < d2z` and `s0 < s2`:")
    for r in OUT_OF_FAMILY:
        pts = extract_features(r, min_step=10000)
        s_end, y_end, feat_end = pts[-1]
        p_end = float(feat_end @ coef)
        print(
            f"  {r:24s} @ s={s_end:7,d} (∫η={math.exp(feat_end[1]):6.1f}): "
            f"actual={y_end:.4f} | naive-2state-pred={p_end:.4f} (err={p_end - y_end:+.4f})"
        )


if __name__ == "__main__":
    main()
