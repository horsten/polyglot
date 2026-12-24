"""Reviewer scratch audit (CPU-only, mmap): Is the ~30-point Stable-Rank gap Marchenko-Pastur bulk removal
or signal-spike erosion? Gavish-Donoho (2014) median-based optimal hard threshold per matrix.

Run: CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python <this file>
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(8)
ROOT = Path("/home/th/src/polyglot/checkpoints")
RUNS = [
    "evergreen_neocortex_60k",
    "evergreen_carnot_ls0_v3",
    "evergreen_carnot_trainmon_ls0_v3",
    "flagship_evergreen_gold_v3",
    "evergreen_carnot_passive_ema_v3",
    "evergreen_carnot_unpinched_v3",
    "s5_fast_adamw",
    "flagship_tempered_200k",
    "flagship_neocortex_350k",
]


def mp_median(beta: float, n_grid: int = 20001) -> float:
    """Median of the Marchenko-Pastur law (variance 1, aspect beta<=1) for eigenvalues of X^T X / m."""
    lo, hi = (1 - math.sqrt(beta)) ** 2, (1 + math.sqrt(beta)) ** 2
    x = np.linspace(lo, hi, n_grid)
    dens = np.sqrt(np.maximum((hi - x) * (x - lo), 0)) / (2 * math.pi * beta * np.maximum(x, 1e-12))
    cdf = np.cumsum(dens) * (x[1] - x[0])
    cdf /= cdf[-1]
    return float(x[np.searchsorted(cdf, 0.5)])


def gd_omega(beta: float) -> float:
    return 0.56 * beta**3 - 0.95 * beta**2 + 1.82 * beta + 1.43


print(f"{'run':34} | {'step':>7} | {'#mat':>4} | {'spikes/mat (all)':>16} | {'QK':>5} {'VO':>5} {'In':>5} {'Dn':>5} | "
      f"{'spike E%':>8} | {'||W||^2 spike':>13} {'||W||^2 bulk':>12} | {'bulk sigma_hat':>14}")
t0 = time.perf_counter()
for run in RUNS:
    ck = ROOT / run / "best.pt"
    if not ck.exists():
        continue
    raw = torch.load(ck, map_location="cpu", weights_only=False, mmap=True)
    sd = {k.removeprefix("_orig_mod."): v for k, v in raw["model_state_dict"].items()}
    step = int(raw.get("step", 0))
    fam = {"qk": [], "vo": [], "in": [], "dn": []}
    spikes_all, e_spike, e_bulk, sig = [], 0.0, 0.0, []
    for name, w in sd.items():
        if w.ndim != 2 or "embedding" in name or "lm_head" in name:
            continue
        w = w.detach().double()
        m, n = max(w.shape), min(w.shape)
        beta = n / m
        s = torch.linalg.svdvals(w).numpy()
        thr = gd_omega(beta) * float(np.median(s))
        k = int((s > thr).sum())
        # noise sigma from median: median(s)^2 = m * sigma^2 * mp_median(beta)
        sigma_hat = float(np.median(s)) / math.sqrt(m * mp_median(beta))
        sig.append(sigma_hat)
        spikes_all.append(k)
        e_spike += float((s[:k] ** 2).sum())
        e_bulk += float((s[k:] ** 2).sum())
        for key, toks in (("qk", ("q_proj", "k_proj")), ("vo", ("v_proj", "o_proj")), ("in", ("w_gate", "w_up", "w_in")), ("dn", ("w_down", "w_out"))):
            if any(t in name for t in toks):
                fam[key].append(k)
    def mean(v):
        return sum(v) / max(1, len(v))
    print(f"{run:34} | {step:7,d} | {len(spikes_all):4d} | {mean(spikes_all):16.1f} | {mean(fam['qk']):5.1f} {mean(fam['vo']):5.1f} "
          f"{mean(fam['in']):5.1f} {mean(fam['dn']):5.1f} | {100*e_spike/(e_spike+e_bulk):7.1f}% | {e_spike:13.0f} {e_bulk:12.0f} | {mean(sig):14.5f}")
    del sd, raw
print(f"[done in {time.perf_counter()-t0:.1f}s]")
