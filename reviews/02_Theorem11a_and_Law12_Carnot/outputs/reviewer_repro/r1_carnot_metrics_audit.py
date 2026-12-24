"""Reviewer scratch audit (CPU-only, read-only): Carnot controller dynamics, noise floor, monitor parity.

Run: CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python <this file>
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/home/th/src/polyglot/checkpoints")
RUNS = {
    "PR05_E1": "evergreen_carnot_v3",
    "PR08_ls0": "evergreen_carnot_ls0_v3",
    "PR10_tmon": "evergreen_carnot_trainmon_ls0_v3",
    "PR11_gold": "flagship_evergreen_gold_v3",
    "PR12_pema": "evergreen_carnot_passive_ema_v3",
    "PR05_E2": "evergreen_decoupled_lever_v3",
}


def load(run: str) -> dict[int, dict]:
    ev: dict[int, dict] = {}
    for ln in (ROOT / run / "metrics.jsonl").read_text().splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("type") == "eval":
            ev[int(r["step"])] = r  # last write wins (dedup resumes)
    return ev


data = {k: load(v) for k, v in RUNS.items()}

print("=" * 100)
print("A. Hardware/nondeterminism noise floor: PR-10 (4090) vs PR-11 (5090) are config-identical until")
print("   the E<=300 wall engages (PR-11 first homeo_adamw_wd at ~9.55k; PR-10 E<=320 at ~11.2k).")
print("=" * 100)
a, b = data["PR10_tmon"], data["PR11_gold"]
print(f"{'step':>6} | {'PR10 val':>9} {'PR11 val':>9} {'diff':>8} | {'PR10 c':>8} {'PR11 c':>8} | {'PR10 mon':>9} {'PR11 mon':>9}")
for s in range(1000, 10001, 1000):
    if s in a and s in b:
        print(f"{s:>6} | {a[s]['val_loss']:>9.4f} {b[s]['val_loss']:>9.4f} {a[s]['val_loss']-b[s]['val_loss']:>+8.4f} | "
              f"{a[s].get('carnot_state_c', float('nan')):>8.4f} {b[s].get('carnot_state_c', float('nan')):>8.4f} | "
              f"{a[s].get('carnot_mon_loss', float('nan')):>9.4f} {b[s].get('carnot_mon_loss', float('nan')):>9.4f}")

print()
print("Pairwise |val diff| distribution for nominally-similar runs over s in [20k, 60k] (every 1k):")
for x, y in [("PR10_tmon", "PR11_gold"), ("PR11_gold", "PR12_pema"), ("PR08_ls0", "PR10_tmon"), ("PR08_ls0", "PR11_gold")]:
    dd = [data[x][s]["val_loss"] - data[y][s]["val_loss"] for s in range(20000, 60001, 1000) if s in data[x] and s in data[y]]
    dd = np.array(dd)
    print(f"  {x:>10} - {y:<10}: n={len(dd):2d} mean={dd.mean():+.4f} sd={dd.std(ddof=1):.4f} min={dd.min():+.4f} max={dd.max():+.4f} @60k={dd[-1]:+.4f}")

print()
print("=" * 100)
print("B. Carnot controller in-vivo dynamics (s > warmup): slew-clamp hit rate, oscillation, target saturation")
print("=" * 100)
for name in ["PR05_E1", "PR08_ls0", "PR10_tmon", "PR11_gold", "PR12_pema"]:
    ev = data[name]
    steps = sorted(s for s in ev if "carnot_state_c" in ev[s] and s > 1500)
    c = np.array([ev[s]["carnot_state_c"] for s in steps])
    tg = np.array([ev[s]["carnot_target_gap"] for s in steps])
    gap_key = "carnot_mon_gap" if "carnot_mon_gap" in ev[steps[-1]] else "thermal_gap"
    gap = np.array([ev[s][gap_key] for s in steps])
    raw = (tg / np.maximum(gap, 1e-4)) ** 0.35
    lo = (raw <= 0.80).mean()
    hi = (raw >= 1.15).mean()
    neg = (gap <= 1e-4).mean()
    sat_hi = (tg >= 0.0799).mean()
    sat_lo = (tg <= 0.00601).mean()
    dlc = np.diff(np.log(c))
    nz = dlc[np.abs(dlc) > 1e-6]
    flips = (np.sign(nz[1:]) != np.sign(nz[:-1])).mean() if len(nz) > 2 else float("nan")
    # lag-1 autocorrelation of log tracking error log(gap/target)
    err = np.log(np.maximum(gap, 1e-4) / tg)
    def ac1(v):
        v = v - v.mean()
        return float((v[1:] * v[:-1]).sum() / (v * v).sum())
    late = np.array(steps) >= 30000
    print(f"{name:>10} [{gap_key}] n={len(steps)} | clamp@0.80={lo:5.1%} clamp@1.15={hi:5.1%} gap<=1e-4={neg:5.1%} | "
          f"target@max={sat_hi:5.1%} target@min={sat_lo:5.1%} | sign-flip(dlogc)={flips:5.1%} | "
          f"AC1(err) all={ac1(err):+.2f} late(>=30k)={ac1(err[late]) if late.sum()>5 else float('nan'):+.2f} | "
          f"median |log(gap/target)| late={np.median(np.abs(err[late])) if late.sum() else float('nan'):.3f}")

print()
print("Early-phase detail PR-11 (first 15 evals after warmup): step, c, target, gap, raw factor")
ev = data["PR11_gold"]
for s in sorted(ev)[:16]:
    r = ev[s]
    if "carnot_state_c" not in r:
        continue
    g = r.get("carnot_mon_gap", r.get("thermal_gap"))
    print(f"  {s:>6} c={r['carnot_state_c']:.4f} tgt={r['carnot_target_gap']:.4f} gap={g:+.5f} prog={r['carnot_prog_1k']:.4f} "
          f"raw={(r['carnot_target_gap']/max(g,1e-4))**0.35:.3f} val_gap={r.get('thermal_gap', float('nan')):+.5f}")

print()
print("=" * 100)
print("C. Monitor-vs-VAL: offset drift over epochs (near-duplicate leakage test) and progress-signal parity")
print("=" * 100)
for name in ["PR10_tmon", "PR11_gold", "PR12_pema"]:
    ev = data[name]
    steps = sorted(s for s in ev if "carnot_mon_loss" in ev[s])
    off = np.array([ev[s]["carnot_mon_loss"] - ev[s]["val_loss"] for s in steps])
    st = np.array(steps)
    for lo_, hi_ in [(5000, 20000), (20000, 40000), (40000, 60000), (60000, 120000), (120000, 200000), (200000, 251000)]:
        m = (st >= lo_) & (st < hi_)
        if m.sum():
            print(f"  {name:>10} mon-val offset s∈[{lo_//1000:>3}k,{hi_//1000:>3}k): mean={off[m].mean():+.4f} (n={m.sum()})")
    # progress parity: monitor-based prog vs VAL-based prog using same 3-eval lookback
    vp, mp = [], []
    for i in range(3, len(steps)):
        s0, s1 = steps[i - 3], steps[i]
        span = (s1 - s0) / 1000
        vp.append(max(0.0, (ev[s0]["val_loss"] - ev[s1]["val_loss"]) / span))
        mp.append(max(0.0, (ev[s0]["carnot_mon_loss"] - ev[s1]["carnot_mon_loss"]) / span))
    vp, mp = np.array(vp), np.array(mp)
    st2 = st[3:]
    for lo_, hi_ in [(5000, 20000), (20000, 40000), (40000, 60000), (60000, 250001)]:
        m = (st2 >= lo_) & (st2 < hi_)
        if m.sum():
            print(f"  {name:>10} prog_1k s∈[{lo_//1000:>3}k,{hi_//1000:>3}k): mon={mp[m].mean():.5f} val={vp[m].mean():.5f} ratio={mp[m].mean()/max(vp[m].mean(),1e-9):.3f}"
                  f" | target(mon)={np.clip(0.006+3.5*mp[m],0.006,0.08).mean():.4f} target(val)={np.clip(0.006+3.5*vp[m],0.006,0.08).mean():.4f}")
    # relative gap error
    g_m = np.array([ev[s]["carnot_mon_gap"] for s in steps])
    g_v = np.array([ev[s]["thermal_gap"] for s in steps])
    m = st >= 5000
    rel = np.abs(g_m[m] - g_v[m]) / np.maximum(np.abs(g_v[m]), 1e-4)
    print(f"  {name:>10} gap parity s>=5k: corr={np.corrcoef(g_m[m], g_v[m])[0,1]:.4f} median rel err={np.median(rel):.3f} "
          f"median val_gap={np.median(g_v[m]):.5f} mean(mon_gap-val_gap)={np.mean(g_m[m]-g_v[m]):+.5f}")

print()
print("=" * 100)
print("D. PR-10 vs PR-08: c-trajectory & target over 30k-60k (why PR-10 was warmer)")
print("=" * 100)
for s in range(30000, 60001, 5000):
    r8, r10 = data["PR08_ls0"].get(s), data["PR10_tmon"].get(s)
    if r8 and r10:
        print(f"  {s:>6} | PR08 c={r8['carnot_state_c']:.4f} tgt={r8['carnot_target_gap']:.4f} gap={r8['thermal_gap']:+.5f} val={r8['val_loss']:.4f}"
              f" | PR10 c={r10['carnot_state_c']:.4f} tgt={r10['carnot_target_gap']:.4f} mongap={r10['carnot_mon_gap']:+.5f} valgap={r10['thermal_gap']:+.5f} val={r10['val_loss']:.4f}")

print()
print("=" * 100)
print("E. PR-11 vs PR-12 (pull 0.06 vs 0.0): c, gap, val trajectories")
print("=" * 100)
for s in [5000, 10000, 20000, 30000, 40000, 50000, 60000]:
    r11, r12 = data["PR11_gold"].get(s), data["PR12_pema"].get(s)
    if r11 and r12:
        print(f"  {s:>6} | PR11 c={r11['carnot_state_c']:.4f} mongap={r11['carnot_mon_gap']:+.5f} val={r11['val_loss']:.4f} live={r11.get('val_live_loss', float('nan')):.4f}"
              f" | PR12 c={r12['carnot_state_c']:.4f} mongap={r12['carnot_mon_gap']:+.5f} val={r12['val_loss']:.4f} live={r12.get('val_live_loss', float('nan')):.4f}")
