"""Reviewer scratch: CORE noise floor, Law 12j fit variants, Law 12m ANOVA noise context, BoolQ leverage.
CPU-only, reads metrics.jsonl only."""
import json, math, itertools
import numpy as np

R = "/home/th/src/polyglot/checkpoints_llm/"


def ev(run):
    out = {}
    for l in open(R + run + "/metrics.jsonl"):
        r = json.loads(l)
        if r.get("type") == "eval":
            out[r["step"]] = r
    return out


print("=== A. Same-anchor first evals (184k) ===")
for run in ["llm_235m_d16_condense_a_control_190k", "llm_235m_d16_condense_e_hybrid_cool_2k_196k",
            "llm_235m_d16_condense_f_hybrid_cool_1k_196k", "llm_235m_d16_condense_g_muon_only_cool_1k_196k",
            "llm_235m_d16_condense_h_embed_only_cool_1k_196k", "llm_235m_d16_condense_i_full2d_nonorm_cool_1k_196k"]:
    try:
        e = ev(run)
    except FileNotFoundError:
        print(run, "missing"); continue
    r = e[min(e)]
    print(f"{run:55s} step={r['step']} base={r.get('baseline_eval')} nll={r['val_loss']:.5f} CORE={r.get('core_metric')} boolq={r.get('core_centered',{}).get('boolq')}")

print("\n=== B. CORE eval-to-eval jitter in long smooth runs ===")
for run in ["llm_235m_d16_unified_gold_180k", "llm_235m_d16_unified_gold_cool_condense_360k",
            "llm_235m_d16_unified_looped_relusq_carnot_60k", "llm_110m_d12_unified_looped_relusq_carnot_60k"]:
    e = ev(run)
    pts = sorted((s, r["core_metric"], r["val_loss"]) for s, r in e.items() if r.get("core_metric") is not None)
    s = np.array([p[0] for p in pts], float); c = np.array([p[1] for p in pts]); v = np.array([p[2] for p in pts])
    # use second half of run (slowly varying regime); residual from local quadratic over window
    m = s >= s[len(s) // 2]
    ss, cc = s[m], c[m]
    coef = np.polyfit(ss, cc, 2)
    res = cc - np.polyval(coef, ss)
    d1 = np.diff(cc)
    print(f"{run:50s} nCORE={len(pts)} (2nd half {m.sum()}) resid_SD(quad)={res.std(ddof=3):.4f} firstdiff_SD/sqrt2={d1.std(ddof=1)/math.sqrt(2):.4f}")
    # binomial-ish item SE for 22 tasks x 250 items (rough): centered per task
    bq = np.array([e[int(x)]["core_centered"]["boolq"] for x in ss])
    print(f"   BoolQ centered (2nd half): mean={bq.mean():+.3f} SD={bq.std(ddof=1):.3f} min={bq.min():+.3f} max={bq.max():+.3f}")

print("\n=== C. Law 12j fit variants ===")
def fit(x, y, label):
    x = np.array(x, float); y = np.array(y, float)
    b, a = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]
    n = len(x); t = r * math.sqrt(n - 2) / math.sqrt(1 - r * r)
    # two-sided p for t with df=2: p = 1 - |t|/sqrt(t^2+2)
    p = 1 - abs(t) / math.sqrt(t * t + 2) if n == 4 else float('nan')
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    rho = np.corrcoef(rx, ry)[0, 1]
    loo = []
    for i in range(n):
        mm = np.arange(n) != i
        loo.append(np.polyfit(x[mm], y[mm], 1)[0])
    print(f"{label:38s} a={a:+.3f} slope={b:.3f} r={r:+.4f} p(df=2)={p:.4f} rho_s={rho:+.2f} LOO slopes={np.round(loo,3)}")
fit([0, 3.27, 8.19, 14.30], [0.99, 2.41, 2.76, 4.49], "FINDINGS (2.1M, gap84c=3.27)")
fit([0, 3.68, 8.19, 14.30], [0.99, 2.41, 2.76, 4.49], "2.1M with gap84c=3.68")
fit([0, 3.68, 8.19, 14.30], [1.39, 2.84, 2.74, 4.44], "verify-script (1.05M, gap84c=3.68)")
fit([0, 3.27, 8.19, 14.30], [1.39, 2.84, 2.74, 4.44], "1.05M with gap84c=3.27")
# exact permutation p for Pearson r with n=4 (24 perms)
x = np.array([0, 3.27, 8.19, 14.30]); y = np.array([0.99, 2.41, 2.76, 4.49])
r0 = np.corrcoef(x, y)[0, 1]
perm = [np.corrcoef(x, np.array(p))[0, 1] for p in itertools.permutations(y)]
print(f"   exact permutation p (one-sided r>=r0) = {np.mean(np.array(perm) >= r0 - 1e-12):.4f} (minimum attainable 1/24 = 0.0417)")
# post-snap gap0 -> deterministic EMA-drag prediction (tau=250 over 1000 steps)
print(f"   EMA(β=0.996) weight on cooldown window after 1k steps: {1-0.996**1000:.4f}")

print("\n=== D. Law 12m 2x2 at 190k, and paired-noise yardsticks ===")
cells = {(0, 0): "llm_235m_d16_condense_b_cool_carnot_190k", (0.5, 0): "llm_235m_d16_condense_g_muon_only_cool_1k_196k",
         (0, 0.5): "llm_235m_d16_condense_h_embed_only_cool_1k_196k", (0.5, 0.5): "llm_235m_d16_condense_f_hybrid_cool_1k_196k"}
E = {k: ev(v) for k, v in cells.items()}
for st in [185000, 186000, 187000, 188000, 189000, 190000]:
    try:
        y = {k: E[k][st]["val_loss"] * 1000 for k in cells}
    except KeyError:
        continue
    dM = y[(0.5, 0)] - y[(0, 0)]; dE = y[(0, 0.5)] - y[(0, 0)]; dB = y[(0.5, 0.5)] - y[(0, 0)]
    print(f"  s={st}: dM={dM:+.2f} dE={dE:+.2f} dBoth={dB:+.2f} I={dB-dM-dE:+.2f} mnat | CORE: " +
          " ".join(f"{k}={E[k][st].get('core_metric')}" for k in cells))
e85a = ev("llm_235m_d16_condense_e_hybrid_cool_2k_196k"); e85b = E[(0.5, 0.5)]
print("  PR-85a(2k) - PR-85b(1k) val_loss diffs (mnat):",
      [round((e85a[s]["val_loss"] - e85b[s]["val_loss"]) * 1000, 2) for s in range(185000, 197000, 1000) if s in e85a and s in e85b])
e91 = E[(0.5, 0)]; e92 = E[(0, 0.5)]
for s in range(190000, 197000, 1000):
    if s in e91 and s in e92 and s in e85b:
        print(f"  s={s}: 91-85b={1000*(e91[s]['val_loss']-e85b[s]['val_loss']):+.2f}  92-85b={1000*(e92[s]['val_loss']-e85b[s]['val_loss']):+.2f}  CORE 91/92/85b = {e91[s].get('core_metric')}/{e92[s].get('core_metric')}/{e85b[s].get('core_metric')}")

print("\n=== E. BoolQ leverage on d12 66k-72k triangle ===")
for lab, runs in [("Ctrl", ["llm_110m_d12_k3_condense_a_control_66k", "llm_110m_d12_k3_condense_a_control_72k"]),
                  ("Cool1k", ["llm_110m_d12_k3_condense_b_law12k_66k", "llm_110m_d12_k3_condense_b_law12k_72k"]),
                  ("PR-89", ["llm_110m_d12_k3_condense_c_unthrottled_2k_72k"])]:
    e = {}
    for r in runs: e.update(ev(r))
    rows = []
    for s in [66000, 68000, 70000, 72000]:
        cc = e[s]["core_centered"]
        ex = np.mean([v for k, v in cc.items() if k != "boolq"])
        med = np.median(list(cc.values()))
        rows.append((e[s]["core_metric"], cc["boolq"], ex, med))
    a = np.array(rows)
    print(f"  {lab:7s} mean CORE={a[:,0].mean():.5f} | mean 21-ex-BoolQ={a[:,2].mean():.5f} | mean BoolQ={a[:,1].mean():+.4f} | mean median-task={a[:,3].mean():.4f}")
