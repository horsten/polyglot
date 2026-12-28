import sys, numpy as np
sys.argv = ["x"]
exec(open("/home/th/.gemini/antigravity/brain/2e27a44e-579d-4918-8e33-68f6a7ebeada/scratch/r05_varpro_reanalysis.py").read().split('print("=" * 110)')[0])
BASE = ["scale_26m_carnot_v3", "flagship_evergreen_gold_v3", "scale_119m_carnot_v3"]
BASE_N = [19_472_640.0, 51_920_896.0, 108_161_280.0]
UNIF = ["flagship_26m_looped_nodrop_carnot_v42_80k", "flagship_looped_nodrop_carnot_v42_250k", "flagship_119m_looped_nodrop_carnot_v42_120k"]
UNIF_N = [19_460_000.0, 51_904_512.0, 108_130_000.0]
N0 = 51_904_512.0
Nb, Tb, Yb, Gb = build(BASE, BASE_N)
Nu, Tu, Yu, Gu = build(UNIF, UNIF_N)
print("Shared-L_inf joint profile (both regimes, separate A, alpha, B, beta):")
best = None
for La in np.linspace(0.70, 1.15, 46):
    fb = fit(Nb, Tb, Yb, N0, fix_Linf=La); fu = fit(Nu, Tu, Yu, N0, fix_Linf=La)
    sse = fb["rmse"] ** 2 * fb["n"] + fu["rmse"] ** 2 * fu["n"]
    if best is None or sse < best[0]:
        best = (sse, La, fb, fu)
sse, La, fb, fu = best
print(f"  optimum shared Linf={La:.3f}: alpha_base={fb['alpha']:.4f} (A={fb['A']:.4f}, RMSE={1e3*fb['rmse']:.2f}m)  alpha_unif={fu['alpha']:.4f} (A={fu['A']:.4f}, RMSE={1e3*fu['rmse']:.2f}m)")
fb0 = fit(Nb, Tb, Yb, N0); fu0 = fit(Nu, Tu, Yu, N0)
sse0 = fb0["rmse"] ** 2 * fb0["n"] + fu0["rmse"] ** 2 * fu0["n"]
print(f"  free-Linf total SSE={sse0*1e6:.1f} umn^2 vs shared {sse*1e6:.1f} (ratio {sse/sse0:.3f})")
# Shared Linf AND shared alpha (only A differs)
best2 = None
for La in np.linspace(0.70, 1.15, 46):
    for al in np.linspace(0.20, 0.60, 81):
        fb = fit(Nb, Tb, Yb, N0, fix_Linf=La, fix_alpha=al); fu = fit(Nu, Tu, Yu, N0, fix_Linf=La, fix_alpha=al)
        s = fb["rmse"] ** 2 * fb["n"] + fu["rmse"] ** 2 * fu["n"]
        if best2 is None or s < best2[0]:
            best2 = (s, La, al, fb, fu)
s, La, al, fb, fu = best2
print(f"  shared Linf={La:.3f} & shared alpha={al:.3f}: A_base={fb['A']:.4f} A_unif={fu['A']:.4f}  RMSE_base={1e3*fb['rmse']:.2f}m RMSE_unif={1e3*fu['rmse']:.2f}m  SSE ratio vs free={s/sse0:.3f}")
print("  Lsat base:", [round(v, 4) for v in fb["Lsat"]], " Lsat unif:", [round(v, 4) for v in fu["Lsat"]])
# Model-free matched-step gap ratios
print("\nModel-free matched-step capacity-gap ratios R(s) = (L26 - L60)/(L60 - L119):")
for tag, runs in (("base", BASE), ("unif", UNIF)):
    ev = [load_eval(r) for r in runs]
    for s in (40000, 60000, 80000):
        if all(s in e for e in ev):
            g1 = ev[0][s] - ev[1][s]; g2 = ev[1][s] - ev[2][s]
            print(f"  {tag} s={s//1000}k: L=[{ev[0][s]:.4f},{ev[1][s]:.4f},{ev[2][s]:.4f}] gap26-60={g1:.4f} gap60-119={g2:.4f} R={g1/g2:.3f}")
# implied alpha from ratio for pure power law with Linf free: solve (r1^a -1)/(1 - r2^-a) * ... numerically
r1 = BASE_N[1] / BASE_N[0]; r2 = BASE_N[2] / BASE_N[1]
def R_of_a(a):
    x26 = (BASE_N[0] / N0) ** (-a); x60 = (BASE_N[1] / N0) ** (-a); x119 = (BASE_N[2] / N0) ** (-a)
    return (x26 - x60) / (x60 - x119)
for a in (0.30, 0.3245, 0.36, 0.40, 0.4415, 0.48):
    print(f"   alpha={a:.4f} -> R={R_of_a(a):.3f}")
