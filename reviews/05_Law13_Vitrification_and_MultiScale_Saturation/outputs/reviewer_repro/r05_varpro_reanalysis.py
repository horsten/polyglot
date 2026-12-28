"""Reviewer CPU re-analysis for Review 05 (read-only; metrics.jsonl only).

Run: CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python <this>
"""
import json, math
from pathlib import Path
import numpy as np

ROOT = Path("/home/th/src/polyglot/checkpoints")
rng = np.random.default_rng(0)


def load_eval(run):
    ev = {}
    for ln in (ROOT / run / "metrics.jsonl").read_text().splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("type") == "eval" and "val_loss" in r:
            ev[int(r["step"])] = float(r["val_loss"])
    return ev


def load_train(run):
    tr = {}
    for ln in (ROOT / run / "metrics.jsonl").read_text().splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("type") == "train":
            tr[int(r["step"])] = r
    return tr


def fit(N, t, y, N0, fix_Linf=None, fix_alpha=None, t0=1e5, a0=0.35, b0=0.9):
    """VARPRO over (alpha,beta) by dense grid + LM refine; linear in (Linf,A,B)."""
    def inner(a, b):
        fN = (N / N0) ** (-a)
        ft = (t / t0) ** (-b)
        if fix_Linf is None:
            Phi = np.column_stack([np.ones_like(N), fN, ft]); yy = y
        else:
            Phi = np.column_stack([fN, ft]); yy = y - fix_Linf
        c, *_ = np.linalg.lstsq(Phi, yy, rcond=None)
        r = Phi @ c - yy
        return c, r

    best = None
    agrid = [fix_alpha] if fix_alpha is not None else np.linspace(0.02, 2.0, 100)
    for a in agrid:
        for b in np.linspace(0.2, 2.0, 46):
            c, r = inner(a, b)
            s = float(r @ r)
            if best is None or s < best[0]:
                best = (s, a, b)
    _, a, b = best
    lam = 1e-4
    for _ in range(300):
        c, r = inner(a, b)
        eps = 1e-6
        cols = []
        if fix_alpha is None:
            cols.append((inner(a + eps, b)[1] - r) / eps)
        cols.append((inner(a, b + eps)[1] - r) / eps)
        J = np.column_stack(cols)
        step = -np.linalg.solve(J.T @ J + lam * np.eye(J.shape[1]), J.T @ r)
        na = a + (step[0] if fix_alpha is None else 0.0)
        nb = b + step[-1]
        if na <= 0 or nb <= 0:
            lam *= 10; continue
        _, rn = inner(na, nb)
        if rn @ rn < r @ r:
            a, b = na, nb; lam = max(lam * 0.3, 1e-12)
            if np.linalg.norm(step) < 1e-12:
                break
        else:
            lam *= 5
    c, r = inner(a, b)
    if fix_Linf is None:
        Linf, A, B = c
    else:
        Linf = fix_Linf; A, B = c
    Ns = sorted(set(N.tolist()))
    Lsat = [Linf + A * (n / N0) ** (-a) for n in Ns]
    return dict(Linf=Linf, A=A, alpha=a, B=B, beta=b, rmse=math.sqrt(float(r @ r) / len(r)), resid=r, Lsat=Lsat, n=len(y))


def build(runs, Ncirc, tmin=15000, tmax=None):
    N, T, Y, G = [], [], [], []
    for gi, (run, nc) in enumerate(zip(runs, Ncirc)):
        ev = load_eval(run)
        for s in sorted(ev):
            if s < tmin or (tmax is not None and s > tmax[gi] if isinstance(tmax, list) else (tmax is not None and s > tmax)):
                continue
            N.append(nc); T.append(s); Y.append(ev[s]); G.append(gi)
    return np.array(N, float), np.array(T, float), np.array(Y, float), np.array(G)


def fmt(f):
    return (f"n={f['n']:3d} Linf={f['Linf']:.4f} A={f['A']:.4f} alpha={f['alpha']:.4f} B={f['B']:.4f} beta={f['beta']:.4f} "
            f"RMSE={1e3*f['rmse']:.2f}m Lsat=[" + ", ".join(f"{v:.4f}" for v in f['Lsat']) + "]")


def block_boot(N, T, Y, G, N0, base, nb=300, L=15, **kw):
    """Moving-block residual bootstrap within each trajectory (preserves autocorrelation)."""
    yhat = Y + base["resid"] * 0  # placeholder
    yhat = Y - (-base["resid"])  # resid = fit - y  => fit = y + resid
    fitv = Y + base["resid"]
    res = -base["resid"]  # y - fit
    out = []
    for _ in range(nb):
        yb = fitv.copy()
        for g in np.unique(G):
            idx = np.where(G == g)[0]
            rg = res[idx]
            n = len(idx)
            new = []
            while len(new) < n:
                st = rng.integers(0, max(1, n - L + 1))
                new.extend(rg[st:st + L].tolist())
            yb[idx] += np.array(new[:n])
        f = fit(N, T, yb, N0, **kw)
        out.append([f["alpha"], f["beta"], f["Linf"]] + f["Lsat"])
    return np.array(out)


def acf1(r):
    r = r - r.mean()
    return float(r[1:] @ r[:-1] / (r @ r))


print("=" * 110)
print("R05 REVIEWER RE-ANALYSIS (CPU, metrics.jsonl only)")
print("=" * 110)

BASE = ["scale_26m_carnot_v3", "flagship_evergreen_gold_v3", "scale_119m_carnot_v3"]
BASE_N = [19_472_640.0, 51_920_896.0, 108_161_280.0]
UNIF = ["flagship_26m_looped_nodrop_carnot_v42_80k", "flagship_looped_nodrop_carnot_v42_250k", "flagship_119m_looped_nodrop_carnot_v42_120k"]
UNIF_N = [19_460_000.0, 51_904_512.0, 108_130_000.0]
N0 = 51_904_512.0

for tag, runs, Ns in (("BASELINE v3", BASE, BASE_N), ("UNIFIED v4.2", UNIF, UNIF_N)):
    print(f"\n--- {tag} ---")
    N, T, Y, G = build(runs, Ns)
    full = fit(N, T, Y, N0)
    print("  [full window]       ", fmt(full))
    print("  per-traj n:", [int((G == g).sum()) for g in range(3)], " lag-1 residual ACF:",
          [round(acf1(full['resid'][G == g]), 3) for g in range(3)])
    Nm, Tm, Ym, Gm = build(runs, Ns, tmax=80000)
    mt = fit(Nm, Tm, Ym, N0)
    print("  [matched 15k..80k]  ", fmt(mt))
    for La in (0.0, 0.5, 0.8622, 0.9860, 1.05, 1.10):
        f = fit(N, T, Y, N0, fix_Linf=La)
        print(f"  [fix Linf={La:.4f}]  alpha={f['alpha']:.4f} A={f['A']:.4f} RMSE={1e3*f['rmse']:.3f}m Lsat=[" + ", ".join(f"{v:.4f}" for v in f['Lsat']) + "]")
    for al in (0.3245, 0.4415):
        f = fit(N, T, Y, N0, fix_alpha=al)
        print(f"  [fix alpha={al:.4f}] Linf={f['Linf']:.4f} RMSE={1e3*f['rmse']:.3f}m Lsat=[" + ", ".join(f"{v:.4f}" for v in f['Lsat']) + "]")
    bb = block_boot(N, T, Y, G, N0, full, nb=200, L=15)
    names = ["alpha", "beta", "Linf", "Lsat26", "Lsat60", "Lsat119"]
    print("  moving-block bootstrap (L=15 evals, 200 reps) SDs:",
          ", ".join(f"{n}={bb[:, i].std():.4f}" for i, n in enumerate(names)))
    # leave-one-trajectory-out impossible for 3-param scale part -> report saturation
    print("  NOTE: 3 distinct N for 3 scale params (Linf, A, alpha): scale part exactly identified (0 residual dof across N).")

# Per-scale L_sat sensitivity to horizon (60M baseline & unified)
print("\n--- Horizon sensitivity of per-trajectory L_sat (single power law L_sat + B t^-beta) ---")
for run in ("flagship_evergreen_gold_v3", "flagship_looped_nodrop_carnot_v42_250k", "flagship_carnot_v42_unclamped_250k"):
    ev = load_eval(run)
    for tmax in (80000, 120000, 160000, 200000, 250000):
        st = [s for s in sorted(ev) if 15000 <= s <= tmax]
        if len(st) < 10 or max(st) < tmax - 2000:
            continue
        f = fit(np.full(len(st), N0), np.array(st, float), np.array([ev[s] for s in st]), N0, fix_alpha=1.0)
        # with single N, A and Linf are collinear -> report Linf+A as Lsat
        print(f"  {run:45s} 15k..{tmax//1000:3d}k  Lsat={f['Lsat'][0]:.4f} beta={f['beta']:.3f} RMSE={1e3*f['rmse']:.2f}m")

# PR-19 tail slope
ev19 = load_eval("flagship_carnot_v42_unclamped_250k")
ks = sorted(ev19)
print("\n--- PR-19 (flagship_carnot_v42_unclamped_250k) tail ---")
for s in (150000, 200000, 220000, 240000, 246000, 250000):
    if s in ev19:
        print(f"  s={s}: VAL={ev19[s]:.4f}")
best19 = min(ev19, key=ev19.get)
print(f"  best VAL={ev19[best19]:.4f} @ {best19}")
tail = [s for s in ks if s >= 200000]
p = np.polyfit(np.array(tail) / 1000.0, [ev19[s] for s in tail], 1)
print(f"  linear slope 200k..end = {p[0]*1e3*10:.3f} mnats / 10k steps")

# ReLU^2 iso-wall-clock check: PR-16 @60k vs PR-11 @ 60k/1.168
ev11 = load_eval("flagship_evergreen_gold_v3")
ev16 = load_eval("arch_relu_sq_49m_carnot_v3")
s_iso = int(round(60000 / 1.168 / 1000.0) * 1000)
print(f"\n--- ReLU^2 49M iso-wall-clock: PR-16@60k={ev16[60000]:.4f} vs PR-11@{s_iso}={ev11[s_iso]:.4f} (PR-11@60k={ev11[60000]:.4f})")

# Matched-step offsets & bias check for 60M share of pooled beta
print("\n--- Pooled beta leverage: drop 60M tail >80k ---  (see matched fit above)")
