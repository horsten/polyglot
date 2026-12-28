"""Reviewer scratch (CPU, read-only): radial/tangential decomposition of disjoint-window Muon autocorrelation
and final_norm drift anatomy on PR-87a (110M d12 K=3) archived full-state checkpoints 62k/64k/66k."""
import torch, numpy as np, time
t0 = time.time()
A = "/run/media/th/Library/scratch/polyglot/checkpoints_llm/llm_110m_d12_k3_condense_a_control_66k/"
cks = [torch.load(A + f"step_0{s}000.pt", map_location="cpu", weights_only=False, mmap=True) for s in (62, 64, 66)]
L = [c["live_model_state_dict"] for c in cks]
E = [c["model_state_dict"] for c in cks]
keys = list(L[0].keys())
emb = [k for k in keys if "emb" in k.lower() or "wte" in k.lower() or "tok" in k.lower()]
mats = [k for k in keys if L[0][k].ndim == 2 and k not in emb and "lm_head" not in k]
print("embedding keys:", emb, "| #2D muon-like:", len(mats))
fn = [k for k in keys if "final_norm" in k]
print("final norm keys:", fn)

def f(x):
    return x.double().flatten()

rows = []
for k in mats:
    w0, w1, w2 = f(L[0][k]), f(L[1][k]), f(L[2][k])
    e1 = f(E[1][k])
    d1, d2 = w1 - w0, w2 - w1
    g1 = w1 - e1
    u = w1 / w1.norm()
    d1r, d2r = (d1 @ u) * u, (d2 @ u) * u
    d1t, d2t = d1 - d1r, d2 - d2r
    rows.append(dict(k=k, W=w1.norm().item(), d1=d1.norm().item(), d2=d2.norm().item(),
                     c1=(d1 @ d2 / (d1.norm() * d2.norm())).item(),
                     c1t=(d1t @ d2t / (d1t.norm() * d2t.norm())).item(),
                     radfrac=((d2r.norm() ** 2) / (d2.norm() ** 2)).item(),
                     dnorm1=(w1.norm() - w0.norm()).item(), dnorm2=(w2.norm() - w1.norm()).item(),
                     c2=(g1 @ d2 / (g1.norm() * d2.norm())).item(), g=g1.norm().item(),
                     curv_null=-(d1.norm() ** 2).item() / (4 * w1.norm().item() ** 2)))
c1 = np.array([r["c1"] for r in rows]); c1t = np.array([r["c1t"] for r in rows])
rf = np.array([r["radfrac"] for r in rows]); cn = np.array([r["curv_null"] for r in rows])
rel = np.array([r["d2"] / r["W"] for r in rows])
print(f"\nPer-matrix mean c1 = {c1.mean():+.4f} | tangential-only c1 = {c1t.mean():+.4f} (neg {np.sum(c1t<0)}/{len(c1t)})")
print(f"Radial fraction of ||Δ2||^2: mean {rf.mean():.2e}, max {rf.max():.2e}")
print(f"Relative step ||Δ2||/||W||: median {np.median(rel):.4f}; spherical-curvature null c1 ≈ -|Δ|^2/(4|W|^2): mean {cn.mean():+.2e}")
print(f"Norm change per window: mean {np.mean([r['dnorm1'] for r in rows]):+.4f}, {np.mean([r['dnorm2'] for r in rows]):+.4f}")
# Global Frobenius-weighted
D1 = torch.cat([f(L[1][k]) - f(L[0][k]) for k in mats]); D2 = torch.cat([f(L[2][k]) - f(L[1][k]) for k in mats])
G1 = torch.cat([f(L[1][k]) - f(E[1][k]) for k in mats])
print(f"Global ALL_MUON: c1={float(D1@D2/(D1.norm()*D2.norm())):+.5f} c2={float(G1@D2/(G1.norm()*D2.norm())):+.5f} ||D1||={D1.norm():.3f} ||G1||={G1.norm():.3f}")
sig2 = float(D1.norm() ** 2) / 2000.0
tau = 1.0 / (1 - 0.998719)
print(f"Random-walk consistency: predicted ||g|| = sqrt(sigma^2 * tau/2) = {np.sqrt(sig2*tau/2):.3f} vs observed {G1.norm():.3f}")

for k in fn:
    g0, g1_, g2 = f(L[0][k]), f(L[1][k]), f(L[2][k]); ge = f(E[1][k])
    d1, d2 = g1_ - g0, g2 - g1_
    u = g1_ / g1_.norm()
    print(f"\nfinal_norm '{k}': ||γ||={g1_.norm():.3f} mean γ={g1_.mean():.4f}")
    print(f"  ||Δ1||={d1.norm():.4f} ||Δ2||={d2.norm():.4f} (rel {d2.norm()/g1_.norm():.5f}/2k steps), cos(Δ1,Δ2)={float(d1@d2/(d1.norm()*d2.norm())):+.4f}")
    print(f"  radial (pure scale) share of ||Δ2||^2 = {float((d2@u)**2/(d2.norm()**2)):.4f}; sign(Δ2·γ) = {float(d2@u):+.4f}")
    print(f"  live-EMA lag ||g||={(g1_-ge).norm():.4f} (rel {(g1_-ge).norm()/g1_.norm():.5f}); radial share of lag = {float(((g1_-ge)@u)**2/((g1_-ge).norm()**2)):.4f}")
    print(f"  -> full snap of final_norm changes overall logit scale by ≈ {float((ge-g1_)@u/g1_.norm())*100:+.3f}%")
print(f"\nelapsed {time.time()-t0:.1f}s")
