"""Reviewer scratch (CPU, read-only): multi-lag disjoint-window autocorrelation c1(T) on 110M d12 K=3 control
(PR-87a 62k..66k + bit-exact continuation PR-88a 68k..72k). Discriminates a single-rate OU (|c1| grows with T)
from a stiff+flat mixture (|c1| shrinks with T)."""
import torch, numpy as np, math, time
t0 = time.time()
A = "/run/media/th/Library/scratch/polyglot/checkpoints_llm/"
paths = {62: "llm_110m_d12_k3_condense_a_control_66k/step_062000.pt", 64: "llm_110m_d12_k3_condense_a_control_66k/step_064000.pt",
         66: "llm_110m_d12_k3_condense_a_control_66k/step_066000.pt", 68: "llm_110m_d12_k3_condense_a_control_72k/step_068000.pt",
         70: "llm_110m_d12_k3_condense_a_control_72k/step_070000.pt", 72: "llm_110m_d12_k3_condense_a_control_72k/step_072000.pt"}
live, ema = {}, {}
mats = None
for s, p in paths.items():
    ck = torch.load(A + p, map_location="cpu", weights_only=False, mmap=True)
    sd = ck["live_model_state_dict"]; se = ck["model_state_dict"]
    if mats is None:
        mats = [k for k in sd if sd[k].ndim == 2 and "token_embedding" not in k and "lm_head" not in k]
    live[s] = {"muon": torch.cat([sd[k].double().flatten() for k in mats]), "emb": sd["token_embedding.weight"].double().flatten()}
    ema[s] = {"muon": torch.cat([se[k].double().flatten() for k in mats]), "emb": se["token_embedding.weight"].double().flatten()}
    del ck
print(f"loaded {len(paths)} checkpoints, {len(mats)} matrices, {time.time()-t0:.1f}s")

def cos(a, b):
    return float(a @ b / (a.norm() * b.norm()))

for grp in ["muon", "emb"]:
    print(f"\n== {grp} ==")
    for T in (2, 4):
        c1s, c2s, n2 = [], [], []
        for s0 in sorted(paths):
            s1, s2 = s0 + T, s0 + 2 * T
            if s2 not in paths:
                continue
            d1 = live[s1][grp] - live[s0][grp]; d2 = live[s2][grp] - live[s1][grp]
            g1 = live[s1][grp] - ema[s1][grp]
            c1s.append(cos(d1, d2)); c2s.append(cos(g1, d2)); n2.append(float(d2.norm() ** 2))
        print(f"  T={T}k: windows={len(c1s)} c1={np.round(c1s,4)} mean={np.mean(c1s):+.4f} | c2(g1,Δ2) mean={np.mean(c2s):+.4f} | mean ||Δ||^2={np.mean(n2):.1f}")
    if grp == "muon":
        c1_2 = None
print("\nPredictions from T=2k mean c1 (fit at T=2k):")
print("  single-rate OU:   c1(T) = -(1-exp(-kT))/2  -> |c1| grows with T")
print("  stiff+flat mix:   c1(T) = -0.5*S/(S+F*T)  -> |c1| shrinks with T; ||Δ||^2 = S + F*T")
print(f"elapsed {time.time()-t0:.1f}s")
