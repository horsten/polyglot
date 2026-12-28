"""Reviewer scratch: BoolQ / CORE trajectories within K-fixed runs (is the Law-14f BoolQ 'collapse' inside
within-run jitter?), PR-71 trajectory shape."""
import json, numpy as np
R = "/home/th/src/polyglot/checkpoints_llm/"
def ev(run):
    out = {}
    for l in open(R + run + "/metrics.jsonl"):
        r = json.loads(l)
        if r.get("type") == "eval":
            out[r["step"]] = r
    return out
for lab, run in [("PR-70 d16 K=2 60k", "llm_235m_d16_unified_looped_relusq_carnot_60k"),
                 ("PR-82 d16 K=3 24k", "llm_235m_d16_unified_looped_k3_relusq_carnot_24k"),
                 ("PR-65 d16 K=2 24k (pre-BOS-fix inline)", "llm_235m_d16_unified_looped_relusq_carnot_24k"),
                 ("PR-73 d12 K=2 60k", "llm_110m_d12_unified_looped_relusq_carnot_60k"),
                 ("PR-79 d12 K=3 60k", "llm_110m_d12_unified_looped_k3_relusq_carnot_60k"),
                 ("PR-78 d12 K=3 24k", "llm_110m_d12_unified_looped_k3_relusq_carnot_24k"),
                 ("PR-80 d12 K=4 24k", "llm_110m_d12_unified_looped_k4_relusq_carnot_24k"),
                 ("PR-76 d16 K=2 gold", "llm_235m_d16_unified_gold_180k")]:
    e = ev(run)
    pts = [(s, r["core_metric"], r["core_centered"].get("boolq"),
            np.mean([v for k, v in r["core_centered"].items() if k != "boolq"]))
           for s, r in sorted(e.items()) if r.get("core_metric") is not None and r.get("core_centered")]
    print(f"\n{lab}: n={len(pts)}")
    print("  step:  " + " ".join(f"{p[0]//1000:>6d}k" for p in pts[:16]))
    print("  CORE:  " + " ".join(f"{p[1]:7.4f}" for p in pts[:16]))
    print("  BoolQ: " + " ".join(f"{p[2]:+7.3f}" for p in pts[:16]))
    print("  ex-BQ: " + " ".join(f"{p[3]:7.4f}" for p in pts[:16]))
    bq = np.array([p[2] for p in pts])
    print(f"  BoolQ min={bq.min():+.3f} max={bq.max():+.3f} SD={bq.std(ddof=1):.3f}")
print("\nPR-71 vs PR-66 trajectory (val_loss mnat gap):")
a, b = ev("llm_47m_wide_6l_k3_d640_carnot_6k"), ev("llm_47m_unified_looped_k3_relusq_carnot_6k")
print("  " + " ".join(f"{s}:{1000*(a[s]['val_loss']-b[s]['val_loss']):+.0f}" for s in sorted(set(a) & set(b))))
