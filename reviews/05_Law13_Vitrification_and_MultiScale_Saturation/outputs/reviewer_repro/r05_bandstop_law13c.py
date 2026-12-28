#!/usr/bin/env python3
"""Reviewer second-pass CPU band-stop test for Law 13c (Review 05).

Zero ONLY singular modes in a band (per 2D matrix, 1-based index) while keeping the rest,
for Neo_350k and PR-11@249k. Reports VAL512 NLL, energy removed, 56-probe scores and
per-probe paired sign/McNemar tests vs. the undamaged checkpoint.
"""
from __future__ import annotations
import os, sys, time, json, math
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
REPO = Path("/home/th/src/polyglot")
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
import torch  # noqa: E402
from audit_review02_hypotheses_cpu import load_corpus, eval_nll_only  # noqa: E402
from polyglot.checkpoint import load_checkpoint  # noqa: E402
from polyglot.config import InferenceConfig  # noqa: E402
from polyglot.inference import Translator  # noqa: E402
from tiebreak import grade_hypothesis, load_tiebreaker_probes  # noqa: E402

torch.set_num_threads(8)
OUT = Path("/home/th/.gemini/antigravity/brain/2e27a44e-579d-4918-8e33-68f6a7ebeada/scratch")
probes = load_tiebreaker_probes(REPO / "configs/tiebreaker_probes.yaml")
val = load_corpus("val")
val_sub = list(range(512))


def tb_grades(model, tok):
    tr = Translator(model, tok, device=torch.device("cpu"), precision="fp32")
    icfg = InferenceConfig(max_new_tokens=192, num_beams=4, length_penalty=0.6, do_sample=False, batch_size=32)
    g = {}
    for direction, tgt in (("da->en", "en"), ("en->da", "da")):
        ps = [p for p in probes if p.direction == direction]
        res = tr.translate_batch([p.src for p in ps], target_lang=tgt, cfg=icfg)
        for p, h in zip(ps, res.translations, strict=True):
            g[p.id] = (grade_hypothesis(p, h).credit, h)
    return g


def summarize(g):
    reas = [p for p in probes if p.coverage_tier in ("COMMON", "ATTESTED")]
    rare = [p for p in probes if p.coverage_tier in ("RARE", "ABSENT")]
    f = lambda ps: 100.0 * sum(g[p.id][0] for p in ps) / len(ps)
    return f(probes), f(reas), f(rare)


def sign_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(g0, g1):
    w = sum(1 for k in g0 if g1[k][0] > g0[k][0]); l = sum(1 for k in g0 if g1[k][0] < g0[k][0])
    bw = sum(1 for k in g0 if g1[k][0] == 1.0 and g0[k][0] < 1.0); bl = sum(1 for k in g0 if g1[k][0] < 1.0 and g0[k][0] == 1.0)
    return w, l, sign_p(w, l), bw, bl, sign_p(bw, bl)


CONFIGS = [
    ("base (1..512)", None),
    ("LP k=448 (zero 449..512)", (449, 512)),
    ("BS zero 385..480", (385, 480)),
    ("BS zero 289..384 (control)", (289, 384)),
]
TARGETS = [
    ("Neo_350k", REPO / "checkpoints/flagship_neocortex_350k/best.pt"),
    ("PR-11@249k", REPO / "checkpoints/flagship_evergreen_gold_v3/best.pt"),
]
results = {}
for label, cp in TARGETS:
    t0 = time.perf_counter()
    model, tok, _, _ = load_checkpoint(cp, device="cpu", include_optimizer=False)
    model = model.float()
    bank = {}
    for name, p in model.named_parameters():
        if p.ndim == 2 and "embedding" not in name and "lm_head" not in name:
            u, s, vh = torch.linalg.svd(p.detach().float(), full_matrices=False)
            bank[name] = (u, s, vh)
    print(f"\n--- {label}: {len(bank)} 2D matrices, ranks={sorted(set(int(v[1].numel()) for v in bank.values()))} [{time.perf_counter()-t0:.1f}s] ---", flush=True)
    g_base = None; nll_base = None
    for cname, band in CONFIGS:
        t1 = time.perf_counter()
        e_rm = 0.0; e_tot = 0.0
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in bank:
                    u, s, vh = bank[name]
                    s2 = s.clone()
                    if band is not None:
                        lo, hi = band
                        s2[lo - 1:hi] = 0.0
                    e_rm += float((s.pow(2) - s2.pow(2)).sum()); e_tot += float(s.pow(2).sum())
                    p.copy_((u * s2.unsqueeze(0)) @ vh)
        nll = eval_nll_only(model, val, val_sub, pad_id=tok.pad_id)
        g = tb_grades(model, tok)
        tot, reas, rare = summarize(g)
        if band is None:
            g_base, nll_base = g, nll
            ptxt = ""
        else:
            w, l, p, bw, bl, pb = paired(g_base, g)
            ptxt = f" | vs base graded +{w}/-{l} p={p:.3f}, binary +{bw}/-{bl} p={pb:.3f}"
        print(f"  {cname:28s} E_removed={100*e_rm/e_tot:5.2f}% | VAL512={nll:.4f} (d={1e3*(nll-nll_base):+6.1f} mn) | TB={tot:5.1f}% Reas={reas:5.1f}% Rare={rare:5.1f}%{ptxt} [{time.perf_counter()-t1:.0f}s]", flush=True)
        results[f"{label}|{cname}"] = dict(e_removed=e_rm / e_tot, nll=nll, tb=tot, reas=reas, rare=rare,
                                           grades={k: v[0] for k, v in g.items()}, hyps={k: v[1] for k, v in g.items()})
    del model, bank
json.dump(results, open(OUT / "r05_bandstop_law13c.json", "w"), ensure_ascii=False, indent=1)
print("done")
