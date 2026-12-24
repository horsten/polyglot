"""Reviewer scratch sim (CPU-only): does orthogonalization (polar / Tikhonov-gated polar) whiten the
mu=0.97 Nesterov temporal coloration along a flat (zero-curvature) mode, and what V^2(100)/V^2(250)
does it imply under the exact `calibrate_neo_v2_5090.py` update (lr=0.015, wd=0.022, pull=0.08->sh250)?

Run: CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python <this file>
"""
from __future__ import annotations

import math

import torch

torch.manual_seed(0)
torch.set_num_threads(8)
R = 64          # square matrix size
NB = 96         # independent trials (batched)
MU = 0.97
LR, WD, PULL = 0.015, 0.022, 0.08
B100, B250 = 0.99, 0.996
TAU_T = 1.5 / math.sqrt(R)


def fmap(u: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "linear":
        return u / math.sqrt(R)  # fixed scale (noise-only => ||u||_F ~ const anyway)
    U, S, Vh = torch.linalg.svd(u)
    if mode == "polar":
        S2 = torch.ones_like(S)
    elif mode == "tikhonov":
        fro = S.square().sum(-1, keepdim=True).sqrt()
        s = S / fro
        S2 = s * math.sqrt(1 + TAU_T**2) / torch.sqrt(s * s + TAU_T**2)
    else:
        raise ValueError(mode)
    return U @ torch.diag_embed(S2) @ Vh


def run(mode: str, steps: int, burn: int = 0, mu: float = MU) -> dict[str, float]:
    b = torch.zeros(NB, R, R, dtype=torch.float64)
    w = torch.zeros_like(b)
    sh250 = torch.zeros_like(b); sl250 = torch.zeros_like(b)
    sh100 = torch.zeros_like(b); sl100 = torch.zeros_like(b)
    acc = {k: 0.0 for k in ("n250", "d250", "n100", "d100")}
    cnt = 0
    prev = None
    c1 = []
    for t in range(steps):
        xi = torch.randn(NB, R, R, dtype=torch.float64)
        b = mu * b + xi
        u = xi + mu * b  # Nesterov
        upd = fmap(u, mode)
        if prev is not None and t > 50:
            c1.append(float(((upd * prev).sum((-2, -1)) / (upd.norm(dim=(-2, -1)) * prev.norm(dim=(-2, -1)))).mean()))
        prev = upd
        w = (1 - LR * WD) * w - LR * upd
        w = (1 - LR * PULL) * w + LR * PULL * sh250
        sh250 = B250 * sh250 + (1 - B250) * w
        sl250 = B250 * sl250 + (1 - B250) * sh250
        sh100 = B100 * sh100 + (1 - B100) * w
        sl100 = B100 * sl100 + (1 - B100) * sh100
        if t >= burn:
            if burn == 0 and t != steps - 1:
                continue
            acc["n250"] += float((sh250 - sl250).square().sum())
            acc["d250"] += float((w - sh250).square().sum())
            acc["n100"] += float((sh100 - sl100).square().sum())
            acc["d100"] += float((w - sh100).square().sum())
            cnt += 1
    return {
        "V2_100": acc["n100"] / acc["d100"],
        "V2_250": acc["n250"] / acc["d250"],
        "lag1_corr_update": sum(c1) / max(1, len(c1)),
    }


print(f"R={R}, trials={NB}, mu={MU} Nesterov, lr={LR}, wd={WD}, pull={PULL} (-> sh250), tikhonov tau={TAU_T:.4f}")
print(f"Analytic lag-1 corr of Nesterov u_t for white xi: see 'linear' row. Van Vleck sign-law reference: (2/pi)asin(0.97)={2/math.pi*math.asin(0.97):.3f}")
print(f"{'map':>9} | {'T=800 V2(100)':>13} {'T=800 V2(250)':>13} | {'stat V2(100)':>12} {'stat V2(250)':>12} | lag1 corr(upd)")
for mode in ("linear", "polar", "tikhonov"):
    f = run(mode, 800)
    s = run(mode, 4000, burn=2000)
    print(f"{mode:>9} | {f['V2_100']:>13.4f} {f['V2_250']:>13.4f} | {s['V2_100']:>12.4f} {s['V2_250']:>12.4f} | {f['lag1_corr_update']:.4f}")
print("live RTX 5090 (800-step calibration): V2(100)=0.5045..0.5094, V2(250)=0.3954..0.4058")
