"""Learning-rate multiplier schedules (Warmup-Stable-Decay, Cosine, and Constant).

Warmup-Stable-Decay (WSD; Hu et al., 2024 - MiniCPM; Hägele et al., 2024) pairs well with Muon:
    1. **Warmup** (`0 -> warmup_steps`): linearly ramps LR multiplier `0 -> 1`.
    2. **Stable** (`warmup_steps -> decay_start`): holds full peak LR (`1.0`), allowing
       Muon's orthogonalized momentum steps to traverse the loss landscape rapidly.
    3. **Decay** (`decay_start -> max_steps`): anneals down to `min_lr_ratio` via half-cosine
       (`wsd`), linear warmdown (`wsd_linear`), or `1 - sqrt` (`wsd_sqrt`). For Polar Express,
       linear warmdown to `min_lr_ratio=0.0` cleanly drains unit-singular-value noise modes.
"""

from __future__ import annotations

import math

from polyglot.config import OptimConfig


class LRSchedule:
    """Step-indexed LR multiplier schedule returning a factor in `[0, 1]`."""

    def __init__(self, cfg: OptimConfig, max_steps: int) -> None:
        self.mode = cfg.scheduler
        self.wsd_power = float(cfg.wsd_power)
        self.hybrid_knee_ratio = float(cfg.hybrid_knee_ratio)
        self.hybrid_knee_lr_ratio = float(cfg.hybrid_knee_lr_ratio)
        self.warmup_steps = max(0, cfg.warmup_steps)
        self.max_steps = max(1, max_steps)
        self.decay_ratio = min(max(cfg.decay_ratio, 0.0), 1.0)
        self.min_lr_ratio = min(max(cfg.min_lr_ratio, 0.0), 1.0)

    def multiplier(self, step: int) -> float:
        """Compute LR multiplier for 0-indexed optimizer `step`."""
        if step < self.warmup_steps and self.warmup_steps > 0:
            return float(step + 1) / float(self.warmup_steps)

        if self.mode == "constant":
            return 1.0

        if step >= self.max_steps:
            return self.min_lr_ratio

        if self.mode == "cosine":
            denom = max(1, self.max_steps - self.warmup_steps)
            progress = (step - self.warmup_steps) / float(denom)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine

        if self.mode in (
            "wsd",
            "wsd_linear",
            "wsd_sqrt",
            "wsd_quad",
            "wsd_power",
            "wsd_hybrid",
        ):
            decay_steps = max(1, int(round(self.max_steps * self.decay_ratio)))
            decay_start = max(self.warmup_steps, self.max_steps - decay_steps)
            if step < decay_start:
                return 1.0
            progress = min(1.0, (step - decay_start) / float(max(1, self.max_steps - decay_start)))
            if self.mode == "wsd_linear":
                tail = 1.0 - progress
            elif self.mode == "wsd_sqrt":
                tail = 1.0 - math.sqrt(progress)
            elif self.mode == "wsd_quad":
                tail = (1.0 - progress) ** 2
            elif self.mode == "wsd_power":
                tail = (1.0 - progress) ** self.wsd_power
            elif self.mode == "wsd_hybrid":
                # C1-smooth Two-Regime Quadratic-to-Linear Hybrid:
                #   Phase 1 (0 <= p < p_k, Adiabatic Hoop Regime where dTheta ~ sqrt(lr)):
                #     Rapid convex quadratic cooling down to m_k at p_k with tangent matched to Phase 2.
                #   Phase 2 (p_k <= p <= 1, Frozen-Hoop Regime where dTheta ~ lr):
                #     Non-stalling linear Decay-to-Zero glide m_k * (1 - p) / (1 - p_k).
                pk = self.hybrid_knee_ratio
                mk = self.hybrid_knee_lr_ratio
                c_lin = mk / max(1e-9, 1.0 - pk)
                if progress < pk:
                    u = 1.0 - (progress / pk)
                    tail = c_lin * (1.0 - progress) + (1.0 - c_lin) * (u * u)
                else:
                    tail = c_lin * (1.0 - progress)
            else:
                tail = 0.5 * (1.0 + math.cos(math.pi * progress))
            return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * tail

        raise ValueError(f"Unsupported scheduler mode: {self.mode!r}")

    def step_optimizer(self, optimizer: object, step: int) -> float:
        """Apply LR multiplier for `step` to `HybridMuonAdamW` and return the multiplier."""
        mult = self.multiplier(step)
        if hasattr(optimizer, "set_lr_multiplier"):
            optimizer.set_lr_multiplier(mult)
        return mult
