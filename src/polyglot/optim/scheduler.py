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
from typing import Protocol, runtime_checkable

from polyglot.config import OptimConfig


@runtime_checkable
class SupportsLRMultiplier(Protocol):
    """Protocol for optimizers supporting decoupled Muon and AdamW LR multipliers."""

    def set_lr_multiplier(
        self,
        multiplier: float,
        *,
        adamw_multiplier: float | None = None,
    ) -> None: ...


class LRSchedule:
    """Step-indexed LR multiplier schedule returning factors in `[0, 1]` for Muon and AdamW."""

    def __init__(self, cfg: OptimConfig, max_steps: int) -> None:
        self.mode = cfg.scheduler
        self.wsd_power = float(cfg.wsd_power)
        self.hybrid_knee_ratio = float(cfg.hybrid_knee_ratio)
        self.hybrid_knee_lr_ratio = float(cfg.hybrid_knee_lr_ratio)
        self.inv_sqrt_tau = float(cfg.inv_sqrt_tau)
        self.inv_sqrt_power = float(cfg.inv_sqrt_power)
        self.warmup_steps = max(0, cfg.warmup_steps)
        self.max_steps = max(1, max_steps)
        self.decay_ratio = min(max(cfg.decay_ratio, 0.0), 1.0)
        self.min_lr_ratio = min(max(cfg.min_lr_ratio, 0.0), 1.0)

        self.cooldown_start_step = cfg.cooldown_start_step
        self.cooldown_start_mult = (
            float(cfg.cooldown_start_mult) if cfg.cooldown_start_mult is not None else None
        )

        self.reheat_start_step = cfg.reheat_start_step
        self.reheat_start_mult = min(max(float(cfg.reheat_start_mult), 0.0), 1.0)
        self.muon_reheat_warmup_steps = max(0, int(cfg.muon_reheat_warmup_steps))
        self.adamw_reheat_warmup_steps = max(0, int(cfg.adamw_reheat_warmup_steps))
        self.precharge_zero_lr_steps = max(0, int(cfg.precharge_zero_lr_steps))

        self.adamw_mode = cfg.adamw_scheduler if cfg.adamw_scheduler is not None else self.mode
        self.adamw_wsd_power = (
            float(cfg.adamw_wsd_power) if cfg.adamw_wsd_power is not None else self.wsd_power
        )
        self.adamw_decay_ratio = (
            min(max(float(cfg.adamw_decay_ratio), 0.0), 1.0)
            if cfg.adamw_decay_ratio is not None
            else self.decay_ratio
        )
        self.adamw_min_lr_ratio = (
            min(max(float(cfg.adamw_min_lr_ratio), 0.0), 1.0)
            if cfg.adamw_min_lr_ratio is not None
            else self.min_lr_ratio
        )

    @property
    def is_decoupled_adamw(self) -> bool:
        """Return True when AdamW follows a distinct multiplier curve from Muon."""
        return (
            self.adamw_mode != self.mode
            or abs(self.adamw_wsd_power - self.wsd_power) > 1e-12
            or abs(self.adamw_decay_ratio - self.decay_ratio) > 1e-12
            or abs(self.adamw_min_lr_ratio - self.min_lr_ratio) > 1e-12
            or (
                self.reheat_start_step is not None
                and self.muon_reheat_warmup_steps != self.adamw_reheat_warmup_steps
            )
        )

    def _apply_reheat(self, step: int, base_mult: float, reheat_warmup_steps: int) -> float:
        """Apply optional `0`-LR precharge window followed by linear reheat blend onto `base_mult`."""
        if self.reheat_start_step is None or step < self.reheat_start_step:
            return base_mult
        if self.precharge_zero_lr_steps > 0 and step < self.reheat_start_step + self.precharge_zero_lr_steps:
            return 0.0
        if reheat_warmup_steps <= 0:
            return base_mult
        eff_start = self.reheat_start_step + self.precharge_zero_lr_steps
        elapsed = (step - eff_start) + 1
        if elapsed >= reheat_warmup_steps:
            return base_mult
        alpha = elapsed / float(reheat_warmup_steps)
        return (1.0 - alpha) * self.reheat_start_mult + alpha * base_mult

    def _eval_curve(
        self,
        step: int,
        *,
        mode: str,
        wsd_power: float,
        decay_ratio: float,
        min_lr_ratio: float,
    ) -> float:
        if (
            self.cooldown_start_step is not None
            and self.cooldown_start_mult is not None
            and step >= self.cooldown_start_step
        ):
            if step >= self.max_steps:
                return min_lr_ratio
            span = max(1, self.max_steps - self.cooldown_start_step)
            prog = min(1.0, (step - self.cooldown_start_step) / float(span))
            return min_lr_ratio + (self.cooldown_start_mult - min_lr_ratio) * (1.0 - prog)

        if step < self.warmup_steps and self.warmup_steps > 0:
            return float(step + 1) / float(self.warmup_steps)

        if mode == "constant":
            return 1.0

        if mode == "inv_sqrt":
            # Horizon-free anytime cooling: depends ONLY on `step`, `warmup_steps`, and `inv_sqrt_tau`
            # (zero `max_steps` dependence — extending a run to any horizon has zero seam).
            elapsed = max(0, step - self.warmup_steps)
            raw_mult = (1.0 + elapsed / self.inv_sqrt_tau) ** (-self.inv_sqrt_power)
            return max(min_lr_ratio, raw_mult)

        if step >= self.max_steps:
            return min_lr_ratio

        if mode == "cosine":
            denom = max(1, self.max_steps - self.warmup_steps)
            progress = (step - self.warmup_steps) / float(denom)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        if mode in (
            "wsd",
            "wsd_linear",
            "wsd_sqrt",
            "wsd_quad",
            "wsd_power",
            "wsd_hybrid",
        ):
            decay_steps = max(1, int(round(self.max_steps * decay_ratio)))
            decay_start = max(self.warmup_steps, self.max_steps - decay_steps)
            if step < decay_start:
                return 1.0
            progress = min(1.0, (step - decay_start) / float(max(1, self.max_steps - decay_start)))
            if mode == "wsd_linear":
                tail = 1.0 - progress
            elif mode == "wsd_sqrt":
                tail = 1.0 - math.sqrt(progress)
            elif mode == "wsd_quad":
                tail = (1.0 - progress) ** 2
            elif mode == "wsd_power":
                tail = (1.0 - progress) ** wsd_power
            elif mode == "wsd_hybrid":
                # C1-smooth Two-Regime Quadratic-to-Linear Hybrid:
                #   Phase 1 (0 <= p < p_k): Rapid convex quadratic cooling down to m_k at p_k.
                #   Phase 2 (p_k <= p <= 1): Linear Decay-to-Zero glide m_k * (1 - p) / (1 - p_k).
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
            return min_lr_ratio + (1.0 - min_lr_ratio) * tail

        raise ValueError(f"Unsupported scheduler mode: {mode!r}")

    def multiplier(self, step: int) -> float:
        """Compute primary (Muon) LR multiplier for 0-indexed optimizer `step`."""
        base = self._eval_curve(
            step,
            mode=self.mode,
            wsd_power=self.wsd_power,
            decay_ratio=self.decay_ratio,
            min_lr_ratio=self.min_lr_ratio,
        )
        return self._apply_reheat(step, base, self.muon_reheat_warmup_steps)

    def adamw_multiplier(self, step: int) -> float:
        """Compute AdamW LR multiplier for 0-indexed optimizer `step`."""
        if not self.is_decoupled_adamw:
            return self.multiplier(step)
        base = self._eval_curve(
            step,
            mode=self.adamw_mode,
            wsd_power=self.adamw_wsd_power,
            decay_ratio=self.adamw_decay_ratio,
            min_lr_ratio=self.adamw_min_lr_ratio,
        )
        return self._apply_reheat(step, base, self.adamw_reheat_warmup_steps)

    def step_optimizer(self, optimizer: SupportsLRMultiplier | object, step: int) -> float:
        """Apply LR multiplier(s) for `step` to `HybridMuonAdamW` and return Muon's multiplier."""
        mult = self.multiplier(step)
        if isinstance(optimizer, SupportsLRMultiplier):
            if self.is_decoupled_adamw:
                adam_mult = self.adamw_multiplier(step)
                optimizer.set_lr_multiplier(mult, adamw_multiplier=adam_mult)
            else:
                optimizer.set_lr_multiplier(mult)
        return mult
