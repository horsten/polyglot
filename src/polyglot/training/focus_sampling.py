"""Decoupled Muon-Focus / AdamW-Calibrate knife-edge token sampling (`Probe A`).

Computes zero-copy top-2 true-vs-rival decision margins `m_t = z_{t, y_t} - max_{v != y_t} z_{t, v}`
in `@torch.no_grad()` and applies mean-normalized focus weights strictly upstream of the final
readout normalization and `lm_head` via a tensor backward hook on `x_gate = x_trunk.clone()`.

Consequently:
  - Readout `decoder_norm` / `final_norm` and `lm_head` receive the 100% unweighted proper-scoring
    gradient `grad L_unif` (preserving Law-8 unit temperature calibration `T* == 1.000`).
  - All 2D trunk matrices (optimized by Muon / EquiMuon) and input token embeddings receive the
    exact knife-edge-focused gradient `grad L_focus` with zero extra matmul GEMMs and zero graph
    breaks inside the compiled trunk.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocusSamplingStats(NamedTuple):
    """Per-microbatch diagnostic scalars for knife-edge token focus sampling."""

    knife_frac: float
    w_max: float


def compute_focus_blend_rho(step: int, warmup_steps: int) -> float:
    """Compute linear warmup blend `rho = min(1.0, step / warmup)` (`1.0` when `warmup <= 0`)."""
    if warmup_steps <= 0:
        return 1.0
    if step <= 0:
        return 0.0
    return min(1.0, float(step) / float(warmup_steps))


@torch.no_grad()
def compute_knife_edge_focus_weights(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int,
    easy_floor: float = 0.30,
    boost: float = 2.20,
    margin_center: float = 0.25,
    margin_width: float = 1.50,
    outlier_floor: float = 0.50,
    blend_rho: float = 1.0,
) -> tuple[torch.Tensor, FocusSamplingStats]:
    """Compute mean-normalized knife-edge focus weights over valid target positions.

    Uses `topk(2, dim=-1)` on valid rows so no `[N, V]` clone or in-place logit masking is needed.
    Invalid/padding positions (`targets == ignore_index`) receive weight `0.0`, while valid
    positions satisfy `w[valid].mean() == 1.0`.
    """
    if logits.ndim < 1 or logits.shape[:-1] != targets.shape:
        raise ValueError(
            f"logits shape {tuple(logits.shape)} is incompatible with targets shape {tuple(targets.shape)}."
        )

    vocab_size = logits.size(-1)
    logits_flat = logits.reshape(-1, vocab_size)
    targets_flat = targets.reshape(-1)
    valid = targets_flat.ne(ignore_index)

    if not bool(valid.any()):
        return (
            torch.zeros(targets.shape, dtype=torch.float32, device=logits.device),
            FocusSamplingStats(knife_frac=0.0, w_max=0.0),
        )

    z_v = logits_flat[valid].float()
    y_v = targets_flat[valid]

    if vocab_size >= 2:
        top2_vals, top2_idx = z_v.topk(2, dim=-1)
        z_true = z_v.gather(1, y_v.unsqueeze(1)).squeeze(1)
        z_rival = torch.where(top2_idx[:, 0].eq(y_v), top2_vals[:, 1], top2_vals[:, 0])
        m = z_true - z_rival
    else:
        m = torch.zeros(y_v.shape, dtype=torch.float32, device=logits.device)

    m0 = float(margin_center)
    width = float(margin_width)
    ef = float(easy_floor)
    bst = float(boost)
    of = float(outlier_floor)

    diff = m - m0
    w_pos = ef + (bst - ef) * torch.exp(-0.5 * (diff / width).square())
    w_neg = of + (bst - of) * torch.exp(-0.5 * (diff / (2.0 * width)).square())
    w_raw = torch.where(m >= m0, w_pos, w_neg)

    w_norm = w_raw * (float(w_raw.numel()) / w_raw.sum().clamp_min(1e-8))
    rho = min(1.0, max(0.0, float(blend_rho)))
    w_valid = (1.0 - rho) + rho * w_norm

    if z_v.size(0) == targets_flat.numel():
        w_out = w_valid.reshape(targets.shape)
    else:
        w_flat = torch.zeros(targets_flat.shape, dtype=torch.float32, device=logits.device)
        w_flat[valid] = w_valid
        w_out = w_flat.reshape(targets.shape)

    knife_frac = float((m.abs() <= 1.5).to(torch.float32).mean().item())
    w_max = float(w_valid.max().item())
    return w_out, FocusSamplingStats(knife_frac=knife_frac, w_max=w_max)


def forward_split_readout_loss(
    x_trunk: torch.Tensor,
    targets: torch.Tensor,
    *,
    norm_module: nn.Module,
    lm_head: nn.Module,
    ignore_index: int,
    label_smoothing: float = 0.0,
    cast_logits_fp32: bool = False,
    easy_floor: float = 0.30,
    boost: float = 2.20,
    margin_center: float = 0.25,
    margin_width: float = 1.50,
    outlier_floor: float = 0.50,
    blend_rho: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, FocusSamplingStats]:
    """Run eager readout (`norm_module -> lm_head -> CE`) and attach focus backward hook on `x_gate`."""
    x_gate = x_trunk.clone()
    h = norm_module(x_gate)
    logits = lm_head(h)
    ce_logits = logits.float() if cast_logits_fp32 else logits
    unif_loss = F.cross_entropy(
        ce_logits.reshape(-1, ce_logits.size(-1)),
        targets.reshape(-1),
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
    )
    w_focus, stats = compute_knife_edge_focus_weights(
        logits.detach(),
        targets,
        ignore_index=ignore_index,
        easy_floor=easy_floor,
        boost=boost,
        margin_center=margin_center,
        margin_width=margin_width,
        outlier_floor=outlier_floor,
        blend_rho=blend_rho,
    )
    if x_gate.requires_grad:
        w_scale = w_focus.unsqueeze(-1)
        x_gate.register_hook(lambda g, ws=w_scale: g * ws.to(dtype=g.dtype))
    return unif_loss, logits, w_focus, stats
