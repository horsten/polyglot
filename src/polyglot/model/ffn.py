"""Modular feed-forward networks (SwiGLU, GELU, ReLU).

Design note for Muon optimization:
    In some LLM codebases, `w_gate` and `w_up` in SwiGLU are concatenated into a single
    `nn.Linear(d_model, 2 * d_ff)` matrix. Here we intentionally keep `w_gate`, `w_up`,
    and `w_down` as **three separate 2D matrices**. Muon applies Newton-Schulz
    orthogonalization to each parameter tensor independently; keeping the gating and
    value projections separate ensures each projection's singular-value spectrum is
    orthogonalized in its own subspace rather than coupling two distinct roles.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from polyglot.config import FFNType, ModelConfig


class SwiGLUFFN(nn.Module):
    """SwiGLU gated feed-forward network (Shazeer, 2020).

    Formula:
        FFN_SwiGLU(x) = (SiLU(x @ W_gate^T) * (x @ W_up^T)) @ W_down^T
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=bias)
        self.w_up = nn.Linear(d_model, d_ff, bias=bias)
        self.w_down = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.w_down(self.dropout(gated))


class StandardFFN(nn.Module):
    """Two-layer Transformer MLP with GELU, ReLU, or Squared ReLU (`relu_sq`) activation."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        activation: str = "gelu",
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if activation not in ("gelu", "relu", "relu_sq"):
            raise ValueError(f"Unsupported activation: {activation!r}")
        self.activation = activation
        self.w_in = nn.Linear(d_model, d_ff, bias=bias)
        self.w_out = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.w_in(x)
        if self.activation == "gelu":
            hidden = F.gelu(z)
        elif self.activation == "relu_sq":
            hidden = F.relu(z).square()
        else:
            hidden = F.relu(z)
        return self.w_out(self.dropout(hidden))


def build_ffn(
    cfg: ModelConfig,
    *,
    ffn_type: FFNType | None = None,
    d_ff: int | None = None,
) -> nn.Module:
    """Factory for constructing the configured feed-forward block."""
    eff_type = cfg.ffn_type if ffn_type is None else ffn_type
    eff_d_ff = cfg.d_ff if d_ff is None else d_ff
    if eff_type == "swiglu":
        return SwiGLUFFN(
            d_model=cfg.d_model,
            d_ff=eff_d_ff,
            dropout=cfg.dropout,
            bias=cfg.bias,
        )
    if eff_type in ("gelu", "relu", "relu_sq"):
        return StandardFFN(
            d_model=cfg.d_model,
            d_ff=eff_d_ff,
            activation=eff_type,
            dropout=cfg.dropout,
            bias=cfg.bias,
        )
    raise ValueError(f"Unknown ffn_type: {eff_type!r}")
