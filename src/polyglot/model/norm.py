"""Modular normalization layers (RMSNorm and LayerNorm).

Modern Transformers typically use Pre-Norm RMSNorm (Zhang & Sennrich, 2019), which omits
mean-centering and bias parameters, reducing memory bandwidth by ~30% compared to
LayerNorm while matching or improving training stability.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from polyglot.config import NormType


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    Formula:
        RMSNorm(x) = (x / sqrt(mean(x^2) + eps)) * weight

    Delegates to PyTorch's fused `F.rms_norm` kernel on CUDA while maintaining an
    explicit `weight` parameter vector (routed to AdamW with zero weight decay).
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(dtype=x.dtype)
        return F.rms_norm(x, (self.dim,), w, self.eps)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, eps={self.eps}"


def build_norm(dim: int, norm_type: NormType = "rmsnorm", eps: float = 1e-6) -> nn.Module:
    """Factory for constructing the configured normalization layer."""
    if norm_type == "rmsnorm":
        return RMSNorm(dim=dim, eps=eps)
    if norm_type == "layernorm":
        return nn.LayerNorm(normalized_shape=dim, eps=eps)
    raise ValueError(f"Unknown norm_type: {norm_type!r}")
