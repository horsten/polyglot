"""Explicit-dtype `nn.Linear` wrapper replacing `torch.amp.autocast` (`nanochat`/`trio` pattern)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["ExplicitLinear", "convert_to_explicit_linear"]


class ExplicitLinear(nn.Linear):
    """`nn.Linear` subclass that casts `weight`/`bias` to `input.dtype` when `autocast` is disabled.

    When `torch.is_autocast_enabled()` is `True` or `self.weight.dtype == input.dtype` (e.g. CPU `FP32`
    or native `BF16` model parameters), delegates directly to `F.linear(input, self.weight, self.bias)`
    with zero overhead and `0`-ULP parity with `nn.Linear`.
    """

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if torch.is_autocast_enabled() or self.weight.dtype == input.dtype:
            return F.linear(input, self.weight, self.bias)
        w = self.weight.to(dtype=input.dtype)
        b = self.bias.to(dtype=input.dtype) if self.bias is not None else None
        return F.linear(input, w, b)

    @classmethod
    def from_linear(cls, mod: nn.Linear) -> ExplicitLinear:
        """Wrap an existing `nn.Linear`, sharing the exact `.weight` and `.bias` `nn.Parameter`s."""
        with torch.device("meta"):
            wrapped = cls(mod.in_features, mod.out_features, bias=False)
        wrapped.weight = mod.weight
        wrapped.bias = mod.bias
        return wrapped


def convert_to_explicit_linear(module: nn.Module) -> nn.Module:
    """Replace vanilla `nn.Linear` layers in `module` with `ExplicitLinear` (sharing parameters)."""
    for name, child in list(module.named_children()):
        convert_to_explicit_linear(child)
        if type(child) is nn.Linear:
            setattr(module, name, ExplicitLinear.from_linear(child))
    return module
