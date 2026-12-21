"""Pure-PyTorch Muon optimizer and Hybrid Muon + AdamW parameter routing.

Background — Why Muon for 2D Matrices and AdamW for the Rest?
-------------------------------------------------------------
In a Transformer, ~86% of parameters are dense 2D linear maps (`W in R^{d_out x d_in}`)
inside attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and feed-forward layers
(`w_gate`, `w_up`, `w_down`). Standard SGD/Adam updates of a weight matrix are typically
dominated by a handful of large singular values, leaving lower-energy singular directions
under-updated.

**Muon** (MomentUm Orthogonalized by Newton-schulz; Keller Jordan et al., 2024) replaces
the momentum matrix `G = U @ Sigma @ V^T` with its nearest semi-orthogonal matrix `U @ V^T`
by running 5 iterations of a quintic Newton-Schulz polynomial in `bfloat16`—requiring only
fast Tensor Core matrix multiplications and *zero* SVD calls. Every active singular
direction receives an update of approximately unit spectral scale.

**Why AdamW handles the remaining ~14% of parameters:**
1. **Token & positional embeddings (`nn.Embedding`)**: Although stored as a 2D tensor
   `(vocab_size, d_model)`, an embedding table is a *sparse row lookup dictionary*, not a
   dense linear transformation. Orthogonalizing across vocabulary rows would couple and
   corrupt unvisited token vectors on every step.
2. **Vocabulary readout (`lm_head`)**: Maps hidden states onto class logits over discrete
   tokens; per-coordinate second-moment adaptation (AdamW) stabilizes rare-token logits.
3. **1D normalization scales & biases (`RMSNorm`, `LayerNorm`, biases)**: Vector/scalar
   parameters have no 2D singular spectrum and should use AdamW with `weight_decay=0.0`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from polyglot.config import MuonLRScaleType, OptimConfig

NS_DEFAULT_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)


def zeropower_via_newtonschulz5(
    g: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    coeffs: tuple[float, float, float] = NS_DEFAULT_COEFFS,
) -> torch.Tensor:
    """Approximate `U @ V^T` for 2D matrix `g = U @ Sigma @ V^T` via quintic Newton-Schulz.

    Runs in `bfloat16` so all 5 cubic/quintic Gram products execute on Tensor Cores.
    For tall matrices (`rows > cols`, e.g. SwiGLU `1792 x 512`), transposes first so the
    Gram matrix `X @ X^T` uses the smaller `512 x 512` dimension.
    """
    if g.ndim != 2:
        raise ValueError(f"Newton-Schulz orthogonalization expects a 2D matrix, got {g.ndim}D.")

    a, b, c = coeffs
    x = g.bfloat16()
    transposed = g.size(0) > g.size(1)
    if transposed:
        x = x.mT

    # Ensure all singular values lie in [0, 1] by dividing by Frobenius norm (>= spectral norm)
    x = x / (x.norm() + eps)

    for _ in range(steps):
        gram = x @ x.mT
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x

    if transposed:
        x = x.mT
    return x


def compute_muon_lr_scale(
    shape: torch.Size | tuple[int, int],
    mode: MuonLRScaleType = "spectral",
) -> float:
    """Compute rectangular matrix learning-rate adjustment factor for `(d_out, d_in)`."""
    d_out, d_in = int(shape[0]), int(shape[1])
    if mode == "spectral":
        # Keller Jordan's original spectral scaling (paired with lr ≈ 0.02)
        return math.sqrt(max(1.0, d_out / d_in))
    if mode == "rms_adamw":
        # Moonshot / Liu et al. (2025) AdamW-RMS matching scaling (paired with lr ≈ 1e-3)
        return 0.2 * math.sqrt(max(d_out, d_in))
    if mode == "none":
        return 1.0
    raise ValueError(f"Unknown Muon LR scale mode: {mode!r}")


class Muon(torch.optim.Optimizer):
    """Clean pure-PyTorch Muon optimizer for 2D hidden-layer weight matrices."""

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float = 0.02,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-7,
        lr_scale: MuonLRScaleType = "spectral",
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            eps=eps,
            lr_scale=lr_scale,
        )
        super().__init__(params, defaults)

        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(
                        f"Muon only supports 2D matrix parameters; got shape {tuple(p.shape)}."
                    )

    @torch.no_grad()
    def step(self, closure: Any = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            wd: float = group["weight_decay"]
            momentum: float = group["momentum"]
            nesterov: bool = group["nesterov"]
            ns_steps: int = group["ns_steps"]
            eps: float = group["eps"]
            lr_scale_mode: MuonLRScaleType = group["lr_scale"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)

                buf: torch.Tensor = state["momentum_buffer"]
                buf.mul_(momentum).add_(g)
                update_input = g.add(buf, alpha=momentum) if nesterov else buf

                ortho_update = zeropower_via_newtonschulz5(
                    update_input,
                    steps=ns_steps,
                    eps=eps,
                )

                # Decoupled weight decay
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                effective_lr = lr * compute_muon_lr_scale(p.shape, lr_scale_mode)
                p.add_(ortho_update.to(p.dtype), alpha=-effective_lr)

        return loss


@dataclass
class ParameterRouting:
    """Detailed audit of which model parameters are routed to Muon vs. AdamW."""

    muon_params: list[nn.Parameter] = field(default_factory=list)
    muon_names: list[str] = field(default_factory=list)
    adamw_decay_params: list[nn.Parameter] = field(default_factory=list)
    adamw_decay_names: list[str] = field(default_factory=list)
    adamw_nodecay_params: list[nn.Parameter] = field(default_factory=list)
    adamw_nodecay_names: list[str] = field(default_factory=list)

    @property
    def muon_numel(self) -> int:
        return sum(p.numel() for p in self.muon_params)

    @property
    def adamw_decay_numel(self) -> int:
        return sum(p.numel() for p in self.adamw_decay_params)

    @property
    def adamw_nodecay_numel(self) -> int:
        return sum(p.numel() for p in self.adamw_nodecay_params)

    @property
    def adamw_numel(self) -> int:
        return self.adamw_decay_numel + self.adamw_nodecay_numel

    @property
    def total_numel(self) -> int:
        return self.muon_numel + self.adamw_numel

    @property
    def muon_percentage(self) -> float:
        return 100.0 * self.muon_numel / max(1, self.total_numel)


def partition_parameters(model: nn.Module) -> ParameterRouting:
    """Partition `model` trainable parameters into Muon (2D hidden matrices) and AdamW."""
    # Collect exact parameter IDs belonging to any nn.Embedding or readout lm_head
    non_muon_2d_ids: set[int] = set()
    for module_name, module in model.named_modules():
        if isinstance(module, nn.Embedding):
            non_muon_2d_ids.add(id(module.weight))
        elif module_name == "lm_head" or module_name.endswith(".lm_head"):
            for p in module.parameters(recurse=False):
                non_muon_2d_ids.add(id(p))

    routing = ParameterRouting()
    seen_ids: set[int] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))

        is_hidden_matrix = (
            param.ndim == 2
            and id(param) not in non_muon_2d_ids
            and "embedding" not in name
            and "lm_head" not in name
        )
        if is_hidden_matrix:
            routing.muon_params.append(param)
            routing.muon_names.append(name)
        elif param.ndim >= 2:
            routing.adamw_decay_params.append(param)
            routing.adamw_decay_names.append(name)
        else:
            routing.adamw_nodecay_params.append(param)
            routing.adamw_nodecay_names.append(name)

    return routing


class HybridMuonAdamW:
    """Unified optimizer wrapper pairing Muon (2D matrices) with AdamW (embeddings/norms/biases)."""

    def __init__(
        self,
        model: nn.Module,
        cfg: OptimConfig,
    ) -> None:
        self.cfg = cfg
        self.routing = partition_parameters(model)
        self.optimizers: list[torch.optim.Optimizer] = []

        # 1. Muon optimizer for all 2D hidden Transformer matrices
        self.muon_opt: torch.optim.Optimizer | None = None
        if self.routing.muon_params:
            if cfg.muon_backend == "torch":
                if not hasattr(torch.optim, "Muon"):
                    raise RuntimeError(
                        "torch.optim.Muon is not available in this PyTorch version; "
                        "set optim.muon_backend='custom'."
                    )
                adjust_map = {
                    "spectral": "original",
                    "rms_adamw": "match_rms_adamw",
                    "none": "original",
                }
                self.muon_opt = torch.optim.Muon(
                    self.routing.muon_params,
                    lr=cfg.muon_lr,
                    weight_decay=cfg.muon_weight_decay,
                    momentum=cfg.muon_momentum,
                    nesterov=cfg.muon_nesterov,
                    ns_steps=cfg.muon_ns_steps,
                    adjust_lr_fn=adjust_map[cfg.muon_lr_scale],
                )
            else:
                self.muon_opt = Muon(
                    self.routing.muon_params,
                    lr=cfg.muon_lr,
                    weight_decay=cfg.muon_weight_decay,
                    momentum=cfg.muon_momentum,
                    nesterov=cfg.muon_nesterov,
                    ns_steps=cfg.muon_ns_steps,
                    lr_scale=cfg.muon_lr_scale,
                )
            for group in self.muon_opt.param_groups:
                group["initial_lr"] = cfg.muon_lr
                group["role"] = "muon"
            self.optimizers.append(self.muon_opt)

        # 2. AdamW optimizer for embeddings/head (with decay) and 1D norms/biases (no decay)
        adamw_groups: list[dict[str, Any]] = []
        if self.routing.adamw_decay_params:
            adamw_groups.append(
                {
                    "params": self.routing.adamw_decay_params,
                    "weight_decay": cfg.adamw_weight_decay,
                    "initial_lr": cfg.adamw_lr,
                    "role": "adamw_decay",
                }
            )
        if self.routing.adamw_nodecay_params:
            adamw_groups.append(
                {
                    "params": self.routing.adamw_nodecay_params,
                    "weight_decay": 0.0,
                    "initial_lr": cfg.adamw_lr,
                    "role": "adamw_nodecay",
                }
            )

        self.adamw_opt: torch.optim.AdamW | None = None
        if adamw_groups:
            all_cuda = all(
                p.is_cuda
                for g in adamw_groups
                for p in g["params"]
            )
            self.adamw_opt = torch.optim.AdamW(
                adamw_groups,
                lr=cfg.adamw_lr,
                betas=cfg.adamw_betas,
                eps=cfg.adamw_eps,
                fused=all_cuda,
            )
            self.optimizers.append(self.adamw_opt)

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return [g for opt in self.optimizers for g in opt.param_groups]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def set_lr_multiplier(self, multiplier: float) -> None:
        """Scale both Muon and AdamW base learning rates proportionally."""
        for group in self.param_groups:
            group["lr"] = float(group["initial_lr"]) * multiplier

    def current_lrs(self) -> dict[str, float]:
        lrs: dict[str, float] = {}
        if self.muon_opt is not None:
            lrs["muon"] = float(self.muon_opt.param_groups[0]["lr"])
        if self.adamw_opt is not None:
            lrs["adamw"] = float(self.adamw_opt.param_groups[0]["lr"])
        return lrs

    def state_dict(self) -> dict[str, Any]:
        return {
            "muon": self.muon_opt.state_dict() if self.muon_opt is not None else None,
            "adamw": self.adamw_opt.state_dict() if self.adamw_opt is not None else None,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if self.muon_opt is not None and state.get("muon") is not None:
            self.muon_opt.load_state_dict(state["muon"])
        if self.adamw_opt is not None and state.get("adamw") is not None:
            self.adamw_opt.load_state_dict(state["adamw"])
