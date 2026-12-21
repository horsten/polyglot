"""Pure-PyTorch Batched Muon optimizer and Hybrid Muon + AdamW parameter routing.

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

Hardware Saturation via Shape-Batched 3D Newton-Schulz:
-------------------------------------------------------
In our 60.3M Transformer, all 108 hidden matrices share just **3 shapes**:
    - `72 × (512, 512)`   (all encoder/decoder Q, K, V, O projections)
    - `24 × (1792, 512)`  (all SwiGLU `w_gate` and `w_up` projections)
    - `12 × (512, 1792)`  (all SwiGLU `w_down` projections)

Looping over 108 matrices one-by-one in Python launches >2,000 tiny eager CUDA kernels
that bottleneck on CPU dispatch. Instead, `Muon.step()` groups matrices of identical shape,
updates momentum with fused multi-tensor `torch._foreach_*` ops, stacks each shape group
into a 3D `(K, M, N)` tensor, and runs `@torch.compile`-fused batched 3D Newton-Schulz GEMMs
across all `K` matrices simultaneously—saturating RTX 5090 Tensor Cores in ~15 kernel calls
while maintaining an identical per-parameter `state_dict`.

**Why AdamW handles the remaining ~14% of parameters:**
1. **Token & positional embeddings (`nn.Embedding`)**: Sparse row-lookup tables, not dense
   linear operators; orthogonalizing across vocabulary rows would corrupt unvisited tokens.
2. **Vocabulary readout (`lm_head`)**: Maps hidden states to discrete token logits, where
   per-coordinate second-moment scaling (AdamW) stabilizes rare-token logits.
3. **1D normalization scales & biases (`RMSNorm`, `LayerNorm`, biases)**: Vector/scalar
   parameters have no 2D singular spectrum and use AdamW with `weight_decay=0.0`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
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
    """Approximate `U @ V^T` for 2D `(M, N)` or batched 3D `(K, M, N)` matrices.

    Runs in `bfloat16` so all 5 quintic Gram products execute on Tensor Cores.
    For tall matrices (`rows > cols`, e.g. SwiGLU `1792 x 512`), transposes the last two
    axes first so `X @ X^T` uses the smaller `512 x 512` Gram matrix.
    """
    if g.ndim not in (2, 3):
        raise ValueError(
            f"Newton-Schulz orthogonalization expects a 2D or batched 3D tensor, got {g.ndim}D."
        )

    a, b, c = coeffs
    x = g.bfloat16()
    transposed = g.size(-2) > g.size(-1)
    if transposed:
        x = x.mT

    # Divide each matrix by its Frobenius norm (>= spectral norm) so singular values lie in [0, 1]
    frob_norm = torch.linalg.matrix_norm(x, ord="fro", keepdim=True)
    x = x / (frob_norm + eps)

    for _ in range(steps):
        gram = x @ x.mT
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x

    if transposed:
        x = x.mT
    return x


_COMPILED_NS5_FN: Callable[..., torch.Tensor] | None = None


def _run_newton_schulz5(
    g: torch.Tensor,
    steps: int,
    eps: float,
    use_compile: bool,
) -> torch.Tensor:
    """Dispatch to `@torch.compile`-fused Newton-Schulz on CUDA when enabled."""
    global _COMPILED_NS5_FN
    if use_compile and g.is_cuda:
        if _COMPILED_NS5_FN is None:
            _COMPILED_NS5_FN = torch.compile(zeropower_via_newtonschulz5)
        return _COMPILED_NS5_FN(g, steps, eps)
    return zeropower_via_newtonschulz5(g, steps=steps, eps=eps)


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
    """Shape-batched pure-PyTorch Muon optimizer for 2D hidden-layer weight matrices."""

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
        compile_ns: bool = True,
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
            compile_ns=compile_ns,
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
            compile_ns: bool = group.get("compile_ns", True)

            # Bucket active parameters by (shape, dtype, device) for batched 3D orthogonalization
            buckets: dict[
                tuple[torch.Size, torch.dtype, torch.device],
                tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
            ] = {}

            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                key = (p.shape, p.dtype, p.device)
                if key not in buckets:
                    buckets[key] = ([], [], [])
                p_list, g_list, b_list = buckets[key]
                p_list.append(p)
                g_list.append(p.grad)
                b_list.append(state["momentum_buffer"])

            for (shape, dtype, _device), (ps, gs, bufs) in buckets.items():
                # 1. Fused multi-tensor momentum accumulation: B_t = mu * B_{t-1} + G_t
                torch._foreach_mul_(bufs, momentum)
                torch._foreach_add_(bufs, gs)
                update_inputs = (
                    torch._foreach_add(gs, bufs, alpha=momentum) if nesterov else bufs
                )

                # 2. Batched 3D Newton-Schulz orthogonalization across all matrices sharing `shape`
                if len(update_inputs) == 1:
                    ortho = _run_newton_schulz5(
                        update_inputs[0], steps=ns_steps, eps=eps, use_compile=compile_ns
                    )
                    ortho_list = [ortho.to(dtype)]
                else:
                    stacked = torch.stack(update_inputs, dim=0)
                    ortho_3d = _run_newton_schulz5(
                        stacked, steps=ns_steps, eps=eps, use_compile=compile_ns
                    )
                    ortho_list = list(ortho_3d.to(dtype).unbind(dim=0))

                # 3. Fused multi-tensor decoupled weight decay & orthogonalized step
                if wd != 0.0:
                    torch._foreach_mul_(ps, 1.0 - lr * wd)

                effective_lr = lr * compute_muon_lr_scale(shape, lr_scale_mode)
                torch._foreach_add_(ps, ortho_list, alpha=-effective_lr)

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
        *,
        compile_muon: bool = True,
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
                    compile_ns=compile_muon,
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
