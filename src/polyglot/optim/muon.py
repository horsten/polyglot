"""Pure-PyTorch Batched Muon Optimizer (Newton-Schulz & Polar Express + NorMuon + Cautious WD).

Background — Why Muon for 2D Matrices and AdamW for the Rest?
-------------------------------------------------------------
In a Transformer, ~86% of parameters are dense 2D linear maps (`W in R^{d_out x d_in}`)
inside attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and feed-forward layers
(`w_gate`, `w_up`, `w_down`). Standard SGD/Adam updates of a weight matrix are typically
dominated by a handful of large singular values, leaving lower-energy singular directions
under-updated—especially in warm momentum buffers mid-training, where coherent directional
drift collapses pre-orthogonalization stable rank below `3 / 512` (>8,000x top/tail ratio).

**Muon** replaces the momentum matrix `G = U @ Sigma @ V^T` with a semi-orthogonal matrix
`U @ S' @ V^T` (`S' ≈ I`) in `bfloat16` using only Tensor Core matrix multiplications and
*zero* SVD calls. Polyglot supports two modular orthogonalizers (`optim.muon_ortho`):

1. **`"newton_schulz"` (Stationary Quintic NS; Keller Jordan et al., 2024)**:
   Repeats fixed coefficients `(3.4445, -4.7750, 2.0315)` for `ns_steps` (default `5`).
   Maximizes initial slope (`3.4445`), mapping singular values rapidly into `[0.68, 1.20]`
   (limit-cycle band since `3.4445 - 4.7750 + 2.0315 = 0.701 != 1`).
2. **`"polar_express"` (Step-Varying Minimax Sign Schedule; Amsel et al., 2025, `arxiv:2505.16932`)**:
   Uses a Remez-optimized per-step quintic schedule (`5`, `6`, `8`, `16`, or arbitrary `k`
   steps): opens with a steep `8.16x` kick at step 1 to rescue tiny (`1e-4`..`1e-5`) tail
   singular values, tapers intermediate slopes, and finishes with classical Newton-Schulz
   `(1.875, -1.25, 0.375)` (`1.875 - 1.25 + 0.375 = 1.000` fixed point) so all singular
   values converge tightly onto `1.000` without limit-cycle oscillation.

Optional Trio / Modded-NanoGPT Enhancements:
--------------------------------------------
- **`muon_normuon=True`** (NorMuon; `arxiv:2510.05491`): Maintains a factored row/column
  second-moment EMA (`beta2=0.9`) *after* orthogonalization to equalize per-neuron update
  variance while strictly preserving total Frobenius update norm.
- **`muon_cautious_wd=True`**: Applies decoupled weight decay only on coordinates where
  the update and weight share the same sign (`(update * weight) >= 0`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
import json
import math
import os
from pathlib import Path
from typing import Any, overload

import torch
import torch.nn as nn

from polyglot.config import MuonLRScaleType, MuonOrthoType, OptimConfig

# Fused C++ ATen multi-tensor kernels (used by PyTorch's built-in optimizers; omitted from `torch.__all__`)
_foreach_mul_ = torch._foreach_mul_  # pyright: ignore[reportPrivateImportUsage]
_foreach_add_ = torch._foreach_add_  # pyright: ignore[reportPrivateImportUsage]
_foreach_add = torch._foreach_add  # pyright: ignore[reportPrivateImportUsage]
_foreach_copy_ = torch._foreach_copy_  # pyright: ignore[reportPrivateImportUsage]
_foreach_zero_ = torch._foreach_zero_  # pyright: ignore[reportPrivateImportUsage]

NS_DEFAULT_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)

# 200-decimal-digit (`~664`-bit) Chebyshev-equioscillation Polar Express schedules rounded once to
# IEEE-754 float64 (`l0=1e-3, safety_factor=2e-2, cushion=2e-2`; Amsel et al., 2025). Pre-seeded in
# `_POLAR_EXPRESS_MEM_CACHE`; any unseen `steps >= 1` is computed on the fly to 200 digits via
# `compute_polar_express_schedule()` and cached both in memory and on disk across runs.
POLAR_EXPRESS_5: tuple[tuple[float, float, float], ...] = (
    (8.156554524902461, -22.483292925577945, 15.878769915207455),
    (4.042929935166728, -2.808917465908707, 0.5000178451051303),
    (3.8916678022926634, -2.772484153217686, 0.5060648178503394),
    (3.285753657755655, -2.368129493342538, 0.4644902423300309),
    (2.3465413258596386, -1.7097828382687073, 0.4232355116930525),
)

POLAR_EXPRESS_6: tuple[tuple[float, float, float], ...] = (
    (8.156554524902461, -22.483292925577945, 15.878769915207455),
    (4.042929935166728, -2.808917465908707, 0.5000178451051303),
    (3.8916678022926634, -2.772484153217686, 0.5060648178503394),
    (3.285753657755655, -2.368129493342538, 0.4644902423300309),
    (2.300530711627097, -1.61116655572584, 0.3833374427545273),
    (1.9003834757310234, -1.2779237188293036, 0.3778031533636305),
)

POLAR_EXPRESS_8: tuple[tuple[float, float, float], ...] = (
    (8.156554524902461, -22.483292925577945, 15.878769915207455),
    (4.042929935166728, -2.808917465908707, 0.5000178451051303),
    (3.8916678022926634, -2.772484153217686, 0.5060648178503394),
    (3.285753657755655, -2.368129493342538, 0.4644902423300309),
    (2.300530711627097, -1.61116655572584, 0.3833374427545273),
    (1.8631210546382584, -1.2042160621002702, 0.342187956052337),
    (1.8382572152253895, -1.1779263289550062, 0.3396513038643317),
    (1.875000001185555, -1.2500000013172834, 0.37500000013172835),
)

POLAR_EXPRESS_16: tuple[tuple[float, float, float], ...] = (
    (8.156554524902461, -22.483292925577945, 15.878769915207455),
    (4.042929935166728, -2.808917465908707, 0.5000178451051303),
    (3.8916678022926634, -2.772484153217686, 0.5060648178503394),
    (3.285753657755655, -2.368129493342538, 0.4644902423300309),
    (2.300530711627097, -1.61116655572584, 0.3833374427545273),
    (1.8631210546382584, -1.2042160621002702, 0.342187956052337),
    (1.8382572152253895, -1.1779263289550062, 0.3396513038643317),
    (1.8382352952799559, -1.1779029194251112, 0.33964905380552884),
    (1.838235294477816, -1.1779029185684535, 0.33964905372318965),
    (1.8382352944762246, -1.177902918566754, 0.3396490537230263),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8750000003657445, -1.250000000406383, 0.37500000004063827),
)

POLAR_EXPRESS_32: tuple[tuple[float, float, float], ...] = (
    (8.156554524902461, -22.483292925577945, 15.878769915207455),
    (4.042929935166728, -2.808917465908707, 0.5000178451051303),
    (3.8916678022926634, -2.772484153217686, 0.5060648178503394),
    (3.285753657755655, -2.368129493342538, 0.4644902423300309),
    (2.300530711627097, -1.61116655572584, 0.3833374427545273),
    (1.8631210546382584, -1.2042160621002702, 0.342187956052337),
    (1.8382572152253895, -1.1779263289550062, 0.3396513038643317),
    (1.8382352952799559, -1.1779029194251112, 0.33964905380552884),
    (1.838235294477816, -1.1779029185684535, 0.33964905372318965),
    (1.8382352944762246, -1.177902918566754, 0.3396490537230263),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8382352944762201, -1.1779029185667493, 0.33964905372302584),
    (1.8750000003657445, -1.250000000406383, 0.37500000004063827),
)

_PE_DEFAULT_L0 = "1e-3"
_PE_DEFAULT_SAFETY_FACTOR = "2e-2"
_PE_DEFAULT_CUSHION = "2e-2"

_POLAR_EXPRESS_MEM_CACHE: dict[
    tuple[int, str, str, str], tuple[tuple[float, float, float], ...]
] = {
    (5, _PE_DEFAULT_L0, _PE_DEFAULT_SAFETY_FACTOR, _PE_DEFAULT_CUSHION): POLAR_EXPRESS_5,
    (6, _PE_DEFAULT_L0, _PE_DEFAULT_SAFETY_FACTOR, _PE_DEFAULT_CUSHION): POLAR_EXPRESS_6,
    (8, _PE_DEFAULT_L0, _PE_DEFAULT_SAFETY_FACTOR, _PE_DEFAULT_CUSHION): POLAR_EXPRESS_8,
    (16, _PE_DEFAULT_L0, _PE_DEFAULT_SAFETY_FACTOR, _PE_DEFAULT_CUSHION): POLAR_EXPRESS_16,
    (32, _PE_DEFAULT_L0, _PE_DEFAULT_SAFETY_FACTOR, _PE_DEFAULT_CUSHION): POLAR_EXPRESS_32,
}


def _default_pe_disk_cache_path() -> Path:
    """Resolve persistent JSON cache path for on-the-fly Polar Express schedules."""
    env_override = os.environ.get("POLYGLOT_PE_CACHE_PATH")
    if env_override:
        return Path(env_override)
    repo_root = Path(__file__).resolve().parents[3]
    if (repo_root / "pyproject.toml").is_file():
        return repo_root / "data" / ".cache" / "polar_express_schedules.json"
    xdg_cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return xdg_cache / "polyglot" / "polar_express_schedules.json"


def compute_polar_express_schedule(
    steps: int,
    *,
    l0: str = _PE_DEFAULT_L0,
    safety_factor: str = _PE_DEFAULT_SAFETY_FACTOR,
    cushion: str = _PE_DEFAULT_CUSHION,
    prec: int = 200,
) -> tuple[tuple[float, float, float], ...]:
    """Derive the `steps`-stage Polar Express minimax schedule at `prec` decimal digits (`~664` bits).

    Solves the factored Chebyshev 4-point equioscillation system on `[max(l_k, cushion * u_k), u_k]`
    using Python's C-accelerated `decimal` arithmetic (`prec=200` digits, eliminating `(1 - alpha)^2`
    catastrophic cancellation at deep step counts) and rounds once to IEEE-754 `float64`.
    """
    if steps <= 0:
        return ()
    if prec < 50:
        raise ValueError(f"prec must be >= 50 decimal digits, got {prec}")

    with localcontext() as ctx:
        ctx.prec = prec
        one = Decimal(1)
        two = Decimal(2)
        three = Decimal(3)
        four = Decimal(4)
        five = Decimal(5)
        six = Decimal(6)
        ten = Decimal(10)
        near_one_tol = ten ** (-(prec - 20))
        secant_tol = ten ** (-(prec - 15))
        eq_tol = ten ** (-(prec - 25))

        l_cur = Decimal(l0)
        u_cur = one
        sf = one + Decimal(safety_factor)
        sf3 = sf * sf * sf
        sf5 = sf3 * sf * sf
        cush = Decimal(cushion)

        schedule: list[tuple[float, float, float]] = []
        for stage in range(steps):
            eff_l = l_cur if l_cur >= u_cur * cush else u_cur * cush
            lt = eff_l / u_cur
            u2 = u_cur * u_cur
            u4 = u2 * u2

            if abs(one - lt) <= near_one_tol:
                A = five * u4
                B = -(ten / three) * u2
            else:
                lt2 = lt * lt
                lt3 = lt2 * lt

                def beta_of(a: Decimal) -> Decimal:
                    a2 = a * a
                    num = two * a2 * a + four * a2 + six * a + three
                    den = five * (two * a + one)
                    return (num / den).sqrt()

                def residual(a: Decimal) -> Decimal:
                    b = beta_of(a)
                    b2 = b * b
                    num = two * b2 * b + four * lt * b2 + six * lt2 * b + three * lt3
                    den = five * (two * b + lt)
                    return a * a - (num / den)

                lo, hi = lt, one
                for _ in range(55):
                    mid = (lo + hi) / two
                    if residual(mid) < 0:
                        lo = mid
                    else:
                        hi = mid

                x0, x1 = lo, hi
                f0, f1 = residual(x0), residual(x1)
                alpha = (x0 + x1) / two
                for _ in range(25):
                    df = f1 - f0
                    if df == 0:
                        break
                    x2 = x1 - f1 * (x1 - x0) / df
                    if not (lo <= x2 <= hi):
                        x2 = (lo + hi) / two
                    f2 = residual(x2)
                    if f2 < 0:
                        lo = x2
                    else:
                        hi = x2
                    x0, f0, x1, f1 = x1, f1, x2, f2
                    alpha = x2
                    if abs(f2) <= secant_tol or abs(x1 - x0) <= secant_tol:
                        break

                beta = beta_of(alpha)
                a2 = alpha * alpha
                b2 = beta * beta
                A = five * a2 * b2 * u4
                B = -(five / three) * (a2 + b2) * u2

                def q_check(x: Decimal) -> Decimal:
                    x2 = x * x
                    return x * (A + x2 * (B + x2))

                q_u_chk = q_check(u_cur)
                eq_err = max(
                    abs(q_check(alpha * u_cur) - q_u_chk),
                    abs(q_check(beta * u_cur) - q_check(eff_l)),
                )
                if eq_err / max(abs(q_u_chk), one) > eq_tol:
                    raise RuntimeError(
                        f"Polar Express stage {stage} equioscillation residual {eq_err} exceeded tolerance."
                    )

            def q_fn(x: Decimal) -> Decimal:
                x2 = x * x
                return x * (A + x2 * (B + x2))

            c_raw = two / (q_fn(l_cur) + q_fn(u_cur))
            a_raw = c_raw * A
            b_raw = c_raw * B

            if stage < steps - 1 and sf != one:
                a, b, c = a_raw / sf, b_raw / sf3, c_raw / sf5
            else:
                a, b, c = a_raw, b_raw, c_raw

            schedule.append((float(a), float(b), float(c)))
            l2 = l_cur * l_cur
            l_next = l_cur * (a + l2 * (b + l2 * c))
            u_next = two - l_next
            l_cur, u_cur = l_next, u_next

        return tuple(schedule)


def _serialize_pe_disk_key(steps: int, l0: str, safety_factor: str, cushion: str) -> str:
    return f"steps={steps}|l0={l0}|sf={safety_factor}|cushion={cushion}"


def _read_pe_disk_cache(
    cache_file: Path,
    disk_key: str,
    expected_steps: int,
) -> tuple[tuple[float, float, float], ...] | None:
    if not cache_file.is_file():
        return None
    try:
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    raw_entry = payload.get(disk_key)
    if not isinstance(raw_entry, list) or len(raw_entry) != expected_steps:
        return None
    try:
        parsed = tuple(
            (float(row[0]), float(row[1]), float(row[2]))
            for row in raw_entry
            if isinstance(row, (list, tuple)) and len(row) == 3
        )
    except (TypeError, ValueError):
        return None
    return parsed if len(parsed) == expected_steps else None


def _write_pe_disk_cache(
    cache_file: Path,
    disk_key: str,
    schedule: tuple[tuple[float, float, float], ...],
) -> None:
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {}
        if cache_file.is_file():
            try:
                existing = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(existing, dict):
                    payload = existing
            except (OSError, json.JSONDecodeError):
                payload = {}
        payload[disk_key] = [[a, b, c] for a, b, c in schedule]
        tmp_file = cache_file.with_name(f".{cache_file.name}.{os.getpid()}.tmp")
        tmp_file.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp_file.replace(cache_file)
    except OSError:
        # Read-only filesystem or sandbox boundary: keep in-memory cache without failing
        pass


def get_polar_express_schedule(
    steps: int,
    *,
    l0: str = _PE_DEFAULT_L0,
    safety_factor: str = _PE_DEFAULT_SAFETY_FACTOR,
    cushion: str = _PE_DEFAULT_CUSHION,
    cache_path: Path | None = None,
) -> tuple[tuple[float, float, float], ...]:
    """Return the `steps`-stage Polar Express schedule, computing & caching unseen depths on the fly."""
    if steps <= 0:
        return ()

    mem_key = (steps, l0, safety_factor, cushion)
    cached = _POLAR_EXPRESS_MEM_CACHE.get(mem_key)
    if cached is not None:
        return cached

    target_cache = cache_path if cache_path is not None else _default_pe_disk_cache_path()
    disk_key = _serialize_pe_disk_key(steps, l0, safety_factor, cushion)
    from_disk = _read_pe_disk_cache(target_cache, disk_key, steps)
    if from_disk is not None:
        _POLAR_EXPRESS_MEM_CACHE[mem_key] = from_disk
        return from_disk

    computed = compute_polar_express_schedule(
        steps,
        l0=l0,
        safety_factor=safety_factor,
        cushion=cushion,
        prec=200,
    )
    _POLAR_EXPRESS_MEM_CACHE[mem_key] = computed
    _write_pe_disk_cache(target_cache, disk_key, computed)
    return computed


@contextmanager
def _ieee_fp32_matmul_context() -> Iterator[None]:
    """Disable TF32 10-bit truncation so `float32` orthogonalizer GEMMs use full 24-bit IEEE FP32."""
    prev_prec = torch.get_float32_matmul_precision()
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(prev_prec)
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def zeropower_via_newtonschulz5(
    g: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    coeffs: tuple[float, float, float] = NS_DEFAULT_COEFFS,
    *,
    dtype: torch.dtype = torch.bfloat16,
    fp64_stages: int | None = None,
    fp64_square_only: bool = True,
) -> torch.Tensor:
    """Approximate `U @ V^T` for 2D `(M, N)` or batched 3D `(K, M, N)` via stationary quintic NS."""
    if g.ndim not in (2, 3):
        raise ValueError(
            f"Newton-Schulz orthogonalization expects a 2D or batched 3D tensor, got {g.ndim}D."
        )

    a, b, c = coeffs
    transposed = g.size(-2) > g.size(-1)
    if dtype == torch.float64 and fp64_stages is not None:
        is_square = g.size(-2) == g.size(-1)
        k_fp64 = min(max(int(fp64_stages), 0), steps) if (is_square or not fp64_square_only) else 0
        x = g.to(dtype=torch.float64)
        if transposed:
            x = x.mT
        frob_norm = torch.linalg.matrix_norm(x, ord="fro", keepdim=True)
        x = x / (frob_norm + eps)
        for _ in range(k_fp64):
            gram = x @ x.mT
            poly = b * gram + c * (gram @ gram)
            x = a * x + poly @ x
        if k_fp64 < steps:
            x = x.to(dtype=torch.float32)
            for _ in range(steps - k_fp64):
                gram = x @ x.mT
                poly = b * gram + c * (gram @ gram)
                x = a * x + poly @ x
            x = x.to(dtype=torch.float64)
        if transposed:
            x = x.mT
        return x

    x = g.to(dtype=dtype)
    if transposed:
        x = x.mT

    frob_norm = torch.linalg.matrix_norm(x, ord="fro", keepdim=True)
    x = x / (frob_norm + eps)

    for _ in range(steps):
        gram = x @ x.mT
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x

    if transposed:
        x = x.mT
    return x


def zeropower_via_polar_express(
    g: torch.Tensor,
    steps: int = 8,
    eps: float | None = None,
    safety_factor: float = 1.01,
    *,
    l0: str = _PE_DEFAULT_L0,
    dtype: torch.dtype = torch.bfloat16,
    fp64_stages: int | None = None,
    fp64_square_only: bool = True,
    tikhonov_gate: float = 0.0,
) -> torch.Tensor:
    """Approximate `U @ V^T` (or Tikhonov-gated `U diag(s / sqrt(s^2 + tau^2)) V^T`) via Polar Express."""
    if g.ndim not in (2, 3):
        raise ValueError(
            f"Polar Express orthogonalization expects a 2D or batched 3D tensor, got {g.ndim}D."
        )

    if eps is None:
        if dtype == torch.float64:
            eff_eps = 1e-16
        elif dtype == torch.float32:
            eff_eps = 1e-12
        else:
            eff_eps = 1e-6
    else:
        eff_eps = eps

    schedule = get_polar_express_schedule(steps, l0=l0)
    transposed = g.size(-2) > g.size(-1)

    if tikhonov_gate > 0.0:
        work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        xf = g.to(dtype=work_dtype)
        if transposed:
            xf = xf.mT
        r_rows, c_cols = xf.size(-2), xf.size(-1)
        tau = float(tikhonov_gate) / math.sqrt(max(1, r_rows))
        scale_up = math.sqrt(1.0 + tau * tau)
        frob = torch.linalg.matrix_norm(xf, ord="fro", keepdim=True)
        x_unit = xf / (frob + 1e-12)
        eye = torch.eye(r_rows, device=g.device, dtype=work_dtype)
        if xf.ndim == 3:
            eye = eye.unsqueeze(0).expand(xf.size(0), -1, -1)
        aug = torch.cat([x_unit, eye * tau], dim=-1) / (scale_up * safety_factor)
        x = aug.to(dtype=dtype)
        for a, b, c in schedule:
            gram = x @ x.mT
            poly = b * gram + c * (gram @ gram)
            x = a * x + poly @ x
        x = x[..., :, :c_cols] * scale_up
        if transposed:
            x = x.mT
        return x

    # Hotspot-isolated FP64 + IEEE-FP32 split:
    # - Always normalizes Frobenius norm in full FP64 (O(M*N), 0 GEMMs).
    # - Runs only the first `k_fp64` ill-conditioned stages in FP64 on square matrices (`M == N`,
    #   where Marchenko-Pastur `gamma=1` creates micro-singular modes `< 1e-4` that underflow FP32
    #   Gram squaring), lifting `sigma_min ~ 1e-7 -> ~1e-4` (>750x above `eps_fp32`).
    # - Runs all remaining stages (and all stages of well-conditioned rectangular `M != N` FFN
    #   matrices where `sigma_min >= 6e-3`) in full 24-bit IEEE FP32 (`allow_tf32=False`), cutting
    #   FP64 GEMM FLOPs by ~95% while matching full 32-stage FP64 to `cos = 0.999999999999`.
    if dtype == torch.float64 and fp64_stages is not None:
        is_square = g.size(-2) == g.size(-1)
        k_fp64 = (
            min(max(int(fp64_stages), 0), len(schedule))
            if (is_square or not fp64_square_only)
            else 0
        )
        x = g.to(dtype=torch.float64)
        if transposed:
            x = x.mT
        frob_norm = torch.linalg.matrix_norm(x, ord="fro", keepdim=True)
        x = x / (frob_norm * safety_factor + eff_eps)
        for a, b, c in schedule[:k_fp64]:
            gram = x @ x.mT
            poly = b * gram + c * (gram @ gram)
            x = a * x + poly @ x
        if k_fp64 < len(schedule):
            x = x.to(dtype=torch.float32)
            for a, b, c in schedule[k_fp64:]:
                gram = x @ x.mT
                poly = b * gram + c * (gram @ gram)
                x = a * x + poly @ x
            x = x.to(dtype=torch.float64)
        if transposed:
            x = x.mT
        return x

    x = g.to(dtype=dtype)
    if transposed:
        x = x.mT

    # Multiply Frobenius norm by `safety_factor=1.01` so rounding never exceeds 1.0
    # before the steep 8.16x opening polynomial stage
    frob_norm = torch.linalg.matrix_norm(x, ord="fro", keepdim=True)
    x = x / (frob_norm * safety_factor + eff_eps)

    for a, b, c in schedule:
        gram = x @ x.mT
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x

    if transposed:
        x = x.mT
    return x


_COMPILED_ORTHO_CACHE: dict[
    tuple[str, int, torch.dtype, int | None, float, str], Callable[[torch.Tensor], torch.Tensor]
] = {}


def _run_orthogonalizer(
    g: torch.Tensor,
    *,
    method: MuonOrthoType = "newton_schulz",
    steps: int = 5,
    pe_l0: str = _PE_DEFAULT_L0,
    eps: float = 1e-7,
    dtype: torch.dtype = torch.bfloat16,
    fp64_stages: int | None = None,
    fp64_square_only: bool = True,
    tikhonov_gate: float = 0.0,
    use_compile: bool = True,
) -> torch.Tensor:
    """Dispatch to `@torch.compile`-fused stationary NS or Polar Express on CUDA."""
    pe_eps = (
        max(eps, 1e-16)
        if dtype == torch.float64
        else (max(eps, 1e-12) if dtype == torch.float32 else max(eps, 1e-6))
    )
    eff_fp64_stages: int | None = None
    if dtype == torch.float64 and fp64_stages is not None:
        is_square = g.size(-2) == g.size(-1)
        resolved = min(max(int(fp64_stages), 0), steps) if (is_square or not fp64_square_only) else 0
        if resolved < steps:
            eff_fp64_stages = resolved

    gate_val = float(tikhonov_gate) if (method == "polar_express" and tikhonov_gate > 0.0) else 0.0
    eff_pe_l0 = str(pe_l0) if method == "polar_express" else _PE_DEFAULT_L0
    uses_ieee_fp32 = (dtype == torch.float32) or (eff_fp64_stages is not None)
    matmul_ctx = _ieee_fp32_matmul_context() if uses_ieee_fp32 else nullcontext()

    with matmul_ctx:
        if not (use_compile and g.is_cuda):
            if method == "polar_express":
                return zeropower_via_polar_express(
                    g,
                    steps=steps,
                    eps=pe_eps,
                    l0=eff_pe_l0,
                    dtype=dtype,
                    fp64_stages=eff_fp64_stages,
                    fp64_square_only=False,
                    tikhonov_gate=gate_val,
                )
            return zeropower_via_newtonschulz5(
                g,
                steps=steps,
                eps=eps,
                dtype=dtype,
                fp64_stages=eff_fp64_stages,
                fp64_square_only=False,
            )

        key = (method, steps, dtype, eff_fp64_stages, round(gate_val, 6), eff_pe_l0)
        if key not in _COMPILED_ORTHO_CACHE:
            if method == "polar_express":
                # Pre-populate schedule in memory outside torch.compile so Dynamo never traces Path resolution.
                get_polar_express_schedule(steps, l0=eff_pe_l0)

                def _fn(x: torch.Tensor) -> torch.Tensor:
                    return zeropower_via_polar_express(
                        x,
                        steps=steps,
                        eps=pe_eps,
                        l0=eff_pe_l0,
                        dtype=dtype,
                        fp64_stages=eff_fp64_stages,
                        fp64_square_only=False,
                        tikhonov_gate=gate_val,
                    )
            else:

                def _fn(x: torch.Tensor) -> torch.Tensor:
                    return zeropower_via_newtonschulz5(
                        x,
                        steps=steps,
                        eps=eps,
                        dtype=dtype,
                        fp64_stages=eff_fp64_stages,
                        fp64_square_only=False,
                    )

            _COMPILED_ORTHO_CACHE[key] = torch.compile(_fn)

        return _COMPILED_ORTHO_CACHE[key](g)


def compute_muon_lr_scale(
    shape: torch.Size | tuple[int, int],
    mode: MuonLRScaleType = "spectral",
) -> float:
    """Compute rectangular matrix learning-rate adjustment factor for `(d_out, d_in)`."""
    d_out, d_in = int(shape[0]), int(shape[1])
    if mode == "spectral":
        return math.sqrt(max(1.0, d_out / d_in))
    if mode == "rms_adamw":
        return 0.2 * math.sqrt(max(d_out, d_in))
    if mode == "none":
        return 1.0
    raise ValueError(f"Unknown Muon LR scale mode: {mode!r}")


@torch.no_grad()
def apply_subspace_torch_batched(
    o_unscaled: torch.Tensor,
    o_bar: torch.Tensor,
    *,
    steps: list[int] | int,
    beta: float = 0.99,
    simmer: float = 0.55,
    gain: float = 2.50,
    normalize_rms: bool = False,
    norm_eps: float = 1e-8,
    trace_norm: bool = False,
    alpha: float = 0.65,
    carnot_coupled: bool = False,
    carnot_c: float = 0.0,
) -> torch.Tensor:
    """Apply SVD-free Subspace Drift-Conductivity operator and update `o_bar` in-place.

    Supports both Raw-Gram mode (`trace_norm=False`) and Trace-Normalized Convex Torch
    (`trace_norm=True`, normalizing `gram_small` by its mean eigenvalue in `O(B * d_min)`),
    with optional Carnot Phase-2 `(1 - c)` gating (`carnot_coupled=True`).
    """
    if o_unscaled.ndim != 3 or o_bar.shape != o_unscaled.shape:
        raise ValueError(
            f"apply_subspace_torch_batched expects matching 3D [B, R, C] tensors, "
            f"got {tuple(o_unscaled.shape)} and {tuple(o_bar.shape)}."
        )

    work_dtype = o_bar.dtype
    o_work = o_unscaled if o_unscaled.dtype == work_dtype else o_unscaled.to(dtype=work_dtype)
    r_dim, c_dim = int(o_work.size(-2)), int(o_work.size(-1))

    if r_dim <= c_dim:
        gram_small = torch.bmm(o_bar, o_bar.transpose(-1, -2))
        gram_proj = torch.bmm(gram_small, o_work)
    else:
        gram_small = torch.bmm(o_bar.transpose(-1, -2), o_bar)
        gram_proj = torch.bmm(o_work, gram_small)

    beta_f = float(beta)
    g_carnot = max(0.0, min(1.0, 1.0 - float(carnot_c))) if carnot_coupled else 1.0

    is_exact_identity = False
    if not trace_norm:
        simmer_f = float(simmer)
        gain_f = float(gain)
        inv_nv = (1.0 - beta_f) / (1.0 + beta_f)
        if carnot_coupled:
            if g_carnot <= 0.0:
                o_torch = o_work.clone()
                is_exact_identity = True
            else:
                eff_simmer = (1.0 - g_carnot) + g_carnot * simmer_f
                eff_gain = g_carnot * gain_f
        else:
            eff_simmer = simmer_f
            eff_gain = gain_f

        if not is_exact_identity:
            if isinstance(steps, int):
                nu = inv_nv * (1.0 - (beta_f ** (2 * steps)))
                base_coeff: float | torch.Tensor = eff_simmer - eff_gain * nu
            elif len(set(steps)) == 1:
                m0 = int(steps[0])
                nu = inv_nv * (1.0 - (beta_f ** (2 * m0)))
                base_coeff = eff_simmer - eff_gain * nu
            else:
                nu_vals = [inv_nv * (1.0 - (beta_f ** (2 * int(m_i)))) for m_i in steps]
                base_coeff = (
                    eff_simmer
                    - eff_gain * torch.tensor(nu_vals, device=o_work.device, dtype=work_dtype)
                ).view(-1, 1, 1)

            o_torch = o_work * base_coeff + gram_proj * eff_gain
    else:
        alpha_f = float(alpha)
        mean_eig = (
            gram_small.diagonal(dim1=-2, dim2=-1)
            .mean(dim=-1)
            .view(-1, 1, 1)
            .clamp_min(norm_eps)
        )
        p_hat_proj = gram_proj / mean_eig

        if isinstance(steps, int):
            spinup = 1.0 - (beta_f ** int(steps))
            alpha_eff_f = g_carnot * alpha_f * spinup
            if alpha_eff_f <= 0.0:
                o_torch = o_work.clone()
                is_exact_identity = True
            else:
                o_torch = o_work * (1.0 - alpha_eff_f) + p_hat_proj * alpha_eff_f
        elif len(set(steps)) == 1:
            m0 = int(steps[0])
            spinup = 1.0 - (beta_f ** m0)
            alpha_eff_f = g_carnot * alpha_f * spinup
            if alpha_eff_f <= 0.0:
                o_torch = o_work.clone()
                is_exact_identity = True
            else:
                o_torch = o_work * (1.0 - alpha_eff_f) + p_hat_proj * alpha_eff_f
        else:
            alpha_vals = [
                g_carnot * alpha_f * (1.0 - (beta_f ** int(m_i))) for m_i in steps
            ]
            if all(a <= 0.0 for a in alpha_vals):
                o_torch = o_work.clone()
                is_exact_identity = True
            else:
                alpha_eff_t = torch.tensor(
                    alpha_vals, device=o_work.device, dtype=work_dtype
                ).view(-1, 1, 1)
                o_torch = o_work * (1.0 - alpha_eff_t) + p_hat_proj * alpha_eff_t

    if normalize_rms and not is_exact_identity:
        pre_frob = torch.linalg.matrix_norm(o_work, ord="fro", keepdim=True)
        post_frob = torch.linalg.matrix_norm(o_torch, ord="fro", keepdim=True)
        o_torch = o_torch * (pre_frob / post_frob.clamp_min(norm_eps))

    o_bar.lerp_(o_work, 1.0 - beta_f)
    return o_torch


@dataclass
class _FusedMuonBucket:
    """Persistent 3D `[K, R, C]` state buffers for one `(group_idx, shape, dtype, device)` bucket."""

    params: list[torch.Tensor]
    param_ids: tuple[int, ...]
    shape: torch.Size
    dtype: torch.dtype
    device: torch.device
    momentum_3d: torch.Tensor
    momentum_views: list[torch.Tensor]
    second_momentum_3d: torch.Tensor | None = None
    second_momentum_views: list[torch.Tensor] | None = None
    sec_initialized: bool = False
    torch_drift_3d: torch.Tensor | None = None
    torch_drift_views: list[torch.Tensor] | None = None
    torch_steps: int = 0


_FusedMuonCacheKey = tuple[
    str,
    int,
    str,
    float,
    bool,
    bool,
    int,
    int,
    float,
    int,
    bool,
    bool,
    bool,
    bool,
    bool,
    int,
    int,
    torch.dtype,
    bool,
]

_COMPILED_FUSED_MUON_CACHE: dict[_FusedMuonCacheKey, Callable[..., torch.Tensor]] = {}
_COMPILED_EQUIMUON_CACHE: dict[tuple[int, bool], Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]] = {}


def apply_polar_spectral_notch_batched(
    u_3d: torch.Tensor,
    ortho_3d: torch.Tensor,
    *,
    kappa: float,
    power: int = 2,
    use_fast_math: bool = False,
) -> torch.Tensor:
    """SVD-free Apochromatic Polar Notch lens (`blur common head / sharpen rare coherent tail`).

    Given pre-orthogonalization momentum/gradient `u_3d = U Sigma V^T` and post-Polar-Express
    semi-orthogonal update `ortho_3d = U phi(Sigma) V^T`, forms the `[B, d_min, d_min]` symmetric
    singular-value operator `S = sym(u_unit @ ortho^T)`, normalizes by each matrix's top spectral
    value `sigma_1` via 6 deterministic power-iteration steps (initialized from the maximum-diagonal
    PSD column, zero RNG), applies the band-pass notch `(I - kappa * (S / sigma_1)^power)`, and
    restores exact pre-notch Frobenius norm `||O_lens||_F == ||ortho_3d||_F`.
    """
    eff_k = float(kappa)
    if eff_k <= 0.0:
        return ortho_3d
    was_2d = u_3d.ndim == 2
    u_in = u_3d.unsqueeze(0) if was_2d else u_3d
    o_in = ortho_3d.unsqueeze(0) if was_2d else ortho_3d

    r_dim, c_dim = int(o_in.size(-2)), int(o_in.size(-1))
    transposed = r_dim > c_dim
    work_dt = torch.float64 if o_in.dtype == torch.float64 else torch.float32
    gram_dt = (
        torch.bfloat16
        if (use_fast_math and o_in.dtype != torch.float64)
        else work_dt
    )

    u_f = u_in.to(dtype=work_dt)
    u_frob = torch.linalg.matrix_norm(u_f, ord="fro", keepdim=True).clamp_min(1e-12)
    u_unit = (u_f / u_frob).to(dtype=gram_dt)
    o_f = o_in.to(dtype=work_dt)
    o_gram = o_in.to(dtype=gram_dt)

    if not transposed:
        s_raw = torch.bmm(u_unit, o_gram.transpose(-1, -2)).to(dtype=work_dt)
    else:
        s_raw = torch.bmm(u_unit.transpose(-1, -2), o_gram).to(dtype=work_dt)
    s_sym = 0.5 * (s_raw + s_raw.transpose(-1, -2))

    diag_s = torch.diagonal(s_sym, dim1=-2, dim2=-1)
    j_max = diag_s.argmax(dim=-1, keepdim=True).unsqueeze(-1).expand(-1, s_sym.size(-2), 1)
    v = torch.gather(s_sym, dim=-1, index=j_max)
    v = v / torch.linalg.vector_norm(v, dim=-2, keepdim=True).clamp_min(1e-12)
    for _ in range(6):
        sv = torch.bmm(s_sym, v)
        v = sv / torch.linalg.vector_norm(sv, dim=-2, keepdim=True).clamp_min(1e-12)
    sv_final = torch.bmm(s_sym, v)
    lam_max = (torch.linalg.vector_norm(sv_final, dim=-2, keepdim=True) * 1.01).clamp_min(1e-12)

    s_hat = s_sym / lam_max
    if int(power) == 2:
        s_hat_g = s_hat.to(dtype=gram_dt)
        s_op = torch.bmm(s_hat_g, s_hat_g)
    else:
        s_op = s_hat.to(dtype=gram_dt)

    if not transposed:
        proj_f = torch.bmm(s_op, o_gram).to(dtype=work_dt)
    else:
        proj_f = torch.bmm(o_gram, s_op).to(dtype=work_dt)

    o_notched = o_f - eff_k * proj_f
    pre_frob = torch.linalg.matrix_norm(o_f, ord="fro", keepdim=True)
    post_frob = torch.linalg.matrix_norm(o_notched, ord="fro", keepdim=True).clamp_min(1e-12)
    o_out = (o_notched * (pre_frob / post_frob)).to(dtype=ortho_3d.dtype)
    return o_out.squeeze(0) if was_2d else o_out


def _get_equimuon_scales_fn(
    m_count: int,
    *,
    use_compile: bool,
) -> Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Return `(equi_r_eff, r_tot_eff)` helper for `M` active Muon matrices."""
    key = (int(m_count), bool(use_compile))
    cached = _COMPILED_EQUIMUON_CACHE.get(key)
    if cached is not None:
        return cached

    floor_mult = 1e-4 / math.sqrt(max(1, m_count))

    def _equi_fn(r_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r_raw = torch.linalg.vector_norm(r_vec)
        floor_val = floor_mult * r_raw.clamp_min(1e-12)
        equi_r_eff = torch.maximum(r_vec, floor_val)
        r_tot_eff = torch.linalg.vector_norm(equi_r_eff).clamp_min(1e-12)
        return equi_r_eff, r_tot_eff

    fn = torch.compile(_equi_fn, dynamic=False) if use_compile else _equi_fn
    _COMPILED_EQUIMUON_CACHE[key] = fn
    return fn


def _build_fused_muon_bucket_fn(
    *,
    ortho_method: MuonOrthoType,
    ns_steps: int,
    pe_l0: str,
    eps: float,
    nesterov: bool,
    use_normuon: bool,
    red_dim: int,
    red_size: int,
    polar_notch_kappa: float = 0.0,
    polar_notch_power: int = 2,
    use_subspace_torch: bool,
    torch_trace_norm: bool,
    torch_normalize_rms: bool,
    use_equipartition: bool,
    use_cautious: bool,
    r_dim: int,
    c_dim: int,
    param_dtype: torch.dtype,
    use_cuda_fast_math: bool,
    use_compile: bool,
) -> Callable[..., torch.Tensor]:
    """Build or retrieve the persistent-3D bucket kernel (compiled with `dynamic=False` on CUDA)."""
    eff_pe_l0 = str(pe_l0) if ortho_method == "polar_express" else _PE_DEFAULT_L0
    eff_notch_k = round(max(0.0, float(polar_notch_kappa)), 6)
    eff_notch_p = int(polar_notch_power) if eff_notch_k > 0.0 else 2
    key: _FusedMuonCacheKey = (
        str(ortho_method),
        int(ns_steps),
        eff_pe_l0,
        float(eps),
        bool(nesterov),
        bool(use_normuon),
        int(red_dim),
        int(red_size),
        eff_notch_k,
        eff_notch_p,
        bool(use_subspace_torch),
        bool(torch_trace_norm),
        bool(torch_normalize_rms),
        bool(use_equipartition),
        bool(use_cautious),
        int(r_dim),
        int(c_dim),
        param_dtype,
        bool(use_cuda_fast_math),
    )
    cached = _COMPILED_FUSED_MUON_CACHE.get(key)
    if cached is not None:
        return cached

    pe_schedule = (
        get_polar_express_schedule(ns_steps, l0=eff_pe_l0)
        if ortho_method == "polar_express"
        else ()
    )
    pe_eps = max(float(eps), 1e-6)
    ns_a, ns_b, ns_c = NS_DEFAULT_COEFFS
    transposed = r_dim > c_dim
    d_min = min(r_dim, c_dim)
    sqrt_dmin = math.sqrt(max(1, d_min))
    gram_dtype = torch.bfloat16 if use_cuda_fast_math else torch.float32

    def _bucket_fn(
        g_3d: torch.Tensor,
        p_stack: torch.Tensor | None,
        momentum_3d: torch.Tensor,
        second_momentum_3d: torch.Tensor | None,
        torch_drift_3d: torch.Tensor | None,
        equi_r_eff_bucket: torch.Tensor | None,
        equi_r_tot_eff: torch.Tensor | None,
        momentum_t: torch.Tensor,
        one_minus_beta2_t: torch.Tensor,
        lr_scaled_t: torch.Tensor,
        wd_factor_t: torch.Tensor,
        torch_alpha_eff_t: torch.Tensor,
        torch_base_coeff_t: torch.Tensor,
        torch_eff_gain_t: torch.Tensor,
        torch_active_t: torch.Tensor,
        torch_one_minus_beta_t: torch.Tensor,
    ) -> torch.Tensor:
        # 1. Persistent 3D momentum accumulation + Nesterov lookahead
        g_acc = g_3d if g_3d.dtype == momentum_3d.dtype else g_3d.to(dtype=momentum_3d.dtype)
        mom = (
            momentum_t
            if momentum_t.dtype == momentum_3d.dtype
            else momentum_t.to(dtype=momentum_3d.dtype)
        )
        momentum_3d.mul_(mom).add_(g_acc)
        if nesterov:
            if use_compile or not g_acc.is_cuda:
                u_3d = torch.addcmul(g_acc, momentum_3d, mom)
            else:
                u_3d = g_acc + momentum_3d * mom
        else:
            u_3d = momentum_3d

        # 2. Batched 3D BF16 orthogonalization (Polar Express or Newton-Schulz)
        x = u_3d.to(dtype=torch.bfloat16)
        if use_cuda_fast_math:
            frob_norm = torch.linalg.matrix_norm(x, ord="fro", keepdim=True)
            if ortho_method == "polar_express":
                x = x / (frob_norm * 1.01 + pe_eps)
                if transposed:
                    for a, b, c in pe_schedule:
                        gram = torch.bmm(x.mT, x)
                        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
                        x = torch.baddbmm(x, x, poly, beta=a, alpha=1.0)
                else:
                    for a, b, c in pe_schedule:
                        gram = torch.bmm(x, x.mT)
                        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
                        x = torch.baddbmm(x, poly, x, beta=a, alpha=1.0)
            else:
                x = x / (frob_norm + eps)
                if transposed:
                    for _ in range(ns_steps):
                        gram = torch.bmm(x.mT, x)
                        poly = torch.baddbmm(gram, gram, gram, beta=ns_b, alpha=ns_c)
                        x = torch.baddbmm(x, x, poly, beta=ns_a, alpha=1.0)
                else:
                    for _ in range(ns_steps):
                        gram = torch.bmm(x, x.mT)
                        poly = torch.baddbmm(gram, gram, gram, beta=ns_b, alpha=ns_c)
                        x = torch.baddbmm(x, poly, x, beta=ns_a, alpha=1.0)
            ortho_3d: torch.Tensor = x
        else:
            if transposed:
                x = x.mT
            frob_norm = torch.linalg.matrix_norm(x, ord="fro", keepdim=True)
            if ortho_method == "polar_express":
                x = x / (frob_norm * 1.01 + pe_eps)
                for a, b, c in pe_schedule:
                    gram = x @ x.mT
                    poly = b * gram + c * (gram @ gram)
                    x = a * x + poly @ x
            else:
                x = x / (frob_norm + eps)
                for _ in range(ns_steps):
                    gram = x @ x.mT
                    poly = ns_b * gram + ns_c * (gram @ gram)
                    x = ns_a * x + poly @ x
            if transposed:
                x = x.mT
            ortho_3d = x

        # 2b. Optional Apochromatic Polar Notch lens (`blur common head / sharpen rare coherent tail`)
        if eff_notch_k > 0.0:
            ortho_3d = apply_polar_spectral_notch_batched(
                u_3d,
                ortho_3d,
                kappa=eff_notch_k,
                power=eff_notch_p,
                use_fast_math=use_cuda_fast_math,
            )

        # 3. Persistent 3D NorMuon factored 2nd-moment variance reduction (FP32 state)
        if use_normuon:
            assert second_momentum_3d is not None
            v_mean = ortho_3d.to(torch.float32).square().mean(dim=red_dim, keepdim=True)
            v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_size).sqrt()
            second_momentum_3d.lerp_(v_mean, one_minus_beta2_t)
            step_size = second_momentum_3d.clamp_min(1e-10).rsqrt()
            scaled_sq = (v_mean * red_size) * step_size.square()
            v_norm_new = scaled_sq.sum(dim=(-2, -1), keepdim=True).sqrt()
            final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
            ortho_3d = ortho_3d * final_scale.to(ortho_3d.dtype)

        # 4. Persistent 3D Subspace-Torch (BF16 Tensor Core Grams on CUDA, FP32 blend/RMS/accumulator)
        if use_subspace_torch:
            assert torch_drift_3d is not None
            o_work_fp32 = (
                ortho_3d if ortho_3d.dtype == torch.float32 else ortho_3d.to(torch.float32)
            )
            o_work_gram = (
                ortho_3d if ortho_3d.dtype == gram_dtype else ortho_3d.to(dtype=gram_dtype)
            )
            o_bar_gram = (
                torch_drift_3d
                if torch_drift_3d.dtype == gram_dtype
                else torch_drift_3d.to(dtype=gram_dtype)
            )
            if not transposed:
                gram_small = torch.bmm(o_bar_gram, o_bar_gram.transpose(-1, -2))
                gram_proj_fp32 = torch.bmm(gram_small, o_work_gram).to(torch.float32)
            else:
                gram_small = torch.bmm(o_bar_gram.transpose(-1, -2), o_bar_gram)
                gram_proj_fp32 = torch.bmm(o_work_gram, gram_small).to(torch.float32)

            if torch_trace_norm:
                mean_eig = (
                    gram_small.diagonal(dim1=-2, dim2=-1)
                    .to(torch.float32)
                    .mean(dim=-1)
                    .view(-1, 1, 1)
                    .clamp_min(1e-8)
                )
                p_hat_proj = gram_proj_fp32 / mean_eig
                o_torch_raw = (
                    o_work_fp32 * (1.0 - torch_alpha_eff_t) + p_hat_proj * torch_alpha_eff_t
                )
            else:
                o_torch_raw = (
                    o_work_fp32 * torch_base_coeff_t + gram_proj_fp32 * torch_eff_gain_t
                )

            if torch_normalize_rms:
                pre_frob = torch.linalg.matrix_norm(o_work_fp32, ord="fro", keepdim=True)
                post_frob = torch.linalg.matrix_norm(o_torch_raw, ord="fro", keepdim=True)
                o_torch_cand = o_torch_raw * (pre_frob / post_frob.clamp_min(1e-8))
            else:
                o_torch_cand = o_torch_raw

            if use_compile or not o_work_fp32.is_cuda:
                ortho_3d = torch.where(torch_active_t > 0.0, o_torch_cand, o_work_fp32)
            else:
                ortho_3d = o_work_fp32.lerp(o_torch_cand, torch_active_t)

            torch_drift_3d.lerp_(o_work_fp32, torch_one_minus_beta_t)

        # 5. Output epilogue (EquiMuon per-matrix scaling or Cautious WD update)
        if use_cautious:
            assert p_stack is not None
            g_cast = ortho_3d.to(param_dtype)
            mask = (g_cast * p_stack) >= 0
            wdf = wd_factor_t.to(param_dtype)
            if use_equipartition:
                assert equi_r_eff_bucket is not None and equi_r_tot_eff is not None
                equi_prefix = lr_scaled_t / equi_r_tot_eff
                eff_lr_vec = (equi_prefix * (equi_r_eff_bucket / sqrt_dmin)).view(-1, 1, 1)
                step_3d = (ortho_3d.to(torch.float32) * eff_lr_vec).to(param_dtype)
                p_stack.sub_(step_3d + wdf * p_stack * mask)
            else:
                eff_lr = lr_scaled_t.to(param_dtype)
                p_stack.sub_(eff_lr * g_cast + wdf * p_stack * mask)
            return p_stack

        if use_equipartition:
            assert equi_r_eff_bucket is not None and equi_r_tot_eff is not None
            equi_prefix = lr_scaled_t / equi_r_tot_eff
            eff_lr_vec = (equi_prefix * (equi_r_eff_bucket / sqrt_dmin)).view(-1, 1, 1)
            return (ortho_3d.to(torch.float32) * eff_lr_vec).to(param_dtype)

        return ortho_3d.to(param_dtype)

    fn = torch.compile(_bucket_fn, dynamic=False) if use_compile else _bucket_fn
    _COMPILED_FUSED_MUON_CACHE[key] = fn
    return fn


class Muon(torch.optim.Optimizer):
    """Shape-batched pure-PyTorch Muon supporting Newton-Schulz, Polar Express, NorMuon, & Cautious WD."""

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float = 0.02,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        pe_l0: str = _PE_DEFAULT_L0,
        eps: float = 1e-7,
        lr_scale: MuonLRScaleType = "spectral",
        ortho_method: MuonOrthoType = "newton_schulz",
        normuon: bool = False,
        beta2: float = 0.9,
        cautious_wd: bool = False,
        fp64: bool = False,
        fp64_stages: int | None = None,
        fp64_square_only: bool = True,
        tikhonov_gate: float = 0.0,
        coherence_gamma: float = 0.0,
        coherence_min_mult: float = 0.08,
        equipartition: bool = False,
        subspace_torch: bool = False,
        torch_beta: float = 0.99,
        torch_simmer: float = 0.55,
        torch_gain: float = 2.50,
        torch_normalize_rms: bool = False,
        torch_trace_norm: bool = False,
        torch_alpha: float = 0.65,
        torch_carnot_coupled: bool = False,
        torch_carnot_c: float = 0.0,
        polar_notch_kappa: float = 0.0,
        polar_notch_power: int = 2,
        fused_step: bool = True,
        compile_ns: bool = True,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if not isinstance(equipartition, bool):
            raise ValueError(f"equipartition must be a bool, got {equipartition!r}")
        if not isinstance(subspace_torch, bool):
            raise ValueError(f"subspace_torch must be a bool, got {subspace_torch!r}")
        if not isinstance(torch_normalize_rms, bool):
            raise ValueError(
                f"torch_normalize_rms must be a bool, got {torch_normalize_rms!r}"
            )
        if not isinstance(torch_trace_norm, bool):
            raise ValueError(f"torch_trace_norm must be a bool, got {torch_trace_norm!r}")
        if not isinstance(torch_carnot_coupled, bool):
            raise ValueError(
                f"torch_carnot_coupled must be a bool, got {torch_carnot_coupled!r}"
            )
        if not isinstance(fused_step, bool):
            raise ValueError(f"fused_step must be a bool, got {fused_step!r}")
        if not (0.0 <= float(torch_alpha) < 1.0):
            raise ValueError(f"torch_alpha must lie in [0, 1), got {torch_alpha!r}")
        if not (0.0 <= float(torch_beta) < 1.0) or (
            subspace_torch and float(torch_beta) <= 0.0
        ):
            raise ValueError(f"Invalid torch_beta: {torch_beta!r}")
        if float(torch_simmer) <= 0.0:
            raise ValueError(f"torch_simmer must be > 0, got {torch_simmer!r}")
        if float(torch_gain) < 0.0:
            raise ValueError(f"torch_gain must be >= 0, got {torch_gain!r}")
        if subspace_torch and not torch_trace_norm:
            min_cond = float(torch_simmer) - float(torch_gain) * (
                (1.0 - float(torch_beta)) / (1.0 + float(torch_beta))
            )
            if not (min_cond > 0.0):
                raise ValueError(
                    f"Subspace-Torch requires positive-definite conductivity > 0, got {min_cond:.6f}"
                )
        if not (0.0 <= float(polar_notch_kappa) <= 0.95):
            raise ValueError(
                f"polar_notch_kappa must lie in [0.0, 0.95], got {polar_notch_kappa!r}"
            )
        if isinstance(polar_notch_power, bool) or int(polar_notch_power) not in (1, 2):
            raise ValueError(
                f"polar_notch_power must be 1 or 2, got {polar_notch_power!r}"
            )
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            pe_l0=pe_l0,
            eps=eps,
            lr_scale=lr_scale,
            ortho_method=ortho_method,
            normuon=normuon,
            beta2=beta2,
            cautious_wd=cautious_wd,
            fp64=fp64,
            fp64_stages=fp64_stages,
            fp64_square_only=fp64_square_only,
            tikhonov_gate=tikhonov_gate,
            coherence_gamma=coherence_gamma,
            coherence_min_mult=coherence_min_mult,
            equipartition=equipartition,
            subspace_torch=subspace_torch,
            torch_beta=torch_beta,
            torch_simmer=torch_simmer,
            torch_gain=torch_gain,
            torch_normalize_rms=torch_normalize_rms,
            torch_trace_norm=torch_trace_norm,
            torch_alpha=torch_alpha,
            torch_carnot_coupled=torch_carnot_coupled,
            torch_carnot_c=torch_carnot_c,
            polar_notch_kappa=float(polar_notch_kappa),
            polar_notch_power=int(polar_notch_power),
            fused_step=fused_step,
            compile_ns=compile_ns,
        )
        super().__init__(params, defaults)

        # Persistent 3D shape-bucket states and 0-D CPU scalar tensors (kept outside `self.state`
        # and `self.param_groups` so saved `state_dict()` schema remains 100% 2D per-parameter).
        self._fused_buckets: dict[
            tuple[int, torch.Size, torch.dtype, torch.device], _FusedMuonBucket
        ] = {}
        self._momentum_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._one_minus_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._lr_scaled_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._wd_factor_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._torch_alpha_eff_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._torch_base_coeff_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._torch_eff_gain_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._torch_active_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._torch_one_minus_beta_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")

        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(
                        f"Muon only supports 2D matrix parameters; got shape {tuple(p.shape)}."
                    )

    @staticmethod
    def _can_use_fused_group(group: dict[str, Any]) -> bool:
        return (
            bool(group.get("fused_step", True))
            and not bool(group.get("fp64", False))
            and float(group.get("tikhonov_gate", 0.0)) <= 0.0
            and float(group.get("coherence_gamma", 0.0)) <= 0.0
        )

    def _ensure_fused_bucket(
        self,
        *,
        group_idx: int,
        shape: torch.Size,
        dtype: torch.dtype,
        device: torch.device,
        active_ps: list[torch.Tensor],
        use_normuon: bool,
        use_subspace_torch: bool,
    ) -> tuple[_FusedMuonBucket, bool] | None:
        """Return `(bucket, sec_was_initialized)` synced with `self.state[p]`, or `None` if heterogeneous."""
        if use_subspace_torch:
            tsteps = [int(self.state[p].get("torch_steps", 0)) for p in active_ps]
            if len(set(tsteps)) > 1:
                return None
            cur_tstep = tsteps[0] if tsteps else 0
        else:
            cur_tstep = 0

        b_key = (group_idx, shape, dtype, device)
        cur_ids = tuple(id(p) for p in active_ps)
        k_len = len(active_ps)
        r_dim, c_dim = int(shape[0]), int(shape[1])

        bucket = self._fused_buckets.get(b_key)
        if (
            bucket is None
            or bucket.param_ids != cur_ids
            or bucket.momentum_3d.dtype != dtype
            or bucket.momentum_3d.device != device
        ):
            mom_3d = torch.zeros((k_len, r_dim, c_dim), device=device, dtype=dtype)
            mom_views = [mom_3d[i] for i in range(k_len)]
            for i, p in enumerate(active_ps):
                st = self.state[p]
                existing_m = st.get("momentum_buffer")
                if isinstance(existing_m, torch.Tensor):
                    mom_views[i].copy_(existing_m.to(device=device, dtype=dtype))
                st["momentum_buffer"] = mom_views[i]

            sec_3d: torch.Tensor | None = None
            sec_views: list[torch.Tensor] | None = None
            sec_init = False
            if use_normuon:
                sec_shape = (k_len, r_dim, 1) if r_dim >= c_dim else (k_len, 1, c_dim)
                sec_3d = torch.zeros(sec_shape, device=device, dtype=torch.float32)
                sec_views = [sec_3d[i] for i in range(k_len)]
                had_existing_sec: list[bool] = []
                for i, p in enumerate(active_ps):
                    st = self.state[p]
                    existing_s = st.get("second_momentum_buffer")
                    if isinstance(existing_s, torch.Tensor):
                        sec_views[i].copy_(existing_s.to(device=device, dtype=torch.float32))
                        had_existing_sec.append(True)
                    else:
                        had_existing_sec.append(False)
                    st["second_momentum_buffer"] = sec_views[i]
                sec_init = any(had_existing_sec)

            drift_3d: torch.Tensor | None = None
            drift_views: list[torch.Tensor] | None = None
            if use_subspace_torch:
                drift_3d = torch.zeros((k_len, r_dim, c_dim), device=device, dtype=torch.float32)
                drift_views = [drift_3d[i] for i in range(k_len)]
                for i, p in enumerate(active_ps):
                    st = self.state[p]
                    existing_d = st.get("torch_drift_buf")
                    if isinstance(existing_d, torch.Tensor):
                        drift_views[i].copy_(existing_d.to(device=device, dtype=torch.float32))
                    st["torch_drift_buf"] = drift_views[i]

            bucket = _FusedMuonBucket(
                params=list(active_ps),
                param_ids=cur_ids,
                shape=shape,
                dtype=dtype,
                device=device,
                momentum_3d=mom_3d,
                momentum_views=mom_views,
                second_momentum_3d=sec_3d,
                second_momentum_views=sec_views,
                sec_initialized=sec_init,
                torch_drift_3d=drift_3d,
                torch_drift_views=drift_views,
                torch_steps=cur_tstep,
            )
            self._fused_buckets[b_key] = bucket
        else:
            # Verify no external code replaced 2D buffers in `self.state[p]`
            for i, p in enumerate(active_ps):
                st = self.state[p]
                cur_m = st.get("momentum_buffer")
                if cur_m is not bucket.momentum_views[i]:
                    if isinstance(cur_m, torch.Tensor):
                        bucket.momentum_views[i].copy_(cur_m.to(device=device, dtype=dtype))
                    else:
                        bucket.momentum_views[i].zero_()
                    st["momentum_buffer"] = bucket.momentum_views[i]

            if use_normuon:
                if bucket.second_momentum_3d is None or bucket.second_momentum_views is None:
                    sec_shape = (k_len, r_dim, 1) if r_dim >= c_dim else (k_len, 1, c_dim)
                    sec_3d = torch.zeros(sec_shape, device=device, dtype=torch.float32)
                    sec_views = [sec_3d[i] for i in range(k_len)]
                    had_existing_sec = []
                    for i, p in enumerate(active_ps):
                        st = self.state[p]
                        existing_s = st.get("second_momentum_buffer")
                        if isinstance(existing_s, torch.Tensor):
                            sec_views[i].copy_(existing_s.to(device=device, dtype=torch.float32))
                            had_existing_sec.append(True)
                        else:
                            had_existing_sec.append(False)
                        st["second_momentum_buffer"] = sec_views[i]
                    bucket.second_momentum_3d = sec_3d
                    bucket.second_momentum_views = sec_views
                    bucket.sec_initialized = any(had_existing_sec)
                else:
                    for i, p in enumerate(active_ps):
                        st = self.state[p]
                        cur_s = st.get("second_momentum_buffer")
                        if cur_s is not bucket.second_momentum_views[i]:
                            if isinstance(cur_s, torch.Tensor):
                                bucket.second_momentum_views[i].copy_(
                                    cur_s.to(device=device, dtype=torch.float32)
                                )
                            else:
                                bucket.second_momentum_views[i].zero_()
                            st["second_momentum_buffer"] = bucket.second_momentum_views[i]

            if use_subspace_torch:
                if bucket.torch_drift_3d is None or bucket.torch_drift_views is None:
                    drift_3d = torch.zeros(
                        (k_len, r_dim, c_dim), device=device, dtype=torch.float32
                    )
                    drift_views = [drift_3d[i] for i in range(k_len)]
                    for i, p in enumerate(active_ps):
                        st = self.state[p]
                        existing_d = st.get("torch_drift_buf")
                        if isinstance(existing_d, torch.Tensor):
                            drift_views[i].copy_(
                                existing_d.to(device=device, dtype=torch.float32)
                            )
                        st["torch_drift_buf"] = drift_views[i]
                    bucket.torch_drift_3d = drift_3d
                    bucket.torch_drift_views = drift_views
                else:
                    for i, p in enumerate(active_ps):
                        st = self.state[p]
                        cur_d = st.get("torch_drift_buf")
                        if cur_d is not bucket.torch_drift_views[i]:
                            if isinstance(cur_d, torch.Tensor):
                                bucket.torch_drift_views[i].copy_(
                                    cur_d.to(device=device, dtype=torch.float32)
                                )
                            else:
                                bucket.torch_drift_views[i].zero_()
                            st["torch_drift_buf"] = bucket.torch_drift_views[i]
                bucket.torch_steps = cur_tstep

        was_sec_init = bucket.sec_initialized
        if use_normuon:
            bucket.sec_initialized = True
        return bucket, was_sec_init

    @torch.no_grad()
    def _rebuild_fused_buckets_from_state(self) -> None:
        """Clear and repopulate persistent 3D buckets from already-loaded 2D `self.state[p]` dicts."""
        self._fused_buckets.clear()
        for group_idx, group in enumerate(self.param_groups):
            if not self._can_use_fused_group(group):
                continue
            use_normuon = bool(group.get("normuon", False))
            use_subspace_torch = bool(group.get("subspace_torch", False))
            grouped: dict[tuple[torch.Size, torch.dtype, torch.device], list[torch.Tensor]] = {}
            for p in group["params"]:
                if p in self.state and self.state[p]:
                    grouped.setdefault((p.shape, p.dtype, p.device), []).append(p)
            for (shape, dtype, device), plist in grouped.items():
                res = self._ensure_fused_bucket(
                    group_idx=group_idx,
                    shape=shape,
                    dtype=dtype,
                    device=device,
                    active_ps=plist,
                    use_normuon=use_normuon,
                    use_subspace_torch=use_subspace_torch,
                )
                if res is not None and use_normuon:
                    bkt, was_init = res
                    # Preserve `sec_initialized = False` if loaded state lacked `second_momentum_buffer`
                    bkt.sec_initialized = was_init

    def state_dict(self, *, cpu: bool = False) -> dict[str, Any]:
        """Export per-parameter 2D state dict with standalone cloned 2D tensors (0 GPU bytes when `cpu=True`)."""
        raw_sd = super().state_dict()
        cloned_state: dict[Any, dict[str, Any]] = {}
        for pid, p_state in raw_sd["state"].items():
            cloned_state[pid] = {
                k: (
                    (
                        (v.detach().cpu() if v.is_cuda else v.detach().clone())
                        if cpu
                        else v.detach().clone()
                    )
                    if isinstance(v, torch.Tensor)
                    else v
                )
                for k, v in p_state.items()
            }
        raw_sd["state"] = cloned_state
        return raw_sd

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load per-parameter 2D state dict and populate persistent 3D bucket buffers cleanly."""
        prev_flags = [
            (bool(g.get("fused_step", True)), bool(g.get("compile_ns", True)))
            for g in self.param_groups
        ]
        self._fused_buckets.clear()
        super().load_state_dict(state_dict)
        for group, (prev_fused, prev_compile) in zip(self.param_groups, prev_flags):
            group["fused_step"] = prev_fused
            group["compile_ns"] = prev_compile
        self._rebuild_fused_buckets_from_state()

    @torch.no_grad()
    def warmup_compile(self) -> None:
        """Pre-compile static 3D bucket kernels on dummy tensors without mutating live weights or state."""
        for group in self.param_groups:
            compile_ns = bool(group.get("compile_ns", True))
            if not compile_ns:
                continue
            ps_all = [p for p in group["params"] if p.requires_grad and p.is_cuda]
            if not ps_all:
                continue

            if not self._can_use_fused_group(group):
                use_fp64 = bool(group.get("fp64", False))
                ortho_dtype = torch.float64 if use_fp64 else torch.bfloat16
                ortho_eps = min(float(group["eps"]), 1e-16) if use_fp64 else float(group["eps"])
                shape_counts: dict[tuple[torch.Size, torch.dtype, torch.device], int] = {}
                for p in ps_all:
                    in_dtype = torch.float64 if use_fp64 else p.dtype
                    k = (p.shape, in_dtype, p.device)
                    shape_counts[k] = shape_counts.get(k, 0) + 1
                for (shape, in_dtype, dev), count in shape_counts.items():
                    dummy = torch.randn((count, *shape), device=dev, dtype=in_dtype)
                    _ = _run_orthogonalizer(
                        dummy,
                        method=group.get("ortho_method", "newton_schulz"),
                        steps=int(group["ns_steps"]),
                        pe_l0=str(group.get("pe_l0", _PE_DEFAULT_L0)),
                        eps=ortho_eps,
                        dtype=ortho_dtype,
                        fp64_stages=group.get("fp64_stages", None),
                        fp64_square_only=bool(group.get("fp64_square_only", True)),
                        tikhonov_gate=float(group.get("tikhonov_gate", 0.0)),
                        use_compile=True,
                    )
                    del dummy
                continue

            use_normuon = bool(group.get("normuon", False))
            use_subspace_torch = bool(group.get("subspace_torch", False))
            use_equipartition = bool(group.get("equipartition", False))
            use_cautious = bool(group.get("cautious_wd", False)) and (
                float(group.get("weight_decay", 0.0)) != 0.0
            )
            grouped: dict[tuple[torch.Size, torch.dtype, torch.device], int] = {}
            for p in ps_all:
                k = (p.shape, p.dtype, p.device)
                grouped[k] = grouped.get(k, 0) + 1

            m_total = sum(grouped.values())
            dummy_equi_full: torch.Tensor | None = None
            dummy_equi_tot: torch.Tensor | None = None
            if use_equipartition and m_total > 0:
                first_dev = ps_all[0].device
                dummy_r_vec = torch.ones((m_total,), device=first_dev, dtype=torch.float32)
                equi_fn = _get_equimuon_scales_fn(m_total, use_compile=True)
                dummy_equi_full, dummy_equi_tot = equi_fn(dummy_r_vec)

            self._momentum_t.fill_(float(group["momentum"]))
            self._one_minus_beta2_t.fill_(1.0 - float(group.get("beta2", 0.9)))
            self._lr_scaled_t.fill_(float(group["lr"]))
            self._wd_factor_t.fill_(float(group["lr"]) * float(group["weight_decay"]))
            self._torch_alpha_eff_t.fill_(0.25)
            self._torch_base_coeff_t.fill_(0.55)
            self._torch_eff_gain_t.fill_(1.25)
            self._torch_active_t.fill_(1.0)
            self._torch_one_minus_beta_t.fill_(1.0 - float(group.get("torch_beta", 0.99)))

            offset = 0
            for (shape, dtype, dev), count in grouped.items():
                r_dim, c_dim = int(shape[0]), int(shape[1])
                red_dim = -1 if r_dim >= c_dim else -2
                red_size = int(shape[red_dim])
                bucket_fn = _build_fused_muon_bucket_fn(
                    ortho_method=group.get("ortho_method", "newton_schulz"),
                    ns_steps=int(group["ns_steps"]),
                    pe_l0=str(group.get("pe_l0", _PE_DEFAULT_L0)),
                    eps=float(group["eps"]),
                    nesterov=bool(group["nesterov"]),
                    use_normuon=use_normuon,
                    red_dim=red_dim,
                    red_size=red_size,
                    polar_notch_kappa=float(group.get("polar_notch_kappa", 0.0)),
                    polar_notch_power=int(group.get("polar_notch_power", 2)),
                    use_subspace_torch=use_subspace_torch,
                    torch_trace_norm=bool(group.get("torch_trace_norm", False)),
                    torch_normalize_rms=bool(group.get("torch_normalize_rms", False)),
                    use_equipartition=use_equipartition,
                    use_cautious=use_cautious,
                    r_dim=r_dim,
                    c_dim=c_dim,
                    param_dtype=dtype,
                    use_cuda_fast_math=True,
                    use_compile=True,
                )
                d_g = torch.randn((count, r_dim, c_dim), device=dev, dtype=dtype)
                d_p = (
                    torch.randn((count, r_dim, c_dim), device=dev, dtype=dtype)
                    if use_cautious
                    else None
                )
                d_m = torch.zeros((count, r_dim, c_dim), device=dev, dtype=dtype)
                sec_shape = (count, r_dim, 1) if r_dim >= c_dim else (count, 1, c_dim)
                d_s = (
                    torch.ones(sec_shape, device=dev, dtype=torch.float32)
                    if use_normuon
                    else None
                )
                d_t = (
                    torch.randn((count, r_dim, c_dim), device=dev, dtype=torch.float32) * 0.05
                    if use_subspace_torch
                    else None
                )
                d_eq_slice = (
                    dummy_equi_full[offset : offset + count]
                    if (use_equipartition and dummy_equi_full is not None)
                    else None
                )
                _ = bucket_fn(
                    d_g,
                    d_p,
                    d_m,
                    d_s,
                    d_t,
                    d_eq_slice,
                    dummy_equi_tot if use_equipartition else None,
                    self._momentum_t,
                    self._one_minus_beta2_t,
                    self._lr_scaled_t,
                    self._wd_factor_t,
                    self._torch_alpha_eff_t,
                    self._torch_base_coeff_t,
                    self._torch_eff_gain_t,
                    self._torch_active_t,
                    self._torch_one_minus_beta_t,
                )
                offset += count
                del d_g, d_p, d_m, d_s, d_t

    def _step_group_fused(
        self,
        group_idx: int,
        group: dict[str, Any],
        *,
        timer: Any = None,
    ) -> bool:
        """Execute persistent 3D fused bucket step for `group`; returns `False` if fallback required."""
        span = timer.span if timer is not None else (lambda _k: nullcontext())

        with span("muon_stack_momentum"):
            lr: float = float(group["lr"])
            wd: float = float(group["weight_decay"])
            momentum: float = float(group["momentum"])
            nesterov: bool = bool(group["nesterov"])
            ns_steps: int = int(group["ns_steps"])
            pe_l0: str = str(group.get("pe_l0", _PE_DEFAULT_L0))
            eps: float = float(group["eps"])
            lr_scale_mode: MuonLRScaleType = group["lr_scale"]
            ortho_method: MuonOrthoType = group.get("ortho_method", "newton_schulz")
            use_normuon: bool = bool(group.get("normuon", False))
            beta2: float = float(group.get("beta2", 0.9))
            use_cautious: bool = bool(group.get("cautious_wd", False)) and (wd != 0.0)
            use_equipartition: bool = bool(group.get("equipartition", False))
            use_subspace_torch: bool = bool(group.get("subspace_torch", False))
            torch_beta: float = float(group.get("torch_beta", 0.99))
            torch_simmer: float = float(group.get("torch_simmer", 0.55))
            torch_gain: float = float(group.get("torch_gain", 2.50))
            torch_normalize_rms: bool = bool(group.get("torch_normalize_rms", False))
            torch_trace_norm: bool = bool(group.get("torch_trace_norm", False))
            torch_alpha: float = float(group.get("torch_alpha", 0.65))
            torch_carnot_coupled: bool = bool(group.get("torch_carnot_coupled", False))
            torch_carnot_c: float = float(group.get("torch_carnot_c", 0.0))
            polar_notch_kappa: float = float(group.get("polar_notch_kappa", 0.0))
            polar_notch_power: int = int(group.get("polar_notch_power", 2))
            compile_ns: bool = bool(group.get("compile_ns", True))

            raw_buckets: dict[
                tuple[torch.Size, torch.dtype, torch.device],
                tuple[list[torch.Tensor], list[torch.Tensor]],
            ] = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                key = (p.shape, p.dtype, p.device)
                entry = raw_buckets.get(key)
                if entry is None:
                    raw_buckets[key] = ([p], [p.grad])
                else:
                    entry[0].append(p)
                    entry[1].append(p.grad)

            if not raw_buckets:
                return True

            prepared: list[
                tuple[
                    tuple[torch.Size, torch.dtype, torch.device],
                    list[torch.Tensor],
                    list[torch.Tensor],
                    _FusedMuonBucket,
                    bool,
                    int,
                ]
            ] = []
            for b_key, (ps, gs) in raw_buckets.items():
                shape, dtype, dev = b_key
                ensured = self._ensure_fused_bucket(
                    group_idx=group_idx,
                    shape=shape,
                    dtype=dtype,
                    device=dev,
                    active_ps=ps,
                    use_normuon=use_normuon,
                    use_subspace_torch=use_subspace_torch,
                )
                if ensured is None:
                    return False
                bkt, was_sec_init = ensured
                pre_tstep = bkt.torch_steps
                if use_subspace_torch:
                    next_tstep = pre_tstep + 1
                    bkt.torch_steps = next_tstep
                    for p in ps:
                        self.state[p]["torch_steps"] = next_tstep
                prepared.append((b_key, ps, gs, bkt, was_sec_init, pre_tstep))

        equi_r_eff: torch.Tensor | None = None
        equi_r_tot_eff: torch.Tensor | None = None
        u0_total = 0.0
        bucket_slices: dict[tuple[torch.Size, torch.dtype, torch.device], tuple[int, int]] = {}
        if use_equipartition:
            with span("muon_normuon_equi_scatter"):
                all_active_ps: list[torch.Tensor] = []
                u0_sq_sum = 0.0
                for b_key, ps, _gs, _bkt, _sec_init, _tstep in prepared:
                    b_len = len(ps)
                    s_idx = len(all_active_ps)
                    all_active_ps.extend(ps)
                    bucket_slices[b_key] = (s_idx, s_idx + b_len)
                    b_shape = b_key[0]
                    b_dmin = min(int(b_shape[0]), int(b_shape[1]))
                    b_lr_scale = compute_muon_lr_scale(b_shape, lr_scale_mode)
                    u0_sq_sum += b_len * (b_lr_scale * b_lr_scale * b_dmin)
                u0_total = math.sqrt(u0_sq_sum)
                raw_norms = torch._foreach_norm(all_active_ps)  # pyright: ignore[reportPrivateImportUsage]
                if raw_norms[0].dtype == torch.float32 and all(
                    n.dtype == torch.float32 for n in raw_norms
                ):
                    r_vec = torch.stack(raw_norms)
                else:
                    r_vec = torch.stack([n.to(dtype=torch.float32) for n in raw_norms])
                equi_compile = bool(compile_ns and all_active_ps[0].is_cuda)
                equi_fn = _get_equimuon_scales_fn(len(all_active_ps), use_compile=equi_compile)
                equi_r_eff, equi_r_tot_eff = equi_fn(r_vec)

        g_carnot = max(0.0, min(1.0, 1.0 - torch_carnot_c)) if torch_carnot_coupled else 1.0
        self._momentum_t.fill_(momentum)
        self._wd_factor_t.fill_(lr * wd)
        if use_subspace_torch:
            self._torch_one_minus_beta_t.fill_(1.0 - torch_beta)

        deferred_equi_ps: list[torch.Tensor] = []
        deferred_equi_steps: list[torch.Tensor] = []

        for b_key, ps, gs, bkt, was_sec_init, pre_tstep in prepared:
            shape, dtype, dev = b_key
            r_dim, c_dim = int(shape[0]), int(shape[1])
            red_dim = -1 if r_dim >= c_dim else -2
            red_size = int(shape[red_dim])
            is_cuda = dev.type == "cuda"
            use_compile = bool(compile_ns and is_cuda)

            eff_beta2 = (0.0 if not was_sec_init else beta2) if use_normuon else 0.0
            self._one_minus_beta2_t.fill_(1.0 - eff_beta2)

            lr_scale_val = compute_muon_lr_scale(shape, lr_scale_mode)
            effective_lr = lr * lr_scale_val
            self._lr_scaled_t.fill_(lr * u0_total if use_equipartition else effective_lr)

            if use_subspace_torch:
                if torch_trace_norm:
                    spinup = 1.0 - (torch_beta ** pre_tstep)
                    alpha_eff_f = g_carnot * torch_alpha * spinup
                    self._torch_alpha_eff_t.fill_(alpha_eff_f)
                    self._torch_active_t.fill_(1.0 if alpha_eff_f > 0.0 else 0.0)
                else:
                    if torch_carnot_coupled:
                        eff_simmer = (1.0 - g_carnot) + g_carnot * torch_simmer
                        eff_gain = g_carnot * torch_gain
                        active_f = 1.0 if g_carnot > 0.0 else 0.0
                    else:
                        eff_simmer = torch_simmer
                        eff_gain = torch_gain
                        active_f = 1.0
                    inv_nv = (1.0 - torch_beta) / (1.0 + torch_beta)
                    nu = inv_nv * (1.0 - (torch_beta ** (2 * pre_tstep)))
                    self._torch_base_coeff_t.fill_(eff_simmer - eff_gain * nu)
                    self._torch_eff_gain_t.fill_(eff_gain)
                    self._torch_active_t.fill_(active_f)

            # When profiling on eager CPU (`timer is not None and not use_compile`), bracket 5a..5d
            # explicitly over the persistent 3D buffers without breaking compiled CUDA graphs.
            if timer is not None and not use_compile:
                with span("muon_stack_momentum"):
                    g_3d = torch.stack(gs, dim=0)
                    g_acc = (
                        g_3d
                        if g_3d.dtype == bkt.momentum_3d.dtype
                        else g_3d.to(dtype=bkt.momentum_3d.dtype)
                    )
                    mom_s = self._momentum_t.to(dtype=bkt.momentum_3d.dtype)
                    bkt.momentum_3d.mul_(mom_s).add_(g_acc)
                    u_3d = (
                        torch.addcmul(g_acc, bkt.momentum_3d, mom_s)
                        if nesterov
                        else bkt.momentum_3d
                    )
                with span("muon_polar_express"):
                    ortho_3d = _run_orthogonalizer(
                        u_3d,
                        method=ortho_method,
                        steps=ns_steps,
                        pe_l0=pe_l0,
                        eps=eps,
                        dtype=torch.bfloat16,
                        use_compile=False,
                    )
                    if polar_notch_kappa > 0.0:
                        ortho_3d = apply_polar_spectral_notch_batched(
                            u_3d,
                            ortho_3d,
                            kappa=polar_notch_kappa,
                            power=polar_notch_power,
                            use_fast_math=is_cuda,
                        )
                if use_normuon and bkt.second_momentum_3d is not None:
                    with span("muon_normuon_equi_scatter"):
                        v_mean = (
                            ortho_3d.to(torch.float32).square().mean(dim=red_dim, keepdim=True)
                        )
                        v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_size).sqrt()
                        bkt.second_momentum_3d.lerp_(v_mean, self._one_minus_beta2_t)
                        step_size = bkt.second_momentum_3d.clamp_min(1e-10).rsqrt()
                        scaled_sq = (v_mean * red_size) * step_size.square()
                        v_norm_new = scaled_sq.sum(dim=(-2, -1), keepdim=True).sqrt()
                        final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
                        ortho_3d = ortho_3d * final_scale.to(ortho_3d.dtype)
                if use_subspace_torch and bkt.torch_drift_3d is not None:
                    with span("muon_subspace_torch"):
                        ortho_3d = apply_subspace_torch_batched(
                            ortho_3d,
                            bkt.torch_drift_3d,
                            steps=pre_tstep,
                            beta=torch_beta,
                            simmer=torch_simmer,
                            gain=torch_gain,
                            normalize_rms=torch_normalize_rms,
                            norm_eps=1e-8,
                            trace_norm=torch_trace_norm,
                            alpha=torch_alpha,
                            carnot_coupled=torch_carnot_coupled,
                            carnot_c=torch_carnot_c,
                        )
                with span("muon_normuon_equi_scatter"):
                    if use_cautious:
                        p_stack = torch.stack(ps, dim=0)
                        g_cast = ortho_3d.to(dtype)
                        mask = (g_cast * p_stack) >= 0
                        if use_equipartition:
                            assert equi_r_eff is not None and equi_r_tot_eff is not None
                            s_i, e_i = bucket_slices[b_key]
                            equi_prefix = self._lr_scaled_t / equi_r_tot_eff
                            eff_lr_vec = (
                                equi_prefix
                                * (equi_r_eff[s_i:e_i] / math.sqrt(min(r_dim, c_dim)))
                            ).view(-1, 1, 1)
                            step_3d = (ortho_3d.to(torch.float32) * eff_lr_vec).to(dtype)
                            p_stack.sub_(step_3d + (lr * wd) * p_stack * mask)
                        else:
                            p_stack.sub_(effective_lr * g_cast + (lr * wd) * p_stack * mask)
                        _foreach_copy_(ps, list(p_stack.unbind(dim=0)))
                    elif use_equipartition:
                        assert equi_r_eff is not None and equi_r_tot_eff is not None
                        s_i, e_i = bucket_slices[b_key]
                        equi_prefix = self._lr_scaled_t / equi_r_tot_eff
                        eff_lr_vec = (
                            equi_prefix
                            * (equi_r_eff[s_i:e_i] / math.sqrt(min(r_dim, c_dim)))
                        ).view(-1, 1, 1)
                        step_3d = (ortho_3d.to(torch.float32) * eff_lr_vec).to(dtype)
                        if wd != 0.0:
                            _foreach_mul_(ps, 1.0 - lr * wd)
                        _foreach_add_(ps, list(step_3d.unbind(dim=0)), alpha=-1.0)
                    else:
                        if wd != 0.0:
                            _foreach_mul_(ps, 1.0 - lr * wd)
                        _foreach_add_(
                            ps, list(ortho_3d.to(dtype).unbind(dim=0)), alpha=-effective_lr
                        )
                continue

            with span("muon_stack_momentum"):
                g_3d = torch.stack(gs, dim=0)
                p_stack_in = torch.stack(ps, dim=0) if use_cautious else None

            bucket_fn = _build_fused_muon_bucket_fn(
                ortho_method=ortho_method,
                ns_steps=ns_steps,
                pe_l0=pe_l0,
                eps=eps,
                nesterov=nesterov,
                use_normuon=use_normuon,
                red_dim=red_dim,
                red_size=red_size,
                polar_notch_kappa=polar_notch_kappa,
                polar_notch_power=polar_notch_power,
                use_subspace_torch=use_subspace_torch,
                torch_trace_norm=torch_trace_norm,
                torch_normalize_rms=torch_normalize_rms,
                use_equipartition=use_equipartition,
                use_cautious=use_cautious,
                r_dim=r_dim,
                c_dim=c_dim,
                param_dtype=dtype,
                use_cuda_fast_math=is_cuda,
                use_compile=use_compile,
            )

            eq_slice: torch.Tensor | None = None
            if use_equipartition and equi_r_eff is not None:
                s_i, e_i = bucket_slices[b_key]
                eq_slice = equi_r_eff[s_i:e_i]

            with span("muon_polar_express"):
                out_3d = bucket_fn(
                    g_3d,
                    p_stack_in,
                    bkt.momentum_3d,
                    bkt.second_momentum_3d,
                    bkt.torch_drift_3d,
                    eq_slice,
                    equi_r_tot_eff if use_equipartition else None,
                    self._momentum_t,
                    self._one_minus_beta2_t,
                    self._lr_scaled_t,
                    self._wd_factor_t,
                    self._torch_alpha_eff_t,
                    self._torch_base_coeff_t,
                    self._torch_eff_gain_t,
                    self._torch_active_t,
                    self._torch_one_minus_beta_t,
                )

            with span("muon_normuon_equi_scatter"):
                if use_cautious:
                    _foreach_copy_(ps, list(out_3d.unbind(dim=0)))
                elif use_equipartition:
                    deferred_equi_ps.extend(ps)
                    deferred_equi_steps.extend(out_3d.unbind(dim=0))
                else:
                    if wd != 0.0:
                        _foreach_mul_(ps, 1.0 - lr * wd)
                    _foreach_add_(ps, list(out_3d.unbind(dim=0)), alpha=-effective_lr)

        if deferred_equi_ps:
            with span("muon_normuon_equi_scatter"):
                if wd != 0.0:
                    _foreach_mul_(deferred_equi_ps, 1.0 - lr * wd)
                _foreach_add_(deferred_equi_ps, deferred_equi_steps, alpha=-1.0)

        return True

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        return self._step_impl(closure, timer=None)

    def _step_impl(
        self,
        closure: Callable[[], float] | None = None,
        *,
        timer: Any = None,
    ) -> float | None:
        loss: float | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        span = timer.span if timer is not None else (lambda _k: nullcontext())

        with torch.no_grad():
            for group_idx, group in enumerate(self.param_groups):
                if self._can_use_fused_group(group):
                    if self._step_group_fused(group_idx, group, timer=timer):
                        continue

                with span("muon_stack_momentum"):
                    lr: float = group["lr"]
                    wd: float = group["weight_decay"]
                    momentum: float = group["momentum"]
                    nesterov: bool = group["nesterov"]
                    ns_steps: int = group["ns_steps"]
                    pe_l0: str = str(group.get("pe_l0", _PE_DEFAULT_L0))
                    eps: float = group["eps"]
                    lr_scale_mode: MuonLRScaleType = group["lr_scale"]
                    ortho_method: MuonOrthoType = group.get("ortho_method", "newton_schulz")
                    use_normuon: bool = group.get("normuon", False)
                    beta2: float = group.get("beta2", 0.9)
                    use_cautious: bool = group.get("cautious_wd", False)
                    use_fp64: bool = bool(group.get("fp64", False))
                    fp64_stages: int | None = group.get("fp64_stages", None)
                    fp64_square_only: bool = bool(group.get("fp64_square_only", True))
                    tikhonov_gate: float = float(group.get("tikhonov_gate", 0.0))
                    coherence_gamma: float = float(group.get("coherence_gamma", 0.0))
                    coherence_min_mult: float = float(group.get("coherence_min_mult", 0.08))
                    use_equipartition: bool = bool(group.get("equipartition", False))
                    use_subspace_torch: bool = bool(group.get("subspace_torch", False))
                    polar_notch_kappa = float(group.get("polar_notch_kappa", 0.0))
                    polar_notch_power = int(group.get("polar_notch_power", 2))
                    torch_beta: float = float(group.get("torch_beta", 0.99))
                    torch_simmer: float = float(group.get("torch_simmer", 0.55))
                    torch_gain: float = float(group.get("torch_gain", 2.50))
                    torch_normalize_rms: bool = bool(group.get("torch_normalize_rms", False))
                    torch_trace_norm: bool = bool(group.get("torch_trace_norm", False))
                    torch_alpha: float = float(group.get("torch_alpha", 0.65))
                    torch_carnot_coupled: bool = bool(group.get("torch_carnot_coupled", False))
                    torch_carnot_c: float = float(group.get("torch_carnot_c", 0.0))
                    compile_ns: bool = group.get("compile_ns", True)
                    ortho_dtype = torch.float64 if use_fp64 else torch.bfloat16
                    sec_dtype = torch.float64 if use_fp64 else torch.float32
                    eff_eps = min(eps, 1e-16) if use_fp64 else eps

                    # Bucket active parameters by (shape, dtype, device) for batched 3D orthogonalization
                    buckets: dict[
                        tuple[torch.Size, torch.dtype, torch.device],
                        tuple[
                            list[torch.Tensor],
                            list[torch.Tensor],
                            list[torch.Tensor],
                            list[torch.Tensor],
                            list[bool],
                            list[torch.Tensor],
                            list[int],
                            list[torch.Tensor],
                            list[int],
                        ],
                    ] = {}

                    for p in group["params"]:
                        if p.grad is None:
                            continue
                        state = self.state[p]
                        buf_dtype = torch.float64 if use_fp64 else p.dtype
                        if "momentum_buffer" not in state:
                            state["momentum_buffer"] = torch.zeros_like(p, dtype=buf_dtype)
                        elif state["momentum_buffer"].dtype != buf_dtype:
                            state["momentum_buffer"] = state["momentum_buffer"].to(dtype=buf_dtype)

                        if coherence_gamma > 0.0:
                            if "grad_sq_ema" not in state:
                                state["grad_sq_ema"] = torch.zeros((), device=p.device, dtype=torch.float32)
                            state["coherence_steps"] = int(state.get("coherence_steps", 0)) + 1

                        is_new_sec = False
                        if use_normuon:
                            if "second_momentum_buffer" not in state:
                                sec_shape = (
                                    (p.size(0), 1) if p.size(0) >= p.size(1) else (1, p.size(1))
                                )
                                state["second_momentum_buffer"] = torch.zeros(
                                    sec_shape, device=p.device, dtype=sec_dtype
                                )
                                is_new_sec = True
                            elif state["second_momentum_buffer"].dtype != sec_dtype:
                                state["second_momentum_buffer"] = state["second_momentum_buffer"].to(
                                    dtype=sec_dtype
                                )

                        pre_torch_steps = 0
                        if use_subspace_torch:
                            if "torch_drift_buf" not in state:
                                state["torch_drift_buf"] = torch.zeros_like(p, dtype=sec_dtype)
                            elif state["torch_drift_buf"].dtype != sec_dtype:
                                state["torch_drift_buf"] = state["torch_drift_buf"].to(
                                    dtype=sec_dtype
                                )
                            pre_torch_steps = int(state.get("torch_steps", 0))
                            state["torch_steps"] = pre_torch_steps + 1

                        key = (p.shape, p.dtype, p.device)
                        if key not in buckets:
                            buckets[key] = ([], [], [], [], [], [], [], [], [])
                        (
                            p_list,
                            g_list,
                            b_list,
                            s_list,
                            new_list,
                            v_list,
                            cstep_list,
                            t_list,
                            tstep_list,
                        ) = buckets[key]
                        p_list.append(p)
                        g_list.append(p.grad)
                        b_list.append(state["momentum_buffer"])
                        if use_normuon:
                            s_list.append(state["second_momentum_buffer"])
                            new_list.append(is_new_sec)
                        if coherence_gamma > 0.0:
                            v_list.append(state["grad_sq_ema"])
                            cstep_list.append(int(state["coherence_steps"]))
                        if use_subspace_torch:
                            t_list.append(state["torch_drift_buf"])
                            tstep_list.append(pre_torch_steps)

                equi_r_eff: torch.Tensor | None = None
                equi_scale_prefix: torch.Tensor | None = None
                bucket_slices: dict[
                    tuple[torch.Size, torch.dtype, torch.device], tuple[int, int]
                ] = {}
                if use_equipartition and buckets:
                    with span("muon_normuon_equi_scatter"):
                        all_active_ps: list[torch.Tensor] = []
                        u0_sq_sum = 0.0
                        for b_key, b_tuple in buckets.items():
                            b_ps = b_tuple[0]
                            b_len = len(b_ps)
                            s_idx = len(all_active_ps)
                            all_active_ps.extend(b_ps)
                            bucket_slices[b_key] = (s_idx, s_idx + b_len)
                            b_shape = b_key[0]
                            b_dmin = min(int(b_shape[0]), int(b_shape[1]))
                            b_lr_scale = compute_muon_lr_scale(b_shape, lr_scale_mode)
                            u0_sq_sum += b_len * (b_lr_scale * b_lr_scale * b_dmin)
                        u0_total = math.sqrt(u0_sq_sum)
                        m_count = len(all_active_ps)
                        norm_dtype = torch.float64 if use_fp64 else torch.float32
                        raw_norms = torch._foreach_norm(all_active_ps)  # pyright: ignore[reportPrivateImportUsage]
                        if raw_norms[0].dtype == norm_dtype and all(
                            n.dtype == norm_dtype for n in raw_norms
                        ):
                            r_vec = torch.stack(raw_norms)
                        else:
                            r_vec = torch.stack([n.to(dtype=norm_dtype) for n in raw_norms])
                        r_raw = torch.linalg.vector_norm(r_vec)
                        floor_val = (1e-4 / math.sqrt(m_count)) * r_raw.clamp_min(1e-12)
                        equi_r_eff = torch.maximum(r_vec, floor_val)
                        r_tot_eff = torch.linalg.vector_norm(equi_r_eff).clamp_min(1e-12)
                        equi_scale_prefix = (lr * u0_total) / r_tot_eff

                for b_key, (
                    ps,
                    gs,
                    bufs,
                    sec_bufs,
                    sec_is_new,
                    v_bufs,
                    cstep_list,
                    t_bufs,
                    tstep_list,
                ) in buckets.items():
                    shape, dtype, _device = b_key
                    with span("muon_stack_momentum"):
                        # 1. Fused multi-tensor momentum accumulation: B_t = mu * B_{t-1} + G_t
                        buf_dtype = torch.float64 if use_fp64 else dtype
                        gs_acc = [g.to(dtype=buf_dtype) if g.dtype != buf_dtype else g for g in gs]
                        _foreach_mul_(bufs, momentum)
                        _foreach_add_(bufs, gs_acc)
                        update_inputs = (
                            _foreach_add(gs_acc, bufs, alpha=momentum) if nesterov else bufs
                        )

                        # 2. Batched 3D orthogonalization (Newton-Schulz or Polar Express)
                        stacked = torch.stack(update_inputs, dim=0)

                    with span("muon_polar_express"):
                        ortho_3d = _run_orthogonalizer(
                            stacked,
                            method=ortho_method,
                            steps=ns_steps,
                            pe_l0=pe_l0,
                            eps=eff_eps,
                            dtype=ortho_dtype,
                            fp64_stages=fp64_stages,
                            fp64_square_only=fp64_square_only,
                            tikhonov_gate=tikhonov_gate,
                            use_compile=compile_ns,
                        )
                        if polar_notch_kappa > 0.0:
                            ortho_3d = apply_polar_spectral_notch_batched(
                                stacked,
                                ortho_3d,
                                kappa=polar_notch_kappa,
                                power=polar_notch_power,
                                use_fast_math=False,
                            )

                    # 3. Optional NorMuon factored 2nd-moment variance reduction (preserving ||O||_F)
                    if use_normuon and sec_bufs:
                        with span("muon_normuon_equi_scatter"):
                            red_dim = -1 if shape[0] >= shape[1] else -2
                            red_size = shape[red_dim]
                            clamp_floor = 1e-20 if use_fp64 else 1e-10
                            v_mean = ortho_3d.to(sec_dtype).square().mean(dim=red_dim, keepdim=True)
                            v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_size).sqrt()

                            sec_stack = torch.stack(sec_bufs, dim=0)
                            if all(sec_is_new):
                                sec_stack.copy_(v_mean)
                            else:
                                sec_stack.lerp_(v_mean, 1.0 - beta2)
                            _foreach_copy_(sec_bufs, list(sec_stack.unbind(dim=0)))

                            step_size = sec_stack.clamp_min(clamp_floor).rsqrt()
                            scaled_sq = (v_mean * red_size) * step_size.square()
                            v_norm_new = scaled_sq.sum(dim=(-2, -1), keepdim=True).sqrt()
                            final_scale = step_size * (v_norm / v_norm_new.clamp_min(clamp_floor))
                            ortho_3d = ortho_3d * final_scale.to(ortho_3d.dtype)

                    # 3b. Optional SVD-Free Subspace Drift-Conductivity Torch ("Chef's Gas Torch")
                    if use_subspace_torch and t_bufs:
                        with span("muon_subspace_torch"):
                            o_bar_stack = torch.stack(t_bufs, dim=0)
                            ortho_3d = apply_subspace_torch_batched(
                                ortho_3d,
                                o_bar_stack,
                                steps=tstep_list,
                                beta=torch_beta,
                                simmer=torch_simmer,
                                gain=torch_gain,
                                normalize_rms=torch_normalize_rms,
                                norm_eps=1e-16 if use_fp64 else 1e-8,
                                trace_norm=torch_trace_norm,
                                alpha=torch_alpha,
                                carnot_coupled=torch_carnot_coupled,
                                carnot_c=torch_carnot_c,
                            )
                            _foreach_copy_(t_bufs, list(o_bar_stack.unbind(dim=0)))

                    with span("muon_normuon_equi_scatter"):
                        # 4. Endogenous Brownian-Floor Coherence Cooling (`v_t = mu^2 v_{t-1} + ||G_t||_F^2`)
                        alpha_coh: torch.Tensor | None = None
                        if coherence_gamma > 0.0 and v_bufs:
                            g_sq = torch.stack([g.float().pow(2).sum() for g in gs_acc], dim=0)
                            b_sq = torch.stack([b.float().pow(2).sum() for b in bufs], dim=0)
                            v_stack = torch.stack(v_bufs, dim=0)
                            v_stack.mul_(momentum * momentum).add_(g_sq)
                            _foreach_copy_(v_bufs, list(v_stack.unbind(dim=0)))
                            snr = (b_sq / (v_stack + 1e-30) - 1.0).clamp_min(0.0)
                            raw_coh = (snr / (coherence_gamma + snr)).clamp(
                                min=coherence_min_mult, max=1.0
                            )
                            min_cstep = min(cstep_list) if cstep_list else 25
                            if min_cstep < 25:
                                boot_floor = torch.tensor(
                                    [max(0.0, 1.0 - s / 25.0) for s in cstep_list],
                                    device=raw_coh.device,
                                    dtype=raw_coh.dtype,
                                )
                                raw_coh = torch.maximum(raw_coh, boot_floor)
                            alpha_coh = raw_coh.view(-1, 1, 1)
                            ortho_3d = ortho_3d * alpha_coh.to(ortho_3d.dtype)

                        # 5. Decoupled (or Cautious / Coherence-Coupled) weight decay & orthogonalized step
                        if not use_equipartition:
                            effective_lr = lr * compute_muon_lr_scale(shape, lr_scale_mode)
                            if use_fp64 and dtype != torch.float64:
                                p_stack = torch.stack(ps, dim=0).to(torch.float64)
                                g_cast = ortho_3d.to(torch.float64)
                                wd_factor = (
                                    (lr * wd) * alpha_coh.to(torch.float64)
                                    if alpha_coh is not None
                                    else (lr * wd)
                                )
                                if use_cautious and wd != 0.0:
                                    mask = (g_cast * p_stack) >= 0
                                    p_stack.sub_(effective_lr * g_cast + wd_factor * p_stack * mask)
                                else:
                                    if wd != 0.0:
                                        p_stack.mul_(1.0 - wd_factor)
                                    p_stack.add_(g_cast, alpha=-effective_lr)
                                _foreach_copy_(ps, list(p_stack.to(dtype).unbind(dim=0)))
                            elif (use_cautious or alpha_coh is not None) and wd != 0.0:
                                p_stack = torch.stack(ps, dim=0)
                                g_cast = ortho_3d.to(dtype)
                                wd_factor = (
                                    (lr * wd) * alpha_coh.to(p_stack.dtype)
                                    if alpha_coh is not None
                                    else (lr * wd)
                                )
                                if use_cautious:
                                    mask = (g_cast * p_stack) >= 0
                                    p_stack.sub_(effective_lr * g_cast + wd_factor * p_stack * mask)
                                else:
                                    p_stack.mul_(1.0 - wd_factor)
                                    p_stack.add_(g_cast, alpha=-effective_lr)
                                _foreach_copy_(ps, list(p_stack.unbind(dim=0)))
                            else:
                                if wd != 0.0:
                                    _foreach_mul_(ps, 1.0 - lr * wd)
                                ortho_list = list(ortho_3d.to(dtype).unbind(dim=0))
                                _foreach_add_(ps, ortho_list, alpha=-effective_lr)
                        else:
                            assert equi_r_eff is not None and equi_scale_prefix is not None
                            s_idx, e_idx = bucket_slices[b_key]
                            r_eff_bucket = equi_r_eff[s_idx:e_idx]
                            d_min = min(int(shape[0]), int(shape[1]))
                            effective_lr_vec = (
                                equi_scale_prefix * (r_eff_bucket / math.sqrt(d_min))
                            ).view(-1, 1, 1)
                            step_dtype = (
                                torch.float64
                                if (use_fp64 or dtype == torch.float64)
                                else torch.float32
                            )
                            if use_fp64 and dtype != torch.float64:
                                p_stack = torch.stack(ps, dim=0).to(torch.float64)
                                g_cast = ortho_3d.to(torch.float64)
                                step_3d = g_cast * effective_lr_vec.to(torch.float64)
                                wd_factor = (
                                    (lr * wd) * alpha_coh.to(torch.float64)
                                    if alpha_coh is not None
                                    else (lr * wd)
                                )
                                if use_cautious and wd != 0.0:
                                    mask = (g_cast * p_stack) >= 0
                                    p_stack.sub_(step_3d + wd_factor * p_stack * mask)
                                else:
                                    if wd != 0.0:
                                        p_stack.mul_(1.0 - wd_factor)
                                    p_stack.sub_(step_3d)
                                _foreach_copy_(ps, list(p_stack.to(dtype).unbind(dim=0)))
                            elif (use_cautious or alpha_coh is not None) and wd != 0.0:
                                p_stack = torch.stack(ps, dim=0)
                                g_cast = ortho_3d.to(dtype)
                                step_3d = (
                                    ortho_3d.to(step_dtype) * effective_lr_vec.to(step_dtype)
                                ).to(dtype)
                                wd_factor = (
                                    (lr * wd) * alpha_coh.to(p_stack.dtype)
                                    if alpha_coh is not None
                                    else (lr * wd)
                                )
                                if use_cautious:
                                    mask = (g_cast * p_stack) >= 0
                                    p_stack.sub_(step_3d + wd_factor * p_stack * mask)
                                else:
                                    p_stack.mul_(1.0 - wd_factor)
                                    p_stack.sub_(step_3d)
                                _foreach_copy_(ps, list(p_stack.unbind(dim=0)))
                            else:
                                if wd != 0.0:
                                    _foreach_mul_(ps, 1.0 - lr * wd)
                                step_3d = (
                                    ortho_3d.to(step_dtype) * effective_lr_vec.to(step_dtype)
                                ).to(dtype)
                                _foreach_add_(ps, list(step_3d.unbind(dim=0)), alpha=-1.0)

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
        fp32_master_weights: bool = False,
        model_param_dtype: torch.dtype | None = None,
        keep_model_grad_buffers: bool = False,
    ) -> None:
        self.cfg = cfg
        self.keep_model_grad_buffers: bool = bool(keep_model_grad_buffers)
        raw_routing = partition_parameters(model)
        unique_model_params: list[nn.Parameter] = [
            p for p in model.parameters() if p.requires_grad
        ]
        need_master = bool(
            fp32_master_weights
            and (
                model_param_dtype in (torch.bfloat16, torch.float16)
                or any(
                    p.dtype in (torch.bfloat16, torch.float16)
                    for p in unique_model_params
                )
            )
        )
        self.uses_fp32_master: bool = need_master
        self.model_params: list[nn.Parameter] = unique_model_params
        if need_master:
            master_params = [
                nn.Parameter(
                    p.detach().to(dtype=torch.float32).clone(),
                    requires_grad=True,
                )
                for p in unique_model_params
            ]
            self.master_params: list[nn.Parameter] = master_params
            self._model_to_master: dict[int, nn.Parameter] = {
                id(p): m_p
                for p, m_p in zip(unique_model_params, master_params, strict=True)
            }
            for p, m_p in zip(unique_model_params, master_params, strict=True):
                target_dt = model_param_dtype if model_param_dtype is not None else p.dtype
                if p.dtype != target_dt:
                    p.data = m_p.detach().to(dtype=target_dt)
                else:
                    p.data.copy_(m_p.detach())
            self.routing = ParameterRouting(
                muon_params=[self._model_to_master[id(p)] for p in raw_routing.muon_params],
                muon_names=list(raw_routing.muon_names),
                adamw_decay_params=[
                    self._model_to_master[id(p)] for p in raw_routing.adamw_decay_params
                ],
                adamw_decay_names=list(raw_routing.adamw_decay_names),
                adamw_nodecay_params=[
                    self._model_to_master[id(p)] for p in raw_routing.adamw_nodecay_params
                ],
                adamw_nodecay_names=list(raw_routing.adamw_nodecay_names),
            )
        else:
            self.master_params = unique_model_params
            self._model_to_master = {}
            self.routing = raw_routing
        self.optimizers: list[torch.optim.Optimizer] = []

        # 1. Muon optimizer for all 2D hidden Transformer matrices
        self.muon_opt: torch.optim.Optimizer | None = None
        if self.routing.muon_params:
            if cfg.muon_backend == "torch":
                if cfg.muon_equipartition:
                    raise ValueError(
                        "optim.muon_equipartition=True requires optim.muon_backend='custom'."
                    )
                if cfg.muon_subspace_torch:
                    raise ValueError(
                        "optim.muon_subspace_torch=True requires optim.muon_backend='custom'."
                    )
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
                    pe_l0=cfg.muon_pe_l0,
                    lr_scale=cfg.muon_lr_scale,
                    ortho_method=cfg.muon_ortho,
                    normuon=cfg.muon_normuon,
                    beta2=cfg.muon_beta2,
                    cautious_wd=cfg.muon_cautious_wd,
                    fp64=cfg.muon_fp64,
                    fp64_stages=cfg.muon_fp64_stages,
                    fp64_square_only=cfg.muon_fp64_square_only,
                    tikhonov_gate=cfg.muon_tikhonov_gate,
                    coherence_gamma=cfg.muon_coherence_gamma,
                    coherence_min_mult=cfg.muon_coherence_min_mult,
                    equipartition=cfg.muon_equipartition,
                    subspace_torch=cfg.muon_subspace_torch,
                    torch_beta=cfg.muon_torch_beta,
                    torch_simmer=cfg.muon_torch_simmer,
                    torch_gain=cfg.muon_torch_gain,
                    torch_normalize_rms=cfg.muon_torch_normalize_rms,
                    torch_trace_norm=cfg.muon_torch_trace_norm,
                    torch_alpha=cfg.muon_torch_alpha,
                    torch_carnot_coupled=cfg.muon_torch_carnot_coupled,
                    polar_notch_kappa=cfg.muon_polar_notch_kappa,
                    polar_notch_power=cfg.muon_polar_notch_power,
                    fused_step=cfg.muon_fused_step,
                    compile_ns=compile_muon,
                )
            for group in self.muon_opt.param_groups:
                group["initial_lr"] = cfg.muon_lr
                group["initial_wd"] = cfg.muon_weight_decay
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
    def muon(self) -> torch.optim.Optimizer | None:
        return self.muon_opt

    @property
    def adamw(self) -> torch.optim.AdamW | None:
        return self.adamw_opt

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return [g for opt in self.optimizers for g in opt.param_groups]

    @torch.no_grad()
    def ensure_grad_buffers(self) -> None:
        """Preallocate stable zeroed `.grad` buffers outside CUDAGraph capture."""
        for p in self.model_params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.keep_model_grad_buffers:
            self.ensure_grad_buffers()
        opt_set_to_none = (
            False
            if (self.keep_model_grad_buffers and not self.uses_fp32_master)
            else set_to_none
        )
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=opt_set_to_none)
        if self.uses_fp32_master:
            eff_model_none = False if self.keep_model_grad_buffers else set_to_none
            active_grads = [p.grad for p in self.model_params if p.grad is not None]
            if active_grads:
                if eff_model_none:
                    for p in self.model_params:
                        p.grad = None
                else:
                    _foreach_zero_(active_grads)

    @torch.no_grad()
    def sync_grads_to_master(self) -> None:
        """Copy reduced-precision `model_params[*].grad` into FP32 `master_params[*].grad`."""
        if not self.uses_fp32_master:
            return
        src_grads: list[torch.Tensor] = []
        dst_grads: list[torch.Tensor] = []
        active_model_ps: list[nn.Parameter] = []
        for p, m_p in zip(self.model_params, self.master_params, strict=True):
            if p.grad is None:
                continue
            if m_p.grad is None:
                m_p.grad = torch.empty_like(m_p)
            src_grads.append(p.grad)
            dst_grads.append(m_p.grad)
            active_model_ps.append(p)
        if src_grads:
            _foreach_copy_(dst_grads, src_grads)
            if self.keep_model_grad_buffers:
                _foreach_zero_(src_grads)
            else:
                for p in active_model_ps:
                    p.grad = None

    @torch.no_grad()
    def sync_master_to_model(self) -> None:
        """Project updated FP32 `master_params` down into reduced-precision `model_params`."""
        if not self.uses_fp32_master or not self.model_params:
            return
        _foreach_copy_(self.model_params, self.master_params)

    @torch.no_grad()
    def export_fp32_state_dict(
        self, model: nn.Module, *, cpu: bool = True
    ) -> dict[str, torch.Tensor]:
        """Export a clean FP32 `state_dict` for `model` backed by `master_params` (0 GPU bytes when `cpu=True`)."""
        raw = getattr(model, "_orig_mod", model)
        out: dict[str, torch.Tensor] = {}
        for k, v in raw.state_dict(keep_vars=True).items():
            clean_k = k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k
            src = (
                self._model_to_master[id(v)]
                if (self.uses_fp32_master and id(v) in self._model_to_master)
                else v
            )
            if cpu:
                out[clean_k] = (
                    src.detach().cpu() if src.is_cuda else src.detach().clone()
                )
            else:
                out[clean_k] = src.detach().clone()
        return out

    def step(self, *, sync_model: bool = True) -> None:
        self.sync_grads_to_master()
        for opt in self.optimizers:
            opt.step()
        if sync_model:
            self.sync_master_to_model()

    def warmup_compile(self) -> None:
        """Pre-compile static Muon 3D bucket kernels before step 1 without mutating state."""
        if isinstance(self.muon_opt, Muon):
            self.muon_opt.warmup_compile()

    def set_lr_multiplier(
        self,
        multiplier: float,
        *,
        adamw_multiplier: float | None = None,
    ) -> None:
        """Scale Muon and AdamW base learning rates (with optional decoupled AdamW multiplier)."""
        adam_mult = multiplier if adamw_multiplier is None else adamw_multiplier
        wd_floor = min(max(float(self.cfg.muon_wd_min_ratio), 0.0), 1.0)
        for group in self.param_groups:
            is_muon = group.get("role") == "muon"
            group_mult = multiplier if is_muon else adam_mult
            group["lr"] = float(group["initial_lr"]) * group_mult
            if is_muon and self.cfg.muon_wd_schedule == "coupled_lr":
                base_wd = float(group.get("initial_wd", self.cfg.muon_weight_decay))
                group["weight_decay"] = base_wd * (wd_floor + (1.0 - wd_floor) * multiplier)

    def set_lr_multipliers(
        self,
        *,
        muon_mult: float,
        adamw_mult: float | None = None,
    ) -> None:
        """Set decoupled Muon and AdamW learning-rate multipliers."""
        self.set_lr_multiplier(float(muon_mult), adamw_multiplier=adamw_mult)

    def set_torch_carnot_c(self, carnot_c: float) -> None:
        """Propagate scalar Carnot lever `c` to Muon param groups for `(1 - c)` Subspace-Torch gating."""
        if self.muon_opt is not None:
            c_val = float(carnot_c)
            for group in self.muon_opt.param_groups:
                group["torch_carnot_c"] = c_val

    def current_lrs(self) -> dict[str, float]:
        lrs: dict[str, float] = {}
        if self.muon_opt is not None:
            lrs["muon"] = float(self.muon_opt.param_groups[0]["lr"])
        if self.adamw_opt is not None:
            lrs["adamw"] = float(self.adamw_opt.param_groups[0]["lr"])
        return lrs

    def state_dict(self, *, cpu: bool = False) -> dict[str, Any]:
        if self.muon_opt is None:
            muon_sd = None
        elif isinstance(self.muon_opt, Muon):
            muon_sd = self.muon_opt.state_dict(cpu=cpu)
        else:
            muon_sd = self.muon_opt.state_dict()
            if cpu:
                muon_sd["state"] = {
                    pid: {
                        k: (v.detach().cpu() if isinstance(v, torch.Tensor) and v.is_cuda else v)
                        for k, v in p_st.items()
                    }
                    for pid, p_st in muon_sd.get("state", {}).items()
                }
        if self.adamw_opt is None:
            adamw_sd = None
        else:
            adamw_sd = self.adamw_opt.state_dict()
            if cpu:
                adamw_sd["state"] = {
                    pid: {
                        k: (v.detach().cpu() if isinstance(v, torch.Tensor) and v.is_cuda else v)
                        for k, v in p_st.items()
                    }
                    for pid, p_st in adamw_sd.get("state", {}).items()
                }
        return {
            "muon": muon_sd,
            "adamw": adamw_sd,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if self.muon_opt is not None and state.get("muon") is not None:
            self.muon_opt.load_state_dict(state["muon"])
            for group in self.muon_opt.param_groups:
                group["initial_lr"] = self.cfg.muon_lr
                group["initial_wd"] = self.cfg.muon_weight_decay
                group["lr"] = self.cfg.muon_lr
                group["weight_decay"] = self.cfg.muon_weight_decay
                group["momentum"] = self.cfg.muon_momentum
                group["nesterov"] = self.cfg.muon_nesterov
                group["ns_steps"] = self.cfg.muon_ns_steps
                group["pe_l0"] = self.cfg.muon_pe_l0
                if "ortho_method" in group:
                    group["ortho_method"] = self.cfg.muon_ortho
                if "normuon" in group:
                    group["normuon"] = self.cfg.muon_normuon
                if "beta2" in group:
                    group["beta2"] = self.cfg.muon_beta2
                if "cautious_wd" in group:
                    group["cautious_wd"] = self.cfg.muon_cautious_wd
                if "fp64" in group or self.cfg.muon_fp64:
                    group["fp64"] = self.cfg.muon_fp64
                if "fp64_stages" in group or self.cfg.muon_fp64_stages is not None:
                    group["fp64_stages"] = self.cfg.muon_fp64_stages
                if "fp64_square_only" in group or self.cfg.muon_fp64:
                    group["fp64_square_only"] = self.cfg.muon_fp64_square_only
                group["tikhonov_gate"] = self.cfg.muon_tikhonov_gate
                group["equipartition"] = self.cfg.muon_equipartition
                group["subspace_torch"] = self.cfg.muon_subspace_torch
                group["torch_beta"] = self.cfg.muon_torch_beta
                group["torch_simmer"] = self.cfg.muon_torch_simmer
                group["torch_gain"] = self.cfg.muon_torch_gain
                group["torch_normalize_rms"] = self.cfg.muon_torch_normalize_rms
                group["torch_trace_norm"] = self.cfg.muon_torch_trace_norm
                group["torch_alpha"] = self.cfg.muon_torch_alpha
                group["torch_carnot_coupled"] = self.cfg.muon_torch_carnot_coupled
                group["polar_notch_kappa"] = self.cfg.muon_polar_notch_kappa
                group["polar_notch_power"] = self.cfg.muon_polar_notch_power
                group["fused_step"] = self.cfg.muon_fused_step
                group.setdefault("torch_carnot_c", 0.0)
            target_sec_dtype = torch.float64 if self.cfg.muon_fp64 else torch.float32
            for param, p_state in self.muon_opt.state.items():
                target_buf_dtype = torch.float64 if self.cfg.muon_fp64 else param.dtype
                mbuf = p_state.get("momentum_buffer")
                if isinstance(mbuf, torch.Tensor) and mbuf.dtype != target_buf_dtype:
                    p_state["momentum_buffer"] = mbuf.to(dtype=target_buf_dtype)
                sbuf = p_state.get("second_momentum_buffer")
                if isinstance(sbuf, torch.Tensor) and sbuf.dtype != target_sec_dtype:
                    p_state["second_momentum_buffer"] = sbuf.to(dtype=target_sec_dtype)
                tbuf = p_state.get("torch_drift_buf")
                if isinstance(tbuf, torch.Tensor) and tbuf.dtype != target_sec_dtype:
                    p_state["torch_drift_buf"] = tbuf.to(dtype=target_sec_dtype)
            if isinstance(self.muon_opt, Muon):
                self.muon_opt._rebuild_fused_buckets_from_state()
        if self.adamw_opt is not None and state.get("adamw") is not None:
            self.adamw_opt.load_state_dict(state["adamw"])
            for group in self.adamw_opt.param_groups:
                group["initial_lr"] = self.cfg.adamw_lr
                group["lr"] = self.cfg.adamw_lr
                group["betas"] = self.cfg.adamw_betas
                group["eps"] = self.cfg.adamw_eps
                if group.get("role") == "adamw_decay":
                    group["weight_decay"] = self.cfg.adamw_weight_decay
