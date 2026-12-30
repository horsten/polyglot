"""Edge-CPU & Evaluation Quantization + Compact Standalone Export for `Seq2SeqTransformer`.

Supported quantization modes (`QuantizeMode`):
    - `"none"`             : Unmodified model precision (or native `polyglot_edge_v1` weights).
    - `"int8"`             : Smart dynamic `W8A8` (`x86` / `FBGEMM` or ARM `QNNPACK` on CPU; exact
                             dynamic fake-quant on CUDA) with per-token dynamic `UINT8` outlier
                             isolation on degree-2 FFN down-projections (`SwiGLUFFN.w_down` and
                             `relu_sq` `StandardFFN.w_out`), keeping 100% native C++ packed `INT8`
                             execution on CPU without sink-token range collapse.
    - `"int8-raw"`         : Uniform global per-call dynamic `W8A8` across every `nn.Linear` without
                             per-token degree-2 FFN protection (for quantization ablations).
    - `"int8-weight-only"` : Compact per-row symmetric `INT8` (`[-127, +127]`) + `FP16` `[rows, 1]`
                             scales (`W8A32` / `W8A16`), preserving `tie_embeddings=True` buffer
                             sharing (`1×` storage across `shared_embedding` and `lm_head`).
    - `"int4"`             : Compact packed `2 × int4` (`[-7, +7]`, biased `+8` into `[1..15]`
                             low/high `uint8` nibbles) with `group_size=64` (`W4g64`) + `FP16`
                             `[rows, n_groups]` scales, also preserving tied buffer sharing.
"""

from __future__ import annotations

import copy
import datetime as dt
from pathlib import Path
import platform
import time
from typing import Any, Literal, cast
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from polyglot.config import PolyglotConfig
from polyglot.hardware import resolve_device
from polyglot.model import Seq2SeqTransformer
from polyglot.model.ffn import StandardFFN, SwiGLUFFN
from polyglot.model.positional import RotaryEmbedding, build_input_positional_encoding
from polyglot.tokenizer import PolyglotTokenizer

QuantizeMode = Literal["none", "int8", "int8-raw", "int8-weight-only", "int4"]
VALID_QUANTIZE_MODES: tuple[QuantizeMode, ...] = (
    "none",
    "int8",
    "int8-raw",
    "int8-weight-only",
    "int4",
)
QUANTIZED_FORMAT_V1 = "polyglot_edge_v1"

_MIB = float(1024 * 1024)
_FP16_TINY = float(torch.finfo(torch.float16).tiny)
_FP16_MAX = float(torch.finfo(torch.float16).max)


def parse_quantize_mode(raw: str) -> QuantizeMode:
    """Validate and normalize a CLI or API quantization mode string."""
    cleaned = raw.strip().lower()
    if cleaned not in VALID_QUANTIZE_MODES:
        valid = ", ".join(repr(m) for m in VALID_QUANTIZE_MODES)
        raise ValueError(f"Unsupported quantize mode {raw!r}; expected one of {valid}.")
    return cast(QuantizeMode, cleaned)


def select_cpu_quantized_engine() -> str:
    """Select the optimal C++ quantized engine (`x86` on x86_64, `qnnpack` on ARM/aarch64)."""
    machine = platform.machine().lower()
    supported = set(torch.backends.quantized.supported_engines)
    is_arm = machine in ("aarch64", "arm64") or machine.startswith("arm")
    is_x86 = machine in ("x86_64", "amd64", "i386", "i686")

    if is_x86:
        candidates: tuple[str, ...] = ("x86", "fbgemm", "onednn", "qnnpack")
    elif is_arm:
        candidates = ("qnnpack", "x86", "fbgemm", "onednn")
    else:
        candidates = ("x86", "fbgemm", "qnnpack", "onednn")

    for engine in candidates:
        if engine in supported:
            torch.backends.quantized.engine = engine
            return engine
    return str(torch.backends.quantized.engine)


# ---------------------------------------------------------------------------
# Tensor-level quantization, bit-packing & dequantization primitives
# ---------------------------------------------------------------------------


def quantize_per_row_int8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight `(rows, cols)` to symmetric per-row `INT8` `[-127, 127]` + `FP16` `[rows, 1]` scale."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}.")
    w_fp32 = weight.detach().to(torch.float32)
    max_abs = w_fp32.abs().amax(dim=1, keepdim=True)
    raw_scale = max_abs / 127.0
    scale = torch.where(
        raw_scale > 0.0,
        raw_scale.clamp(min=_FP16_TINY, max=_FP16_MAX),
        torch.ones_like(raw_scale),
    ).to(torch.float16)
    qweight = (
        torch.clamp(torch.round(w_fp32 / scale.to(torch.float32)), -127.0, 127.0)
        .to(torch.int8)
        .contiguous()
    )
    return qweight, scale.contiguous()


def dequantize_per_row_int8(
    qweight: torch.Tensor,
    scale: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize `(qweight: int8 [rows, cols], scale: fp16 [rows, 1])` into `dtype`."""
    return qweight.to(dtype=dtype) * scale.to(dtype=dtype)


def _int4_layout(cols: int, group_size: int) -> tuple[int, int, int]:
    """Return `(n_groups, grouped_cols, packed_cols)` for arbitrary `cols` and `group_size`."""
    if cols < 1:
        raise ValueError(f"cols must be >= 1, got {cols}.")
    if group_size < 2:
        raise ValueError(f"group_size must be >= 2, got {group_size}.")
    n_groups = (cols + group_size - 1) // group_size
    grouped_cols = n_groups * group_size
    even_cols = grouped_cols + (grouped_cols % 2)
    packed_cols = even_cols // 2
    return n_groups, grouped_cols, packed_cols


def quantize_groupwise_int4(
    weight: torch.Tensor,
    *,
    group_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D `weight` `(rows, cols)` to packed `2×int4` `uint8` + `FP16` `[rows, n_groups]` scale.

    Each signed 4-bit weight in `[-7, +7]` is biased by `+8` into `[1..15]`:
        - even column `2j`   -> low nibble  (`bits [3:0]`)
        - odd  column `2j+1` -> high nibble (`bits [7:4]`)
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}.")
    rows, cols = weight.shape
    n_groups, grouped_cols, _ = _int4_layout(cols, group_size)

    w_fp32 = weight.detach().to(torch.float32)
    if grouped_cols > cols:
        w_fp32 = F.pad(w_fp32, (0, grouped_cols - cols), value=0.0)

    w_grouped = w_fp32.view(rows, n_groups, group_size)
    max_abs = w_grouped.abs().amax(dim=2)
    raw_scale = max_abs / 7.0
    scale = torch.where(
        raw_scale > 0.0,
        raw_scale.clamp(min=_FP16_TINY, max=_FP16_MAX),
        torch.ones_like(raw_scale),
    ).to(torch.float16)

    q_signed = torch.clamp(
        torch.round(w_grouped / scale.to(torch.float32).unsqueeze(-1)),
        -7.0,
        7.0,
    ).to(torch.int8)
    q_flat = q_signed.reshape(rows, grouped_cols)
    if grouped_cols > cols:
        q_flat[:, cols:] = 0
    if q_flat.size(1) % 2 != 0:
        q_flat = F.pad(q_flat, (0, 1), value=0)

    u_nibbles = (q_flat + 8).to(torch.uint8)
    low = u_nibbles[:, 0::2]
    high = u_nibbles[:, 1::2]
    qweight = (low | (high << 4)).contiguous()
    return qweight, scale.contiguous()


def dequantize_groupwise_int4(
    qweight: torch.Tensor,
    scale: torch.Tensor,
    *,
    cols: int,
    group_size: int = 64,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Unpack and dequantize `2×int4` `qweight: uint8` + `scale: fp16 [rows, n_groups]` to `(rows, cols)`."""
    rows = qweight.size(0)
    n_groups, grouped_cols, _ = _int4_layout(cols, group_size)

    low = qweight & 0x0F
    high = (qweight >> 4) & 0x0F
    nibbles = torch.stack((low, high), dim=-1).reshape(rows, -1)
    if nibbles.size(1) > grouped_cols:
        nibbles = nibbles[:, :grouped_cols]

    signed = nibbles.to(dtype=dtype) - 8.0
    w = (signed.view(rows, n_groups, group_size) * scale.to(dtype=dtype).unsqueeze(-1)).reshape(
        rows, grouped_cols
    )
    if grouped_cols != cols:
        w = w[:, :cols]
    return w


def dynamic_fake_quant_uint8_per_tensor(x: torch.Tensor) -> torch.Tensor:
    """Simulate `DynamicQuantizedLinear` global per-tensor `[min, max]` `UINT8` `[0..255]` activation quantization."""
    if x.numel() == 0:
        return x
    x_fp32 = x.to(torch.float32)
    zero = torch.zeros((), device=x.device, dtype=torch.float32)
    xmin = torch.minimum(x_fp32.amin(), zero)
    xmax = torch.maximum(x_fp32.amax(), zero)
    scale = torch.clamp((xmax - xmin) / 255.0, min=1e-8)
    zp = torch.clamp(torch.round(-xmin / scale), 0.0, 255.0)
    q = torch.clamp(torch.round(x_fp32 / scale + zp), 0.0, 255.0)
    return ((q - zp) * scale).to(dtype=x.dtype)


def dynamic_fake_quant_uint8_per_token(x: torch.Tensor) -> torch.Tensor:
    """Simulate per-token `DynamicQuantizedLinear` `[min, max]` `UINT8` `[0..255]` activation quantization."""
    if x.numel() == 0:
        return x
    x_fp32 = x.to(torch.float32)
    zero = torch.zeros((), device=x.device, dtype=torch.float32)
    xmin = torch.minimum(x_fp32.amin(dim=-1, keepdim=True), zero)
    xmax = torch.maximum(x_fp32.amax(dim=-1, keepdim=True), zero)
    scale = torch.clamp((xmax - xmin) / 255.0, min=1e-8)
    zp = torch.clamp(torch.round(-xmin / scale), 0.0, 255.0)
    q = torch.clamp(torch.round(x_fp32 / scale + zp), 0.0, 255.0)
    return ((q - zp) * scale).to(dtype=x.dtype)


def _active_linear_dtype(x: torch.Tensor) -> torch.dtype:
    dev_type = x.device.type
    if dev_type in ("cuda", "cpu") and torch.is_autocast_enabled(dev_type):
        return torch.get_autocast_dtype(dev_type)
    return x.dtype


# ---------------------------------------------------------------------------
# Compact Weight-Only & Dynamic Fake-Quant Modules
# ---------------------------------------------------------------------------


class _Int8LinearBase(nn.Module):
    """Shared storage layout for `WeightOnlyInt8Linear` and `DynamicFakeQuantInt8Linear`."""

    qweight: torch.Tensor
    scale: torch.Tensor
    bias: torch.Tensor | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer(
            "qweight",
            torch.empty((self.out_features, self.in_features), dtype=torch.int8, device=device),
        )
        self.register_buffer(
            "scale",
            torch.empty((self.out_features, 1), dtype=torch.float16, device=device),
        )
        if bias:
            self.register_buffer(
                "bias",
                torch.empty((self.out_features,), dtype=torch.float32, device=device),
            )
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_quantized(
        cls,
        qweight: torch.Tensor,
        scale: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> _Int8LinearBase:
        if qweight.ndim != 2 or qweight.dtype != torch.int8:
            raise ValueError(
                f"Expected 2D int8 qweight, got shape={tuple(qweight.shape)} dtype={qweight.dtype}."
            )
        out_features, in_features = qweight.shape
        if scale.shape != (out_features, 1) or scale.dtype != torch.float16:
            raise ValueError(
                f"Expected fp16 scale of shape {(out_features, 1)}, got shape={tuple(scale.shape)} dtype={scale.dtype}."
            )
        with torch.device("meta"):
            mod = cls(in_features, out_features, bias=bias is not None)
        mod.qweight = qweight
        mod.scale = scale
        mod.bias = (
            bias.detach().to(device=qweight.device, dtype=torch.float32).clone()
            if bias is not None
            else None
        )
        return mod

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> _Int8LinearBase:
        qweight, scale = quantize_per_row_int8(weight)
        return cls.from_quantized(qweight, scale, bias=bias)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> _Int8LinearBase:
        return cls.from_weight(linear.weight, linear.bias)

    def dequantize(self, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return dequantize_per_row_int8(self.qweight, self.scale, dtype=dtype)

    def to_nn_linear(self, *, dtype: torch.dtype = torch.float32) -> nn.Linear:
        with torch.device("meta"):
            lin = nn.Linear(
                self.in_features,
                self.out_features,
                bias=self.bias is not None,
                dtype=dtype,
            )
        lin.weight = nn.Parameter(self.dequantize(dtype=dtype), requires_grad=False)
        if self.bias is not None:
            lin.bias = nn.Parameter(self.bias.detach().to(dtype=dtype).clone(), requires_grad=False)
        return lin

    def _linear_int8_weight_only(self, x: torch.Tensor) -> torch.Tensor:
        compute_dtype = _active_linear_dtype(x)
        out = F.linear(x.to(compute_dtype), self.qweight.to(compute_dtype))
        out = out * self.scale.to(out.dtype).reshape(-1)
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )


class WeightOnlyInt8Linear(_Int8LinearBase):
    """Per-row symmetric `INT8` weight-only linear layer (`FP16` row scales, full-precision activations)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._linear_int8_weight_only(x)


class DynamicFakeQuantInt8Linear(_Int8LinearBase):
    """CUDA/evaluation `W8A8` linear layer with per-row `INT8` weights + global per-call `UINT8` activations."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fq = dynamic_fake_quant_uint8_per_tensor(x)
        return self._linear_int8_weight_only(x_fq)


class PerTokenDynamicFakeQuantInt8Linear(_Int8LinearBase):
    """CUDA/evaluation `W8A8` linear layer with per-row `INT8` weights + per-token `UINT8` activations."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fq = dynamic_fake_quant_uint8_per_token(x)
        return self._linear_int8_weight_only(x_fq)


class PerTokenDynamicQuantizedLinear(nn.Module):
    """Per-token wrapper around native C++ `DynamicQuantizedLinear` (`AVX-VNNI` / `QNNPACK`).

    Isolates sink-token degree-2 activation spikes (`SwiGLUFFN.w_down` and `relu_sq`
    `StandardFFN.w_out`) so each token computes its own C++ `ChooseQuantizationParams`
    `UINT8` `[0..255]` scale while retaining 100% packed `INT8` C++ kernel execution.
    When `n_tokens <= 1` (e.g. Greedy `bs=1` incremental decoding), delegates directly
    to `self.qlinear(x)` with zero wrapper overhead.
    """

    def __init__(self, qlinear: nn.Module) -> None:
        super().__init__()
        self.qlinear = qlinear
        self.in_features = int(getattr(qlinear, "in_features", 0))
        self.out_features = int(getattr(qlinear, "out_features", 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim <= 1:
            return cast(torch.Tensor, self.qlinear(x))
        last_dim = x.size(-1)
        n_tokens = x.numel() // max(1, last_dim)
        if n_tokens <= 1:
            return cast(torch.Tensor, self.qlinear(x))
        x2d = x.reshape(n_tokens, last_dim)
        rows = [cast(torch.Tensor, self.qlinear(x2d[i : i + 1])) for i in range(n_tokens)]
        out2d = torch.cat(rows, dim=0)
        return out2d.reshape(*x.shape[:-1], out2d.size(-1))

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"


class WeightOnlyInt8Embedding(nn.Module):
    """Per-row symmetric `INT8` token/position embedding (`FP16` `[num_embeddings, 1]` scales)."""

    qweight: torch.Tensor
    scale: torch.Tensor

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        padding_idx: int | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.padding_idx = padding_idx
        self.register_buffer(
            "qweight",
            torch.empty((self.num_embeddings, self.embedding_dim), dtype=torch.int8, device=device),
        )
        self.register_buffer(
            "scale",
            torch.empty((self.num_embeddings, 1), dtype=torch.float16, device=device),
        )

    @classmethod
    def from_quantized(
        cls,
        qweight: torch.Tensor,
        scale: torch.Tensor,
        *,
        padding_idx: int | None = None,
    ) -> WeightOnlyInt8Embedding:
        if qweight.ndim != 2 or qweight.dtype != torch.int8:
            raise ValueError(
                f"Expected 2D int8 qweight, got shape={tuple(qweight.shape)} dtype={qweight.dtype}."
            )
        num_embeddings, embedding_dim = qweight.shape
        if scale.shape != (num_embeddings, 1) or scale.dtype != torch.float16:
            raise ValueError(
                f"Expected fp16 scale of shape {(num_embeddings, 1)}, got shape={tuple(scale.shape)} dtype={scale.dtype}."
            )
        with torch.device("meta"):
            mod = cls(num_embeddings, embedding_dim, padding_idx=padding_idx)
        mod.qweight = qweight
        mod.scale = scale
        return mod

    @classmethod
    def from_embedding(cls, emb: nn.Embedding) -> WeightOnlyInt8Embedding:
        qweight, scale = quantize_per_row_int8(emb.weight)
        if emb.padding_idx is not None:
            qweight[emb.padding_idx].zero_()
        return cls.from_quantized(qweight, scale, padding_idx=emb.padding_idx)

    def dequantize(self, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        w = dequantize_per_row_int8(self.qweight, self.scale, dtype=dtype)
        if self.padding_idx is not None:
            w[self.padding_idx].zero_()
        return w

    def to_nn_embedding(self, *, dtype: torch.dtype = torch.float32) -> nn.Embedding:
        with torch.device("meta"):
            emb = nn.Embedding(
                self.num_embeddings,
                self.embedding_dim,
                padding_idx=self.padding_idx,
                dtype=dtype,
            )
        emb.weight = nn.Parameter(self.dequantize(dtype=dtype), requires_grad=False)
        return emb

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        q_rows = self.qweight[input_ids].to(torch.float32)
        s_rows = self.scale[input_ids].to(torch.float32)
        return q_rows * s_rows

    def extra_repr(self) -> str:
        return (
            f"{self.num_embeddings}, {self.embedding_dim}, padding_idx={self.padding_idx}"
        )


class WeightOnlyInt4Linear(nn.Module):
    """Packed `W4g64` group-wise symmetric `INT4` (`[-7, +7]`) linear layer (`2 × int4` per `uint8`)."""

    qweight: torch.Tensor
    scale: torch.Tensor
    bias: torch.Tensor | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        group_size: int = 64,
        bias: bool = False,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        n_groups, _, packed_cols = _int4_layout(self.in_features, self.group_size)
        self.n_groups = n_groups
        self.packed_cols = packed_cols

        self.register_buffer(
            "qweight",
            torch.empty((self.out_features, packed_cols), dtype=torch.uint8, device=device),
        )
        self.register_buffer(
            "scale",
            torch.empty((self.out_features, n_groups), dtype=torch.float16, device=device),
        )
        if bias:
            self.register_buffer(
                "bias",
                torch.empty((self.out_features,), dtype=torch.float32, device=device),
            )
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_quantized(
        cls,
        qweight: torch.Tensor,
        scale: torch.Tensor,
        *,
        in_features: int,
        group_size: int = 64,
        bias: torch.Tensor | None = None,
    ) -> WeightOnlyInt4Linear:
        n_groups, _, packed_cols = _int4_layout(in_features, group_size)
        out_features = qweight.size(0)
        if qweight.shape != (out_features, packed_cols) or qweight.dtype != torch.uint8:
            raise ValueError(
                f"Expected uint8 qweight of shape {(out_features, packed_cols)}, "
                f"got shape={tuple(qweight.shape)} dtype={qweight.dtype}."
            )
        if scale.shape != (out_features, n_groups) or scale.dtype != torch.float16:
            raise ValueError(
                f"Expected fp16 scale of shape {(out_features, n_groups)}, "
                f"got shape={tuple(scale.shape)} dtype={scale.dtype}."
            )
        with torch.device("meta"):
            mod = cls(
                in_features,
                out_features,
                group_size=group_size,
                bias=bias is not None,
            )
        mod.qweight = qweight
        mod.scale = scale
        mod.bias = (
            bias.detach().to(device=qweight.device, dtype=torch.float32).clone()
            if bias is not None
            else None
        )
        return mod

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        group_size: int = 64,
    ) -> WeightOnlyInt4Linear:
        qweight, scale = quantize_groupwise_int4(weight, group_size=group_size)
        return cls.from_quantized(
            qweight,
            scale,
            in_features=weight.size(1),
            group_size=group_size,
            bias=bias,
        )

    @classmethod
    def from_linear(cls, linear: nn.Linear, *, group_size: int = 64) -> WeightOnlyInt4Linear:
        return cls.from_weight(linear.weight, linear.bias, group_size=group_size)

    def dequantize(self, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return dequantize_groupwise_int4(
            self.qweight,
            self.scale,
            cols=self.in_features,
            group_size=self.group_size,
            dtype=dtype,
        )

    def to_nn_linear(self, *, dtype: torch.dtype = torch.float32) -> nn.Linear:
        with torch.device("meta"):
            lin = nn.Linear(
                self.in_features,
                self.out_features,
                bias=self.bias is not None,
                dtype=dtype,
            )
        lin.weight = nn.Parameter(self.dequantize(dtype=dtype), requires_grad=False)
        if self.bias is not None:
            lin.bias = nn.Parameter(self.bias.detach().to(dtype=dtype).clone(), requires_grad=False)
        return lin

    def _can_use_cpu_int4pack_kernel(self, x: torch.Tensor) -> bool:
        return (
            x.device.type == "cpu"
            and self.qweight.device.type == "cpu"
            and not x.requires_grad
            and self.out_features % 16 == 0
            and self.in_features % self.group_size == 0
            and self.group_size in (32, 64, 128, 256)
            and hasattr(torch.ops.aten, "_convert_weight_to_int4pack_for_cpu")
            and hasattr(torch.ops.aten, "_weight_int4pack_mm_for_cpu")
        )

    def _get_cpu_int4pack_buffers(self) -> tuple[torch.Tensor, torch.Tensor]:
        cache: tuple[int, int, torch.Tensor, torch.Tensor] | None = getattr(
            self, "_cpu_int4pack_cache", None
        )
        q_ptr = self.qweight.data_ptr()
        s_ptr = self.scale.data_ptr()
        if cache is not None and cache[0] == q_ptr and cache[1] == s_ptr:
            return cache[2], cache[3]

        low = (self.qweight & 0x0F).to(torch.int32)
        high = ((self.qweight >> 4) & 0x0F).to(torch.int32)
        u4 = (
            torch.stack((low, high), dim=-1)
            .reshape(self.out_features, -1)[:, : self.in_features]
            .contiguous()
        )
        packed = torch.ops.aten._convert_weight_to_int4pack_for_cpu(u4, 1)
        sz = torch.zeros((self.n_groups, self.out_features, 2), dtype=torch.bfloat16)
        sz[:, :, 0] = self.scale.t().to(torch.bfloat16)
        sz = sz.contiguous()
        self._cpu_int4pack_cache = (q_ptr, s_ptr, packed, sz)
        return packed, sz

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        compute_dtype = _active_linear_dtype(x)
        if self._can_use_cpu_int4pack_kernel(x):
            packed, sz = self._get_cpu_int4pack_buffers()
            orig_shape = x.shape
            x2d = x.reshape(-1, orig_shape[-1]).to(torch.bfloat16).contiguous()
            out2d = torch.ops.aten._weight_int4pack_mm_for_cpu(
                x2d, packed, self.group_size, sz
            ).to(compute_dtype)
            if self.bias is not None:
                out2d = out2d + self.bias.to(compute_dtype)
            return out2d.reshape(*orig_shape[:-1], self.out_features)

        w = self.dequantize(dtype=compute_dtype)
        b = self.bias.to(compute_dtype) if self.bias is not None else None
        return F.linear(x.to(compute_dtype), w, b)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"group_size={self.group_size}, bias={self.bias is not None}"
        )


class WeightOnlyInt4Embedding(nn.Module):
    """Packed `W4g64` group-wise symmetric `INT4` (`[-7, +7]`) embedding (`2 × int4` per `uint8`)."""

    qweight: torch.Tensor
    scale: torch.Tensor

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        group_size: int = 64,
        padding_idx: int | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.group_size = int(group_size)
        self.padding_idx = padding_idx
        n_groups, _, packed_cols = _int4_layout(self.embedding_dim, self.group_size)
        self.n_groups = n_groups
        self.packed_cols = packed_cols

        self.register_buffer(
            "qweight",
            torch.empty((self.num_embeddings, packed_cols), dtype=torch.uint8, device=device),
        )
        self.register_buffer(
            "scale",
            torch.empty((self.num_embeddings, n_groups), dtype=torch.float16, device=device),
        )

    @classmethod
    def from_quantized(
        cls,
        qweight: torch.Tensor,
        scale: torch.Tensor,
        *,
        embedding_dim: int,
        group_size: int = 64,
        padding_idx: int | None = None,
    ) -> WeightOnlyInt4Embedding:
        n_groups, _, packed_cols = _int4_layout(embedding_dim, group_size)
        num_embeddings = qweight.size(0)
        if qweight.shape != (num_embeddings, packed_cols) or qweight.dtype != torch.uint8:
            raise ValueError(
                f"Expected uint8 qweight of shape {(num_embeddings, packed_cols)}, "
                f"got shape={tuple(qweight.shape)} dtype={qweight.dtype}."
            )
        if scale.shape != (num_embeddings, n_groups) or scale.dtype != torch.float16:
            raise ValueError(
                f"Expected fp16 scale of shape {(num_embeddings, n_groups)}, "
                f"got shape={tuple(scale.shape)} dtype={scale.dtype}."
            )
        with torch.device("meta"):
            mod = cls(
                num_embeddings,
                embedding_dim,
                group_size=group_size,
                padding_idx=padding_idx,
            )
        mod.qweight = qweight
        mod.scale = scale
        return mod

    @classmethod
    def from_embedding(
        cls,
        emb: nn.Embedding,
        *,
        group_size: int = 64,
    ) -> WeightOnlyInt4Embedding:
        qweight, scale = quantize_groupwise_int4(emb.weight, group_size=group_size)
        if emb.padding_idx is not None:
            # 0x88 encodes (0 + 8) in both low and high 4-bit nibbles -> exact 0.0 on unpack
            qweight[emb.padding_idx].fill_(0x88)
        return cls.from_quantized(
            qweight,
            scale,
            embedding_dim=emb.embedding_dim,
            group_size=group_size,
            padding_idx=emb.padding_idx,
        )

    def dequantize(self, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        w = dequantize_groupwise_int4(
            self.qweight,
            self.scale,
            cols=self.embedding_dim,
            group_size=self.group_size,
            dtype=dtype,
        )
        if self.padding_idx is not None:
            w[self.padding_idx].zero_()
        return w

    def to_nn_embedding(self, *, dtype: torch.dtype = torch.float32) -> nn.Embedding:
        with torch.device("meta"):
            emb = nn.Embedding(
                self.num_embeddings,
                self.embedding_dim,
                padding_idx=self.padding_idx,
                dtype=dtype,
            )
        emb.weight = nn.Parameter(self.dequantize(dtype=dtype), requires_grad=False)
        return emb

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        flat_ids = input_ids.reshape(-1)
        q_sel = self.qweight[flat_ids]
        s_sel = self.scale[flat_ids]
        rows_fp32 = dequantize_groupwise_int4(
            q_sel,
            s_sel,
            cols=self.embedding_dim,
            group_size=self.group_size,
            dtype=torch.float32,
        )
        return rows_fp32.reshape(*input_ids.shape, self.embedding_dim)

    def extra_repr(self) -> str:
        return (
            f"{self.num_embeddings}, {self.embedding_dim}, "
            f"group_size={self.group_size}, padding_idx={self.padding_idx}"
        )


# ---------------------------------------------------------------------------
# Model-level Conversion Helpers
# ---------------------------------------------------------------------------

_LINEAR_LIKE = (nn.Linear, _Int8LinearBase, WeightOnlyInt4Linear, PerTokenDynamicQuantizedLinear)
_EMBEDDING_LIKE = (nn.Embedding, WeightOnlyInt8Embedding, WeightOnlyInt4Embedding)


def _extract_linear_weight_bias(mod: nn.Module) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Extract dense `(weight, bias)` from dense, weight-only, or `torch.ao` dynamic linear layers."""
    if isinstance(mod, PerTokenDynamicQuantizedLinear):
        return _extract_linear_weight_bias(mod.qlinear)
    if isinstance(mod, nn.Linear):
        return mod.weight.detach(), (mod.bias.detach() if mod.bias is not None else None)
    if isinstance(mod, (_Int8LinearBase, WeightOnlyInt4Linear)):
        return mod.dequantize(dtype=torch.float32), mod.bias
    if hasattr(mod, "_weight_bias") and callable(mod._weight_bias):
        qw, b = mod._weight_bias()
        return qw.dequantize(), (b.detach() if isinstance(b, torch.Tensor) else None)
    raise TypeError(f"Cannot extract linear weight from {type(mod).__name__}.")


def _extract_embedding_weight_pad(mod: nn.Module) -> tuple[torch.Tensor, int | None]:
    """Extract dense `(weight, padding_idx)` from dense, weight-only, or `torch.ao` quantized embeddings."""
    if isinstance(mod, nn.Embedding):
        return mod.weight.detach(), mod.padding_idx
    if isinstance(mod, (WeightOnlyInt8Embedding, WeightOnlyInt4Embedding)):
        return mod.dequantize(dtype=torch.float32), mod.padding_idx
    if hasattr(mod, "_weight") and callable(mod._weight):
        pad_idx = getattr(mod, "padding_idx", None)
        return mod._weight().dequantize(), pad_idx
    raise TypeError(f"Cannot extract embedding weight from {type(mod).__name__}.")


def _is_linear_like(mod: nn.Module) -> bool:
    return isinstance(mod, _LINEAR_LIKE) or (
        hasattr(mod, "_weight_bias") and callable(getattr(mod, "_weight_bias", None))
    )


def _is_embedding_like(mod: nn.Module) -> bool:
    return isinstance(mod, _EMBEDDING_LIKE) or (
        hasattr(mod, "_weight")
        and callable(getattr(mod, "_weight", None))
        and hasattr(mod, "num_embeddings")
    )


def _collect_degree2_ffn_down_proj_ids(model: Seq2SeqTransformer) -> set[int]:
    """Identify degree-2 FFN down-projections (`SwiGLUFFN.w_down` and `relu_sq` `StandardFFN.w_out`)."""
    target_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, SwiGLUFFN):
            target_ids.add(id(mod.w_down))
        elif isinstance(mod, StandardFFN) and mod.activation == "relu_sq":
            target_ids.add(id(mod.w_out))
    return target_ids


def _restore_dense_modules_for_ao(model: Seq2SeqTransformer) -> None:
    """Convert any custom quantized modules back to `nn.Linear`/`nn.Embedding` before `quantize_dynamic`."""
    # Restore shared / untied token embeddings first so tying stays consistent
    if model.cfg.tie_embeddings and model.shared_embedding is not None:
        if not isinstance(model.shared_embedding, nn.Embedding):
            w_emb, pad_idx = _extract_embedding_weight_pad(model.shared_embedding)
            with torch.device("meta"):
                dense_emb = nn.Embedding(
                    w_emb.size(0), w_emb.size(1), padding_idx=pad_idx, dtype=torch.float32
                )
            dense_emb.weight = nn.Parameter(w_emb, requires_grad=False)
            model.shared_embedding = dense_emb
        model.encoder_embedding = model.shared_embedding
        model.decoder_embedding = model.shared_embedding

    def _walk(parent: nn.Module) -> None:
        for child_name, child in list(parent._modules.items()):
            if child is None:
                continue
            if not isinstance(child, nn.Linear) and _is_linear_like(child):
                w, b = _extract_linear_weight_bias(child)
                with torch.device("meta"):
                    lin = nn.Linear(w.size(1), w.size(0), bias=b is not None, dtype=torch.float32)
                lin.weight = nn.Parameter(w, requires_grad=False)
                if b is not None:
                    lin.bias = nn.Parameter(
                        b.to(dtype=torch.float32).clone(), requires_grad=False
                    )
                parent._modules[child_name] = lin
            elif not isinstance(child, nn.Embedding) and _is_embedding_like(child):
                w, pad_idx = _extract_embedding_weight_pad(child)
                with torch.device("meta"):
                    emb = nn.Embedding(
                        w.size(0), w.size(1), padding_idx=pad_idx, dtype=torch.float32
                    )
                emb.weight = nn.Parameter(w, requires_grad=False)
                parent._modules[child_name] = emb
            else:
                _walk(child)

    _walk(model)
    if model.cfg.tie_embeddings and model.shared_embedding is not None:
        model.encoder_embedding = model.shared_embedding
        model.decoder_embedding = model.shared_embedding
        if isinstance(model.lm_head, nn.Linear) and isinstance(model.shared_embedding, nn.Embedding):
            model.lm_head.weight = model.shared_embedding.weight


def _apply_cpu_ao_dynamic_int8(
    model: Seq2SeqTransformer,
    *,
    protect_degree2_ffn_down: bool,
) -> Seq2SeqTransformer:
    """Quantize `model` on CPU using PyTorch C++ `DynamicQuantizedLinear` (`qint8`) + `QuantizedEmbedding` (`quint8`)."""
    select_cpu_quantized_engine()
    model.to("cpu")
    model.eval()

    _restore_dense_modules_for_ao(model)

    # Avoid converting aliased encoder_embedding / decoder_embedding into 3 separate QuantizedEmbeddings
    had_tied = model.cfg.tie_embeddings and model.shared_embedding is not None
    if had_tied:
        model._modules["encoder_embedding"] = None
        model._modules["decoder_embedding"] = None

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            warnings.filterwarnings(
                "ignore",
                message=r".*torch\.quantize_per_.*",
                category=UserWarning,
            )
            from torch.ao.quantization import (
                default_dynamic_qconfig,
                float_qparams_weight_only_qconfig,
                quantize_dynamic,
            )

            quantize_dynamic(
                model,
                {
                    nn.Linear: default_dynamic_qconfig,
                    nn.Embedding: float_qparams_weight_only_qconfig,
                },
                inplace=True,
            )
    finally:
        if had_tied and model.shared_embedding is not None:
            model.encoder_embedding = model.shared_embedding
            model.decoder_embedding = model.shared_embedding

    if protect_degree2_ffn_down:
        for mod in model.modules():
            if isinstance(mod, SwiGLUFFN) and not isinstance(
                mod.w_down, PerTokenDynamicQuantizedLinear
            ):
                mod.w_down = cast(nn.Linear, PerTokenDynamicQuantizedLinear(mod.w_down))
            elif (
                isinstance(mod, StandardFFN)
                and mod.activation == "relu_sq"
                and not isinstance(mod.w_out, PerTokenDynamicQuantizedLinear)
            ):
                mod.w_out = cast(nn.Linear, PerTokenDynamicQuantizedLinear(mod.w_out))

    model.eval()
    return model


def _apply_custom_int8(
    model: Seq2SeqTransformer,
    *,
    dynamic_act_fake_quant: bool,
    protect_degree2_ffn_down: bool,
) -> Seq2SeqTransformer:
    """Convert `model` to `WeightOnlyInt8*` or `DynamicFakeQuantInt8Linear` with tied buffer sharing."""
    per_token_down_ids: set[int] = (
        _collect_degree2_ffn_down_proj_ids(model)
        if (dynamic_act_fake_quant and protect_degree2_ffn_down)
        else set()
    )

    default_linear_cls: type[_Int8LinearBase] = (
        DynamicFakeQuantInt8Linear if dynamic_act_fake_quant else WeightOnlyInt8Linear
    )

    # 1. Handle tied shared_embedding <-> encoder_embedding <-> decoder_embedding <-> lm_head first
    handled_ids: set[int] = set()
    if model.cfg.tie_embeddings and model.shared_embedding is not None:
        if isinstance(model.shared_embedding, WeightOnlyInt8Embedding):
            q_emb = model.shared_embedding
        else:
            w_emb, pad_idx = _extract_embedding_weight_pad(model.shared_embedding)
            qweight, scale = quantize_per_row_int8(w_emb)
            if pad_idx is not None:
                qweight[pad_idx].zero_()
            q_emb = WeightOnlyInt8Embedding.from_quantized(qweight, scale, padding_idx=pad_idx)

        old_lm = model.lm_head
        _, lm_bias = _extract_linear_weight_bias(old_lm)
        q_lm = default_linear_cls.from_quantized(q_emb.qweight, q_emb.scale, bias=lm_bias)

        model.shared_embedding = cast(nn.Embedding, q_emb)
        model.encoder_embedding = cast(nn.Embedding, q_emb)
        model.decoder_embedding = cast(nn.Embedding, q_emb)
        model.lm_head = cast(nn.Linear, q_lm)
        handled_ids.update({id(q_emb), id(q_lm)})

    # 2. Recursively convert all remaining linear & embedding submodules
    def _walk(parent: nn.Module) -> None:
        for child_name, child in list(parent._modules.items()):
            if child is None or id(child) in handled_ids:
                continue
            if _is_linear_like(child):
                target_cls: type[_Int8LinearBase] = (
                    PerTokenDynamicFakeQuantInt8Linear
                    if id(child) in per_token_down_ids
                    else default_linear_cls
                )
                if type(child) is target_cls:
                    continue
                if isinstance(child, _Int8LinearBase):
                    q_lin = target_cls.from_quantized(child.qweight, child.scale, bias=child.bias)
                else:
                    w, b = _extract_linear_weight_bias(child)
                    q_lin = target_cls.from_weight(w, b)
                parent._modules[child_name] = q_lin
            elif _is_embedding_like(child):
                if isinstance(child, WeightOnlyInt8Embedding):
                    continue
                w, pad_idx = _extract_embedding_weight_pad(child)
                qw, sc = quantize_per_row_int8(w)
                if pad_idx is not None:
                    qw[pad_idx].zero_()
                parent._modules[child_name] = WeightOnlyInt8Embedding.from_quantized(
                    qw, sc, padding_idx=pad_idx
                )
            else:
                _walk(child)

    _walk(model)
    model.eval()
    return model


def _apply_custom_int4(
    model: Seq2SeqTransformer,
    *,
    group_size: int = 64,
) -> Seq2SeqTransformer:
    """Convert `model` to `WeightOnlyInt4*` (`W4g64` packed `2×int4`) with tied buffer sharing."""
    handled_ids: set[int] = set()
    if model.cfg.tie_embeddings and model.shared_embedding is not None:
        if (
            isinstance(model.shared_embedding, WeightOnlyInt4Embedding)
            and model.shared_embedding.group_size == group_size
        ):
            q_emb = model.shared_embedding
        else:
            w_emb, pad_idx = _extract_embedding_weight_pad(model.shared_embedding)
            qweight, scale = quantize_groupwise_int4(w_emb, group_size=group_size)
            if pad_idx is not None:
                qweight[pad_idx].fill_(0x88)
            q_emb = WeightOnlyInt4Embedding.from_quantized(
                qweight,
                scale,
                embedding_dim=w_emb.size(1),
                group_size=group_size,
                padding_idx=pad_idx,
            )

        _, lm_bias = _extract_linear_weight_bias(model.lm_head)
        q_lm = WeightOnlyInt4Linear.from_quantized(
            q_emb.qweight,
            q_emb.scale,
            in_features=q_emb.embedding_dim,
            group_size=group_size,
            bias=lm_bias,
        )

        model.shared_embedding = cast(nn.Embedding, q_emb)
        model.encoder_embedding = cast(nn.Embedding, q_emb)
        model.decoder_embedding = cast(nn.Embedding, q_emb)
        model.lm_head = cast(nn.Linear, q_lm)
        handled_ids.update({id(q_emb), id(q_lm)})

    def _walk(parent: nn.Module) -> None:
        for child_name, child in list(parent._modules.items()):
            if child is None or id(child) in handled_ids:
                continue
            if _is_linear_like(child):
                if isinstance(child, WeightOnlyInt4Linear) and child.group_size == group_size:
                    continue
                w, b = _extract_linear_weight_bias(child)
                parent._modules[child_name] = WeightOnlyInt4Linear.from_weight(
                    w, b, group_size=group_size
                )
            elif _is_embedding_like(child):
                if isinstance(child, WeightOnlyInt4Embedding) and child.group_size == group_size:
                    continue
                w, pad_idx = _extract_embedding_weight_pad(child)
                qw, sc = quantize_groupwise_int4(w, group_size=group_size)
                if pad_idx is not None:
                    qw[pad_idx].fill_(0x88)
                parent._modules[child_name] = WeightOnlyInt4Embedding.from_quantized(
                    qw,
                    sc,
                    embedding_dim=w.size(1),
                    group_size=group_size,
                    padding_idx=pad_idx,
                )
            else:
                _walk(child)

    _walk(model)
    model.eval()
    return model


def _clone_model_safely(model: Seq2SeqTransformer) -> Seq2SeqTransformer:
    """Clone `model` without mutating the caller's instance (even if it already holds quantized layers)."""
    try:
        return copy.deepcopy(model)
    except Exception:
        rebuilt = Seq2SeqTransformer(model.cfg, pad_id=model.pad_id, _skip_init=True)
        rebuilt.eval()

        # Copy norms and any other standard parameters/buffers first
        src_sd = model.state_dict()
        for name, param in rebuilt.named_parameters():
            if name in src_sd and isinstance(src_sd[name], torch.Tensor):
                param.data.copy_(src_sd[name].to(dtype=param.dtype))

        # Populate dense weights from quantized modules
        def _copy_modules(dst_parent: nn.Module, src_parent: nn.Module) -> None:
            for k, dst_child in list(dst_parent._modules.items()):
                src_child = src_parent._modules.get(k)
                if dst_child is None or src_child is None:
                    continue
                if isinstance(dst_child, nn.Linear) and _is_linear_like(src_child):
                    w, b = _extract_linear_weight_bias(src_child)
                    dst_child.weight.data.copy_(w)
                    if dst_child.bias is not None and b is not None:
                        dst_child.bias.data.copy_(b)
                elif isinstance(dst_child, nn.Embedding) and _is_embedding_like(src_child):
                    w, _ = _extract_embedding_weight_pad(src_child)
                    dst_child.weight.data.copy_(w)
                else:
                    _copy_modules(dst_child, src_child)

        _copy_modules(rebuilt, model)
        if rebuilt.cfg.tie_embeddings and rebuilt.shared_embedding is not None:
            rebuilt.encoder_embedding = rebuilt.shared_embedding
            rebuilt.decoder_embedding = rebuilt.shared_embedding
            rebuilt.lm_head.weight = rebuilt.shared_embedding.weight
        return rebuilt


def quantize_seq2seq_model(
    model: Seq2SeqTransformer,
    mode: QuantizeMode,
    *,
    device: torch.device | str = "cpu",
    group_size: int = 64,
    backend: Literal["auto", "ao", "fake"] = "auto",
    inplace: bool = False,
) -> Seq2SeqTransformer:
    """Quantize a `Seq2SeqTransformer` (standard FP32/BF16 or already-loaded edge model) into `mode`."""
    parsed_mode = parse_quantize_mode(mode)
    resolved_dev = resolve_device(device) if isinstance(device, str) else device
    raw_model = cast(Seq2SeqTransformer, getattr(model, "_orig_mod", model))
    if not isinstance(raw_model, Seq2SeqTransformer):
        raise TypeError(f"Expected Seq2SeqTransformer, got {type(raw_model).__name__}.")

    if parsed_mode == "none":
        raw_model.to(resolved_dev)
        raw_model.eval()
        return raw_model

    work = raw_model if inplace else _clone_model_safely(raw_model)
    work.eval()

    if parsed_mode in ("int8", "int8-raw"):
        protect = parsed_mode == "int8"
        use_ao = backend == "ao" or (backend == "auto" and resolved_dev.type == "cpu")
        if use_ao:
            if resolved_dev.type != "cpu":
                raise ValueError("torch.ao dynamic quantized C++ kernels only execute on CPU.")
            return _apply_cpu_ao_dynamic_int8(work, protect_degree2_ffn_down=protect)
        work = _apply_custom_int8(
            work,
            dynamic_act_fake_quant=True,
            protect_degree2_ffn_down=protect,
        )
        work.to(resolved_dev)
        work.eval()
        return work

    if parsed_mode == "int8-weight-only":
        work = _apply_custom_int8(
            work,
            dynamic_act_fake_quant=False,
            protect_degree2_ffn_down=False,
        )
        work.to(resolved_dev)
        work.eval()
        return work

    if parsed_mode == "int4":
        work = _apply_custom_int4(work, group_size=group_size)
        work.to(resolved_dev)
        work.eval()
        return work

    raise ValueError(f"Unhandled quantize mode: {parsed_mode!r}")


# ---------------------------------------------------------------------------
# Compact Edge Checkpoint Reconstruction & Export (`polyglot_edge_v1`)
# ---------------------------------------------------------------------------


def _replace_skeleton_with_edge_modules(
    model: Seq2SeqTransformer,
    *,
    bits: int,
    group_size: int,
    device: torch.device | str = "meta",
) -> None:
    """Replace `nn.Linear`/`nn.Embedding` on a `meta` skeleton with `WeightOnlyInt{8,4}*` shells."""
    if bits not in (8, 4):
        raise ValueError(f"Unsupported edge checkpoint bits={bits!r}; expected 8 or 4.")

    handled_ids: set[int] = set()
    if model.cfg.tie_embeddings and model.shared_embedding is not None:
        base_emb = model.shared_embedding
        base_lm = model.lm_head
        if bits == 8:
            q_emb: nn.Module = WeightOnlyInt8Embedding(
                base_emb.num_embeddings,
                base_emb.embedding_dim,
                padding_idx=base_emb.padding_idx,
                device=device,
            )
            q_lm: nn.Module = WeightOnlyInt8Linear(
                base_lm.in_features,
                base_lm.out_features,
                bias=base_lm.bias is not None,
                device=device,
            )
        else:
            q_emb = WeightOnlyInt4Embedding(
                base_emb.num_embeddings,
                base_emb.embedding_dim,
                group_size=group_size,
                padding_idx=base_emb.padding_idx,
                device=device,
            )
            q_lm = WeightOnlyInt4Linear(
                base_lm.in_features,
                base_lm.out_features,
                group_size=group_size,
                bias=base_lm.bias is not None,
                device=device,
            )
        q_lm.qweight = q_emb.qweight  # type: ignore[assignment]
        q_lm.scale = q_emb.scale  # type: ignore[assignment]
        model.shared_embedding = cast(nn.Embedding, q_emb)
        model.encoder_embedding = cast(nn.Embedding, q_emb)
        model.decoder_embedding = cast(nn.Embedding, q_emb)
        model.lm_head = cast(nn.Linear, q_lm)
        handled_ids.update({id(q_emb), id(q_lm)})

    def _walk(parent: nn.Module) -> None:
        for child_name, child in list(parent._modules.items()):
            if child is None or id(child) in handled_ids:
                continue
            if isinstance(child, nn.Linear):
                if bits == 8:
                    parent._modules[child_name] = WeightOnlyInt8Linear(
                        child.in_features,
                        child.out_features,
                        bias=child.bias is not None,
                        device=device,
                    )
                else:
                    parent._modules[child_name] = WeightOnlyInt4Linear(
                        child.in_features,
                        child.out_features,
                        group_size=group_size,
                        bias=child.bias is not None,
                        device=device,
                    )
            elif isinstance(child, nn.Embedding):
                if bits == 8:
                    parent._modules[child_name] = WeightOnlyInt8Embedding(
                        child.num_embeddings,
                        child.embedding_dim,
                        padding_idx=child.padding_idx,
                        device=device,
                    )
                else:
                    parent._modules[child_name] = WeightOnlyInt4Embedding(
                        child.num_embeddings,
                        child.embedding_dim,
                        group_size=group_size,
                        padding_idx=child.padding_idx,
                        device=device,
                    )
            else:
                _walk(child)

    _walk(model)


def reconstruct_edge_seq2seq_model(
    cfg: PolyglotConfig,
    *,
    pad_id: int,
    state_dict: dict[str, torch.Tensor],
    bits: int,
    group_size: int = 64,
) -> Seq2SeqTransformer:
    """Reconstruct a `Seq2SeqTransformer` from a `polyglot_edge_v1` state dict with zero FP32 memory spike."""
    if bits not in (8, 4):
        raise ValueError(f"Unsupported polyglot_edge_v1 bits={bits!r}; expected 8 or 4.")

    with torch.device("meta"):
        model = Seq2SeqTransformer(cfg.model, pad_id=pad_id, _skip_init=True)
        _replace_skeleton_with_edge_modules(
            model, bits=bits, group_size=group_size, device="meta"
        )

    expanded_sd = dict(state_dict)
    if cfg.model.tie_embeddings:
        shared_qw = expanded_sd.get("shared_embedding.qweight")
        shared_sc = expanded_sd.get("shared_embedding.scale")
        if shared_qw is None or shared_sc is None:
            raise KeyError(
                "Tied polyglot_edge_v1 checkpoint missing 'shared_embedding.qweight' or 'shared_embedding.scale'."
            )
        for prefix in ("encoder_embedding", "decoder_embedding", "lm_head"):
            expanded_sd.setdefault(f"{prefix}.qweight", shared_qw)
            expanded_sd.setdefault(f"{prefix}.scale", shared_sc)

    model.load_state_dict(expanded_sd, strict=True, assign=True)

    # Rebuild non-persistent positional buffers on CPU since `assign=True` skips non-persistent meta buffers
    if model.rope is not None:
        model.rope = RotaryEmbedding(
            cfg.model.head_dim, cfg.model.max_seq_len, cfg.model.rope_theta
        )
    if cfg.model.pos_encoding == "sinusoidal":
        model.encoder_pos = build_input_positional_encoding(cfg.model)
        model.decoder_pos = build_input_positional_encoding(cfg.model)

    # Guarantee exact 1x buffer identity across shared_embedding, encoder/decoder aliases, and lm_head
    if cfg.model.tie_embeddings and model.shared_embedding is not None:
        model.encoder_embedding = model.shared_embedding
        model.decoder_embedding = model.shared_embedding
        model.lm_head.qweight = model.shared_embedding.qweight  # type: ignore[attr-defined]
        model.lm_head.scale = model.shared_embedding.scale  # type: ignore[attr-defined]

    model.eval()
    return model


def _count_unique_fp32_weight_bytes(cfg: PolyglotConfig, *, pad_id: int) -> int:
    """Compute exact unique FP32 parameter byte footprint (`4 * unique_numel`) on `meta` in <0.1 ms."""
    with torch.device("meta"):
        skeleton = Seq2SeqTransformer(cfg.model, pad_id=pad_id, _skip_init=True)
    return int(skeleton.count_parameters(trainable_only=False)) * 4


def _resolve_export_inputs(
    checkpoint_or_parts: Any,
) -> tuple[Seq2SeqTransformer, PolyglotTokenizer, PolyglotConfig, dict[str, Any], int | None, bool]:
    """Unpack `checkpoint_or_parts` into `(model, tokenizer, cfg, meta, raw_ckpt_bytes, owns_model)`."""
    from polyglot.checkpoint import clean_state_dict, get_git_provenance, load_checkpoint, unwrap_model

    if isinstance(checkpoint_or_parts, (str, Path)):
        src_path = Path(checkpoint_or_parts)
        raw_bytes = int(src_path.stat().st_size)
        model, tokenizer, cfg, meta = load_checkpoint(
            src_path, device="cpu", include_optimizer=False
        )
        return model, tokenizer, cfg, meta, raw_bytes, True

    if isinstance(checkpoint_or_parts, tuple):
        if len(checkpoint_or_parts) == 3:
            raw_m, tokenizer, cfg = checkpoint_or_parts
            meta: dict[str, Any] = {}
        elif len(checkpoint_or_parts) == 4:
            raw_m, tokenizer, cfg, meta = checkpoint_or_parts
            meta = dict(meta or {})
        else:
            raise ValueError(
                f"Expected 3-tuple (model, tokenizer, cfg) or 4-tuple (..., meta), got len={len(checkpoint_or_parts)}."
            )
        return unwrap_model(raw_m), tokenizer, cfg, meta, None, False

    if isinstance(checkpoint_or_parts, dict):
        if "model" in checkpoint_or_parts and "tokenizer" in checkpoint_or_parts:
            raw_m = unwrap_model(checkpoint_or_parts["model"])
            tokenizer = checkpoint_or_parts["tokenizer"]
            raw_cfg = checkpoint_or_parts.get("cfg", checkpoint_or_parts.get("config"))
            cfg = (
                raw_cfg
                if isinstance(raw_cfg, PolyglotConfig)
                else PolyglotConfig.from_dict(raw_cfg)
            )
            meta = dict(checkpoint_or_parts.get("metadata", {}))
            return raw_m, tokenizer, cfg, meta, None, False

        if "model_state_dict" in checkpoint_or_parts and "config" in checkpoint_or_parts:
            cfg = PolyglotConfig.from_dict(checkpoint_or_parts["config"])
            tokenizer = PolyglotTokenizer.from_json_str(checkpoint_or_parts["tokenizer_json"])
            sd = clean_state_dict(checkpoint_or_parts["model_state_dict"])
            if checkpoint_or_parts.get("quantized_format") == QUANTIZED_FORMAT_V1:
                model = reconstruct_edge_seq2seq_model(
                    cfg,
                    pad_id=tokenizer.pad_id,
                    state_dict=sd,
                    bits=int(checkpoint_or_parts["bits"]),
                    group_size=int(checkpoint_or_parts.get("group_size", 64)),
                )
            else:
                model = Seq2SeqTransformer(cfg.model, pad_id=tokenizer.pad_id, _skip_init=True)
                model.load_state_dict(sd, strict=True)
                model.eval()
            prov = get_git_provenance()
            meta = {
                "step": int(checkpoint_or_parts.get("step", 0)),
                "epoch": int(checkpoint_or_parts.get("epoch", 0)),
                "best_val_loss": float(checkpoint_or_parts.get("best_val_loss", float("inf"))),
                "metrics": checkpoint_or_parts.get("metrics", {}),
                "git_sha": checkpoint_or_parts.get("git_sha", prov["git_sha"]),
                "git_dirty": checkpoint_or_parts.get("git_dirty", prov["git_dirty"]),
            }
            return model, tokenizer, cfg, meta, None, True

    raise TypeError(
        "checkpoint_or_parts must be a checkpoint Path/str, a (model, tokenizer, cfg[, meta]) tuple, "
        "or a checkpoint/parts dict."
    )


def export_quantized_checkpoint(
    checkpoint_or_parts: Any,
    output_path: str | Path,
    *,
    bits: Literal[8, 4] = 8,
    group_size: int = 64,
) -> dict[str, Any]:
    """Export a stripped, deduplicated standalone `polyglot_edge_v1` (`INT8` or `INT4`) `.pt` checkpoint."""
    from polyglot.checkpoint import get_git_provenance

    if bits not in (8, 4):
        raise ValueError(f"bits must be 8 or 4, got {bits!r}.")
    if group_size < 2:
        raise ValueError(f"group_size must be >= 2, got {group_size!r}.")

    model, tokenizer, cfg, meta, raw_ckpt_bytes, owns_model = _resolve_export_inputs(
        checkpoint_or_parts
    )
    fp32_weights_bytes = _count_unique_fp32_weight_bytes(cfg, pad_id=tokenizer.pad_id)
    if raw_ckpt_bytes is None:
        raw_ckpt_bytes = fp32_weights_bytes

    q_mode: QuantizeMode = "int8-weight-only" if bits == 8 else "int4"
    q_model = quantize_seq2seq_model(
        model,
        q_mode,
        device="cpu",
        group_size=group_size,
        inplace=owns_model,
    )

    # Extract CPU state dict and deduplicate tied embedding / lm_head buffers when tie_embeddings=True
    dedup_drop_keys = (
        {
            "encoder_embedding.qweight",
            "encoder_embedding.scale",
            "decoder_embedding.qweight",
            "decoder_embedding.scale",
            "lm_head.qweight",
            "lm_head.scale",
            "lm_head.weight",
        }
        if cfg.model.tie_embeddings
        else set()
    )
    compact_sd: dict[str, torch.Tensor] = {}
    for key, tensor in q_model.state_dict().items():
        if key in dedup_drop_keys:
            continue
        t_cpu = tensor.detach().cpu().contiguous()
        # Ensure 1D norms & biases remain compact FP32
        if t_cpu.is_floating_point() and not key.endswith(".scale"):
            t_cpu = t_cpu.to(torch.float32)
        compact_sd[key] = t_cpu

    now_ts = round(time.time(), 3)
    iso_utc = dt.datetime.fromtimestamp(now_ts, tz=dt.timezone.utc).isoformat()
    prov = get_git_provenance()
    payload: dict[str, Any] = {
        "quantized_format": QUANTIZED_FORMAT_V1,
        "bits": int(bits),
        "group_size": int(group_size),
        "config": cfg.to_dict(),
        "tokenizer_json": tokenizer.to_json_str(),
        "model_state_dict": compact_sd,
        "step": int(meta.get("step", 0)),
        "epoch": int(meta.get("epoch", 0)),
        "best_val_loss": float(meta.get("best_val_loss", float("inf"))),
        "metrics": dict(meta.get("metrics", {}) or {}),
        "wall_time": now_ts,
        "timestamp_utc": iso_utc,
        "git_sha": meta.get("git_sha") or prov["git_sha"],
        "git_dirty": bool(meta.get("git_dirty", prov["git_dirty"])),
    }

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp.pt")
    try:
        torch.save(payload, tmp)
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    exported_bytes = int(target.stat().st_size)
    raw_checkpoint_mib = raw_ckpt_bytes / _MIB
    fp32_weights_mib = fp32_weights_bytes / _MIB
    exported_mib = exported_bytes / _MIB
    compression_vs_fp32 = fp32_weights_bytes / max(1, exported_bytes)
    compression_vs_ckpt = raw_ckpt_bytes / max(1, exported_bytes)

    return {
        "output_path": str(target),
        "quantized_format": QUANTIZED_FORMAT_V1,
        "bits": int(bits),
        "group_size": int(group_size),
        "raw_checkpoint_bytes": raw_ckpt_bytes,
        "fp32_weights_bytes": fp32_weights_bytes,
        "exported_bytes": exported_bytes,
        "raw_checkpoint_mib": raw_checkpoint_mib,
        "fp32_weights_mib": fp32_weights_mib,
        "exported_mib": exported_mib,
        "compression_vs_fp32": compression_vs_fp32,
        "compression_vs_ckpt": compression_vs_ckpt,
        "size_ratio_vs_fp32": exported_bytes / max(1, fp32_weights_bytes),
    }
