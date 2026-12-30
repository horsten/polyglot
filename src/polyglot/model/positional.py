"""Modular positional encodings: Rotary (RoPE), Sinusoidal, and Learned.

Why RoPE behaves differently in Encoder-Decoder NMT:
    In self-attention (both encoder bidirectional self-attention and decoder causal
    self-attention), queries and keys come from the *same* sequence, so rotating Q by
    `m * theta` and K by `n * theta` makes their inner product depend strictly on their
    relative token offset `(n - m)`.

    In cross-attention, however, queries come from the target language while keys come
    from the source language. Because translation reorders words across languages (e.g.
    Danish V2 word order vs. English SVO), source index `n` and target index `m` live in
    different coordinate spaces. By default (`rope_in_cross_attention=False`), Polyglot
    applies RoPE inside self-attention blocks—injecting rich relative-position structure
    into encoder and decoder hidden states—while keeping cross-attention position-offset
    free. Setting `rope_in_cross_attention=True` or switching `pos_encoding` to
    `sinusoidal` or `learned` lets you experiment with alternatives.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from polyglot.config import ModelConfig


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Split the last dimension in half and rotate `[-x2, x1]` in real arithmetic.

    Using real half-rotations instead of complex tensors (`torch.view_as_complex`)
    preserves full `bfloat16` and `torch.compile` compatibility on CUDA.
    """
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply precomputed rotary cosine/sine tables to tensor `x`.

    Args:
        x: Query or key tensor of shape `(batch, n_heads, seq_len, head_dim)`.
        cos: Cosine table broadcastable to `(1, 1, seq_len, head_dim)`.
        sin: Sine table broadcastable to `(1, 1, seq_len, head_dim)`.
    """
    cos_cast = cos if cos.dtype == x.dtype else cos.to(dtype=x.dtype)
    sin_cast = sin if sin.dtype == x.dtype else sin.to(dtype=x.dtype)
    return (x * cos_cast) + (rotate_half(x) * sin_cast)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (Su et al., 2021 - RoFormer)."""

    cos_cached: torch.Tensor
    sin_cached: torch.Tensor
    inv_freq: torch.Tensor

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 256,
        theta: float = 10_000.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires an even head_dim, got {head_dim}.")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        self._cache_dtype: torch.dtype = torch.float32

        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def set_cache_dtype(self, dtype: torch.dtype) -> None:
        """Store precomputed `(cos_cached, sin_cached)` in `dtype` while keeping `inv_freq` in FP32."""
        if self._cache_dtype != dtype or self.cos_cached.dtype != dtype:
            self._cache_dtype = dtype
            self._build_cache(self.max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        # Ensure dynamically grown buffers are never marked as inference-mode tensors
        # when evaluation decoding exceeds training `max_seq_len` mid-run.
        with torch.inference_mode(False):
            inv_freq = self.inv_freq.float().clone()
            positions = torch.arange(seq_len, device=inv_freq.device, dtype=torch.float32)
            freqs = torch.outer(positions, inv_freq)  # (seq_len, head_dim // 2)
            emb = torch.cat((freqs, freqs), dim=-1)  # (seq_len, head_dim)
            cos_tbl = emb.cos()[None, None, :, :].to(dtype=self._cache_dtype)
            sin_tbl = emb.sin()[None, None, :, :].to(dtype=self._cache_dtype)
            self.register_buffer("cos_cached", cos_tbl, persistent=False)
            self.register_buffer("sin_cached", sin_tbl, persistent=False)
        self.max_seq_len = seq_len

    def forward(
        self,
        seq_len: int,
        offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(cos, sin)` slices of shape `(1, 1, seq_len, head_dim)` for `[offset, offset + seq_len)`."""
        needed = offset + seq_len
        if needed > self.max_seq_len:
            # Grow non-persistent table dynamically if inference exceeds training max_seq_len
            self._build_cache(max(needed, self.max_seq_len * 2))
        cos = self.cos_cached[:, :, offset : offset + seq_len, :]
        sin = self.sin_cached[:, :, offset : offset + seq_len, :]
        return cos, sin

    def ensure_capacity(self, needed: int) -> None:
        """Ensure precomputed `(cos, sin)` tables cover at least `needed` positions."""
        if needed > self.max_seq_len:
            self._build_cache(max(needed, self.max_seq_len * 2))

    def forward_positions(
        self,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(cos, sin)` of shape `(batch, 1, q_len, head_dim)` for explicit `[batch, q_len]` positions."""
        flat_pos = position_ids.reshape(-1)
        cos = (
            self.cos_cached[0, 0]
            .index_select(0, flat_pos)
            .view(*position_ids.shape, self.head_dim)
            .unsqueeze(1)
        )
        sin = (
            self.sin_cached[0, 0]
            .index_select(0, flat_pos)
            .view(*position_ids.shape, self.head_dim)
            .unsqueeze(1)
        )
        return cos, sin


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed additive sinusoidal positional embeddings (Vaswani et al., 2017)."""

    pe: torch.Tensor

    def __init__(self, d_model: int, max_seq_len: int = 512) -> None:
        super().__init__()
        self.d_model = d_model
        pe = self._make_table(max_seq_len, d_model, device=torch.device("cpu"))
        self.register_buffer("pe", pe, persistent=False)

    @staticmethod
    def _make_table(seq_len: int, d_model: int, device: torch.device) -> torch.Tensor:
        with torch.inference_mode(False):
            position = torch.arange(seq_len, dtype=torch.float32, device=device).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, d_model, 2, dtype=torch.float32, device=device)
                * (-math.log(10_000.0) / d_model)
            )
            pe = torch.zeros(seq_len, d_model, dtype=torch.float32, device=device)
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
            return pe.unsqueeze(0)  # (1, seq_len, d_model)

    def forward(
        self,
        x: torch.Tensor,
        offset: int = 0,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if position_ids is not None:
            pe_tbl = self.pe[0].to(device=x.device, dtype=x.dtype)
            pos_emb = pe_tbl.index_select(0, position_ids.reshape(-1)).view(*position_ids.shape, self.d_model)
            return x + pos_emb
        seq_len = x.size(1)
        needed = offset + seq_len
        if needed > self.pe.size(1):
            self.pe = self._make_table(max(needed, self.pe.size(1) * 2), self.d_model, x.device)
        return x + self.pe[:, offset : offset + seq_len, :].to(x.dtype)


class LearnedPositionalEncoding(nn.Module):
    """Trainable absolute positional embedding table (optimized by AdamW, not Muon)."""

    def __init__(self, d_model: int, max_seq_len: int = 512) -> None:
        super().__init__()
        self.max_seq_len = max_seq_len
        self.embedding = nn.Embedding(max_seq_len, d_model)

    def forward(
        self,
        x: torch.Tensor,
        offset: int = 0,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if position_ids is not None:
            return x + self.embedding(position_ids)
        seq_len = x.size(1)
        if offset + seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence position {offset + seq_len} exceeds learned max_seq_len={self.max_seq_len}."
            )
        positions = torch.arange(offset, offset + seq_len, device=x.device)
        return x + self.embedding(positions).unsqueeze(0)


def build_input_positional_encoding(cfg: ModelConfig) -> nn.Module | None:
    """Build additive input positional encoding, or `None` when using RoPE."""
    if cfg.pos_encoding == "rope":
        return None
    if cfg.pos_encoding == "sinusoidal":
        return SinusoidalPositionalEncoding(cfg.d_model, cfg.max_seq_len)
    if cfg.pos_encoding == "learned":
        return LearnedPositionalEncoding(cfg.d_model, cfg.max_seq_len)
    raise ValueError(f"Unknown pos_encoding: {cfg.pos_encoding!r}")
