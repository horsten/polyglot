"""Multi-Head and Grouped-Query Attention supporting Self-Attention, Cross-Attention, and KV Caching.

Hardware & Muon design notes:
    1. Separate `q_proj`, `k_proj`, `v_proj`, and `o_proj` matrices: allows Muon to
       orthogonalize each projection matrix independently rather than mixing Q/K/V
       subspaces inside a single `3 * d_model` matrix.
    2. `F.scaled_dot_product_attention` (SDPA): dispatches automatically to fused
       FlashAttention / cuDNN attention kernels on RTX 5090 in `bfloat16`.
    3. Fast causal path during training: in decoder causal self-attention, valid tokens
       always precede trailing `<pad>` tokens, so a valid token at index `t` can never
       attend to a trailing `<pad>` at `t' > t`, and losses at `<pad>` indices are masked
       out via `ignore_index`. Passing `is_causal=True, attn_mask=None` produces
       mathematically identical outputs on all non-pad positions while hitting the fastest
       unmasked causal FlashAttention kernel.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from polyglot.config import ModelConfig
from polyglot.model.positional import RotaryEmbedding, apply_rotary_pos_emb


@dataclass
class KVCache:
    """Cached key and value tensors of shape `(batch, n_kv_heads, seq_len, head_dim)`."""

    k: torch.Tensor
    v: torch.Tensor

    @property
    def seq_len(self) -> int:
        return int(self.k.size(2))

    def reorder(self, beam_idx: torch.Tensor) -> KVCache:
        """Select active beams along the batch dimension during beam search."""
        return KVCache(
            k=self.k.index_select(0, beam_idx),
            v=self.v.index_select(0, beam_idx),
        )


class MultiHeadAttention(nn.Module):
    """Unified Multi-Head / Grouped-Query Attention for encoder & decoder blocks."""

    def __init__(
        self,
        cfg: ModelConfig,
        *,
        is_causal: bool = False,
        is_cross_attention: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.effective_kv_heads
        self.head_dim = cfg.head_dim
        self.is_causal = is_causal
        self.is_cross_attention = is_cross_attention
        self.attention_dropout = cfg.attention_dropout
        self.use_gqa = self.n_kv_heads != self.n_heads

        self.q_proj = nn.Linear(self.d_model, self.n_heads * self.head_dim, bias=cfg.bias)
        self.k_proj = nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=cfg.bias)
        self.v_proj = nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=cfg.bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, self.d_model, bias=cfg.bias)

    def forward(
        self,
        x: torch.Tensor,
        *,
        context: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        rope: RotaryEmbedding | None = None,
        kv_cache: KVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, KVCache | None]:
        """Compute attention output and optional updated `KVCache`.

        Args:
            x: Query input of shape `(batch, q_len, d_model)`.
            context: Encoder states `(batch, kv_len, d_model)` for cross-attention.
            key_padding_mask: Boolean mask `(batch, kv_len)` where `True` = valid token
                and `False` = `<pad>` token to ignore.
            rope: Optional `RotaryEmbedding` module (applied when provided).
            kv_cache: Previous `KVCache` during incremental autoregressive decoding.
            use_cache: Whether to return an updated `KVCache`.
        """
        bsz, q_len, _ = x.shape
        q_offset = kv_cache.seq_len if (kv_cache is not None and not self.is_cross_attention) else 0

        q = self.q_proj(x).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)

        if self.is_cross_attention:
            if kv_cache is not None:
                # Reuse static encoder K/V projections across all decoding steps
                k, v = kv_cache.k, kv_cache.v
            else:
                if context is None:
                    raise ValueError("Cross-attention requires `context` (encoder hidden states).")
                kv_len = context.size(1)
                k = (
                    self.k_proj(context)
                    .view(bsz, kv_len, self.n_kv_heads, self.head_dim)
                    .transpose(1, 2)
                )
                v = (
                    self.v_proj(context)
                    .view(bsz, kv_len, self.n_kv_heads, self.head_dim)
                    .transpose(1, 2)
                )
                if rope is not None:
                    cos_k, sin_k = rope(kv_len, offset=0)
                    k = apply_rotary_pos_emb(k, cos_k, sin_k)
            if rope is not None:
                # Note: only reached if rope_in_cross_attention=True
                cos_q, sin_q = rope(q_len, offset=q_offset)
                q = apply_rotary_pos_emb(q, cos_q, sin_q)
            next_cache = KVCache(k=k, v=v) if use_cache else None
        else:
            k_new = self.k_proj(x).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v_new = self.v_proj(x).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if rope is not None:
                cos, sin = rope(q_len, offset=q_offset)
                q = apply_rotary_pos_emb(q, cos, sin)
                k_new = apply_rotary_pos_emb(k_new, cos, sin)

            if kv_cache is not None:
                k = torch.cat((kv_cache.k, k_new), dim=2)
                v = torch.cat((kv_cache.v, v_new), dim=2)
            else:
                k, v = k_new, v_new
            next_cache = KVCache(k=k, v=v) if use_cache else None

        dropout_p = self.attention_dropout if self.training else 0.0
        attn_mask, sdpa_causal = self._build_sdpa_mask(
            q_len=q_len,
            kv_len=k.size(2),
            q_offset=q_offset,
            key_padding_mask=key_padding_mask,
            device=x.device,
        )

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=sdpa_causal,
            enable_gqa=self.use_gqa,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.d_model)
        return self.o_proj(attn_out), next_cache

    def _build_sdpa_mask(
        self,
        *,
        q_len: int,
        kv_len: int,
        q_offset: int,
        key_padding_mask: torch.Tensor | None,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, bool]:
        """Construct `(attn_mask, is_causal)` arguments for `F.scaled_dot_product_attention`."""
        if self.is_causal:
            if q_offset == 0 and key_padding_mask is None:
                # Fastest unmasked FlashAttention causal path
                return None, True
            if q_len == 1 and key_padding_mask is None:
                # Single-token incremental decoding step attends to all cached prefix tokens
                return None, False
            # General causal + optional padding mask (e.g. chunked prefill with cache)
            q_pos = torch.arange(q_offset, q_offset + q_len, device=device).unsqueeze(1)
            k_pos = torch.arange(kv_len, device=device).unsqueeze(0)
            causal_mask = (k_pos <= q_pos)[None, None, :, :]  # (1, 1, q_len, kv_len)
            if key_padding_mask is not None:
                causal_mask = causal_mask & key_padding_mask[:, None, None, :]
            return causal_mask, False

        if key_padding_mask is not None:
            # Broadcast (batch, kv_len) -> (batch, 1, 1, kv_len); True = attend, False = mask
            return key_padding_mask[:, None, None, :], False

        return None, False
