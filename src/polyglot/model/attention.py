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

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from polyglot.config import ModelConfig
from polyglot.model.positional import RotaryEmbedding, apply_rotary_pos_emb


@dataclass
class KVCache:
    """Cached key and value tensors of shape `(batch, n_kv_heads, seq_len, head_dim)`.

    Supports optional pre-allocated backing buffers (`_k_buf`, `_v_buf`) so incremental
    autoregressive decoding under `@torch.no_grad()` / `@torch.inference_mode()` writes
    new keys and values in-place and returns sliced views with zero per-token `torch.cat`
    allocations.
    """

    k: torch.Tensor
    v: torch.Tensor
    _k_buf: torch.Tensor | None = field(default=None, repr=False)
    _v_buf: torch.Tensor | None = field(default=None, repr=False)
    _cursor: list[int] | None = field(default=None, repr=False)

    @property
    def seq_len(self) -> int:
        return int(self.k.size(2))

    @property
    def capacity(self) -> int:
        if self._k_buf is not None:
            return int(self._k_buf.size(2))
        return int(self.k.size(2))

    @classmethod
    def with_capacity(
        cls,
        k: torch.Tensor,
        v: torch.Tensor,
        capacity: int | None,
    ) -> KVCache:
        """Construct a `KVCache` from initial `(k, v)` with optional pre-allocated `capacity`."""
        q_len = int(k.size(2))
        if capacity is None or int(capacity) <= q_len or torch.is_grad_enabled():
            return cls(k=k, v=v)

        cap = int(capacity)
        bsz, n_kv_heads, _, head_dim = k.shape
        # Zero-initialize backing buffers so static-shape masked SDPA never encounters NaN/Inf
        # in unused future slots beyond the active causal horizon.
        k_buf = torch.zeros(
            (bsz, n_kv_heads, cap, head_dim),
            dtype=k.dtype,
            device=k.device,
        )
        v_buf = torch.zeros(
            (bsz, n_kv_heads, cap, head_dim),
            dtype=v.dtype,
            device=v.device,
        )
        k_buf[:, :, :q_len, :] = k
        v_buf[:, :, :q_len, :] = v
        return cls(
            k=k_buf[:, :, :q_len, :],
            v=v_buf[:, :, :q_len, :],
            _k_buf=k_buf,
            _v_buf=v_buf,
            _cursor=[q_len],
        )

    def append(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        *,
        commit: bool = True,
        capacity: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, KVCache | None]:
        """Append `(k_new, v_new)` along `dim=2`, writing in-place when backing capacity is available."""
        prev_len = self.seq_len
        q_len = int(k_new.size(2))
        new_len = prev_len + q_len

        if not torch.is_grad_enabled():
            if (
                self._k_buf is not None
                and self._v_buf is not None
                and self._cursor is not None
                and self._cursor[0] == prev_len
                and self._k_buf.size(0) == k_new.size(0)
            ):
                k_buf = self._k_buf
                v_buf = self._v_buf
                # Materialize normal tensors once if prefill ran under inference_mode
                # and a subsequent step runs under torch.no_grad().
                if k_buf.is_inference() and not torch.is_inference_mode_enabled():
                    k_buf = k_buf.clone()
                    v_buf = v_buf.clone()

                cap = int(k_buf.size(2))
                target_cap = max(cap, int(capacity)) if capacity is not None else cap
                if new_len > target_cap:
                    target_cap = max(new_len, cap * 2)

                if target_cap > cap:
                    bsz, n_kv_heads, _, head_dim = k_new.shape
                    grown_k = torch.zeros(
                        (bsz, n_kv_heads, target_cap, head_dim),
                        dtype=k_buf.dtype,
                        device=k_buf.device,
                    )
                    grown_v = torch.zeros(
                        (bsz, n_kv_heads, target_cap, head_dim),
                        dtype=v_buf.dtype,
                        device=v_buf.device,
                    )
                    grown_k[:, :, :prev_len, :] = self.k
                    grown_v[:, :, :prev_len, :] = self.v
                    k_buf = grown_k
                    v_buf = grown_v
                    cursor = [prev_len]
                else:
                    cursor = self._cursor

                k_buf[:, :, prev_len:new_len, :] = k_new
                v_buf[:, :, prev_len:new_len, :] = v_new
                k_full = k_buf[:, :, :new_len, :]
                v_full = v_buf[:, :, :new_len, :]
                if not commit:
                    return k_full, v_full, None
                cursor[0] = new_len
                return (
                    k_full,
                    v_full,
                    KVCache(
                        k=k_full,
                        v=v_full,
                        _k_buf=k_buf,
                        _v_buf=v_buf,
                        _cursor=cursor,
                    ),
                )

            if commit and capacity is not None and int(capacity) > new_len:
                k_cat = torch.cat((self.k, k_new), dim=2)
                v_cat = torch.cat((self.v, v_new), dim=2)
                upgraded = KVCache.with_capacity(k_cat, v_cat, capacity)
                return upgraded.k, upgraded.v, upgraded

        k_cat = torch.cat((self.k, k_new), dim=2)
        v_cat = torch.cat((self.v, v_new), dim=2)
        next_cache = KVCache(k=k_cat, v=v_cat) if commit else None
        return k_cat, v_cat, next_cache

    def reorder(self, beam_idx: torch.Tensor) -> KVCache:
        """Select active beams/rows along the batch dimension, preserving pre-allocated capacity."""
        if (
            not torch.is_grad_enabled()
            and self._k_buf is not None
            and self._v_buf is not None
        ):
            cur_len = self.seq_len
            cap = int(self._k_buf.size(2))
            if cap > cur_len:
                new_b = int(beam_idx.size(0))
                _, n_kv_heads, _, head_dim = self._k_buf.shape
                new_k_buf = torch.zeros(
                    (new_b, n_kv_heads, cap, head_dim),
                    dtype=self._k_buf.dtype,
                    device=self._k_buf.device,
                )
                new_v_buf = torch.zeros(
                    (new_b, n_kv_heads, cap, head_dim),
                    dtype=self._v_buf.dtype,
                    device=self._v_buf.device,
                )
                new_k_buf[:, :, :cur_len, :] = self.k.index_select(0, beam_idx)
                new_v_buf[:, :, :cur_len, :] = self.v.index_select(0, beam_idx)
                return KVCache(
                    k=new_k_buf[:, :, :cur_len, :],
                    v=new_v_buf[:, :, :cur_len, :],
                    _k_buf=new_k_buf,
                    _v_buf=new_v_buf,
                    _cursor=[cur_len],
                )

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
        kv_cache_capacity: int | None = None,
        position_ids: torch.Tensor | None = None,
        attn_mask_override: torch.Tensor | None = None,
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
            kv_cache_capacity: Optional pre-allocated sequence capacity for zero-`torch.cat`
                in-place incremental KV updates.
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
                if position_ids is not None:
                    cos, sin = rope.forward_positions(position_ids)
                else:
                    cos, sin = rope(q_len, offset=q_offset)
                q = apply_rotary_pos_emb(q, cos, sin)
                k_new = apply_rotary_pos_emb(k_new, cos, sin)

            if kv_cache is not None:
                k, v, next_cache = kv_cache.append(
                    k_new,
                    v_new,
                    commit=use_cache,
                    capacity=kv_cache_capacity,
                )
            elif use_cache:
                next_cache = KVCache.with_capacity(k_new, v_new, kv_cache_capacity)
                k, v = next_cache.k, next_cache.v
            else:
                k, v = k_new, v_new
                next_cache = None

        dropout_p = self.attention_dropout if self.training else 0.0
        if attn_mask_override is not None:
            attn_mask: torch.Tensor | None = attn_mask_override
            sdpa_causal = False
        else:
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

    def forward_static_step(
        self,
        x: torch.Tensor,
        *,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        attn_mask: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        pos_vec: torch.Tensor,
    ) -> torch.Tensor:
        """Execute a static-shape `q_len == 1` causal decode step with in-place buffer update."""
        bsz = x.size(0)
        q = self.q_proj(x).view(bsz, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k_new = self.k_proj(x).view(bsz, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_new = self.v_proj(x).view(bsz, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if cos is not None and sin is not None:
            q = apply_rotary_pos_emb(q, cos, sin)
            k_new = apply_rotary_pos_emb(k_new, cos, sin)
        k_buf.index_copy_(2, pos_vec, k_new.to(dtype=k_buf.dtype))
        v_buf.index_copy_(2, pos_vec, v_new.to(dtype=v_buf.dtype))
        attn_out = F.scaled_dot_product_attention(
            q.to(dtype=k_buf.dtype),
            k_buf,
            v_buf,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
            enable_gqa=self.use_gqa,
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, 1, self.d_model)
        return self.o_proj(attn_out)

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
