"""Pre-Norm Transformer Encoder and Decoder building blocks."""

from __future__ import annotations

import torch
import torch.nn as nn

from polyglot.config import ModelConfig
from polyglot.model.attention import KVCache, MultiHeadAttention
from polyglot.model.ffn import build_ffn
from polyglot.model.norm import build_norm
from polyglot.model.positional import RotaryEmbedding


class EncoderLayer(nn.Module):
    """Single Pre-Norm bidirectional Transformer Encoder block."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.self_attn_norm = build_norm(cfg.d_model, cfg.norm_type, cfg.norm_eps)
        self.self_attn = MultiHeadAttention(cfg, is_causal=False, is_cross_attention=False)
        self.ffn_norm = build_norm(cfg.d_model, cfg.norm_type, cfg.norm_eps)
        self.ffn = build_ffn(
            cfg,
            ffn_type=cfg.effective_encoder_ffn_type,
            d_ff=cfg.effective_encoder_d_ff,
        )
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        *,
        src_mask: torch.Tensor | None = None,
        rope: RotaryEmbedding | None = None,
        attn_norm_override: nn.Module | None = None,
        ffn_norm_override: nn.Module | None = None,
    ) -> torch.Tensor:
        a_norm = self.self_attn_norm if attn_norm_override is None else attn_norm_override
        f_norm = self.ffn_norm if ffn_norm_override is None else ffn_norm_override
        attn_out, _ = self.self_attn(
            a_norm(x),
            key_padding_mask=src_mask,
            rope=rope,
            use_cache=False,
        )
        x = x + self.resid_dropout(attn_out)
        x = x + self.resid_dropout(self.ffn(f_norm(x)))
        return x


class DecoderLayer(nn.Module):
    """Single Pre-Norm Transformer Decoder block (Causal Self-Attention + Cross-Attention + FFN)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.self_attn_norm = build_norm(cfg.d_model, cfg.norm_type, cfg.norm_eps)
        self.self_attn = MultiHeadAttention(cfg, is_causal=True, is_cross_attention=False)

        self.cross_attn_norm = build_norm(cfg.d_model, cfg.norm_type, cfg.norm_eps)
        self.cross_attn = MultiHeadAttention(cfg, is_causal=False, is_cross_attention=True)

        self.ffn_norm = build_norm(cfg.d_model, cfg.norm_type, cfg.norm_eps)
        self.ffn = build_ffn(
            cfg,
            ffn_type=cfg.effective_decoder_ffn_type,
            d_ff=cfg.effective_decoder_d_ff,
        )
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.rope_in_cross_attention = cfg.rope_in_cross_attention

    def forward(
        self,
        x: torch.Tensor,
        *,
        encoder_out: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        rope: RotaryEmbedding | None = None,
        self_kv_cache: KVCache | None = None,
        cross_kv_cache: KVCache | None = None,
        use_cache: bool = False,
        self_attn_norm_override: nn.Module | None = None,
        cross_attn_norm_override: nn.Module | None = None,
        ffn_norm_override: nn.Module | None = None,
    ) -> tuple[torch.Tensor, KVCache | None, KVCache | None]:
        sa_norm = self.self_attn_norm if self_attn_norm_override is None else self_attn_norm_override
        ca_norm = self.cross_attn_norm if cross_attn_norm_override is None else cross_attn_norm_override
        f_norm = self.ffn_norm if ffn_norm_override is None else ffn_norm_override

        # 1. Causal target self-attention
        self_out, next_self_cache = self.self_attn(
            sa_norm(x),
            rope=rope,
            kv_cache=self_kv_cache,
            use_cache=use_cache,
        )
        x = x + self.resid_dropout(self_out)

        # 2. Target-to-source cross-attention
        cross_rope = rope if self.rope_in_cross_attention else None
        cross_out, next_cross_cache = self.cross_attn(
            ca_norm(x),
            context=encoder_out,
            key_padding_mask=src_mask,
            rope=cross_rope,
            kv_cache=cross_kv_cache,
            use_cache=use_cache,
        )
        x = x + self.resid_dropout(cross_out)

        # 3. Position-wise feed-forward network
        x = x + self.resid_dropout(self.ffn(f_norm(x)))
        return x, next_self_cache, next_cross_cache
