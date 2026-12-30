"""Complete modular Encoder-Decoder Transformer (~60M default) for Machine Translation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, overload

import torch
import torch.nn as nn
import torch.nn.functional as F

from polyglot.config import ModelConfig
from polyglot.model.attention import KVCache, MultiHeadAttention
from polyglot.model.ffn import StandardFFN, SwiGLUFFN
from polyglot.model.layers import DecoderLayer, EncoderLayer
from polyglot.model.norm import build_norm
from polyglot.model.positional import RotaryEmbedding, build_input_positional_encoding


@dataclass
class DecoderCache:
    """Per-layer self-attention and cross-attention KV caches for incremental decoding."""

    self_caches: list[KVCache | None]
    cross_caches: list[KVCache | None]
    seq_len: int = 0

    @classmethod
    def empty(cls, n_layers: int) -> DecoderCache:
        return cls(
            self_caches=[None] * n_layers,
            cross_caches=[None] * n_layers,
            seq_len=0,
        )

    def reorder_beams(self, beam_idx: torch.Tensor) -> DecoderCache:
        """Reorder cached key/value states across active hypotheses during beam search."""
        return DecoderCache(
            self_caches=[c.reorder(beam_idx) if c is not None else None for c in self.self_caches],
            cross_caches=[
                c.reorder(beam_idx) if c is not None else None for c in self.cross_caches
            ],
            seq_len=self.seq_len,
        )


@dataclass
class TransformerOutput:
    """Structured return object from `Seq2SeqTransformer.forward`."""

    logits: torch.Tensor
    loss: torch.Tensor | None = None
    encoder_out: torch.Tensor | None = None
    cache: DecoderCache | None = None


class Seq2SeqTransformer(nn.Module):
    """Modular Pre-Norm Encoder-Decoder Transformer in clean PyTorch."""

    def __init__(self, cfg: ModelConfig, pad_id: int = 0, *, _skip_init: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.pad_id = pad_id
        self.embed_scale = math.sqrt(cfg.d_model) if cfg.scale_embeddings else 1.0

        # Token embeddings (shared across encoder, decoder, and LM head when tie_embeddings=True)
        if cfg.tie_embeddings:
            self.shared_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=pad_id)
            self.encoder_embedding = self.shared_embedding
            self.decoder_embedding = self.shared_embedding
        else:
            self.shared_embedding = None
            self.encoder_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=pad_id)
            self.decoder_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=pad_id)

        # Positional encodings: either RoPE inside attention or additive at the input
        self.rope = (
            RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
            if cfg.pos_encoding == "rope"
            else None
        )
        self.encoder_pos = build_input_positional_encoding(cfg)
        self.decoder_pos = build_input_positional_encoding(cfg)
        self.embed_dropout = nn.Dropout(cfg.dropout)

        # Encoder & Decoder stacks
        self.encoder_layers = nn.ModuleList(
            [EncoderLayer(cfg) for _ in range(cfg.n_encoder_layers)]
        )
        # Optional untied per-loop RMSNorm/LayerNorm gains for recursive passes k = 1 .. encoder_loops - 1
        self.encoder_loop_norms: nn.ModuleList | None = None
        if cfg.encoder_loops > 1 and cfg.n_encoder_layers > 0:
            inner_count = cfg.n_encoder_layers - 2 if cfg.n_encoder_layers >= 3 else cfg.n_encoder_layers
            self.encoder_loop_norms = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            nn.ModuleList(
                                [
                                    build_norm(cfg.d_model, cfg.norm_type, cfg.norm_eps),
                                    build_norm(cfg.d_model, cfg.norm_type, cfg.norm_eps),
                                ]
                            )
                            for _ in range(inner_count)
                        ]
                    )
                    for _ in range(cfg.encoder_loops - 1)
                ]
            )
        self.encoder_norm = build_norm(cfg.d_model, cfg.norm_type, cfg.norm_eps)

        self.decoder_layers = nn.ModuleList(
            [DecoderLayer(cfg) for _ in range(cfg.n_decoder_layers)]
        )
        # Optional untied per-loop RMSNorm/LayerNorm gains for recursive passes k = 1 .. decoder_loops - 1
        self.decoder_loop_norms: nn.ModuleList | None = None
        if cfg.decoder_loops > 1 and cfg.n_decoder_layers > 0:
            dec_inner = cfg.n_decoder_layers - 2 if cfg.n_decoder_layers >= 3 else cfg.n_decoder_layers
            self.decoder_loop_norms = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            nn.ModuleList(
                                [
                                    build_norm(cfg.d_model, cfg.norm_type, cfg.norm_eps),
                                    build_norm(cfg.d_model, cfg.norm_type, cfg.norm_eps),
                                    build_norm(cfg.d_model, cfg.norm_type, cfg.norm_eps),
                                ]
                            )
                            for _ in range(dec_inner)
                        ]
                    )
                    for _ in range(cfg.decoder_loops - 1)
                ]
            )
        self.decoder_norm = build_norm(cfg.d_model, cfg.norm_type, cfg.norm_eps)

        # Vocabulary readout head
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings and self.shared_embedding is not None:
            self.lm_head.weight = self.shared_embedding.weight

        if not _skip_init:
            self._init_weights()

    def _apply(self, fn, recurse: bool = True):  # type: ignore[no-untyped-def]
        ret = super()._apply(fn, recurse=recurse)
        if self.cfg.tie_embeddings and self.shared_embedding is not None:
            self.encoder_embedding = self.shared_embedding
            self.decoder_embedding = self.shared_embedding
            for buf_name in ("qweight", "scale"):
                if hasattr(self.shared_embedding, buf_name) and hasattr(self.lm_head, buf_name):
                    setattr(self.lm_head, buf_name, getattr(self.shared_embedding, buf_name))
        return ret

    def _init_weights(self) -> None:
        """Initialize weights with `1/sqrt(d_model)` std and residual depth scaling.

        Using `std = 1 / sqrt(d_model)` ensures tied embedding + readout logits start
        with unit variance (`loss ≈ ln(vocab_size)` at step 0), while scaling residual
        output projections (`o_proj`, `w_down`, `w_out`) by `1 / sqrt(2 * num_sublayers)`
        keeps the residual stream variance bounded through deep stacks.
        """
        base_std = self.cfg.d_model ** -0.5
        total_sublayers = (
            2 * self.cfg.effective_encoder_layers + 3 * self.cfg.effective_decoder_layers
        )
        resid_std = base_std / math.sqrt(max(1, 2 * total_sublayers))

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=base_std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=base_std)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()

        # Apply residual depth scaling to sublayer output projections
        for module in self.modules():
            if isinstance(module, MultiHeadAttention):
                nn.init.normal_(module.o_proj.weight, mean=0.0, std=resid_std)
            elif isinstance(module, SwiGLUFFN):
                nn.init.normal_(module.w_down.weight, mean=0.0, std=resid_std)
            elif isinstance(module, StandardFFN):
                nn.init.normal_(module.w_out.weight, mean=0.0, std=resid_std)

        # Re-zero padding row in case tied lm_head initialization overwrote shared_embedding
        for emb in (self.encoder_embedding, self.decoder_embedding):
            if emb.padding_idx is not None:
                with torch.no_grad():
                    emb.weight[emb.padding_idx].zero_()

    def encode(
        self,
        src_ids: torch.Tensor,
        src_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode source token IDs `(batch, src_len)` into contextual representations."""
        if src_mask is None:
            src_mask = src_ids.ne(self.pad_id)

        x = self.encoder_embedding(src_ids) * self.embed_scale
        if self.encoder_pos is not None:
            x = self.encoder_pos(x, offset=0)
        x = self.embed_dropout(x)

        if self.cfg.encoder_loops <= 1 or len(self.encoder_layers) == 0:
            for layer in self.encoder_layers:
                x = layer(x, src_mask=src_mask, rope=self.rope)
        elif len(self.encoder_layers) >= 3:
            # 1 + (inner * K) + 1 recursive core (`E_0 -> [E_1..E_{L-2}] * K -> E_{L-1}`)
            # Use integer indexing rather than ModuleList slicing so torch.compile instantiates zero modules in forward().
            x = self.encoder_layers[0](x, src_mask=src_mask, rope=self.rope)
            n_inner = len(self.encoder_layers) - 2
            for pass_idx in range(self.cfg.encoder_loops):
                for inner_idx in range(n_inner):
                    layer = self.encoder_layers[inner_idx + 1]
                    if pass_idx == 0 or self.encoder_loop_norms is None:
                        x = layer(x, src_mask=src_mask, rope=self.rope)
                    else:
                        pair = self.encoder_loop_norms[pass_idx - 1][inner_idx]
                        x = layer(
                            x,
                            src_mask=src_mask,
                            rope=self.rope,
                            attn_norm_override=pair[0],
                            ffn_norm_override=pair[1],
                        )
            x = self.encoder_layers[-1](x, src_mask=src_mask, rope=self.rope)
        else:
            for pass_idx in range(self.cfg.encoder_loops):
                for inner_idx, layer in enumerate(self.encoder_layers):
                    if pass_idx == 0 or self.encoder_loop_norms is None:
                        x = layer(x, src_mask=src_mask, rope=self.rope)
                    else:
                        pair = self.encoder_loop_norms[pass_idx - 1][inner_idx]
                        x = layer(
                            x,
                            src_mask=src_mask,
                            rope=self.rope,
                            attn_norm_override=pair[0],
                            ffn_norm_override=pair[1],
                        )

        return self.encoder_norm(x)

    def decode(
        self,
        tgt_ids: torch.Tensor,
        encoder_out: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        *,
        cache: DecoderCache | None = None,
        use_cache: bool = False,
        return_pre_norm_hidden: bool = False,
    ) -> tuple[torch.Tensor, DecoderCache | None]:
        """Run decoder stack over `tgt_ids` and return `(logits_or_pre_norm_hidden, next_cache)`."""
        offset = cache.seq_len if cache is not None else 0
        x = self.decoder_embedding(tgt_ids) * self.embed_scale
        if self.decoder_pos is not None:
            x = self.decoder_pos(x, offset=offset)
        x = self.embed_dropout(x)

        n_eff_dec = self.cfg.effective_decoder_layers
        next_cache = DecoderCache.empty(n_eff_dec) if use_cache else None

        if self.cfg.decoder_loops <= 1 or len(self.decoder_layers) == 0:
            for idx, layer in enumerate(self.decoder_layers):
                self_kv = cache.self_caches[idx] if cache is not None else None
                cross_kv = cache.cross_caches[idx] if cache is not None else None
                x, new_self_kv, new_cross_kv = layer(
                    x,
                    encoder_out=encoder_out,
                    src_mask=src_mask,
                    rope=self.rope,
                    self_kv_cache=self_kv,
                    cross_kv_cache=cross_kv,
                    use_cache=use_cache,
                )
                if next_cache is not None:
                    next_cache.self_caches[idx] = new_self_kv
                    next_cache.cross_caches[idx] = new_cross_kv
        elif len(self.decoder_layers) >= 3:
            # 1 + (inner * K) + 1 recursive causal decoder (`D_0 -> [D_1..D_{L-2}] * K -> D_{L-1}`)
            # Each effective step `eff_idx` maintains its own distinct KV cache slot for exact autoregressive equivalence.
            eff_idx = 0
            self_kv = cache.self_caches[eff_idx] if cache is not None else None
            cross_kv = cache.cross_caches[eff_idx] if cache is not None else None
            x, new_self_kv, new_cross_kv = self.decoder_layers[0](
                x,
                encoder_out=encoder_out,
                src_mask=src_mask,
                rope=self.rope,
                self_kv_cache=self_kv,
                cross_kv_cache=cross_kv,
                use_cache=use_cache,
            )
            if next_cache is not None:
                next_cache.self_caches[eff_idx] = new_self_kv
                next_cache.cross_caches[eff_idx] = new_cross_kv
            eff_idx += 1

            n_inner = len(self.decoder_layers) - 2
            for pass_idx in range(self.cfg.decoder_loops):
                for inner_idx in range(n_inner):
                    layer = self.decoder_layers[inner_idx + 1]
                    self_kv = cache.self_caches[eff_idx] if cache is not None else None
                    cross_kv = cache.cross_caches[eff_idx] if cache is not None else None
                    if pass_idx == 0 or self.decoder_loop_norms is None:
                        x, new_self_kv, new_cross_kv = layer(
                            x,
                            encoder_out=encoder_out,
                            src_mask=src_mask,
                            rope=self.rope,
                            self_kv_cache=self_kv,
                            cross_kv_cache=cross_kv,
                            use_cache=use_cache,
                        )
                    else:
                        triple = self.decoder_loop_norms[pass_idx - 1][inner_idx]
                        x, new_self_kv, new_cross_kv = layer(
                            x,
                            encoder_out=encoder_out,
                            src_mask=src_mask,
                            rope=self.rope,
                            self_kv_cache=self_kv,
                            cross_kv_cache=cross_kv,
                            use_cache=use_cache,
                            self_attn_norm_override=triple[0],
                            cross_attn_norm_override=triple[1],
                            ffn_norm_override=triple[2],
                        )
                    if next_cache is not None:
                        next_cache.self_caches[eff_idx] = new_self_kv
                        next_cache.cross_caches[eff_idx] = new_cross_kv
                    eff_idx += 1

            self_kv = cache.self_caches[eff_idx] if cache is not None else None
            cross_kv = cache.cross_caches[eff_idx] if cache is not None else None
            x, new_self_kv, new_cross_kv = self.decoder_layers[-1](
                x,
                encoder_out=encoder_out,
                src_mask=src_mask,
                rope=self.rope,
                self_kv_cache=self_kv,
                cross_kv_cache=cross_kv,
                use_cache=use_cache,
            )
            if next_cache is not None:
                next_cache.self_caches[eff_idx] = new_self_kv
                next_cache.cross_caches[eff_idx] = new_cross_kv
        else:
            eff_idx = 0
            for pass_idx in range(self.cfg.decoder_loops):
                for inner_idx, layer in enumerate(self.decoder_layers):
                    self_kv = cache.self_caches[eff_idx] if cache is not None else None
                    cross_kv = cache.cross_caches[eff_idx] if cache is not None else None
                    if pass_idx == 0 or self.decoder_loop_norms is None:
                        x, new_self_kv, new_cross_kv = layer(
                            x,
                            encoder_out=encoder_out,
                            src_mask=src_mask,
                            rope=self.rope,
                            self_kv_cache=self_kv,
                            cross_kv_cache=cross_kv,
                            use_cache=use_cache,
                        )
                    else:
                        triple = self.decoder_loop_norms[pass_idx - 1][inner_idx]
                        x, new_self_kv, new_cross_kv = layer(
                            x,
                            encoder_out=encoder_out,
                            src_mask=src_mask,
                            rope=self.rope,
                            self_kv_cache=self_kv,
                            cross_kv_cache=cross_kv,
                            use_cache=use_cache,
                            self_attn_norm_override=triple[0],
                            cross_attn_norm_override=triple[1],
                            ffn_norm_override=triple[2],
                        )
                    if next_cache is not None:
                        next_cache.self_caches[eff_idx] = new_self_kv
                        next_cache.cross_caches[eff_idx] = new_cross_kv
                    eff_idx += 1

        if next_cache is not None:
            next_cache.seq_len = offset + tgt_ids.size(1)

        if return_pre_norm_hidden:
            return x, next_cache

        hidden = self.decoder_norm(x)
        logits = self.lm_head(hidden)
        return logits, next_cache

    @overload
    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_ids: torch.Tensor,
        *,
        src_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
        return_pre_norm_hidden: Literal[False] = False,
    ) -> TransformerOutput: ...

    @overload
    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_ids: torch.Tensor,
        *,
        src_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
        return_pre_norm_hidden: Literal[True],
    ) -> torch.Tensor: ...

    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_ids: torch.Tensor,
        *,
        src_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
        return_pre_norm_hidden: bool = False,
    ) -> TransformerOutput | torch.Tensor:
        """Full teacher-forced training/evaluation forward pass."""
        if src_mask is None:
            src_mask = src_ids.ne(self.pad_id)

        encoder_out = self.encode(src_ids, src_mask=src_mask)
        if return_pre_norm_hidden:
            x_trunk, _ = self.decode(
                tgt_ids,
                encoder_out=encoder_out,
                src_mask=src_mask,
                use_cache=False,
                return_pre_norm_hidden=True,
            )
            return x_trunk

        logits, _ = self.decode(tgt_ids, encoder_out=encoder_out, src_mask=src_mask, use_cache=False)

        loss: torch.Tensor | None = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=self.pad_id,
                label_smoothing=label_smoothing,
            )
        return TransformerOutput(logits=logits, loss=loss, encoder_out=encoder_out)

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Return unique parameter count (respecting tied weights via `named_parameters`)."""
        return sum(
            p.numel() for p in self.parameters() if (not trainable_only or p.requires_grad)
        )

    def parameter_breakdown(self) -> dict[str, int]:
        """Group unique parameter counts by architectural component."""
        buckets = {
            "embeddings_and_head": 0,
            "encoder_attention": 0,
            "encoder_ffn": 0,
            "decoder_self_attention": 0,
            "decoder_cross_attention": 0,
            "decoder_ffn": 0,
            "norms": 0,
        }
        for name, param in self.named_parameters():
            n = param.numel()
            if "embedding" in name or "lm_head" in name:
                buckets["embeddings_and_head"] += n
            elif "norm" in name:
                buckets["norms"] += n
            elif name.startswith("encoder_layers") and "self_attn" in name:
                buckets["encoder_attention"] += n
            elif name.startswith("encoder_layers") and "ffn" in name:
                buckets["encoder_ffn"] += n
            elif name.startswith("decoder_layers") and "self_attn" in name:
                buckets["decoder_self_attention"] += n
            elif name.startswith("decoder_layers") and "cross_attn" in name:
                buckets["decoder_cross_attention"] += n
            elif name.startswith("decoder_layers") and "ffn" in name:
                buckets["decoder_ffn"] += n
            else:
                buckets["embeddings_and_head"] += n
        buckets["total"] = sum(buckets.values())
        return buckets
