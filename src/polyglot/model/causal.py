"""Modular Pre-Norm Decoder-Only Causal Transformer built from Polyglot's native blocks.

Composes `polyglot.model.norm.build_norm`, `polyglot.model.attention.MultiHeadAttention`
(`is_causal=True`, GQA, `KVCache`), `polyglot.model.ffn.build_ffn` (`SwiGLU` / `ReLU²` /
`GELU` / `ReLU`), and `polyglot.model.positional` (`RotaryEmbedding` / sinusoidal / learned),
including recursive `Prelude + Looped Causal Core + Coda` (`Law 14c`) with untied per-loop
norm gains and distinct per-effective-layer KV cache slots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, overload

import torch
import torch.nn as nn
import torch.nn.functional as F

from polyglot.llm.config import LLMModelConfig
from polyglot.model.attention import KVCache, MultiHeadAttention
from polyglot.model.ffn import StandardFFN, SwiGLUFFN, build_ffn
from polyglot.model.linear import convert_to_explicit_linear
from polyglot.model.norm import build_norm
from polyglot.model.positional import RotaryEmbedding, build_input_positional_encoding

__all__ = [
    "CausalCache",
    "CausalLMOutput",
    "CausalLayer",
    "CausalTransformer",
]


@dataclass
class CausalCache:
    """Per-effective-layer causal self-attention KV caches for incremental decoding."""

    self_caches: list[KVCache | None]
    seq_len: int = 0
    capacity: int | None = None

    @classmethod
    def empty(cls, n_layers: int, *, capacity: int | None = None) -> CausalCache:
        return cls(
            self_caches=[None] * n_layers,
            seq_len=0,
            capacity=capacity,
        )

    @property
    def has_static_buffers(self) -> bool:
        """Return `True` when all layer caches hold pre-allocated backing `(_k_buf, _v_buf)`."""
        if not self.self_caches:
            return False
        return all(
            c is not None and c._k_buf is not None and c._v_buf is not None
            for c in self.self_caches
        )

    def advance_static_views(self, new_seq_len: int) -> None:
        """Update `(k, v)` slice views and cursors after an in-place static-buffer decode step."""
        self.seq_len = int(new_seq_len)
        for c in self.self_caches:
            if c is not None and c._k_buf is not None and c._v_buf is not None:
                c.k = c._k_buf[:, :, :new_seq_len, :]
                c.v = c._v_buf[:, :, :new_seq_len, :]
                if c._cursor is not None:
                    c._cursor[0] = int(new_seq_len)

    def reorder_beams(self, beam_idx: torch.Tensor) -> CausalCache:
        """Reorder cached key/value states across active hypotheses during beam search / compaction."""
        return CausalCache(
            self_caches=[c.reorder(beam_idx) if c is not None else None for c in self.self_caches],
            seq_len=self.seq_len,
            capacity=self.capacity,
        )


@dataclass
class CausalLMOutput:
    """Structured return object from `CausalTransformer.forward`."""

    logits: torch.Tensor | None  # (batch, seq_len, vocab_size), or None when return_logits=False
    loss: torch.Tensor | None = None  # scalar if loss_reduction == "mean", (batch, seq_len) if "none"
    cache: CausalCache | None = None


class CausalLayer(nn.Module):
    """Single Pre-Norm Decoder-Only Causal Transformer block (Causal Self-Attention + FFN)."""

    def __init__(self, cfg: LLMModelConfig) -> None:
        super().__init__()
        compat = cfg.to_seq2seq_compat()
        self.self_attn_norm = build_norm(cfg.d_model, cfg.norm_type, cfg.norm_eps)
        self.self_attn = MultiHeadAttention(compat, is_causal=True, is_cross_attention=False)
        self.ffn_norm = build_norm(cfg.d_model, cfg.norm_type, cfg.norm_eps)
        self.ffn = build_ffn(compat)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        rope: RotaryEmbedding | None = None,
        kv_cache: KVCache | None = None,
        use_cache: bool = False,
        kv_cache_capacity: int | None = None,
        position_ids: torch.Tensor | None = None,
        attn_mask_override: torch.Tensor | None = None,
        attn_norm_override: nn.Module | None = None,
        ffn_norm_override: nn.Module | None = None,
    ) -> tuple[torch.Tensor, KVCache | None]:
        a_norm = self.self_attn_norm if attn_norm_override is None else attn_norm_override
        f_norm = self.ffn_norm if ffn_norm_override is None else ffn_norm_override

        attn_out, next_cache = self.self_attn(
            a_norm(x),
            key_padding_mask=key_padding_mask,
            rope=rope,
            kv_cache=kv_cache,
            use_cache=use_cache,
            kv_cache_capacity=kv_cache_capacity,
            position_ids=position_ids,
            attn_mask_override=attn_mask_override,
        )
        x = x + self.resid_dropout(attn_out)
        x = x + self.resid_dropout(self.ffn(f_norm(x)))
        return x, next_cache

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
        attn_norm_override: nn.Module | None = None,
        ffn_norm_override: nn.Module | None = None,
    ) -> torch.Tensor:
        """Execute a static-shape `q_len == 1` inference decode step (`dropout = 0`)."""
        a_norm = self.self_attn_norm if attn_norm_override is None else attn_norm_override
        f_norm = self.ffn_norm if ffn_norm_override is None else ffn_norm_override
        attn_out = self.self_attn.forward_static_step(
            a_norm(x),
            cos=cos,
            sin=sin,
            attn_mask=attn_mask,
            k_buf=k_buf,
            v_buf=v_buf,
            pos_vec=pos_vec,
        )
        x = x + attn_out
        return x + self.ffn(f_norm(x))

    def forward_ffn_only(
        self,
        x: torch.Tensor,
        *,
        ffn_norm_override: nn.Module | None = None,
    ) -> torch.Tensor:
        """Execute only the Pre-Norm FFN residual sub-block (zero KV-cache allocation, `Law 14d`)."""
        f_norm = self.ffn_norm if ffn_norm_override is None else ffn_norm_override
        return x + self.resid_dropout(self.ffn(f_norm(x)))


class CausalTransformer(nn.Module):
    """Modular Pre-Norm Decoder-Only Causal Transformer in clean PyTorch."""

    def __init__(self, cfg: LLMModelConfig, *, _skip_init: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        compat = cfg.to_seq2seq_compat()
        self.embed_scale = math.sqrt(cfg.d_model) if cfg.scale_embeddings else 1.0

        # No padding_idx: all 0..vocab_size-1 BPE token IDs in tiktoken are valid tokens.
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)

        self.rope = (
            RotaryEmbedding(cfg.head_dim, max(cfg.max_seq_len * 2, 4096), cfg.rope_theta)
            if cfg.pos_encoding == "rope"
            else None
        )
        self.input_pos = build_input_positional_encoding(compat)
        self.embed_dropout = nn.Dropout(cfg.dropout)

        self.layers = nn.ModuleList([CausalLayer(cfg) for _ in range(cfg.n_layers)])

        # Untied per-loop [attn_norm, ffn_norm] pairs for passes 1 .. n_loops - 1 (`Law 14c`)
        self.loop_norms: nn.ModuleList | None = None
        if cfg.n_loops > 1 and cfg.n_layers > 0:
            inner_count = cfg.n_layers - 2 if cfg.n_layers >= 3 else cfg.n_layers
            self.loop_norms = nn.ModuleList(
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
                    for _ in range(cfg.n_loops - 1)
                ]
            )

        # Untied per-pass ffn_norm banks for asymmetric FFN-only Picard passes (`Law 14d`)
        self.ffn_loop_norms: nn.ModuleList | None = None
        if cfg.ffn_extra_loops > 0 and cfg.n_layers > 0:
            inner_count = cfg.n_layers - 2 if cfg.n_layers >= 3 else cfg.n_layers
            self.ffn_loop_norms = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            build_norm(cfg.d_model, cfg.norm_type, cfg.norm_eps)
                            for _ in range(inner_count)
                        ]
                    )
                    for _ in range(cfg.ffn_extra_loops)
                ]
            )

        self.final_norm = build_norm(cfg.d_model, cfg.norm_type, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight
        self.compute_dtype: torch.dtype | None = None

        if not _skip_init:
            self._init_weights()

    def configure_compute_dtype(
        self,
        dtype: torch.dtype | None,
        *,
        wrap_fp32_linears: bool = False,
    ) -> None:
        """Configure explicit activation/RoPE compute dtype (`None` = legacy `torch.amp.autocast`)."""
        self.compute_dtype = dtype
        if self.rope is not None:
            self.rope.set_cache_dtype(torch.float32 if dtype is None else dtype)
        if wrap_fp32_linears and dtype is not None:
            convert_to_explicit_linear(self)

    def _init_weights(self) -> None:
        """Initialize weights with `1/sqrt(d_model)` std and residual depth scaling."""
        base_std = self.cfg.d_model ** -0.5
        total_sublayers = self.cfg.effective_layers + self.cfg.effective_ffn_layers
        resid_std = base_std / math.sqrt(max(1, 2 * total_sublayers))

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=base_std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=base_std)

        # Apply residual depth scaling to sublayer output projections
        for module in self.modules():
            if isinstance(module, MultiHeadAttention):
                nn.init.normal_(module.o_proj.weight, mean=0.0, std=resid_std)
            elif isinstance(module, SwiGLUFFN):
                nn.init.normal_(module.w_down.weight, mean=0.0, std=resid_std)
            elif isinstance(module, StandardFFN):
                nn.init.normal_(module.w_out.weight, mean=0.0, std=resid_std)

    @overload
    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        labels: torch.Tensor | None = None,
        ignore_index: int = -1,
        key_padding_mask: torch.Tensor | None = None,
        cache: CausalCache | None = None,
        use_cache: bool = False,
        kv_cache_capacity: int | None = None,
        loss_reduction: Literal["mean", "none"] = "mean",
        return_logits: bool = True,
        loss_chunk_tokens: int = 2048,
        return_pre_norm_hidden: Literal[False] = False,
        position_ids: torch.Tensor | None = None,
        attn_mask_override: torch.Tensor | None = None,
    ) -> CausalLMOutput: ...

    @overload
    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        labels: torch.Tensor | None = None,
        ignore_index: int = -1,
        key_padding_mask: torch.Tensor | None = None,
        cache: CausalCache | None = None,
        use_cache: bool = False,
        kv_cache_capacity: int | None = None,
        loss_reduction: Literal["mean", "none"] = "mean",
        return_logits: bool = True,
        loss_chunk_tokens: int = 2048,
        return_pre_norm_hidden: Literal[True],
        position_ids: torch.Tensor | None = None,
        attn_mask_override: torch.Tensor | None = None,
    ) -> torch.Tensor: ...

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        labels: torch.Tensor | None = None,
        ignore_index: int = -1,
        key_padding_mask: torch.Tensor | None = None,
        cache: CausalCache | None = None,
        use_cache: bool = False,
        kv_cache_capacity: int | None = None,
        loss_reduction: Literal["mean", "none"] = "mean",
        return_logits: bool = True,
        loss_chunk_tokens: int = 2048,
        return_pre_norm_hidden: bool = False,
        position_ids: torch.Tensor | None = None,
        attn_mask_override: torch.Tensor | None = None,
    ) -> CausalLMOutput | torch.Tensor:
        """Run causal language model forward pass (with optional KV caching and FP32 CE loss)."""
        offset = cache.seq_len if cache is not None else 0
        eff_kv_cap = (
            kv_cache_capacity
            if kv_cache_capacity is not None
            else (cache.capacity if cache is not None else None)
        )
        x = self.token_embedding(input_ids) * self.embed_scale
        if self.input_pos is not None:
            x = self.input_pos(x, offset=offset, position_ids=position_ids)
        if self.compute_dtype is not None and x.dtype != self.compute_dtype:
            x = x.to(dtype=self.compute_dtype)
        x = self.embed_dropout(x)

        n_eff = self.cfg.effective_layers
        next_cache = CausalCache.empty(n_eff, capacity=eff_kv_cap) if use_cache else None

        if (self.cfg.n_loops <= 1 and self.cfg.ffn_extra_loops <= 0) or len(self.layers) == 0:
            for idx, layer in enumerate(self.layers):
                self_kv = cache.self_caches[idx] if cache is not None else None
                x, new_self_kv = layer(
                    x,
                    key_padding_mask=key_padding_mask,
                    rope=self.rope,
                    kv_cache=self_kv,
                    use_cache=use_cache,
                    kv_cache_capacity=eff_kv_cap,
                    position_ids=position_ids,
                    attn_mask_override=attn_mask_override,
                )
                if next_cache is not None:
                    next_cache.self_caches[idx] = new_self_kv
        elif len(self.layers) >= 3:
            # 1 + (inner * K) + (inner_ffn * K_ffn) + 1 recursive causal stack
            # Integer indexing avoids ModuleList slicing in forward() for torch.compile safety.
            eff_idx = 0
            self_kv = cache.self_caches[eff_idx] if cache is not None else None
            x, new_self_kv = self.layers[0](
                x,
                key_padding_mask=key_padding_mask,
                rope=self.rope,
                kv_cache=self_kv,
                use_cache=use_cache,
                kv_cache_capacity=eff_kv_cap,
                position_ids=position_ids,
                attn_mask_override=attn_mask_override,
            )
            if next_cache is not None:
                next_cache.self_caches[eff_idx] = new_self_kv
            eff_idx += 1

            n_inner = len(self.layers) - 2
            for pass_idx in range(self.cfg.n_loops):
                for inner_idx in range(n_inner):
                    layer = self.layers[inner_idx + 1]
                    self_kv = cache.self_caches[eff_idx] if cache is not None else None
                    if pass_idx == 0 or self.loop_norms is None:
                        x, new_self_kv = layer(
                            x,
                            key_padding_mask=key_padding_mask,
                            rope=self.rope,
                            kv_cache=self_kv,
                            use_cache=use_cache,
                            kv_cache_capacity=eff_kv_cap,
                            position_ids=position_ids,
                            attn_mask_override=attn_mask_override,
                        )
                    else:
                        pair = self.loop_norms[pass_idx - 1][inner_idx]  # type: ignore[index]
                        x, new_self_kv = layer(
                            x,
                            key_padding_mask=key_padding_mask,
                            rope=self.rope,
                            kv_cache=self_kv,
                            use_cache=use_cache,
                            kv_cache_capacity=eff_kv_cap,
                            position_ids=position_ids,
                            attn_mask_override=attn_mask_override,
                            attn_norm_override=pair[0],  # type: ignore[index]
                            ffn_norm_override=pair[1],  # type: ignore[index]
                        )
                    if next_cache is not None:
                        next_cache.self_caches[eff_idx] = new_self_kv
                    eff_idx += 1

            if self.cfg.ffn_extra_loops > 0 and self.ffn_loop_norms is not None:
                for ffn_pass_idx in range(self.cfg.ffn_extra_loops):
                    for inner_idx in range(n_inner):
                        layer = self.layers[inner_idx + 1]
                        fn_override = self.ffn_loop_norms[ffn_pass_idx][inner_idx]  # type: ignore[index]
                        x = layer.forward_ffn_only(x, ffn_norm_override=fn_override)

            self_kv = cache.self_caches[eff_idx] if cache is not None else None
            x, new_self_kv = self.layers[-1](
                x,
                key_padding_mask=key_padding_mask,
                rope=self.rope,
                kv_cache=self_kv,
                use_cache=use_cache,
                kv_cache_capacity=eff_kv_cap,
                position_ids=position_ids,
                attn_mask_override=attn_mask_override,
            )
            if next_cache is not None:
                next_cache.self_caches[eff_idx] = new_self_kv
        else:
            eff_idx = 0
            for pass_idx in range(self.cfg.n_loops):
                for inner_idx, layer in enumerate(self.layers):
                    self_kv = cache.self_caches[eff_idx] if cache is not None else None
                    if pass_idx == 0 or self.loop_norms is None:
                        x, new_self_kv = layer(
                            x,
                            key_padding_mask=key_padding_mask,
                            rope=self.rope,
                            kv_cache=self_kv,
                            use_cache=use_cache,
                            kv_cache_capacity=eff_kv_cap,
                            position_ids=position_ids,
                            attn_mask_override=attn_mask_override,
                        )
                    else:
                        pair = self.loop_norms[pass_idx - 1][inner_idx]  # type: ignore[index]
                        x, new_self_kv = layer(
                            x,
                            key_padding_mask=key_padding_mask,
                            rope=self.rope,
                            kv_cache=self_kv,
                            use_cache=use_cache,
                            kv_cache_capacity=eff_kv_cap,
                            position_ids=position_ids,
                            attn_mask_override=attn_mask_override,
                            attn_norm_override=pair[0],  # type: ignore[index]
                            ffn_norm_override=pair[1],  # type: ignore[index]
                        )
                    if next_cache is not None:
                        next_cache.self_caches[eff_idx] = new_self_kv
                    eff_idx += 1
            if self.cfg.ffn_extra_loops > 0 and self.ffn_loop_norms is not None:
                for ffn_pass_idx in range(self.cfg.ffn_extra_loops):
                    for inner_idx, layer in enumerate(self.layers):
                        fn_override = self.ffn_loop_norms[ffn_pass_idx][inner_idx]  # type: ignore[index]
                        x = layer.forward_ffn_only(x, ffn_norm_override=fn_override)

        if next_cache is not None:
            next_cache.seq_len = offset + input_ids.size(1)

        if return_pre_norm_hidden:
            return x

        hidden = self.final_norm(x)

        if not return_logits:
            if labels is None:
                return CausalLMOutput(logits=None, loss=None, cache=next_cache)
            if loss_reduction not in ("mean", "none"):
                raise ValueError(
                    f"Unsupported loss_reduction {loss_reduction!r}; expected 'mean' or 'none'."
                )
            flat_hidden = hidden.reshape(-1, hidden.size(-1))
            flat_labels = labels.reshape(-1)
            num_tokens = flat_hidden.size(0)
            chunk_size = (
                num_tokens
                if loss_chunk_tokens <= 0
                else min(num_tokens, int(loss_chunk_tokens))
            )
            if loss_reduction == "mean":
                if num_tokens == 0:
                    zero_loss = (
                        flat_hidden.sum() * 0.0 + self.lm_head.weight.sum() * 0.0
                    ).float()
                    return CausalLMOutput(logits=None, loss=zero_loss, cache=next_cache)
                total_loss: torch.Tensor | None = None
                for start in range(0, num_tokens, chunk_size):
                    end = min(num_tokens, start + chunk_size)
                    chunk_logits = self.lm_head(flat_hidden[start:end]).float()
                    chunk_loss = F.cross_entropy(
                        chunk_logits,
                        flat_labels[start:end],
                        ignore_index=ignore_index,
                        reduction="sum",
                    )
                    total_loss = (
                        chunk_loss if total_loss is None else (total_loss + chunk_loss)
                    )
                assert total_loss is not None
                valid_tokens = (flat_labels != ignore_index).sum().clamp_min(1)
                loss = total_loss / valid_tokens.to(dtype=total_loss.dtype)
                return CausalLMOutput(logits=None, loss=loss, cache=next_cache)

            if num_tokens == 0:
                empty_loss = flat_hidden.sum(dim=-1).float().view_as(labels) * 0.0
                return CausalLMOutput(logits=None, loss=empty_loss, cache=next_cache)
            loss_chunks: list[torch.Tensor] = []
            for start in range(0, num_tokens, chunk_size):
                end = min(num_tokens, start + chunk_size)
                chunk_logits = self.lm_head(flat_hidden[start:end]).float()
                loss_chunks.append(
                    F.cross_entropy(
                        chunk_logits,
                        flat_labels[start:end],
                        ignore_index=ignore_index,
                        reduction="none",
                    )
                )
            loss = torch.cat(loss_chunks, dim=0).view_as(labels)
            return CausalLMOutput(logits=None, loss=loss, cache=next_cache)

        logits = self.lm_head(hidden)

        loss: torch.Tensor | None = None
        if labels is not None:
            if loss_reduction not in ("mean", "none"):
                raise ValueError(
                    f"Unsupported loss_reduction {loss_reduction!r}; expected 'mean' or 'none'."
                )
            flat_loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=ignore_index,
                reduction=loss_reduction,
            )
            loss = flat_loss.view_as(labels) if loss_reduction == "none" else flat_loss

        return CausalLMOutput(logits=logits, loss=loss, cache=next_cache)

    @staticmethod
    def _sample_single_token(
        logits_1d: torch.Tensor,
        *,
        temperature: float,
        top_k: int | None,
        generator: torch.Generator | None,
    ) -> int:
        if temperature <= 0.0 or top_k == 1:
            return int(logits_1d.argmax(dim=-1).item())
        scaled = logits_1d.float() / temperature
        if top_k is not None and top_k > 0:
            k = min(int(top_k), scaled.size(-1))
            top_vals, _ = torch.topk(scaled, k, dim=-1)
            scaled = scaled.masked_fill(scaled < top_vals[..., -1], float("-inf"))
        probs = F.softmax(scaled, dim=-1)
        return int(torch.multinomial(probs, num_samples=1, generator=generator).item())

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int] | torch.Tensor,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int | None = None,
        eos_id: int | None = None,
        seed: int | None = 42,
    ) -> list[int]:
        """Autoregressively decode `max_new_tokens` from `prompt_ids` via KV cache."""
        if temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {temperature}.")

        if isinstance(prompt_ids, torch.Tensor):
            if prompt_ids.ndim == 2:
                if prompt_ids.size(0) != 1:
                    raise ValueError(
                        f"generate() expects batch size 1, got shape {tuple(prompt_ids.shape)}; "
                        "use generate_batch() for multiple prompts."
                    )
                ids = [int(x) for x in prompt_ids[0].tolist()]
            elif prompt_ids.ndim == 1:
                ids = [int(x) for x in prompt_ids.tolist()]
            else:
                raise ValueError(
                    f"prompt_ids tensor must be 1D or 2D (1, T), got {prompt_ids.ndim}D."
                )
        else:
            ids = [int(x) for x in prompt_ids]

        if not ids:
            raise ValueError("prompt_ids must be non-empty.")
        if max_new_tokens <= 0:
            return list(ids)

        was_training = self.training
        if was_training:
            self.eval()

        try:
            device = self.token_embedding.weight.device
            rng: torch.Generator | None = None
            if temperature > 0.0 and seed is not None:
                rng = torch.Generator(device=device)
                rng.manual_seed(int(seed))

            inp = torch.tensor([ids], dtype=torch.long, device=device)
            total_cap = len(ids) + max_new_tokens
            out = self.forward(inp, use_cache=True, kv_cache_capacity=total_cap)
            assert out.logits is not None
            cache = out.cache
            last_logits = out.logits[0, -1, :]

            result = list(ids)
            for step in range(max_new_tokens):
                tok_id = self._sample_single_token(
                    last_logits,
                    temperature=temperature,
                    top_k=top_k,
                    generator=rng,
                )
                if eos_id is not None and tok_id == eos_id:
                    break
                result.append(tok_id)
                if step + 1 >= max_new_tokens:
                    break
                step_inp = torch.tensor([[tok_id]], dtype=torch.long, device=device)
                out = self.forward(step_inp, cache=cache, use_cache=True)
                assert out.logits is not None
                cache = out.cache
                last_logits = out.logits[0, -1, :]

            return result
        finally:
            if was_training:
                self.train()

    def _forward_static_step(
        self,
        step_inp: torch.Tensor,
        pos_vec: torch.Tensor,
        arange_cap: torch.Tensor,
        k_bufs: list[torch.Tensor],
        v_bufs: list[torch.Tensor],
    ) -> torch.Tensor:
        """Pure tensor `T = 1` causal decode step with 100% static shapes for `torch.compile`."""
        attn_mask = (arange_cap <= pos_vec)[None, None, None, :]
        x = self.token_embedding(step_inp) * self.embed_scale
        if self.input_pos is not None:
            if hasattr(self.input_pos, "pe"):
                pe_tbl: torch.Tensor = self.input_pos.pe  # type: ignore[assignment]
                x = x + pe_tbl.index_select(1, pos_vec).to(dtype=x.dtype)
            elif hasattr(self.input_pos, "embedding"):
                emb_mod: nn.Embedding = self.input_pos.embedding  # type: ignore[assignment]
                x = x + emb_mod(pos_vec).unsqueeze(0)
        if self.compute_dtype is not None and x.dtype != self.compute_dtype:
            x = x.to(dtype=self.compute_dtype)

        cos: torch.Tensor | None = None
        sin: torch.Tensor | None = None
        if self.rope is not None:
            cos = self.rope.cos_cached.index_select(2, pos_vec)
            sin = self.rope.sin_cached.index_select(2, pos_vec)

        if (self.cfg.n_loops <= 1 and self.cfg.ffn_extra_loops <= 0) or len(self.layers) == 0:
            for idx, layer in enumerate(self.layers):
                x = layer.forward_static_step(
                    x,
                    cos=cos,
                    sin=sin,
                    attn_mask=attn_mask,
                    k_buf=k_bufs[idx],
                    v_buf=v_bufs[idx],
                    pos_vec=pos_vec,
                )
        elif len(self.layers) >= 3:
            eff_idx = 0
            x = self.layers[0].forward_static_step(
                x,
                cos=cos,
                sin=sin,
                attn_mask=attn_mask,
                k_buf=k_bufs[eff_idx],
                v_buf=v_bufs[eff_idx],
                pos_vec=pos_vec,
            )
            eff_idx += 1

            n_inner = len(self.layers) - 2
            for pass_idx in range(self.cfg.n_loops):
                for inner_idx in range(n_inner):
                    layer = self.layers[inner_idx + 1]
                    if pass_idx == 0 or self.loop_norms is None:
                        x = layer.forward_static_step(
                            x,
                            cos=cos,
                            sin=sin,
                            attn_mask=attn_mask,
                            k_buf=k_bufs[eff_idx],
                            v_buf=v_bufs[eff_idx],
                            pos_vec=pos_vec,
                        )
                    else:
                        pair = self.loop_norms[pass_idx - 1][inner_idx]  # type: ignore[index]
                        x = layer.forward_static_step(
                            x,
                            cos=cos,
                            sin=sin,
                            attn_mask=attn_mask,
                            k_buf=k_bufs[eff_idx],
                            v_buf=v_bufs[eff_idx],
                            pos_vec=pos_vec,
                            attn_norm_override=pair[0],  # type: ignore[index]
                            ffn_norm_override=pair[1],  # type: ignore[index]
                        )
                    eff_idx += 1

            if self.cfg.ffn_extra_loops > 0 and self.ffn_loop_norms is not None:
                for ffn_pass_idx in range(self.cfg.ffn_extra_loops):
                    for inner_idx in range(n_inner):
                        layer = self.layers[inner_idx + 1]
                        fn_override = self.ffn_loop_norms[ffn_pass_idx][inner_idx]  # type: ignore[index]
                        x = layer.forward_ffn_only(x, ffn_norm_override=fn_override)

            x = self.layers[-1].forward_static_step(
                x,
                cos=cos,
                sin=sin,
                attn_mask=attn_mask,
                k_buf=k_bufs[eff_idx],
                v_buf=v_bufs[eff_idx],
                pos_vec=pos_vec,
            )
        else:
            eff_idx = 0
            for pass_idx in range(self.cfg.n_loops):
                for inner_idx, layer in enumerate(self.layers):
                    if pass_idx == 0 or self.loop_norms is None:
                        x = layer.forward_static_step(
                            x,
                            cos=cos,
                            sin=sin,
                            attn_mask=attn_mask,
                            k_buf=k_bufs[eff_idx],
                            v_buf=v_bufs[eff_idx],
                            pos_vec=pos_vec,
                        )
                    else:
                        pair = self.loop_norms[pass_idx - 1][inner_idx]  # type: ignore[index]
                        x = layer.forward_static_step(
                            x,
                            cos=cos,
                            sin=sin,
                            attn_mask=attn_mask,
                            k_buf=k_bufs[eff_idx],
                            v_buf=v_bufs[eff_idx],
                            pos_vec=pos_vec,
                            attn_norm_override=pair[0],  # type: ignore[index]
                            ffn_norm_override=pair[1],  # type: ignore[index]
                        )
                    eff_idx += 1
            if self.cfg.ffn_extra_loops > 0 and self.ffn_loop_norms is not None:
                for ffn_pass_idx in range(self.cfg.ffn_extra_loops):
                    for inner_idx, layer in enumerate(self.layers):
                        fn_override = self.ffn_loop_norms[ffn_pass_idx][inner_idx]  # type: ignore[index]
                        x = layer.forward_ffn_only(x, ffn_norm_override=fn_override)

        hidden = self.final_norm(x)
        return self.lm_head(hidden[:, 0, :])

    def decode_one_token(
        self,
        step_inp: torch.Tensor,
        cache: CausalCache,
        *,
        pos_vec: torch.Tensor,
        arange_cap: torch.Tensor,
        compile_step: bool = False,
    ) -> torch.Tensor:
        """Decode one token (`step_inp` of shape `(B, 1)`) in-place on pre-allocated `CausalCache`."""
        cur_pos = cache.seq_len
        cap = int(arange_cap.size(0))
        if self.rope is not None and cap > self.rope.max_seq_len:
            self.rope._build_cache(max(cap, self.rope.max_seq_len * 2))
        if self.input_pos is not None and hasattr(self.input_pos, "pe"):
            pe_cur: torch.Tensor = self.input_pos.pe  # type: ignore[assignment]
            if cap > pe_cur.size(1):
                self.input_pos.pe = self.input_pos._make_table(  # type: ignore[attr-defined]
                    max(cap, pe_cur.size(1) * 2),
                    self.cfg.d_model,
                    step_inp.device,
                )

        k_bufs: list[torch.Tensor] = []
        v_bufs: list[torch.Tensor] = []
        need_non_inf_clone = not torch.is_inference_mode_enabled()
        for kv in cache.self_caches:
            assert kv is not None and kv._k_buf is not None and kv._v_buf is not None
            if need_non_inf_clone and kv._k_buf.is_inference():
                kv._k_buf = kv._k_buf.clone()
                kv._v_buf = kv._v_buf.clone()
            k_bufs.append(kv._k_buf)
            v_bufs.append(kv._v_buf)

        pos_vec.fill_(cur_pos)
        if compile_step:
            fn = self.__dict__.get("_compiled_static_step_fn")
            if fn is None:
                torch._dynamo.config.cache_size_limit = max(
                    64, torch._dynamo.config.cache_size_limit
                )
                fn = torch.compile(self._forward_static_step, dynamic=False)
                self.__dict__["_compiled_static_step_fn"] = fn
            logits_2d: torch.Tensor = fn(step_inp, pos_vec, arange_cap, k_bufs, v_bufs)
        else:
            logits_2d = self._forward_static_step(
                step_inp, pos_vec, arange_cap, k_bufs, v_bufs
            )
        cache.advance_static_views(cur_pos + 1)
        return logits_2d

    @torch.no_grad()
    def generate_batch(
        self,
        prompts: list[list[int]],
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int | None = None,
        eos_id: int | None = None,
        seed: int | None = 42,
    ) -> list[list[int]]:
        """Decode a batch of variable-length prompts via KV-cached generation.

        For small ragged prompt lists (`<= 32` prompts of unequal lengths, e.g. inline canary
        suites), loops `generate()` directly for 0-ulp bit-exactness with single-prompt calls.
        For homogeneous batches (e.g. `[prompt] * k` pass@k sampling) or larger ragged batches,
        runs prefix-aligned batched KV-cache generation (`(B, L_min)` prefill + `(B, 1)` steps),
        preserving exact causal token positions across RoPE, sinusoidal, and learned encodings.
        """
        if temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {temperature}.")
        if not prompts:
            return []

        cleaned_prompts = [[int(x) for x in p] for p in prompts]
        if any(len(p) == 0 for p in cleaned_prompts):
            raise ValueError("Every prompt in `prompts` must be non-empty.")
        if max_new_tokens <= 0:
            return [list(p) for p in cleaned_prompts]

        lengths = [len(p) for p in cleaned_prompts]
        min_prompt_len = min(lengths)
        max_prompt_len = max(lengths)
        is_ragged = min_prompt_len != max_prompt_len

        if len(cleaned_prompts) == 1 or (is_ragged and len(cleaned_prompts) <= 32):
            return [
                self.generate(
                    p,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    eos_id=eos_id,
                    seed=(None if seed is None else int(seed) + idx),
                )
                for idx, p in enumerate(cleaned_prompts)
            ]

        was_training = self.training
        if was_training:
            self.eval()

        try:
            bsz = len(cleaned_prompts)
            device = self.token_embedding.weight.device
            rngs: list[torch.Generator | None]
            if temperature > 0.0 and seed is not None:
                rngs = []
                for idx in range(bsz):
                    g = torch.Generator(device=device)
                    g.manual_seed(int(seed) + idx)
                    rngs.append(g)
            else:
                rngs = [None] * bsz

            results: list[list[int]] = [list(p) for p in cleaned_prompts]
            max_total_len = max(l + max_new_tokens for l in lengths)

            prefill = torch.tensor(
                [p[:min_prompt_len] for p in cleaned_prompts],
                dtype=torch.long,
                device=device,
            )
            out = self.forward(prefill, use_cache=True, kv_cache_capacity=max_total_len)
            assert out.logits is not None
            cache = out.cache
            last_logits = out.logits[:, -1, :]
            active_rows = list(range(bsz))

            for pos in range(min_prompt_len, max_total_len):
                keep_slots: list[int] = []
                next_active_rows: list[int] = []
                next_col: list[int] = []

                for slot_i, b in enumerate(active_rows):
                    if pos < lengths[b]:
                        keep_slots.append(slot_i)
                        next_active_rows.append(b)
                        next_col.append(cleaned_prompts[b][pos])
                    elif pos - lengths[b] < max_new_tokens:
                        tok_id = self._sample_single_token(
                            last_logits[slot_i],
                            temperature=temperature,
                            top_k=top_k,
                            generator=rngs[b],
                        )
                        if eos_id is not None and tok_id == eos_id:
                            continue
                        results[b].append(tok_id)
                        if len(results[b]) - lengths[b] < max_new_tokens:
                            keep_slots.append(slot_i)
                            next_active_rows.append(b)
                            next_col.append(tok_id)

                if not keep_slots or (pos + 1 >= max_total_len):
                    break

                if len(keep_slots) < len(active_rows) and cache is not None:
                    keep_idx = torch.tensor(keep_slots, dtype=torch.long, device=device)
                    cache = cache.reorder_beams(keep_idx)
                active_rows = next_active_rows

                step_inp = torch.tensor(next_col, dtype=torch.long, device=device).unsqueeze(1)
                out = self.forward(step_inp, cache=cache, use_cache=True)
                assert out.logits is not None
                cache = out.cache
                last_logits = out.logits[:, -1, :]

            return results
        finally:
            if was_training:
                self.train()

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Return unique parameter count (respecting tied weights via `parameters()`)."""
        return sum(
            p.numel() for p in self.parameters() if (not trainable_only or p.requires_grad)
        )

    def parameter_breakdown(self) -> dict[str, int]:
        """Group unique parameter counts by component, plus `circuit_2d` (2D Muon matrices)."""
        embeddings_and_head = 0
        attention = 0
        ffn = 0
        norms = 0
        circuit_2d = 0

        for name, param in self.named_parameters():
            n = param.numel()
            if "embedding" in name or "lm_head" in name:
                embeddings_and_head += n
            elif "norm" in name:
                norms += n
            elif "self_attn" in name:
                attention += n
                if param.ndim == 2:
                    circuit_2d += n
            elif "ffn" in name:
                ffn += n
                if param.ndim == 2:
                    circuit_2d += n
            else:
                embeddings_and_head += n

        total = embeddings_and_head + attention + ffn + norms
        return {
            "embeddings_and_head": embeddings_and_head,
            "attention": attention,
            "ffn": ffn,
            "norms": norms,
            "circuit_2d": circuit_2d,
            "total": total,
        }

    def estimate_flops_per_token(self, seq_len: int | None = None) -> float:
        """Estimate forward + backward FLOPs/token (`6 * effective_matmul_params + 12 * L_eff * H * D_h * T`)."""
        t_len = int(self.cfg.max_seq_len if seq_len is None else seq_len)
        eff_layers = self.cfg.effective_layers

        if len(self.layers) == 0:
            layer_matmul_params = 0
        elif self.cfg.n_loops <= 1 and self.cfg.ffn_extra_loops <= 0:
            layer_matmul_params = sum(
                m.weight.numel()
                for layer in self.layers
                for m in layer.modules()
                if isinstance(m, nn.Linear)
            )
        elif len(self.layers) >= 3:
            prelude = sum(
                m.weight.numel() for m in self.layers[0].modules() if isinstance(m, nn.Linear)
            )
            coda = sum(
                m.weight.numel() for m in self.layers[-1].modules() if isinstance(m, nn.Linear)
            )
            inner = sum(
                m.weight.numel()
                for idx in range(1, len(self.layers) - 1)
                for m in self.layers[idx].modules()
                if isinstance(m, nn.Linear)
            )
            inner_ffn = sum(
                m.weight.numel()
                for idx in range(1, len(self.layers) - 1)
                for m in self.layers[idx].ffn.modules()
                if isinstance(m, nn.Linear)
            )
            layer_matmul_params = (
                prelude
                + self.cfg.n_loops * inner
                + self.cfg.ffn_extra_loops * inner_ffn
                + coda
            )
        else:
            inner = sum(
                m.weight.numel()
                for layer in self.layers
                for m in layer.modules()
                if isinstance(m, nn.Linear)
            )
            inner_ffn = sum(
                m.weight.numel()
                for layer in self.layers
                for m in layer.ffn.modules()
                if isinstance(m, nn.Linear)
            )
            layer_matmul_params = (
                self.cfg.n_loops * inner + self.cfg.ffn_extra_loops * inner_ffn
            )

        effective_matmul_params = layer_matmul_params + self.lm_head.weight.numel()
        attn_flops = 12 * eff_layers * self.cfg.n_heads * self.cfg.head_dim * t_len
        return float(6 * effective_matmul_params + attn_flops)

    @torch.no_grad()
    def loop_gain_profile(self) -> list[float]:
        """Return `[Pass1_mean_gain, Pass2_mean_gain, ...]` across inner layers' 1D norm weights."""
        inner_indices = (
            range(1, len(self.layers) - 1) if len(self.layers) >= 3 else range(len(self.layers))
        )
        pass1_means: list[float] = []
        for idx in inner_indices:
            layer = self.layers[idx]
            for norm_mod in (layer.self_attn_norm, layer.ffn_norm):
                w = getattr(norm_mod, "weight", None)
                if isinstance(w, torch.Tensor):
                    pass1_means.append(float(w.detach().float().mean().item()))
        gains = [sum(pass1_means) / max(1, len(pass1_means))]

        if self.cfg.n_loops > 1 and self.loop_norms is not None:
            for pass_idx in range(self.cfg.n_loops - 1):
                pass_k_means: list[float] = []
                for pair in self.loop_norms[pass_idx]:  # type: ignore[attr-defined]
                    for norm_mod in pair:
                        w = getattr(norm_mod, "weight", None)
                        if isinstance(w, torch.Tensor):
                            pass_k_means.append(float(w.detach().float().mean().item()))
                gains.append(sum(pass_k_means) / max(1, len(pass_k_means)))

        if self.cfg.ffn_extra_loops > 0 and self.ffn_loop_norms is not None:
            for ffn_pass_idx in range(self.cfg.ffn_extra_loops):
                ffn_k_means: list[float] = []
                for norm_mod in self.ffn_loop_norms[ffn_pass_idx]:  # type: ignore[attr-defined]
                    w = getattr(norm_mod, "weight", None)
                    if isinstance(w, torch.Tensor):
                        ffn_k_means.append(float(w.detach().float().mean().item()))
                gains.append(sum(ffn_k_means) / max(1, len(ffn_k_means)))

        return gains
