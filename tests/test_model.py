"""Unit tests for the modular ~60M Encoder-Decoder Transformer architecture."""

import math

import pytest
import torch

from polyglot.config import ModelConfig
from polyglot.model import Seq2SeqTransformer


def test_default_60m_parameter_count() -> None:
    """Default ModelConfig should construct our ~60.31M parameter flagship Transformer."""
    cfg = ModelConfig()
    model = Seq2SeqTransformer(cfg)
    total = model.count_parameters()
    breakdown = model.parameter_breakdown()
    assert total == 60_309_504
    assert breakdown["total"] == total
    # 51.9M parameters live inside attention & FFN weight matrices (86.1% of model)
    matrix_params = (
        breakdown["encoder_attention"]
        + breakdown["encoder_ffn"]
        + breakdown["decoder_self_attention"]
        + breakdown["decoder_cross_attention"]
        + breakdown["decoder_ffn"]
    )
    assert matrix_params == 51_904_512


def test_looped_encoder_untied_norms_forward_backward() -> None:
    """Looped Encoder `1 + (4x2) + 1` should add +4,096 untied RMSNorm params with active gradients."""
    base_model = Seq2SeqTransformer(ModelConfig())
    loop_cfg = ModelConfig(encoder_loops=2)
    loop_model = Seq2SeqTransformer(loop_cfg)
    assert loop_cfg.effective_encoder_layers == 10
    assert loop_model.count_parameters() == 60_313_600
    assert (
        loop_model.parameter_breakdown()["norms"] - base_model.parameter_breakdown()["norms"]
        == 4_096
    )

    small_cfg = ModelConfig(
        vocab_size=128,
        d_model=64,
        n_heads=4,
        n_encoder_layers=4,
        encoder_loops=2,
        n_decoder_layers=2,
        d_ff=128,
        dropout=0.0,
    )
    assert small_cfg.effective_encoder_layers == 6
    small_model = Seq2SeqTransformer(small_cfg, pad_id=0)
    src = torch.tensor([[4, 12, 19, 3, 0], [5, 8, 3, 0, 0]])
    tgt = torch.tensor([[2, 31, 44, 11], [2, 15, 3, 0]])
    labels = torch.tensor([[31, 44, 11, 3], [15, 3, 0, 0]])
    out = small_model(src, tgt, labels=labels)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    assert small_model.encoder_loop_norms is not None
    loop_grads = [
        p.grad.norm().item()
        for p in small_model.encoder_loop_norms.parameters()
        if p.grad is not None
    ]
    assert len(loop_grads) == 4 and all(g > 0.0 and math.isfinite(g) for g in loop_grads)


def test_looped_decoder_untied_norms_and_kv_cache() -> None:
    """Looped Decoder `1 + (4x2) + 1` adds +6,144 untied RMSNorm params and preserves exact KV-cache equivalence."""
    base_model = Seq2SeqTransformer(ModelConfig(encoder_loops=2))
    biloop_cfg = ModelConfig(encoder_loops=2, decoder_loops=2)
    biloop_model = Seq2SeqTransformer(biloop_cfg)
    assert biloop_cfg.effective_encoder_layers == 10
    assert biloop_cfg.effective_decoder_layers == 10
    assert biloop_model.count_parameters() == 60_319_744
    breakdown = biloop_model.parameter_breakdown()
    assert breakdown["norms"] - base_model.parameter_breakdown()["norms"] == 6_144
    matrix_params = (
        breakdown["encoder_attention"]
        + breakdown["encoder_ffn"]
        + breakdown["decoder_self_attention"]
        + breakdown["decoder_cross_attention"]
        + breakdown["decoder_ffn"]
    )
    assert matrix_params == 51_904_512

    torch.manual_seed(7)
    small_cfg = ModelConfig(
        vocab_size=128,
        d_model=64,
        n_heads=4,
        n_encoder_layers=4,
        encoder_loops=2,
        n_decoder_layers=4,
        decoder_loops=2,
        d_ff=128,
        dropout=0.0,
    )
    assert small_cfg.effective_decoder_layers == 6
    small_model = Seq2SeqTransformer(small_cfg, pad_id=0)
    src = torch.tensor([[4, 12, 19, 3, 0], [5, 8, 3, 0, 0]])
    tgt = torch.tensor([[2, 31, 44, 11], [2, 15, 3, 0]])
    labels = torch.tensor([[31, 44, 11, 3], [15, 3, 0, 0]])
    out = small_model(src, tgt, labels=labels)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    assert small_model.decoder_loop_norms is not None
    dec_grads = [
        p.grad.norm().item()
        for p in small_model.decoder_loop_norms.parameters()
        if p.grad is not None
    ]
    assert len(dec_grads) == 6 and all(g > 0.0 and math.isfinite(g) for g in dec_grads)

    # Verify step-by-step incremental KV-cached decode matches full-sequence decode across all 6 effective decoder steps
    small_model.eval()
    src_mask = src.ne(0)
    with torch.no_grad():
        enc_out = small_model.encode(src, src_mask=src_mask)
        full_logits, _ = small_model.decode(tgt, enc_out, src_mask=src_mask, use_cache=False)
        step_logits = []
        cache = None
        for t in range(tgt.size(1)):
            tok_logits, cache = small_model.decode(
                tgt[:, t : t + 1],
                enc_out,
                src_mask=src_mask,
                cache=cache,
                use_cache=True,
            )
            step_logits.append(tok_logits)
        cached_logits = torch.cat(step_logits, dim=1)
        assert cache is not None and len(cache.self_caches) == 6
    torch.testing.assert_close(full_logits, cached_logits, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("ffn_type", ["swiglu", "gelu", "relu"])
@pytest.mark.parametrize("norm_type", ["rmsnorm", "layernorm"])
@pytest.mark.parametrize("pos_encoding", ["rope", "sinusoidal", "learned"])
def test_modular_architecture_variants_forward_backward(
    ffn_type: str,
    norm_type: str,
    pos_encoding: str,
) -> None:
    cfg = ModelConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,  # Also exercises Grouped-Query Attention (GQA)
        n_encoder_layers=2,
        n_decoder_layers=2,
        d_ff=128,
        ffn_type=ffn_type,  # type: ignore[arg-type]
        norm_type=norm_type,  # type: ignore[arg-type]
        pos_encoding=pos_encoding,  # type: ignore[arg-type]
        dropout=0.0,
    )
    model = Seq2SeqTransformer(cfg, pad_id=0)
    src = torch.tensor([[4, 12, 19, 3, 0], [5, 8, 3, 0, 0]])
    tgt = torch.tensor([[2, 31, 44, 11], [2, 15, 3, 0]])
    labels = torch.tensor([[31, 44, 11, 3], [15, 3, 0, 0]])

    out = model(src, tgt, labels=labels, label_smoothing=0.1)
    assert out.logits.shape == (2, 4, 256)
    assert out.loss is not None and torch.isfinite(out.loss)
    # Initial cross-entropy loss should sit cleanly near ln(vocab_size) ≈ 5.55
    assert 4.0 < out.loss.item() < 7.5

    out.loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(math.isfinite(g) for g in grad_norms)


@pytest.mark.parametrize("pos_encoding", ["rope", "sinusoidal", "learned"])
def test_kv_cache_matches_full_sequence_decode(pos_encoding: str) -> None:
    """Step-by-step incremental decoding with KV cache must match full-prefix decoding."""
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=128,
        d_model=64,
        n_heads=4,
        n_encoder_layers=2,
        n_decoder_layers=2,
        d_ff=128,
        pos_encoding=pos_encoding,  # type: ignore[arg-type]
        dropout=0.0,
    )
    model = Seq2SeqTransformer(cfg, pad_id=0).eval()
    src = torch.tensor([[4, 10, 20, 30, 3, 0], [5, 7, 9, 3, 0, 0]])
    src_mask = src.ne(0)
    tgt = torch.tensor([[2, 14, 25, 36, 47], [2, 19, 28, 37, 46]])

    with torch.no_grad():
        enc_out = model.encode(src, src_mask=src_mask)
        full_logits, _ = model.decode(tgt, enc_out, src_mask=src_mask, use_cache=False)

        step_logits = []
        cache = None
        for t in range(tgt.size(1)):
            tok_logits, cache = model.decode(
                tgt[:, t : t + 1],
                enc_out,
                src_mask=src_mask,
                cache=cache,
                use_cache=True,
            )
            step_logits.append(tok_logits)
        cached_logits = torch.cat(step_logits, dim=1)

    torch.testing.assert_close(full_logits, cached_logits, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for BF16 GPU test")
def test_cuda_bf16_forward_pass_on_best_gpu() -> None:
    """Verify the full 60.3M model executes a BF16 forward+backward pass on RTX 5090."""
    best_idx = max(
        range(torch.cuda.device_count()),
        key=lambda i: (
            torch.cuda.get_device_capability(i),
            torch.cuda.get_device_properties(i).total_memory,
        ),
    )
    device = torch.device(f"cuda:{best_idx}")
    cfg = ModelConfig()
    model = Seq2SeqTransformer(cfg).to(device)
    src = torch.randint(1, cfg.vocab_size, (4, 32), device=device)
    tgt = torch.randint(1, cfg.vocab_size, (4, 32), device=device)
    labels = torch.randint(1, cfg.vocab_size, (4, 32), device=device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(src, tgt, labels=labels)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
