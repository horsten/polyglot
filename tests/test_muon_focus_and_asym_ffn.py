"""Comprehensive CPU unit tests for Probe A (`muon_focus_sampling`) and Probe B (Asymmetric FFN).

Covers:
  1. Exact `torch.equal` bit-parity when `muon_focus_sampling=False` and asymmetric FFN overrides
     are `None` (including `return_pre_norm_hidden=False` vs `True` + eager readout).
  2. Zero-copy top-2 rival margin math, `ignore_index` handling, all-pad batches, mean-1.0 valid
     normalization, warmup blend `rho`, and config/trainer validation guards.
  3. Exact `float32` gradient verification (`atol=1e-5, rtol=1e-5`) on both `Seq2SeqTransformer`
     and `CausalTransformer` across BOTH untied and tied embeddings (plus label smoothing and
     looped cores): readout `decoder_norm`/`final_norm` & untied `lm_head` match unweighted
     `L_unif.backward()`, every 2D trunk matrix matches focus-weighted `L_focus.backward()`, and
     tied embedding matches `grad_readout_unif + grad_input_focus`.
  4. Full 2-step CPU smoke tests of `Trainer` and `LLMTrainer` with `muon_focus_sampling=True` and
     `optim.muon_equipartition=True`, verifying `focus_knife_frac` / `focus_w_max` telemetry and
     `"Muon-Focus"` reporting badges.
  5. Exact `60,313,600` iso-parameter verification for Probe B (`6E-6D, d_model=512,
     encoder_loops=2, encoder_ffn_type='swiglu', encoder_d_ff=1792, decoder_ffn_type='relu_sq',
     decoder_d_ff=2688`), `AsymFFN(E:swiglu-1792, D:relu_sq-2688)` badge rendering, and checkpoint
     save/load round-trip.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn.functional as F
from rich.console import Console

from polyglot.checkpoint import load_checkpoint, save_checkpoint
from polyglot.config import (
    DataConfig,
    ModelConfig,
    OptimConfig,
    PolyglotConfig,
    TrainingConfig,
)
from polyglot.hardware import seed_everything
from polyglot.llm.config import (
    LLMDataConfig,
    LLMModelConfig,
    LLMTrainingConfig,
    PolyglotLLMConfig,
)
from polyglot.llm.reporting import _describe_llm_optimizer, extract_llm_feature_tags
from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.llm.trainer import LLMTrainer
from polyglot.model import Seq2SeqTransformer, StandardFFN, SwiGLUFFN
from polyglot.model.causal import CausalTransformer
from polyglot.reporting import _describe_optimizer, _extract_run_feature_tags
from polyglot.tokenizer import PolyglotTokenizer
from polyglot.training import (
    Trainer,
    compute_focus_blend_rho,
    compute_knife_edge_focus_weights,
    forward_split_readout_loss,
)

MINI_PAIRS = [
    ("Godmorgen København!", "Good morning Copenhagen!"),
    ("Hvordan har du det i dag?", "How are you doing today?"),
    ("Jeg elsker at kode i PyTorch.", "I love coding in PyTorch."),
    ("Rødgrød med fløde smager godt.", "Red berry pudding with cream tastes good."),
    ("Tak for hjælpen min ven.", "Thanks for the help my friend."),
]


# ---------------------------------------------------------------------------
# 1. Exact `torch.equal` Bit-Parity When Disabled
# ---------------------------------------------------------------------------


def test_disabled_defaults_bit_parity_seq2seq_and_causal() -> None:
    """When features are disabled (`False` / `None`), weights, logits, and grads are bit-identical."""
    # Seq2Seq symmetric default vs explicit symmetric fields & pre-norm hidden split
    seed_everything(1234)
    m_default = Seq2SeqTransformer(
        ModelConfig(
            vocab_size=128,
            d_model=64,
            n_heads=4,
            n_encoder_layers=3,
            n_decoder_layers=3,
            encoder_loops=2,
            d_ff=128,
            ffn_type="swiglu",
            dropout=0.0,
        ),
        pad_id=0,
    )
    seed_everything(1234)
    m_explicit = Seq2SeqTransformer(
        ModelConfig(
            vocab_size=128,
            d_model=64,
            n_heads=4,
            n_encoder_layers=3,
            n_decoder_layers=3,
            encoder_loops=2,
            d_ff=128,
            ffn_type="swiglu",
            encoder_ffn_type=None,
            decoder_ffn_type=None,
            encoder_d_ff=None,
            decoder_d_ff=None,
            dropout=0.0,
        ),
        pad_id=0,
    )

    for (k1, p1), (k2, p2) in zip(
        m_default.named_parameters(), m_explicit.named_parameters(), strict=True
    ):
        assert k1 == k2
        assert torch.equal(p1, p2)

    src = torch.tensor([[4, 9, 15, 21, 0, 0], [7, 11, 13, 17, 19, 23]], dtype=torch.long)
    tgt = torch.tensor([[1, 5, 10, 12, 0], [1, 6, 8, 14, 18]], dtype=torch.long)
    lbl = torch.tensor([[5, 10, 12, 2, 0], [6, 8, 14, 18, 2]], dtype=torch.long)

    out_def = m_default(src, tgt, labels=lbl, label_smoothing=0.1)
    out_exp = m_explicit(src, tgt, labels=lbl, label_smoothing=0.1)
    assert out_def.loss is not None and out_exp.loss is not None
    assert torch.equal(out_def.logits, out_exp.logits)
    assert torch.equal(out_def.loss, out_exp.loss)

    x_trunk_s2s = m_default(src, tgt, return_pre_norm_hidden=True)
    eager_logits_s2s = m_default.lm_head(m_default.decoder_norm(x_trunk_s2s))
    assert torch.equal(out_def.logits, eager_logits_s2s)

    out_def.loss.backward()
    out_exp.loss.backward()
    for (_, p1), (_, p2) in zip(
        m_default.named_parameters(), m_explicit.named_parameters(), strict=True
    ):
        assert p1.grad is not None and p2.grad is not None
        assert torch.equal(p1.grad, p2.grad)

    # CausalTransformer pre-norm hidden exact bit-parity
    seed_everything(5678)
    causal = CausalTransformer(
        LLMModelConfig(
            vocab_size=128,
            d_model=64,
            n_heads=4,
            n_layers=4,
            n_loops=2,
            d_ff=128,
            ffn_type="relu_sq",
            max_seq_len=32,
            dropout=0.0,
        )
    )
    inp = torch.randint(0, 128, (2, 12))
    out_c = causal(inp)
    assert out_c.logits is not None
    x_trunk_c = causal(inp, return_pre_norm_hidden=True)
    eager_logits_c = causal.lm_head(causal.final_norm(x_trunk_c))
    assert torch.equal(out_c.logits, eager_logits_c)


# ---------------------------------------------------------------------------
# 2. Knife-Edge Top-2 Margin Helper & Config Validation
# ---------------------------------------------------------------------------


def test_knife_edge_focus_weights_math_and_edge_cases() -> None:
    """Verify zero-copy top-2 rival margin against brute-force masking, ties, padding, and blend."""
    torch.manual_seed(99)
    bsz, seq_len, vocab = 3, 7, 19
    ignore_idx = 0
    logits = torch.randn(bsz, seq_len, vocab, dtype=torch.float32) * 2.5
    targets = torch.randint(1, vocab, (bsz, seq_len))
    # Inject exact top-1 tie on (0, 0) and padding on last tokens
    targets[0, 0] = 5
    logits[0, 0, :] = -3.0
    logits[0, 0, 5] = 4.25
    logits[0, 0, 11] = 4.25  # Tied rival!
    targets[0, -2:] = ignore_idx
    targets[2, -1] = ignore_idx

    easy_floor = 0.30
    boost = 2.20
    m0 = 0.25
    width = 1.50
    outlier_floor = 0.50

    w, stats = compute_knife_edge_focus_weights(
        logits,
        targets,
        ignore_index=ignore_idx,
        easy_floor=easy_floor,
        boost=boost,
        margin_center=m0,
        margin_width=width,
        outlier_floor=outlier_floor,
        blend_rho=1.0,
    )
    assert w.shape == targets.shape
    valid = targets.ne(ignore_idx)
    assert torch.all(w[~valid] == 0.0)
    assert torch.allclose(w[valid].mean(), torch.tensor(1.0), atol=1e-6, rtol=1e-6)

    # Brute-force reference margin via cloned -inf masking
    ref_margins = []
    for b in range(bsz):
        for t in range(seq_len):
            y = int(targets[b, t].item())
            if y == ignore_idx:
                continue
            row = logits[b, t].clone()
            z_true = float(row[y].item())
            row[y] = float("-inf")
            z_rival = float(row.max().item())
            ref_margins.append(z_true - z_rival)
    m_ref = torch.tensor(ref_margins, dtype=torch.float32)
    # Tied top-1 position (0, 0) must have exact margin 0.0
    assert float(m_ref[0].item()) == 0.0

    w_pos_ref = easy_floor + (boost - easy_floor) * torch.exp(-0.5 * ((m_ref - m0) / width).square())
    w_neg_ref = outlier_floor + (boost - outlier_floor) * torch.exp(
        -0.5 * ((m_ref - m0) / (2.0 * width)).square()
    )
    w_raw_ref = torch.where(m_ref >= m0, w_pos_ref, w_neg_ref)
    w_norm_ref = w_raw_ref * (w_raw_ref.numel() / w_raw_ref.sum())
    assert torch.allclose(w[valid], w_norm_ref, atol=1e-6, rtol=1e-6)

    expected_knife = float((m_ref.abs() <= 1.5).float().mean().item())
    assert stats.knife_frac == pytest.approx(expected_knife, abs=1e-6)
    assert stats.w_max == pytest.approx(float(w_norm_ref.max().item()), abs=1e-6)

    # Blend rho = 0.0 -> uniform 1.0 on valid tokens, 0.0 on ignore_index
    w_rho0, stats_rho0 = compute_knife_edge_focus_weights(
        logits, targets, ignore_index=ignore_idx, blend_rho=0.0
    )
    assert torch.equal(w_rho0[valid], torch.ones_like(w_rho0[valid]))
    assert torch.equal(w_rho0[~valid], torch.zeros_like(w_rho0[~valid]))
    assert stats_rho0.w_max == pytest.approx(1.0, abs=1e-6)

    # Blend rho = 0.4 -> linear interpolation preserving mean 1.0
    w_rho04, _ = compute_knife_edge_focus_weights(
        logits, targets, ignore_index=ignore_idx, blend_rho=0.4
    )
    assert torch.allclose(w_rho04[valid], 0.6 + 0.4 * w_norm_ref, atol=1e-6)
    assert torch.allclose(w_rho04[valid].mean(), torch.tensor(1.0), atol=1e-6)

    # All-pad batch -> all zeros, (0.0, 0.0) stats
    all_pad = torch.full((2, 4), ignore_idx, dtype=torch.long)
    w_empty, st_empty = compute_knife_edge_focus_weights(
        logits[:2, :4], all_pad, ignore_index=ignore_idx
    )
    assert torch.equal(w_empty, torch.zeros_like(all_pad, dtype=torch.float32))
    assert st_empty == (0.0, 0.0)

    # Warmup ramp helper
    assert compute_focus_blend_rho(0, 0) == 1.0
    assert compute_focus_blend_rho(0, 3000) == 0.0
    assert compute_focus_blend_rho(1500, 3000) == pytest.approx(0.5)
    assert compute_focus_blend_rho(4500, 3000) == 1.0


def test_config_validation_for_focus_sampling_and_asym_ffn() -> None:
    """Validate `__post_init__` bounds and CLI `--set` overrides for both new features."""
    with pytest.raises(ValueError, match="muon_focus_margin_width"):
        TrainingConfig(muon_focus_margin_width=0.0)
    with pytest.raises(ValueError, match="muon_focus_easy_floor"):
        TrainingConfig(muon_focus_easy_floor=-0.1)
    with pytest.raises(ValueError, match="muon_focus_boost"):
        LLMTrainingConfig(muon_focus_boost=0.0)
    with pytest.raises(ValueError, match="muon_focus_outlier_floor"):
        LLMTrainingConfig(muon_focus_outlier_floor=0.0)
    with pytest.raises(ValueError, match="muon_focus_warmup_steps"):
        LLMTrainingConfig(muon_focus_warmup_steps=-1)

    with pytest.raises(ValueError, match="encoder_ffn_type"):
        ModelConfig(encoder_ffn_type="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="decoder_ffn_type"):
        ModelConfig(decoder_ffn_type="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="encoder_d_ff"):
        ModelConfig(encoder_d_ff=0)
    with pytest.raises(ValueError, match="decoder_d_ff"):
        ModelConfig(decoder_d_ff=-16)

    overridden = PolyglotConfig().apply_overrides(
        [
            "model.encoder_ffn_type=swiglu",
            "model.encoder_d_ff=1792",
            "model.decoder_ffn_type=relu_sq",
            "model.decoder_d_ff=2688",
            "training.muon_focus_sampling=true",
            "training.muon_focus_warmup_steps=1500",
        ]
    )
    assert overridden.model.effective_encoder_ffn_type == "swiglu"
    assert overridden.model.effective_decoder_ffn_type == "relu_sq"
    assert overridden.model.effective_encoder_d_ff == 1792
    assert overridden.model.effective_decoder_d_ff == 2688
    assert overridden.training.muon_focus_sampling is True
    assert overridden.training.muon_focus_warmup_steps == 1500


# ---------------------------------------------------------------------------
# 3. Exact FP32 Split-Readout Gradient Verification (Seq2Seq & Causal, Tied & Untied)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tie_embeddings", [False, True])
@pytest.mark.parametrize("label_smoothing", [0.0, 0.1])
def test_seq2seq_split_readout_exact_gradients(
    tie_embeddings: bool,
    label_smoothing: float,
) -> None:
    """Prove `Seq2SeqTransformer` readout gets `grad L_unif`, trunk gets `grad L_focus`,
    and tied `shared_embedding` gets `grad_readout_unif + grad_input_focus` (`1e-5` FP32).
    """
    seed_everything(2026)
    pad_id = 0
    cfg = ModelConfig(
        vocab_size=96,
        d_model=64,
        n_heads=4,
        n_encoder_layers=3,
        n_decoder_layers=3,
        encoder_loops=2,
        d_ff=128,
        encoder_ffn_type="swiglu",
        encoder_d_ff=128,
        decoder_ffn_type="relu_sq",
        decoder_d_ff=192,
        dropout=0.0,
        tie_embeddings=tie_embeddings,
    )
    model_split = Seq2SeqTransformer(cfg, pad_id=pad_id)
    model_unif = copy.deepcopy(model_split)
    model_focus = copy.deepcopy(model_split)

    src_ids = torch.tensor([[3, 14, 25, 36, 47, 0], [8, 19, 30, 41, 52, 63]], dtype=torch.long)
    tgt_ids = torch.tensor([[1, 5, 16, 27, 38, 0], [1, 9, 20, 31, 42, 53]], dtype=torch.long)
    labels = torch.tensor([[5, 16, 27, 38, 2, 0], [9, 20, 31, 42, 53, 2]], dtype=torch.long)

    # 1. Split-readout forward + backward
    x_trunk = model_split(src_ids, tgt_ids, return_pre_norm_hidden=True)
    unif_loss, _logits, w_focus, _stats = forward_split_readout_loss(
        x_trunk,
        labels,
        norm_module=model_split.decoder_norm,
        lm_head=model_split.lm_head,
        ignore_index=pad_id,
        label_smoothing=label_smoothing,
        blend_rho=0.85,
    )
    unif_loss.backward()

    # 2. Pure unweighted reference L_unif.backward()
    out_unif = model_unif(src_ids, tgt_ids, labels=labels, label_smoothing=label_smoothing)
    assert out_unif.loss is not None
    assert torch.allclose(unif_loss, out_unif.loss, atol=1e-6, rtol=1e-6)
    out_unif.loss.backward()

    # 3. Pure focus-weighted reference L_focus.backward()
    out_focus = model_focus(src_ids, tgt_ids)
    valid_count = labels.ne(pad_id).sum().clamp_min(1).to(torch.float32)
    per_tok_ce = F.cross_entropy(
        out_focus.logits.reshape(-1, cfg.vocab_size),
        labels.reshape(-1),
        ignore_index=pad_id,
        label_smoothing=label_smoothing,
        reduction="none",
    ).view_as(labels)
    focus_loss = (per_tok_ce * w_focus).sum() / valid_count
    focus_loss.backward()

    grads_split = {n: p.grad for n, p in model_split.named_parameters()}
    grads_unif = {n: p.grad for n, p in model_unif.named_parameters()}
    grads_focus = {n: p.grad for n, p in model_focus.named_parameters()}

    # A. `decoder_norm.weight.grad` MUST equal pure unweighted `L_unif` (and differ from `L_focus`)
    dn_split = grads_split["decoder_norm.weight"]
    dn_unif = grads_unif["decoder_norm.weight"]
    dn_focus = grads_focus["decoder_norm.weight"]
    assert dn_split is not None and dn_unif is not None and dn_focus is not None
    assert torch.allclose(dn_split, dn_unif, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(dn_unif, dn_focus, atol=1e-4, rtol=1e-4)

    # B. Every 2D trunk matrix (`q/k/v/o_proj`, `ffn.*`) and trunk/loop norm MUST equal `L_focus`
    checked_2d = 0
    for name, g_sp in grads_split.items():
        assert g_sp is not None
        if name == "decoder_norm.weight" or "embedding" in name or "lm_head" in name:
            continue
        g_fo = grads_focus[name]
        g_un = grads_unif[name]
        assert g_fo is not None and g_un is not None
        assert torch.allclose(g_sp, g_fo, atol=1e-5, rtol=1e-5), f"Mismatch on trunk param {name}"
        if g_sp.ndim == 2:
            checked_2d += 1
            assert not torch.allclose(g_un, g_fo, atol=1e-4, rtol=1e-4), (
                f"Expected focus vs uniform difference on 2D matrix {name}"
            )
    assert checked_2d == 3 * (4 + 3) + 3 * (8 + 2)  # 3 SwiGLU enc + 3 ReLU^2 dec = 51 2D matrices

    # C. Untied vs Tied embedding / lm_head verification
    if not tie_embeddings:
        assert torch.allclose(
            grads_split["lm_head.weight"],  # type: ignore[arg-type]
            grads_unif["lm_head.weight"],  # type: ignore[arg-type]
            atol=1e-5,
            rtol=1e-5,
        )
        assert not torch.allclose(
            grads_unif["lm_head.weight"],  # type: ignore[arg-type]
            grads_focus["lm_head.weight"],  # type: ignore[arg-type]
            atol=1e-4,
            rtol=1e-4,
        )
        for emb_name in ("encoder_embedding.weight", "decoder_embedding.weight"):
            assert torch.allclose(
                grads_split[emb_name],  # type: ignore[arg-type]
                grads_focus[emb_name],  # type: ignore[arg-type]
                atol=1e-5,
                rtol=1e-5,
            )
    else:
        # Decompose exact `grad_readout_unif` and `grad_input_focus` by untying a twin copy
        untied_unif = copy.deepcopy(model_unif)
        untied_unif.zero_grad(set_to_none=True)
        e_out_unif = untied_unif.shared_embedding.weight.detach().clone().requires_grad_(True)  # type: ignore[union-attr]
        x_tr_u = untied_unif(src_ids, tgt_ids, return_pre_norm_hidden=True)
        logits_u = F.linear(untied_unif.decoder_norm(x_tr_u), e_out_unif)
        loss_u = F.cross_entropy(
            logits_u.reshape(-1, cfg.vocab_size),
            labels.reshape(-1),
            ignore_index=pad_id,
            label_smoothing=label_smoothing,
        )
        loss_u.backward()
        assert e_out_unif.grad is not None
        grad_readout_unif = e_out_unif.grad.detach().clone()

        untied_foc = copy.deepcopy(model_focus)
        untied_foc.zero_grad(set_to_none=True)
        e_out_foc = untied_foc.shared_embedding.weight.detach().clone().requires_grad_(True)  # type: ignore[union-attr]
        x_tr_f = untied_foc(src_ids, tgt_ids, return_pre_norm_hidden=True)
        logits_f = F.linear(untied_foc.decoder_norm(x_tr_f), e_out_foc)
        ce_f = F.cross_entropy(
            logits_f.reshape(-1, cfg.vocab_size),
            labels.reshape(-1),
            ignore_index=pad_id,
            label_smoothing=label_smoothing,
            reduction="none",
        ).view_as(labels)
        ((ce_f * w_focus).sum() / valid_count).backward()
        assert untied_foc.shared_embedding is not None and untied_foc.shared_embedding.weight.grad is not None
        grad_input_focus = untied_foc.shared_embedding.weight.grad.detach().clone()

        g_tied = grads_split["shared_embedding.weight"]
        assert g_tied is not None
        expected_tied = grad_readout_unif + grad_input_focus
        assert torch.allclose(g_tied, expected_tied, atol=1e-5, rtol=1e-5)
        assert not torch.allclose(g_tied, grads_unif["shared_embedding.weight"], atol=1e-4)  # type: ignore[arg-type]
        assert not torch.allclose(g_tied, grads_focus["shared_embedding.weight"], atol=1e-4)  # type: ignore[arg-type]


@pytest.mark.parametrize("tie_embeddings", [False, True])
def test_causal_llm_split_readout_exact_gradients(tie_embeddings: bool) -> None:
    """Prove `CausalTransformer` `final_norm` (& untied `lm_head`) gets `grad L_unif`,
    all 2D trunk matrices get `grad L_focus`, and tied `token_embedding` gets
    `grad_readout_unif + grad_input_focus` (`1e-5` FP32).
    """
    seed_everything(3030)
    ignore_idx = -1
    cfg = LLMModelConfig(
        vocab_size=112,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=4,
        n_loops=2,
        d_ff=128,
        ffn_type="relu_sq",
        max_seq_len=32,
        dropout=0.0,
        tie_embeddings=tie_embeddings,
    )
    model_split = CausalTransformer(cfg)
    model_unif = copy.deepcopy(model_split)
    model_focus = copy.deepcopy(model_split)

    input_ids = torch.randint(0, cfg.vocab_size, (2, 10))
    targets = torch.randint(0, cfg.vocab_size, (2, 10))
    targets[0, -2:] = ignore_idx

    # 1. Split-readout forward + backward
    x_trunk = model_split(input_ids, return_pre_norm_hidden=True)
    unif_loss, _logits, w_focus, _stats = forward_split_readout_loss(
        x_trunk,
        targets,
        norm_module=model_split.final_norm,
        lm_head=model_split.lm_head,
        ignore_index=ignore_idx,
        cast_logits_fp32=True,
        blend_rho=1.0,
    )
    unif_loss.backward()

    # 2. Pure unweighted reference L_unif.backward()
    out_unif = model_unif(input_ids, labels=targets, ignore_index=ignore_idx)
    assert out_unif.loss is not None
    assert torch.allclose(unif_loss, out_unif.loss, atol=1e-6, rtol=1e-6)
    out_unif.loss.backward()

    # 3. Pure focus-weighted reference L_focus.backward()
    out_focus = model_focus(input_ids, labels=targets, ignore_index=ignore_idx, loss_reduction="none")
    assert out_focus.loss is not None
    valid_count = targets.ne(ignore_idx).sum().clamp_min(1).to(torch.float32)
    focus_loss = (out_focus.loss * w_focus).sum() / valid_count
    focus_loss.backward()

    grads_split = {n: p.grad for n, p in model_split.named_parameters()}
    grads_unif = {n: p.grad for n, p in model_unif.named_parameters()}
    grads_focus = {n: p.grad for n, p in model_focus.named_parameters()}

    # A. `final_norm.weight.grad` MUST equal unweighted `L_unif`
    fn_split = grads_split["final_norm.weight"]
    fn_unif = grads_unif["final_norm.weight"]
    fn_focus = grads_focus["final_norm.weight"]
    assert fn_split is not None and fn_unif is not None and fn_focus is not None
    assert torch.allclose(fn_split, fn_unif, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(fn_unif, fn_focus, atol=1e-4, rtol=1e-4)

    # B. Every 2D trunk matrix and trunk/loop norm MUST equal `L_focus`
    checked_2d = 0
    for name, g_sp in grads_split.items():
        assert g_sp is not None
        if name == "final_norm.weight" or "token_embedding" in name or "lm_head" in name:
            continue
        g_fo = grads_focus[name]
        g_un = grads_unif[name]
        assert g_fo is not None and g_un is not None
        assert torch.allclose(g_sp, g_fo, atol=1e-5, rtol=1e-5), f"Mismatch on causal trunk {name}"
        if g_sp.ndim == 2:
            checked_2d += 1
            assert not torch.allclose(g_un, g_fo, atol=1e-4, rtol=1e-4)
    assert checked_2d == 4 * 6  # 4 layers * (Q, K, V, O, W_in, W_out) = 24 2D matrices

    # C. Untied vs Tied embedding / lm_head verification
    if not tie_embeddings:
        assert torch.allclose(
            grads_split["lm_head.weight"],  # type: ignore[arg-type]
            grads_unif["lm_head.weight"],  # type: ignore[arg-type]
            atol=1e-5,
            rtol=1e-5,
        )
        assert not torch.allclose(
            grads_unif["lm_head.weight"],  # type: ignore[arg-type]
            grads_focus["lm_head.weight"],  # type: ignore[arg-type]
            atol=1e-4,
            rtol=1e-4,
        )
        assert torch.allclose(
            grads_split["token_embedding.weight"],  # type: ignore[arg-type]
            grads_focus["token_embedding.weight"],  # type: ignore[arg-type]
            atol=1e-5,
            rtol=1e-5,
        )
    else:
        untied_unif = copy.deepcopy(model_unif)
        untied_unif.zero_grad(set_to_none=True)
        e_out_unif = untied_unif.token_embedding.weight.detach().clone().requires_grad_(True)
        x_tr_u = untied_unif(input_ids, return_pre_norm_hidden=True)
        logits_u = F.linear(untied_unif.final_norm(x_tr_u), e_out_unif)
        F.cross_entropy(
            logits_u.float().reshape(-1, cfg.vocab_size),
            targets.reshape(-1),
            ignore_index=ignore_idx,
        ).backward()
        assert e_out_unif.grad is not None
        grad_readout_unif = e_out_unif.grad.detach().clone()

        untied_foc = copy.deepcopy(model_focus)
        untied_foc.zero_grad(set_to_none=True)
        e_out_foc = untied_foc.token_embedding.weight.detach().clone().requires_grad_(True)
        x_tr_f = untied_foc(input_ids, return_pre_norm_hidden=True)
        logits_f = F.linear(untied_foc.final_norm(x_tr_f), e_out_foc)
        ce_f = F.cross_entropy(
            logits_f.float().reshape(-1, cfg.vocab_size),
            targets.reshape(-1),
            ignore_index=ignore_idx,
            reduction="none",
        ).view_as(targets)
        ((ce_f * w_focus).sum() / valid_count).backward()
        assert untied_foc.token_embedding.weight.grad is not None
        grad_input_focus = untied_foc.token_embedding.weight.grad.detach().clone()

        g_tied = grads_split["token_embedding.weight"]
        assert g_tied is not None
        assert torch.allclose(g_tied, grad_readout_unif + grad_input_focus, atol=1e-5, rtol=1e-5)
        assert not torch.allclose(g_tied, grads_unif["token_embedding.weight"], atol=1e-4)  # type: ignore[arg-type]
        assert not torch.allclose(g_tied, grads_focus["token_embedding.weight"], atol=1e-4)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. Trainer & LLMTrainer 2-Step CPU Smoke Tests + Reporting Badges
# ---------------------------------------------------------------------------


def test_seq2seq_trainer_2step_smoke_with_focus_equimuon_and_asym_ffn(tmp_path: Path) -> None:
    """Run 2-step CPU `Trainer` with `muon_focus_sampling=True`, `muon_equipartition=True`, and AsymFFN."""
    corpus_path = tmp_path / "mini.jsonl"
    with corpus_path.open("w", encoding="utf-8") as fh:
        for i in range(24):
            da, en = MINI_PAIRS[i % len(MINI_PAIRS)]
            fh.write(json.dumps({"da": da, "en": en}, ensure_ascii=False) + "\n")

    base_kwargs = dict(
        model=ModelConfig(
            vocab_size=320,
            d_model=64,
            n_heads=4,
            n_encoder_layers=2,
            n_decoder_layers=2,
            d_ff=128,
            encoder_ffn_type="swiglu",
            encoder_d_ff=128,
            decoder_ffn_type="relu_sq",
            decoder_d_ff=192,
            max_seq_len=48,
            dropout=0.0,
        ),
        data=DataConfig(
            dataset_name=str(corpus_path),
            data_dir=str(tmp_path / "data"),
            direction="both",
            deduplicate=False,
            min_token_frequency=1,
            num_workers=0,
        ),
        optim=OptimConfig(
            muon_backend="custom",
            muon_ortho="polar_express",
            muon_ns_steps=5,
            muon_equipartition=True,
            muon_lr=0.02,
            adamw_lr=0.002,
            warmup_steps=1,
        ),
    )

    # Incompatible combinations must raise clear ValueError
    for bad_tcfg in (
        TrainingConfig(
            output_dir=str(tmp_path / "bad_kl"),
            device="cpu",
            compile=False,
            muon_focus_sampling=True,
            self_distill_kl_weight=0.2,
            canary_prompts=[],
        ),
        TrainingConfig(
            output_dir=str(tmp_path / "bad_zpd"),
            device="cpu",
            compile=False,
            muon_focus_sampling=True,
            zpd_surprise_curriculum=True,
            canary_prompts=[],
        ),
    ):
        with pytest.raises(ValueError, match="muon_focus_sampling"):
            Trainer(PolyglotConfig(**base_kwargs, training=bad_tcfg), console=Console(quiet=True))

    cfg = PolyglotConfig(
        **base_kwargs,
        training=TrainingConfig(
            output_dir=str(tmp_path / "ckpt_focus"),
            device="cpu",
            precision="fp32",
            compile=False,
            max_steps=2,
            max_tokens_per_batch=256,
            grad_accum_steps=2,
            label_smoothing=0.1,
            log_every=1,
            eval_every=2,
            save_every=2,
            eval_bleu_samples=0,
            canary_prompts=[],
            muon_focus_sampling=True,
            muon_focus_warmup_steps=1,
        ),
    )

    tags = {t["label"] for t in _extract_run_feature_tags(cfg)}
    assert "Muon-Focus" in tags
    assert "EquiMuon" in tags
    assert "AsymFFN(E:swiglu-128, D:relu_sq-192)" in tags
    opt_desc = _describe_optimizer(cfg)
    assert "muon_focus(" in opt_desc
    assert "asym_ffn(E:swiglu-128,D:relu_sq-192)" in opt_desc

    trainer = Trainer(cfg, console=Console(quiet=True))
    metrics = trainer.train()
    assert "val_loss" in metrics

    rows = [
        json.loads(ln)
        for ln in (tmp_path / "ckpt_focus" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    train_rows = [r for r in rows if r.get("type") == "train"]
    assert len(train_rows) == 2
    # Step 1 (step=0 -> rho=0.0 -> w_max == 1.0); Step 2 (step=1 -> rho=1.0 -> w_max >= 1.0)
    assert 0.0 <= train_rows[0]["focus_knife_frac"] <= 1.0
    assert train_rows[0]["focus_w_max"] == pytest.approx(1.0, abs=1e-4)
    assert 0.0 <= train_rows[1]["focus_knife_frac"] <= 1.0
    assert train_rows[1]["focus_w_max"] > 1.0


def test_llm_trainer_2step_smoke_with_focus_and_equimuon(tmp_path: Path) -> None:
    """Run 2-step CPU `LLMTrainer` with `muon_focus_sampling=True` and `muon_equipartition=True`."""
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    docs = [
        "The capital of France is Paris, and the chemical symbol of gold is Au. "
        "Water boils at 100 degrees Celsius at standard atmospheric pressure.",
        "If yesterday was Friday, then tomorrow will be Sunday. "
        "The opposite of hot is cold, and prime numbers begin 2, 3, 5, 7, 11.",
    ] * 12
    for name in ("shard_00000.parquet", "shard_06542.parquet"):
        pq.write_table(pa.table({"text": docs}), shard_dir / name, row_group_size=8)

    tok = LLMTokenizer.from_tiktoken("gpt2")

    def _build_llm_cfg(out_name: str, *, epistemic: bool = False) -> PolyglotLLMConfig:
        return PolyglotLLMConfig(
            model=LLMModelConfig(
                vocab_size=tok.vocab_size,
                d_model=64,
                n_heads=4,
                n_layers=4,
                n_loops=2,
                d_ff=128,
                ffn_type="relu_sq",
                max_seq_len=32,
                dropout=0.0,
                tie_embeddings=True,
            ),
            data=LLMDataConfig(
                data_dir=str(shard_dir),
                extra_data_dirs=[],
                seq_len=32,
                buffer_size=16,
                tokenizer_threads=1,
                tokenizer_batch_size=8,
            ),
            optim=OptimConfig(
                muon_ortho="polar_express",
                muon_ns_steps=5,
                muon_equipartition=True,
                muon_lr=0.01,
                adamw_lr=0.001,
                warmup_steps=1,
                scheduler="constant",
            ),
            training=LLMTrainingConfig(
                output_dir=str(tmp_path / out_name),
                archive_dir=None,
                device="cpu",
                precision="fp32",
                compile=False,
                max_steps=2,
                device_batch_size=2,
                grad_accum_steps=1,
                log_every=1,
                eval_every=2,
                save_every=2,
                eval_tokens=64,
                core_every=0,
                sample_every=0,
                canary_prompts=[],
                epistemic_scoreboard=epistemic,
                muon_focus_sampling=True,
                muon_focus_warmup_steps=0,
            ),
        )

    # Incompatible epistemic + muon_focus_sampling must raise ValueError
    with pytest.raises(ValueError, match="muon_focus_sampling"):
        LLMTrainer(
            _build_llm_cfg("bad_epistemic", epistemic=True),
            tokenizer=tok,
            train_shards=[shard_dir / "shard_00000.parquet"],
            val_shard=shard_dir / "shard_06542.parquet",
            console=Console(quiet=True),
        )

    llm_cfg = _build_llm_cfg("llm_focus_run", epistemic=False)
    llm_tags = {t["label"] for t in extract_llm_feature_tags(llm_cfg)}
    assert "Muon-Focus" in llm_tags
    assert "EquiMuon" in llm_tags
    assert "MuonFocus(" in _describe_llm_optimizer(llm_cfg)

    trainer = LLMTrainer(
        llm_cfg,
        tokenizer=tok,
        train_shards=[shard_dir / "shard_00000.parquet"],
        val_shard=shard_dir / "shard_06542.parquet",
        console=Console(quiet=True),
    )
    res = trainer.train()
    assert "val_bpb" in res

    rows = [
        json.loads(ln)
        for ln in (tmp_path / "llm_focus_run" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    train_rows = [r for r in rows if r.get("type") == "train"]
    assert len(train_rows) == 2
    for tr in train_rows:
        assert 0.0 <= tr["focus_knife_frac"] <= 1.0
        assert tr["focus_w_max"] >= 1.0


def test_llm_trainer_bit_exact_resume_with_muon_focus(tmp_path: Path) -> None:
    """Verify 0-ULP (`torch.equal`) stop/resume parity on `LLMTrainer` with `muon_focus_sampling=True`."""
    shard_dir = tmp_path / "shards_resume"
    shard_dir.mkdir(parents=True, exist_ok=True)
    docs = [
        "The capital of France is Paris, and the chemical symbol of gold is Au. "
        "Water boils at 100 degrees Celsius at standard atmospheric pressure.",
        "If yesterday was Friday, then tomorrow will be Sunday. "
        "The opposite of hot is cold, and prime numbers begin 2, 3, 5, 7, 11.",
    ] * 16
    for name in ("shard_00000.parquet", "shard_06542.parquet"):
        pq.write_table(pa.table({"text": docs}), shard_dir / name, row_group_size=8)

    tok = LLMTokenizer.from_tiktoken("gpt2")

    def _cfg(out_dir: Path, max_steps: int) -> PolyglotLLMConfig:
        return PolyglotLLMConfig(
            model=LLMModelConfig(
                vocab_size=tok.vocab_size,
                d_model=64,
                n_heads=4,
                n_layers=3,
                d_ff=128,
                ffn_type="relu_sq",
                max_seq_len=32,
                dropout=0.0,
            ),
            data=LLMDataConfig(
                data_dir=str(shard_dir),
                extra_data_dirs=[],
                seq_len=32,
                buffer_size=16,
                tokenizer_threads=1,
                tokenizer_batch_size=8,
            ),
            optim=OptimConfig(
                muon_ortho="polar_express",
                muon_ns_steps=5,
                muon_equipartition=True,
                muon_lr=0.01,
                adamw_lr=0.001,
                warmup_steps=1,
                scheduler="constant",
            ),
            training=LLMTrainingConfig(
                output_dir=str(out_dir),
                archive_dir=None,
                seed=77,
                device="cpu",
                precision="fp32",
                compile=False,
                deterministic=True,
                max_steps=max_steps,
                device_batch_size=2,
                grad_accum_steps=2,
                log_every=2,
                eval_every=2,
                save_every=2,
                eval_tokens=64,
                core_every=0,
                sample_every=0,
                canary_prompts=[],
                ema_shadow_decay=0.95,
                muon_focus_sampling=True,
                muon_focus_warmup_steps=3,
            ),
        )

    tr_full = LLMTrainer(
        _cfg(tmp_path / "full_4", max_steps=4),
        tokenizer=tok,
        train_shards=[shard_dir / "shard_00000.parquet"],
        val_shard=shard_dir / "shard_06542.parquet",
        console=Console(quiet=True),
    )
    tr_full.train()

    dir_split = tmp_path / "split_2_4"
    tr_part1 = LLMTrainer(
        _cfg(dir_split, max_steps=2),
        tokenizer=tok,
        train_shards=[shard_dir / "shard_00000.parquet"],
        val_shard=shard_dir / "shard_06542.parquet",
        console=Console(quiet=True),
    )
    tr_part1.train()

    tr_part2 = LLMTrainer(
        _cfg(dir_split, max_steps=4),
        resume_from=dir_split / "latest.pt",
        tokenizer=tok,
        train_shards=[shard_dir / "shard_00000.parquet"],
        val_shard=shard_dir / "shard_06542.parquet",
        console=Console(quiet=True),
    )
    tr_part2.train()

    for (k1, v1), (k2, v2) in zip(
        tr_full.raw_model.state_dict().items(),
        tr_part2.raw_model.state_dict().items(),
        strict=True,
    ):
        assert k1 == k2
        assert torch.equal(v1, v2), f"Live weight mismatch on {k1}"
    for s1, s2 in zip(tr_full._ema_shadow_fp32, tr_part2._ema_shadow_fp32, strict=True):
        assert torch.equal(s1, s2), "EMA shadow mismatch after resume"


# ---------------------------------------------------------------------------
# 5. Probe B Iso-Parameter Verification (60,313,600) & Checkpoint Round-Trip
# ---------------------------------------------------------------------------


def test_probe_b_exact_60313600_parameter_count_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Verify exact 60,313,600 parameter count matching symmetric SwiGLU 1792 + checkpoint save/load."""
    sym_cfg = ModelConfig(
        vocab_size=16_384,
        d_model=512,
        n_heads=8,
        n_encoder_layers=6,
        n_decoder_layers=6,
        encoder_loops=2,
        decoder_loops=1,
        ffn_type="swiglu",
        d_ff=1_792,
        dropout=0.0,
        tie_embeddings=True,
    )
    asym_cfg = ModelConfig(
        vocab_size=16_384,
        d_model=512,
        n_heads=8,
        n_encoder_layers=6,
        n_decoder_layers=6,
        encoder_loops=2,
        decoder_loops=1,
        encoder_ffn_type="swiglu",
        encoder_d_ff=1_792,
        decoder_ffn_type="relu_sq",
        decoder_d_ff=2_688,
        dropout=0.0,
        tie_embeddings=True,
    )

    # Construct on meta device first for instantaneous 60M parameter count audit!
    with torch.device("meta"):
        sym_model = Seq2SeqTransformer(sym_cfg, _skip_init=True)
        asym_model = Seq2SeqTransformer(asym_cfg, _skip_init=True)

    sym_params = sym_model.count_parameters()
    asym_params = asym_model.count_parameters()
    assert sym_params == 60_313_600
    assert asym_params == 60_313_600
    assert sym_model.parameter_breakdown()["encoder_ffn"] == asym_model.parameter_breakdown()["encoder_ffn"]
    assert sym_model.parameter_breakdown()["decoder_ffn"] == asym_model.parameter_breakdown()["decoder_ffn"]

    for enc_layer in asym_model.encoder_layers:
        assert isinstance(enc_layer.ffn, SwiGLUFFN)
        assert tuple(enc_layer.ffn.w_gate.weight.shape) == (1_792, 512)
        assert tuple(enc_layer.ffn.w_up.weight.shape) == (1_792, 512)
        assert tuple(enc_layer.ffn.w_down.weight.shape) == (512, 1_792)

    for dec_layer in asym_model.decoder_layers:
        assert isinstance(dec_layer.ffn, StandardFFN)
        assert dec_layer.ffn.activation == "relu_sq"
        assert tuple(dec_layer.ffn.w_in.weight.shape) == (2_688, 512)
        assert tuple(dec_layer.ffn.w_out.weight.shape) == (512, 2_688)

    # Reporting badge check: symmetric omits AsymFFN; asymmetric (by type or width) emits AsymFFN
    sym_tags = {t["label"] for t in _extract_run_feature_tags(PolyglotConfig(model=sym_cfg))}
    assert not any(lbl.startswith("AsymFFN") for lbl in sym_tags)

    asym_tags = {t["label"] for t in _extract_run_feature_tags(PolyglotConfig(model=asym_cfg))}
    assert "AsymFFN(E:swiglu-1792, D:relu_sq-2688)" in asym_tags

    width_only_asym = ModelConfig(ffn_type="relu_sq", encoder_d_ff=1792, decoder_d_ff=2688)
    width_tags = {t["label"] for t in _extract_run_feature_tags(PolyglotConfig(model=width_only_asym))}
    assert "AsymFFN(E:relu_sq-1792, D:relu_sq-2688)" in width_tags

    # Full CPU checkpoint save/load + KV-cache incremental decoding round-trip on compact hybrid model
    tok = PolyglotTokenizer.train_from_iterator(
        [t for pair in MINI_PAIRS for t in pair],
        vocab_size=320,
        min_frequency=1,
    )
    small_asym_cfg = PolyglotConfig(
        model=ModelConfig(
            vocab_size=tok.vocab_size,
            d_model=64,
            n_heads=4,
            n_encoder_layers=3,
            n_decoder_layers=3,
            encoder_loops=2,
            encoder_ffn_type="swiglu",
            encoder_d_ff=128,
            decoder_ffn_type="relu_sq",
            decoder_d_ff=192,
            dropout=0.0,
        )
    )
    seed_everything(777)
    orig = Seq2SeqTransformer(small_asym_cfg.model, pad_id=tok.pad_id)
    orig.eval()

    ckpt_path = tmp_path / "asym_hybrid.pt"
    save_checkpoint(
        ckpt_path,
        model=orig,
        tokenizer=tok,
        cfg=small_asym_cfg,
        step=42,
        epoch=1,
        best_val_loss=1.5,
    )
    reloaded, _reloaded_tok, reloaded_cfg, meta = load_checkpoint(ckpt_path, device="cpu")
    reloaded.eval()

    assert meta["step"] == 42
    assert reloaded_cfg.model.effective_encoder_ffn_type == "swiglu"
    assert reloaded_cfg.model.effective_encoder_d_ff == 128
    assert reloaded_cfg.model.effective_decoder_ffn_type == "relu_sq"
    assert reloaded_cfg.model.effective_decoder_d_ff == 192

    src = torch.tensor([[4, 12, 19, 27, tok.pad_id]], dtype=torch.long)
    tgt = torch.tensor([[1, 8, 15, 22]], dtype=torch.long)
    with torch.no_grad():
        out1 = orig(src, tgt)
        out2 = reloaded(src, tgt)
        assert torch.equal(out1.logits, out2.logits)

        # Verify incremental KV-cached decoding matches parallel forward pass on hybrid FFN stack
        enc_out = reloaded.encode(src)
        cache = None
        step_logits = []
        for t_idx in range(tgt.size(1)):
            lg_step, cache = reloaded.decode(
                tgt[:, t_idx : t_idx + 1],
                encoder_out=enc_out,
                src_mask=src.ne(tok.pad_id),
                cache=cache,
                use_cache=True,
            )
            step_logits.append(lg_step)
        cat_logits = torch.cat(step_logits, dim=1)
        assert torch.allclose(out2.logits, cat_logits, atol=1e-5, rtol=1e-5)
