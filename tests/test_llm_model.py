"""Unit tests for Polyglot's native Decoder-Only Causal Transformer & LLM Checkpointing."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from polyglot.config import OptimConfig
from polyglot.llm.checkpoint import (
    load_llm_checkpoint,
    save_llm_checkpoint,
    unwrap_causal_model,
)
from polyglot.llm.config import LLMDataConfig, LLMModelConfig, LLMTrainingConfig, PolyglotLLMConfig
from polyglot.model.causal import CausalCache, CausalLMOutput, CausalLayer, CausalTransformer
from polyglot.optim.muon import HybridMuonAdamW, partition_parameters


def test_default_llm_parameter_breakdown_and_flops() -> None:
    """Default LLMModelConfig (d=512, L=8, H=8, d_ff=1792, V=32768) parameter & FLOPs audit."""
    cfg_tied = LLMModelConfig()
    model_tied = CausalTransformer(cfg_tied)
    bd_tied = model_tied.parameter_breakdown()

    assert set(bd_tied.keys()) == {
        "embeddings_and_head",
        "attention",
        "ffn",
        "norms",
        "circuit_2d",
        "total",
    }
    assert bd_tied["total"] == model_tied.count_parameters()
    assert bd_tied["embeddings_and_head"] == 32_768 * 512  # 16,777,216
    assert bd_tied["attention"] == 8 * (4 * 512 * 512)  # 8,388,608
    assert bd_tied["ffn"] == 8 * (3 * 512 * 1_792)  # 22,020,096
    assert bd_tied["norms"] == (8 * 2 + 1) * 512  # 8,704
    assert bd_tied["circuit_2d"] == bd_tied["attention"] + bd_tied["ffn"]  # 30,408,704
    assert bd_tied["total"] == 47_194_624
    assert model_tied.lm_head.weight is model_tied.token_embedding.weight
    assert model_tied.token_embedding.padding_idx is None

    # Untied lm_head adds +16,777,216 embedding/head params but executes identical matmul FLOPs/token
    cfg_untied = LLMModelConfig(tie_embeddings=False)
    model_untied = CausalTransformer(cfg_untied)
    bd_untied = model_untied.parameter_breakdown()
    assert model_untied.lm_head.weight is not model_untied.token_embedding.weight
    assert bd_untied["embeddings_and_head"] == 2 * 32_768 * 512
    assert bd_untied["circuit_2d"] == bd_tied["circuit_2d"]
    assert bd_untied["total"] - bd_tied["total"] == 32_768 * 512

    flops_tied = model_tied.estimate_flops_per_token(seq_len=1024)
    flops_untied = model_untied.estimate_flops_per_token(seq_len=1024)
    expected_flops = 6 * (bd_tied["circuit_2d"] + 32_768 * 512) + 12 * 8 * 8 * 64 * 1024
    assert flops_tied == float(expected_flops)
    assert flops_untied == flops_tied

    # Looped core `n_loops=2` on L=8 (`1 + 6*2 + 1 = 14` effective layers) scales FLOPs & adds untied loop norms
    cfg_loop = LLMModelConfig(n_loops=2)
    model_loop = CausalTransformer(cfg_loop)
    assert cfg_loop.effective_layers == 14
    bd_loop = model_loop.parameter_breakdown()
    assert bd_loop["circuit_2d"] == bd_tied["circuit_2d"]
    assert bd_loop["norms"] - bd_tied["norms"] == 6 * 2 * 512
    assert model_loop.estimate_flops_per_token(seq_len=1024) > flops_tied
    assert model_loop.loop_gain_profile() == pytest.approx([1.0, 1.0])


@pytest.mark.parametrize("ffn_type", ["swiglu", "relu_sq", "gelu", "relu"])
@pytest.mark.parametrize("norm_type", ["rmsnorm", "layernorm"])
@pytest.mark.parametrize("pos_encoding", ["rope", "sinusoidal", "learned"])
@pytest.mark.parametrize("tie_embeddings", [True, False])
def test_forward_shapes_loss_reduction_ignore_index_and_gqa(
    ffn_type: str,
    norm_type: str,
    pos_encoding: str,
    tie_embeddings: bool,
) -> None:
    """Test forward shapes, mean vs none loss reduction, ignore_index=-1 masking, SwiGLU/ReLU², GQA, tied/untied."""
    torch.manual_seed(11)
    cfg = LLMModelConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,  # Grouped-Query Attention (2:1 Q:KV ratio)
        n_layers=3,
        d_ff=160,
        ffn_type=ffn_type,  # type: ignore[arg-type]
        norm_type=norm_type,  # type: ignore[arg-type]
        pos_encoding=pos_encoding,  # type: ignore[arg-type]
        max_seq_len=64,
        dropout=0.0,
        tie_embeddings=tie_embeddings,
    )
    model = CausalTransformer(cfg)
    # Verify token ID 0 is a normal trainable token (never zeroed by padding_idx)
    assert model.token_embedding.weight[0].abs().sum().item() > 0.0

    bsz, seq_len = 3, 10
    input_ids = torch.randint(0, cfg.vocab_size, (bsz, seq_len))
    labels = torch.randint(0, cfg.vocab_size, (bsz, seq_len))
    # Mask specific positions with ignore_index = -1 (including token 0 as a valid unmasked target elsewhere)
    labels[0, 0] = 0
    labels[0, -2:] = -1
    labels[1, :3] = -1

    out_mean: CausalLMOutput = model(input_ids, labels=labels, ignore_index=-1, loss_reduction="mean")
    assert out_mean.logits.shape == (bsz, seq_len, cfg.vocab_size)
    assert out_mean.cache is None
    assert out_mean.loss is not None
    assert out_mean.loss.ndim == 0
    assert out_mean.loss.dtype == torch.float32
    assert 4.0 < out_mean.loss.item() < 7.5  # Near ln(256) ≈ 5.545 at step 0

    out_none = model(input_ids, labels=labels, ignore_index=-1, loss_reduction="none")
    assert out_none.loss is not None
    assert out_none.loss.shape == (bsz, seq_len)
    assert out_none.loss.dtype == torch.float32

    valid_mask = labels.ne(-1)
    assert torch.all(out_none.loss[~valid_mask] == 0.0)
    assert torch.all(out_none.loss[valid_mask] > 0.0)
    manual_mean = out_none.loss[valid_mask].mean()
    torch.testing.assert_close(out_mean.loss, manual_mean, atol=1e-6, rtol=1e-6)

    out_mean.loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) == len(list(model.parameters()))
    assert all(g > 0.0 and math.isfinite(g) for g in grad_norms)


@pytest.mark.parametrize(
    ("n_layers", "n_loops", "expected_eff_layers"),
    [
        (4, 1, 4),  # Unlooped
        (4, 2, 6),  # Prelude + (2 * 2) + Coda
        (4, 3, 8),  # Prelude + (2 * 3) + Coda
        (2, 2, 4),  # Small stack (<3 layers): all 2 layers looped x2
        (2, 3, 6),  # Small stack (<3 layers): all 2 layers looped x3
    ],
)
@pytest.mark.parametrize("pos_encoding", ["rope", "sinusoidal", "learned"])
def test_kv_cache_exact_autoregressive_equivalence_unlooped_and_looped(
    n_layers: int,
    n_loops: int,
    expected_eff_layers: int,
    pos_encoding: str,
) -> None:
    """Full-sequence forward must match prefill + token-by-token KV-cached steps to < 1e-5."""
    torch.manual_seed(100 + n_layers * 10 + n_loops)
    cfg = LLMModelConfig(
        vocab_size=192,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=n_layers,
        n_loops=n_loops,
        d_ff=128,
        ffn_type="swiglu",
        pos_encoding=pos_encoding,  # type: ignore[arg-type]
        max_seq_len=64,
        dropout=0.0,
    )
    assert cfg.effective_layers == expected_eff_layers
    model = CausalTransformer(cfg).eval()

    # Perturb untied per-loop norm weights away from 1.0 so pass overrides are strictly exercised!
    if model.loop_norms is not None:
        with torch.no_grad():
            for pass_idx, pass_list in enumerate(model.loop_norms):
                scale = 1.25 + 0.35 * pass_idx
                for pair in pass_list:  # type: ignore[attr-defined]
                    pair[0].weight.mul_(scale)
                    pair[1].weight.mul_(scale * 0.9)
        gains = model.loop_gain_profile()
        assert len(gains) == n_loops
        assert gains[0] == pytest.approx(1.0)
        assert all(gains[k] != pytest.approx(1.0) for k in range(1, n_loops))
    else:
        assert model.loop_gain_profile() == pytest.approx([1.0])

    input_ids = torch.randint(0, cfg.vocab_size, (2, 11))

    with torch.no_grad():
        full_out = model(input_ids, use_cache=False)

        # 1. Prefill first 4 tokens, then decode 7 tokens one-by-one with CausalCache
        prefill_len = 4
        pre_out = model(input_ids[:, :prefill_len], use_cache=True)
        cache = pre_out.cache
        assert cache is not None
        assert len(cache.self_caches) == expected_eff_layers
        assert cache.seq_len == prefill_len

        pieces = [pre_out.logits]
        for t in range(prefill_len, input_ids.size(1)):
            step_out = model(input_ids[:, t : t + 1], cache=cache, use_cache=True)
            cache = step_out.cache
            pieces.append(step_out.logits)
        prefill_plus_step_logits = torch.cat(pieces, dim=1)
        assert cache is not None and cache.seq_len == input_ids.size(1)

        # 2. Pure token-by-token decoding from t = 0 .. T - 1
        step_only_pieces = []
        cache_zero: CausalCache | None = None
        for t in range(input_ids.size(1)):
            s_out = model(input_ids[:, t : t + 1], cache=cache_zero, use_cache=True)
            cache_zero = s_out.cache
            step_only_pieces.append(s_out.logits)
        step_only_logits = torch.cat(step_only_pieces, dim=1)

    max_diff_prefill = (full_out.logits - prefill_plus_step_logits).abs().max().item()
    max_diff_steponly = (full_out.logits - step_only_logits).abs().max().item()
    assert max_diff_prefill < 1e-5, f"prefill+step max_diff={max_diff_prefill:.3e}"
    assert max_diff_steponly < 1e-5, f"step-only max_diff={max_diff_steponly:.3e}"

    # Also verify CausalCache.reorder_beams swaps batch rows cleanly
    assert cache is not None
    swapped_cache = cache.reorder_beams(torch.tensor([1, 0], dtype=torch.long))
    next_tok = torch.tensor([[17], [29]], dtype=torch.long)
    swapped_next_tok = torch.tensor([[29], [17]], dtype=torch.long)
    with torch.no_grad():
        orig_next = model(next_tok, cache=cache, use_cache=False).logits
        swap_next = model(swapped_next_tok, cache=swapped_cache, use_cache=False).logits
    torch.testing.assert_close(orig_next[1], swap_next[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(orig_next[0], swap_next[1], atol=1e-5, rtol=1e-5)


def test_generate_and_generate_batch_determinism_and_ragged_exact_match() -> None:
    """Verify greedy/sampled determinism and exact match between generate & generate_batch on ragged prompts."""
    torch.manual_seed(23)
    cfg = LLMModelConfig(
        vocab_size=128,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=4,
        n_loops=2,
        d_ff=128,
        max_seq_len=96,
        dropout=0.1,  # Non-zero dropout verifies generate() temporarily switches to eval()
    )
    model = CausalTransformer(cfg)
    model.train()  # Leave in training mode to confirm generate/generate_batch restore it cleanly

    ragged_prompts = [
        [3, 14, 15],
        [7, 8, 9, 10, 11, 12],
        [42],
        [5, 6, 7, 8],
    ]

    # 1. Greedy ragged batch vs single-prompt generate (plus 1D & 2D tensor inputs)
    batch_greedy = model.generate_batch(ragged_prompts, max_new_tokens=9, temperature=0.0)
    single_greedy = [
        model.generate(p, max_new_tokens=9, temperature=0.0) for p in ragged_prompts
    ]
    assert batch_greedy == single_greedy
    assert all(len(out) == len(p) + 9 for out, p in zip(batch_greedy, ragged_prompts, strict=True))
    assert model.training is True  # Training state preserved

    tensor_1d_out = model.generate(
        torch.tensor(ragged_prompts[0], dtype=torch.long), max_new_tokens=9, temperature=0.0
    )
    tensor_2d_out = model.generate(
        torch.tensor([ragged_prompts[0]], dtype=torch.long), max_new_tokens=9, temperature=0.0
    )
    assert tensor_1d_out == single_greedy[0]
    assert tensor_2d_out == single_greedy[0]

    # 2. Sampled determinism & exact match with per-row seeded single-prompt generate
    sampled_a = model.generate_batch(
        ragged_prompts, max_new_tokens=8, temperature=0.8, top_k=10, seed=77
    )
    sampled_b = model.generate_batch(
        ragged_prompts, max_new_tokens=8, temperature=0.8, top_k=10, seed=77
    )
    sampled_single = [
        model.generate(p, max_new_tokens=8, temperature=0.8, top_k=10, seed=77 + i)
        for i, p in enumerate(ragged_prompts)
    ]
    assert sampled_a == sampled_b
    assert sampled_a == sampled_single

    # 3. Homogeneous replicated batch (`[prompt] * 4` pass@k) exercises true batched KV path
    rep_prompts = [[9, 18, 27, 36]] * 4
    rep_greedy = model.generate_batch(rep_prompts, max_new_tokens=7, temperature=0.0)
    rep_expected = model.generate(rep_prompts[0], max_new_tokens=7, temperature=0.0)
    assert all(seq == rep_expected for seq in rep_greedy)

    rep_sampled = model.generate_batch(
        rep_prompts, max_new_tokens=10, temperature=0.9, top_k=16, seed=55
    )
    rep_sampled_repeat = model.generate_batch(
        rep_prompts, max_new_tokens=10, temperature=0.9, top_k=16, seed=55
    )
    assert rep_sampled == rep_sampled_repeat
    assert len({tuple(s) for s in rep_sampled}) > 1  # Diverse completions across rows

    # 4. Large ragged batch (> 32 prompts) exercises prefix-aligned batched KV path on ragged lengths
    large_ragged = [ragged_prompts[i % len(ragged_prompts)] + [i % 50] for i in range(36)]
    large_batch_out = model.generate_batch(large_ragged, max_new_tokens=6, temperature=0.0)
    large_single_out = [
        model.generate(p, max_new_tokens=6, temperature=0.0) for p in large_ragged
    ]
    assert large_batch_out == large_single_out

    # 5. EOS early stopping stops cleanly at the first occurrence of eos_id (without appending it)
    sample_seq = sampled_a[0]
    prompt_len = len(ragged_prompts[0])
    gen_part = sample_seq[prompt_len:]
    stop_tok = next((t for t in gen_part[1:] if t != gen_part[0]), gen_part[0])
    first_stop_offset = gen_part.index(stop_tok)
    stopped_single = model.generate(
        ragged_prompts[0],
        max_new_tokens=8,
        temperature=0.8,
        top_k=10,
        eos_id=stop_tok,
        seed=77,
    )
    stopped_batch = model.generate_batch(
        [ragged_prompts[0], ragged_prompts[1]],
        max_new_tokens=8,
        temperature=0.8,
        top_k=10,
        eos_id=stop_tok,
        seed=77,
    )
    # Also test EOS stopping on the batched homogeneous path (`len > 1`, equal lengths)
    stopped_homog = model.generate_batch(
        [ragged_prompts[0], ragged_prompts[0]],
        max_new_tokens=8,
        temperature=0.8,
        top_k=10,
        eos_id=stop_tok,
        seed=77,
    )
    assert stopped_single == sample_seq[: prompt_len + first_stop_offset]
    assert stopped_batch[0] == stopped_single
    assert stopped_homog[0] == stopped_single


@pytest.mark.parametrize("tie_embeddings", [True, False])
def test_muon_parameter_routing_and_hybrid_optimizer_step(tie_embeddings: bool) -> None:
    """Verify 100% of internal 2D matrices route to Muon, embeddings/head to adamw_decay, norms to adamw_nodecay."""
    torch.manual_seed(31)
    cfg = LLMModelConfig(
        vocab_size=128,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=4,
        n_loops=2,
        d_ff=128,
        ffn_type="relu_sq",
        tie_embeddings=tie_embeddings,
    )
    model = CausalTransformer(cfg)
    breakdown = model.parameter_breakdown()
    routing = partition_parameters(model)

    assert routing.total_numel == model.count_parameters()
    assert routing.muon_numel == breakdown["circuit_2d"]
    assert routing.adamw_decay_numel == breakdown["embeddings_and_head"]
    assert routing.adamw_nodecay_numel == breakdown["norms"]

    # Every Muon tensor must be an internal 2D self_attn or ffn matrix
    assert len(routing.muon_params) == cfg.n_layers * (4 + 2)  # 4 attn projs + 2 relu_sq projs
    assert all(p.ndim == 2 for p in routing.muon_params)
    assert all(
        ("self_attn" in name or "ffn" in name)
        and "embedding" not in name
        and "lm_head" not in name
        for name in routing.muon_names
    )

    expected_decay_names = (
        {"token_embedding.weight"}
        if tie_embeddings
        else {"token_embedding.weight", "lm_head.weight"}
    )
    assert set(routing.adamw_decay_names) == expected_decay_names
    assert all("norm" in name for name in routing.adamw_nodecay_names)
    assert any("loop_norms" in name for name in routing.adamw_nodecay_names)

    # Execute 1 full forward + backward + HybridMuonAdamW step on CPU
    opt = HybridMuonAdamW(model, OptimConfig(), compile_muon=False)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}

    x = torch.randint(0, cfg.vocab_size, (3, 12))
    y = torch.randint(0, cfg.vocab_size, (3, 12))
    opt.zero_grad()
    out = model(x, labels=y)
    assert out.loss is not None
    out.loss.backward()
    opt.step()

    for name, p in model.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite parameter after step: {name}"
        assert not torch.equal(p, before[name]), f"Parameter did not update: {name}"


def test_save_and_load_llm_checkpoint_round_trip(tmp_path: Path) -> None:
    """Round-trip save_llm_checkpoint / load_llm_checkpoint with include_optimizer=True and False."""
    torch.manual_seed(99)
    full_cfg = PolyglotLLMConfig(
        model=LLMModelConfig(
            vocab_size=128,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            n_layers=4,
            n_loops=2,
            d_ff=128,
            max_seq_len=64,
            tie_embeddings=True,
        ),
        data=LLMDataConfig(seq_len=32),
        optim=OptimConfig(),
        training=LLMTrainingConfig(output_dir=str(tmp_path / "run")),
    )
    model = CausalTransformer(full_cfg.model)
    assert unwrap_causal_model(model) is model
    with pytest.raises(TypeError):
        unwrap_causal_model(nn.Linear(4, 4))

    opt = HybridMuonAdamW(model, full_cfg.optim, compile_muon=False)
    x = torch.randint(0, full_cfg.model.vocab_size, (2, 16))
    y = torch.randint(0, full_cfg.model.vocab_size, (2, 16))
    out = model(x, labels=y)
    assert out.loss is not None
    out.loss.backward()
    opt.step()

    hook_targets: list[Path] = []
    ckpt_path = tmp_path / "checkpoints_llm" / "latest.pt"
    saved = save_llm_checkpoint(
        ckpt_path,
        model=model,
        cfg=full_cfg,
        tokenizer_meta={"name": "climbmix_32k", "vocab_size": 128, "dir": tmp_path / "tok"},
        optimizer=opt,
        dataloader_state={"shard_idx": 3, "row_group": 11, "doc_offset": 42},
        step=250,
        epoch=2,
        tokens_seen=8_192_000,
        best_val_loss=3.125,
        best_val_bpb=0.842,
        best_core_metric=0.415,
        metrics={"val_loss": 3.125, "val_bpb": 0.842},
        before_replace=lambda p: hook_targets.append(p),
    )
    assert saved == ckpt_path and ckpt_path.is_file()
    assert not ckpt_path.with_suffix(".tmp.pt").exists()
    assert hook_targets == [ckpt_path]

    # 1. Load with include_optimizer=True
    loaded_full, cfg_full, meta_full = load_llm_checkpoint(
        ckpt_path, device="cpu", include_optimizer=True
    )
    assert not loaded_full.training
    assert loaded_full.lm_head.weight is loaded_full.token_embedding.weight
    assert cfg_full.to_dict() == full_cfg.to_dict()
    assert meta_full["step"] == 250
    assert meta_full["epoch"] == 2
    assert meta_full["tokens_seen"] == 8_192_000
    assert meta_full["best_val_loss"] == pytest.approx(3.125)
    assert meta_full["best_val_bpb"] == pytest.approx(0.842)
    assert meta_full["best_core_metric"] == pytest.approx(0.415)
    assert meta_full["tokenizer_meta"]["name"] == "climbmix_32k"
    assert meta_full["tokenizer_meta"]["dir"] == str(tmp_path / "tok")
    assert meta_full["dataloader_state"] == {"shard_idx": 3, "row_group": 11, "doc_offset": 42}
    assert meta_full["optimizer_state_dict"] is not None

    for (k1, v1), (k2, v2) in zip(
        model.state_dict().items(), loaded_full.state_dict().items(), strict=True
    ):
        assert k1 == k2
        assert torch.equal(v1.cpu(), v2.cpu())

    # Verify optimizer_state_dict loads cleanly into a fresh HybridMuonAdamW
    fresh_opt = HybridMuonAdamW(loaded_full, cfg_full.optim, compile_muon=False)
    fresh_opt.load_state_dict(meta_full["optimizer_state_dict"])

    # 2. Load with include_optimizer=False (fast selective zip record reader)
    loaded_fast, cfg_fast, meta_fast = load_llm_checkpoint(
        ckpt_path, device="cpu", include_optimizer=False
    )
    assert meta_fast["optimizer_state_dict"] is None
    assert meta_fast["step"] == 250
    assert meta_fast["tokens_seen"] == 8_192_000
    assert meta_fast["dataloader_state"] == {"shard_idx": 3, "row_group": 11, "doc_offset": 42}
    assert cfg_fast.to_dict() == full_cfg.to_dict()
    assert loaded_fast.lm_head.weight is loaded_fast.token_embedding.weight

    with torch.no_grad():
        ref_logits = loaded_full(x).logits
        fast_logits = loaded_fast(x).logits
    assert torch.equal(ref_logits, fast_logits)

    # Confirm CausalLayer is also directly importable and functional
    single_layer = CausalLayer(full_cfg.model)
    h, kv = single_layer(torch.randn(2, 5, full_cfg.model.d_model), rope=loaded_fast.rope, use_cache=True)
    assert h.shape == (2, 5, full_cfg.model.d_model)
    assert kv is not None and kv.seq_len == 5


def test_asymmetric_ffn_extra_loops_kv_cache_and_optimizer() -> None:
    """Law 14d asymmetric `n_loops=2, ffn_extra_loops=1` keeps 14 KV slots while executing 20 FFN passes."""
    torch.manual_seed(4242)
    cfg = LLMModelConfig(
        vocab_size=128,
        d_model=64,
        n_heads=4,
        n_layers=8,
        n_loops=2,
        ffn_extra_loops=1,
        d_ff=128,
        ffn_type="relu_sq",
        max_seq_len=64,
    )
    assert cfg.effective_layers == 14
    assert cfg.effective_ffn_layers == 20
    model = CausalTransformer(cfg)
    model.eval()

    seq = torch.randint(0, cfg.vocab_size, (2, 12))
    with torch.no_grad():
        full_logits = model(seq).logits
        out_prefill = model(seq[:, :7], use_cache=True)
        assert out_prefill.cache is not None
        assert len(out_prefill.cache.self_caches) == 14  # Zero extra KV slots over K=2!
        cache = out_prefill.cache
        step_logits = [out_prefill.logits]
        for t in range(7, 12):
            step_out = model(seq[:, t : t + 1], cache=cache, use_cache=True)
            step_logits.append(step_out.logits)
            cache = step_out.cache
        cached_logits = torch.cat(step_logits, dim=1)
    torch.testing.assert_close(cached_logits, full_logits, atol=1e-5, rtol=1e-5)

    # Optimizer updates untied ffn_loop_norms and loop_gain_profile tracks [Pass1, Pass2, FFN_Pass3]
    model.train()
    opt = HybridMuonAdamW(model, OptimConfig(), compile_muon=False)
    loss = model(seq, labels=seq).loss
    assert loss is not None
    loss.backward()
    opt.step()
    gains = model.loop_gain_profile()
    assert len(gains) == 3
    assert gains[2] != pytest.approx(1.0)
