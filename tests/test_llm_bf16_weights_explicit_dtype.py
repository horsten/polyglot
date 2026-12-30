"""Tests for explicit BF16 compute (`explicit_dtype`) and BF16 model weights + FP32 optimizer master (`bf16_weights`)."""

from __future__ import annotations

from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from rich.console import Console

from polyglot.config import OptimConfig
from polyglot.llm.checkpoint import load_llm_checkpoint
from polyglot.llm.config import (
    LLMDataConfig,
    LLMModelConfig,
    LLMTrainingConfig,
    PolyglotLLMConfig,
)
from polyglot.llm.eval import evaluate_nll_and_bpb
from polyglot.llm.profiler import _SyntheticProfileTokenizer
from polyglot.llm.trainer import LLMTrainer
from polyglot.model.causal import CausalTransformer
from polyglot.model.linear import ExplicitLinear
from polyglot.optim import HybridMuonAdamW


def _write_dummy_shards(tmp_path: Path) -> tuple[list[Path], Path]:
    docs = [
        ("Polyglot explicit BF16 compute and FP32 master optimizer test document. " * 20)
        + f"idx={i}"
        for i in range(24)
    ]
    s_train = tmp_path / "shard_00000.parquet"
    s_val = tmp_path / "shard_06542.parquet"
    pq.write_table(pa.table({"text": docs}), s_train)
    pq.write_table(pa.table({"text": docs}), s_val)
    return [s_train], s_val


def test_fp32_master_weights_optimizer_dtypes_and_rmsnorm_accumulation_cpu() -> None:
    """`HybridMuonAdamW(fp32_master_weights=True, model_param_dtype=bf16)` keeps model BF16 & opt FP32."""
    cfg = LLMModelConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_layers=4,
        n_loops=2,
        d_ff=128,
        ffn_type="relu_sq",
        max_seq_len=32,
    )
    model = CausalTransformer(cfg)
    opt_cfg = OptimConfig(
        muon_lr=0.01,
        adamw_lr=2e-4,  # Smaller than BF16 0.5*ULP(1.0) = 0.0039 -> would freeze without FP32 master!
        muon_ortho="polar_express",
        muon_ns_steps=5,
        muon_normuon=True,
        muon_equipartition=True,
        muon_subspace_torch=True,
        muon_torch_trace_norm=True,
    )
    opt = HybridMuonAdamW(
        model,
        opt_cfg,
        compile_muon=False,
        fp32_master_weights=True,
        model_param_dtype=torch.bfloat16,
    )
    model.configure_compute_dtype(torch.bfloat16, wrap_fp32_linears=False)

    assert opt.uses_fp32_master is True
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    assert model.lm_head.weight is model.token_embedding.weight
    assert all(p.dtype == torch.float32 for p in opt.master_params)
    assert model.rope is not None
    assert model.rope.inv_freq.dtype == torch.float32
    assert model.rope.cos_cached.dtype == torch.bfloat16

    # Run 30 small steps at adamw_lr=2e-4 so FP32 master norm weight accumulates > 0.004 (> 0.5*ULP(1.0))
    torch.manual_seed(7)
    x = torch.randint(0, 256, (2, 32))
    y = torch.randint(0, 256, (2, 32))
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        out = model(x, labels=y, return_logits=False)
        assert out.loss is not None and out.loss.dtype == torch.float32
        out.loss.backward()
        assert all(p.grad is not None and p.grad.dtype == torch.bfloat16 for p in model.parameters())
        opt.step()

    # Verify all Muon & AdamW internal state tensors are strictly FP32
    assert opt.muon_opt is not None and opt.adamw_opt is not None
    for st in opt.muon_opt.state.values():
        for v in st.values():
            if isinstance(v, torch.Tensor):
                assert v.dtype == torch.float32
    for st in opt.adamw_opt.state.values():
        for k, v in st.items():
            if k in ("exp_avg", "exp_avg_sq"):
                assert v.dtype == torch.float32

    # Verify FP32 master RMSNorm weights moved smoothly off 1.0 (not frozen by BF16 ULP!)
    norm_moved = any(
        not torch.allclose(m_p, torch.ones_like(m_p))
        for name, m_p in zip(opt.routing.adamw_nodecay_names, opt.routing.adamw_nodecay_params, strict=True)
        if "norm" in name
    )
    assert norm_moved

    exported_sd = opt.export_fp32_state_dict(model)
    assert all(t.dtype == torch.float32 for t in exported_sd.values())
    assert torch.equal(exported_sd["token_embedding.weight"], exported_sd["lm_head.weight"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU BF16 trainer test")
def test_cuda_bf16_weights_and_explicit_dtype_resume_parity(tmp_path: Path) -> None:
    """Verify CUDA `explicit_dtype` and `bf16_weights` end-to-end training + 0-ULP FP32 checkpoint resume."""
    train_shards, val_shard = _write_dummy_shards(tmp_path)
    tok = _SyntheticProfileTokenizer(vocab_size=512)
    quiet = Console(file=open("/dev/null", "w", encoding="utf-8"))  # noqa: SIM115

    # 1. Explicit dtype mode (Karpathy FP32 weights + ExplicitLinear, no autocast)
    cfg_exp = PolyglotLLMConfig(
        model=LLMModelConfig(
            vocab_size=512, d_model=128, n_heads=4, n_layers=4, n_loops=2, d_ff=256, ffn_type="relu_sq", max_seq_len=64
        ),
        data=LLMDataConfig(seq_len=64, buffer_size=16),
        optim=OptimConfig(
            muon_lr=0.01, adamw_lr=0.001, warmup_steps=2, muon_ortho="polar_express", muon_ns_steps=5,
            muon_normuon=True, muon_equipartition=True, muon_subspace_torch=True, muon_torch_trace_norm=True,
        ),
        training=LLMTrainingConfig(
            output_dir=str(tmp_path / "run_explicit"),
            archive_dir=None,
            device="cuda:0",
            precision="bf16",
            explicit_dtype=True,
            bf16_weights=False,
            compile=False,
            deterministic=True,
            max_steps=3,
            device_batch_size=2,
            grad_accum_steps=2,
            eval_tokens=128,
            eval_every=3,
            save_every=3,
            core_every=0,
            sample_every=0,
            canary_prompts=[],
            ema_shadow_decay=0.95,
            ema_elastic_pull=0.04,
            homeostatic_muon_norm=-1.02,
            homeostatic_adamw_norm=-1.15,
        ),
    )
    tr_exp = LLMTrainer(
        cfg_exp, tokenizer=tok, train_shards=train_shards, val_shard=val_shard, console=quiet
    )
    assert tr_exp.explicit_dtype is True and tr_exp.bf16_weights is False
    assert all(p.dtype == torch.float32 for p in tr_exp.raw_model.parameters())
    assert isinstance(tr_exp.raw_model.lm_head, ExplicitLinear)
    res_exp = tr_exp.train()
    assert res_exp["val_loss"] > 0.0

    # 2. BF16 model weights + FP32 optimizer master weights: uninterrupted 4 steps vs stop@2 + resume->4
    def _make_bf16_cfg(out_name: str, max_steps: int) -> PolyglotLLMConfig:
        return PolyglotLLMConfig(
            model=LLMModelConfig(
                vocab_size=512, d_model=128, n_heads=4, n_layers=4, n_loops=2, d_ff=256, ffn_type="relu_sq", max_seq_len=64
            ),
            data=LLMDataConfig(seq_len=64, buffer_size=16),
            optim=OptimConfig(
                muon_lr=0.01, adamw_lr=0.001, warmup_steps=1, muon_ortho="polar_express", muon_ns_steps=5,
                muon_normuon=True, muon_equipartition=True, muon_subspace_torch=True, muon_torch_trace_norm=True,
            ),
            training=LLMTrainingConfig(
                output_dir=str(tmp_path / out_name),
                archive_dir=None,
                seed=123,
                device="cuda:0",
                precision="bf16",
                bf16_weights=True,
                compile=False,
                deterministic=True,
                max_steps=max_steps,
                device_batch_size=2,
                grad_accum_steps=2,
                eval_tokens=128,
                log_every=2,
                eval_every=2,
                save_every=2,
                core_every=0,
                sample_every=0,
                canary_prompts=[],
                ema_shadow_decay=0.95,
                ema_elastic_pull=0.04,
                homeostatic_muon_norm=-1.02,
                homeostatic_adamw_norm=-1.15,
            ),
        )

    tr_full = LLMTrainer(
        _make_bf16_cfg("bf16_full", 4),
        tokenizer=tok,
        train_shards=train_shards,
        val_shard=val_shard,
        console=quiet,
    )
    assert tr_full.bf16_weights is True
    assert all(p.dtype == torch.bfloat16 for p in tr_full.raw_model.parameters())
    assert all(p.dtype == torch.float32 for p in tr_full.optimizer.master_params)
    res_full = tr_full.train()

    # Check saved checkpoint stores lossless FP32 weights
    loaded_m, _, loaded_meta = load_llm_checkpoint(
        tmp_path / "bf16_full" / "latest.pt", device="cpu", include_optimizer=True
    )
    assert all(p.dtype == torch.float32 for p in loaded_m.parameters())
    assert isinstance(loaded_meta.get("live_model_state_dict"), dict)
    assert all(t.dtype == torch.float32 for t in loaded_meta["live_model_state_dict"].values())

    # Split run: 0 -> 2, then --resume -> 4
    tr_part1 = LLMTrainer(
        _make_bf16_cfg("bf16_split", 2),
        tokenizer=tok,
        train_shards=train_shards,
        val_shard=val_shard,
        console=quiet,
    )
    tr_part1.train()

    tr_part2 = LLMTrainer(
        _make_bf16_cfg("bf16_split", 4),
        resume_from=tmp_path / "bf16_split" / "latest.pt",
        tokenizer=tok,
        train_shards=train_shards,
        val_shard=val_shard,
        console=quiet,
    )
    res_split = tr_part2.train()

    assert res_full["val_loss"] == res_split["val_loss"]
    assert res_full["val_bpb"] == res_split["val_bpb"]
    for p_a, p_b in zip(tr_full.optimizer.master_params, tr_part2.optimizer.master_params, strict=True):
        assert torch.equal(p_a, p_b)
    for s_a, s_b in zip(tr_full._ema_shadow_fp32, tr_part2._ema_shadow_fp32, strict=True):
        assert torch.equal(s_a, s_b)


def test_compile_mode_config_validation_and_keep_model_grad_buffers() -> None:
    """`compile_mode` validates supported TorchInductor modes and `keep_model_grad_buffers` preserves `.grad` tensors."""
    for valid_mode in ("default", "max-autotune-no-cudagraphs", "max-autotune", "reduce-overhead"):
        tcfg = LLMTrainingConfig(compile_mode=valid_mode)
        assert tcfg.compile_mode == valid_mode

    with pytest.raises(ValueError, match="compile_mode"):
        LLMTrainingConfig(compile_mode="invalid-mode")

    cfg = LLMModelConfig(
        vocab_size=128,
        d_model=64,
        n_heads=4,
        n_layers=2,
        n_loops=1,
        d_ff=128,
        ffn_type="relu_sq",
        max_seq_len=32,
    )
    model = CausalTransformer(cfg)
    opt = HybridMuonAdamW(
        model,
        OptimConfig(muon_lr=0.01, adamw_lr=0.001, muon_ortho="polar_express", muon_ns_steps=5),
        compile_muon=False,
        fp32_master_weights=True,
        model_param_dtype=torch.bfloat16,
        keep_model_grad_buffers=True,
    )
    opt.ensure_grad_buffers()
    grad_ptrs = [p.grad.data_ptr() for p in opt.model_params if p.grad is not None]
    assert len(grad_ptrs) == len(opt.model_params)

    model.configure_compute_dtype(torch.bfloat16, wrap_fp32_linears=False)
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))
    opt.zero_grad(set_to_none=True)
    assert [p.grad.data_ptr() for p in opt.model_params if p.grad is not None] == grad_ptrs
    out = model(x, labels=y, return_logits=False)
    assert out.loss is not None
    out.loss.backward()
    opt.step()
    assert [p.grad.data_ptr() for p in opt.model_params if p.grad is not None] == grad_ptrs
    assert all(float(p.grad.abs().max().item()) == 0.0 for p in opt.model_params if p.grad is not None)


def test_chunked_evaluate_nll_and_bpb_matches_full_logits_zero_ulp() -> None:
    """Chunked `return_logits=False` `evaluate_nll_and_bpb` matches full-logit `NLL` & `BPB` identically."""
    torch.manual_seed(99)
    cfg = LLMModelConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_layers=2,
        n_loops=2,
        d_ff=128,
        ffn_type="relu_sq",
        max_seq_len=64,
    )
    model = CausalTransformer(cfg)
    batches = [
        (torch.randint(0, 256, (4, 64)), torch.randint(0, 256, (4, 64)))
        for _ in range(3)
    ]
    batches[0][1][0, -5:] = -1
    token_bytes = torch.randint(0, 5, (256,), dtype=torch.int64)
    token_bytes[0] = 0

    res_chunked = evaluate_nll_and_bpb(
        model,
        batches,
        token_bytes,
        device="cpu",
        precision="fp32",
        fit_temperature=False,
    )
    res_full = evaluate_nll_and_bpb(
        model,
        batches,
        token_bytes,
        device="cpu",
        precision="fp32",
        fit_temperature=True,
    )
    assert res_chunked.total_tokens == res_full.total_tokens
    assert res_chunked.total_bytes == res_full.total_bytes
    assert res_chunked.nll == pytest.approx(res_full.nll, rel=0.0, abs=1e-6)
    assert res_chunked.bpb == pytest.approx(res_full.bpb, rel=0.0, abs=1e-6)
