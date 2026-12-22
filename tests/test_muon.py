"""Unit tests for Newton-Schulz orthogonalization, Muon, parameter routing, and LR schedules."""

import copy

import pytest
import torch

from polyglot.config import ModelConfig, OptimConfig
from polyglot.model import Seq2SeqTransformer
from polyglot.optim import (
    HybridMuonAdamW,
    LRSchedule,
    partition_parameters,
    zeropower_via_newtonschulz5,
    zeropower_via_polar_express,
)


@pytest.mark.parametrize("shape", [(64, 64), (192, 64), (64, 192)])
def test_newton_schulz_produces_near_semi_orthogonal_matrix(shape: tuple[int, int]) -> None:
    torch.manual_seed(7)
    g = torch.randn(*shape)
    ortho = zeropower_via_newtonschulz5(g, steps=5).float()
    assert ortho.shape == shape

    # Singular values of the 5-step quintic approximation should cluster around ~[0.65, 1.25]
    singular_values = torch.linalg.svdvals(ortho)
    assert float(singular_values.min()) > 0.55
    assert float(singular_values.max()) < 1.35


def test_batched_3d_newton_schulz_matches_individual_2d() -> None:
    """Stacked 3D `(K, M, N)` Newton-Schulz must match per-matrix 2D orthogonalization."""
    torch.manual_seed(99)
    g_stack = torch.randn(6, 96, 32)
    batched_out = zeropower_via_newtonschulz5(g_stack, steps=5)
    individual_out = torch.stack([zeropower_via_newtonschulz5(g_stack[i], steps=5) for i in range(6)])
    torch.testing.assert_close(batched_out, individual_out, atol=1e-3, rtol=1e-3)


def test_parameter_routing_on_flagship_60m_model() -> None:
    """Verify 100% of hidden 2D matrices go to Muon and embeddings/norms go to AdamW."""
    cfg = ModelConfig()
    model = Seq2SeqTransformer(cfg)
    routing = partition_parameters(model)

    assert routing.total_numel == model.count_parameters() == 60_309_504
    # 6 enc layers * (4 attn + 3 swiglu) + 6 dec layers * (8 attn + 3 swiglu) = 42 + 66 = 108 matrices
    assert len(routing.muon_params) == 108
    assert routing.muon_numel == 51_904_512
    assert routing.adamw_decay_numel == 16_384 * 512  # Shared BPE token embedding
    assert routing.adamw_nodecay_numel == (6 * 2 + 6 * 3 + 2) * 512  # 32 RMSNorm vectors
    assert routing.muon_percentage == pytest.approx(86.0636, rel=1e-3)


def test_untied_embeddings_still_route_lm_head_to_adamw() -> None:
    cfg = ModelConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_encoder_layers=1,
        n_decoder_layers=1,
        d_ff=128,
        tie_embeddings=False,
    )
    model = Seq2SeqTransformer(cfg)
    routing = partition_parameters(model)
    assert all("embedding" not in n and "lm_head" not in n for n in routing.muon_names)
    assert "lm_head.weight" in routing.adamw_decay_names
    assert "encoder_embedding.weight" in routing.adamw_decay_names
    assert "decoder_embedding.weight" in routing.adamw_decay_names


def test_custom_muon_matches_pytorch_native_muon() -> None:
    """Our pure-PyTorch educational Muon must match native `torch.optim.Muon` closely."""
    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=128,
        d_model=64,
        n_heads=4,
        n_encoder_layers=1,
        n_decoder_layers=1,
        d_ff=128,
        dropout=0.0,
    )
    model_custom = Seq2SeqTransformer(cfg)
    model_native = copy.deepcopy(model_custom)

    opt_custom = HybridMuonAdamW(model_custom, OptimConfig(muon_backend="custom"))
    opt_native = HybridMuonAdamW(model_native, OptimConfig(muon_backend="torch"))

    src = torch.randint(1, 128, (4, 10))
    tgt = torch.randint(1, 128, (4, 8))
    labels = torch.randint(1, 128, (4, 8))

    initial_loss = None
    final_loss = None
    for _ in range(4):
        opt_custom.zero_grad()
        out_c = model_custom(src, tgt, labels=labels)
        assert out_c.loss is not None
        if initial_loss is None:
            initial_loss = out_c.loss.item()
        out_c.loss.backward()
        opt_custom.step()
        final_loss = out_c.loss.item()

        opt_native.zero_grad()
        out_n = model_native(src, tgt, labels=labels)
        assert out_n.loss is not None
        out_n.loss.backward()
        opt_native.step()

    assert final_loss is not None and initial_loss is not None
    assert final_loss < initial_loss
    for (name, p_c), (_, p_n) in zip(
        model_custom.named_parameters(), model_native.named_parameters(), strict=True
    ):
        torch.testing.assert_close(p_c, p_n, atol=5e-3, rtol=5e-3, msg=f"Mismatch in {name}")


def test_optimizer_state_dict_roundtrip_and_wsd_schedule() -> None:
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_heads=4,
        n_encoder_layers=1,
        n_decoder_layers=1,
        d_ff=64,
        dropout=0.0,
    )
    model = Seq2SeqTransformer(cfg)
    optim_cfg = OptimConfig(warmup_steps=10, decay_ratio=0.2, min_lr_ratio=0.1, scheduler="wsd")
    opt = HybridMuonAdamW(model, optim_cfg)
    sched = LRSchedule(optim_cfg, max_steps=100)

    assert sched.multiplier(0) == pytest.approx(0.1)
    assert sched.multiplier(9) == pytest.approx(1.0)
    assert sched.multiplier(50) == pytest.approx(1.0)  # Stable plateau
    assert sched.multiplier(100) == pytest.approx(0.1)  # Final decayed value

    sched.step_optimizer(opt, 4)
    assert opt.current_lrs()["muon"] == pytest.approx(optim_cfg.muon_lr * 0.5)

    state = opt.state_dict()
    opt2 = HybridMuonAdamW(model, optim_cfg)
    opt2.load_state_dict(state)


@pytest.mark.parametrize("steps", [8, 12, 16])
@pytest.mark.parametrize("shape", [(64, 64), (192, 64), (4, 64, 192)])
def test_polar_express_converges_singular_values_tightly_to_one(
    steps: int, shape: tuple[int, ...]
) -> None:
    torch.manual_seed(17)
    g = torch.randn(*shape)
    ortho = zeropower_via_polar_express(g, steps=steps).float()
    assert ortho.shape == shape
    sv = torch.linalg.svdvals(ortho)
    # Top 90% of singular values converge tightly around 1.00 within 8 steps;
    # by 12+ steps even extreme square-matrix Marchenko-Pastur min singular values exceed 0.96
    p10_idx = int(0.90 * (sv.size(-1) - 1))
    assert float(sv[..., p10_idx].min()) > 0.98
    assert float(sv.max()) < 1.03
    if steps >= 12:
        assert float(sv.min()) > 0.96


def test_polar_express_normuon_and_cautious_wd_step_and_state_roundtrip() -> None:
    torch.manual_seed(23)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_heads=4,
        n_encoder_layers=1,
        n_decoder_layers=1,
        d_ff=64,
        dropout=0.0,
    )
    model = Seq2SeqTransformer(cfg)
    optim_cfg = OptimConfig(
        muon_ortho="polar_express",
        muon_ns_steps=8,
        muon_lr=0.0175,
        muon_normuon=True,
        muon_beta2=0.9,
        muon_cautious_wd=True,
    )
    opt = HybridMuonAdamW(model, optim_cfg, compile_muon=False)

    src = torch.randint(1, 64, (4, 8))
    tgt = torch.randint(1, 64, (4, 8))
    labels = torch.randint(1, 64, (4, 8))

    loss0 = None
    loss_last = None
    for _ in range(5):
        opt.zero_grad()
        out = model(src, tgt, labels=labels)
        assert out.loss is not None
        if loss0 is None:
            loss0 = out.loss.item()
        out.loss.backward()
        opt.step()
        loss_last = out.loss.item()

    assert loss0 is not None and loss_last is not None and loss_last < loss0
    saved = opt.state_dict()
    opt_reloaded = HybridMuonAdamW(model, optim_cfg, compile_muon=False)
    opt_reloaded.load_state_dict(saved)


def test_wsd_linear_and_sqrt_decay_to_zero_and_resume_lr_override() -> None:
    cfg_lin = OptimConfig(
        scheduler="wsd_linear",
        warmup_steps=10,
        decay_ratio=0.4,
        min_lr_ratio=0.0,
    )
    sched_lin = LRSchedule(cfg_lin, max_steps=100)
    assert sched_lin.multiplier(9) == pytest.approx(1.0)
    assert sched_lin.multiplier(59) == pytest.approx(1.0)
    assert sched_lin.multiplier(60) == pytest.approx(1.0)
    assert sched_lin.multiplier(80) == pytest.approx(0.5)
    assert sched_lin.multiplier(100) == pytest.approx(0.0)

    cfg_sqrt = OptimConfig(
        scheduler="wsd_sqrt",
        warmup_steps=10,
        decay_ratio=0.4,
        min_lr_ratio=0.0,
    )
    sched_sqrt = LRSchedule(cfg_sqrt, max_steps=100)
    assert sched_sqrt.multiplier(60) == pytest.approx(1.0)
    assert sched_sqrt.multiplier(70) == pytest.approx(0.5)  # 1 - sqrt(0.25) = 0.5
    assert sched_sqrt.multiplier(100) == pytest.approx(0.0)

    # Verify load_state_dict keeps momentum buffers while applying overridden OptimConfig LRs/ns_steps
    mcfg = ModelConfig(
        vocab_size=64, d_model=32, n_heads=4, n_encoder_layers=1, n_decoder_layers=1, d_ff=64
    )
    model = Seq2SeqTransformer(mcfg)
    opt_orig = HybridMuonAdamW(
        model,
        OptimConfig(muon_ortho="polar_express", muon_ns_steps=16, muon_lr=0.0175, adamw_lr=6e-4),
        compile_muon=False,
    )
    state = opt_orig.state_dict()

    tail_cfg = OptimConfig(
        muon_ortho="polar_express",
        muon_ns_steps=8,
        muon_lr=0.00175,
        adamw_lr=6e-5,
    )
    opt_resumed = HybridMuonAdamW(model, tail_cfg, compile_muon=False)
    opt_resumed.load_state_dict(state)
    assert opt_resumed.current_lrs()["muon"] == pytest.approx(0.00175)
    assert opt_resumed.current_lrs()["adamw"] == pytest.approx(6e-5)
    assert opt_resumed.muon_opt is not None
    assert opt_resumed.muon_opt.param_groups[0]["ns_steps"] == 8


def test_wsd_quad_and_coupled_isoradius_weight_decay() -> None:
    cfg_iso = OptimConfig(
        muon_ortho="polar_express",
        muon_ns_steps=8,
        muon_lr=0.02,
        muon_weight_decay=0.025,
        muon_wd_schedule="coupled_lr",
        adamw_lr=6e-4,
        adamw_weight_decay=0.01,
        scheduler="wsd_quad",
        warmup_steps=10,
        decay_ratio=1.0,
        min_lr_ratio=0.0,
    )
    sched = LRSchedule(cfg_iso, max_steps=110)
    assert sched.multiplier(9) == pytest.approx(1.0)
    assert sched.multiplier(10) == pytest.approx(1.0)
    assert sched.multiplier(60) == pytest.approx(0.25)  # (1 - 0.5)^2 = 0.25 -> sqrt(m) = 0.5
    assert sched.multiplier(110) == pytest.approx(0.0)

    mcfg = ModelConfig(
        vocab_size=64, d_model=32, n_heads=4, n_encoder_layers=1, n_decoder_layers=1, d_ff=64
    )
    model = Seq2SeqTransformer(mcfg)
    opt = HybridMuonAdamW(model, cfg_iso, compile_muon=False)
    sched.step_optimizer(opt, 60)  # multiplier = 0.25
    assert opt.current_lrs()["muon"] == pytest.approx(0.02 * 0.25)
    assert opt.muon_opt is not None
    assert opt.muon_opt.param_groups[0]["weight_decay"] == pytest.approx(0.025 * 0.25)
    # Ratio lr / wd stays invariant at 0.02 / 0.025 = 0.8 (Iso-Radius property!)
    ratio = opt.muon_opt.param_groups[0]["lr"] / opt.muon_opt.param_groups[0]["weight_decay"]
    assert ratio == pytest.approx(0.02 / 0.025)
    # AdamW weight_decay remains constant
    assert opt.adamw_opt is not None
    assert opt.adamw_opt.param_groups[0]["weight_decay"] == pytest.approx(0.01)


def test_wsd_power_and_tempered_coupled_wd_floor() -> None:
    cfg = OptimConfig(
        muon_ortho="polar_express",
        muon_ns_steps=8,
        muon_lr=0.0175,
        muon_weight_decay=0.025,
        muon_wd_schedule="coupled_lr",
        muon_wd_min_ratio=0.35,
        adamw_lr=0.0015,
        adamw_weight_decay=0.025,
        scheduler="wsd_power",
        wsd_power=1.5,
        warmup_steps=10,
        decay_ratio=1.0,
        min_lr_ratio=0.0,
    )
    sched = LRSchedule(cfg, max_steps=110)
    assert sched.multiplier(10) == pytest.approx(1.0)
    assert sched.multiplier(60) == pytest.approx(0.5**1.5)
    assert sched.multiplier(110) == pytest.approx(0.0)

    mcfg = ModelConfig(
        vocab_size=64, d_model=32, n_heads=4, n_encoder_layers=1, n_decoder_layers=1, d_ff=64
    )
    model = Seq2SeqTransformer(mcfg)
    opt = HybridMuonAdamW(model, cfg, compile_muon=False)
    sched.step_optimizer(opt, 110)  # multiplier = 0.0 -> wd hits 0.35 * 0.025 floor
    assert opt.muon_opt is not None
    assert opt.muon_opt.param_groups[0]["weight_decay"] == pytest.approx(0.025 * 0.35)


def test_wsd_hybrid_c1_continuity_monotonicity_and_validation() -> None:
    cfg = OptimConfig(
        scheduler="wsd_hybrid",
        hybrid_knee_ratio=0.36,
        hybrid_knee_lr_ratio=0.22,
        warmup_steps=100,
        decay_ratio=1.0,
        min_lr_ratio=0.0,
    )
    sched = LRSchedule(cfg, max_steps=10_100)  # 10,000 decay steps; knee at step 3,700
    assert sched.multiplier(100) == pytest.approx(1.0)
    assert sched.multiplier(3_700) == pytest.approx(0.22)
    assert sched.multiplier(10_100) == pytest.approx(0.0)

    # Strictly monotonically decreasing across the entire warmdown (no flat tail)
    vals = [sched.multiplier(s) for s in range(100, 10_101)]
    assert all(vals[i] > vals[i + 1] for i in range(len(vals) - 1))

    # C1 tangent continuity across the knee at step 3,700:
    # Left discrete slope (3699 -> 3700) matches right linear slope (3700 -> 3701) up to O(1/N) curvature
    slope_left = sched.multiplier(3_700) - sched.multiplier(3_699)
    slope_right = sched.multiplier(3_701) - sched.multiplier(3_700)
    expected_linear_slope = -0.22 / (0.64 * 10_000)
    assert slope_right == pytest.approx(expected_linear_slope, rel=1e-9)
    assert slope_left == pytest.approx(slope_right, rel=2e-3)

    # Nonzero linear terminal slope in the final step (no quadratic dead zone)
    slope_end = sched.multiplier(10_100) - sched.multiplier(10_099)
    assert slope_end == pytest.approx(expected_linear_slope, rel=1e-9)

    # Degenerate boundary m_k == 1 - p_k reduces identically to wsd_linear
    cfg_deg = OptimConfig(
        scheduler="wsd_hybrid",
        hybrid_knee_ratio=0.4,
        hybrid_knee_lr_ratio=0.6,
        warmup_steps=0,
        decay_ratio=1.0,
        min_lr_ratio=0.0,
    )
    sched_deg = LRSchedule(cfg_deg, max_steps=100)
    for s in (0, 20, 40, 75, 100):
        assert sched_deg.multiplier(s) == pytest.approx(1.0 - s / 100.0)

    # Invalid m_k > 1 - p_k is rejected by OptimConfig validation
    with pytest.raises(ValueError, match="hybrid_knee_lr_ratio"):
        OptimConfig(
            scheduler="wsd_hybrid",
            hybrid_knee_ratio=0.5,
            hybrid_knee_lr_ratio=0.6,
        )




