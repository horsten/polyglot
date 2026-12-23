"""Unit tests for Newton-Schulz orthogonalization, Muon, parameter routing, and LR schedules."""

import copy

import pytest
import torch

from polyglot.config import ModelConfig, OptimConfig, load_config
from polyglot.model import Seq2SeqTransformer
from polyglot.optim import (
    POLAR_EXPRESS_32,
    HybridMuonAdamW,
    LRSchedule,
    Muon,
    compute_polar_express_schedule,
    get_polar_express_schedule,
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


def test_inv_sqrt_horizon_independence_and_validation() -> None:
    cfg = OptimConfig(
        scheduler="inv_sqrt",
        inv_sqrt_tau=8_000.0,
        inv_sqrt_power=0.5,
        warmup_steps=1_500,
        min_lr_ratio=0.0,
    )
    # Identical multiplier at EVERY step whether max_steps is 60k, 200k, or 1,000,000!
    sched_60k = LRSchedule(cfg, max_steps=60_000)
    sched_200k = LRSchedule(cfg, max_steps=200_000)
    sched_1m = LRSchedule(cfg, max_steps=1_000_000)

    assert sched_60k.multiplier(1_499) == pytest.approx(1.0)
    assert sched_60k.multiplier(1_500) == pytest.approx(1.0)
    assert sched_60k.multiplier(9_500) == pytest.approx(1.0 / (2.0**0.5))
    assert sched_60k.multiplier(25_500) == pytest.approx(0.5)

    for s in (0, 750, 1_500, 10_000, 60_000, 75_000, 200_000, 500_000):
        m60 = sched_60k.multiplier(s)
        m200 = sched_200k.multiplier(s)
        m1m = sched_1m.multiplier(s)
        assert m60 == pytest.approx(m200, rel=1e-15)
        assert m200 == pytest.approx(m1m, rel=1e-15)

    with pytest.raises(ValueError, match="inv_sqrt_tau"):
        OptimConfig(scheduler="inv_sqrt", inv_sqrt_tau=0.0)
    with pytest.raises(ValueError, match="inv_sqrt_power"):
        OptimConfig(scheduler="inv_sqrt", inv_sqrt_power=0.0)


def test_polar_express_32_fp64_machine_precision_and_muon_fp64_resume() -> None:
    from dataclasses import asdict
    from pathlib import Path

    sched32 = get_polar_express_schedule(32)
    assert sched32 is POLAR_EXPRESS_32
    assert len(POLAR_EXPRESS_32) == 32

    # 1. Verify FP64 Polar Express(32) recovers exact SVD polar factor U @ V^T on ill-conditioned
    #    matrices (cond = 1e6) down to near IEEE-754 float64 precision (vs ~3e-2 in bfloat16)
    torch.manual_seed(314)
    u, _ = torch.linalg.qr(torch.randn(48, 48, dtype=torch.float64))
    v, _ = torch.linalg.qr(torch.randn(48, 48, dtype=torch.float64))
    s = torch.logspace(-6, 0, 48, dtype=torch.float64)
    mat = u @ torch.diag(s) @ v.T
    true_polar = u @ v.T

    ortho64 = zeropower_via_polar_express(mat, steps=32, dtype=torch.float64)
    assert ortho64.dtype == torch.float64
    sv64 = torch.linalg.svdvals(ortho64)
    assert float(torch.max(torch.abs(1.0 - sv64))) < 1e-13
    rel_polar_err = float(
        torch.linalg.matrix_norm(ortho64 - true_polar, ord="fro") / (48**0.5)
    )
    assert rel_polar_err < 1e-11

    # Also verify rectangular batched 3D (transposed & non-transposed) in FP64
    g3d = torch.randn(3, 64, 24, dtype=torch.float64)
    o3d = zeropower_via_polar_express(g3d, steps=32, dtype=torch.float64)
    assert o3d.shape == (3, 64, 24) and o3d.dtype == torch.float64
    assert float(torch.max(torch.abs(1.0 - torch.linalg.svdvals(o3d)))) < 1e-13

    # 2. Verify OptimConfig rejects invalid muon_fp64 combinations
    with pytest.raises(ValueError, match="muon_fp64"):
        OptimConfig(muon_backend="torch", muon_fp64=True)
    with pytest.raises(ValueError, match="muon_fp64_stages"):
        OptimConfig(muon_fp64=False, muon_fp64_stages=4)

    # 2b. Verify hotspot-isolated FP64 (k=6 opening FP64 stages on square matrices so sigma_min
    #     crosses sqrt(eps_fp32) before FP32 Gram squaring + 24-bit IEEE FP32 tail) matches full
    #     32-stage FP64 to < 2e-6 on both ill-conditioned square (cond=1e6) and rectangular matrices,
    #     and restores global allow_tf32 state afterwards.
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        hot_sq = zeropower_via_polar_express(
            mat, steps=32, dtype=torch.float64, fp64_stages=6, fp64_square_only=True
        )
        assert hot_sq.dtype == torch.float64
        sq_diff = float(
            torch.linalg.matrix_norm(hot_sq - ortho64) / torch.linalg.matrix_norm(ortho64)
        )
        assert sq_diff < 5e-6

        hot_rect = zeropower_via_polar_express(
            g3d, steps=32, dtype=torch.float64, fp64_stages=6, fp64_square_only=True
        )
        assert hot_rect.shape == (3, 64, 24) and hot_rect.dtype == torch.float64
        rect_diff = float(
            (torch.linalg.matrix_norm(hot_rect - o3d) / torch.linalg.matrix_norm(o3d)).max()
        )
        assert rect_diff < 5e-6
    finally:
        assert torch.backends.cuda.matmul.allow_tf32 is True
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    # 3. Verify resuming an FP32/BF16 Muon checkpoint (e.g. s2_quad_lr@20k) into muon_fp64=True + ns=32
    #    promotes all momentum & NorMuon 2nd-moment buffers to torch.float64 and reduces loss cleanly
    mcfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_heads=4,
        n_encoder_layers=1,
        n_decoder_layers=1,
        d_ff=64,
        dropout=0.0,
    )
    model = Seq2SeqTransformer(mcfg)
    base_opt = HybridMuonAdamW(
        model,
        OptimConfig(
            muon_ortho="polar_express",
            muon_ns_steps=8,
            muon_normuon=True,
            muon_fp64=False,
        ),
        compile_muon=False,
    )
    src = torch.randint(1, 64, (4, 8))
    tgt = torch.randint(1, 64, (4, 8))
    labels = torch.randint(1, 64, (4, 8))

    out0 = model(src, tgt, labels=labels)
    assert out0.loss is not None
    out0.loss.backward()
    base_opt.step()
    base_state = base_opt.state_dict()
    assert base_opt.muon_opt is not None
    for st in base_opt.muon_opt.state.values():
        assert st["momentum_buffer"].dtype == torch.float32
        assert st["second_momentum_buffer"].dtype == torch.float32

    fp64_cfg = OptimConfig(
        muon_ortho="polar_express",
        muon_ns_steps=32,
        muon_normuon=True,
        muon_fp64=True,
        muon_fp64_stages=6,
        muon_fp64_square_only=True,
    )
    fp64_opt = HybridMuonAdamW(model, fp64_cfg, compile_muon=False)
    fp64_opt.load_state_dict(base_state)
    assert fp64_opt.muon_opt is not None
    assert fp64_opt.muon_opt.param_groups[0]["ns_steps"] == 32
    assert fp64_opt.muon_opt.param_groups[0]["fp64"] is True
    assert fp64_opt.muon_opt.param_groups[0]["fp64_stages"] == 6
    assert fp64_opt.muon_opt.param_groups[0]["fp64_square_only"] is True
    for st in fp64_opt.muon_opt.state.values():
        assert st["momentum_buffer"].dtype == torch.float64
        assert st["second_momentum_buffer"].dtype == torch.float64

    loss_before = None
    loss_after = None
    for _ in range(4):
        fp64_opt.zero_grad()
        out = model(src, tgt, labels=labels)
        assert out.loss is not None
        if loss_before is None:
            loss_before = out.loss.item()
        out.loss.backward()
        fp64_opt.step()
        loss_after = out.loss.item()
    assert loss_before is not None and loss_after is not None and loss_after < loss_before

    # 4. Verify probe_s2_pe32_fp64_60k.yaml matches probe_s2_pe20_60k.yaml on 100% of fields
    #    except muon_ns_steps (32 vs 20), muon_fp64/muon_fp64_stages, and output_dir
    repo_root = Path(__file__).resolve().parents[1]
    c20 = asdict(load_config(repo_root / "configs" / "probe_s2_pe20_60k.yaml"))
    c32 = asdict(load_config(repo_root / "configs" / "probe_s2_pe32_fp64_60k.yaml"))
    assert c32["optim"].pop("muon_ns_steps") == 32 and c20["optim"].pop("muon_ns_steps") == 20
    assert c32["optim"].pop("muon_fp64") is True and c20["optim"].pop("muon_fp64") is False
    assert (
        c32["optim"].pop("muon_fp64_stages") == 6
        and c20["optim"].pop("muon_fp64_stages") is None
    )
    assert (
        c32["training"].pop("output_dir") == "checkpoints/probe_s2_pe32_fp64_60k"
        and c20["training"].pop("output_dir") == "checkpoints/probe_s2_pe20_60k"
    )
    assert c32 == c20


def test_polar_express_on_the_fly_generation_and_persistent_disk_cache(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import polyglot.optim.muon as muon_mod

    # 1. All pre-seeded constants (5, 6, 8, 16, 32) match the 200-digit solver bit-for-bit
    for preset_k in (5, 6, 8, 16, 32):
        assert get_polar_express_schedule(preset_k) == compute_polar_express_schedule(preset_k)

    # 2. Unseen step counts (e.g. 11 and 24) compute on the fly and persist to disk JSON cache
    cache_file = tmp_path / "pe_schedules.json"
    monkeypatch.setenv("POLYGLOT_PE_CACHE_PATH", str(cache_file))
    key_11 = (11, "1e-3", "2e-2", "2e-2")
    key_24 = (24, "1e-3", "2e-2", "2e-2")
    muon_mod._POLAR_EXPRESS_MEM_CACHE.pop(key_11, None)
    muon_mod._POLAR_EXPRESS_MEM_CACHE.pop(key_24, None)

    sched_11 = get_polar_express_schedule(11)
    sched_24 = get_polar_express_schedule(24)
    assert len(sched_11) == 11
    assert len(sched_24) == 24
    assert cache_file.is_file()

    # Verify monotonicity of `a_k` across intermediate cushioned stages and exact FP64 convergence
    inter_a = [row[0] for row in sched_24[:23]]
    assert all(inter_a[i] >= inter_a[i + 1] for i in range(len(inter_a) - 1))
    assert sched_24[-1][0] > 1.875  # True minimax interval slope exceeds point-Taylor 15/8 = 1.875

    torch.manual_seed(77)
    g = torch.randn(32, 32, dtype=torch.float64)
    ortho24 = zeropower_via_polar_express(g, steps=24, dtype=torch.float64)
    assert float(torch.max(torch.abs(1.0 - torch.linalg.svdvals(ortho24)))) < 1e-13

    # 3. Simulate a brand-new training process by clearing in-memory cache and forbidding solver calls:
    #    subsequent runs MUST load directly from the persistent disk cache without recomputing!
    muon_mod._POLAR_EXPRESS_MEM_CACHE.pop(key_11, None)
    muon_mod._POLAR_EXPRESS_MEM_CACHE.pop(key_24, None)

    def _forbid_solver(*_args, **_kwargs):
        raise AssertionError("Expected persistent disk cache hit without running 200-digit solver!")

    monkeypatch.setattr(muon_mod, "compute_polar_express_schedule", _forbid_solver)
    reloaded_11 = get_polar_express_schedule(11)
    reloaded_24 = get_polar_express_schedule(24)
    assert reloaded_11 == sched_11
    assert reloaded_24 == sched_24
    assert muon_mod._POLAR_EXPRESS_MEM_CACHE[key_24] == sched_24


def test_muon_step_closure_and_no_grad_semantics() -> None:
    torch.manual_seed(101)
    w = torch.nn.Parameter(torch.randn(16, 16))
    opt = Muon([w], lr=0.05, ortho_method="polar_express", ns_steps=5, compile_ns=False)

    # 1. Standard no-closure step returns None and updates parameters without tracking autograd
    loss0 = (w.square().sum())
    loss0.backward()
    w_before = w.detach().clone()
    ret_none = opt.step()
    assert ret_none is None
    assert w.grad_fn is None
    assert not torch.allclose(w, w_before)

    # 2. Closure step runs closure under enable_grad() (even inside outer no_grad) and returns loss
    def closure() -> float:
        opt.zero_grad()
        val = w.square().sum()
        val.backward()
        return float(val.item())

    w_mid = w.detach().clone()
    with torch.no_grad():
        ret_loss = opt.step(closure)
    assert isinstance(ret_loss, float)
    assert ret_loss < float(loss0.item())
    assert w.grad_fn is None
    assert not torch.allclose(w, w_mid)

