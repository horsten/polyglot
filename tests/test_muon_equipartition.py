"""CPU unit tests for Angular Equipartition Muon (`optim.muon_equipartition`) and `ckpt['metrics']` scalar exports."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rich.console import Console
import torch
import torch.nn as nn

from polyglot.checkpoint import load_checkpoint
from polyglot.config import (
    DataConfig,
    ModelConfig,
    MuonLRScaleType,
    OptimConfig,
    PolyglotConfig,
    TrainingConfig,
    load_config,
)
from polyglot.llm.checkpoint import load_llm_checkpoint
from polyglot.llm.config import (
    LLMDataConfig,
    LLMModelConfig,
    LLMTrainingConfig,
    PolyglotLLMConfig,
    load_llm_config,
)
from polyglot.llm.reporting import _describe_llm_optimizer, extract_llm_feature_tags
from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.llm.trainer import LLMTrainer
from polyglot.model import Seq2SeqTransformer
from polyglot.optim import HybridMuonAdamW, Muon
from polyglot.optim.muon import _run_orthogonalizer, compute_muon_lr_scale
from polyglot.reporting import _describe_optimizer, _extract_run_feature_tags
from polyglot.training import Trainer


def _make_scaled_matrix(
    shape: tuple[int, int],
    target_norm: float,
    *,
    seed: int,
    dtype: torch.dtype = torch.float32,
) -> nn.Parameter:
    gen = torch.Generator().manual_seed(seed)
    raw = torch.randn(shape, generator=gen, dtype=torch.float64)
    if target_norm == 0.0:
        scaled = torch.zeros(shape, dtype=dtype)
    else:
        cur = torch.linalg.matrix_norm(raw, ord="fro")
        scaled = (raw * (target_norm / cur)).to(dtype=dtype)
    return nn.Parameter(scaled)


def _assign_deterministic_grads(params: list[nn.Parameter], *, seed: int = 900) -> None:
    for idx, p in enumerate(params):
        if not p.requires_grad:
            continue
        gen = torch.Generator().manual_seed(seed + idx * 17)
        p.grad = torch.randn(p.shape, generator=gen, dtype=torch.float64).to(dtype=p.dtype)


def test_equipartition_false_is_bit_exact_to_unmodified_baseline() -> None:
    """`equipartition=False` (default) must be 0-ULP bit-for-bit identical to baseline Muon."""
    specs = [((64, 64), 2.0), ((64, 64), 20.0), ((256, 64), 50.0), ((64, 256), 12.0)]

    for use_normuon, use_cautious, use_fp64, wd in (
        (False, False, False, 0.01),
        (True, False, False, 0.02),
        (True, True, False, 0.03),
        (True, True, True, 0.02),
    ):
        ps_a = [
            _make_scaled_matrix(sh, nm, seed=10 + i, dtype=torch.float32)
            for i, (sh, nm) in enumerate(specs)
        ]
        ps_b = [nn.Parameter(p.detach().clone()) for p in ps_a]

        opt = Muon(
            ps_a,
            lr=0.02,
            weight_decay=wd,
            momentum=0.95,
            nesterov=True,
            ns_steps=8,
            ortho_method="polar_express",
            normuon=use_normuon,
            beta2=0.9,
            cautious_wd=use_cautious,
            fp64=use_fp64,
            equipartition=False,
            compile_ns=False,
        )
        assert opt.defaults["equipartition"] is False

        # Verify manual reference execution matches `equipartition=False` to 0 ULP on step 1 (zero init momentum)
        _assign_deterministic_grads(ps_a, seed=500)
        for pa_i, pb_i in zip(ps_a, ps_b, strict=True):
            pb_i.grad = pa_i.grad.detach().clone()  # type: ignore[union-attr]

        opt.step()

        # Also verify explicit `equipartition=False` vs omitted kwarg default produce identical tensors across 3 steps
        ps_default = [
            _make_scaled_matrix(sh, nm, seed=10 + i, dtype=torch.float32)
            for i, (sh, nm) in enumerate(specs)
        ]
        ps_explicit = [nn.Parameter(p.detach().clone()) for p in ps_default]
        opt_def = Muon(
            ps_default,
            lr=0.02,
            weight_decay=wd,
            ns_steps=8,
            ortho_method="polar_express",
            normuon=use_normuon,
            cautious_wd=use_cautious,
            fp64=use_fp64,
            compile_ns=False,
        )
        opt_exp = Muon(
            ps_explicit,
            lr=0.02,
            weight_decay=wd,
            ns_steps=8,
            ortho_method="polar_express",
            normuon=use_normuon,
            cautious_wd=use_cautious,
            fp64=use_fp64,
            equipartition=False,
            compile_ns=False,
        )
        for step_idx in range(3):
            _assign_deterministic_grads(ps_default, seed=700 + step_idx * 31)
            for pd_i, pe_i in zip(ps_default, ps_explicit, strict=True):
                pe_i.grad = pd_i.grad.detach().clone()  # type: ignore[union-attr]
            opt_def.step()
            opt_exp.step()
            for pd_i, pe_i in zip(ps_default, ps_explicit, strict=True):
                assert torch.equal(pd_i, pe_i)
            if step_idx == 0:
                for pa_i, pb_init, pd_i_chk in zip(ps_a, ps_b, ps_default, strict=True):
                    assert torch.isfinite(pa_i).all() and not torch.equal(pa_i, pb_init)
                    assert torch.isfinite(pd_i_chk).all()

    # Exact 0-ULP check against manual pre-EquiMuon bucket math
    ps_manual_in = [
        _make_scaled_matrix(sh, nm, seed=42 + i, dtype=torch.float32)
        for i, (sh, nm) in enumerate(specs)
    ]
    ps_opt_in = [nn.Parameter(p.detach().clone()) for p in ps_manual_in]
    _assign_deterministic_grads(ps_manual_in, seed=1234)
    for pm, po in zip(ps_manual_in, ps_opt_in, strict=True):
        po.grad = pm.grad.detach().clone()  # type: ignore[union-attr]

    opt_check = Muon(
        ps_opt_in,
        lr=0.02,
        weight_decay=0.01,
        momentum=0.95,
        nesterov=True,
        ns_steps=8,
        ortho_method="polar_express",
        equipartition=False,
        compile_ns=False,
    )
    opt_check.step()

    # Reconstruct exact bucketed step 1 manually
    by_shape: dict[torch.Size, list[nn.Parameter]] = {}
    for p in ps_manual_in:
        by_shape.setdefault(p.shape, []).append(p)
    with torch.no_grad():
        for shape, plist in by_shape.items():
            gs = [p.grad for p in plist]
            bufs = [torch.zeros_like(p) for p in plist]
            torch._foreach_mul_(bufs, 0.95)
            torch._foreach_add_(bufs, gs)  # type: ignore[arg-type]
            upd = torch._foreach_add(gs, bufs, alpha=0.95)  # type: ignore[arg-type]
            ortho = _run_orthogonalizer(
                torch.stack(upd, dim=0),
                method="polar_express",
                steps=8,
                eps=1e-7,
                dtype=torch.bfloat16,
                use_compile=False,
            )
            eff_lr = 0.02 * compute_muon_lr_scale(shape, "spectral")
            torch._foreach_mul_(plist, 1.0 - 0.02 * 0.01)
            torch._foreach_add_(plist, list(ortho.to(torch.float32).unbind(0)), alpha=-eff_lr)

    for pm, po in zip(ps_manual_in, ps_opt_in, strict=True):
        assert torch.equal(pm, po)


@pytest.mark.parametrize("lr_scale_mode", ["spectral", "rms_adamw", "none"])
@pytest.mark.parametrize("use_normuon", [False, True])
def test_equipartition_equalizes_angular_velocity_and_conserves_step_energy(
    lr_scale_mode: MuonLRScaleType,
    use_normuon: bool,
) -> None:
    """Across heterogeneous shapes & norms, `equipartition=True` equalizes `||dW||/||W||` and conserves `sum ||dW||^2`."""
    specs = [
        ((64, 64), 2.0),
        ((64, 64), 20.0),
        ((256, 64), 50.0),
        ((64, 256), 12.0),
    ]
    ps_base = [
        _make_scaled_matrix(sh, nm, seed=100 + i, dtype=torch.float32)
        for i, (sh, nm) in enumerate(specs)
    ]
    ps_equi = [nn.Parameter(p.detach().clone()) for p in ps_base]
    w0_snapshots = [p.detach().clone() for p in ps_base]

    _assign_deterministic_grads(ps_base, seed=2026)
    for pb, pe in zip(ps_base, ps_equi, strict=True):
        pe.grad = pb.grad.detach().clone()  # type: ignore[union-attr]

    lr = 0.02
    opt_base = Muon(
        ps_base,
        lr=lr,
        weight_decay=0.0,
        ns_steps=8,
        lr_scale=lr_scale_mode,
        ortho_method="polar_express",
        normuon=use_normuon,
        equipartition=False,
        compile_ns=False,
    )
    opt_equi = Muon(
        ps_equi,
        lr=lr,
        weight_decay=0.0,
        ns_steps=8,
        lr_scale=lr_scale_mode,
        ortho_method="polar_express",
        normuon=use_normuon,
        equipartition=True,
        compile_ns=False,
    )

    opt_base.step()
    opt_equi.step()

    base_dw_norms = [
        float(torch.linalg.matrix_norm(p.detach() - w0, ord="fro"))
        for p, w0 in zip(ps_base, w0_snapshots, strict=True)
    ]
    equi_dw_norms = [
        float(torch.linalg.matrix_norm(p.detach() - w0, ord="fro"))
        for p, w0 in zip(ps_equi, w0_snapshots, strict=True)
    ]
    w0_norms = [float(torch.linalg.matrix_norm(w0, ord="fro")) for w0 in w0_snapshots]

    base_ang = [dw / w for dw, w in zip(base_dw_norms, w0_norms, strict=True)]
    equi_ang = [dw / w for dw, w in zip(equi_dw_norms, w0_norms, strict=True)]

    # Standard Muon suffers >10x angular velocity disparity between ||W||=2 and ||W||=20/50
    assert max(base_ang) / min(base_ang) > 10.0

    # EquiMuon equalizes angular velocity across all shapes and norms to within < 3% (BF16 PE-8)
    assert max(equi_ang) / min(equi_ang) < 1.03

    # Total squared Euclidean update energy sum_i ||dW_i||_F^2 is conserved within 3%
    energy_base = sum(dw * dw for dw in base_dw_norms)
    energy_equi = sum(dw * dw for dw in equi_dw_norms)
    assert abs(energy_equi - energy_base) / energy_base < 0.03


@pytest.mark.parametrize("use_normuon", [False, True])
def test_equipartition_exact_invariants_at_machine_precision_fp64(use_normuon: bool) -> None:
    """When `fp64=True, ns_steps=32` yields exact orthogonal factors (`||O_i||_F = sqrt(d_min)`), invariants hold to `< 1e-5`."""
    specs = [
        ((64, 64), 2.0),
        ((64, 64), 20.0),
        ((256, 64), 50.0),
        ((64, 256), 12.0),
    ]
    ps_base = [
        _make_scaled_matrix(sh, nm, seed=300 + i, dtype=torch.float64)
        for i, (sh, nm) in enumerate(specs)
    ]
    ps_equi = [nn.Parameter(p.detach().clone()) for p in ps_base]
    w0_snapshots = [p.detach().clone() for p in ps_base]

    _assign_deterministic_grads(ps_base, seed=4096)
    for pb, pe in zip(ps_base, ps_equi, strict=True):
        pe.grad = pb.grad.detach().clone()  # type: ignore[union-attr]

    lr = 0.015
    opt_base = Muon(
        ps_base,
        lr=lr,
        weight_decay=0.0,
        ns_steps=32,
        lr_scale="spectral",
        ortho_method="polar_express",
        normuon=use_normuon,
        fp64=True,
        equipartition=False,
        compile_ns=False,
    )
    opt_equi = Muon(
        ps_equi,
        lr=lr,
        weight_decay=0.0,
        ns_steps=32,
        lr_scale="spectral",
        ortho_method="polar_express",
        normuon=use_normuon,
        fp64=True,
        equipartition=True,
        compile_ns=False,
    )

    opt_base.step()
    opt_equi.step()

    u0_sq = sum(
        (compute_muon_lr_scale(sh, "spectral") ** 2) * min(sh[0], sh[1])
        for sh, _ in specs
    )
    expected_energy = (lr * lr) * u0_sq
    r_tot = math.sqrt(sum(nm * nm for _, nm in specs))
    expected_ang = lr * math.sqrt(u0_sq) / r_tot

    base_energy = sum(
        float(torch.linalg.matrix_norm(p.detach() - w0, ord="fro") ** 2)
        for p, w0 in zip(ps_base, w0_snapshots, strict=True)
    )
    equi_dw = [
        float(torch.linalg.matrix_norm(p.detach() - w0, ord="fro"))
        for p, w0 in zip(ps_equi, w0_snapshots, strict=True)
    ]
    equi_energy = sum(dw * dw for dw in equi_dw)
    equi_ang = [
        dw / float(torch.linalg.matrix_norm(w0, ord="fro"))
        for dw, w0 in zip(equi_dw, w0_snapshots, strict=True)
    ]

    assert abs(equi_energy - base_energy) / base_energy < 1e-5
    assert abs(equi_energy - expected_energy) / expected_energy < 1e-5
    assert max(equi_ang) / min(equi_ang) - 1.0 < 1e-5
    for ang in equi_ang:
        assert abs(ang - expected_ang) / expected_ang < 1e-5


def test_equipartition_all_update_branches_and_zero_item_syncs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `cautious_wd`, `coherence_gamma`, `fp64` mixed-dtype branches, and zero `.item()` calls in `Muon.step()`."""
    specs = [((32, 32), 3.0), ((64, 32), 18.0), ((32, 64), 9.0)]

    real_item = torch.Tensor.item
    item_calls = 0

    def _forbid_item(self: torch.Tensor):
        nonlocal item_calls
        item_calls += 1
        return real_item(self)

    for dtype, use_fp64, use_cautious, coh_gamma in (
        (torch.float32, False, False, 0.0),
        (torch.bfloat16, False, False, 0.0),
        (torch.float32, False, True, 0.0),
        (torch.float32, False, False, 0.25),
        (torch.float32, True, False, 0.0),
        (torch.float32, True, True, 0.25),
    ):
        ps = [
            _make_scaled_matrix(sh, nm, seed=600 + i, dtype=dtype)
            for i, (sh, nm) in enumerate(specs)
        ]
        # Include an inactive parameter (`grad=None`) to ensure inactive params are skipped cleanly
        p_frozen = _make_scaled_matrix((32, 32), 100.0, seed=999, dtype=dtype)
        frozen_before = p_frozen.detach().clone()

        opt = Muon(
            [*ps, p_frozen],
            lr=0.02,
            weight_decay=0.05,
            ns_steps=5,
            ortho_method="polar_express",
            normuon=True,
            cautious_wd=use_cautious,
            fp64=use_fp64,
            coherence_gamma=coh_gamma,
            equipartition=True,
            compile_ns=False,
        )

        _assign_deterministic_grads(ps, seed=810)
        p_frozen.grad = None

        monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
        try:
            opt.step()
        finally:
            monkeypatch.setattr(torch.Tensor, "item", real_item)

        assert item_calls == 0, "Muon.step(equipartition=True) must execute with zero .item() syncs"
        assert torch.equal(p_frozen, frozen_before)
        for p in ps:
            assert torch.isfinite(p).all()


def test_equipartition_zero_initialized_matrix_safety_floor() -> None:
    """Zero-initialized matrices must receive a finite safety-floor step without NaNs while conserving total energy."""
    # Case A: 1 zero-initialized matrix alongside heterogeneous non-zero matrices
    specs = [
        ((64, 64), 0.0),
        ((64, 64), 2.0),
        ((256, 64), 50.0),
        ((64, 256), 12.0),
    ]
    ps = [
        _make_scaled_matrix(sh, nm, seed=50 + i, dtype=torch.float64)
        for i, (sh, nm) in enumerate(specs)
    ]
    w0 = [p.detach().clone() for p in ps]
    _assign_deterministic_grads(ps, seed=777)

    lr = 0.02
    opt = Muon(
        ps,
        lr=lr,
        weight_decay=0.0,
        ns_steps=32,
        ortho_method="polar_express",
        fp64=True,
        equipartition=True,
        compile_ns=False,
    )
    opt.step()

    dw_norms = [
        float(torch.linalg.matrix_norm(p.detach() - w_init, ord="fro"))
        for p, w_init in zip(ps, w0, strict=True)
    ]
    assert all(math.isfinite(x) and x > 0.0 for x in dw_norms)

    # Zero-init matrix gets the exact safety floor `(1e-4 / sqrt(M)) * R_raw` share of step radius
    r_raw = math.sqrt(0.0**2 + 2.0**2 + 50.0**2 + 12.0**2)
    expected_floor = (1e-4 / math.sqrt(4.0)) * r_raw
    u0 = math.sqrt(
        sum(
            (compute_muon_lr_scale(sh, "spectral") ** 2) * min(sh[0], sh[1])
            for sh, _ in specs
        )
    )
    r_tot_eff = math.sqrt(expected_floor**2 + r_raw**2)
    assert dw_norms[0] == pytest.approx(lr * u0 * expected_floor / r_tot_eff, rel=1e-6)
    # Total squared Euclidean energy is still conserved identically!
    assert sum(d * d for d in dw_norms) == pytest.approx((lr * u0) ** 2, rel=1e-6)

    # Case B: All matrices zero-initialized (degenerate origin) -> zero NaNs/Infs, finite escape step
    ps_all_zero = [
        _make_scaled_matrix((32, 32), 0.0, seed=1 + i, dtype=torch.float32)
        for i in range(3)
    ]
    _assign_deterministic_grads(ps_all_zero, seed=888)
    opt_zero = Muon(ps_all_zero, lr=0.02, weight_decay=0.0, equipartition=True, compile_ns=False)
    opt_zero.step()
    for pz in ps_all_zero:
        assert torch.isfinite(pz).all()
        assert float(torch.linalg.matrix_norm(pz.detach(), ord="fro")) > 0.0


def test_config_yaml_parsing_torch_backend_guard_resume_and_report_badges(
    tmp_path: Path,
) -> None:
    """Verify `OptimConfig`, YAML/CLI parsing on Seq2Seq + LLM, `torch` backend error, resume, and `EquiMuon` badges."""
    # Default is False
    assert OptimConfig().muon_equipartition is False

    # Non-bool rejected
    with pytest.raises(ValueError, match="muon_equipartition must be a bool"):
        OptimConfig(muon_equipartition=1)  # type: ignore[arg-type]

    # `muon_backend='torch'` rejected in OptimConfig.__post_init__ AND HybridMuonAdamW.__init__
    with pytest.raises(
        ValueError,
        match="optim.muon_equipartition=True requires optim.muon_backend='custom'",
    ):
        OptimConfig(muon_backend="torch", muon_equipartition=True)

    mcfg = ModelConfig(
        vocab_size=64, d_model=32, n_heads=4, n_encoder_layers=1, n_decoder_layers=1, d_ff=64
    )
    small_model = Seq2SeqTransformer(mcfg)
    mutated_cfg = OptimConfig(muon_backend="custom", muon_equipartition=True)
    mutated_cfg.muon_backend = "torch"
    with pytest.raises(
        ValueError,
        match="optim.muon_equipartition=True requires optim.muon_backend='custom'",
    ):
        HybridMuonAdamW(small_model, mutated_cfg, compile_muon=False)

    # Seq2Seq YAML roundtrip + CLI `--set` override
    seq_yaml = tmp_path / "seq2seq_equi.yaml"
    seq_cfg = load_config(overrides=["optim.muon_equipartition=true"])
    assert seq_cfg.optim.muon_equipartition is True
    seq_cfg.save_yaml(seq_yaml)
    seq_reloaded = load_config(seq_yaml)
    assert seq_reloaded.optim.muon_equipartition is True

    # LLM YAML roundtrip + CLI `--set` override
    llm_yaml = tmp_path / "llm_equi.yaml"
    llm_cfg = load_llm_config(overrides=["optim.muon_equipartition=true"])
    assert llm_cfg.optim.muon_equipartition is True
    llm_cfg.save_yaml(llm_yaml)
    llm_reloaded = load_llm_config(llm_yaml)
    assert llm_reloaded.optim.muon_equipartition is True

    # Resuming a baseline `muon_equipartition=False` optimizer state into `muon_equipartition=True`
    opt_base = HybridMuonAdamW(
        small_model, OptimConfig(muon_equipartition=False), compile_muon=False
    )
    saved_opt_sd = copy.deepcopy(opt_base.state_dict())
    # Also simulate pre-EquiMuon historical checkpoints whose param_groups lack `"equipartition"`
    assert saved_opt_sd["muon"] is not None
    saved_opt_sd["muon"]["param_groups"][0].pop("equipartition", None)

    opt_resumed = HybridMuonAdamW(
        small_model, OptimConfig(muon_equipartition=True), compile_muon=False
    )
    opt_resumed.load_state_dict(saved_opt_sd)
    assert opt_resumed.muon_opt is not None
    assert opt_resumed.muon_opt.param_groups[0]["equipartition"] is True

    # Report badges (`EquiMuon`) in both Seq2Seq (`polyglot.reporting`) and Causal LLM (`polyglot.llm.reporting`)
    seq_tags_off = {t["label"] for t in _extract_run_feature_tags(PolyglotConfig())}
    seq_tags_on = {t["label"] for t in _extract_run_feature_tags(seq_reloaded)}
    assert "EquiMuon" not in seq_tags_off
    assert "EquiMuon" in seq_tags_on
    assert "equipartition" in _describe_optimizer(seq_reloaded)

    llm_tags_off = {t["label"] for t in extract_llm_feature_tags(PolyglotLLMConfig())}
    llm_tags_on = {t["label"] for t in extract_llm_feature_tags(llm_reloaded)}
    assert "EquiMuon" not in llm_tags_off
    assert "EquiMuon" in llm_tags_on
    assert "equipartition" in _describe_llm_optimizer(llm_reloaded)


def test_plaintext_controller_scalars_in_saved_checkpoints_llm_and_seq2seq(
    tmp_path: Path,
) -> None:
    """Both `LLMTrainer` and Seq2Seq `Trainer` must export live controller scalars into `ckpt['metrics']`."""
    expected_keys = {
        "muon_frob",
        "adamw_frob",
        "homeo_muon_wd",
        "homeo_adamw_wd",
        "carnot_c",
        "ema_beta_eff",
    }

    # 1. Causal LLM (`LLMTrainer` -> `save_llm_checkpoint`)
    shard_dir = tmp_path / "llm_shards"
    shard_dir.mkdir(parents=True)
    docs = [
        f"Document {i}: Angular equipartition prevents inverse-radius Layer-0 overheating."
        for i in range(32)
    ]
    for s_name in ("shard_00000.parquet", "shard_06542.parquet"):
        pq.write_table(pa.table({"text": docs}), shard_dir / s_name, row_group_size=8)
    tok = LLMTokenizer.from_tiktoken("gpt2")
    llm_out = tmp_path / "ckpt_llm"
    llm_cfg = PolyglotLLMConfig(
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
            buffer_size=8,
            tokenizer_threads=1,
            tokenizer_batch_size=8,
        ),
        optim=OptimConfig(
            muon_lr=0.02,
            adamw_lr=0.002,
            muon_equipartition=True,
            warmup_steps=1,
            scheduler="constant",
        ),
        training=LLMTrainingConfig(
            output_dir=str(llm_out),
            archive_dir=None,
            device="cpu",
            precision="fp32",
            compile=False,
            max_steps=2,
            device_batch_size=2,
            log_every=1,
            eval_every=2,
            save_every=2,
            eval_tokens=64,
            core_every=0,
            sample_every=0,
            canary_prompts=[],
            ema_shadow_decay=0.95,
            ema_elastic_pull=0.05,
            homeostatic_muon_norm=0.5,  # Tight cap so homeo_muon_wd > 0 immediately
            homeostatic_adamw_norm=0.5,  # Tight cap so homeo_adamw_wd > 0 immediately
            homeostatic_wd_gain=0.25,
            carnot_control=True,
            carnot_monitor_sequences=4,
        ),
    )
    LLMTrainer(llm_cfg, tokenizer=tok, console=Console(quiet=True)).train()

    _, loaded_llm_cfg, llm_meta = load_llm_checkpoint(
        llm_out / "best.pt", device="cpu", include_optimizer=False
    )
    assert loaded_llm_cfg.optim.muon_equipartition is True
    assert llm_meta["trainer_state"] is None  # Selective load did NOT unpickle trainer_state!
    llm_m = llm_meta["metrics"]
    assert expected_keys.issubset(llm_m.keys())
    assert llm_m["muon_frob"] > 0.5
    assert llm_m["adamw_frob"] > 0.5
    assert llm_m["homeo_muon_wd"] > 0.0
    assert llm_m["homeo_adamw_wd"] > 0.0
    assert llm_m["ema_beta_eff"] > 0.0

    # 2. Seq2Seq (`Trainer` -> `save_checkpoint`)
    corpus_path = tmp_path / "mini_seq.jsonl"
    pairs = [
        ("Godmorgen København!", "Good morning Copenhagen!"),
        ("Rødgrød med fløde smager godt.", "Red berry pudding with cream tastes good."),
    ]
    corpus_path.write_text(
        "\n".join(
            json.dumps({"da": pairs[i % 2][0], "en": pairs[i % 2][1]}, ensure_ascii=False)
            for i in range(24)
        )
        + "\n",
        encoding="utf-8",
    )
    seq_out = tmp_path / "ckpt_seq"
    seq_cfg = PolyglotConfig(
        model=ModelConfig(
            vocab_size=320,
            d_model=64,
            n_heads=4,
            n_encoder_layers=1,
            n_decoder_layers=1,
            d_ff=128,
            max_seq_len=32,
            dropout=0.0,
        ),
        data=DataConfig(
            dataset_name=str(corpus_path),
            data_dir=str(tmp_path / "seq_data"),
            direction="both",
            deduplicate=False,
            min_token_frequency=1,
            num_workers=0,
        ),
        optim=OptimConfig(
            muon_lr=0.02,
            adamw_lr=0.002,
            muon_equipartition=True,
            warmup_steps=1,
        ),
        training=TrainingConfig(
            output_dir=str(seq_out),
            device="cpu",
            precision="fp32",
            compile=False,
            max_steps=2,
            batch_size=4,
            label_smoothing=0.0,
            log_every=1,
            eval_every=2,
            save_every=2,
            eval_bleu_samples=2,
            canary_prompts=[],
            ema_shadow_decay=0.95,
            ema_elastic_pull=0.05,
            homeostatic_muon_norm=0.5,
            homeostatic_adamw_norm=0.5,
            homeostatic_wd_gain=0.25,
            carnot_control=True,
        ),
    )
    Trainer(seq_cfg, console=Console(quiet=True)).train()

    _, _, loaded_seq_cfg, seq_meta = load_checkpoint(
        seq_out / "best.pt", device="cpu", include_optimizer=False
    )
    assert loaded_seq_cfg.optim.muon_equipartition is True
    seq_m = seq_meta["metrics"]
    assert expected_keys.issubset(seq_m.keys())
    assert seq_m["muon_frob"] > 0.5
    assert seq_m["adamw_frob"] > 0.5
    assert seq_m["homeo_muon_wd"] > 0.0
    assert seq_m["homeo_adamw_wd"] > 0.0
    assert seq_m["ema_beta_eff"] > 0.0


def test_muon_pe_l0_rescues_deep_tail_and_promotes_on_resume() -> None:
    """`muon_pe_l0='1e-6'` with `ns_steps=12` rescues `1e-5` singular modes and promotes cleanly via `load_state_dict`."""
    cfg_old = OptimConfig(
        muon_backend="custom",
        muon_ortho="polar_express",
        muon_ns_steps=8,
        muon_pe_l0="1e-3",
        muon_lr=0.01,
    )
    cfg_new = OptimConfig(
        muon_backend="custom",
        muon_ortho="polar_express",
        muon_ns_steps=12,
        muon_pe_l0=1e-6,  # type: ignore[arg-type]  # verify float->str normalization
        muon_lr=0.01,
    )
    assert cfg_new.muon_pe_l0 == "1e-6"

    with pytest.raises(ValueError, match="muon_pe_l0"):
        OptimConfig(muon_pe_l0="1.5")

    # Construct ill-conditioned 16x16 gradient with 1 dominant mode (1.0) and 15 deep-tail modes (2e-5)
    g = torch.Generator().manual_seed(77)
    u, _ = torch.linalg.qr(torch.randn(16, 16, generator=g, dtype=torch.float32))
    v, _ = torch.linalg.qr(torch.randn(16, 16, generator=g, dtype=torch.float32))
    s = torch.full((16,), 2e-5, dtype=torch.float32)
    s[0] = 1.0
    grad = (u * s.unsqueeze(0)) @ v.T

    out_1e3 = _run_orthogonalizer(
        grad, method="polar_express", steps=8, pe_l0="1e-3", dtype=torch.float32, use_compile=False
    )
    out_1e6 = _run_orthogonalizer(
        grad, method="polar_express", steps=12, pe_l0="1e-6", dtype=torch.float32, use_compile=False
    )
    sat_1e3 = float(out_1e3.norm()) / 4.0
    sat_1e6 = float(out_1e6.norm()) / 4.0
    assert sat_1e3 < 0.45
    assert sat_1e6 > 0.99

    # Verify HybridMuonAdamW.load_state_dict promotes legacy pe_l0='1e-3', ns_steps=8 -> '1e-6', 12
    m_old = nn.Sequential(nn.Linear(16, 16, bias=False))
    m_new = nn.Sequential(nn.Linear(16, 16, bias=False))
    opt_old = HybridMuonAdamW(m_old, cfg_old, compile_muon=False)
    opt_new = HybridMuonAdamW(m_new, cfg_new, compile_muon=False)
    sd_legacy = opt_old.state_dict()
    sd_legacy["muon"]["param_groups"][0].pop("pe_l0", None)
    opt_new.load_state_dict(sd_legacy)
    assert opt_new.muon_opt is not None
    assert opt_new.muon_opt.param_groups[0]["ns_steps"] == 12
    assert opt_new.muon_opt.param_groups[0]["pe_l0"] == "1e-6"


def test_homeostatic_per_matrix_shape_caps_conserve_budget_and_isolate_decay(tmp_path: Path) -> None:
    """`homeostatic_per_matrix=True` allocates `R_{i,cap} = R_global * u_{0,i} / U_0` (immune to `1/sqrt(2L)` init) and decays only oversized matrices."""
    shard_dir = tmp_path / "pm_shards"
    shard_dir.mkdir(parents=True)
    docs = [f"Doc {i}: Per-matrix shape sphere caps prevent radial cannibalization." for i in range(32)]
    for s_name in ("shard_00000.parquet", "shard_06542.parquet"):
        pq.write_table(pa.table({"text": docs}), shard_dir / s_name, row_group_size=8)
    tok = LLMTokenizer.from_tiktoken("gpt2")

    llm_cfg = PolyglotLLMConfig(
        model=LLMModelConfig(
            vocab_size=tok.vocab_size,
            d_model=64,
            n_heads=4,
            n_layers=3,
            n_loops=1,
            d_ff=128,
            ffn_type="relu_sq",
            max_seq_len=32,
        ),
        data=LLMDataConfig(
            data_dir=str(shard_dir),
            extra_data_dirs=[],
            seq_len=32,
            buffer_size=8,
            tokenizer_threads=1,
            tokenizer_batch_size=8,
        ),
        optim=OptimConfig(
            muon_backend="custom",
            muon_ortho="polar_express",
            muon_ns_steps=5,
            muon_lr=0.01,
            adamw_lr=0.001,
        ),
        training=LLMTrainingConfig(
            output_dir=str(tmp_path / "pm_out"),
            device="cpu",
            precision="fp32",
            compile=False,
            max_steps=2,
            device_batch_size=2,
            grad_accum_steps=1,
            eval_tokens=64,
            core_every=0,
            sample_every=0,
            homeostatic_muon_norm=-2.05,
            homeostatic_adamw_norm=-1.45,
            homeostatic_wd_gain=0.25,
            homeostatic_per_matrix=True,
            canary_prompts=[],
        ),
    )

    tr = LLMTrainer(llm_cfg, tokenizer=tok, console=Console(quiet=True))
    assert tr._homeo_muon_param_caps is not None
    caps = tr._homeo_muon_param_caps
    assert len(caps) == len(tr.optimizer.routing.muon_params)

    # 1. Exact global squared sphere-cap conservation: sum_i R_{i,cap}^2 == R_global^2
    sq_sum = sum(c * c for c in caps)
    assert math.isclose(math.sqrt(sq_sum), tr.homeo_muon_cap, rel_tol=1e-6)

    # 2. Same-shape q_proj and depth-scaled o_proj get identical shape-capacity cap despite different ||W_0||
    names = tr.optimizer.routing.muon_names
    q0_idx = names.index("layers.0.self_attn.q_proj.weight")
    o0_idx = names.index("layers.0.self_attn.o_proj.weight")
    w_in_idx = names.index("layers.0.ffn.w_in.weight")
    assert math.isclose(caps[q0_idx], caps[o0_idx], rel_tol=1e-7)
    # 128x64 FFN_in has s_i = sqrt(2), d_min = 64 -> u_0 = sqrt(128) = sqrt(2) * sqrt(64)
    assert math.isclose(caps[w_in_idx] / caps[q0_idx], math.sqrt(2.0), rel_tol=1e-6)

    # 3. Inflate ONLY w_in_idx to 2x its cap while keeping q0_idx at 0.5x its cap:
    #    q0_idx must suffer ZERO homeostatic decay while w_in_idx shrinks!
    with torch.no_grad():
        p_q0 = tr.optimizer.routing.muon_params[q0_idx]
        p_win = tr.optimizer.routing.muon_params[w_in_idx]
        p_q0.mul_((0.5 * caps[q0_idx]) / float(p_q0.norm()))
        p_win.mul_((2.0 * caps[w_in_idx]) / float(p_win.norm()))
        q0_before = float(p_q0.norm())
        win_before = float(p_win.norm())

    tr._refresh_homeostatic_norms(sync=True)
    assert tr._homeo_muon_wd_vec_t is not None
    assert float(tr._homeo_muon_wd_vec_t[q0_idx].item()) == 0.0
    assert math.isclose(float(tr._homeo_muon_wd_vec_t[w_in_idx].item()), 0.25, rel_tol=1e-5)

    tr._apply_post_step_substrate_hooks(step=0)
    assert math.isclose(float(p_q0.norm()), q0_before, rel_tol=1e-7)
    assert float(p_win.norm()) < win_before
