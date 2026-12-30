"""Comprehensive CPU unit tests for Probe D (`muon_subspace_torch`) and `carnot_monitor_carveout`.

Covers:
  1. Exact `torch.equal` bit-parity when `muon_subspace_torch=False` and `carnot_monitor_carveout=False`,
     config/optimizer positive-definiteness validation, and reporting badges.
  2. Exact finite-step Stiefel random-walk null `nu_m = (1 - beta^(2m)) * (1 - beta)/(1 + beta)` &
     rank-1 coherent subspace amplification across `T = 150` steps, both `R <= C` and `R > C`,
     both `muon_equipartition in {False, True}`, both `muon_torch_normalize_rms in {False, True}`,
     and abrupt sign-reversal `O_{T+1} = -O_T` strict positive-definiteness (`<O, O_torch>_F > 0`,
     zero momentum overshoot).
  3. `0`-ULP (`torch.equal`) 4-step vs `2 + 2` stop/resume parity on `LLMTrainer` with
     `muon_subspace_torch=True`, `muon_equipartition=True`, and `carnot_monitor_carveout=True`
     across live weights, EMA shadow weights, and `torch_drift_buf` / `torch_steps` optimizer state.
  4. Multi-epoch (`> 2` epochs) disjointness of `BOSBestFitStream(..., excluded_row_groups=...)`
     paired with `build_fixed_eval_batches(..., consumed_row_groups=...)`, all-excluded `ValueError`
     guard, and legacy `carnot_monitor_carveout=False` bit-parity.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn as nn
from rich.console import Console

from polyglot.config import OptimConfig, PolyglotConfig
from polyglot.hardware import seed_everything
from polyglot.llm.config import (
    LLMDataConfig,
    LLMModelConfig,
    LLMOptimConfig,
    LLMTrainingConfig,
    PolyglotLLMConfig,
)
from polyglot.llm.data import BOSBestFitStream, build_fixed_eval_batches
from polyglot.llm.reporting import _describe_llm_optimizer, extract_llm_feature_tags
from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.llm.trainer import LLMTrainer
from polyglot.optim import HybridMuonAdamW, Muon, apply_subspace_torch_batched
from polyglot.reporting import _describe_optimizer, _extract_run_feature_tags


def _haar_stiefel(rows: int, cols: int, gen: torch.Generator) -> torch.Tensor:
    """Sample a uniform Haar semi-orthogonal matrix on `St(rows, cols)` in float64."""
    z = torch.randn((max(rows, cols), min(rows, cols)), generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(z, mode="reduced")
    signs = torch.diagonal(r).sign()
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    q = q * signs.unsqueeze(0)
    return q.mT.contiguous() if rows < cols else q.contiguous()


# ---------------------------------------------------------------------------
# 1. Config Validation, Reporting Badges & Disabled-Default Bit-Parity
# ---------------------------------------------------------------------------


def test_subspace_torch_and_carveout_validation_badges_and_disabled_parity() -> None:
    """Validate `OptimConfig` / `LLMTrainingConfig` guards, badges, and 0-ULP disabled parity."""
    default_opt = OptimConfig()
    assert default_opt.muon_subspace_torch is False
    assert default_opt.muon_torch_beta == 0.99
    assert default_opt.muon_torch_simmer == 0.55
    assert default_opt.muon_torch_gain == 2.50
    assert default_opt.muon_torch_normalize_rms is False
    assert LLMTrainingConfig().carnot_monitor_carveout is False

    with pytest.raises(ValueError, match="muon_backend='custom'"):
        OptimConfig(muon_backend="torch", muon_subspace_torch=True)
    with pytest.raises(ValueError, match="muon_torch_beta"):
        OptimConfig(muon_subspace_torch=True, muon_torch_beta=0.0)
    with pytest.raises(ValueError, match="muon_torch_beta"):
        OptimConfig(muon_subspace_torch=True, muon_torch_beta=1.0)
    with pytest.raises(ValueError, match="muon_torch_simmer"):
        OptimConfig(muon_subspace_torch=True, muon_torch_simmer=0.0)
    with pytest.raises(ValueError, match="muon_torch_gain"):
        OptimConfig(muon_subspace_torch=True, muon_torch_gain=-0.1)
    # Violate G_t > 0 positive-definiteness: simmer - gain * (1 - beta)/(1 + beta) <= 0
    with pytest.raises(ValueError, match="positive-definite"):
        OptimConfig(
            muon_subspace_torch=True,
            muon_torch_beta=0.5,
            muon_torch_simmer=0.20,
            muon_torch_gain=0.80,
        )
    with pytest.raises(ValueError, match="carnot_monitor_carveout"):
        LLMTrainingConfig(carnot_monitor_carveout="yes")  # type: ignore[arg-type]

    # Feature badges on Seq2Seq and Causal LLM
    seq_on = PolyglotConfig().apply_overrides(
        ["optim.muon_subspace_torch=true", "optim.muon_torch_normalize_rms=true"]
    )
    seq_tags = {t["label"] for t in _extract_run_feature_tags(seq_on)}
    assert "Subspace-Torch" in seq_tags
    assert "subspace_torch(" in _describe_optimizer(seq_on)

    llm_on = PolyglotLLMConfig().apply_overrides(
        [
            "optim.muon_subspace_torch=true",
            "training.carnot_monitor_carveout=true",
        ]
    )
    llm_tags = {t["label"] for t in extract_llm_feature_tags(llm_on)}
    assert "Subspace-Torch" in llm_tags
    assert "Mon-Carveout" in llm_tags
    assert "torch(" in _describe_llm_optimizer(llm_on)

    # Disabled default must allocate zero torch buffers and match baseline bit-for-bit
    seed_everything(404)
    lin_a = nn.Linear(32, 16, bias=False)
    lin_b = copy.deepcopy(lin_a)
    opt_a = Muon(lin_a.parameters(), lr=0.02, ortho_method="polar_express", ns_steps=5, subspace_torch=False)
    opt_b = HybridMuonAdamW(
        lin_b,
        OptimConfig(muon_lr=0.02, muon_ortho="polar_express", muon_ns_steps=5, muon_subspace_torch=False),
        compile_muon=False,
    )
    for _ in range(3):
        g = torch.randn_like(lin_a.weight)
        lin_a.weight.grad = g.clone()
        lin_b.weight.grad = g.clone()
        opt_a.step()
        opt_b.step()
    assert torch.equal(lin_a.weight, lin_b.weight)
    for st in opt_a.state.values():
        assert "torch_drift_buf" not in st
        assert "torch_steps" not in st


# ---------------------------------------------------------------------------
# 2. Exact Finite-Step Stiefel Random-Walk Null & Subspace Amplification Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(16, 32), (32, 16)])
@pytest.mark.parametrize("use_equipartition", [False, True])
@pytest.mark.parametrize("normalize_rms", [False, True])
def test_stiefel_random_walk_null_amplification_and_reversal_posdef(
    shape: tuple[int, int],
    use_equipartition: bool,
    normalize_rms: bool,
) -> None:
    """Test T=150 Stiefel updates with 1 coherent rank-1 mode + (d_min - 1) random Stiefel modes."""
    r_dim, c_dim = shape
    d_min = min(r_dim, c_dim)
    gen = torch.Generator().manual_seed(10_000 + r_dim * 100 + int(use_equipartition) * 10 + int(normalize_rms))

    # Build orthonormal frame [u_1, U_perp] in R^R and [v_1, V_perp] in R^C
    u_full = _haar_stiefel(r_dim, r_dim, gen)
    v_full = _haar_stiefel(c_dim, c_dim, gen)
    u1 = u_full[:, :1]  # [R, 1]
    u_perp = u_full[:, 1:]  # [R, R-1]
    v1 = v_full[:, :1]  # [C, 1]
    v_perp = v_full[:, 1:]  # [C, C-1]
    rank1_dir = u1 @ v1.mT  # [R, C]

    # Use beta = 0.95 over T = 150 steps so (1 - beta^149)^2 == 0.99904 ~ 1.0
    beta = 0.95
    simmer = 0.55
    gain = 2.50
    lr = 0.02
    t_steps = 150

    # Two matrices of different radii so `equipartition=True` actively exercises cross-matrix scaling
    p_main = nn.Parameter(_haar_stiefel(r_dim, c_dim, gen).to(torch.float64) * 10.0)
    p_peer = nn.Parameter(_haar_stiefel(r_dim, c_dim, gen).to(torch.float64) * 30.0)

    opt = Muon(
        [p_main, p_peer],
        lr=lr,
        weight_decay=0.0,
        momentum=0.0,
        nesterov=False,
        ortho_method="polar_express",
        ns_steps=8,
        fp64=True,
        lr_scale="spectral",
        equipartition=use_equipartition,
        subspace_torch=True,
        torch_beta=beta,
        torch_simmer=simmer,
        torch_gain=gain,
        torch_normalize_rms=normalize_rms,
        compile_ns=False,
    )

    coh_gains_tail: list[float] = []
    perp_rms_tail: list[float] = []
    last_o_t: torch.Tensor | None = None

    for step_idx in range(t_steps):
        # Matrix 0 (`p_main`): coherent rank-1 u1 v1^T + random orthogonal Stiefel complement
        q_perp = _haar_stiefel(r_dim - 1, c_dim - 1, gen)
        o_t = rank1_dir + (u_perp @ q_perp @ v_perp.mT)
        # Matrix 1 (`p_peer`): pure zero-drift Stiefel random walk (all modes settled)
        o_peer = _haar_stiefel(r_dim, c_dim, gen)
        last_o_t = o_t

        w_main_before = p_main.detach().clone()
        w_peer_before = p_peer.detach().clone()

        p_main.grad = o_t.clone()
        p_peer.grad = o_peer.clone()
        opt.step()

        # Recover effective `O_t_torch` from the actual parameter update `-(W_after - W_before) / eff_lr`
        if not use_equipartition:
            eff_lr_main = lr * math.sqrt(max(1.0, r_dim / c_dim))
            eff_lr_peer = eff_lr_main
        else:
            lr_sc = math.sqrt(max(1.0, r_dim / c_dim))
            u0_tot = math.sqrt(2.0 * lr_sc * lr_sc * d_min)
            r_main = float(torch.linalg.matrix_norm(w_main_before, ord="fro").item())
            r_peer = float(torch.linalg.matrix_norm(w_peer_before, ord="fro").item())
            r_tot = math.hypot(r_main, r_peer)
            prefix = (lr * u0_tot) / r_tot
            eff_lr_main = prefix * (r_main / math.sqrt(d_min))
            eff_lr_peer = prefix * (r_peer / math.sqrt(d_min))

        o_main_torch = (w_main_before - p_main.detach()) / eff_lr_main
        o_peer_torch = (w_peer_before - p_peer.detach()) / eff_lr_peer

        # Step 1 (m = 0): exact finite-step null nu_0 == 0, O_bar_0 == 0
        if step_idx == 0:
            expected_step1 = 1.0 if normalize_rms else simmer
            assert torch.allclose(
                o_main_torch, o_t * expected_step1, atol=1e-4, rtol=1e-4
            )
            assert torch.allclose(
                o_peer_torch, o_peer * expected_step1, atol=1e-4, rtol=1e-4
            )

        # Strict positive-definiteness `<O_t, O_t_torch>_F > 0` at every step
        assert float((o_t * o_main_torch).sum().item()) > 0.0
        assert float((o_peer * o_peer_torch).sum().item()) > 0.0

        if normalize_rms:
            assert float(torch.linalg.matrix_norm(o_main_torch, ord="fro").item()) == pytest.approx(
                math.sqrt(d_min), rel=1e-4
            )
            assert float(torch.linalg.matrix_norm(o_peer_torch, ord="fro").item()) == pytest.approx(
                math.sqrt(d_min), rel=1e-4
            )
            if use_equipartition:
                # Angular velocities ||ΔW||_F / ||W||_F are strictly equal when normalize_rms=True!
                ang_main = float(torch.linalg.matrix_norm(p_main.detach() - w_main_before).item()) / float(
                    torch.linalg.matrix_norm(w_main_before).item()
                )
                ang_peer = float(torch.linalg.matrix_norm(p_peer.detach() - w_peer_before).item()) / float(
                    torch.linalg.matrix_norm(w_peer_before).item()
                )
                assert ang_main == pytest.approx(ang_peer, rel=1e-4)

        if step_idx >= t_steps - 25:
            coh_val = float((u1.mT @ o_main_torch @ v1).squeeze().item())
            proj_perp = o_main_torch - coh_val * rank1_dir
            perp_rms = float(torch.linalg.matrix_norm(proj_perp, ord="fro").item()) / math.sqrt(
                d_min - 1
            )
            coh_gains_tail.append(coh_val)
            perp_rms_tail.append(perp_rms)

    m_last = t_steps - 1
    nu_m = ((1.0 - beta) / (1.0 + beta)) * (1.0 - (beta ** (2 * m_last)))
    expected_free_coh = simmer + gain * (1.0 - nu_m)
    mean_coh = sum(coh_gains_tail) / len(coh_gains_tail)
    mean_perp = sum(perp_rms_tail) / len(perp_rms_tail)

    if not normalize_rms:
        # Free-gain mode: coherent mode amplified to ~ tau_simmer + kappa * (1 - nu_m) > 1.0,
        # while settled orthogonal random-walk modes simmer at ~ tau_simmer!
        assert mean_coh > 1.0
        assert mean_coh == pytest.approx(expected_free_coh, rel=0.03)
        assert mean_perp == pytest.approx(simmer, rel=0.06)
    else:
        # RMS-normalized spatial redistribution: coherent mode > 1.0, settled modes < 1.0,
        # and coherent/settled ratio preserves (simmer + gain*(1 - nu_m)) / simmer!
        assert mean_coh > 1.0
        assert mean_perp < 1.0
        assert (mean_coh / mean_perp) == pytest.approx(expected_free_coh / simmer, rel=0.06)

    # Abrupt 180-degree sign reversal O_{T+1} = -O_T: must stay strictly positive-definite
    # (<O_{T+1}, O_{T+1}_torch>_F > 0, zero momentum overshoot!)
    assert last_o_t is not None
    o_rev = -last_o_t
    w_before_rev = p_main.detach().clone()
    p_main.grad = o_rev.clone()
    p_peer.grad = _haar_stiefel(r_dim, c_dim, gen)
    opt.step()
    delta_rev = w_before_rev - p_main.detach()  # proportional to O_{T+1}_torch
    assert float((o_rev * delta_rev).sum().item()) > 0.0
    # Even the reversed rank-1 direction u1 v1^T itself immediately moves in the new (-1) sign!
    assert float((u1.mT @ delta_rev @ v1).squeeze().item()) < 0.0


def test_exact_finite_step_null_zero_bias_at_early_steps() -> None:
    """Verify exact finite-step null `nu_m` keeps E[G_m] == tau_simmer * I at early spin-up m=0..15."""
    gen = torch.Generator().manual_seed(777)
    b_batch = 64
    r_dim, c_dim = 8, 16
    beta = 0.99
    simmer = 0.55
    gain = 2.50

    o_bar = torch.zeros((b_batch, r_dim, c_dim), dtype=torch.float64)
    for m in range(12):
        o_step = torch.stack([_haar_stiefel(r_dim, c_dim, gen) for _ in range(b_batch)], dim=0)
        o_torch = apply_subspace_torch_batched(
            o_step,
            o_bar,
            steps=m,
            beta=beta,
            simmer=simmer,
            gain=gain,
            normalize_rms=False,
        )
        # Mean directional gain <O_t, O_t_torch>_F / ||O_t||_F^2 across 64 independent walks == simmer!
        mean_gain = float(((o_step * o_torch).sum(dim=(-2, -1)) / r_dim).mean().item())
        assert mean_gain == pytest.approx(simmer, abs=0.015)


# ---------------------------------------------------------------------------
# 3. 0-ULP (`torch.equal`) Optimizer & LLMTrainer Stop/Resume Parity
# ---------------------------------------------------------------------------


def test_llm_trainer_0ulp_stop_resume_with_subspace_torch_equimuon_and_carveout(
    tmp_path: Path,
) -> None:
    """Verify 0-ULP `torch.equal` 4-step vs 2+2 resume parity with Subspace-Torch + EquiMuon + Carveout."""
    shard_dir = tmp_path / "shards_d"
    shard_dir.mkdir(parents=True, exist_ok=True)

    # Create 4 distinct row groups (6 docs per RG = 24 docs) so 1 RG is carved out and 3 stream!
    rg_docs: list[str] = []
    for rg_i in range(4):
        for doc_j in range(6):
            rg_docs.append(
                f"RowGroup {rg_i} Document {doc_j}: The capital of France is Paris, "
                f"water boils at 100 Celsius, and prime numbers start 2, 3, 5, 7, 11, 13."
            )
    for name in ("shard_00000.parquet", "shard_06542.parquet"):
        pq.write_table(pa.table({"text": rg_docs}), shard_dir / name, row_group_size=6)

    tok = LLMTokenizer.from_tiktoken("gpt2")

    def _make_cfg(out_dir: Path, max_steps: int) -> PolyglotLLMConfig:
        return PolyglotLLMConfig(
            model=LLMModelConfig(
                vocab_size=tok.vocab_size,
                d_model=64,
                n_heads=4,
                n_layers=3,
                n_loops=2,
                d_ff=128,
                ffn_type="relu_sq",
                max_seq_len=32,
                dropout=0.0,
            ),
            data=LLMDataConfig(
                data_dir=str(shard_dir),
                extra_data_dirs=[],
                seq_len=32,
                buffer_size=4,
                tokenizer_threads=1,
                tokenizer_batch_size=3,
            ),
            optim=OptimConfig(
                muon_ortho="polar_express",
                muon_ns_steps=5,
                muon_normuon=True,
                muon_equipartition=True,
                muon_subspace_torch=True,
                muon_torch_beta=0.95,
                muon_torch_simmer=0.55,
                muon_torch_gain=2.50,
                muon_torch_normalize_rms=False,
                muon_lr=0.01,
                adamw_lr=0.001,
                warmup_steps=1,
                scheduler="constant",
            ),
            training=LLMTrainingConfig(
                output_dir=str(out_dir),
                archive_dir=None,
                seed=314,
                device="cpu",
                precision="fp32",
                compile=False,
                deterministic=True,
                max_steps=max_steps,
                device_batch_size=2,
                grad_accum_steps=1,
                log_every=2,
                eval_every=2,
                save_every=2,
                eval_tokens=64,
                core_every=0,
                sample_every=0,
                canary_prompts=[],
                ema_shadow_decay=0.95,
                carnot_control=True,
                carnot_monitor_sequences=2,
                carnot_monitor_carveout=True,
            ),
        )

    tr_full = LLMTrainer(
        _make_cfg(tmp_path / "full_4", max_steps=4),
        tokenizer=tok,
        train_shards=[shard_dir / "shard_00000.parquet"],
        val_shard=shard_dir / "shard_06542.parquet",
        console=Console(quiet=True),
    )
    assert 1 <= len(tr_full.carnot_excluded_row_groups) < 4
    tr_full.train()

    split_dir = tmp_path / "split_2_4"
    tr_p1 = LLMTrainer(
        _make_cfg(split_dir, max_steps=2),
        tokenizer=tok,
        train_shards=[shard_dir / "shard_00000.parquet"],
        val_shard=shard_dir / "shard_06542.parquet",
        console=Console(quiet=True),
    )
    tr_p1.train()

    tr_p2 = LLMTrainer(
        _make_cfg(split_dir, max_steps=4),
        resume_from=split_dir / "latest.pt",
        tokenizer=tok,
        train_shards=[shard_dir / "shard_00000.parquet"],
        val_shard=shard_dir / "shard_06542.parquet",
        console=Console(quiet=True),
    )
    assert tr_p2.carnot_excluded_row_groups == tr_full.carnot_excluded_row_groups
    tr_p2.train()

    # 1. Exact 0-ULP live model weights
    for (k1, v1), (k2, v2) in zip(
        tr_full.raw_model.state_dict().items(),
        tr_p2.raw_model.state_dict().items(),
        strict=True,
    ):
        assert k1 == k2
        assert torch.equal(v1, v2), f"Live weight mismatch on {k1}"

    # 2. Exact 0-ULP FP32 EMA shadow weights
    for s1, s2 in zip(tr_full._ema_shadow_fp32, tr_p2._ema_shadow_fp32, strict=True):
        assert torch.equal(s1, s2), "EMA shadow mismatch"

    # 3. Exact 0-ULP Muon `momentum_buffer`, `torch_drift_buf`, and `torch_steps`
    assert tr_full.optimizer.muon_opt is not None and tr_p2.optimizer.muon_opt is not None
    checked_drift_bufs = 0
    for p1, p2 in zip(
        tr_full.optimizer.routing.muon_params,
        tr_p2.optimizer.routing.muon_params,
        strict=True,
    ):
        st1 = tr_full.optimizer.muon_opt.state[p1]
        st2 = tr_p2.optimizer.muon_opt.state[p2]
        assert torch.equal(st1["momentum_buffer"], st2["momentum_buffer"])
        assert torch.equal(st1["torch_drift_buf"], st2["torch_drift_buf"])
        assert st1["torch_steps"] == st2["torch_steps"] == 4
        assert float(st1["torch_drift_buf"].abs().sum().item()) > 0.0
        checked_drift_bufs += 1
    assert checked_drift_bufs == len(tr_full.optimizer.routing.muon_params)


# ---------------------------------------------------------------------------
# 4. `carnot_monitor_carveout` Multi-Epoch Disjointness & Legacy Parity Test
# ---------------------------------------------------------------------------


def test_carnot_monitor_carveout_multi_epoch_disjointness_and_legacy_parity(
    tmp_path: Path,
) -> None:
    """Verify carved-out monitor row groups never enter `BOSBestFitStream` across > 2 full epochs."""
    tok = LLMTokenizer.from_tiktoken("gpt2")
    shard_path = tmp_path / "shard_00000.parquet"

    markers = [
        "CARVE_SENTINEL_ALPHA_7391",
        "CARVE_SENTINEL_BRAVO_8462",
        "CARVE_SENTINEL_CHARLIE_9513",
        "CARVE_SENTINEL_DELTA_6284",
    ]
    all_rows: list[str] = []
    for rg_idx, marker in enumerate(markers):
        for j in range(4):
            all_rows.append(
                f"{marker} row {j}: Classical thermodynamics and Riemannian geometry "
                f"govern matrix optimization dynamics across segment {rg_idx}."
            )
    pq.write_table(pa.table({"text": all_rows}), shard_path, row_group_size=4)

    consumed_rgs: set[tuple[Path, int]] = set()
    mon_batches = build_fixed_eval_batches(
        [shard_path],
        tok,
        num_sequences=2,
        seq_len=24,
        batch_size=2,
        seed=42 + 7919,
        buffer_size=3,
        tokenizer_threads=1,
        tokenizer_batch_size=2,
        consumed_row_groups=consumed_rgs,
    )
    assert len(mon_batches) == 1
    assert 1 <= len(consumed_rgs) < 4

    excluded_rg_indices = {rg_i for _p, rg_i in consumed_rgs}
    included_rg_indices = set(range(4)) - excluded_rg_indices
    excluded_markers = {markers[i] for i in excluded_rg_indices}
    included_markers = {markers[i] for i in included_rg_indices}

    # Monitor batches themselves MUST contain at least one excluded marker
    mon_decoded = " ".join(
        tok.decode(seq.tolist()) for x_b, _ in mon_batches for seq in x_b
    )
    assert any(m in mon_decoded for m in excluded_markers)

    # Stream carved-out BOSBestFitStream across > 2 full epochs (until epoch >= 4)
    stream_carved = BOSBestFitStream(
        [shard_path],
        tok,
        batch_size=2,
        seq_len=32,
        buffer_size=3,
        tokenizer_threads=1,
        tokenizer_batch_size=2,
        excluded_row_groups=consumed_rgs,
    )
    carved_texts: list[str] = []
    max_epoch_seen = 1
    try:
        for step_i in range(60):
            x_b, _y_b, st = next(stream_carved)
            max_epoch_seen = max(max_epoch_seen, int(st["epoch"]))
            for row in x_b:
                carved_texts.append(tok.decode(row.tolist()))
            if max_epoch_seen >= 4 and step_i >= 12:
                break
    finally:
        stream_carved.close()

    assert max_epoch_seen >= 4, f"Expected > 2 full epochs, reached epoch={max_epoch_seen}"
    joined_carved = "\n".join(carved_texts)
    for ex_m in excluded_markers:
        assert ex_m not in joined_carved, f"Excluded monitor marker {ex_m} leaked into train stream!"
    for in_m in included_markers:
        assert in_m in joined_carved, f"Expected non-excluded marker {in_m} in train stream!"

    # Legacy `excluded_row_groups=None` (`carnot_monitor_carveout=False`):
    # 1) Must match default stream bit-for-bit (`torch.equal`), and 2) DOES contain excluded_markers
    s_legacy_a = BOSBestFitStream(
        [shard_path],
        tok,
        batch_size=2,
        seq_len=32,
        buffer_size=3,
        tokenizer_threads=1,
        tokenizer_batch_size=2,
    )
    s_legacy_b = BOSBestFitStream(
        [shard_path],
        tok,
        batch_size=2,
        seq_len=32,
        buffer_size=3,
        tokenizer_threads=1,
        tokenizer_batch_size=2,
        excluded_row_groups=None,
    )
    legacy_decoded: list[str] = []
    try:
        for _ in range(15):
            xa, ya, sta = next(s_legacy_a)
            xb, yb, stb = next(s_legacy_b)
            assert torch.equal(xa, xb)
            assert torch.equal(ya, yb)
            assert sta == stb
            for row in xa:
                legacy_decoded.append(tok.decode(row.tolist()))
    finally:
        s_legacy_a.close()
        s_legacy_b.close()
    assert any(m in "\n".join(legacy_decoded) for m in excluded_markers)

    # All-row-groups-excluded guard MUST raise ValueError
    all_rgs = {(shard_path.resolve(), i) for i in range(4)}
    with pytest.raises(ValueError, match="excluded"):
        BOSBestFitStream(
            [shard_path],
            tok,
            batch_size=2,
            seq_len=32,
            buffer_size=3,
            excluded_row_groups=all_rgs,
        )

    # Direct BOSBestFitStream stop/resume 0-ULP parity across excluded row groups and epoch wraps
    s_uninterrupted = BOSBestFitStream(
        [shard_path],
        tok,
        batch_size=2,
        seq_len=24,
        buffer_size=3,
        tokenizer_threads=1,
        tokenizer_batch_size=2,
        excluded_row_groups=consumed_rgs,
    )
    s_part1 = BOSBestFitStream(
        [shard_path],
        tok,
        batch_size=2,
        seq_len=24,
        buffer_size=3,
        tokenizer_threads=1,
        tokenizer_batch_size=2,
        excluded_row_groups=consumed_rgs,
    )
    s_part2: BOSBestFitStream | None = None
    try:
        full_batches = [next(s_uninterrupted) for _ in range(18)]
        p1_batches = [next(s_part1) for _ in range(7)]
        saved_stream_state = s_part1.state_dict(include_buffer=True)
        s_part2 = BOSBestFitStream(
            [shard_path],
            tok,
            batch_size=2,
            seq_len=24,
            buffer_size=3,
            tokenizer_threads=1,
            tokenizer_batch_size=2,
            resume_state=saved_stream_state,
            excluded_row_groups=consumed_rgs,
        )
        p2_batches = [next(s_part2) for _ in range(11)]
        combined = p1_batches + p2_batches
        for (xf, yf, stf), (xc, yc, stc) in zip(full_batches, combined, strict=True):
            assert torch.equal(xf, xc)
            assert torch.equal(yf, yc)
            assert stf == stc
    finally:
        s_uninterrupted.close()
        s_part1.close()
        if s_part2 is not None:
            s_part2.close()


# ---------------------------------------------------------------------------
# 5. Carnot-Coupled `(1 - c)` Gating & Trace-Normalized Convex Subspace-Torch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("trace_norm", [False, True])
@pytest.mark.parametrize("normalize_rms", [False, True])
def test_carnot_coupled_gating_identity_at_c1_and_smooth_interpolation(
    trace_norm: bool,
    normalize_rms: bool,
) -> None:
    """Verify `carnot_coupled=True` is exact identity at `c >= 1.0` and smoothly ramps to `c = 0.0`."""
    assert LLMOptimConfig is OptimConfig
    with pytest.raises(ValueError, match="muon_torch_alpha"):
        OptimConfig(muon_subspace_torch=True, muon_torch_trace_norm=True, muon_torch_alpha=1.0)
    with pytest.raises(ValueError, match="muon_torch_alpha"):
        OptimConfig(muon_subspace_torch=True, muon_torch_trace_norm=True, muon_torch_alpha=-0.05)
    # When `muon_torch_trace_norm=True`, raw-Gram `simmer - gain*(1-beta)/(1+beta) > 0` is skipped
    cfg_tn = OptimConfig(
        muon_subspace_torch=True,
        muon_torch_trace_norm=True,
        muon_torch_beta=0.5,
        muon_torch_simmer=0.10,
        muon_torch_gain=1.50,
        muon_torch_alpha=0.65,
        muon_torch_carnot_coupled=True,
    )
    assert cfg_tn.muon_torch_trace_norm is True

    gen = torch.Generator().manual_seed(9100 + int(trace_norm) * 10 + int(normalize_rms))
    r_dim, c_dim = 16, 32
    u_full = _haar_stiefel(r_dim, r_dim, gen)
    v_full = _haar_stiefel(c_dim, c_dim, gen)
    u1, u_perp = u_full[:, :1], u_full[:, 1:]
    v1, v_perp = v_full[:, :1], v_full[:, 1:]
    rank1 = u1 @ v1.mT

    # Pre-charge `o_bar` with a non-trivial anisotropic drift history (`m = 40`)
    o_bar_base = (0.85 * rank1 + 0.05 * (u_perp @ _haar_stiefel(r_dim - 1, c_dim - 1, gen) @ v_perp.mT)).unsqueeze(0)
    q_cur = _haar_stiefel(r_dim - 1, c_dim - 1, gen)
    o_unscaled = (rank1 + (u_perp @ q_cur @ v_perp.mT)).unsqueeze(0)

    # 1. At carnot_c = 1.0 (and carnot_c = 1.75 > 1.0), output MUST be exact identity `o_unscaled`
    for c_hi in (1.0, 1.75):
        o_bar_copy = o_bar_base.clone()
        out_hi = apply_subspace_torch_batched(
            o_unscaled,
            o_bar_copy,
            steps=40,
            beta=0.99,
            simmer=0.55,
            gain=2.50,
            normalize_rms=normalize_rms,
            trace_norm=trace_norm,
            alpha=0.65,
            carnot_coupled=True,
            carnot_c=c_hi,
        )
        assert torch.allclose(out_hi, o_unscaled, atol=1e-12, rtol=1e-12)
        assert torch.equal(out_hi, o_unscaled)
        # Observer `o_bar` still updates cleanly during Phase-1 Bake-First cruise!
        assert not torch.equal(o_bar_copy, o_bar_base)

    # 2. At carnot_c = 0.0, `carnot_coupled=True` matches `carnot_coupled=False` full-strength Torch
    o_bar_c0 = o_bar_base.clone()
    o_bar_ref = o_bar_base.clone()
    out_c0 = apply_subspace_torch_batched(
        o_unscaled,
        o_bar_c0,
        steps=40,
        beta=0.99,
        simmer=0.55,
        gain=2.50,
        normalize_rms=normalize_rms,
        trace_norm=trace_norm,
        alpha=0.65,
        carnot_coupled=True,
        carnot_c=0.0,
    )
    out_ref = apply_subspace_torch_batched(
        o_unscaled,
        o_bar_ref,
        steps=40,
        beta=0.99,
        simmer=0.55,
        gain=2.50,
        normalize_rms=normalize_rms,
        trace_norm=trace_norm,
        alpha=0.65,
        carnot_coupled=False,
    )
    assert torch.allclose(out_c0, out_ref, atol=1e-12, rtol=1e-12)
    assert torch.equal(o_bar_c0, o_bar_ref)

    # 3. Monotonic ramp of coherent rank-1 projection across c = [1.0, 0.75, 0.50, 0.25, 0.0]
    coh_by_c: list[float] = []
    for c_val in (1.0, 0.75, 0.50, 0.25, 0.0):
        out_c = apply_subspace_torch_batched(
            o_unscaled,
            o_bar_base.clone(),
            steps=40,
            beta=0.99,
            simmer=0.55,
            gain=2.50,
            normalize_rms=normalize_rms,
            trace_norm=trace_norm,
            alpha=0.65,
            carnot_coupled=True,
            carnot_c=c_val,
        )
        coh_by_c.append(float((u1.mT @ out_c[0] @ v1).squeeze().item()))
    for earlier, later in zip(coh_by_c, coh_by_c[1:], strict=False):
        assert later > earlier


@pytest.mark.parametrize("shape", [(32, 32), (16, 64), (64, 16)])
def test_trace_normalized_convex_torch_iso_energy_and_hot_vs_valley_contrast(
    shape: tuple[int, int],
) -> None:
    """Verify `trace_norm=True` (`beta=0.997, alpha=0.65, normalize_rms=True`) on square & 1:4 shapes."""
    r_dim, c_dim = shape
    d_min = min(r_dim, c_dim)
    gen = torch.Generator().manual_seed(55_000 + r_dim * 100 + c_dim)

    u_full = _haar_stiefel(r_dim, r_dim, gen)
    v_full = _haar_stiefel(c_dim, c_dim, gen)
    u1, u_perp = u_full[:, :1], u_full[:, 1:]
    v1, v_perp = v_full[:, :1], v_full[:, 1:]
    rank1_hot = u1 @ v1.mT
    q_valley_fixed = _haar_stiefel(r_dim - 1, c_dim - 1, gen)
    valley_plane = u_perp @ q_valley_fixed @ v_perp.mT

    o_bar = torch.zeros((1, r_dim, c_dim), dtype=torch.float64)
    beta = 0.997
    alpha = 0.65
    t_steps = 250

    hot_gains: list[float] = []
    valley_rms_gains: list[float] = []
    last_o: torch.Tensor | None = None

    for m in range(t_steps):
        # 1 coherent hot-drifting rank-1 mode + (d_min - 1) valley-oscillating canyon-wall modes!
        sign_valley = 1.0 if (m % 2 == 0) else -1.0
        o_step = (rank1_hot + sign_valley * valley_plane).unsqueeze(0)
        last_o = o_step

        o_torch = apply_subspace_torch_batched(
            o_step,
            o_bar,
            steps=m,
            beta=beta,
            alpha=alpha,
            trace_norm=True,
            normalize_rms=True,
            norm_eps=1e-16,
        )

        # Exact identity at m = 0
        if m == 0:
            assert torch.equal(o_torch, o_step)

        # Exact Frobenius norm conservation ||o_torch||_F == ||o_unscaled||_F == sqrt(d_min)
        pre_norm = float(torch.linalg.matrix_norm(o_step[0], ord="fro").item())
        post_norm = float(torch.linalg.matrix_norm(o_torch[0], ord="fro").item())
        assert post_norm == pytest.approx(pre_norm, rel=1e-12)
        assert post_norm == pytest.approx(math.sqrt(d_min), rel=1e-12)

        # Unconditional positive-definiteness <O_t, O_t_torch>_F > 0
        assert float((o_step * o_torch).sum().item()) > 0.0

        if m >= t_steps - 20:
            hot_proj = float(abs((u1.mT @ o_torch[0] @ v1).squeeze().item()))
            rem_perp = o_torch[0] - float((u1.mT @ o_torch[0] @ v1).squeeze().item()) * rank1_hot
            val_rms = float(torch.linalg.matrix_norm(rem_perp, ord="fro").item()) / math.sqrt(
                d_min - 1
            )
            hot_gains.append(hot_proj)
            valley_rms_gains.append(val_rms)

    mean_hot = sum(hot_gains) / len(hot_gains)
    mean_valley = sum(valley_rms_gains) / len(valley_rms_gains)
    contrast_ratio = mean_hot / max(1e-12, mean_valley)
    assert contrast_ratio > 4.0, (
        f"Expected > 4.0x hot-drift vs valley-oscillating contrast on {shape}, got {contrast_ratio:.2f}x"
    )

    # Abrupt 180-degree sign reversal on step T + 1 remains strictly positive-definite
    assert last_o is not None
    o_rev = -last_o
    o_rev_torch = apply_subspace_torch_batched(
        o_rev,
        o_bar,
        steps=t_steps,
        beta=beta,
        alpha=alpha,
        trace_norm=True,
        normalize_rms=True,
        norm_eps=1e-16,
    )
    assert float((o_rev * o_rev_torch).sum().item()) > 0.0
    assert float(torch.linalg.matrix_norm(o_rev_torch[0], ord="fro").item()) == pytest.approx(
        math.sqrt(d_min), rel=1e-12
    )


def test_llm_trainer_0ulp_stop_resume_with_carnot_coupled_trace_norm_torch(
    tmp_path: Path,
) -> None:
    """Verify 0-ULP `torch.equal` 0->4 vs (0->2 + resume 2->4) parity with Carnot-coupled Trace-Norm Torch."""
    shard_dir = tmp_path / "shards_tn_cc"
    shard_dir.mkdir(parents=True, exist_ok=True)
    rg_docs = [
        f"RG {rg_i} Doc {j}: Trace-normalized convex subspace conductivity and Carnot phase-2 "
        f"thermal-gap control preserve 0-ULP deterministic resumption across checkpoints."
        for rg_i in range(4)
        for j in range(6)
    ]
    for name in ("shard_00000.parquet", "shard_06542.parquet"):
        pq.write_table(pa.table({"text": rg_docs}), shard_dir / name, row_group_size=6)

    tok = LLMTokenizer.from_tiktoken("gpt2")

    def _make_cfg(out_dir: Path, max_steps: int) -> PolyglotLLMConfig:
        return PolyglotLLMConfig(
            model=LLMModelConfig(
                vocab_size=tok.vocab_size,
                d_model=64,
                n_heads=4,
                n_layers=3,
                n_loops=2,
                d_ff=128,
                ffn_type="relu_sq",
                max_seq_len=32,
                dropout=0.0,
            ),
            data=LLMDataConfig(
                data_dir=str(shard_dir),
                extra_data_dirs=[],
                seq_len=32,
                buffer_size=4,
                tokenizer_threads=1,
                tokenizer_batch_size=3,
            ),
            optim=OptimConfig(
                muon_ortho="polar_express",
                muon_ns_steps=5,
                muon_normuon=True,
                muon_equipartition=True,
                muon_subspace_torch=True,
                muon_torch_carnot_coupled=True,
                muon_torch_trace_norm=True,
                muon_torch_beta=0.997,
                muon_torch_alpha=0.65,
                muon_torch_normalize_rms=True,
                muon_lr=0.01,
                adamw_lr=0.001,
                warmup_steps=1,
                scheduler="constant",
            ),
            training=LLMTrainingConfig(
                output_dir=str(out_dir),
                archive_dir=None,
                seed=2718,
                device="cpu",
                precision="fp32",
                compile=False,
                deterministic=True,
                max_steps=max_steps,
                device_batch_size=2,
                grad_accum_steps=1,
                log_every=2,
                eval_every=2,
                save_every=2,
                eval_tokens=64,
                core_every=0,
                sample_every=0,
                canary_prompts=[],
                ema_shadow_decay=0.95,
                carnot_control=True,
                carnot_muon_knee_mult=1.0,  # Starts at c0 = 1.0, steps into Phase 2 (c < 1) at step 2 eval!
                carnot_gap_min=0.001,
                carnot_gap_max=0.002,
                carnot_progress_scale=0.0,
                carnot_monitor_sequences=2,
                carnot_monitor_carveout=True,
            ),
        )

    tr_full = LLMTrainer(
        _make_cfg(tmp_path / "tn_full_4", max_steps=4),
        tokenizer=tok,
        train_shards=[shard_dir / "shard_00000.parquet"],
        val_shard=shard_dir / "shard_06542.parquet",
        console=Console(quiet=True),
    )
    tr_full.train()

    split_dir = tmp_path / "tn_split_2_4"
    tr_p1 = LLMTrainer(
        _make_cfg(split_dir, max_steps=2),
        tokenizer=tok,
        train_shards=[shard_dir / "shard_00000.parquet"],
        val_shard=shard_dir / "shard_06542.parquet",
        console=Console(quiet=True),
    )
    tr_p1.train()

    tr_p2 = LLMTrainer(
        _make_cfg(split_dir, max_steps=4),
        resume_from=split_dir / "latest.pt",
        tokenizer=tok,
        train_shards=[shard_dir / "shard_00000.parquet"],
        val_shard=shard_dir / "shard_06542.parquet",
        console=Console(quiet=True),
    )
    tr_p2.train()

    assert tr_full.optimizer.muon is not None and tr_p2.optimizer.muon is not None
    assert (
        tr_full.optimizer.muon.param_groups[0]["torch_carnot_c"]
        == tr_p2.optimizer.muon.param_groups[0]["torch_carnot_c"]
    )

    for (k1, v1), (k2, v2) in zip(
        tr_full.raw_model.state_dict().items(),
        tr_p2.raw_model.state_dict().items(),
        strict=True,
    ):
        assert k1 == k2
        assert torch.equal(v1, v2), f"Live weight mismatch on {k1}"

    for s1, s2 in zip(tr_full._ema_shadow_fp32, tr_p2._ema_shadow_fp32, strict=True):
        assert torch.equal(s1, s2), "EMA shadow mismatch"

    for p1, p2 in zip(
        tr_full.optimizer.routing.muon_params,
        tr_p2.optimizer.routing.muon_params,
        strict=True,
    ):
        st1 = tr_full.optimizer.muon.state[p1]
        st2 = tr_p2.optimizer.muon.state[p2]
        assert torch.equal(st1["momentum_buffer"], st2["momentum_buffer"])
        assert torch.equal(st1["torch_drift_buf"], st2["torch_drift_buf"])
        assert st1["torch_steps"] == st2["torch_steps"] == 4
