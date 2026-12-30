"""CPU unit tests for `polyglot.llm.profiler` and `polyglot-llm profile` CLI."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from typer.testing import CliRunner

from polyglot.config import OptimConfig
from polyglot.llm.cli import app
from polyglot.llm.config import (
    LLMDataConfig,
    LLMModelConfig,
    LLMTrainingConfig,
    PolyglotLLMConfig,
)
from polyglot.llm.profiler import (
    SUBPHASE_KEYS,
    _PhaseTimer,
    _instrument_muon_instance,
    profile_llm_training,
)
from polyglot.model.causal import CausalTransformer
from polyglot.optim.muon import HybridMuonAdamW, Muon


def _make_tiny_profile_config(output_dir: Path) -> PolyglotLLMConfig:
    """Build the tiny CPU test config exercising EquiMuon, Subspace-Torch, EMA Belay & Law-12."""
    return PolyglotLLMConfig(
        model=LLMModelConfig(
            vocab_size=256,
            d_model=64,
            n_heads=4,
            n_layers=3,
            n_loops=2,
            d_ff=128,
            ffn_type="relu_sq",
            max_seq_len=32,
            dropout=0.0,
            tie_embeddings=True,
        ),
        data=LLMDataConfig(
            data_dir=str(output_dir / "nonexistent_data_dir"),
            extra_data_dirs=[],
            seq_len=32,
            buffer_size=8,
            tokenizer_threads=1,
            tokenizer_batch_size=4,
        ),
        optim=OptimConfig(
            muon_backend="custom",
            muon_ortho="polar_express",
            muon_lr=0.012,
            muon_momentum=0.95,
            muon_nesterov=True,
            muon_ns_steps=5,
            muon_weight_decay=0.0,
            muon_normuon=True,
            muon_beta2=0.95,
            muon_equipartition=True,
            muon_subspace_torch=True,
            muon_torch_beta=0.99,
            muon_torch_trace_norm=True,
            muon_torch_alpha=0.55,
            muon_torch_normalize_rms=True,
            muon_torch_carnot_coupled=True,
            adamw_lr=0.0012,
            adamw_weight_decay=0.0,
            scheduler="constant",
            warmup_steps=2,
        ),
        training=LLMTrainingConfig(
            output_dir=str(output_dir / "must_never_be_created"),
            archive_dir=None,
            seed=42,
            device="cpu",
            precision="fp32",
            compile=False,
            deterministic=True,
            max_steps=50,
            device_batch_size=2,
            grad_accum_steps=2,
            max_grad_norm=0.0,
            log_every=2,
            eval_every=100,
            save_every=100,
            core_every=0,
            sample_every=0,
            canary_prompts=[],
            ema_shadow_decay=0.99,
            ema_elastic_pull=0.04,
            ema_action_sync_power=0.35,
            homeostatic_muon_norm=-2.05,
            homeostatic_adamw_norm=-1.45,
            homeostatic_wd_gain=0.25,
            carnot_control=True,
            carnot_monitor_sequences=0,
        ),
    )


def test_profile_llm_training_subphases_sum_and_zero_side_effects(
    tmp_path: Path,
) -> None:
    """All 13 canonical sub-phases must populate >= 0, sum close to step total, and leave zero side effects."""
    # Trigger PyTorch's one-time `Optimizer._patch_step_function` class wrapper before snapshotting `Muon.step`
    _ = Muon([torch.nn.Parameter(torch.zeros(2, 2))])
    orig_muon_step = Muon.step
    orig_muon_unwrapped = inspect.unwrap(Muon.step)
    orig_hybrid_step = HybridMuonAdamW.step
    orig_causal_forward = CausalTransformer.forward
    orig_tensor_item = torch.Tensor.item
    orig_det = torch.are_deterministic_algorithms_enabled()

    cfg = _make_tiny_profile_config(tmp_path)
    untouched_out_dir = Path(cfg.training.output_dir)
    chrome_path = tmp_path / "traces" / "cpu_trace.json.gz"

    result = profile_llm_training(
        cfg,
        synthetic_data=True,
        warmup_steps=1,
        baseline_steps=2,
        profile_steps=3,
        trace_steps=2,
        loss_chunk_tokens=32,
        chrome_trace_path=chrome_path,
    )

    # 1. Verify throwaway isolation: configured `cfg.training.output_dir` was never touched
    assert not untouched_out_dir.exists()
    assert cfg.training.output_dir == str(untouched_out_dir)

    # 2. Verify zero leftover monkeypatches or global PyTorch flag mutations
    assert Muon.step is orig_muon_step
    assert inspect.unwrap(Muon.step) is orig_muon_unwrapped
    assert HybridMuonAdamW.step is orig_hybrid_step
    assert CausalTransformer.forward is orig_causal_forward
    assert torch.Tensor.item is orig_tensor_item
    assert torch.are_deterministic_algorithms_enabled() == orig_det

    # 3. Verify all 13 required sub-phase keys are present and non-negative
    expected_keys = {
        "data_h2d",
        "forward_backbone",
        "forward_loss",
        "backward",
        "grad_norm",
        "muon_stack_momentum",
        "muon_polar_express",
        "muon_subspace_torch",
        "muon_normuon_equi_scatter",
        "adamw_step",
        "homeostatic_audit",
        "ema_belay",
        "bookkeeping",
    }
    assert set(SUBPHASE_KEYS) == expected_keys
    assert set(result.phases.keys()) == expected_keys

    for key in expected_keys:
        st = result.phases[key]
        assert st.mean_ms >= 0.0, f"Negative mean_ms on {key}: {st.mean_ms}"
        assert st.median_ms >= 0.0
        assert st.p95_ms >= 0.0
        assert st.cpu_dispatch_mean_ms >= 0.0
        assert 0.0 <= st.pct_of_step <= 105.0

    # Active physics phases on CPU must record strictly positive elapsed time
    for active_key in (
        "data_h2d",
        "forward_backbone",
        "forward_loss",
        "backward",
        "muon_stack_momentum",
        "muon_polar_express",
        "muon_subspace_torch",
        "muon_normuon_equi_scatter",
        "adamw_step",
        "homeostatic_audit",
        "ema_belay",
        "bookkeeping",
    ):
        assert result.phases[active_key].mean_ms > 0.0, (
            f"Expected strictly positive timing for active sub-phase {active_key!r}"
        )

    # 4. Sum of 13 mutually exclusive sub-phases must match total instrumented step time closely
    assert result.instrumented_ms_per_step > 0.0
    assert result.baseline_ms_per_step > 0.0
    assert result.compile_and_warmup_sec > 0.0
    ratio = result.subphases_sum_ms / result.instrumented_ms_per_step
    assert 0.85 <= ratio <= 1.05, (
        f"Sub-phase sum ({result.subphases_sum_ms:.3f} ms) diverged from step total "
        f"({result.instrumented_ms_per_step:.3f} ms), ratio={ratio:.4f}"
    )

    # 5. Verify `torch.profiler` Top-20 kernels, per-phase launches, and Chrome trace export
    assert result.trace is not None
    assert len(result.trace.top_kernels) > 0
    assert result.trace.total_kernel_launches_per_step > 0.0
    assert set(result.trace.phase_kernel_launches_per_step.keys()) == expected_keys
    assert chrome_path.is_file() and chrome_path.stat().st_size > 0


def test_instrumented_muon_step_bit_exact_equivalence_and_clean_unbind() -> None:
    """Instrumented `Muon` instance wrapper must match unmodified `Muon.step` bit-for-bit (`0` ULP)."""
    torch.manual_seed(2026)
    m_cfg = LLMModelConfig(
        vocab_size=128,
        d_model=64,
        n_heads=4,
        n_layers=3,
        n_loops=2,
        d_ff=128,
        ffn_type="relu_sq",
        max_seq_len=16,
    )
    o_cfg = OptimConfig(
        muon_ortho="polar_express",
        muon_lr=0.015,
        muon_ns_steps=5,
        muon_normuon=True,
        muon_equipartition=True,
        muon_subspace_torch=True,
        muon_torch_beta=0.99,
        muon_torch_trace_norm=True,
        muon_torch_alpha=0.60,
        muon_torch_normalize_rms=True,
    )

    model_ref = CausalTransformer(m_cfg)
    model_inst = CausalTransformer(m_cfg)
    model_inst.load_state_dict(model_ref.state_dict())

    opt_ref = HybridMuonAdamW(model_ref, o_cfg, compile_muon=False)
    opt_inst = HybridMuonAdamW(model_inst, o_cfg, compile_muon=False)
    assert isinstance(opt_inst.muon_opt, Muon)

    timer = _PhaseTimer(device=torch.device("cpu"), num_steps=3)
    with _instrument_muon_instance(opt_inst.muon_opt, lambda: timer):
        assert "step" in opt_inst.muon_opt.__dict__
        for s in range(3):
            timer.set_step(s)
            x = torch.randint(0, m_cfg.vocab_size, (2, 16))
            y = torch.randint(0, m_cfg.vocab_size, (2, 16))

            opt_ref.zero_grad(set_to_none=True)
            out_r = model_ref(x, labels=y, return_logits=False)
            assert out_r.loss is not None
            out_r.loss.backward()
            opt_ref.step()

            opt_inst.zero_grad(set_to_none=True)
            out_i = model_inst(x, labels=y, return_logits=False)
            assert out_i.loss is not None
            out_i.loss.backward()
            opt_inst.step()

    # Instance override must be completely removed on context exit
    assert "step" not in opt_inst.muon_opt.__dict__

    for (n1, p1), (n2, p2) in zip(
        model_ref.named_parameters(), model_inst.named_parameters(), strict=True
    ):
        assert n1 == n2
        assert torch.equal(p1, p2), f"Bit-exact weight mismatch on {n1}"

    sd_ref = opt_ref.state_dict()["muon"]["state"]
    sd_inst = opt_inst.state_dict()["muon"]["state"]
    assert set(sd_ref.keys()) == set(sd_inst.keys())
    for pid in sd_ref:
        for bname, vr in sd_ref[pid].items():
            vi = sd_inst[pid][bname]
            if isinstance(vr, torch.Tensor):
                assert torch.equal(vr, vi), f"Muon buffer {bname} mismatch on param {pid}"
            else:
                assert vr == vi


def test_profile_real_bos_bestfit_stream_and_cli_ablate_outputs(tmp_path: Path) -> None:
    """Verify real `BOSBestFitStream` profiling + `polyglot-llm profile` CLI with `--ablate`, JSON & Markdown."""
    # 1. Real BOSBestFitStream mode on temporary parquet shards
    shards_dir = tmp_path / "climbmix_mini"
    shards_dir.mkdir(parents=True)
    for idx in (0, 6542):
        docs = [
            f"Document {d} in shard {idx}: profiling BOSBestFitStream tokenization and packing."
            for d in range(32)
        ]
        pq.write_table(
            pa.table({"text": docs}),
            shards_dir / f"shard_{idx:05d}.parquet",
            row_group_size=16,
        )

    from polyglot.llm.tokenizer import LLMTokenizer

    tok = LLMTokenizer.from_tiktoken("gpt2")
    tok_dir = tmp_path / "tok"
    tok.save(tok_dir)

    real_cfg = _make_tiny_profile_config(tmp_path)
    real_cfg.model.vocab_size = tok.vocab_size
    real_cfg.data.data_dir = str(shards_dir)
    real_cfg.data.tokenizer_dir = str(tok_dir)

    real_res = profile_llm_training(
        real_cfg,
        synthetic_data=False,
        warmup_steps=1,
        baseline_steps=1,
        profile_steps=2,
        trace_steps=1,
    )
    assert real_res.synthetic_data is False
    assert real_res.phases["data_h2d"].mean_ms > 0.0

    # 2. `polyglot-llm profile` CLI test with `--synthetic-data`, `--ablate`, `--json-out`, `--markdown-out`
    cli_cfg = _make_tiny_profile_config(tmp_path)
    cfg_yaml = tmp_path / "tiny_profile.yaml"
    cli_cfg.save_yaml(cfg_yaml)

    json_out = tmp_path / "reports" / "profile.json"
    md_out = tmp_path / "reports" / "profile.md"

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "profile",
            "--config",
            str(cfg_yaml),
            "--device",
            "cpu",
            "--no-compile",
            "--synthetic-data",
            "--warmup-steps",
            "1",
            "--baseline-steps",
            "1",
            "--profile-steps",
            "2",
            "--trace-steps",
            "1",
            "--ablate",
            "--variant",
            "chunk64:profiler.loss_chunk_tokens=64",
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(md_out),
        ],
    )
    assert res.exit_code == 0, f"CLI failed ({res.exit_code}):\n{res.stdout}"
    assert json_out.is_file()
    assert md_out.is_file()

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0"
    labels = [r["label"] for r in payload["runs"]]
    assert labels[0] == "base"
    assert "non_deterministic" in labels
    assert "no_torch" in labels
    assert "no_equimuon" in labels
    assert "no_ema_homeo" in labels
    assert "chunk64" in labels

    for run_entry in payload["runs"]:
        assert set(run_entry["phases"].keys()) == set(SUBPHASE_KEYS)
        for p_stats in run_entry["phases"].values():
            assert p_stats["mean_ms"] >= 0.0

    md_text = md_out.read_text(encoding="utf-8")
    assert "## 1. Un-Instrumented Baseline Throughput & MFU" in md_text
    assert "## 2. Hierarchical Phase & Optimizer Sub-Phase Breakdown" in md_text
    assert "## 3. Top-20 Kernels & Launch/Sync Diagnostics" in md_text
    assert "## 4. Multi-Variant A/B Ablation Comparison" in md_text
