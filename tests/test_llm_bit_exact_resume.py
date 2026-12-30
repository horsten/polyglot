"""Strict bit-for-bit (`torch.equal`) continuation parity tests for `LLMTrainer` and `BOSBestFitStream`."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from polyglot.config import OptimConfig
from polyglot.llm.checkpoint import load_llm_checkpoint
from polyglot.llm.config import (
    LLMDataConfig,
    LLMModelConfig,
    LLMTrainingConfig,
    PolyglotLLMConfig,
)
from polyglot.llm.data import BOSBestFitStream
from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.llm.trainer import LLMTrainer


def _write_multi_rg_shards(root: Path, *, num_train_shards: int = 3) -> Path:
    """Write `num_train_shards` varied parquet shards (multiple row groups each) + `shard_06542.parquet`."""
    root.mkdir(parents=True, exist_ok=True)
    for idx in range(num_train_shards):
        docs = [
            f"Shard {idx} document {d}: The capital of France is Paris and water boils at 100C. "
            f"Prime sequence {d * 7 + 3}, {d * 11 + 5}, binary search O(log n), gold symbol Au."
            for d in range(45)
        ]
        pq.write_table(pa.table({"text": docs}), root / f"shard_{idx:05d}.parquet", row_group_size=11)

    val_docs = [
        f"Validation passage {i}: DNA stands for deoxyribonucleic acid in molecular biology."
        for i in range(40)
    ]
    pq.write_table(pa.table({"text": val_docs}), root / "shard_06542.parquet", row_group_size=10)
    return root


def test_bos_bestfit_stream_bit_exact_mid_rowgroup_resume(tmp_path: Path) -> None:
    """Resuming `BOSBestFitStream` mid-row-group (and with extra trailing shards) yields bit-identical batches."""
    base_dir = _write_multi_rg_shards(tmp_path / "base", num_train_shards=2)
    extra_dir = tmp_path / "extra"
    extra_dir.mkdir()
    pq.write_table(
        pa.table({"text": [f"Extra shard doc {i} never reached yet." for i in range(30)]}),
        extra_dir / "shard_00002.parquet",
        row_group_size=10,
    )

    tok = LLMTokenizer.from_tiktoken("gpt2")
    s_full = BOSBestFitStream(
        [base_dir / "shard_00000.parquet", base_dir / "shard_00001.parquet"],
        tok,
        batch_size=4,
        seq_len=32,
        buffer_size=12,
        tokenizer_batch_size=7,
    )
    batches_full = [next(s_full) for _ in range(14)]

    s_part1 = BOSBestFitStream(
        [base_dir / "shard_00000.parquet", base_dir / "shard_00001.parquet"],
        tok,
        batch_size=4,
        seq_len=32,
        buffer_size=12,
        tokenizer_batch_size=7,
    )
    for _ in range(6):
        next(s_part1)
    saved_state = s_part1.state_dict(include_buffer=True)

    # Resume with an extra trailing shard appended to verify forward shard-pool expansion invariance
    s_part2 = BOSBestFitStream(
        [
            base_dir / "shard_00000.parquet",
            base_dir / "shard_00001.parquet",
            extra_dir / "shard_00002.parquet",
        ],
        tok,
        batch_size=4,
        seq_len=32,
        buffer_size=12,
        tokenizer_batch_size=7,
        resume_state=saved_state,
    )
    for step_offset in range(6, 14):
        x_ref, y_ref, _ = batches_full[step_offset]
        x_res, y_res, _ = next(s_part2)
        assert torch.equal(x_ref, x_res), f"Input mismatch at batch {step_offset}"
        assert torch.equal(y_ref, y_res), f"Target mismatch at batch {step_offset}"


def _assert_checkpoints_bit_identical(ckpt_a: Path, ckpt_b: Path) -> None:
    _, _, meta_a = load_llm_checkpoint(ckpt_a, device="cpu", include_optimizer=True)
    _, _, meta_b = load_llm_checkpoint(ckpt_b, device="cpu", include_optimizer=True)

    raw_a = torch.load(ckpt_a, map_location="cpu", weights_only=True)
    raw_b = torch.load(ckpt_b, map_location="cpu", weights_only=True)

    assert set(raw_a["model_state_dict"].keys()) == set(raw_b["model_state_dict"].keys())
    for k in raw_a["model_state_dict"]:
        assert torch.equal(raw_a["model_state_dict"][k], raw_b["model_state_dict"][k]), (
            f"EMA model_state_dict mismatch on {k}"
        )

    assert raw_a["live_model_state_dict"] is not None
    assert raw_b["live_model_state_dict"] is not None
    for k in raw_a["live_model_state_dict"]:
        assert torch.equal(raw_a["live_model_state_dict"][k], raw_b["live_model_state_dict"][k]), (
            f"Live model_state_dict mismatch on {k}"
        )

    assert raw_a["ema_shadow_fp32"] is not None
    assert raw_b["ema_shadow_fp32"] is not None
    for idx, (ta, tb) in enumerate(zip(raw_a["ema_shadow_fp32"], raw_b["ema_shadow_fp32"], strict=True)):
        assert torch.equal(ta, tb), f"FP32 EMA shadow buffer {idx} mismatch"

    assert meta_a["trainer_state"]["carnot_state_c"] == meta_b["trainer_state"]["carnot_state_c"]
    assert meta_a["trainer_state"]["carnot_val_history"] == meta_b["trainer_state"]["carnot_val_history"]
    assert meta_a["dataloader_state"] == meta_b["dataloader_state"]

    # Check every optimizer momentum & second-moment buffer for exact bit-equality
    opt_a = raw_a["optimizer_state_dict"]
    opt_b = raw_b["optimizer_state_dict"]
    for sub_key in ("muon", "adamw"):
        st_a = opt_a[sub_key]["state"]
        st_b = opt_b[sub_key]["state"]
        assert set(st_a.keys()) == set(st_b.keys())
        for pid in st_a:
            for buf_name, va in st_a[pid].items():
                vb = st_b[pid][buf_name]
                if isinstance(va, torch.Tensor):
                    assert torch.equal(va, vb), f"Optimizer {sub_key}[{pid}][{buf_name}] mismatch"
                else:
                    assert va == vb


def test_llm_trainer_bit_exact_branched_continuation_cpu(tmp_path: Path) -> None:
    """`0 -> 8` uninterrupted must be bit-for-bit identical to `0 -> 4` + branched `4 -> 8` into new dir + extra shard."""
    base_dir = _write_multi_rg_shards(tmp_path / "base", num_train_shards=2)
    extra_dir = tmp_path / "extra"
    extra_dir.mkdir()
    pq.write_table(
        pa.table({"text": [f"Future shard document {i} for horizon extension." for i in range(40)]}),
        extra_dir / "shard_00002.parquet",
        row_group_size=10,
    )
    tok = LLMTokenizer.from_tiktoken("gpt2")

    def _cfg(out_dir: Path, max_steps: int, extra_dirs: list[str]) -> PolyglotLLMConfig:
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
                data_dir=str(base_dir),
                extra_data_dirs=extra_dirs,
                seq_len=32,
                buffer_size=16,
                tokenizer_threads=2,
                tokenizer_batch_size=8,
            ),
            optim=OptimConfig(
                muon_lr=0.01,
                adamw_lr=0.001,
                scheduler="constant",
                warmup_steps=3,
            ),
            training=LLMTrainingConfig(
                output_dir=str(out_dir),
                archive_dir=None,
                seed=42,
                device="cpu",
                precision="fp32",
                compile=False,
                deterministic=True,
                max_steps=max_steps,
                device_batch_size=2,
                grad_accum_steps=2,
                log_every=2,
                eval_every=2,
                save_every=4,
                eval_tokens=128,
                core_every=0,
                sample_every=0,
                canary_prompts=[],
                ema_shadow_decay=0.95,
                ema_elastic_pull=0.05,
                ema_action_sync_power=0.35,
                homeostatic_muon_norm=-1.05,
                homeostatic_adamw_norm=-1.05,
                homeostatic_wd_gain=0.25,
                carnot_control=True,
                carnot_gap_min=0.006,
                carnot_gap_max=0.080,
                carnot_monitor_sequences=8,
                epistemic_scoreboard=True,
                epistemic_table_bits=10,
                epistemic_warmup_steps=1,
                epistemic_min_recheck_steps=2,
                epistemic_probation_capacity=4,
            ),
        )

    dir_full = tmp_path / "run_0_to_8"
    tr_full = LLMTrainer(_cfg(dir_full, 8, []), tokenizer=tok)
    res_full = tr_full.train()

    dir_p1 = tmp_path / "run_0_to_4"
    tr_p1 = LLMTrainer(_cfg(dir_p1, 4, []), tokenizer=tok)
    tr_p1.train()

    dir_p2 = tmp_path / "run_4_to_8_branched"
    tr_p2 = LLMTrainer(
        _cfg(dir_p2, 8, [str(extra_dir)]),
        resume_from=dir_p1 / "latest.pt",
        tokenizer=tok,
    )
    res_resumed = tr_p2.train()

    assert res_full["val_bpb"] == res_resumed["val_bpb"]
    assert res_full["val_loss"] == res_resumed["val_loss"]
    _assert_checkpoints_bit_identical(dir_full / "latest.pt", dir_p2 / "latest.pt")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for compiled BF16 bit-parity test")
def test_llm_trainer_bit_exact_branched_continuation_cuda_compiled_bf16(tmp_path: Path) -> None:
    """Compiled BF16 CUDA `0 -> 6` uninterrupted must be bit-for-bit identical to `0 -> 3` + branched `3 -> 6`."""
    base_dir = _write_multi_rg_shards(tmp_path / "base_cuda", num_train_shards=2)
    tok = LLMTokenizer.from_tiktoken("gpt2")

    def _cfg(out_dir: Path, max_steps: int) -> PolyglotLLMConfig:
        return PolyglotLLMConfig(
            model=LLMModelConfig(
                vocab_size=tok.vocab_size,
                d_model=128,
                n_heads=4,
                n_layers=4,
                n_loops=2,
                d_ff=256,
                ffn_type="relu_sq",
                max_seq_len=64,
                dropout=0.0,
                tie_embeddings=True,
            ),
            data=LLMDataConfig(
                data_dir=str(base_dir),
                extra_data_dirs=[],
                seq_len=64,
                buffer_size=16,
                tokenizer_threads=2,
                tokenizer_batch_size=8,
            ),
            optim=OptimConfig(
                muon_lr=0.0085,
                adamw_lr=0.00085,
                scheduler="constant",
                warmup_steps=2,
            ),
            training=LLMTrainingConfig(
                output_dir=str(out_dir),
                archive_dir=None,
                seed=42,
                device="cuda:0",
                precision="bf16",
                compile=True,
                deterministic=True,
                max_steps=max_steps,
                device_batch_size=4,
                grad_accum_steps=2,
                log_every=1,
                eval_every=3,
                save_every=3,
                eval_tokens=256,
                core_every=0,
                sample_every=0,
                canary_prompts=[],
                ema_shadow_decay=0.99,
                ema_elastic_pull=0.04,
                ema_action_sync_power=0.35,
                homeostatic_muon_norm=-2.05,
                homeostatic_adamw_norm=-1.60,
                homeostatic_wd_gain=0.25,
                carnot_control=True,
                carnot_gap_min=0.015,
                carnot_gap_max=0.145,
                carnot_monitor_sequences=8,
            ),
        )

    dir_full = tmp_path / "cuda_0_to_6"
    LLMTrainer(_cfg(dir_full, 6), tokenizer=tok).train()

    dir_p1 = tmp_path / "cuda_0_to_3"
    LLMTrainer(_cfg(dir_p1, 3), tokenizer=tok).train()

    dir_p2 = tmp_path / "cuda_3_to_6"
    LLMTrainer(_cfg(dir_p2, 6), resume_from=dir_p1 / "latest.pt", tokenizer=tok).train()

    _assert_checkpoints_bit_identical(dir_full / "latest.pt", dir_p2 / "latest.pt")


def test_llm_trainer_chefs_torch_flagship_fused_stack_0ulp_resume_cpu(tmp_path: Path) -> None:
    """Full Chef's Torch flagship stack (`EquiMuon + Trace-Norm (1-c) Subspace-Torch + Fused 3D + Fused Post-Step`) must be 0-ULP resume-identical."""
    base_dir = _write_multi_rg_shards(tmp_path / "chefs_base", num_train_shards=2)
    tok = LLMTokenizer.from_tiktoken("gpt2")

    def _chefs_cfg(
        out_dir: Path,
        max_steps: int,
        *,
        muon_fused_step: bool = True,
        fused_post_step: bool = True,
    ) -> PolyglotLLMConfig:
        return PolyglotLLMConfig(
            model=LLMModelConfig(
                vocab_size=tok.vocab_size,
                d_model=64,
                n_heads=4,
                n_layers=4,
                n_loops=2,
                d_ff=192,
                ffn_type="relu_sq",
                max_seq_len=32,
                dropout=0.0,
                tie_embeddings=True,
            ),
            data=LLMDataConfig(
                data_dir=str(base_dir),
                extra_data_dirs=[],
                seq_len=32,
                buffer_size=16,
                tokenizer_threads=2,
                tokenizer_batch_size=8,
            ),
            optim=OptimConfig(
                muon_backend="custom",
                muon_ortho="polar_express",
                muon_ns_steps=5,
                muon_lr=0.012,
                muon_momentum=0.95,
                muon_nesterov=True,
                muon_weight_decay=0.0,
                muon_normuon=True,
                muon_beta2=0.95,
                muon_equipartition=True,
                muon_subspace_torch=True,
                muon_torch_beta=0.997,
                muon_torch_trace_norm=True,
                muon_torch_alpha=0.55,
                muon_torch_normalize_rms=True,
                muon_torch_carnot_coupled=True,
                muon_fused_step=muon_fused_step,
                adamw_lr=0.0012,
                adamw_weight_decay=0.0,
                scheduler="wsd_power",
                wsd_power=1.5,
                warmup_steps=2,
                decay_ratio=0.75,
                min_lr_ratio=0.1,
            ),
            training=LLMTrainingConfig(
                output_dir=str(out_dir),
                archive_dir=None,
                seed=42,
                device="cpu",
                precision="fp32",
                compile=False,
                deterministic=True,
                fused_post_step=fused_post_step,
                max_steps=max_steps,
                device_batch_size=2,
                grad_accum_steps=2,
                log_every=2,
                eval_every=2,
                save_every=4,
                eval_tokens=128,
                core_every=0,
                sample_every=0,
                canary_prompts=[],
                ema_shadow_decay=0.995,
                ema_elastic_pull=0.04,
                ema_action_sync_power=0.35,
                homeostatic_muon_norm=-0.98,
                homeostatic_adamw_norm=-0.98,
                homeostatic_wd_gain=0.25,
                carnot_control=True,
                carnot_gap_min=0.006,
                carnot_gap_max=0.025,
                carnot_muon_knee_mult=1.00,
                carnot_damping=0.55,
                carnot_monitor_sequences=4,
                carnot_monitor_carveout=True,
            ),
        )

    def _stop_trainer_at_step(trainer: LLMTrainer, target_done_step: int) -> None:
        orig_hooks = trainer._apply_post_step_substrate_hooks

        def _wrapped_hooks(step_idx: int) -> None:
            orig_hooks(step_idx)
            if step_idx + 1 >= target_done_step:
                trainer._stop_requested = True

        trainer._apply_post_step_substrate_hooks = _wrapped_hooks  # type: ignore[method-assign]

    # 1. 0 -> 8 uninterrupted vs 0 -> 4 (SIGINT stop with identical max_steps=8 WSD curve!) + resume 4 -> 8
    dir_full = tmp_path / "chefs_0_to_8"
    res_full = LLMTrainer(_chefs_cfg(dir_full, 8), tokenizer=tok).train()

    dir_p1 = tmp_path / "chefs_0_to_4"
    tr_p1 = LLMTrainer(_chefs_cfg(dir_p1, 8), tokenizer=tok)
    _stop_trainer_at_step(tr_p1, 4)
    tr_p1.train()

    dir_p2 = tmp_path / "chefs_4_to_8"
    res_resumed = LLMTrainer(
        _chefs_cfg(dir_p2, 8),
        resume_from=dir_p1 / "latest.pt",
        tokenizer=tok,
    ).train()

    assert res_full["val_bpb"] == res_resumed["val_bpb"]
    assert res_full["val_loss"] == res_resumed["val_loss"]
    _assert_checkpoints_bit_identical(dir_full / "latest.pt", dir_p2 / "latest.pt")

    # Verify saved checkpoint stores standalone 2D per-parameter buffers (not 3D bucket storages)
    raw_saved = torch.load(dir_p1 / "latest.pt", map_location="cpu", weights_only=True)
    muon_saved_state = raw_saved["optimizer_state_dict"]["muon"]["state"]
    assert len(muon_saved_state) > 0
    for pid, p_st in muon_saved_state.items():
        assert set(p_st.keys()) == {
            "momentum_buffer",
            "second_momentum_buffer",
            "torch_drift_buf",
            "torch_steps",
        }, f"Unexpected Muon state keys on param {pid}: {set(p_st.keys())}"
        assert p_st["torch_steps"] == 4
        for bname in ("momentum_buffer", "second_momentum_buffer", "torch_drift_buf"):
            t = p_st[bname]
            assert t.ndim == 2
            assert t.untyped_storage().nbytes() == t.numel() * t.element_size()

    # 2. Bidirectional Cross-Mode Checkpoint Compatibility (`False <-> True`):
    #    (a) Loading a `False` checkpoint into a `True` trainer populates 3D buckets to 0 ULP
    #        (re-exported `optimizer.state_dict()` is `torch.equal` across every tensor & scalar),
    #        and continuing `4 -> 8` uninterrupted == `4 -> 6` + save/resume `6 -> 8` to 0 ULP!
    #    (b) Loading a `True` checkpoint into a `False` trainer restores 2D states to 0 ULP,
    #        and continuing `4 -> 8` uninterrupted == `4 -> 6` + save/resume `6 -> 8` to 0 ULP!
    #    (c) Matched-seed `False -> True` and `True -> False` trajectories track `0 -> 8` closely.
    dir_all_legacy_p1 = tmp_path / "all_legacy_0_to_4"
    tr_all_leg_p1 = LLMTrainer(
        _chefs_cfg(dir_all_legacy_p1, 8, muon_fused_step=False, fused_post_step=False),
        tokenizer=tok,
    )
    _stop_trainer_at_step(tr_all_leg_p1, 4)
    tr_all_leg_p1.train()

    # Verify 0-ULP state_dict round-trip False -> True and True -> False
    raw_leg_p1 = torch.load(dir_all_legacy_p1 / "latest.pt", map_location="cpu", weights_only=True)
    tr_loaded_into_fused = LLMTrainer(
        _chefs_cfg(tmp_path / "inspect_leg_to_fused", 8, muon_fused_step=True, fused_post_step=True),
        resume_from=dir_all_legacy_p1 / "latest.pt",
        tokenizer=tok,
    )
    roundtrip_fused_opt = tr_loaded_into_fused.optimizer.state_dict()
    for pid, p_st in raw_leg_p1["optimizer_state_dict"]["muon"]["state"].items():
        rt_st = roundtrip_fused_opt["muon"]["state"][pid]
        assert set(p_st.keys()) == set(rt_st.keys())
        for k, v in p_st.items():
            if isinstance(v, torch.Tensor):
                assert torch.equal(v, rt_st[k]), f"False->True roundtrip mismatch on param {pid} key {k}"
            else:
                assert v == rt_st[k]

    tr_loaded_into_legacy = LLMTrainer(
        _chefs_cfg(tmp_path / "inspect_fused_to_leg", 8, muon_fused_step=False, fused_post_step=False),
        resume_from=dir_p1 / "latest.pt",
        tokenizer=tok,
    )
    roundtrip_leg_opt = tr_loaded_into_legacy.optimizer.state_dict()
    for pid, p_st in raw_saved["optimizer_state_dict"]["muon"]["state"].items():
        rt_st = roundtrip_leg_opt["muon"]["state"][pid]
        assert set(p_st.keys()) == set(rt_st.keys())
        for k, v in p_st.items():
            if isinstance(v, torch.Tensor):
                assert torch.equal(v, rt_st[k]), f"True->False roundtrip mismatch on param {pid} key {k}"
            else:
                assert v == rt_st[k]

    # False (0 -> 4) resumed in True (4 -> 8) vs False (0 -> 4) -> True (4 -> 6) -> True (6 -> 8): 0 ULP!
    dir_leg_to_fused_full = tmp_path / "all_legacy_to_fused_4_to_8"
    res_leg_to_fused = LLMTrainer(
        _chefs_cfg(dir_leg_to_fused_full, 8, muon_fused_step=True, fused_post_step=True),
        resume_from=dir_all_legacy_p1 / "latest.pt",
        tokenizer=tok,
    ).train()

    dir_leg_to_fused_4_6 = tmp_path / "all_legacy_to_fused_4_to_6"
    tr_l2f_mid = LLMTrainer(
        _chefs_cfg(dir_leg_to_fused_4_6, 8, muon_fused_step=True, fused_post_step=True),
        resume_from=dir_all_legacy_p1 / "latest.pt",
        tokenizer=tok,
    )
    _stop_trainer_at_step(tr_l2f_mid, 6)
    tr_l2f_mid.train()

    dir_leg_to_fused_6_8 = tmp_path / "all_legacy_to_fused_6_to_8"
    LLMTrainer(
        _chefs_cfg(dir_leg_to_fused_6_8, 8, muon_fused_step=True, fused_post_step=True),
        resume_from=dir_leg_to_fused_4_6 / "latest.pt",
        tokenizer=tok,
    ).train()
    _assert_checkpoints_bit_identical(
        dir_leg_to_fused_full / "latest.pt", dir_leg_to_fused_6_8 / "latest.pt"
    )

    # True (0 -> 4) resumed in False (4 -> 8) vs True (0 -> 4) -> False (4 -> 6) -> False (6 -> 8): 0 ULP!
    dir_fused_to_leg_full = tmp_path / "all_fused_to_legacy_4_to_8"
    res_fused_to_leg = LLMTrainer(
        _chefs_cfg(dir_fused_to_leg_full, 8, muon_fused_step=False, fused_post_step=False),
        resume_from=dir_p1 / "latest.pt",
        tokenizer=tok,
    ).train()

    dir_fused_to_leg_4_6 = tmp_path / "all_fused_to_legacy_4_to_6"
    tr_f2l_mid = LLMTrainer(
        _chefs_cfg(dir_fused_to_leg_4_6, 8, muon_fused_step=False, fused_post_step=False),
        resume_from=dir_p1 / "latest.pt",
        tokenizer=tok,
    )
    _stop_trainer_at_step(tr_f2l_mid, 6)
    tr_f2l_mid.train()

    dir_fused_to_leg_6_8 = tmp_path / "all_fused_to_legacy_6_to_8"
    LLMTrainer(
        _chefs_cfg(dir_fused_to_leg_6_8, 8, muon_fused_step=False, fused_post_step=False),
        resume_from=dir_fused_to_leg_4_6 / "latest.pt",
        tokenizer=tok,
    ).train()
    _assert_checkpoints_bit_identical(
        dir_fused_to_leg_full / "latest.pt", dir_fused_to_leg_6_8 / "latest.pt"
    )

    assert abs(res_leg_to_fused["val_loss"] - res_full["val_loss"]) < 5e-4
    assert abs(res_fused_to_leg["val_loss"] - res_full["val_loss"]) < 5e-4

    # 3. Also exercise the TorchInductor CUDA single-pass graph implementation directly on CPU:
    #    0-ULP stop/resume bit-parity (0 -> 8 vs 0 -> 4 + 4 -> 8) using `_make_fused_post_step_graph_fn`
    def _force_inductor_graph(tr: LLMTrainer) -> None:
        tr._fused_post_step_fn = tr._make_fused_post_step_graph_fn(
            has_homeo_m=True,
            has_homeo_a=True,
            has_pull=True,
        )

    dir_graph_full = tmp_path / "graph_0_to_8"
    tr_gf = LLMTrainer(_chefs_cfg(dir_graph_full, 8), tokenizer=tok)
    _force_inductor_graph(tr_gf)
    tr_gf.train()

    dir_graph_p1 = tmp_path / "graph_0_to_4"
    tr_gp1 = LLMTrainer(_chefs_cfg(dir_graph_p1, 8), tokenizer=tok)
    _force_inductor_graph(tr_gp1)
    _stop_trainer_at_step(tr_gp1, 4)
    tr_gp1.train()

    dir_graph_p2 = tmp_path / "graph_4_to_8"
    tr_gp2 = LLMTrainer(
        _chefs_cfg(dir_graph_p2, 8),
        resume_from=dir_graph_p1 / "latest.pt",
        tokenizer=tok,
    )
    _force_inductor_graph(tr_gp2)
    tr_gp2.train()
    _assert_checkpoints_bit_identical(dir_graph_full / "latest.pt", dir_graph_p2 / "latest.pt")
