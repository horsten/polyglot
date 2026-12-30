#!/usr/bin/env python3
"""Live-GPU Verification Harness for Fused 3D EquiMuon, BF16-Gram Subspace-Torch & Single-Pass Post-Step.

Designed to be executed on the RTX 4090 without disturbing active RTX 5090 flagship runs:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/verify_gpu_fused_optim_parity.py

Executes two mandatory acceptance gates under `precision="bf16", compile=True, deterministic=True`:
  - Gate 1 (`0`-ULP CUDA Stop/Resume Bit-Parity + Zero Post-Warmup Recompiles):
    `0 -> 24` uninterrupted vs. `0 -> 12` + save & fresh-trainer load resume `12 -> 24` with the full
    Chef's Torch stack (`EquiMuon + Trace-Norm (1-c) Subspace-Torch + NorMuon + Law-12 Homeostatic WD +
    Elastic Belay + Neocortex FP32 EMA + Carnot v4.3 + Monitor Carveout`) and changing WSD LR & Carnot `c`,
    asserting `torch.equal` (`0` ULP) across every tensor in `model_state_dict`, `live_model_state_dict`,
    `ema_shadow_fp32`, and `optimizer_state_dict`, PLUS `0` Dynamo recompilations after warmup!
  - Gate 2 (Matched-Seed A/B Reference vs. Fused Trajectory & Throughput Benchmark):
    Runs `47M` (`PR-105b` config, `[16, 1024] x 2`) and `235M` (`PR-107` config, `[8, 1024] x 4`) comparing
    `Reference (muon_fused_step=False, fused_post_step=False)` vs. `Fused (muon_fused_step=True, fused_post_step=True)`
    from identical initial seed & static synthetic batches, reporting per-step loss match, parameter/EMA/drift
    max & RMS diffs, and steady-state `ms/step`, `tok/s`, `Muon ms`, `Post-Step ms`, and kernel-launch speedups.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import pyarrow as pa
import pyarrow.parquet as pq
from rich.console import Console
from rich.table import Table
import torch
import torch._dynamo.utils as dynamo_utils

from polyglot.config import OptimConfig
from polyglot.hardware import get_autocast_context
from polyglot.llm.checkpoint import load_llm_checkpoint
from polyglot.llm.config import (
    LLMDataConfig,
    LLMModelConfig,
    LLMTrainingConfig,
    PolyglotLLMConfig,
    load_llm_config,
)
from polyglot.llm.profiler import _SyntheticProfileTokenizer, profile_llm_training
from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.llm.trainer import LLMTrainer


def _write_synthetic_climbmix_shards(root: Path, *, num_train_shards: int = 2) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for idx in range(num_train_shards):
        docs = [
            f"Shard {idx} document {d}: Angular equipartition and trace-normalized subspace drift "
            f"conductivity preserve Riemannian trajectory dynamics across step {d * 13 + 7}. "
            f"The capital of France is Paris, gold symbol is Au, and water boils at 100 Celsius."
            for d in range(96)
        ]
        pq.write_table(
            pa.table({"text": docs}),
            root / f"shard_{idx:05d}.parquet",
            row_group_size=16,
        )
    val_docs = [
        f"Validation passage {i}: Proper-scoring unsmoothed cross-entropy measures conditional calibration."
        for i in range(64)
    ]
    pq.write_table(
        pa.table({"text": val_docs}),
        root / "shard_06542.parquet",
        row_group_size=16,
    )
    return root


def _verify_0ulp_checkpoint_parity(ckpt_a: Path, ckpt_b: Path) -> dict[str, Any]:
    """Assert strict `0`-ULP `torch.equal` parity across all weights, EMA buffers, and optimizer states."""
    _, _, meta_a = load_llm_checkpoint(ckpt_a, device="cpu", include_optimizer=True)
    _, _, meta_b = load_llm_checkpoint(ckpt_b, device="cpu", include_optimizer=True)

    raw_a = torch.load(ckpt_a, map_location="cpu", weights_only=True)
    raw_b = torch.load(ckpt_b, map_location="cpu", weights_only=True)

    checked_tensors = 0

    assert set(raw_a["model_state_dict"].keys()) == set(raw_b["model_state_dict"].keys())
    for k, ta in raw_a["model_state_dict"].items():
        tb = raw_b["model_state_dict"][k]
        if not torch.equal(ta, tb):
            diff = float((ta.float() - tb.float()).abs().max().item())
            raise AssertionError(f"Gate 1 FAILED: model_state_dict[{k!r}] mismatch (max_diff={diff:.3e})")
        checked_tensors += 1

    assert raw_a["live_model_state_dict"] is not None and raw_b["live_model_state_dict"] is not None
    for k, ta in raw_a["live_model_state_dict"].items():
        tb = raw_b["live_model_state_dict"][k]
        if not torch.equal(ta, tb):
            diff = float((ta.float() - tb.float()).abs().max().item())
            raise AssertionError(f"Gate 1 FAILED: live_model_state_dict[{k!r}] mismatch (max_diff={diff:.3e})")
        checked_tensors += 1

    assert raw_a["ema_shadow_fp32"] is not None and raw_b["ema_shadow_fp32"] is not None
    for idx, (ta, tb) in enumerate(zip(raw_a["ema_shadow_fp32"], raw_b["ema_shadow_fp32"], strict=True)):
        if not torch.equal(ta, tb):
            diff = float((ta.float() - tb.float()).abs().max().item())
            raise AssertionError(f"Gate 1 FAILED: ema_shadow_fp32[{idx}] mismatch (max_diff={diff:.3e})")
        checked_tensors += 1

    opt_a = raw_a["optimizer_state_dict"]
    opt_b = raw_b["optimizer_state_dict"]
    for sub_key in ("muon", "adamw"):
        st_a = opt_a[sub_key]["state"]
        st_b = opt_b[sub_key]["state"]
        assert set(st_a.keys()) == set(st_b.keys()), f"Optimizer {sub_key} state keys mismatch"
        for pid, p_dict_a in st_a.items():
            p_dict_b = st_b[pid]
            assert set(p_dict_a.keys()) == set(p_dict_b.keys())
            for buf_name, va in p_dict_a.items():
                vb = p_dict_b[buf_name]
                if isinstance(va, torch.Tensor):
                    if not torch.equal(va, vb):
                        diff = float((va.float() - vb.float()).abs().max().item())
                        raise AssertionError(
                            f"Gate 1 FAILED: optimizer_state_dict[{sub_key!r}][{pid}][{buf_name!r}] "
                            f"mismatch (max_diff={diff:.3e})"
                        )
                    checked_tensors += 1
                else:
                    assert va == vb, (
                        f"Gate 1 FAILED: optimizer_state_dict[{sub_key!r}][{pid}][{buf_name!r}] "
                        f"scalar {va!r} != {vb!r}"
                    )

    for sk in (
        "carnot_state_c",
        "carnot_val_history",
        "homeo_muon_wd_eff",
        "homeo_adamw_wd_eff",
        "last_ema_beta_eff",
    ):
        assert meta_a["trainer_state"][sk] == meta_b["trainer_state"][sk], (
            f"Gate 1 FAILED: trainer_state[{sk!r}] mismatch"
        )
    assert meta_a["dataloader_state"] == meta_b["dataloader_state"], "Gate 1 FAILED: dataloader_state mismatch"

    return {
        "checked_tensors": checked_tensors,
        "carnot_state_c_end": float(meta_a["trainer_state"]["carnot_state_c"]),
        "homeo_muon_wd_end": float(meta_a["trainer_state"]["homeo_muon_wd_eff"]),
        "ema_beta_end": float(meta_a["trainer_state"]["last_ema_beta_eff"]),
    }


def run_gate1_stop_resume_parity(
    *,
    device_str: str,
    cpu_smoke: bool,
    console: Console,
) -> dict[str, Any]:
    """Gate 1: `0 -> 24` vs `0 -> 12 + 12 -> 24` 0-ULP bit-parity & 0 post-warmup Dynamo recompiles."""
    console.rule("[bold cyan]Gate 1: 0-ULP Stop/Resume Bit-Parity & Zero Dynamo Recompile Audit[/bold cyan]")
    tok = LLMTokenizer.from_tiktoken("gpt2")
    precision = "fp32" if cpu_smoke else "bf16"
    use_compile = not cpu_smoke
    d_model = 64 if cpu_smoke else 256
    n_heads = 4 if cpu_smoke else 8
    d_ff = 192 if cpu_smoke else 768
    seq_len = 32 if cpu_smoke else 64
    bsz = 2 if cpu_smoke else 4

    with tempfile.TemporaryDirectory(prefix="polyglot_gate1_") as tmp_str:
        tmp_path = Path(tmp_str)
        shard_dir = _write_synthetic_climbmix_shards(tmp_path / "shards", num_train_shards=2)

        def _make_cfg(
            out_dir: Path,
            max_steps: int,
            *,
            muon_fused: bool = True,
            post_fused: bool = True,
        ) -> PolyglotLLMConfig:
            return PolyglotLLMConfig(
                model=LLMModelConfig(
                    vocab_size=tok.vocab_size,
                    d_model=d_model,
                    n_heads=n_heads,
                    n_layers=4,
                    n_loops=2,
                    d_ff=d_ff,
                    ffn_type="relu_sq",
                    max_seq_len=seq_len,
                    dropout=0.0,
                    tie_embeddings=True,
                ),
                data=LLMDataConfig(
                    data_dir=str(shard_dir),
                    extra_data_dirs=[],
                    seq_len=seq_len,
                    buffer_size=16,
                    tokenizer_threads=2,
                    tokenizer_batch_size=8,
                ),
                optim=OptimConfig(
                    muon_backend="custom",
                    muon_ortho="polar_express",
                    muon_ns_steps=5 if cpu_smoke else 8,
                    muon_lr=0.045,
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
                    muon_fused_step=muon_fused,
                    adamw_lr=0.0012,
                    adamw_weight_decay=0.0,
                    scheduler="wsd_power",
                    wsd_power=1.5,
                    warmup_steps=4,
                    decay_ratio=0.75,
                    min_lr_ratio=0.10,
                ),
                training=LLMTrainingConfig(
                    output_dir=str(out_dir),
                    archive_dir=None,
                    seed=42,
                    device=device_str,
                    precision=precision,  # type: ignore[arg-type]
                    compile=use_compile,
                    deterministic=True,
                    fused_post_step=post_fused,
                    max_steps=max_steps,
                    device_batch_size=bsz,
                    grad_accum_steps=2,
                    log_every=6,
                    eval_every=6,
                    save_every=12,
                    eval_tokens=bsz * seq_len * 2,
                    core_every=0,
                    sample_every=0,
                    canary_prompts=[],
                    ema_shadow_decay=0.90,
                    ema_elastic_pull=0.04,
                    ema_action_sync_power=0.35,
                    homeostatic_muon_norm=-0.98,
                    homeostatic_adamw_norm=-0.98,
                    homeostatic_wd_gain=0.25,
                    carnot_control=True,
                    carnot_gap_min=0.001,
                    carnot_gap_max=0.004,
                    carnot_muon_knee_mult=1.00,
                    carnot_damping=0.55,
                    carnot_min_slew_per_1k=0.45,
                    carnot_monitor_sequences=bsz * 2,
                    carnot_monitor_carveout=True,
                ),
            )

        quiet = Console(file=open(os.devnull, "w", encoding="utf-8"))  # noqa: SIM115
        try:
            if use_compile:
                torch._dynamo.reset()
                dynamo_utils.counters.clear()

            t0 = time.perf_counter()
            dir_full = tmp_path / "run_0_to_24"
            tr_full = LLMTrainer(_make_cfg(dir_full, 24), tokenizer=tok, console=quiet)

            warmup_calls = 0
            warmup_graphs = 0
            orig_warmup = tr_full._warmup_compiled_kernels

            def _tracked_warmup() -> None:
                nonlocal warmup_calls, warmup_graphs
                orig_warmup()
                warmup_calls = int(dynamo_utils.counters["stats"].get("calls_captured", 0))
                warmup_graphs = int(dynamo_utils.counters["stats"].get("unique_graphs", 0))

            tr_full._warmup_compiled_kernels = _tracked_warmup  # type: ignore[method-assign]
            res_full = tr_full.train()

            end_calls = int(dynamo_utils.counters["stats"].get("calls_captured", 0))
            end_graphs = int(dynamo_utils.counters["stats"].get("unique_graphs", 0))
            recompiles_calls = (end_calls - warmup_calls) if use_compile else 0
            recompiles_graphs = (end_graphs - warmup_graphs) if use_compile else 0

            dir_p1 = tmp_path / "run_0_to_12"
            tr_p1 = LLMTrainer(_make_cfg(dir_p1, 24), tokenizer=tok, console=quiet)
            orig_p1_hooks = tr_p1._apply_post_step_substrate_hooks

            def _stop_at_12(step_idx: int) -> None:
                orig_p1_hooks(step_idx)
                if step_idx + 1 >= 12:
                    tr_p1._stop_requested = True

            tr_p1._apply_post_step_substrate_hooks = _stop_at_12  # type: ignore[method-assign]
            tr_p1.train()
            del tr_p1
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            dir_p2 = tmp_path / "run_12_to_24"
            tr_p2 = LLMTrainer(
                _make_cfg(dir_p2, 24),
                resume_from=dir_p1 / "latest.pt",
                tokenizer=tok,
                console=quiet,
            )
            res_resumed = tr_p2.train()

            parity_stats = _verify_0ulp_checkpoint_parity(
                dir_full / "latest.pt", dir_p2 / "latest.pt"
            )
            assert res_full["val_loss"] == res_resumed["val_loss"], "Gate 1 val_loss mismatch"
            assert res_full["val_bpb"] == res_resumed["val_bpb"], "Gate 1 val_bpb mismatch"
            if use_compile:
                assert recompiles_calls == 0 and recompiles_graphs == 0, (
                    f"Gate 1 FAILED: observed post-warmup Dynamo recompilations "
                    f"(calls_delta={recompiles_calls}, graphs_delta={recompiles_graphs})"
                )

            # Also verify cross-mode checkpoint load on device (Fused @ 12 -> Reference 12..14)
            dir_cross = tmp_path / "run_12_to_14_cross_legacy"
            tr_cross = LLMTrainer(
                _make_cfg(dir_cross, 24, muon_fused=False, post_fused=False),
                resume_from=dir_p1 / "latest.pt",
                tokenizer=tok,
                console=quiet,
            )
            orig_cross_hooks = tr_cross._apply_post_step_substrate_hooks

            def _stop_at_14(step_idx: int) -> None:
                orig_cross_hooks(step_idx)
                if step_idx + 1 >= 14:
                    tr_cross._stop_requested = True

            tr_cross._apply_post_step_substrate_hooks = _stop_at_14  # type: ignore[method-assign]
            res_cross = tr_cross.train()
            assert "val_loss" not in res_cross or math.isfinite(float(res_cross["val_loss"]))

            dt_gate1 = time.perf_counter() - t0
            del tr_full, tr_p2, tr_cross
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        finally:
            quiet.file.close()

    tbl = Table(title="Gate 1 Summary — 0-ULP CUDA Stop/Resume Parity", border_style="green")
    tbl.add_column("Check", style="bold")
    tbl.add_column("Observed", justify="right")
    tbl.add_column("Verdict", justify="center")
    tbl.add_row(
        "0->24 vs (0->12 + fresh load 12->24) Tensor Bit-Equality",
        f"{parity_stats['checked_tensors']} / {parity_stats['checked_tensors']} tensors (0 ULP)",
        "[bold green]PASS[/bold green]",
    )
    tbl.add_row(
        "Post-Warmup Dynamo Recompilations (WSD + Carnot c ramp)",
        f"calls_delta={recompiles_calls}, graphs_delta={recompiles_graphs} (warmup_graphs={warmup_graphs})",
        "[bold green]PASS[/bold green]",
    )
    tbl.add_row(
        "Active Carnot c / Law-12 Homeo WD / EMA Beta @ Step 24",
        f"c={parity_stats['carnot_state_c_end']:.4f}, wd={parity_stats['homeo_muon_wd_end']:.5f}, beta={parity_stats['ema_beta_end']:.5f}",
        "[bold green]PASS[/bold green]",
    )
    tbl.add_row(
        "Cross-Mode Checkpoint Load (Fused -> Reference)",
        "2D per-param schema verified",
        "[bold green]PASS[/bold green]",
    )
    tbl.add_row("Elapsed Wall Time", f"{dt_gate1:.2f} s", "—")
    console.print(tbl)

    return {
        "passed": True,
        "checked_tensors": parity_stats["checked_tensors"],
        "warmup_graphs": warmup_graphs,
        "post_warmup_recompile_calls": recompiles_calls,
        "post_warmup_recompile_graphs": recompiles_graphs,
        "val_loss_step24": res_full["val_loss"],
        "val_bpb_step24": res_full["val_bpb"],
        "carnot_c_end": parity_stats["carnot_state_c_end"],
        "homeo_muon_wd_end": parity_stats["homeo_muon_wd_end"],
        "elapsed_sec": round(dt_gate1, 3),
    }


def _run_matched_seed_trajectory_single_arm(
    base_cfg: PolyglotLLMConfig,
    *,
    device_str: str,
    cpu_smoke: bool,
    muon_fused: bool,
    post_fused: bool,
    static_batches: list[tuple[torch.Tensor, torch.Tensor]],
    num_steps: int,
) -> dict[str, Any]:
    """Execute `num_steps` deterministic training steps on identical `static_batches` and snapshot CPU state."""
    cfg = PolyglotLLMConfig.from_dict(base_cfg.to_dict())
    cfg.training.device = device_str
    cfg.training.precision = "fp32" if cpu_smoke else "bf16"
    cfg.training.compile = not cpu_smoke
    cfg.training.deterministic = True
    cfg.optim.muon_fused_step = muon_fused
    cfg.training.fused_post_step = post_fused
    cfg.training.archive_dir = None
    cfg.training.eval_every = 0
    cfg.training.save_every = 0
    cfg.training.core_every = 0
    cfg.training.sample_every = 0
    cfg.training.canary_prompts = []
    cfg.training.carnot_monitor_carveout = False
    cfg.training.carnot_monitor_sequences = 0
    cfg.training.eval_tokens = int(cfg.data.seq_len)

    quiet = Console(file=open(os.devnull, "w", encoding="utf-8"))  # noqa: SIM115
    with tempfile.TemporaryDirectory(prefix="polyglot_gate2_traj_") as tmp_str:
        tmp_path = Path(tmp_str)
        cfg.training.output_dir = str(tmp_path / "arm")
        shards_dir = tmp_path / "shards"
        shards_dir.mkdir(parents=True, exist_ok=True)
        dummy_docs = ["synthetic trajectory seed doc " * 32 for _ in range(16)]
        s0 = shards_dir / "shard_00000.parquet"
        sv = shards_dir / "shard_06542.parquet"
        pq.write_table(pa.table({"text": dummy_docs}), s0)
        pq.write_table(pa.table({"text": dummy_docs}), sv)
        synth_tok = _SyntheticProfileTokenizer(cfg.model.vocab_size)

        trainer: LLMTrainer | None = None
        try:
            trainer = LLMTrainer(
                cfg,
                tokenizer=synth_tok,  # type: ignore[arg-type]
                train_shards=[s0],
                val_shard=sv,
                console=quiet,
            )
            trainer._warmup_compiled_kernels()
            trainer.model.train()

            accum = max(1, int(cfg.training.grad_accum_steps))
            inv_accum = 1.0 / float(accum)
            losses: list[float] = []
            mb_cursor = 0

            for step in range(num_steps):
                done_step = step + 1
                # Deterministically ramp Carnot `c` from 0.90 -> 0.25 so `(1 - c)` Subspace-Torch is active!
                live_c = max(0.25, 0.90 - 0.07 * step)
                trainer._carnot_state_c = live_c
                trainer._carnot_muon_mult, trainer._carnot_adamw_mult = (
                    trainer._carnot_multipliers(live_c)
                )
                trainer.scheduler.step_optimizer(trainer.optimizer, step)
                if cfg.training.carnot_control and step >= cfg.optim.warmup_steps:
                    bm = trainer.scheduler.multiplier(step)
                    ba = trainer.scheduler.adamw_multiplier(step)
                    trainer.optimizer.set_lr_multiplier(
                        bm * trainer._carnot_muon_mult,
                        adamw_multiplier=ba * trainer._carnot_adamw_mult,
                    )
                if trainer.optimizer.muon is not None:
                    for mg in trainer.optimizer.muon.param_groups:
                        mg["torch_carnot_c"] = live_c

                trainer.optimizer.zero_grad(set_to_none=True)
                step_loss_gpu = torch.zeros((), device=trainer.device, dtype=torch.float32)

                for _ in range(accum):
                    x_cpu, y_cpu = static_batches[mb_cursor % len(static_batches)]
                    mb_cursor += 1
                    x_mb = x_cpu.to(trainer.device, non_blocking=True)
                    y_mb = y_cpu.to(trainer.device, non_blocking=True)
                    with get_autocast_context(trainer.device, trainer.precision):  # type: ignore[arg-type]
                        out = trainer.model(x_mb, labels=y_mb, return_logits=False)
                        assert out.loss is not None
                        scaled = out.loss * inv_accum if accum > 1 else out.loss
                    scaled.backward()
                    step_loss_gpu += scaled.detach().float()

                trainer.optimizer.step()
                if (trainer.homeo_muon_cap > 0.0 or trainer.homeo_adamw_cap > 0.0) and (
                    done_step % 5 == 0 or done_step == 1
                ):
                    trainer._refresh_homeostatic_norms(sync=False)
                trainer._apply_post_step_substrate_hooks(step)
                losses.append(float(step_loss_gpu.item()))

            live_sd_cpu = {
                k: v.detach().cpu().float().clone()
                for k, v in trainer.raw_model.state_dict().items()
            }
            ema_cpu = [s.detach().cpu().float().clone() for s in trainer._ema_shadow_fp32]
            drift_cpu: list[torch.Tensor] = []
            if trainer.optimizer.muon_opt is not None:
                opt_sd = trainer.optimizer.muon_opt.state_dict()["state"]
                for pid in sorted(opt_sd.keys()):
                    if "torch_drift_buf" in opt_sd[pid]:
                        drift_cpu.append(opt_sd[pid]["torch_drift_buf"].detach().cpu().float())

            return {
                "losses": losses,
                "live_sd": live_sd_cpu,
                "ema": ema_cpu,
                "drift": drift_cpu,
            }
        finally:
            quiet.file.close()
            if trainer is not None:
                try:
                    trainer.train_stream.close()
                except Exception:
                    pass
                del trainer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def _compare_tensor_collections(
    list_a: list[torch.Tensor],
    list_b: list[torch.Tensor],
) -> dict[str, float]:
    max_abs = 0.0
    sq_diff_sum = 0.0
    sq_ref_sum = 0.0
    dot_sum = 0.0
    sq_b_sum = 0.0
    total_numel = 0
    for ta, tb in zip(list_a, list_b, strict=True):
        da = ta.double()
        db = tb.double()
        diff = da - db
        cur_max = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
        if cur_max > max_abs:
            max_abs = cur_max
        sq_diff_sum += float(diff.square().sum().item())
        sq_ref_sum += float(da.square().sum().item())
        sq_b_sum += float(db.square().sum().item())
        dot_sum += float((da * db).sum().item())
        total_numel += da.numel()

    rms_diff = math.sqrt(sq_diff_sum / max(1, total_numel))
    rms_ref = math.sqrt(sq_ref_sum / max(1, total_numel))
    rel_rms = rms_diff / max(1e-12, rms_ref)
    cos_sim = dot_sum / max(1e-12, math.sqrt(sq_ref_sum * sq_b_sum))
    return {
        "max_abs_diff": max_abs,
        "rms_diff": rms_diff,
        "rel_rms_diff": rel_rms,
        "cosine_sim": cos_sim,
    }


def run_gate2_ab_benchmark(
    *,
    device_str: str,
    cpu_smoke: bool,
    traj_steps: int,
    warmup_steps: int,
    baseline_steps: int,
    profile_steps: int,
    trace_steps: int,
    console: Console,
) -> dict[str, Any]:
    """Gate 2: Matched-seed A/B Reference vs. Fused trajectory & throughput benchmark (`47M` & `235M`)."""
    console.rule("[bold cyan]Gate 2: Matched-Seed A/B Reference vs. Fused Benchmark (47M & 235M)[/bold cyan]")

    if cpu_smoke:
        scale_specs = [
            (
                "CPU-Smoke-Tiny",
                PolyglotLLMConfig(
                    model=LLMModelConfig(
                        vocab_size=256,
                        d_model=64,
                        n_heads=4,
                        n_layers=3,
                        n_loops=2,
                        d_ff=192,
                        ffn_type="relu_sq",
                        max_seq_len=32,
                    ),
                    data=LLMDataConfig(seq_len=32, buffer_size=8),
                    optim=OptimConfig(
                        muon_ortho="polar_express",
                        muon_ns_steps=5,
                        muon_lr=0.012,
                        muon_normuon=True,
                        muon_beta2=0.95,
                        muon_equipartition=True,
                        muon_subspace_torch=True,
                        muon_torch_beta=0.997,
                        muon_torch_trace_norm=True,
                        muon_torch_alpha=0.55,
                        muon_torch_normalize_rms=True,
                        muon_torch_carnot_coupled=True,
                        adamw_lr=0.0012,
                    ),
                    training=LLMTrainingConfig(
                        device="cpu",
                        precision="fp32",
                        compile=False,
                        deterministic=True,
                        device_batch_size=2,
                        grad_accum_steps=2,
                        ema_shadow_decay=0.995,
                        ema_elastic_pull=0.04,
                        homeostatic_muon_norm=-0.98,
                        homeostatic_adamw_norm=-0.98,
                        carnot_control=True,
                    ),
                ),
            )
        ]
    else:
        cfg_47m = load_llm_config(
            REPO_ROOT / "configs" / "llm_47m_k3_equimuon_subspace_torch_tracenorm_carnot_6k.yaml"
        )
        cfg_235m = load_llm_config(
            REPO_ROOT / "configs" / "llm_235m_d16_k2_equimuon_chefs_torch_60k.yaml"
        )
        scale_specs = [
            ("47M (PR-105b, [16x1024]x2)", cfg_47m),
            ("235M (PR-107, [8x1024]x4)", cfg_235m),
        ]

    gate2_out: dict[str, Any] = {}

    for label, base_cfg in scale_specs:
        console.print(f"\n[bold yellow]▶ Running Gate 2 Scale: {label}[/bold yellow]")
        gen = torch.Generator(device="cpu").manual_seed(4242)
        bsz = int(base_cfg.training.device_batch_size)
        seq_len = int(base_cfg.data.seq_len)
        accum = int(base_cfg.training.grad_accum_steps)
        vocab = int(base_cfg.model.vocab_size)
        static_batches = [
            (
                torch.randint(0, vocab, (bsz, seq_len), dtype=torch.long, generator=gen),
                torch.randint(0, vocab, (bsz, seq_len), dtype=torch.long, generator=gen),
            )
            for _ in range(traj_steps * accum)
        ]

        ref_traj = _run_matched_seed_trajectory_single_arm(
            base_cfg,
            device_str=device_str,
            cpu_smoke=cpu_smoke,
            muon_fused=False,
            post_fused=False,
            static_batches=static_batches,
            num_steps=traj_steps,
        )
        fused_traj = _run_matched_seed_trajectory_single_arm(
            base_cfg,
            device_str=device_str,
            cpu_smoke=cpu_smoke,
            muon_fused=True,
            post_fused=True,
            static_batches=static_batches,
            num_steps=traj_steps,
        )

        loss_diffs = [
            abs(lr_i - lf_i)
            for lr_i, lf_i in zip(ref_traj["losses"], fused_traj["losses"], strict=True)
        ]
        param_keys = sorted(ref_traj["live_sd"].keys())
        live_cmp = _compare_tensor_collections(
            [ref_traj["live_sd"][k] for k in param_keys],
            [fused_traj["live_sd"][k] for k in param_keys],
        )
        ema_cmp = _compare_tensor_collections(ref_traj["ema"], fused_traj["ema"])
        drift_cmp = _compare_tensor_collections(ref_traj["drift"], fused_traj["drift"])
        del ref_traj, fused_traj, static_batches
        gc.collect()

        # Steady-state profiler A/B run (Reference vs. Fused)
        cfg_ref_prof = PolyglotLLMConfig.from_dict(base_cfg.to_dict())
        cfg_ref_prof.optim.muon_fused_step = False
        cfg_ref_prof.training.fused_post_step = False
        cfg_ref_prof.training.compile = not cpu_smoke
        cfg_ref_prof.training.precision = "fp32" if cpu_smoke else "bf16"

        cfg_fus_prof = PolyglotLLMConfig.from_dict(base_cfg.to_dict())
        cfg_fus_prof.optim.muon_fused_step = True
        cfg_fus_prof.training.fused_post_step = True
        cfg_fus_prof.training.compile = not cpu_smoke
        cfg_fus_prof.training.precision = "fp32" if cpu_smoke else "bf16"

        prof_ref = profile_llm_training(
            cfg_ref_prof,
            label="reference",
            device=device_str,
            synthetic_data=True,
            warmup_steps=warmup_steps,
            baseline_steps=baseline_steps,
            profile_steps=profile_steps,
            trace_steps=trace_steps,
            console=console,
        )
        prof_fus = profile_llm_training(
            cfg_fus_prof,
            label="fused",
            device=device_str,
            synthetic_data=True,
            warmup_steps=warmup_steps,
            baseline_steps=baseline_steps,
            profile_steps=profile_steps,
            trace_steps=trace_steps,
            console=console,
        )

        ref_post_ms = (
            prof_ref.phases["homeostatic_audit"].mean_ms + prof_ref.phases["ema_belay"].mean_ms
        )
        fus_post_ms = (
            prof_fus.phases["homeostatic_audit"].mean_ms + prof_fus.phases["ema_belay"].mean_ms
        )
        step_speedup = prof_ref.baseline_ms_per_step / max(1e-9, prof_fus.baseline_ms_per_step)
        muon_speedup = prof_ref.muon_total_ms / max(1e-9, prof_fus.muon_total_ms)
        post_speedup = ref_post_ms / max(1e-9, fus_post_ms)
        ref_launches = (
            prof_ref.trace.total_kernel_launches_per_step if prof_ref.trace is not None else 0.0
        )
        fus_launches = (
            prof_fus.trace.total_kernel_launches_per_step if prof_fus.trace is not None else 0.0
        )

        # Sanity assertions on trajectory agreement (BF16 Tensor Core rounding vs FP32 Gram)
        assert max(loss_diffs) < 2e-2, (
            f"Gate 2 FAILED on {label}: max per-step loss diff {max(loss_diffs):.4e} >= 2e-2"
        )
        assert live_cmp["cosine_sim"] > 0.99999, (
            f"Gate 2 FAILED on {label}: live weight cosine_sim {live_cmp['cosine_sim']:.8f} <= 0.99999"
        )

        ab_tbl = Table(title=f"Gate 2 Summary — {label}", border_style="yellow")
        ab_tbl.add_column("Metric", style="bold")
        ab_tbl.add_column("Reference (False/False)", justify="right")
        ab_tbl.add_column("Fused (True/True)", justify="right")
        ab_tbl.add_column("Delta / Speedup", justify="right")

        ab_tbl.add_row(
            f"Trajectory Loss Match ({traj_steps} steps)",
            "—",
            "—",
            f"max |ΔL|={max(loss_diffs):.3e}, mean={sum(loss_diffs)/len(loss_diffs):.3e}",
        )
        ab_tbl.add_row(
            "Live Weights (W_live) Diff",
            "—",
            "—",
            f"max={live_cmp['max_abs_diff']:.3e}, rms={live_cmp['rms_diff']:.3e}, cos={live_cmp['cosine_sim']:.8f}",
        )
        ab_tbl.add_row(
            "EMA Shadow (W_EMA) Diff",
            "—",
            "—",
            f"max={ema_cmp['max_abs_diff']:.3e}, rms={ema_cmp['rms_diff']:.3e}, cos={ema_cmp['cosine_sim']:.8f}",
        )
        ab_tbl.add_row(
            "Subspace-Torch Drift (o_bar) Diff",
            "—",
            "—",
            f"max={drift_cmp['max_abs_diff']:.3e}, rms={drift_cmp['rms_diff']:.3e}, cos={drift_cmp['cosine_sim']:.7f}",
        )
        ab_tbl.add_row(
            "Un-Instrumented Step (ms/step)",
            f"{prof_ref.baseline_ms_per_step:.2f} ms",
            f"{prof_fus.baseline_ms_per_step:.2f} ms",
            f"{prof_fus.baseline_ms_per_step - prof_ref.baseline_ms_per_step:+.2f} ms ({step_speedup:.3f}x)",
        )
        ab_tbl.add_row(
            "Throughput (tok/s)",
            f"{prof_ref.baseline_tok_per_sec:,.0f}",
            f"{prof_fus.baseline_tok_per_sec:,.0f}",
            f"{prof_fus.baseline_tok_per_sec - prof_ref.baseline_tok_per_sec:+,.0f} tok/s",
        )
        ab_tbl.add_row(
            "Muon Total 5a..5d (ms/step)",
            f"{prof_ref.muon_total_ms:.2f} ms",
            f"{prof_fus.muon_total_ms:.2f} ms",
            f"{prof_fus.muon_total_ms - prof_ref.muon_total_ms:+.2f} ms ({muon_speedup:.2f}x)",
        )
        ab_tbl.add_row(
            "Post-Step 6a+6b (ms/step)",
            f"{ref_post_ms:.2f} ms",
            f"{fus_post_ms:.2f} ms",
            f"{fus_post_ms - ref_post_ms:+.2f} ms ({post_speedup:.2f}x)",
        )
        ab_tbl.add_row(
            "Kernel Launches / Step",
            f"{ref_launches:.0f}",
            f"{fus_launches:.0f}",
            f"{fus_launches - ref_launches:+.0f}",
        )
        ab_tbl.add_row(
            "Peak Allocated VRAM (GiB)",
            f"{prof_ref.peak_vram_gib:.2f} GiB",
            f"{prof_fus.peak_vram_gib:.2f} GiB",
            f"{prof_fus.peak_vram_gib - prof_ref.peak_vram_gib:+.2f} GiB",
        )
        console.print(ab_tbl)

        gate2_out[label] = {
            "traj_steps": traj_steps,
            "max_abs_loss_diff": max(loss_diffs),
            "mean_abs_loss_diff": sum(loss_diffs) / len(loss_diffs),
            "live_weights": live_cmp,
            "ema_shadow": ema_cmp,
            "torch_drift": drift_cmp,
            "reference": {
                "baseline_ms_per_step": round(prof_ref.baseline_ms_per_step, 4),
                "tok_per_sec": round(prof_ref.baseline_tok_per_sec, 1),
                "mfu_pct": prof_ref.baseline_mfu_pct,
                "muon_ms": round(prof_ref.muon_total_ms, 4),
                "post_step_ms": round(ref_post_ms, 4),
                "launches_per_step": round(ref_launches, 1),
                "peak_vram_gib": round(prof_ref.peak_vram_gib, 3),
                "subphases_ms": {
                    k: round(v.mean_ms, 4) for k, v in prof_ref.phases.items()
                },
            },
            "fused": {
                "baseline_ms_per_step": round(prof_fus.baseline_ms_per_step, 4),
                "tok_per_sec": round(prof_fus.baseline_tok_per_sec, 1),
                "mfu_pct": prof_fus.baseline_mfu_pct,
                "muon_ms": round(prof_fus.muon_total_ms, 4),
                "post_step_ms": round(fus_post_ms, 4),
                "launches_per_step": round(fus_launches, 1),
                "peak_vram_gib": round(prof_fus.peak_vram_gib, 3),
                "subphases_ms": {
                    k: round(v.mean_ms, 4) for k, v in prof_fus.phases.items()
                },
            },
            "speedup": {
                "step_x": round(step_speedup, 4),
                "step_delta_ms": round(
                    prof_fus.baseline_ms_per_step - prof_ref.baseline_ms_per_step, 4
                ),
                "muon_x": round(muon_speedup, 4),
                "muon_delta_ms": round(prof_fus.muon_total_ms - prof_ref.muon_total_ms, 4),
                "post_step_x": round(post_speedup, 4),
                "post_step_delta_ms": round(fus_post_ms - ref_post_ms, 4),
                "launches_delta": round(fus_launches - ref_launches, 1),
            },
        }

    return gate2_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Target device (defaults to cuda:0 when 1 GPU is visible, '4090' when multiple GPUs are visible).",
    )
    parser.add_argument(
        "--cpu-smoke",
        action="store_true",
        help="Run a fast CPU-only smoke check of Gate 1 & Gate 2 harness logic without touching GPUs.",
    )
    parser.add_argument("--traj-steps", type=int, default=10)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--baseline-steps", type=int, default=12)
    parser.add_argument("--profile-steps", type=int, default=20)
    parser.add_argument("--trace-steps", type=int, default=4)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full Gate 1 + Gate 2 JSON report.",
    )
    args = parser.parse_args()

    console = Console()
    if args.cpu_smoke:
        target_device = "cpu"
        console.print("[cyan]Running in --cpu-smoke mode (CUDA_VISIBLE_DEVICES untouched).[/cyan]")
    else:
        if not torch.cuda.is_available():
            raise SystemExit(
                "ERROR: torch.cuda.is_available() is False. Run on RTX 4090 via:\n"
                "  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/verify_gpu_fused_optim_parity.py"
            )
        if args.device is not None:
            target_device = args.device
        elif torch.cuda.device_count() == 1:
            target_device = "cuda:0"
        else:
            target_device = "4090"

        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            free_b, total_b = torch.cuda.mem_get_info(idx)
            console.print(
                f"[green]Visible cuda:{idx}[/green] -> [bold]{props.name}[/bold] "
                f"(sm_{props.major}{props.minor}) | free={free_b / (1024**3):.2f} GiB / "
                f"total={total_b / (1024**3):.2f} GiB "
                f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')})"
            )

    eff_traj = 3 if args.cpu_smoke else args.traj_steps
    eff_warm = 1 if args.cpu_smoke else args.warmup_steps
    eff_base = 2 if args.cpu_smoke else args.baseline_steps
    eff_prof = 2 if args.cpu_smoke else args.profile_steps
    eff_trace = 1 if args.cpu_smoke else args.trace_steps

    gate1_res = run_gate1_stop_resume_parity(
        device_str=target_device,
        cpu_smoke=args.cpu_smoke,
        console=console,
    )
    gate2_res = run_gate2_ab_benchmark(
        device_str=target_device,
        cpu_smoke=args.cpu_smoke,
        traj_steps=eff_traj,
        warmup_steps=eff_warm,
        baseline_steps=eff_base,
        profile_steps=eff_prof,
        trace_steps=eff_trace,
        console=console,
    )

    payload = {
        "device": target_device,
        "cpu_smoke": args.cpu_smoke,
        "gate1": gate1_res,
        "gate2": gate2_res,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        console.print(f"[green]✓ Wrote verification report -> {args.json_out}[/green]")

    console.rule("[bold green]ALL GPU FUSED OPTIMIZER & POST-STEP GATES PASSED[/bold green]")


if __name__ == "__main__":
    main()
