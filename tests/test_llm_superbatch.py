"""Tests for Causal LLM superbatch (`total_batch_size`), Power-Lines/Belay scaling & 0-ULP resume."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rich.console import Console
import torch

from polyglot.config import OptimConfig
from polyglot.llm.config import (
    LLMDataConfig,
    LLMModelConfig,
    LLMTrainingConfig,
    PolyglotLLMConfig,
    parse_token_count,
)
from polyglot.llm.trainer import LLMTrainer
from polyglot.storage import StorageConfig


class _CharLevelDummyTokenizer:
    """Fast deterministic CPU byte/char tokenizer for unit tests."""

    vocab_size: int = 128
    bos_token_id: int = 1

    def encode(
        self,
        text: str | list[str],
        *,
        prepend_bos: bool = False,
        num_threads: int = 1,
    ) -> list[int] | list[list[int]]:
        _ = num_threads

        def _enc_one(s: str) -> list[int]:
            ids = [2 + (ord(ch) % 120) for ch in s]
            return ([self.bos_token_id, *ids] if prepend_bos else ids) or [self.bos_token_id]

        if isinstance(text, str):
            return _enc_one(text)
        return [_enc_one(item) for item in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(65 + (tid % 26)) for tid in ids if tid != self.bos_token_id)

    def compute_token_bytes(self, device: str | torch.device = "cpu") -> torch.Tensor:
        tb = torch.ones(self.vocab_size, dtype=torch.int64, device=device)
        tb[self.bos_token_id] = 0
        return tb

    def metadata(self) -> dict[str, Any]:
        return {"vocab_size": self.vocab_size, "bos_token_id": self.bos_token_id}


def _make_toy_shards(tmp_path: Path) -> tuple[list[Path], Path]:
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    docs = [
        f"Document {i}: Superbatch gradient accumulation amortizes Polar Express orthogonalization "
        f"while preserving Riemannian Carnot equilibrium across token horizon {i * 17}."
        for i in range(96)
    ]
    train_p = shard_dir / "shard_00000.parquet"
    val_p = shard_dir / "shard_06542.parquet"
    pq.write_table(pa.table({"text": docs}), train_p, row_group_size=16)
    pq.write_table(pa.table({"text": docs[:32]}), val_p, row_group_size=16)
    return [train_p], val_p


def test_parse_token_count_and_superbatch_geometry() -> None:
    assert parse_token_count("512k", binary=True) == 524_288
    assert parse_token_count("32k", binary=True) == 32_768
    assert parse_token_count("1M", binary=True) == 1_048_576
    assert parse_token_count("200M", binary=False) == 200_000_000
    assert parse_token_count("2B", binary=False) == 2_000_000_000
    assert parse_token_count("192Mi", binary=False) == 201_326_592

    cfg = PolyglotLLMConfig(
        model=LLMModelConfig(vocab_size=128, d_model=64, n_heads=4, n_layers=4, max_seq_len=1024),
        data=LLMDataConfig(seq_len=1024),
        training=LLMTrainingConfig(
            device_batch_size=16,
            total_batch_size="512k",
            max_tokens=196_608_000,
        ),
        storage=StorageConfig(library_dir="none"),
    )
    assert cfg.training.total_batch_size == 524_288
    assert cfg.training.grad_accum_steps == 32
    assert cfg.tokens_per_step == 524_288
    assert cfg.training.max_steps == 375

    # Override device_batch_size -> 32 via apply_overrides: grad_accum_steps auto-updates to 16
    cfg32 = cfg.apply_overrides(["training.device_batch_size=32"])
    assert cfg32.training.grad_accum_steps == 16
    assert cfg32.tokens_per_step == 524_288
    assert cfg32.training.max_steps == 375

    with pytest.raises(ValueError, match="exact multiple"):
        PolyglotLLMConfig(
            data=LLMDataConfig(seq_len=1024),
            training=LLMTrainingConfig(device_batch_size=12, total_batch_size="512k"),
            storage=StorageConfig(library_dir="none"),
        )


def test_power_lines_lr_and_belay_similitude_scaling() -> None:
    cfg = PolyglotLLMConfig(
        data=LLMDataConfig(seq_len=1024),
        optim=OptimConfig(muon_lr=0.0085, adamw_lr=0.00085, muon_torch_beta=0.997),
        training=LLMTrainingConfig(
            device_batch_size=16,
            total_batch_size="512k",
            batch_scale_ref_tokens="32k",
            batch_lr_scale_power=0.5,
            batch_ema_scale_power=0.5,
            ema_shadow_decay=0.996,
            ema_elastic_pull=0.04,
        ),
        storage=StorageConfig(library_dir="none"),
    )
    assert cfg.batch_ratio == pytest.approx(16.0)
    assert cfg.batch_lr_scale == pytest.approx(4.0)
    assert cfg.effective_muon_lr == pytest.approx(0.034)
    assert cfg.effective_adamw_lr == pytest.approx(0.0034)
    assert cfg.effective_ema_shadow_decay == pytest.approx(0.996**4.0)
    assert cfg.effective_muon_torch_beta == pytest.approx(0.997**4.0)

    # Dimensionless Belay spring-to-EMA ratio (eta * pull) / (1 - beta_EMA) matches within <0.6%
    ref_ratio = (0.0085 * 0.04) / (1.0 - 0.996)
    super_ratio = (cfg.effective_muon_lr * 0.04) / (1.0 - cfg.effective_ema_shadow_decay)
    assert super_ratio == pytest.approx(ref_ratio, rel=0.01)

    # Action-horizon momentum similitude (`batch_momentum_scale_power=0.5`) & `warmup_tokens`
    cfg_mom = PolyglotLLMConfig(
        data=LLMDataConfig(seq_len=1024),
        optim=OptimConfig(
            muon_lr=0.0085,
            muon_momentum=0.95,
            muon_beta2=0.95,
            adamw_lr=0.00085,
            adamw_betas=(0.9, 0.95),
            warmup_steps=500,
        ),
        training=LLMTrainingConfig(
            device_batch_size=16,
            total_batch_size="128k",
            warmup_tokens=16_384_000,
            batch_scale_ref_tokens="32k",
            batch_lr_scale_power=0.5,
            batch_ema_scale_power=0.5,
            batch_momentum_scale_power=0.5,
            ema_shadow_decay=0.996,
        ),
        storage=StorageConfig(library_dir="none"),
    )
    assert cfg_mom.batch_ratio == pytest.approx(4.0)
    assert cfg_mom.optim.warmup_steps == 125
    assert cfg_mom.effective_muon_momentum == pytest.approx(0.95**2.0)
    assert cfg_mom.effective_muon_beta2 == pytest.approx(0.95**2.0)
    assert cfg_mom.effective_adamw_betas[0] == pytest.approx(0.9**2.0)
    assert cfg_mom.effective_adamw_betas[1] == pytest.approx(0.95**2.0)
    # Geodesic momentum arc length eta / (1 - mu) matches reference within <2.6%
    ref_mom_arc = 0.0085 / (1.0 - 0.95)
    super_mom_arc = cfg_mom.effective_muon_lr / (1.0 - cfg_mom.effective_muon_momentum)
    assert super_mom_arc == pytest.approx(ref_mom_arc, rel=0.03)


def test_carnot_token_normalized_equivalence(tmp_path: Path) -> None:
    train_shards, val_shard = _make_toy_shards(tmp_path)
    tok = _CharLevelDummyTokenizer()

    def _make_trainer(total_batch: int, out_sub: str) -> LLMTrainer:
        cfg = PolyglotLLMConfig(
            model=LLMModelConfig(vocab_size=128, d_model=32, n_heads=4, n_layers=3, max_seq_len=1024),
            data=LLMDataConfig(seq_len=1024, buffer_size=32),
            optim=OptimConfig(warmup_steps=0),
            training=LLMTrainingConfig(
                output_dir=str(tmp_path / out_sub),
                archive_dir=None,
                device="cpu",
                compile=False,
                device_batch_size=8,
                total_batch_size=total_batch,
                batch_scale_ref_tokens=32_768,
                eval_tokens=8192,
                carnot_monitor_sequences=0,
                ema_shadow_decay=0.995,
                carnot_control=True,
                carnot_gap_min=0.015,
                carnot_gap_max=0.145,
                carnot_progress_scale=1.15,
                carnot_damping=0.35,
            ),
            storage=StorageConfig(library_dir="none"),
        )
        return LLMTrainer(
            cfg,
            tokenizer=tok,  # type: ignore[arg-type]
            train_shards=train_shards,
            val_shard=val_shard,
            console=Console(file=io.StringIO(), force_terminal=False),
        )

    tr_32k = _make_trainer(32_768, "c_32k")
    tr_512k = _make_trainer(524_288, "c_512k")

    # Seed initial eval at 32.768M tokens (step 1000 @ 32k == step 62.5 @ 512k -> use 1024 vs 64 = 33.55M tok)
    tr_32k._step_carnot_controller(1024, 3.20, 0.050)
    tr_512k._step_carnot_controller(64, 3.20, 0.050)

    p32, tg32 = tr_32k._step_carnot_controller(2048, 3.12, 0.045)
    p512, tg512 = tr_512k._step_carnot_controller(128, 3.12, 0.045)

    assert p512 == pytest.approx(p32, rel=1e-9)
    assert tg512 == pytest.approx(tg32, rel=1e-9)
    assert tr_512k._carnot_state_c == pytest.approx(tr_32k._carnot_state_c, rel=1e-9)


def test_superbatch_0ulp_stop_resume_parity_no_double_scaling(tmp_path: Path) -> None:
    """Verify `0 -> 4` vs `0 -> 2 + resume 2 -> 4` is 0-ULP identical with superbatch scaling active."""
    train_shards, val_shard = _make_toy_shards(tmp_path)
    tok = _CharLevelDummyTokenizer()

    def _build_cfg(out_dir: Path, max_steps: int) -> PolyglotLLMConfig:
        return PolyglotLLMConfig(
            model=LLMModelConfig(
                vocab_size=128,
                d_model=32,
                n_heads=4,
                n_layers=4,
                n_loops=2,
                d_ff=64,
                ffn_type="relu_sq",
                max_seq_len=32,
            ),
            data=LLMDataConfig(seq_len=32, buffer_size=32),
            optim=OptimConfig(
                muon_lr=0.008,
                adamw_lr=0.0008,
                muon_ns_steps=5,
                muon_equipartition=True,
                muon_subspace_torch=True,
                muon_torch_trace_norm=True,
                muon_torch_beta=0.99,
                muon_torch_alpha=0.5,
                muon_torch_normalize_rms=True,
                muon_torch_carnot_coupled=True,
                warmup_steps=1,
            ),
            training=LLMTrainingConfig(
                output_dir=str(out_dir),
                archive_dir=None,
                seed=123,
                device="cpu",
                precision="fp32",
                compile=False,
                deterministic=True,
                max_steps=max_steps,
                device_batch_size=2,
                total_batch_size=256,  # 2 * 32 * 4 accum_steps = 256 tok/step
                batch_scale_ref_tokens=64,  # B / B_ref = 4.0 -> lr x2.0, beta^2.0
                batch_lr_scale_power=0.5,
                batch_ema_scale_power=0.5,
                log_every=1,
                eval_every=2,
                save_every=2,
                core_every=0,
                sample_every=0,
                eval_tokens=128,
                ema_shadow_decay=0.98,
                ema_elastic_pull=0.04,
                homeostatic_muon_norm=-1.05,
                homeostatic_adamw_norm=-1.05,
                carnot_control=True,
                carnot_monitor_sequences=4,
                carnot_monitor_carveout=True,
            ),
            storage=StorageConfig(library_dir="none"),
        )

    dir_full = tmp_path / "run_full"
    tr_full = LLMTrainer(
        _build_cfg(dir_full, 4),
        tokenizer=tok,  # type: ignore[arg-type]
        train_shards=train_shards,
        val_shard=val_shard,
        console=Console(file=io.StringIO(), force_terminal=False),
    )
    assert tr_full.cfg.training.grad_accum_steps == 4
    assert tr_full._eff_muon_lr == pytest.approx(0.016)
    assert tr_full._eff_ema_shadow_decay == pytest.approx(0.98**2.0)
    tr_full.train()

    dir_split = tmp_path / "run_split"
    tr_p1 = LLMTrainer(
        _build_cfg(dir_split, 2),
        tokenizer=tok,  # type: ignore[arg-type]
        train_shards=train_shards,
        val_shard=val_shard,
        console=Console(file=io.StringIO(), force_terminal=False),
    )
    tr_p1.train()

    tr_p2 = LLMTrainer(
        _build_cfg(dir_split, 4),
        resume_from=dir_split / "latest.pt",
        tokenizer=tok,  # type: ignore[arg-type]
        train_shards=train_shards,
        val_shard=val_shard,
        console=Console(file=io.StringIO(), force_terminal=False),
    )
    # Ensure resume did NOT double-scale muon_lr or ema_shadow_decay!
    assert tr_p2.cfg.optim.muon_lr == pytest.approx(0.008)
    assert tr_p2._eff_muon_lr == pytest.approx(0.016)
    assert tr_p2._eff_ema_shadow_decay == pytest.approx(0.98**2.0)
    tr_p2.train()

    ckpt_full = torch.load(dir_full / "latest.pt", map_location="cpu", weights_only=True)
    ckpt_split = torch.load(dir_split / "latest.pt", map_location="cpu", weights_only=True)

    for k, t_a in ckpt_full["model_state_dict"].items():
        assert torch.equal(t_a, ckpt_split["model_state_dict"][k]), f"W_EMA mismatch on {k}"
    for k, t_a in ckpt_full["live_model_state_dict"].items():
        assert torch.equal(t_a, ckpt_split["live_model_state_dict"][k]), f"W_live mismatch on {k}"
    for i, (s_a, s_b) in enumerate(
        zip(ckpt_full["ema_shadow_fp32"], ckpt_split["ema_shadow_fp32"], strict=True)
    ):
        assert torch.equal(s_a, s_b), f"ema_shadow_fp32[{i}] mismatch"
