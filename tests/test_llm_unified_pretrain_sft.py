"""Verification suite for Unified Pretrain & SFT Config, Stream Packing, `LLMTrainer` & CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from typer.testing import CliRunner

from polyglot import storage as storage_mod
from polyglot.config import OptimConfig
from polyglot.llm import data as llm_data_mod
from polyglot.llm import sft as llm_sft_mod
from polyglot.llm.cli import app
from polyglot.llm.config import (
    LLMDataConfig,
    LLMModelConfig,
    LLMTrainingConfig,
    PolyglotLLMConfig,
    load_llm_config,
)
from polyglot.llm.data import BOSBestFitStream, BaseBestFitTokenStream
from polyglot.llm.sft import BOSBestFitPadSFTStream, CustomJSON, HubDataset
from polyglot.llm.sft_trainer import LLMSFTTrainer, load_llm_sft_config
from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.llm.trainer import LLMTrainer

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def chat_tokenizer() -> LLMTokenizer:
    return LLMTokenizer.from_tiktoken("gpt2", add_chat_special_tokens=True)


def _write_synthetic_climbmix_shards(data_dir: Path) -> tuple[Path, Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    docs = [
        f"Document {idx}: Polyglot unified pretraining and SFT physics verification text. "
        f"EquiMuon and Carnot control maintain stable spectral geometry across steps {idx * 7}."
        for idx in range(96)
    ]
    tbl = pa.table({"text": docs})
    train_p = data_dir / "shard_00000.parquet"
    val_p = data_dir / "shard_06542.parquet"
    pq.write_table(tbl, train_p, row_group_size=16)
    pq.write_table(tbl, val_p, row_group_size=16)
    return train_p, val_p


def _write_synthetic_sft_jsonl(path: Path, count: int = 40) -> Path:
    rows = [
        [
            {"role": "user", "content": f"Question {i}: What is {i} * 3 + 2?"},
            {"role": "assistant", "content": f"Computing {i} * 3 + 2 gives {i * 3 + 2}."},
        ]
        for i in range(count)
    ]
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    return path


def test_hierarchical_polyglot_llm_config_aliases_overrides_and_real_yamls() -> None:
    cfg = PolyglotLLMConfig()
    assert cfg.training.phase == "pretrain"
    assert cfg.training.loss_chunk_tokens == 2048

    # Flat @property + @setter aliases forward cleanly to `pretrain` / `sft` subsections
    cfg.data.data_dir = "/tmp/climb_primary"
    assert cfg.data.pretrain.data_dir == "/tmp/climb_primary"
    cfg.data.train_tasks = [{"type": "identity", "count": 32}]
    assert cfg.data.sft.train_tasks == [{"type": "identity", "count": 32}]

    cfg.training.eval_tokens = 262_144
    assert cfg.training.pretrain.eval_tokens == 262_144
    cfg.training.muon_focus_sampling = True
    assert cfg.training.pretrain.muon_focus_sampling is True
    cfg.training.seamless = True
    assert cfg.training.sft.seamless is True
    cfg.training.chatcore_every = 150
    assert cfg.training.sft.chatcore_every == 150

    # Validation: seamless SFT with ema_shadow_decay=0.0 is rejected
    with pytest.raises(ValueError, match="ema_shadow_decay > 0"):
        cfg.apply_overrides(["training.phase=sft", "training.ema_shadow_decay=0.0"])

    # Both 2-part legacy and 3-part hierarchical `--set` overrides work seamlessly
    ov_cfg = cfg.apply_overrides(
        [
            "data.pretrain.tokenizer_threads=2",
            "data.tokenizer_batch_size=32",
            "data.sft.seed=123",
            "training.phase=sft",
            "training.ema_shadow_decay=0.995",
            "training.pretrain.eval_tokens=131072",
            "training.sft.carnot_monitor_convs=64",
            "training.chatcore_max_gen=12",
            "training.loss_chunk_tokens=1024",
            "storage.library_dir=none",
        ]
    )
    assert ov_cfg.data.tokenizer_threads == 2
    assert ov_cfg.data.pretrain.tokenizer_batch_size == 32
    assert ov_cfg.data.sft.seed == 123
    assert ov_cfg.training.phase == "sft"
    assert ov_cfg.training.eval_tokens == 131_072
    assert ov_cfg.training.sft.carnot_monitor_convs == 64
    assert ov_cfg.training.sft.chatcore_max_gen == 12
    assert ov_cfg.training.loss_chunk_tokens == 1024
    assert ov_cfg.storage.resolved_library_dir() is None

    # Load real pretrain and hierarchical + legacy flat SFT YAML presets
    pretrain_yamls = sorted((REPO_ROOT / "configs").glob("llm_47m*.yaml"))
    assert pretrain_yamls, "Expected at least one configs/llm_47m*.yaml preset"
    pt_cfg = load_llm_config(pretrain_yamls[0])
    assert pt_cfg.training.phase == "pretrain"

    for sft_name, exp_seamless in (
        ("sft_chat_quick.yaml", False),
        ("sft_chat_quick_seamless.yaml", True),
        ("sft_full_nanochat_mix.yaml", False),
        ("sft_full_nanochat_mix_seamless.yaml", True),
        ("sft_235m_d16_chefs_torch.yaml", False),
    ):
        y_path = REPO_ROOT / "configs" / sft_name
        unified_sft = PolyglotLLMConfig.from_yaml(y_path)
        legacy_sft = load_llm_sft_config(y_path)
        assert unified_sft.training.sft.seamless is exp_seamless
        assert legacy_sft.training.seamless is exp_seamless
        assert unified_sft.data.sft.train_tasks == legacy_sft.data.train_tasks


def test_shared_best_fit_stream_base_and_storage_helper_deduplication(
    tmp_path: Path,
    chat_tokenizer: LLMTokenizer,
) -> None:
    assert issubclass(BOSBestFitStream, BaseBestFitTokenStream)
    assert issubclass(BOSBestFitPadSFTStream, BaseBestFitTokenStream)
    assert BaseBestFitTokenStream.find_best_fit_index([40, 12, 28, 19], 25) == 3
    assert BaseBestFitTokenStream.find_best_fit_index([40, 30], 25) == -1

    # Confirm download & parquet listing helpers point to one canonical implementation in `storage.py`
    assert llm_data_mod.download_file_atomic is storage_mod.download_file_atomic
    assert llm_data_mod.list_parquet_files is storage_mod.list_parquet_files
    assert llm_sft_mod._list_parquet_in_dir is storage_mod.list_parquet_files

    train_pq, _ = _write_synthetic_climbmix_shards(tmp_path / "climbmix")
    pt_stream = BOSBestFitStream(
        [train_pq],
        chat_tokenizer,
        batch_size=2,
        seq_len=32,
        device="cpu",
        buffer_size=8,
    )
    px, py, pst = next(iter(pt_stream))
    assert px.shape == (2, 32) and py.shape == (2, 32)
    assert "pq_idx" in pst and isinstance(pt_stream.state_dict(include_buffer=True), dict)

    sft_jsonl = _write_synthetic_sft_jsonl(tmp_path / "sft.jsonl", count=16)
    sft_stream = BOSBestFitPadSFTStream(
        CustomJSON(sft_jsonl),
        chat_tokenizer,
        batch_size=2,
        seq_len=32,
        device="cpu",
        buffer_size=8,
    )
    sx, sy, sst = next(sft_stream)
    assert sx.shape == (2, 32) and sy.shape == (2, 32)
    assert "cursor" in sst and "consumed" in sst


def _assert_zero_ulp_trainer_parity(t_full: LLMTrainer, t_resumed: LLMTrainer) -> None:
    for (name, p_a), (_, p_b) in zip(
        t_full.raw_model.named_parameters(),
        t_resumed.raw_model.named_parameters(),
        strict=True,
    ):
        assert torch.equal(p_a, p_b), f"Non-zero ULP drift on W_live parameter {name}"

    assert len(t_full._ema_shadow_fp32) == len(t_resumed._ema_shadow_fp32)
    for idx, (s_a, s_b) in enumerate(
        zip(t_full._ema_shadow_fp32, t_resumed._ema_shadow_fp32, strict=True)
    ):
        assert torch.equal(s_a, s_b), f"Non-zero ULP drift on W_EMA shadow tensor #{idx}"

    sd_a = t_full.optimizer.state_dict()
    sd_b = t_resumed.optimizer.state_dict()
    for sub_key in ("muon", "adamw"):
        sub_a = sd_a.get(sub_key)
        sub_b = sd_b.get(sub_key)
        if sub_a is None and sub_b is None:
            continue
        assert sub_a is not None and sub_b is not None
        for p_idx, st_a in sub_a["state"].items():
            st_b = sub_b["state"][p_idx]
            for buf_k, v_a in st_a.items():
                v_b = st_b[buf_k]
                if isinstance(v_a, torch.Tensor):
                    assert torch.equal(v_a, v_b), (
                        f"Non-zero ULP drift on {sub_key} state[{p_idx}][{buf_k!r}]"
                    )
                else:
                    assert v_a == v_b


def test_unified_llm_trainer_pretrain_and_sft_zero_ulp_resume_parity(
    tmp_path: Path,
    chat_tokenizer: LLMTokenizer,
) -> None:
    tok_dir = tmp_path / "tok"
    chat_tokenizer.save(tok_dir)
    climbmix_dir = tmp_path / "climbmix"
    _write_synthetic_climbmix_shards(climbmix_dir)
    sft_jsonl = _write_synthetic_sft_jsonl(tmp_path / "sft_convs.jsonl", count=32)

    mcfg = LLMModelConfig(
        vocab_size=chat_tokenizer.vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=3,
        n_loops=2,
        d_ff=128,
        ffn_type="relu_sq",
        max_seq_len=64,
    )

    def _make_pretrain_cfg(out_dir: Path, max_steps: int) -> PolyglotLLMConfig:
        return PolyglotLLMConfig(
            model=mcfg,
            data=LLMDataConfig(
                seq_len=32,
                buffer_size=8,
                tokenizer_dir=str(tok_dir),
                sft_cache_dir=str(tmp_path / "sft_cache"),
                data_dir=str(climbmix_dir),
                extra_data_dirs=[],
                tokenizer_threads=1,
                tokenizer_batch_size=8,
            ),
            optim=OptimConfig(
                muon_backend="custom",
                muon_ortho="polar_express",
                muon_lr=0.008,
                adamw_lr=0.0008,
                warmup_steps=1,
                muon_normuon=True,
                muon_equipartition=True,
                muon_subspace_torch=True,
                muon_torch_beta=0.99,
                muon_torch_trace_norm=True,
                muon_torch_alpha=0.55,
            ),
            training=LLMTrainingConfig(
                phase="pretrain",
                output_dir=str(out_dir),
                archive_dir=None,
                seed=1234,
                device="cpu",
                precision="fp32",
                compile=False,
                deterministic=True,
                loss_chunk_tokens=16,
                max_steps=max_steps,
                device_batch_size=2,
                grad_accum_steps=2,
                log_every=1,
                eval_every=2,
                save_every=2,
                core_every=0,
                sample_every=0,
                eval_tokens=128,
                canary_prompts=[],
                ema_shadow_decay=0.995,
                ema_elastic_pull=0.04,
                homeostatic_muon_norm=-1.02,
                homeostatic_adamw_norm=-1.02,
                homeostatic_wd_gain=0.25,
                carnot_control=True,
                carnot_monitor_sequences=4,
            ),
        )

    # 1. Pretrain `0 -> 4` uninterrupted vs `0 -> 2` + `--resume` `2 -> 4` (`0`-ULP parity!)
    pt_full = LLMTrainer(_make_pretrain_cfg(tmp_path / "pt_full", max_steps=4))
    pt_full.train()

    pt_half = LLMTrainer(_make_pretrain_cfg(tmp_path / "pt_half", max_steps=2))
    pt_half.train()
    pt_resumed = LLMTrainer(
        _make_pretrain_cfg(tmp_path / "pt_resumed", max_steps=4),
        resume_from=tmp_path / "pt_half" / "latest.pt",
    )
    pt_resumed.train()
    _assert_zero_ulp_trainer_parity(pt_full, pt_resumed)

    base_ckpt = tmp_path / "pt_full" / "best.pt"
    assert base_ckpt.is_file()

    # 2. Seamless SFT `0 -> 4` uninterrupted vs `0 -> 2` + `--resume` `2 -> 4` (`0`-ULP parity!)
    sft_specs = [{"type": "custom_json", "filepath": str(sft_jsonl), "repeat": 1}]

    def _make_seamless_sft_cfg(out_dir: Path, max_steps: int) -> Any:
        return load_llm_sft_config(
            REPO_ROOT / "configs" / "sft_chat_quick_seamless.yaml",
            overrides=[
                f"training.sft.base_checkpoint={base_ckpt}",
                f"training.output_dir={out_dir}",
                "training.archive_dir=null",
                "training.device=cpu",
                "training.precision=fp32",
                "training.compile=false",
                "training.loss_chunk_tokens=16",
                f"training.max_steps={max_steps}",
                "training.device_batch_size=2",
                "training.grad_accum_steps=2",
                "training.log_every=1",
                "training.eval_every=2",
                "training.save_every=2",
                "training.sft.val_batches=2",
                "training.sft.carnot_monitor_convs=6",
                "training.sft.chatcore_every=0",
                "training.sft.final_chatcore=false",
                "training.sample_max_new_tokens=3",
                "data.buffer_size=8",
                f"data.sft.train_tasks={sft_specs!r}",
                f"data.sft.val_tasks={sft_specs!r}",
            ],
        )

    ds_empty: dict[str, HubDataset] = {}
    sft_full = LLMSFTTrainer(_make_seamless_sft_cfg(tmp_path / "sft_seam_full", 4), dataset_overrides=ds_empty)
    sft_full.train()

    sft_half = LLMSFTTrainer(_make_seamless_sft_cfg(tmp_path / "sft_seam_half", 2), dataset_overrides=ds_empty)
    sft_half.train()

    sft_resumed = LLMSFTTrainer(
        _make_seamless_sft_cfg(tmp_path / "sft_seam_resumed", 4),
        resume_from=tmp_path / "sft_seam_half" / "latest.pt",
        dataset_overrides=ds_empty,
    )
    sft_resumed.train()

    _assert_zero_ulp_trainer_parity(sft_full._engine, sft_resumed._engine)
    assert sft_full._engine._carnot_state_c == pytest.approx(
        sft_resumed._engine._carnot_state_c, abs=0.0
    )
    assert sft_full.supervised_tokens_seen == sft_resumed.supervised_tokens_seen

    # 3. WSD SFT `0 -> 4` vs CLI `polyglot-llm sft --resume` `2 -> 4` (`0`-ULP parity!)
    wsd_arch_dir = tmp_path / "wsd_archive"

    def _make_wsd_sft_cfg(out_dir: Path, max_steps: int) -> Any:
        return load_llm_sft_config(
            REPO_ROOT / "configs" / "sft_chat_quick.yaml",
            overrides=[
                f"training.sft.base_checkpoint={base_ckpt}",
                f"training.output_dir={out_dir}",
                f"training.archive_dir={wsd_arch_dir}",
                "training.device=cpu",
                "training.precision=fp32",
                "training.compile=false",
                "training.loss_chunk_tokens=16",
                f"training.max_steps={max_steps}",
                "training.device_batch_size=2",
                "training.grad_accum_steps=1",
                "training.log_every=1",
                "training.eval_every=2",
                "training.save_every=2",
                "training.sft.val_batches=1",
                "training.sft.chatcore_every=0",
                "training.sft.final_chatcore=false",
                "training.sample_max_new_tokens=2",
                "data.buffer_size=8",
                f"data.sft.train_tasks={sft_specs!r}",
                f"data.sft.val_tasks={sft_specs!r}",
            ],
        )

    wsd_full = LLMSFTTrainer(_make_wsd_sft_cfg(tmp_path / "wsd_full", 4))
    wsd_full.train()
    wsd_step2_ckpt = wsd_arch_dir / "wsd_full" / "step_000002.pt"
    assert wsd_step2_ckpt.is_file()

    runner = CliRunner()
    cli_res = runner.invoke(
        app,
        [
            "sft",
            "--config",
            str(REPO_ROOT / "configs" / "sft_chat_quick.yaml"),
            "--resume",
            str(wsd_step2_ckpt),
            "--output-dir",
            str(tmp_path / "wsd_cli_resumed"),
            "--device",
            "cpu",
            "--no-compile",
            "--max-steps",
            "4",
            "--set",
            "training.archive_dir=null",
            "--set",
            "training.precision=fp32",
            "--set",
            "training.loss_chunk_tokens=16",
            "--set",
            "training.device_batch_size=2",
            "--set",
            "training.grad_accum_steps=1",
            "--set",
            "training.log_every=1",
            "--set",
            "training.eval_every=2",
            "--set",
            "training.save_every=2",
            "--set",
            "training.sft.val_batches=1",
            "--set",
            "training.sft.chatcore_every=0",
            "--set",
            "training.sft.final_chatcore=false",
            "--set",
            "training.sample_max_new_tokens=2",
            "--set",
            "data.buffer_size=8",
            "--set",
            f"data.sft.train_tasks={sft_specs!r}",
            "--set",
            f"data.sft.val_tasks={sft_specs!r}",
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    ckpt_full = torch.load(tmp_path / "wsd_full" / "latest.pt", map_location="cpu", weights_only=False)
    ckpt_cli = torch.load(tmp_path / "wsd_cli_resumed" / "latest.pt", map_location="cpu", weights_only=False)
    for k, v_full in ckpt_full["model_state_dict"].items():
        assert torch.equal(v_full, ckpt_cli["model_state_dict"][k]), f"CLI SFT resume drift on {k}"


def test_sft_trainer_line_count_shrink_and_unified_engine_audit() -> None:
    sft_trainer_path = REPO_ROOT / "src/polyglot/llm/sft_trainer.py"
    lines = sft_trainer_path.read_text(encoding="utf-8").splitlines()
    # Shrank by >80% from 2,356 lines to < 450 lines with zero duplicated training loop!
    assert len(lines) < 450, f"Expected sft_trainer.py < 450 lines, got {len(lines)}"
    src_text = "\n".join(lines)
    for forbidden_dup in (
        "def _step_carnot_controller",
        "def _make_fused_post_step_graph_fn",
        "def _refresh_homeostatic_norms",
        "def _apply_seamless_post_step_hooks",
    ):
        assert forbidden_dup not in src_text, (
            f"Duplicated loop physics {forbidden_dup!r} still present in sft_trainer.py"
        )

    # Confirm CLI `train` and `sft` share consistent flags (`--config`, `--output-dir`, `--resume`, `--device`, `--max-steps`, `--set`)
    runner = CliRunner()
    train_help = runner.invoke(app, ["train", "--help"])
    sft_help = runner.invoke(app, ["sft", "--help"])
    assert train_help.exit_code == 0 and sft_help.exit_code == 0
    for shared_flag in ("--config", "--output-dir", "--resume", "--device", "--max-steps", "--set"):
        assert shared_flag in train_help.output, f"Missing {shared_flag} in `polyglot-llm train`"
        assert shared_flag in sft_help.output, f"Missing {shared_flag} in `polyglot-llm sft`"
