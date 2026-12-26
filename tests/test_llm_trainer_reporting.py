"""End-to-end CPU unit tests for `LLMTrainer`, `polyglot.llm.reporting`, and `polyglot-llm` CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from polyglot.config import OptimConfig
from polyglot.llm.checkpoint import load_llm_checkpoint
from polyglot.llm.cli import app as llm_cli_app
from polyglot.llm.config import (
    LLMDataConfig,
    LLMModelConfig,
    LLMTrainingConfig,
    PolyglotLLMConfig,
)
from polyglot.llm.reporting import (
    GPT2_124M_CORE_REF,
    GPT2_LARGE_CORE_REF,
    GPT2_MEDIUM_CORE_REF,
    GPT2_XL_CORE_REF,
    build_llm_comparison_bundle,
    generate_llm_reports,
    load_gpt2_core_references,
)
from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.llm.trainer import LLMTrainer


def _write_synthetic_parquet_shards(data_dir: Path) -> tuple[list[Path], Path]:
    """Create 2 tiny synthetic ClimbMix-format parquet shards (`text` column, 2 row groups each)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    docs = [
        "The capital of France is Paris, and the chemical symbol of gold is Au. "
        "Water boils at 100 degrees Celsius at standard atmospheric pressure.",
        "If yesterday was Friday, then tomorrow will be Sunday. "
        "The opposite of hot is cold, and the sequence of prime numbers begins 2, 3, 5, 7, 11, 13, 17.",
        "In molecular biology, DNA stands for deoxyribonucleic acid. "
        "In computer science, binary search runs in O(log n) time on a sorted array.",
        "def sum_even(nums):\n    return sum(x for x in nums if x % 2 == 0)\n",
    ] * 8

    shard_paths: list[Path] = []
    for name in ("shard_00000.parquet", "shard_06542.parquet"):
        p = data_dir / name
        tbl = pa.table({"text": docs})
        pq.write_table(tbl, p, row_group_size=8)
        shard_paths.append(p)
    return [shard_paths[0]], shard_paths[1]


def test_llm_trainer_end_to_end_physics_and_resume(tmp_path: Path) -> None:
    """Test CPU `LLMTrainer` with looped depth, auto sphere-cap, EMA Belay, Carnot & step 3->6 resume."""
    shard_dir = tmp_path / "shards"
    train_shards, val_shard = _write_synthetic_parquet_shards(shard_dir)
    tokenizer = LLMTokenizer.from_tiktoken("gpt2")

    run_dir = tmp_path / "checkpoints_llm" / "tiny_carnot_run"
    archive_dir = tmp_path / "archive_llm"

    tiny_canaries = [
        {
            "id": "fact_paris",
            "category": "Factual",
            "prompt": "The capital of France is",
            "expected": ["Paris"],
        },
        {
            "id": "lexical_hot",
            "category": "Lexical",
            "prompt": "The opposite of hot is",
            "expected": ["cold"],
        },
    ]

    def _make_cfg(max_steps: int) -> PolyglotLLMConfig:
        return PolyglotLLMConfig(
            model=LLMModelConfig(
                vocab_size=tokenizer.vocab_size,
                d_model=64,
                n_heads=4,
                n_layers=4,
                n_loops=2,
                d_ff=128,
                ffn_type="relu_sq",
                max_seq_len=64,
                dropout=0.0,
                tie_embeddings=True,
            ),
            data=LLMDataConfig(
                data_dir=str(shard_dir),
                extra_data_dirs=[],
                tokenizer_dir=str(tmp_path / "nonexistent_tok_dir"),
                eval_bundle_dir=str(tmp_path / "nonexistent_core_bundle"),
                seq_len=32,
                buffer_size=16,
                tokenizer_threads=1,
                tokenizer_batch_size=8,
            ),
            optim=OptimConfig(
                muon_lr=0.01,
                adamw_lr=0.001,
                warmup_steps=1,
                scheduler="wsd_linear",
                decay_ratio=0.5,
                min_lr_ratio=0.0,
                muon_ortho="polar_express",
                muon_ns_steps=5,
                muon_normuon=True,
            ),
            training=LLMTrainingConfig(
                output_dir=str(run_dir),
                archive_dir=str(archive_dir),
                seed=123,
                device="cpu",
                precision="fp32",
                compile=False,
                max_steps=max_steps,
                device_batch_size=2,
                grad_accum_steps=1,
                log_every=1,
                eval_every=3,
                save_every=3,
                eval_tokens=128,
                core_every=0,
                sample_every=3,
                sample_max_new_tokens=6,
                canary_prompts=tiny_canaries,
                ema_shadow_decay=0.95,
                ema_elastic_pull=0.05,
                homeostatic_muon_norm=-1.125,
                homeostatic_adamw_norm=-1.10,
                homeostatic_wd_gain=0.25,
                carnot_control=True,
                carnot_monitor_sequences=4,
            ),
        )

    # Phase 1: Train steps 0 -> 3
    cfg_step3 = _make_cfg(max_steps=3)
    trainer1 = LLMTrainer(
        cfg_step3,
        tokenizer=tokenizer,
        train_shards=train_shards,
        val_shard=val_shard,
    )

    # Verify dimensionless auto sphere-cap resolved negative multipliers to positive ||W_0||_F targets
    assert trainer1.init_muon_frob > 0.0
    assert trainer1.homeo_muon_cap == pytest.approx(
        1.125 * trainer1.init_muon_frob, rel=1e-4
    )
    assert cfg_step3.training.homeostatic_muon_norm == pytest.approx(
        trainer1.homeo_muon_cap
    )
    saved_cfg_step3 = PolyglotLLMConfig.from_yaml(run_dir / "config.yaml")
    assert saved_cfg_step3.training.homeostatic_muon_norm == pytest.approx(
        trainer1.homeo_muon_cap
    )
    assert saved_cfg_step3.training.homeostatic_adamw_norm > 0.0

    eval_metrics_3 = trainer1.train()
    assert "val_bpb" in eval_metrics_3
    assert "val_loss" in eval_metrics_3
    assert "carnot_thermal_gap" in eval_metrics_3
    assert "carnot_c" in eval_metrics_3
    assert len(eval_metrics_3["loop_gains"]) == 2  # K=2 untied loop gain profile
    assert len(eval_metrics_3["samples"]) == 2

    assert (run_dir / "latest.pt").is_file()
    assert (run_dir / "best.pt").is_file()
    assert (run_dir / "metrics.jsonl").is_file()

    # Verify accidental overwrite protection triggers without --resume / --overwrite
    with pytest.raises(FileExistsError):
        LLMTrainer(
            _make_cfg(max_steps=6),
            tokenizer=tokenizer,
            train_shards=train_shards,
            val_shard=val_shard,
        )

    # Phase 2: Clean `--resume` from step 3 -> step 6
    cfg_step6 = _make_cfg(max_steps=6)
    trainer2 = LLMTrainer(
        cfg_step6,
        resume_from=run_dir / "latest.pt",
        tokenizer=tokenizer,
        train_shards=train_shards,
        val_shard=val_shard,
    )
    assert trainer2.start_step == 3
    assert trainer2.tokens_seen == 3 * cfg_step6.tokens_per_step
    # Resolved step-0 homeostatic cap must be preserved across resume
    assert trainer2.homeo_muon_cap == pytest.approx(trainer1.homeo_muon_cap)

    eval_metrics_6 = trainer2.train()
    assert eval_metrics_6["step"] == 6
    assert eval_metrics_6["tokens_seen"] == 6 * cfg_step6.tokens_per_step

    # Verify checkpoint metadata at step 6 and background retirement of step_000003.pt
    _, _, meta6 = load_llm_checkpoint(
        run_dir / "latest.pt", device="cpu", include_optimizer=False
    )
    assert meta6["step"] == 6
    assert meta6["tokens_seen"] == 6 * cfg_step6.tokens_per_step
    assert (archive_dir / "tiny_carnot_run" / "step_000003.pt").is_file()

    # Verify metrics.jsonl contains train rows for steps 1..6 and eval rows for steps 3 and 6
    rows = [
        json.loads(ln)
        for ln in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    train_steps = [r["step"] for r in rows if r["type"] == "train"]
    eval_steps = [r["step"] for r in rows if r["type"] == "eval"]
    assert train_steps == [1, 2, 3, 4, 5, 6]
    assert eval_steps == [3, 6]

    # Phase 3: Branch/continuation into a NEW output_dir (`step 6 -> 9`) must automatically run
    # a baseline evaluation at `step = 6` under the continuation config before step 7 mutates weights!
    branch_dir = tmp_path / "checkpoints_llm" / "tiny_carnot_branch_6_to_9"
    cfg_branch = _make_cfg(max_steps=9)
    cfg_branch.training.output_dir = str(branch_dir)
    trainer_branch = LLMTrainer(
        cfg_branch,
        resume_from=run_dir / "latest.pt",
        tokenizer=tokenizer,
        train_shards=train_shards,
        val_shard=val_shard,
    )
    trainer_branch.train()
    branch_rows = [
        json.loads(ln)
        for ln in (branch_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    branch_evals = [r for r in branch_rows if r["type"] == "eval"]
    assert [r["step"] for r in branch_evals] == [6, 9]
    assert branch_evals[0].get("baseline_eval") is True
    assert "val_bpb" in branch_evals[0] and "samples" in branch_evals[0]
    # Baseline eval at step 6 must occur before train step 7 is logged
    first_eval_idx = next(i for i, r in enumerate(branch_rows) if r["type"] == "eval")
    first_train_idx = next(i for i, r in enumerate(branch_rows) if r["type"] == "train")
    assert first_eval_idx < first_train_idx


def test_generate_llm_reports_html_and_markdown(tmp_path: Path) -> None:
    """Verify standalone HTML/SVG dashboard and Markdown report over 2 synthetic LLM runs."""
    runs_root = tmp_path / "checkpoints_llm"
    run_a = runs_root / "baseline_swiglu"
    run_b = runs_root / "looped_carnot_relusq"
    run_a.mkdir(parents=True)
    run_b.mkdir(parents=True)

    cfg_a = PolyglotLLMConfig(
        model=LLMModelConfig(
            d_model=128,
            n_heads=4,
            n_layers=4,
            n_loops=1,
            d_ff=384,
            ffn_type="swiglu",
            dropout=0.0,
            tie_embeddings=True,
        ),
        optim=OptimConfig(scheduler="constant", min_lr_ratio=1.0),
        training=LLMTrainingConfig(output_dir=str(run_a), max_steps=1000),
    )
    cfg_a.save_yaml(run_a / "config.yaml")

    cfg_b = PolyglotLLMConfig(
        model=LLMModelConfig(
            d_model=128,
            n_heads=4,
            n_kv_heads=2,
            n_layers=4,
            n_loops=2,
            d_ff=512,
            ffn_type="relu_sq",
            dropout=0.0,
            tie_embeddings=False,
        ),
        optim=OptimConfig(scheduler="wsd_linear", decay_ratio=0.4, min_lr_ratio=0.0),
        training=LLMTrainingConfig(
            output_dir=str(run_b),
            max_steps=1000,
            ema_shadow_decay=0.995,
            ema_elastic_pull=0.04,
            homeostatic_muon_norm=42.5,
            homeostatic_adamw_norm=31.0,
            carnot_control=True,
            carnot_monitor_sequences=64,
        ),
    )
    cfg_b.save_yaml(run_b / "config.yaml")

    for rdir, bpb0, core_val, comp_paris in (
        (run_a, 1.120, 0.2410, "Lyon."),
        (run_b, 0.985, 0.2890, "Paris, the historic capital."),
    ):
        lines = [
            json.dumps(
                {
                    "type": "train",
                    "step": 500,
                    "tokens_seen": 16_384_000,
                    "flops_so_far": 1.2e15,
                    "loss": 3.25,
                    "lr_muon": 0.015,
                    "muon_frob": 40.2,
                    "carnot_c": 1.45,
                    "tok_per_sec": 310_000.0,
                    "mfu_pct": 44.5,
                }
            ),
            json.dumps(
                {
                    "type": "eval",
                    "step": 500,
                    "tokens_seen": 16_384_000,
                    "flops_so_far": 1.2e15,
                    "val_bpb": bpb0 + 0.06,
                    "val_loss": 3.20,
                    "val_ppl": 24.53,
                    "canary_mastery_pct": 50.0,
                    "samples": [
                        {
                            "id": "fact_paris",
                            "category": "Factual",
                            "prompt": "The capital of France is",
                            "completion": comp_paris,
                            "expected": ["Paris"],
                        }
                    ],
                }
            ),
            # Duplicate step 1000 train/eval entry to verify deduplication
            json.dumps(
                {
                    "type": "eval",
                    "step": 1000,
                    "tokens_seen": 32_768_000,
                    "flops_so_far": 2.4e15,
                    "val_bpb": bpb0 + 0.02,
                    "val_loss": 3.05,
                    "val_ppl": 21.1,
                }
            ),
            json.dumps(
                {
                    "type": "eval",
                    "step": 1000,
                    "tokens_seen": 32_768_000,
                    "flops_so_far": 2.4e15,
                    "val_bpb": bpb0,
                    "val_loss": 2.88 if rdir == run_b else 3.01,
                    "val_ppl": 17.81,
                    "carnot_thermal_gap": 0.012,
                    "carnot_c": 1.12,
                    "core_metric": core_val,
                    "core_centered": {
                        "hellaswag_zeroshot": core_val + 0.04,
                        "arc_easy": core_val - 0.04,
                    },
                    "canary_mastery_pct": 100.0 if rdir == run_b else 0.0,
                    "samples": [
                        {
                            "id": "fact_paris",
                            "category": "Factual",
                            "prompt": "The capital of France is",
                            "completion": comp_paris,
                            "expected": ["Paris"],
                        }
                    ],
                }
            ),
        ]
        (rdir / "metrics.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    html_out = tmp_path / "reports" / "llm_comparison.html"
    md_out = tmp_path / "reports" / "llm_comparison.md"
    bundle = generate_llm_reports(
        [run_a, run_b],
        html_path=html_out,
        markdown_path=md_out,
    )

    assert len(bundle.runs) == 2
    assert bundle.runs[1].best_val_bpb == pytest.approx(0.985)
    assert bundle.runs[1].best_core_metric == pytest.approx(0.2890)
    assert bundle.core_tasks == ["arc_easy", "hellaswag_zeroshot"]

    # Check feature badges on run_b
    b_labels = {t["label"] for t in bundle.runs[1].feature_tags}
    assert "Looped K=2" in b_labels
    assert "ReLU²" in b_labels
    assert "No-Dropout" in b_labels
    assert "Untied Head" in b_labels
    assert "GQA 4:2" in b_labels
    assert "Carnot v4.3" in b_labels
    assert "Homeo W<=42.5 E<=31" in b_labels
    assert "EMA Belay" in b_labels
    assert "Solidified" in b_labels

    assert GPT2_124M_CORE_REF == pytest.approx(0.1139)
    assert GPT2_MEDIUM_CORE_REF == pytest.approx(0.1849)
    assert GPT2_LARGE_CORE_REF == pytest.approx(0.2146)
    assert GPT2_XL_CORE_REF == pytest.approx(0.2565)

    html_txt = html_out.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_txt
    assert "chart-bpb" in html_txt
    assert "chart-nll" in html_txt
    assert "chart-cap" in html_txt
    assert "chart-telem" in html_txt
    # Top module navigation tabs parity
    for mod in ("overview", "core", "head2head", "timeline", "snapshot", "all"):
        assert f'data-mod="{mod}"' in html_txt
    # localStorage persistence & reset view hooks
    assert "polyglot_llm_report_state_v1" in html_txt
    assert "loadPersistedState" in html_txt
    assert "savePersistedState" in html_txt
    assert "reset-view-btn" in html_txt
    # Interactive SVG chart zoom, wheel-zoom, Y-caps, X-windows, CLS=0 hover lock & gold ★ color
    assert "wheel-zoom-btn" in html_txt
    assert "reset-zoom-btn" in html_txt
    assert "zoom-box" in html_txt
    assert "syncHoverBarHeight" in html_txt
    assert "buildWorstCaseHoverHtml" in html_txt
    assert "HOVER_BAR_MAX_PX" in html_txt
    assert 'data-ycap="endgame"' in html_txt
    assert 'data-xwin="cont20k"' in html_txt
    assert "--run-star: #facc15" in html_txt
    assert "--run-star: #ca8a04" in html_txt
    # No-scroll stacked canary cards, transitions timeline & sticky/transposed CORE matrix
    assert "Stacked Cards (No Scroll)" in html_txt
    assert "Transitions only (compact)" in html_txt
    assert "Transposed (Runs as Rows)" in html_txt
    assert "run-comp-grid" in html_txt
    assert "sticky-col" in html_txt
    # Accurate 4-tier OpenAI GPT-2 CORE reference benchmarks
    assert str(GPT2_124M_CORE_REF) in html_txt
    assert str(GPT2_MEDIUM_CORE_REF) in html_txt
    assert str(GPT2_LARGE_CORE_REF) in html_txt
    assert str(GPT2_XL_CORE_REF) in html_txt
    assert "GPT-2 124M" in html_txt
    assert "GPT-2 XL 1.5B" in html_txt
    assert "hellaswag_zeroshot" in html_txt
    assert "looped_carnot_relusq" in html_txt
    assert "Looped K=2" in html_txt

    md_txt = md_out.read_text(encoding="utf-8")
    assert "# Polyglot-LLM" in md_txt
    assert "baseline_swiglu" in md_txt
    assert "looped_carnot_relusq" in md_txt
    assert "hellaswag_zeroshot" in md_txt
    assert f"{GPT2_124M_CORE_REF:.4f}" in md_txt
    assert f"{GPT2_MEDIUM_CORE_REF:.4f}" in md_txt
    assert f"{GPT2_LARGE_CORE_REF:.4f}" in md_txt
    assert f"{GPT2_XL_CORE_REF:.4f}" in md_txt
    assert "Paris, the historic capital." in md_txt

    # Verify automatic root discovery works cleanly too
    auto_bundle = build_llm_comparison_bundle(root=runs_root)
    assert [r.name for r in auto_bundle.runs] == [
        "baseline_swiglu",
        "looped_carnot_relusq",
    ]


def test_polyglot_llm_cli_report_sample_and_evaluate(tmp_path: Path) -> None:
    """Smoke-test `polyglot-llm report`, `polyglot-llm sample`, and `polyglot-llm evaluate` on CPU."""
    shard_dir = tmp_path / "shards"
    train_shards, val_shard = _write_synthetic_parquet_shards(shard_dir)
    tokenizer = LLMTokenizer.from_tiktoken("gpt2")
    run_dir = tmp_path / "checkpoints_llm" / "cli_smoke_run"

    cfg = PolyglotLLMConfig(
        model=LLMModelConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=64,
            n_heads=4,
            n_layers=3,
            n_loops=1,
            d_ff=128,
            max_seq_len=64,
        ),
        data=LLMDataConfig(
            data_dir=str(shard_dir),
            extra_data_dirs=[],
            tokenizer_dir=str(tmp_path / "no_tok_dir"),
            eval_bundle_dir=str(tmp_path / "no_core_dir"),
            seq_len=32,
            buffer_size=8,
            tokenizer_threads=1,
            tokenizer_batch_size=4,
        ),
        training=LLMTrainingConfig(
            output_dir=str(run_dir),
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
            sample_every=2,
            sample_max_new_tokens=4,
            canary_prompts=[
                {
                    "id": "fact_paris",
                    "category": "Factual",
                    "prompt": "The capital of France is",
                    "expected": ["Paris"],
                }
            ],
        ),
    )
    LLMTrainer(
        cfg,
        tokenizer=tokenizer,
        train_shards=train_shards,
        val_shard=val_shard,
    ).train()

    runner = CliRunner()

    # 1. `polyglot-llm report`
    html_out = tmp_path / "out_reports" / "llm.html"
    md_out = tmp_path / "out_reports" / "llm.md"
    res_rep = runner.invoke(
        llm_cli_app,
        [
            "report",
            "--root",
            str(tmp_path / "checkpoints_llm"),
            "--html",
            str(html_out),
            "--markdown",
            str(md_out),
        ],
    )
    assert res_rep.exit_code == 0, res_rep.output
    assert "cli_smoke_run" in res_rep.output
    assert html_out.is_file()
    assert md_out.is_file()

    # 2. `polyglot-llm sample`
    res_samp = runner.invoke(
        llm_cli_app,
        [
            "sample",
            "--checkpoint",
            str(run_dir / "best.pt"),
            "--prompt",
            "The capital of France is",
            "--max-new-tokens",
            "5",
            "--temperature",
            "0.0",
            "--device",
            "cpu",
        ],
    )
    assert res_samp.exit_code == 0, res_samp.output
    assert "The capital of France is" in res_samp.output

    # 3. `polyglot-llm evaluate` (including `--compare` head-to-head table & `--fit-temperature`)
    res_eval = runner.invoke(
        llm_cli_app,
        [
            "evaluate",
            "--checkpoint",
            str(run_dir / "best.pt"),
            "--compare",
            str(run_dir / "latest.pt"),
            "--eval",
            "bpb,sample",
            "--split-tokens",
            "64",
            "--fit-temperature",
            "--device",
            "cpu",
        ],
    )
    assert res_eval.exit_code == 0, res_eval.output
    assert "cli_smoke_run/best.pt" in res_eval.output
    assert "cli_smoke_run/latest.pt" in res_eval.output


def test_polyglot_llm_cli_train_with_saved_tokenizer_dir(tmp_path: Path) -> None:
    """Exercise `polyglot-llm train --config ... --set ...` with an on-disk `tokenizer.pkl`."""
    shard_dir = tmp_path / "shards"
    _write_synthetic_parquet_shards(shard_dir)
    tok_dir = tmp_path / "tok_dir"
    tok = LLMTokenizer.from_tiktoken("gpt2")
    tok.save(tok_dir)

    run_dir = tmp_path / "checkpoints_llm" / "cli_train_run"
    cfg_path = tmp_path / "tiny_llm.yaml"
    PolyglotLLMConfig(
        model=LLMModelConfig(
            vocab_size=32_768,  # Deliberate mismatch to verify auto-sync to tok.vocab_size
            d_model=64,
            n_heads=4,
            n_layers=3,
            n_loops=1,
            d_ff=128,
            max_seq_len=64,
        ),
        data=LLMDataConfig(
            data_dir=str(shard_dir),
            extra_data_dirs=[],
            tokenizer_dir=str(tok_dir),
            eval_bundle_dir=str(tmp_path / "no_core"),
            seq_len=32,
            buffer_size=8,
            tokenizer_threads=1,
            tokenizer_batch_size=4,
        ),
        training=LLMTrainingConfig(
            output_dir=str(run_dir),
            archive_dir=None,
            device="cpu",
            precision="fp32",
            compile=False,
            max_steps=4,
            device_batch_size=2,
            log_every=1,
            eval_every=2,
            save_every=2,
            eval_tokens=64,
            core_every=0,
            sample_every=0,
        ),
    ).save_yaml(cfg_path)

    runner = CliRunner()
    res = runner.invoke(
        llm_cli_app,
        [
            "train",
            "--config",
            str(cfg_path),
            "--device",
            "cpu",
            "--no-compile",
            "--set",
            "training.max_steps=2",
        ],
    )
    assert res.exit_code == 0, res.output
    assert (run_dir / "best.pt").is_file()
    saved_cfg = PolyglotLLMConfig.from_yaml(run_dir / "config.yaml")
    assert saved_cfg.model.vocab_size == tok.vocab_size


def test_homeostatic_dead_zone_and_carnot_handoff_continuity(tmp_path: Path) -> None:
    """Verify Law-12 dead-zone stiffness (`0` inside cap, `> 0` outside) and C0 Carnot knee."""
    shard_dir = tmp_path / "shards"
    train_shards, val_shard = _write_synthetic_parquet_shards(shard_dir)
    tokenizer = LLMTokenizer.from_tiktoken("gpt2")

    cfg = PolyglotLLMConfig(
        model=LLMModelConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=64,
            n_heads=4,
            n_layers=3,
            d_ff=128,
            max_seq_len=64,
        ),
        data=LLMDataConfig(
            data_dir=str(shard_dir),
            extra_data_dirs=[],
            seq_len=32,
            buffer_size=8,
            tokenizer_threads=1,
            tokenizer_batch_size=4,
        ),
        training=LLMTrainingConfig(
            output_dir=str(tmp_path / "homeo_check"),
            archive_dir=None,
            device="cpu",
            precision="fp32",
            compile=False,
            max_steps=1,
            device_batch_size=2,
            eval_tokens=64,
            ema_shadow_decay=0.95,
            homeostatic_muon_norm=-1.20,
            homeostatic_wd_gain=0.50,
            carnot_control=True,
            carnot_muon_knee_mult=0.50,
            carnot_monitor_sequences=2,
        ),
    )
    trainer = LLMTrainer(
        cfg,
        tokenizer=tokenizer,
        train_shards=train_shards,
        val_shard=val_shard,
    )
    # At init, ||W_0||_F < 1.20 * ||W_0||_F => strictly zero origin decay inside dead zone
    assert trainer._homeo_muon_wd_eff == 0.0

    # Shrink cap below ||W_0||_F => elastic restoring wall activates smoothly
    trainer.homeo_muon_cap = trainer.init_muon_frob * 0.80
    trainer._refresh_homeostatic_norms()
    assert trainer._homeo_muon_wd_eff == pytest.approx(0.50 * (1.0 / 0.80 - 1.0), rel=1e-4)

    # C0 continuity at Carnot phase hand-off c = 1.0
    m_hi, a_hi = trainer._carnot_multipliers(1.0)
    m_lo, a_lo = trainer._carnot_multipliers(0.999999)
    assert m_hi == pytest.approx(0.50)
    assert a_hi == pytest.approx(1.0)
    assert m_lo == pytest.approx(m_hi, abs=1e-5)
    assert a_lo == pytest.approx(a_hi, abs=1e-5)


def test_llm_reporting_smart_presets_gpt2_refs_and_js_syntax(tmp_path: Path) -> None:
    """Verify 10+ run smart presets, standalone/CSV GPT-2 reference loader, and valid inline JS."""
    import re
    import shutil
    import subprocess

    # 1. Verify standalone fallback when eval_bundle directory does not exist
    refs_fallback = load_gpt2_core_references(
        [tmp_path / "missing_eval_bundle"], include_default_dir=False
    )
    assert [r["id"] for r in refs_fallback] == [
        "gpt2_124m",
        "gpt2_355m",
        "gpt2_774m",
        "gpt2_1500m",
    ]
    assert refs_fallback[0]["coreMetric"] == pytest.approx(0.1139)
    assert refs_fallback[1]["coreMetric"] == pytest.approx(0.1849)
    assert refs_fallback[2]["coreMetric"] == pytest.approx(0.2146)
    assert refs_fallback[3]["coreMetric"] == pytest.approx(0.2565)
    assert len(refs_fallback[0]["tasks"]) == 22
    assert refs_fallback[0]["tasks"]["arc_easy"] == pytest.approx(0.216611, abs=1e-5)

    # 2. Verify CSV override when custom openai-community-gpt2.csv exists
    custom_bundle_dir = tmp_path / "custom_eval_bundle"
    custom_bundle_dir.mkdir(parents=True)
    (custom_bundle_dir / "openai-community-gpt2.csv").write_text(
        "Task, Accuracy, Centered\n"
        "arc_easy, 0.412500, 0.217000\n"
        "CORE, , 0.114200\n",
        encoding="utf-8",
    )
    refs_csv = load_gpt2_core_references([custom_bundle_dir])
    assert refs_csv[0]["coreMetric"] == pytest.approx(0.1142)
    assert refs_csv[0]["tasks"]["arc_easy"] == pytest.approx(0.2170)

    # 3. Create 12 synthetic runs across d16, d12, and d8 to verify smart first-visit selection
    runs_root = tmp_path / "many_runs"
    specs = [
        ("llm_235m_d16_unified_carnot_60k", 1024, 16, True, "constant", 40000, 60000, 0.858),
        ("llm_235m_d16_unified_solidified_26k", 1024, 16, False, "wsd_linear", 26000, 26000, 0.876),
        ("llm_235m_d16_wsd_baseline_24k", 1024, 16, False, "wsd_power", 24000, 24000, 0.921),
        ("llm_110m_d12_unified_carnot_60k", 768, 12, True, "constant", 42000, 60000, 0.892),
        ("llm_110m_d12_unified_solidified_26k", 768, 12, False, "wsd_linear", 26000, 26000, 0.908),
        ("llm_110m_d12_wsd_baseline_24k", 768, 12, False, "wsd_power", 24000, 24000, 0.937),
        ("llm_47m_unified_k3_solidified_7k", 512, 8, False, "wsd_linear", 7000, 7000, 1.024),
        ("llm_47m_unified_k2_solidified_7k", 512, 8, False, "wsd_linear", 7000, 7000, 1.028),
        ("llm_47m_wsd_baseline_6k", 512, 8, False, "wsd_power", 6000, 6000, 1.074),
        ("llm_47m_ablation_a_6k", 512, 8, True, "constant", 6000, 6000, 1.089),
        ("llm_47m_ablation_b_6k", 512, 8, True, "constant", 6000, 6000, 1.097),
        ("llm_47m_ablation_c_6k", 512, 8, True, "constant", 6000, 6000, 1.105),
    ]
    for name, dm, nl, carnot, sched, step, max_s, bpb in specs:
        rdir = runs_root / name
        rdir.mkdir(parents=True)
        PolyglotLLMConfig(
            model=LLMModelConfig(d_model=dm, n_heads=8, n_layers=nl, n_loops=2, d_ff=dm * 3),
            optim=OptimConfig(scheduler=sched),
            training=LLMTrainingConfig(
                output_dir=str(rdir),
                max_steps=max_s,
                carnot_control=carnot,
                ema_shadow_decay=0.99 if carnot else 0.0,
            ),
        ).save_yaml(rdir / "config.yaml")
        (rdir / "metrics.jsonl").write_text(
            json.dumps(
                {
                    "type": "eval",
                    "step": step,
                    "val_bpb": bpb,
                    "val_loss": bpb * 3.1,
                    "core_metric": 0.145 if dm == 1024 else 0.08,
                }
            )
            + "\n",
            encoding="utf-8",
        )

    html_out = tmp_path / "many.html"
    bundle = generate_llm_reports(root=runs_root, html_path=html_out, markdown_path=None)
    assert len(bundle.runs) == 12
    vis_names = {r.name for r in bundle.runs if r.default_visible}
    assert 6 <= len(vis_names) <= 10
    assert "llm_235m_d16_unified_carnot_60k" in vis_names
    assert "llm_235m_d16_wsd_baseline_24k" in vis_names
    assert "llm_110m_d12_unified_carnot_60k" in vis_names
    assert "llm_110m_d12_wsd_baseline_24k" in vis_names
    assert "llm_47m_unified_k3_solidified_7k" in vis_names
    assert "llm_47m_wsd_baseline_6k" in vis_names
    assert "llm_47m_ablation_c_6k" not in vis_names

    # 4. Validate embedded <script> JS syntax & CLS=0 hover-bar height lock via `node`
    html_text = html_out.read_text(encoding="utf-8")
    m = re.search(r"<script>([\s\S]*?)</script>", html_text)
    assert m is not None
    js_path = tmp_path / "dashboard_check.js"
    js_path.write_text(m.group(1), encoding="utf-8")
    if shutil.which("node"):
        proc = subprocess.run(
            ["node", "--check", str(js_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

        # Simulate variable-line-wrap offsetHeight in Node and assert 0px height shift across x=6k..42k
        harness_path = tmp_path / "hover_cls_check.js"
        harness_path.write_text(
            """
const assert = require("assert");
global.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
const els = {};
function makeEl(id = "") {
  return {
    id, _html: "", textContent: "", value: "", max: "0", disabled: false, scrollTop: 0,
    style: {}, dataset: {},
    get innerHTML() { return this._html; },
    set innerHTML(v) { this._html = String(v); },
    get offsetHeight() {
      // Realistic line-wrap height proportional to rendered text length (capped only if locked)
      const lines = Math.max(1, Math.ceil(this._html.replace(/<[^>]+>/g, "").length / 110));
      return 16 + lines * 20;
    },
    get scrollHeight() { return this.offsetHeight; },
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    addEventListener() {}, setAttribute() {},
    querySelector: () => makeEl(), querySelectorAll: () => [],
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 640, height: 258 })
  };
}
global.document = {
  documentElement: makeEl("html"), body: makeEl("body"), activeElement: null,
  getElementById(id) { if (!els[id]) els[id] = makeEl(id); return els[id]; },
  querySelectorAll: () => []
};
global.window = { addEventListener() {}, removeEventListener() {}, scrollTo() {} };
"""
            + m.group(1)
            + """
const bar = document.getElementById("hover-bar");
const initLocked = bar.style.height;
assert(initLocked.endsWith("px") && parseInt(initLocked, 10) >= 36);
// Sweep across dense early steps (6k: many runs) -> mid (24k) -> sparse tip (42k: 1 run)
for (const x of [6000, 24000, 26000, 40000, 42000]) {
  updateHoverBar(x, 1500);
  assert.strictEqual(bar.style.height, initLocked, `Height shifted at x=${x}`);
}
""",
            encoding="utf-8",
        )
        proc_run = subprocess.run(
            ["node", str(harness_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_run.returncode == 0, proc_run.stderr



def test_retroactive_canary_rescoring_overrides_stale_passed_flags(tmp_path: Path) -> None:
    """Verify `build_llm_comparison_bundle` retroactively re-scores stale `passed: True` entries."""
    run_dir = tmp_path / "checkpoints_llm" / "stale_canary_run"
    run_dir.mkdir(parents=True)
    PolyglotLLMConfig(
        model=LLMModelConfig(d_model=64, n_heads=4, n_layers=3, d_ff=128),
        training=LLMTrainingConfig(output_dir=str(run_dir), max_steps=1000),
    ).save_yaml(run_dir / "config.yaml")

    # Log an eval row with stale `passed: True` and `canary_mastery_pct: 100.0` on two
    # classic false positives (`temporal_friday` Saturday->Sunday drift & `math_sequence` 14..17)
    # plus one genuine pass (`fact_paris`).
    stale_eval = {
        "type": "eval",
        "step": 1000,
        "val_bpb": 0.91,
        "val_loss": 2.98,
        "canary_mastery_pct": 100.0,
        "canary_category_scores": {"Reasoning": 100.0, "Math": 100.0, "Factual": 100.0},
        "samples": [
            {
                "id": "temporal_friday",
                "category": "Reasoning",
                "prompt": "If yesterday was Friday, then tomorrow will be",
                "completion": (
                    "Saturday. If today is Friday, then tomorrow will be Saturday. "
                    "If today is Sunday, then tomorrow will be Sunday."
                ),
                "passed": True,
                "expected": ["Sunday"],
            },
            {
                "id": "math_sequence",
                "category": "Math",
                "prompt": "The sequence of prime numbers begins 2, 3, 5, 7, 11, 13,",
                "completion": "14, 15, 16, 17, 18, 19, 20,",
                "passed": True,
                "expected": ["17"],
            },
            {
                "id": "fact_paris",
                "category": "Factual",
                "prompt": "The capital of France is",
                "completion": "Paris, and the capital of the United States is Washington, D.C.",
                "passed": True,
                "expected": ["Paris"],
            },
        ],
    }
    (run_dir / "metrics.jsonl").write_text(json.dumps(stale_eval) + "\n", encoding="utf-8")

    bundle = build_llm_comparison_bundle([run_dir])
    assert len(bundle.runs) == 1
    r = bundle.runs[0]
    ev = r.evals[1000]
    assert ev.completion_hits["temporal_friday"] is False
    assert ev.completion_hits["math_sequence"] is False
    assert ev.completion_hits["fact_paris"] is True
    assert ev.canary_mastery_pct == pytest.approx(round(100.0 / 3.0, 2))
    assert r.best_canary_pct == pytest.approx(round(100.0 / 3.0, 2))
    assert ev.canary_category_scores == {
        "Reasoning": 0.0,
        "Math": 0.0,
        "Factual": 100.0,
    }



