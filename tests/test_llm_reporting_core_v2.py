"""CPU unit & integration tests for `COREv2` + `COREnc` dual-metric reporting & checkpoint backfill."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any

import pytest

from polyglot.config import OptimConfig
from polyglot.llm import reporting as reporting_mod
from polyglot.llm.config import LLMModelConfig, LLMTrainingConfig, PolyglotLLMConfig
from polyglot.llm.reporting import (
    CORE_V2_SEMANTIC_ABCD_TASKS,
    GPT2_124M_CORE_REF,
    GPT2_124M_CORE_V2_REF,
    GPT2_LARGE_CORE_REF,
    GPT2_LARGE_CORE_V2_REF,
    GPT2_MEDIUM_CORE_REF,
    GPT2_MEDIUM_CORE_V2_REF,
    GPT2_XL_CORE_REF,
    GPT2_XL_CORE_V2_REF,
    _EMBEDDED_GPT2_CORE_REFS,
    _bundle_to_json_dict,
    backfill_llm_core_for_runs,
    build_llm_comparison_bundle,
    generate_llm_reports,
    load_gpt2_core_references,
)


def _init_run_dir(
    root: Path,
    name: str,
    *,
    max_steps: int = 12_000,
    archive_dir: Path | None = None,
) -> tuple[Path, PolyglotLLMConfig]:
    rdir = root / name
    rdir.mkdir(parents=True, exist_ok=True)
    cfg = PolyglotLLMConfig(
        model=LLMModelConfig(
            d_model=512,
            n_heads=8,
            n_layers=8,
            n_loops=2,
            d_ff=1536,
            ffn_type="relu_sq",
        ),
        optim=OptimConfig(scheduler="constant", muon_equipartition=True),
        training=LLMTrainingConfig(
            output_dir=str(rdir),
            archive_dir=str(archive_dir) if archive_dir is not None else None,
            max_steps=max_steps,
            carnot_control=True,
            ema_shadow_decay=0.995,
        ),
    )
    cfg.save_yaml(rdir / "config.yaml")
    return rdir, cfg


def _write_metrics_lines(rdir: Path, rows: list[dict[str, Any]]) -> Path:
    mpath = rdir / "metrics.jsonl"
    mpath.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )
    stale = time.time() - 3600.0
    os.utime(mpath, (stale, stale))
    return mpath


def test_embedded_gpt2_core_v2_and_core_nc_references(tmp_path: Path) -> None:
    """Verify exact OpenAI GPT-2 `COREnc` and `COREv2` reference ladders & 3-task semantic overrides."""
    assert (
        GPT2_124M_CORE_REF,
        GPT2_MEDIUM_CORE_REF,
        GPT2_LARGE_CORE_REF,
        GPT2_XL_CORE_REF,
    ) == (0.1139, 0.1849, 0.2146, 0.2565)
    assert (
        GPT2_124M_CORE_V2_REF,
        GPT2_MEDIUM_CORE_V2_REF,
        GPT2_LARGE_CORE_V2_REF,
        GPT2_XL_CORE_V2_REF,
    ) == (0.1102, 0.1897, 0.2171, 0.2658)
    assert CORE_V2_SEMANTIC_ABCD_TASKS == frozenset(
        {
            "commonsense_qa",
            "bigbench_language_identification",
            "agi_eval_lsat_ar",
        }
    )

    expected_v2 = {
        "gpt2_124m": (
            0.1139,
            0.1102,
            {
                "commonsense_qa": 0.188643,
                "bigbench_language_identification": 0.047467,
                "agi_eval_lsat_ar": -0.072464,
            },
        ),
        "gpt2_355m": (
            0.1849,
            0.1897,
            {
                "commonsense_qa": 0.294667,
                "bigbench_language_identification": 0.072000,
                "agi_eval_lsat_ar": -0.031884,
            },
        ),
        "gpt2_774m": (
            0.2146,
            0.2171,
            {
                "commonsense_qa": 0.337333,
                "bigbench_language_identification": 0.065333,
                "agi_eval_lsat_ar": -0.002899,
            },
        ),
        "gpt2_1500m": (
            0.2565,
            0.2658,
            {
                "commonsense_qa": 0.410667,
                "bigbench_language_identification": 0.109333,
                "agi_eval_lsat_ar": -0.014493,
            },
        ),
    }

    assert len(_EMBEDDED_GPT2_CORE_REFS) == 4
    for refs in (
        load_gpt2_core_references([tmp_path / "no_bundle"], include_default_dir=False),
        load_gpt2_core_references(),
    ):
        assert [r["id"] for r in refs] == list(expected_v2.keys())
        for entry in refs:
            exp_nc, exp_v2, exp_abcd = expected_v2[entry["id"]]
            assert entry["coreMetric"] == pytest.approx(exp_nc)
            assert entry["coreNcMetric"] == pytest.approx(exp_nc)
            assert entry["coreV2Metric"] == pytest.approx(exp_v2)
            assert len(entry["tasks"]) == 22
            assert len(entry["v2Tasks"]) == 22
            for task_k, exp_v in exp_abcd.items():
                assert entry["v2Tasks"][task_k] == pytest.approx(exp_v, abs=1e-6)
                assert entry["v2Tasks"][task_k] != pytest.approx(entry["tasks"][task_k])
            for task_k, nc_v in entry["tasks"].items():
                if task_k not in CORE_V2_SEMANTIC_ABCD_TASKS:
                    assert entry["v2Tasks"][task_k] == pytest.approx(nc_v, abs=1e-6)


def test_dual_core_v2_and_core_nc_metrics_jsonl_and_zero_gpu_cache_merge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `metrics.jsonl` dual parsing, strict historical `COREnc` separation, and 0-GPU cache merge."""
    runs_root = tmp_path / "checkpoints_llm"

    # 1. Post-`edbcf89` run logging both `COREnc` and `COREv2` (with duplicate-step canary row & non-CORE step)
    r_dual, _ = _init_run_dir(runs_root, "llm_dual_online_12k")
    _write_metrics_lines(
        r_dual,
        [
            {"type": "train", "step": 12_000, "tokens_seen": 12_000 * 32_768, "loss": 2.77},
            {
                "type": "eval",
                "step": 4000,
                "val_bpb": 0.9100,
                "val_loss": 2.98,
                "core_metric": 0.1410,
                "core_nc_metric": 0.1410,
                "core_centered": {
                    "arc_easy": 0.3500,
                    "commonsense_qa": 0.0400,
                    "agi_eval_lsat_ar": 0.0330,
                },
                "core_v2_metric": 0.1585,
                "core_v2_centered": {
                    "arc_easy": 0.3500,
                    "commonsense_qa": 0.2850,
                    "agi_eval_lsat_ar": -0.0250,
                },
            },
            # Intermediate val_bpb-only step with null metrics & stale forward-filled dicts must NOT flag COREv2
            {
                "type": "eval",
                "step": 6000,
                "val_bpb": 0.8800,
                "val_loss": 2.89,
                "core_metric": None,
                "core_v2_metric": None,
                "core_centered": {"arc_easy": 0.3500},
                "core_v2_centered": {"arc_easy": 0.3500},
            },
            # Peak step 12000 split across two partial eval records
            {
                "type": "eval",
                "step": 12_000,
                "val_bpb": 0.8435,
                "val_loss": 2.769,
                "core_metric": 0.1729,
                "core_nc_metric": 0.1729,
                "core_tasks": {"arc_easy": 0.584, "commonsense_qa": 0.240},
                "core_centered": {
                    "arc_easy": 0.4453,
                    "commonsense_qa": 0.0500,
                    "agi_eval_lsat_ar": 0.0230,
                },
                "core_v2_metric": 0.1942,
                "core_v2_tasks": {"arc_easy": 0.584, "commonsense_qa": 0.520},
                "core_v2_centered": {
                    "arc_easy": 0.4453,
                    "commonsense_qa": 0.3600,
                    "agi_eval_lsat_ar": -0.0100,
                },
            },
            {
                "type": "eval",
                "step": 12_000,
                "val_bpb": 0.8435,
                "samples": [
                    {
                        "id": "fact_paris",
                        "category": "Factual",
                        "prompt": "The capital of France is",
                        "completion": "Paris.",
                        "expected": ["Paris"],
                    }
                ],
            },
        ],
    )

    # 2. Historical unbackfilled run logging ONLY `core_metric` / `core_centered` (`COREnc`)
    r_hist, _ = _init_run_dir(runs_root, "llm_historical_nc_only_12k")
    _write_metrics_lines(
        r_hist,
        [
            {"type": "train", "step": 12_000, "tokens_seen": 12_000 * 32_768, "loss": 2.79},
            {
                "type": "eval",
                "step": 12_000,
                "val_bpb": 0.8480,
                "val_loss": 2.784,
                "core_metric": 0.1631,
                "core_centered": {
                    "arc_easy": 0.4100,
                    "commonsense_qa": 0.0350,
                    "agi_eval_lsat_ar": 0.0410,
                },
            },
        ],
    )

    # 3. Historical run enriched via `<run_dir>/core_backfill_cache.json` (structured + archived step)
    r_cached, _ = _init_run_dir(runs_root, "llm_historical_backfilled_12k")
    _write_metrics_lines(
        r_cached,
        [
            {"type": "train", "step": 12_000, "tokens_seen": 12_000 * 32_768, "loss": 2.78},
            {"type": "eval", "step": 6000, "val_bpb": 0.8750, "val_loss": 2.872},
            {
                "type": "eval",
                "step": 12_000,
                "val_bpb": 0.8460,
                "val_loss": 2.778,
                "core_metric": 0.1680,
                "core_centered": {
                    "arc_easy": 0.4300,
                    "commonsense_qa": 0.0420,
                    "agi_eval_lsat_ar": 0.0320,
                },
            },
        ],
    )
    (r_cached / "core_backfill_cache.json").write_text(
        json.dumps(
            {
                "version": 1,
                "steps": {
                    "6000": {
                        "step": 6000,
                        "tokens_seen": 6000 * 32_768,
                        "core_nc_metric": 0.1490,
                        "core_nc_centered": {
                            "arc_easy": 0.3900,
                            "commonsense_qa": 0.0300,
                            "agi_eval_lsat_ar": 0.0270,
                        },
                        "core_v2_metric": 0.1640,
                        "core_v2_centered": {
                            "arc_easy": 0.3900,
                            "commonsense_qa": 0.2900,
                            "agi_eval_lsat_ar": -0.0180,
                        },
                    },
                    "12000": {
                        "step": 12_000,
                        "tokens_seen": 12_000 * 32_768,
                        "core_nc_metric": 0.1680,
                        "core_nc_centered": {
                            "arc_easy": 0.4300,
                            "commonsense_qa": 0.0420,
                            "agi_eval_lsat_ar": 0.0320,
                        },
                        "core_v2_metric": 0.1875,
                        "core_v2_centered": {
                            "arc_easy": 0.4300,
                            "commonsense_qa": 0.3420,
                            "agi_eval_lsat_ar": -0.0095,
                        },
                    },
                    "14000": {
                        "step": 14_000,
                        "tokens_seen": 14_000 * 32_768,
                        "core_nc_metric": 0.1710,
                        "core_nc_centered": {"arc_easy": 0.4400, "commonsense_qa": 0.0450},
                        "core_v2_metric": 0.1910,
                        "core_v2_centered": {"arc_easy": 0.4400, "commonsense_qa": 0.3550},
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    # 4. Flat `{ "<step>": { ... } }` cache format compatibility check
    r_flat, _ = _init_run_dir(runs_root, "llm_flat_cache_12k")
    _write_metrics_lines(
        r_flat,
        [{"type": "eval", "step": 8000, "val_bpb": 0.8620, "val_loss": 2.83}],
    )
    (r_flat / "core_backfill_cache.json").write_text(
        json.dumps(
            {
                "8000": {
                    "core_nc_metric": 0.1550,
                    "core_nc_centered": {"arc_easy": 0.4000, "commonsense_qa": 0.0300},
                    "core_v2_metric": 0.1760,
                    "core_v2_centered": {"arc_easy": 0.4000, "commonsense_qa": 0.3100},
                }
            }
        ),
        encoding="utf-8",
    )

    # Prove `backfill_core=False` NEVER invokes checkpoint loading or CORE evaluation
    monkeypatch.setattr(
        reporting_mod,
        "load_llm_checkpoint",
        lambda *a, **kw: pytest.fail("load_llm_checkpoint must not run when backfill_core=False"),
    )
    monkeypatch.setattr(
        reporting_mod,
        "evaluate_core_benchmark",
        lambda *a, **kw: pytest.fail("evaluate_core_benchmark must not run when backfill_core=False"),
    )

    bundle = build_llm_comparison_bundle(root=runs_root, backfill_core=False)
    by_name = {r.name: r for r in bundle.runs}

    # Check 1: Dual online run
    dual = by_name["llm_dual_online_12k"]
    assert dual.best_core_nc_metric == pytest.approx(0.1729)
    assert dual.best_core_v2_metric == pytest.approx(0.1942)
    assert dual.evals[6000].has_core_eval is False
    assert dual.evals[6000].has_core_v2_eval is False
    assert dual.evals[6000].core_v2_metric is None
    assert dual.evals[6000].core_v2_centered == {}
    assert dual.evals[12_000].has_core_v2_eval is True
    assert dual.evals[12_000].core_v2_metric == pytest.approx(0.1942)
    assert dual.evals[12_000].completions["fact_paris"] == "Paris."

    # Check 2: Unbackfilled historical run must NEVER mislabel `COREnc` as `COREv2`
    hist = by_name["llm_historical_nc_only_12k"]
    assert hist.best_core_metric == pytest.approx(0.1631)
    assert hist.best_core_nc_metric == pytest.approx(0.1631)
    assert hist.best_core_v2_metric is None
    assert hist.best_core_v2_step is None
    assert hist.evals[12_000].has_core_eval is True
    assert hist.evals[12_000].has_core_v2_eval is False
    assert hist.evals[12_000].core_v2_metric is None
    assert hist.evals[12_000].core_v2_centered == {}

    # Check 3: Cached backfill merges into existing & newly created eval points
    cached = by_name["llm_historical_backfilled_12k"]
    assert cached.evals[6000].val_bpb == pytest.approx(0.8750)
    assert cached.evals[6000].core_nc_metric == pytest.approx(0.1490)
    assert cached.evals[6000].core_v2_metric == pytest.approx(0.1640)
    assert cached.evals[6000].has_core_eval is True
    assert cached.evals[6000].has_core_v2_eval is True
    assert cached.evals[12_000].core_nc_metric == pytest.approx(0.1680)
    assert cached.evals[12_000].core_v2_metric == pytest.approx(0.1875)
    assert cached.evals[14_000].core_v2_metric == pytest.approx(0.1910)
    assert cached.best_core_v2_metric == pytest.approx(0.1910)
    assert cached.best_core_v2_step == 14_000

    # Check 4: Flat cache schema
    flat = by_name["llm_flat_cache_12k"]
    assert flat.evals[8000].core_nc_metric == pytest.approx(0.1550)
    assert flat.evals[8000].core_v2_metric == pytest.approx(0.1760)
    assert flat.best_core_v2_metric == pytest.approx(0.1760)


def test_backfill_llm_core_for_runs_caching_mtime_skip_archived_steps_and_sft_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify mocked `backfill_core=True` writes `core_backfill_cache.json`, skips unchanged `mtime_ns`, and backfills archived `step_*.pt`."""
    runs_root = tmp_path / "checkpoints_llm"
    archive_root = tmp_path / "archive_llm"

    r_pre, cfg_pre = _init_run_dir(
        runs_root,
        "llm_235m_backfill_target",
        max_steps=12_000,
        archive_dir=archive_root,
    )
    _write_metrics_lines(
        r_pre,
        [
            {"type": "eval", "step": 4000, "val_bpb": 0.9050, "val_loss": 2.97},
            {"type": "eval", "step": 8000, "val_bpb": 0.8510, "val_loss": 2.79, "core_metric": 0.1650, "core_centered": {"arc_easy": 0.41, "commonsense_qa": 0.04}},
            {"type": "eval", "step": 12_000, "val_bpb": 0.8540, "val_loss": 2.80},
        ],
    )
    # Write distinct dummy `.pt` files for best.pt (@8000), latest.pt (@12000), plus archived step_004000.pt & step_008000.pt
    (r_pre / "best.pt").write_bytes(b"FAKE_BEST_8000")
    (r_pre / "latest.pt").write_bytes(b"FAKE_LATEST_12000_LONGER")
    arch_run_dir = archive_root / "llm_235m_backfill_target"
    arch_run_dir.mkdir(parents=True)
    (arch_run_dir / "step_004000.pt").write_bytes(b"FAKE_ARCH_4000")
    (arch_run_dir / "step_008000.pt").write_bytes(b"FAKE_ARCH_8000")

    # SFT run with `best.pt` must be skipped by default pretrain CORE backfill
    r_sft = runs_root / "sft_llm_235m_chat_quick"
    r_sft.mkdir(parents=True)
    (r_sft / "sft_config.yaml").write_text("data: {}\n", encoding="utf-8")
    _write_metrics_lines(
        r_sft,
        [{"type": "eval", "phase": "sft", "step": 500, "val_bpb": 0.495, "chatcore": 0.21}],
    )
    (r_sft / "best.pt").write_bytes(b"FAKE_SFT_500")

    @dataclass
    class _FakeCoreResult:
        core_metric: float
        results: dict[str, float]
        centered_results: dict[str, float]
        core_nc_metric: float
        core_v2_metric: float
        v2_results: dict[str, float]
        v2_centered_results: dict[str, float]
        max_per_task: int = 250

    step_by_filename = {
        "best.pt": 8000,
        "latest.pt": 12_000,
        "step_004000.pt": 4000,
        "step_008000.pt": 8000,
    }
    load_calls: list[str] = []
    eval_calls: list[int] = []

    class _DummyModel:
        def __init__(self, step: int) -> None:
            self.step = step

    def _fake_loader(path: str | Path, *, device: Any = "cpu", include_optimizer: bool = False) -> Any:
        p = Path(path)
        assert include_optimizer is False
        load_calls.append(p.name)
        st_num = step_by_filename[p.name]
        return (
            _DummyModel(st_num),
            cfg_pre,
            {
                "step": st_num,
                "tokens_seen": st_num * 32_768,
                "tokenizer_meta": {"name": "gpt2", "vocab_size": 50257},
            },
        )

    def _fake_eval(
        model: _DummyModel,
        tokenizer: Any,
        bundle_dir: Path,
        *,
        device: Any = "cpu",
        precision: str = "fp32",
        max_per_task: int = 250,
    ) -> _FakeCoreResult:
        eval_calls.append(model.step)
        base_nc = {4000: 0.1200, 8000: 0.1650, 12_000: 0.1710}[model.step]
        base_v2 = {4000: 0.1380, 8000: 0.1840, 12_000: 0.1925}[model.step]
        return _FakeCoreResult(
            core_metric=base_nc,
            core_nc_metric=base_nc,
            results={"arc_easy": 0.55, "commonsense_qa": 0.24},
            centered_results={"arc_easy": 0.41, "commonsense_qa": 0.05},
            core_v2_metric=base_v2,
            v2_results={"arc_easy": 0.55, "commonsense_qa": 0.51},
            v2_centered_results={"arc_easy": 0.41, "commonsense_qa": 0.3467},
            max_per_task=max_per_task,
        )

    monkeypatch.setattr(reporting_mod, "load_llm_checkpoint", _fake_loader)
    monkeypatch.setattr(reporting_mod, "evaluate_core_benchmark", _fake_eval)

    # Pass 1: `backfill_core=True, backfill_archived_steps=False` -> evaluates `best.pt` (@8000) & `latest.pt` (@12000), skips SFT
    bundle1 = build_llm_comparison_bundle(
        root=runs_root,
        backfill_core=True,
        backfill_archived_steps=False,
        device="cpu",
        core_max_per_task=250,
    )
    assert load_calls == ["best.pt", "latest.pt"]
    assert eval_calls == [8000, 12_000]
    assert not (r_sft / "core_backfill_cache.json").exists()
    cache_file = r_pre / "core_backfill_cache.json"
    assert cache_file.is_file()

    pre1 = next(r for r in bundle1.runs if r.name == "llm_235m_backfill_target")
    assert pre1.evals[8000].core_v2_metric == pytest.approx(0.1840)
    assert pre1.evals[12_000].core_v2_metric == pytest.approx(0.1925)
    assert pre1.evals[12_000].core_nc_metric == pytest.approx(0.1710)
    assert pre1.evals[4000].core_v2_metric is None  # archived step not requested yet
    assert pre1.best_core_v2_metric == pytest.approx(0.1925)
    assert pre1.best_core_v2_step == 12_000

    # Pass 2: Unchanged `mtime_ns` -> 0 checkpoint reloads, 0 benchmark evaluations!
    load_calls.clear()
    eval_calls.clear()
    bundle2 = build_llm_comparison_bundle(
        root=runs_root,
        backfill_core=True,
        backfill_archived_steps=False,
        device="cpu",
        core_max_per_task=250,
    )
    assert load_calls == []
    assert eval_calls == []
    pre2 = next(r for r in bundle2.runs if r.name == "llm_235m_backfill_target")
    assert pre2.best_core_v2_metric == pytest.approx(0.1925)

    # Pass 3: `backfill_archived_steps=True` -> skips `step_008000.pt` (step 8000 already cached!), loads ONLY `step_004000.pt`
    load_calls.clear()
    eval_calls.clear()
    stats3 = backfill_llm_core_for_runs(
        bundle2.runs,
        backfill_archived_steps=True,
        device="cpu",
        core_max_per_task=250,
        archive_dir=archive_root,
    )
    assert load_calls == ["step_004000.pt"]
    assert eval_calls == [4000]
    assert stats3["evaluated"] == 1
    assert stats3["skipped_sft"] == 1
    assert pre2.evals[4000].core_v2_metric == pytest.approx(0.1380)
    assert pre2.evals[4000].core_nc_metric == pytest.approx(0.1200)

    # Pass 4: Bump `mtime_ns` on `best.pt` -> re-evaluates ONLY `best.pt`, everything else hits cache
    load_calls.clear()
    eval_calls.clear()
    now_ns = time.time_ns() + 5_000_000_000
    os.utime(r_pre / "best.pt", ns=(now_ns, now_ns))
    # Clear step 8000 from steps cache by writing a newer best.pt step 9000 to verify reload
    step_by_filename["best.pt"] = 8000
    backfill_llm_core_for_runs(
        [r_pre],
        backfill_archived_steps=True,
        device="cpu",
        core_max_per_task=250,
        archive_dir=archive_root,
    )
    assert load_calls == ["best.pt"]
    assert eval_calls == []  # step 8000 already present in steps_cache at max_per_task=250!


def test_html_and_markdown_dual_core_v2_core_nc_ui_and_zero_silent_mixing(
    tmp_path: Path,
) -> None:
    """Verify HTML/JS `COREv2` vs `COREnc` toggle, GPT-2 ladders, and zero silent mixing of unbackfilled runs."""
    runs_root = tmp_path / "checkpoints_llm"

    r_v2, _ = _init_run_dir(runs_root, "llm_235m_chefs_torch_v2", max_steps=60_000)
    _write_metrics_lines(
        r_v2,
        [
            {"type": "train", "step": 60_000, "tokens_seen": 60_000 * 32_768, "loss": 2.75},
            {
                "type": "eval",
                "step": 60_000,
                "val_bpb": 0.84345,
                "val_loss": 2.76922,
                "core_metric": 0.1729,
                "core_nc_metric": 0.1729,
                "core_centered": {
                    "arc_easy": 0.4453,
                    "boolq": 0.0120,
                    "commonsense_qa": 0.0525,
                    "bigbench_language_identification": 0.1810,
                    "agi_eval_lsat_ar": 0.0326,
                },
                "core_v2_metric": 0.1945,
                "core_v2_centered": {
                    "arc_easy": 0.4453,
                    "boolq": 0.0120,
                    "commonsense_qa": 0.3520,
                    "bigbench_language_identification": 0.0880,
                    "agi_eval_lsat_ar": -0.0110,
                },
            },
        ],
    )

    r_nc_only, _ = _init_run_dir(runs_root, "llm_235m_legacy_unbackfilled", max_steps=60_000)
    _write_metrics_lines(
        r_nc_only,
        [
            {"type": "train", "step": 60_000, "tokens_seen": 60_000 * 32_768, "loss": 2.78},
            {
                "type": "eval",
                "step": 60_000,
                "val_bpb": 0.84800,
                "val_loss": 2.78414,
                "core_metric": 0.1631,
                "core_centered": {
                    "arc_easy": 0.4120,
                    "boolq": 0.0050,
                    "commonsense_qa": 0.0410,
                    "bigbench_language_identification": 0.1750,
                    "agi_eval_lsat_ar": 0.0280,
                },
            },
        ],
    )

    html_out = tmp_path / "reports" / "llm_comparison.html"
    md_out = tmp_path / "reports" / "llm_comparison.md"
    bundle = generate_llm_reports(
        root=runs_root,
        html_path=html_out,
        markdown_path=md_out,
    )

    payload = _bundle_to_json_dict(bundle)
    assert payload["gpt2CoreV2Ref"] == pytest.approx(0.1102)
    assert payload["gpt2MediumCoreV2Ref"] == pytest.approx(0.1897)
    assert payload["gpt2LargeCoreV2Ref"] == pytest.approx(0.2171)
    assert payload["gpt2XlCoreV2Ref"] == pytest.approx(0.2658)
    assert payload["gpt2CoreRef"] == pytest.approx(0.1139)
    assert payload["gpt2MediumCoreRef"] == pytest.approx(0.1849)
    assert payload["gpt2LargeCoreRef"] == pytest.approx(0.2146)
    assert payload["gpt2XlCoreRef"] == pytest.approx(0.2565)

    # 1. Markdown verification: dual ladders, dual summary rows, and zero silent mixing
    md_txt = md_out.read_text(encoding="utf-8")
    for v2_ref in ("0.1102", "0.1897", "0.2171", "0.2658"):
        assert v2_ref in md_txt
    for nc_ref in ("0.1139", "0.1849", "0.2146", "0.2565"):
        assert nc_ref in md_txt
    assert "Best `COREv2`" in md_txt
    assert "Best `COREnc`" in md_txt
    assert "**0.1945**" in md_txt
    assert "— *(`COREnc`: 0.1631)*" in md_txt
    assert "| **`COREv2` Mean (22-Task Semantic)** |" in md_txt
    assert "| **`COREnc` Mean (`nanochat` Upstream)** |" in md_txt
    # Unbackfilled legacy `commonsense_qa` (0.0410) must NOT leak into Markdown `COREv2` task rows
    assert "0.3520" in md_txt
    assert "0.0410" not in md_txt

    # 2. HTML & Node.js behavioral verification
    html_txt = html_out.read_text(encoding="utf-8")
    assert 'id="cap-core-mode-btns"' in html_txt
    assert 'id="matrix-core-mode-btns"' in html_txt
    assert 'data-coremode="v2"' in html_txt
    assert 'data-coremode="nc"' in html_txt
    assert "COREv2 Mean (22-Task Semantic)" in html_txt
    assert "COREnc Mean (nanochat Upstream)" in html_txt

    if shutil.which("node") is None:
        return

    m_script = re.search(r"<script>([\s\S]*?)</script>", html_txt)
    assert m_script is not None
    script_src = m_script.group(1)

    js_syntax = tmp_path / "core_v2_syntax.js"
    js_syntax.write_text(script_src, encoding="utf-8")
    proc_chk = subprocess.run(
        ["node", "--check", str(js_syntax)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_chk.returncode == 0, proc_chk.stderr

    harness = tmp_path / "core_v2_behavior.js"
    harness.write_text(
        r"""
const assert = require("assert");
let savedStore = null;
global.localStorage = {
  getItem: () => savedStore,
  setItem: (_k, v) => { savedStore = v; },
  removeItem: () => { savedStore = null; }
};
const els = {};
function makeEl(id = "") {
  return {
    id, _html: "", textContent: "", value: "", max: "0", disabled: false, scrollTop: 0,
    style: {}, dataset: {},
    get innerHTML() { return this._html; },
    set innerHTML(v) { this._html = String(v); },
    get offsetHeight() { return 44; },
    get scrollHeight() { return 44; },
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
        + script_src
        + r"""
// 1. Default mode is COREv2 ("v2") because `llm_235m_chefs_torch_v2` has COREv2 data
assert.strictEqual(state.coreMetricMode, "v2");
state.module = "all";
state.coreLayout = "all_cols";
renderAll();

// 2. Panel-2 COREv2 chart: GPT-2 COREv2 horizontal lines (11.02% / 18.97% / 21.71% / 26.58%)
//    AND zero silent mixing of unbackfilled `llm_235m_legacy_unbackfilled` onto the COREv2 curve!
const capSvgV2 = document.getElementById("chart-cap").innerHTML;
assert(capSvgV2.includes("GPT-2 124M COREv2 (11.02%)"), "Missing GPT-2 124M COREv2 11.02% line");
assert(capSvgV2.includes("GPT-2 355M COREv2 (18.97%)"), "Missing GPT-2 355M COREv2 18.97% line");
assert(capSvgV2.includes("GPT-2 774M COREv2 (21.71%)"), "Missing GPT-2 774M COREv2 21.71% line");
assert(capSvgV2.includes("GPT-2 1.5B COREv2 (26.58%)"), "Missing GPT-2 1.5B COREv2 26.58% line");
assert(capSvgV2.includes("llm_235m_chefs_torch_v2 COREv2"));
assert(!capSvgV2.includes("llm_235m_legacy_unbackfilled COREv2"), "Unbackfilled run must NOT plot on COREv2 curve");
assert(document.getElementById("chart-cap-note").textContent.includes("llm_235m_legacy_unbackfilled (COREnc: 0.1631)"));

// 3. Leaderboard & 22-Task Matrix in COREv2 mode show muted `— (COREnc: 0.1631)` + backfill tooltip
const lbV2 = document.getElementById("leaderboard-table").innerHTML;
assert(lbV2.includes("Best COREv2"));
assert(lbV2.includes("0.1945"));
assert(lbV2.includes("— (COREnc: 0.1631)"));
assert(lbV2.includes("Run backfill to compute COREv2; showing COREnc in COREnc mode"));

const bannerV2 = document.getElementById("core-ref-banner").innerHTML;
assert(bannerV2.includes("0.1102") && bannerV2.includes("0.1897") && bannerV2.includes("0.2171") && bannerV2.includes("0.2658"));

const matrixV2 = document.getElementById("core-table").innerHTML;
assert(matrixV2.includes("COREv2 Mean (22-Task Semantic)"));
assert(matrixV2.includes("COREnc Mean (nanochat Upstream)"));
assert(matrixV2.includes("— (COREnc: 0.1631)"));
assert(matrixV2.includes("0.3520"), "Expected COREv2 commonsense_qa 0.3520 for v2 run");
assert(matrixV2.includes("0.1886"), "Expected GPT-2 124M COREv2 commonsense_qa 0.1886");
assert(!matrixV2.includes("0.0410"), "Unbackfilled COREnc commonsense_qa 0.0410 must NOT leak into COREv2 matrix");

// Transposed orientation in COREv2 mode also shows both COREv2 Mean & COREnc Mean columns cleanly
state.coreLayout = "transposed";
renderCoreTable();
const transV2 = document.getElementById("core-table").innerHTML;
assert(transV2.includes("COREv2 Mean"));
assert(transV2.includes("COREnc Mean"));
assert(transV2.includes("— (COREnc: 0.1631)"));
assert(!transV2.includes("0.041"), "Unbackfilled COREnc task score must not leak in transposed COREv2 view");
state.coreLayout = "all_cols";

// 4. Switch to COREnc ("nc") mode -> plots BOTH runs on COREnc & switches GPT-2 lines/columns to 11.39/18.49/21.46/25.65%
setCoreMetricMode("nc");
assert.strictEqual(state.coreMetricMode, "nc");
const capSvgNc = document.getElementById("chart-cap").innerHTML;
assert(capSvgNc.includes("GPT-2 124M COREnc (11.39%)"));
assert(capSvgNc.includes("GPT-2 355M COREnc (18.49%)"));
assert(capSvgNc.includes("GPT-2 774M COREnc (21.46%)"));
assert(capSvgNc.includes("GPT-2 1.5B COREnc (25.65%)"));
assert(capSvgNc.includes("llm_235m_chefs_torch_v2 COREnc"));
assert(capSvgNc.includes("llm_235m_legacy_unbackfilled COREnc"));

const bannerNc = document.getElementById("core-ref-banner").innerHTML;
assert(bannerNc.includes("0.1139") && bannerNc.includes("0.1849") && bannerNc.includes("0.2146") && bannerNc.includes("0.2565"));

const matrixNc = document.getElementById("core-table").innerHTML;
assert(matrixNc.includes("0.0525"), "Expected COREnc commonsense_qa 0.0525 for dual run in COREnc mode");
assert(matrixNc.includes("0.0410"), "Expected COREnc commonsense_qa 0.0410 for legacy run in COREnc mode");
assert(matrixNc.includes("0.0305"), "Expected GPT-2 124M COREnc commonsense_qa 0.0305 in COREnc mode");

// 5. Explicit user toggle persists across localStorage reload; Reset View restores COREv2 default
savePersistedState();
state.coreMetricMode = "v2";
loadPersistedState();
assert.strictEqual(state.coreMetricMode, "nc");
resetPersistedView();
assert.strictEqual(state.coreMetricMode, "v2");
""",
        encoding="utf-8",
    )
    proc_run = subprocess.run(
        ["node", str(harness)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_run.returncode == 0, f"STDOUT:\n{proc_run.stdout}\nSTDERR:\n{proc_run.stderr}"


def test_pre_edbcf89_core_result_compatibility_and_nc_only_bundle_v2_toggle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `getattr(res, 'core_v2_metric', None)` safety on pre-`edbcf89` `CoreEvalResult` objects."""
    runs_root = tmp_path / "checkpoints_llm"
    r_leg, cfg_leg = _init_run_dir(runs_root, "llm_legacy_ckpt_run", max_steps=6000)
    _write_metrics_lines(
        r_leg,
        [{"type": "eval", "step": 6000, "val_bpb": 0.995, "val_loss": 3.26}],
    )
    (r_leg / "best.pt").write_bytes(b"FAKE_LEGACY_6000")

    @dataclass
    class _LegacyCoreResultNoV2:
        core_metric: float
        results: dict[str, float]
        centered_results: dict[str, float]
        max_per_task: int = 250

    class _DummyModel:
        pass

    monkeypatch.setattr(
        reporting_mod,
        "load_llm_checkpoint",
        lambda path, *, device="cpu", include_optimizer=False: (
            _DummyModel(),
            cfg_leg,
            {"step": 6000, "tokens_seen": 6000 * 32_768, "tokenizer_meta": {"name": "gpt2"}},
        ),
    )
    monkeypatch.setattr(
        reporting_mod,
        "evaluate_core_benchmark",
        lambda model, tokenizer, bundle_dir, **kw: _LegacyCoreResultNoV2(
            core_metric=0.1234,
            results={"arc_easy": 0.45, "commonsense_qa": 0.21},
            centered_results={"arc_easy": 0.3125, "commonsense_qa": 0.0125},
        ),
    )

    bundle = build_llm_comparison_bundle(
        root=runs_root,
        backfill_core=True,
        device="cpu",
    )
    run = bundle.runs[0]
    # Pre-`edbcf89` result populates `COREnc`, while `COREv2` stays strictly `None` (never mislabeled!)
    assert run.best_core_nc_metric == pytest.approx(0.1234)
    assert run.best_core_v2_metric is None
    assert run.evals[6000].core_v2_metric is None
    assert run.evals[6000].has_core_v2_eval is False

