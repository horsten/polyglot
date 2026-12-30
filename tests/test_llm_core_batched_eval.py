"""CPU unit tests for cached, length-sorted batched, sparse-head DCLM `CORE` (`COREnc` + `COREv2`)."""

from __future__ import annotations

import contextlib
import csv
from io import StringIO
import json
import os
from pathlib import Path
import random
import time
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rich.console import Console
import torch
import torch.nn as nn
import yaml

from polyglot.config import OptimConfig
from polyglot.llm.config import (
    LLMDataConfig,
    LLMModelConfig,
    LLMTrainingConfig,
    PolyglotLLMConfig,
)
import polyglot.llm.eval as eval_mod
from polyglot.llm.eval import (
    CoreEvalResult,
    PreparedCoreBenchmark,
    _evaluate_core_example,
    _extract_semantic_abcd_item,
    _resolve_model_max_seq_len,
    _supports_sparse_lm_head,
    clear_core_benchmark_cache,
    evaluate_core_benchmark,
    prepare_core_benchmark,
)
from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.llm.trainer import LLMTrainer
from polyglot.model.causal import CausalTransformer

LOCAL_EVAL_BUNDLE_DIR = Path("/home/th/m/trio/triowork/eval_bundle")


def _evaluate_core_unbatched_reference(
    model: nn.Module,
    tokenizer: LLMTokenizer,
    eval_bundle_dir: Path,
    *,
    max_per_task: int,
    task_filter: set[str] | None = None,
) -> CoreEvalResult:
    """Reference per-example full-head `COREnc` loop calling `_evaluate_core_example` directly."""
    t0 = time.perf_counter()
    dev = torch.device("cpu")
    core_yaml_path = eval_bundle_dir / "core.yaml"
    meta_csv_path = eval_bundle_dir / "eval_meta_data.csv"
    data_base_dir = eval_bundle_dir / "eval_data"

    raw_cfg = yaml.safe_load(core_yaml_path.read_text(encoding="utf-8")) or {}
    all_tasks: list[dict[str, Any]] = list(raw_cfg.get("icl_tasks", []))
    tasks = (
        [t for t in all_tasks if str(t.get("label")) in task_filter]
        if task_filter is not None
        else all_tasks
    )

    random_baselines_all: dict[str, float] = {}
    with meta_csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            random_baselines_all[str(row["Eval Task"]).strip()] = float(
                row["Random baseline"]
            )

    eval_model: nn.Module = getattr(model, "_orig_mod", model)
    was_training = eval_model.training
    if was_training:
        eval_model.eval()
    max_seq_len = _resolve_model_max_seq_len(model)
    amp_ctx = contextlib.nullcontext()

    results: dict[str, float] = {}
    centered_results: dict[str, float] = {}
    used_baselines: dict[str, float] = {}

    try:
        for task in tasks:
            label = str(task["label"])
            task_type = str(task["icl_task_type"])
            raw_fewshot = task["num_fewshot"]
            num_fewshot = int(
                raw_fewshot[0] if isinstance(raw_fewshot, list) else raw_fewshot
            )
            continuation_delimiter = str(task.get("continuation_delimiter", " "))
            data_path = data_base_dir / str(task["dataset_uri"])
            with data_path.open("r", encoding="utf-8") as f:
                full_data = [json.loads(line) for line in f if line.strip()]
            random.Random(1337).shuffle(full_data)
            eval_data = full_data[:max_per_task] if max_per_task > 0 else full_data
            fewshot_pool = eval_data if len(eval_data) > num_fewshot else full_data

            if not eval_data:
                accuracy = 0.0
            else:
                correct = sum(
                    1
                    for idx in range(len(eval_data))
                    if _evaluate_core_example(
                        idx,
                        model=eval_model,
                        tokenizer=tokenizer,
                        eval_data=eval_data,
                        fewshot_pool=fewshot_pool,
                        device=dev,
                        amp_ctx=amp_ctx,
                        max_seq_len=max_seq_len,
                        task_type=task_type,
                        num_fewshot=num_fewshot,
                        continuation_delimiter=continuation_delimiter,
                    )
                )
                accuracy = correct / len(eval_data)

            baseline_pct = random_baselines_all.get(label, 0.0)
            denom = 1.0 - 0.01 * baseline_pct
            centered = (
                (accuracy - 0.01 * baseline_pct) / denom if denom > 0.0 else 0.0
            )
            results[label] = float(accuracy)
            centered_results[label] = float(centered)
            used_baselines[label] = float(baseline_pct)

        core_metric = sum(centered_results.values()) / len(centered_results)
        return CoreEvalResult(
            core_metric=float(core_metric),
            results=results,
            centered_results=centered_results,
            random_baselines=used_baselines,
            elapsed_sec=float(time.perf_counter() - t0),
            max_per_task=int(max_per_task),
        )
    finally:
        if was_training:
            eval_model.train()


def _write_synthetic_core_bundle(
    bundle_dir: Path,
    *,
    items_per_task: int = 8,
) -> Path:
    """Create a multi-task synthetic `CORE` bundle covering MC, schema, and LM tasks."""
    data_dir = bundle_dir / "eval_data"
    data_dir.mkdir(parents=True, exist_ok=True)

    tasks_cfg: list[dict[str, Any]] = [
        {
            "label": "arc_multi_mc",
            "dataset_uri": "arc_multi_mc.jsonl",
            "icl_task_type": "multiple_choice",
            "num_fewshot": [3],
            "continuation_delimiter": "\nAnswer: ",
        },
        {
            "label": "winograd_schema",
            "dataset_uri": "winograd_schema.jsonl",
            "icl_task_type": "schema",
            "num_fewshot": [2],
            "continuation_delimiter": " ",
        },
        {
            "label": "lambada_multi_lm",
            "dataset_uri": "lambada_multi_lm.jsonl",
            "icl_task_type": "language_modeling",
            "num_fewshot": [2],
            "continuation_delimiter": " ",
        },
    ]
    baselines: list[tuple[str, float]] = [
        ("arc_multi_mc", 25.0),
        ("winograd_schema", 50.0),
        ("lambada_multi_lm", 0.0),
    ]

    mc_rows = [
        {
            "query": (
                f"Question {i}: In physics experiment #{i}, which multi-word phenomenon "
                f"explains wave interference across aperture {i * 3 + 1}?"
            ),
            "choices": [
                "quantum coherent diffraction pattern",
                "thermal conduction equilibrium",
                "classical ballistic trajectory",
                "magnetic hysteresis saturation",
            ],
            "gold": i % 4,
        }
        for i in range(items_per_task)
    ]
    (data_dir / "arc_multi_mc.jsonl").write_text(
        "\n".join(json.dumps(r) for r in mc_rows) + "\n",
        encoding="utf-8",
    )

    schema_rows = [
        {
            "context_options": [
                f"The glass trophy did not fit into the small suitcase #{i} because the trophy",
                f"The glass trophy did not fit into the small suitcase #{i} because the tiny bag",
            ],
            "continuation": "was far too large and fragile to compress.",
            "gold": i % 2,
        }
        for i in range(items_per_task)
    ]
    (data_dir / "winograd_schema.jsonl").write_text(
        "\n".join(json.dumps(r) for r in schema_rows) + "\n",
        encoding="utf-8",
    )

    lm_rows = [
        {
            "context": (
                f"Passage {i}: Every autumn the migratory birds cross the northern strait "
                f"before winter storms reach harbor {i}, returning home to"
            ),
            "continuation": "Paris" if i % 2 == 0 else "coastal wetlands",
        }
        for i in range(items_per_task)
    ]
    (data_dir / "lambada_multi_lm.jsonl").write_text(
        "\n".join(json.dumps(r) for r in lm_rows) + "\n",
        encoding="utf-8",
    )

    (bundle_dir / "core.yaml").write_text(
        yaml.safe_dump({"icl_tasks": tasks_cfg}, sort_keys=False),
        encoding="utf-8",
    )
    with (bundle_dir / "eval_meta_data.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Eval Task", "Random baseline"])
        for name, base in baselines:
            writer.writerow([name, base])

    return bundle_dir


class _CausalHashMockModel(nn.Module):
    """Fast causal mock `nn.Module` WITHOUT `return_pre_norm_hidden`, `final_norm`, or `lm_head`."""

    def __init__(
        self,
        vocab_size: int,
        *,
        active_vocab: int = 256,
        max_seq_len: int | None = 56,
        boost_token_ids: dict[int, float] | None = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.active_vocab = active_vocab
        self.max_seq_len = max_seq_len
        self.boost_token_ids = dict(boost_token_ids or {})
        g = torch.Generator().manual_seed(777)
        self.table = nn.Parameter(
            torch.randn(active_vocab, active_vocab, generator=g) * 0.45
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # Strictly causal 2-gram lookup `hash(x[t], x[t-1])` into compact `active_vocab` slice,
        # avoiding large 50k GEMMs while exercising full `[B, T, vocab_size]` fallback slicing!
        bsz, seq_len = input_ids.shape
        prev = torch.zeros_like(input_ids)
        prev[:, 1:] = input_ids[:, :-1]
        hashed = (input_ids * 131 + prev * 17) % self.active_vocab
        small_logits = self.table[hashed]
        out = torch.zeros(
            (bsz, seq_len, self.vocab_size),
            dtype=small_logits.dtype,
            device=input_ids.device,
        )
        out[:, :, : self.active_vocab] = small_logits
        for tid, val in self.boost_token_ids.items():
            out[:, :, int(tid)] += float(val)
        return out


def test_core_batched_sparse_head_exact_zero_diff_parity(tmp_path: Path) -> None:
    """Prove exact `0.0` metric parity across `batch_size in {1, 4, 32}` for looped CausalTransformer & mock Module."""
    clear_core_benchmark_cache()
    tok = LLMTokenizer.from_tiktoken("gpt2")
    bundle_dir = _write_synthetic_core_bundle(tmp_path / "bundle", items_per_task=8)

    # 1. Looped (`K=2`) CausalTransformer with small `max_seq_len=64` forcing left-cropping
    torch.manual_seed(2026)
    looped_cfg = LLMModelConfig(
        vocab_size=tok.vocab_size,
        d_model=48,
        n_heads=4,
        n_layers=4,
        n_loops=2,
        d_ff=96,
        ffn_type="relu_sq",
        max_seq_len=64,
        dropout=0.0,
    )
    looped_model = CausalTransformer(looped_cfg).eval()
    assert _supports_sparse_lm_head(looped_model) is True

    uncropped_plan = prepare_core_benchmark(
        tok,
        bundle_dir,
        max_per_task=8,
        max_seq_len=None,
    )
    assert uncropped_plan.max_token_len > 64
    cont_lengths = [
        uncropped_plan.cand_cont_offsets[k + 1] - uncropped_plan.cand_cont_offsets[k]
        for k in range(uncropped_plan.num_candidates)
    ]
    assert max(cont_lengths) > 1

    ref_looped = _evaluate_core_unbatched_reference(
        looped_model,
        tok,
        bundle_dir,
        max_per_task=8,
    )

    for bsz in (1, 4, 32):
        res = evaluate_core_benchmark(
            looped_model,
            tok,
            bundle_dir,
            device="cpu",
            precision="fp32",
            max_per_task=8,
            batch_size=bsz,
            max_batch_tokens=256,
        )
        assert res.results == ref_looped.results
        assert res.centered_results == ref_looped.centered_results
        assert res.random_baselines == ref_looped.random_baselines
        assert res.core_metric == ref_looped.core_metric
        assert res.core_nc_metric == ref_looped.core_metric
        assert res.core_v2_metric == ref_looped.core_metric
        assert res.v2_results == ref_looped.results
        assert res.v2_centered_results == ref_looped.centered_results

    # Passing an uncropped `PreparedCoreBenchmark` auto-crops cleanly to `model.max_seq_len=64`
    res_from_uncropped = evaluate_core_benchmark(
        looped_model,
        tok,
        bundle_dir,
        device="cpu",
        precision="fp32",
        max_per_task=8,
        batch_size=8,
        prepared=uncropped_plan,
    )
    assert res_from_uncropped.results == ref_looped.results
    assert res_from_uncropped.centered_results == ref_looped.centered_results
    assert res_from_uncropped.core_metric == ref_looped.core_metric

    # 2. Custom mock `nn.Module` WITHOUT `return_pre_norm_hidden` (`_extract_logits` fallback)
    paris_toks = {tid: 25.0 for tid in tok.encode(" Paris") + tok.encode("Paris")}
    mock_model = _CausalHashMockModel(
        tok.vocab_size,
        max_seq_len=56,
        boost_token_ids=paris_toks,
    ).eval()
    assert _supports_sparse_lm_head(mock_model) is False

    ref_mock = _evaluate_core_unbatched_reference(
        mock_model,
        tok,
        bundle_dir,
        max_per_task=6,
    )
    assert 0.0 < ref_mock.results["lambada_multi_lm"] < 1.0

    for bsz in (1, 4, 32):
        res_mock = evaluate_core_benchmark(
            mock_model,
            tok,
            bundle_dir,
            device="cpu",
            precision="fp32",
            max_per_task=6,
            batch_size=bsz,
        )
        assert res_mock.results == ref_mock.results
        assert res_mock.centered_results == ref_mock.centered_results
        assert res_mock.random_baselines == ref_mock.random_baselines
        assert res_mock.core_metric == ref_mock.core_metric


def test_core_cache_hit_zero_reparse_and_tmpdir_yaml_invalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify second call does zero JSON/BPE work and modifying `core.yaml` invalidates cache."""
    clear_core_benchmark_cache()
    tok = LLMTokenizer.from_tiktoken("gpt2")
    bundle_dir = _write_synthetic_core_bundle(tmp_path / "cache_bundle", items_per_task=4)
    stub = _CausalHashMockModel(tok.vocab_size, max_seq_len=64).eval()

    json_calls = 0
    orig_json_loads = json.loads

    def _counted_json_loads(*args: Any, **kwargs: Any) -> Any:
        nonlocal json_calls
        json_calls += 1
        return orig_json_loads(*args, **kwargs)

    encode_calls = 0
    orig_encode = tok.encode

    def _counted_encode(*args: Any, **kwargs: Any) -> Any:
        nonlocal encode_calls
        encode_calls += 1
        return orig_encode(*args, **kwargs)

    monkeypatch.setattr(eval_mod.json, "loads", _counted_json_loads)
    monkeypatch.setattr(tok, "encode", _counted_encode)

    res1 = evaluate_core_benchmark(
        stub,
        tok,
        bundle_dir,
        device="cpu",
        precision="fp32",
        max_per_task=4,
        batch_size=8,
    )
    assert json_calls == 12  # 3 tasks * 4 JSONL lines
    assert encode_calls == 3  # 1 batched BPE encode call per task

    # Second call with identical parameters must do ZERO JSON parsing and ZERO BPE encoding
    json_calls = 0
    encode_calls = 0
    res2 = evaluate_core_benchmark(
        stub,
        tok,
        bundle_dir,
        device="cpu",
        precision="fp32",
        max_per_task=4,
        batch_size=16,
    )
    assert json_calls == 0
    assert encode_calls == 0
    assert res2.results == res1.results
    assert res2.core_metric == res1.core_metric

    # Modify `core.yaml` in-place in the same tmpdir (restricting to 1 task) -> must invalidate!
    core_yaml_path = bundle_dir / "core.yaml"
    subset_cfg = {
        "icl_tasks": [
            {
                "label": "arc_multi_mc",
                "dataset_uri": "arc_multi_mc.jsonl",
                "icl_task_type": "multiple_choice",
                "num_fewshot": [3],
                "continuation_delimiter": "\nAnswer: ",
            }
        ]
    }
    core_yaml_path.write_text(yaml.safe_dump(subset_cfg, sort_keys=False), encoding="utf-8")
    st = core_yaml_path.stat()
    os.utime(core_yaml_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))

    res3 = evaluate_core_benchmark(
        stub,
        tok,
        bundle_dir,
        device="cpu",
        precision="fp32",
        max_per_task=4,
        batch_size=8,
    )
    assert json_calls == 4
    assert encode_calls == 1
    assert list(res3.results.keys()) == ["arc_multi_mc"]


def test_corenc_and_corev2_all_three_abcd_formats_and_trainer_logging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `COREnc` + `COREv2` across `commonsense_qa`, `bigbench_language_identification`, & `agi_eval_lsat_ar`."""
    clear_core_benchmark_cache()
    tok = LLMTokenizer.from_tiktoken("gpt2")

    # 1. Unit-test `_extract_semantic_abcd_item` directly on all 3 exact upstream formats
    csqa_item = {
        "query": "Question: Where do penguins swim?\nChoices:\nA. desert\nB. ocean\nC. volcano\nD. attic\nAnswer:",
        "choices": ["A", "B", "C", "D"],
        "gold": 1,
    }
    bbli_item = {
        "query": "Given a sentence, select the correct language among the choices\nSentence: Bonjour tout le monde.\nA. Nepali\nB. Hdi\nC. French\nD. Quechua\nAnswer:",
        "choices": ["A", "B", "C", "D"],
        "gold": 2,
    }
    lsat_item = {
        "query": "Passage: Six violins are scheduled across Monday and Tuesday.\nChoices:\nA.) Monday: Viola\nB.) Monday: Cello\nC.) Monday: Harp\nD.) Monday: Stradivarius\nAnswer:",
        "choices": ["A", "B", "C", "D"],
        "gold": 3,
    }
    assert _extract_semantic_abcd_item(csqa_item) == {
        "query": "Question: Where do penguins swim?",
        "choices": ["desert", "ocean", "volcano", "attic"],
        "gold": 1,
    }
    assert _extract_semantic_abcd_item(bbli_item) == {
        "query": "Given a sentence, select the correct language among the choices\nSentence: Bonjour tout le monde.",
        "choices": ["Nepali", "Hdi", "French", "Quechua"],
        "gold": 2,
    }
    assert _extract_semantic_abcd_item(lsat_item) == {
        "query": "Passage: Six violins are scheduled across Monday and Tuesday.",
        "choices": [
            "Monday: Viola",
            "Monday: Cello",
            "Monday: Harp",
            "Monday: Stradivarius",
        ],
        "gold": 3,
    }

    if LOCAL_EVAL_BUNDLE_DIR.is_dir():
        for rel_uri in (
            "commonsense_reasoning/commonsense_qa.jsonl",
            "language_understanding/bigbench_language_identification.jsonl",
            "symbolic_problem_solving/agi_eval_lsat_ar.jsonl",
        ):
            p = LOCAL_EVAL_BUNDLE_DIR / "eval_data" / rel_uri
            if p.is_file():
                rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                assert all(_extract_semantic_abcd_item(r) is not None for r in rows)

    # 2. Build a 4-task synthetic bundle: 1 clean task (`arc_easy`) + all 3 flawed ABCD formats!
    bundle_dir = tmp_path / "core_v2_bundle"
    data_dir = bundle_dir / "eval_data"
    data_dir.mkdir(parents=True)

    # Across each 4-item ABCD task, gold cycles [0, 1, 2, 3].
    # Controlled model strongly boosts letter "A" (so letter accuracy = 1/4 = 0.25 on all 3 ABCD tasks!)
    # AND strongly boosts each task's semantic gold answer ("platypus", "Danish", "quartet") -> semantic acc = 1.0!
    distractors = ["granite", "locomotive", "cumulus"]
    csqa_rows: list[dict[str, Any]] = []
    bbli_rows: list[dict[str, Any]] = []
    lsat_rows: list[dict[str, Any]] = []
    for idx in range(4):
        c_opts = list(distractors)
        c_opts.insert(idx, "platypus")
        csqa_rows.append(
            {
                "query": (
                    f"Question: Egg-laying mammal #{idx}?\nChoices:\n"
                    f"A. {c_opts[0]}\nB. {c_opts[1]}\nC. {c_opts[2]}\nD. {c_opts[3]}\nAnswer:"
                ),
                "choices": ["A", "B", "C", "D"],
                "gold": idx,
            }
        )

        b_opts = list(distractors)
        b_opts.insert(idx, "Danish")
        bbli_rows.append(
            {
                "query": (
                    f"Identify language #{idx}:\nSentence: Rødgrød med fløde.\n"
                    f"A. {b_opts[0]}\nB. {b_opts[1]}\nC. {b_opts[2]}\nD. {b_opts[3]}\nAnswer:"
                ),
                "choices": ["A", "B", "C", "D"],
                "gold": idx,
            }
        )

        l_opts = list(distractors)
        l_opts.insert(idx, "quartet")
        lsat_rows.append(
            {
                "query": (
                    f"Passage #{idx}: Four musicians perform.\nChoices:\n"
                    f"A.) {l_opts[0]}\nB.) {l_opts[1]}\nC.) {l_opts[2]}\nD.) {l_opts[3]}\nAnswer:"
                ),
                "choices": ["A", "B", "C", "D"],
                "gold": idx,
            }
        )

    arc_rows = [
        {
            "query": f"Question: What is H2O (#{idx})?",
            "choices": ["water", "iron", "helium", "quartz"],
            "gold": 0,
        }
        for idx in range(4)
    ]

    for fname, rows in (
        ("arc_easy.jsonl", arc_rows),
        ("commonsense_qa.jsonl", csqa_rows),
        ("bigbench_language_identification.jsonl", bbli_rows),
        ("agi_eval_lsat_ar.jsonl", lsat_rows),
    ):
        (data_dir / fname).write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )

    (bundle_dir / "core.yaml").write_text(
        yaml.safe_dump(
            {
                "icl_tasks": [
                    {
                        "label": "arc_easy",
                        "dataset_uri": "arc_easy.jsonl",
                        "icl_task_type": "multiple_choice",
                        "num_fewshot": [2],
                        "continuation_delimiter": "\nAnswer: ",
                    },
                    {
                        "label": "commonsense_qa",
                        "dataset_uri": "commonsense_qa.jsonl",
                        "icl_task_type": "multiple_choice",
                        "num_fewshot": [2],
                        "continuation_delimiter": " ",
                    },
                    {
                        "label": "bigbench_language_identification",
                        "dataset_uri": "bigbench_language_identification.jsonl",
                        "icl_task_type": "multiple_choice",
                        "num_fewshot": [2],
                        "continuation_delimiter": " ",
                    },
                    {
                        "label": "agi_eval_lsat_ar",
                        "dataset_uri": "agi_eval_lsat_ar.jsonl",
                        "icl_task_type": "multiple_choice",
                        "num_fewshot": [2],
                        "continuation_delimiter": " ",
                    },
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    with (bundle_dir / "eval_meta_data.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Eval Task", "Random baseline"])
        writer.writerow(["arc_easy", 25.0])
        writer.writerow(["commonsense_qa", 20.0])  # stale 5-choice baseline
        writer.writerow(["bigbench_language_identification", 9.1])  # stale 1/11 baseline
        writer.writerow(["agi_eval_lsat_ar", 20.0])  # stale 5-choice baseline

    boost_map: dict[int, float] = {}
    for tid in tok.encode(" A"):
        boost_map[tid] = 35.0
    for word in ("platypus", "Danish", "quartet", "water"):
        for tid in tok.encode(" " + word) + tok.encode(word):
            boost_map[tid] = 50.0

    controlled_model = _CausalHashMockModel(
        tok.vocab_size,
        max_seq_len=256,
        boost_token_ids=boost_map,
    ).eval()

    res = evaluate_core_benchmark(
        controlled_model,
        tok,
        bundle_dir,
        device="cpu",
        precision="fp32",
        max_per_task=4,
        batch_size=8,
    )

    expected_keys = [
        "arc_easy",
        "commonsense_qa",
        "bigbench_language_identification",
        "agi_eval_lsat_ar",
    ]
    assert list(res.results.keys()) == expected_keys
    assert list(res.centered_results.keys()) == expected_keys
    assert list(res.random_baselines.keys()) == expected_keys
    assert list(res.v2_results.keys()) == expected_keys
    assert list(res.v2_centered_results.keys()) == expected_keys
    assert list(res.v2_random_baselines.keys()) == expected_keys

    # COREnc: 25% letter coin-flip gets +0.0625 on 20% baseline and +0.174917 on 9.1% baseline!
    assert res.results["arc_easy"] == pytest.approx(1.0)
    assert res.results["commonsense_qa"] == pytest.approx(0.25)
    assert res.results["bigbench_language_identification"] == pytest.approx(0.25)
    assert res.results["agi_eval_lsat_ar"] == pytest.approx(0.25)
    assert res.centered_results["commonsense_qa"] == pytest.approx((0.25 - 0.20) / 0.80)
    assert res.centered_results["bigbench_language_identification"] == pytest.approx(
        (0.25 - 0.091) / (1.0 - 0.091)
    )
    assert res.centered_results["agi_eval_lsat_ar"] == pytest.approx((0.25 - 0.20) / 0.80)
    expected_nc = (
        1.0
        + (0.25 - 0.20) / 0.80
        + (0.25 - 0.091) / (1.0 - 0.091)
        + (0.25 - 0.20) / 0.80
    ) / 4.0
    assert res.core_metric == pytest.approx(expected_nc)
    assert res.core_nc_metric == pytest.approx(expected_nc)

    # COREv2: true 25.0% baseline on all 4 tasks + semantic answers -> 1.0 raw & 1.0 centered!
    assert res.v2_random_baselines == {k: 25.0 for k in expected_keys}
    assert res.v2_results == {k: 1.0 for k in expected_keys}
    assert res.v2_centered_results == {k: 1.0 for k in expected_keys}
    assert res.core_v2_metric == pytest.approx(1.0)

    # 3. Verify `LLMTrainer` caches `_prepared_core_benchmark`, logs `COREnc` + `COREv2`, and prints summary!
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir(parents=True)
    docs = ["Water is H2O and the platypus swims near Danish fjords. " * 4] * 16
    train_shard = shard_dir / "shard_00000.parquet"
    val_shard = shard_dir / "shard_06542.parquet"
    for sp in (train_shard, val_shard):
        pq.write_table(pa.table({"text": docs}), sp, row_group_size=8)

    run_dir = tmp_path / "trainer_core_v2_run"
    cfg = PolyglotLLMConfig(
        model=LLMModelConfig(
            vocab_size=tok.vocab_size,
            d_model=32,
            n_heads=4,
            n_layers=2,
            d_ff=64,
            max_seq_len=128,
            dropout=0.0,
        ),
        data=LLMDataConfig(
            data_dir=str(shard_dir),
            extra_data_dirs=[],
            eval_bundle_dir=str(bundle_dir),
            seq_len=32,
            buffer_size=8,
            tokenizer_threads=1,
            tokenizer_batch_size=4,
        ),
        optim=OptimConfig(muon_lr=0.005, adamw_lr=0.0005, warmup_steps=1),
        training=LLMTrainingConfig(
            output_dir=str(run_dir),
            archive_dir=None,
            device="cpu",
            precision="fp32",
            compile=False,
            max_steps=2,
            device_batch_size=2,
            log_every=1,
            eval_every=0,
            save_every=2,
            eval_tokens=64,
            core_every=1,
            core_max_per_task=4,
            sample_every=0,
            canary_prompts=[],
            carnot_monitor_sequences=0,
        ),
    )

    buf = StringIO()
    console = Console(file=buf, force_terminal=False, width=160)
    trainer = LLMTrainer(
        cfg,
        tokenizer=tok,
        train_shards=[train_shard],
        val_shard=val_shard,
        console=console,
    )
    assert trainer._prepared_core_benchmark is None

    prep_calls = 0
    orig_prepare = eval_mod.prepare_core_benchmark

    def _spy_prepare(*args: Any, **kwargs: Any) -> PreparedCoreBenchmark:
        nonlocal prep_calls
        prep_calls += 1
        return orig_prepare(*args, **kwargs)

    monkeypatch.setattr("polyglot.llm.trainer.prepare_core_benchmark", _spy_prepare)
    trainer.train()

    assert prep_calls == 1
    assert isinstance(trainer._prepared_core_benchmark, PreparedCoreBenchmark)

    console_text = buf.getvalue()
    assert "COREv2=" in console_text and "(COREnc=" in console_text

    eval_rows = [
        json.loads(ln)
        for ln in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip() and json.loads(ln).get("type") == "eval"
    ]
    assert [r["step"] for r in eval_rows] == [1, 2]
    for r in eval_rows:
        assert r["core_metric"] == r["core_nc_metric"]
        assert "core_v2_metric" in r
        assert set(r["core_tasks"].keys()) == set(expected_keys)
        assert set(r["core_centered"].keys()) == set(expected_keys)
        assert set(r["core_v2_tasks"].keys()) == set(expected_keys)
        assert set(r["core_v2_centered"].keys()) == set(expected_keys)


def test_cpu_wall_clock_speedup_200_item_synthetic_core(tmp_path: Path) -> None:
    """Benchmark CPU wall-clock speedup (unbatched full-head vs cached batched sparse-head) on 200 items."""
    clear_core_benchmark_cache()
    tok = LLMTokenizer.from_tiktoken("gpt2")
    bundle_dir = tmp_path / "bench_200"
    data_dir = bundle_dir / "eval_data"
    data_dir.mkdir(parents=True)

    # 10 tasks * 20 items = 200 items (6 MC x 4 choices, 2 schema x 2 choices, 2 LM = 600 candidates)
    tasks_cfg: list[dict[str, Any]] = []
    baselines: list[tuple[str, float]] = []

    for t_idx in range(6):
        label = f"mc_task_{t_idx}"
        uri = f"{label}.jsonl"
        tasks_cfg.append(
            {
                "label": label,
                "dataset_uri": uri,
                "icl_task_type": "multiple_choice",
                "num_fewshot": [5],
                "continuation_delimiter": "\nAnswer: ",
            }
        )
        baselines.append((label, 25.0))
        rows = [
            {
                "query": (
                    f"Question {i} (domain {t_idx}): When analyzing complex physical system #{i} "
                    f"under steady boundary conditions and conservation laws, which outcome holds?"
                ),
                "choices": [
                    "energy stays conserved",
                    "entropy spontaneously drops",
                    "momentum vanishes",
                    "mass doubles",
                ],
                "gold": i % 4,
            }
            for i in range(20)
        ]
        (data_dir / uri).write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )

    for t_idx in range(2):
        label = f"schema_task_{t_idx}"
        uri = f"{label}.jsonl"
        tasks_cfg.append(
            {
                "label": label,
                "dataset_uri": uri,
                "icl_task_type": "schema",
                "num_fewshot": [5],
                "continuation_delimiter": " ",
            }
        )
        baselines.append((label, 50.0))
        rows = [
            {
                "context_options": [
                    f"In chapter {t_idx} scene {i}, the courier handed the parcel to the mayor because the courier",
                    f"In chapter {t_idx} scene {i}, the courier handed the parcel to the mayor because the mayor",
                ],
                "continuation": "had completed the delivery route.",
                "gold": i % 2,
            }
            for i in range(20)
        ]
        (data_dir / uri).write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )

    for t_idx in range(2):
        label = f"lm_task_{t_idx}"
        uri = f"{label}.jsonl"
        tasks_cfg.append(
            {
                "label": label,
                "dataset_uri": uri,
                "icl_task_type": "language_modeling",
                "num_fewshot": [5],
                "continuation_delimiter": " ",
            }
        )
        baselines.append((label, 0.0))
        rows = [
            {
                "context": (
                    f"Observation {t_idx}-{i}: Across historical astronomical surveys of constellation "
                    f"sector {i}, observers consistently recorded the brightest star near"
                ),
                "continuation": " the horizon",
            }
            for i in range(20)
        ]
        (data_dir / uri).write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )

    (bundle_dir / "core.yaml").write_text(
        yaml.safe_dump({"icl_tasks": tasks_cfg}, sort_keys=False),
        encoding="utf-8",
    )
    with (bundle_dir / "eval_meta_data.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Eval Task", "Random baseline"])
        for name, base in baselines:
            writer.writerow([name, base])

    torch.manual_seed(99)
    model = CausalTransformer(
        LLMModelConfig(
            vocab_size=tok.vocab_size,
            d_model=48,
            n_heads=4,
            n_layers=2,
            d_ff=96,
            max_seq_len=256,
            dropout=0.0,
        )
    ).eval()

    with torch.no_grad():
        _ = model(torch.zeros((1, 8), dtype=torch.long), return_pre_norm_hidden=True)

    t0_ref = time.perf_counter()
    ref_res = _evaluate_core_unbatched_reference(
        model,
        tok,
        bundle_dir,
        max_per_task=20,
    )
    ref_sec = time.perf_counter() - t0_ref

    clear_core_benchmark_cache()
    t0_cold = time.perf_counter()
    cold_res = evaluate_core_benchmark(
        model,
        tok,
        bundle_dir,
        device="cpu",
        precision="fp32",
        max_per_task=20,
        batch_size=32,
    )
    cold_sec = time.perf_counter() - t0_cold

    t0_warm = time.perf_counter()
    warm_res = evaluate_core_benchmark(
        model,
        tok,
        bundle_dir,
        device="cpu",
        precision="fp32",
        max_per_task=20,
        batch_size=32,
    )
    warm_sec = time.perf_counter() - t0_warm

    assert cold_res.results == ref_res.results
    assert warm_res.results == ref_res.results
    assert cold_res.centered_results == ref_res.centered_results
    assert warm_res.centered_results == ref_res.centered_results
    assert cold_res.core_metric == ref_res.core_metric
    assert warm_res.core_metric == ref_res.core_metric

    speedup_warm = ref_sec / max(1e-6, warm_sec)
    speedup_cold = ref_sec / max(1e-6, cold_sec)
    print(
        f"\n[200-item CPU CORE Benchmark] unbatched_full_head={ref_sec:.3f}s | "
        f"cold_batched_sparse={cold_sec:.3f}s ({speedup_cold:.2f}x) | "
        f"cached_batched_sparse={warm_sec:.3f}s ({speedup_warm:.2f}x)"
    )
    assert speedup_warm > 2.0
