"""CPU unit tests for Polyglot's Causal LLM tokenizer, ClimbMix data, BPB/CORE eval, and SFT."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from polyglot.llm.config import LLMModelConfig
from polyglot.llm.data import (
    BOSBestFitStream,
    CLIMBMIX_VAL_SHARD_INDEX,
    build_fixed_eval_batches,
    discover_climbmix_shards,
    download_climbmix_shards,
)
from polyglot.llm.eval import (
    CoreEvalResult,
    LossBPBResult,
    evaluate_canary_completions,
    evaluate_core_benchmark,
    evaluate_nll_and_bpb,
)
from polyglot.llm.sft import (
    ARC,
    BOSBestFitPadSFTStream,
    GSM8K,
    HubDataset,
    MMLU,
    SmolTalk,
    Task,
    TaskMixture,
    load_hub_dataset,
    render_mc,
)
from polyglot.llm.tokenizer import LLMTokenizer, SPECIAL_TOKENS
from polyglot.model.causal import CausalTransformer

LOCAL_TOKENIZER_DIR = Path("/home/th/m/trio/triowork/tokenizer")
LOCAL_CLIMBMIX_DIR = Path("/home/th/m/trio/triowork/base_data_climbmix")
LOCAL_EVAL_BUNDLE_DIR = Path("/home/th/m/trio/triowork/eval_bundle")


def _write_parquet_shard(path: Path, row_groups: list[list[str]]) -> Path:
    """Write a multi-row-group `text` parquet file for deterministic offline data tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([("text", pa.string())])
    with pq.ParquetWriter(path, schema) as writer:
        for docs in row_groups:
            tbl = pa.Table.from_pydict({"text": docs}, schema=schema)
            writer.write_table(tbl)
    return path


class _ScaledLogitModel(nn.Module):
    """Lightweight deterministic causal stub with controllable logit scale for `T*` calibration tests."""

    def __init__(
        self,
        vocab_size: int,
        *,
        scale: float = 1.0,
        max_seq_len: int | None = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.scale = scale
        self.max_seq_len = max_seq_len
        g = torch.Generator().manual_seed(12345)
        self.table = nn.Parameter(torch.randn(vocab_size, vocab_size, generator=g) * 0.6)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.table[input_ids % self.vocab_size] * self.scale


# ---------------------------------------------------------------------------
# 1. Tokenizer & Exact Token-Byte Accounting Tests
# ---------------------------------------------------------------------------


def test_gpt2_tiktoken_bytes_and_conversation_masking(tmp_path: Path) -> None:
    tok = LLMTokenizer.from_tiktoken("gpt2")
    assert tok.vocab_size == 50_257
    assert tok.bos_token_id == 50_256
    assert tok.encode_special("<|endoftext|>") == 50_256
    assert tok.metadata()["vocab_size"] == 50_257

    # Single & batch encoding parity
    sample = "Polyglot causal LLM: rødgrød med fløde 123!"
    ids_single = tok.encode(sample, prepend_bos=True)
    ids_batch = tok.encode([sample, "Second doc"], prepend_bos=True, num_threads=2)
    assert ids_single[0] == tok.bos_token_id
    assert ids_batch[0] == ids_single
    assert tok.decode(ids_single[1:]) == sample

    # Save & reload via from_directory
    tok.save(tmp_path / "saved_tok")
    reloaded = LLMTokenizer.from_directory(tmp_path / "saved_tok")
    assert reloaded.vocab_size == tok.vocab_size
    assert reloaded.bos_token_id == tok.bos_token_id

    # Critical commit 2ce972a verification: standalone continuation/high-byte BPE tokens
    # must have raw byte length (1..2 bytes), NEVER 3-byte U+FFFD UTF-8 replacement length!
    tb = tok.compute_token_bytes(device="cpu")
    assert tb.dtype == torch.int32
    assert tb.shape == (tok.vocab_size,)
    assert int(tb[tok.bos_token_id].item()) == 0
    assert int((tb == 0).sum().item()) == 1  # only <|endoftext|> on base gpt2

    utf8_corrupted_diffs = 0
    for tid in range(tok.vocab_size):
        if tid == tok.bos_token_id:
            continue
        raw_b = tok.decode_single_token_bytes(tid)
        assert int(tb[tid].item()) == len(raw_b)
        utf8_len = len(tok.decode([tid]).encode("utf-8"))
        if len(raw_b) != utf8_len:
            utf8_corrupted_diffs += 1
    assert utf8_corrupted_diffs > 100

    # Chat-augmented tiktoken conversation rendering + tool-call masking
    chat_tok = LLMTokenizer.from_tiktoken("gpt2", add_chat_special_tokens=True)
    assert all(st in chat_tok.special_tokens_set for st in SPECIAL_TOKENS)
    chat_tb = chat_tok.compute_token_bytes()
    for st in SPECIAL_TOKENS:
        assert int(chat_tb[chat_tok.encode_special(st)].item()) == 0

    conv = {
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Compute 6 * 7."},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Let us check: "},
                    {"type": "python", "text": "6*7"},
                    {"type": "python_output", "text": "42"},
                    {"type": "text", "text": " -> 42"},
                ],
            },
        ]
    }
    ids, mask = chat_tok.render_conversation(conv)
    assert len(ids) == len(mask)
    assert ids[0] == chat_tok.bos_token_id
    assert mask[0] == 0
    assert ids[-1] == chat_tok.encode_special("<|assistant_end|>")
    assert mask[-1] == 1

    # Verify unsupervised vs supervised spans
    py_start = chat_tok.encode_special("<|python_start|>")
    py_end = chat_tok.encode_special("<|python_end|>")
    out_start = chat_tok.encode_special("<|output_start|>")
    out_end = chat_tok.encode_special("<|output_end|>")
    asst_start = chat_tok.encode_special("<|assistant_start|>")

    assert mask[ids.index(asst_start)] == 0
    assert mask[ids.index(py_start)] == 1
    assert mask[ids.index(py_end)] == 1
    out_s_pos = ids.index(out_start)
    out_e_pos = ids.index(out_end)
    assert all(m == 0 for m in mask[out_s_pos : out_e_pos + 1])


@pytest.mark.skipif(not LOCAL_TOKENIZER_DIR.is_dir(), reason="Local 32k tokenizer not cached")
def test_local_32k_rustbpe_tokenizer() -> None:
    tok = LLMTokenizer.from_directory(LOCAL_TOKENIZER_DIR)
    assert tok.vocab_size == 32_768
    assert tok.bos_token_id == tok.encode_special("<|bos|>")
    for st in SPECIAL_TOKENS:
        assert st in tok.special_tokens_set

    tb = tok.compute_token_bytes()
    assert tb.shape == (32_768,)
    assert tb.dtype == torch.int32
    assert int((tb == 0).sum().item()) == len(SPECIAL_TOKENS)

    # Confirm exact fix vs UTF-8 round-trip corruption on the 32k ClimbMix vocabulary
    diffs = sum(
        1
        for tid in range(tok.vocab_size)
        if int(tb[tid].item()) > 0
        and int(tb[tid].item()) != len(tok.decode([tid]).encode("utf-8"))
    )
    assert diffs >= 190


# ---------------------------------------------------------------------------
# 2. ClimbMix Parquet Discovery, Best-Fit Stream, Resume & Fixed Eval Batches
# ---------------------------------------------------------------------------


def test_climbmix_discovery_packing_resume_and_fixed_batches(tmp_path: Path) -> None:
    tok = LLMTokenizer.from_tiktoken("gpt2")

    primary_dir = tmp_path / "primary"
    extra_dir = tmp_path / "extra"
    _write_parquet_shard(
        primary_dir / "shard_00000.parquet",
        [
            [f"Primary shard0 rg0 doc {i}: " + ("alpha beta " * (i + 3)) for i in range(12)],
            [f"Primary shard0 rg1 doc {i}: " + ("gamma delta " * (i + 2)) for i in range(12)],
        ],
    )
    # Duplicate shard_00000 in extra_dir (must prefer primary_dir!) + shard_00001 + val shard_06542 + .tmp
    _write_parquet_shard(extra_dir / "shard_00000.parquet", [["Shadowed duplicate"]])
    _write_parquet_shard(
        extra_dir / "shard_00001.parquet",
        [
            [f"Extra shard1 rg0 doc {i}: " + ("epsilon zeta " * (i + 4)) for i in range(12)],
            [f"Extra shard1 rg1 doc {i}: " + ("eta theta " * (i + 2)) for i in range(12)],
        ],
    )
    _write_parquet_shard(
        extra_dir / f"shard_{CLIMBMIX_VAL_SHARD_INDEX:05d}.parquet",
        [[f"Validation doc {i}: " + ("omega sigma " * 6) for i in range(16)]],
    )
    (primary_dir / "shard_00099.parquet.tmp").write_bytes(b"partial")

    train_shards, val_shard = discover_climbmix_shards(primary_dir, [str(extra_dir)])
    assert [p.name for p in train_shards] == ["shard_00000.parquet", "shard_00001.parquet"]
    assert train_shards[0].parent == primary_dir
    assert val_shard.name == f"shard_{CLIMBMIX_VAL_SHARD_INDEX:05d}.parquet"

    # download_climbmix_shards should resolve existing shards across target_dir + existing_dirs offline
    resolved = download_climbmix_shards(
        2,
        primary_dir,
        existing_dirs=[extra_dir],
        include_val_shard=True,
    )
    assert len(resolved) == 3
    assert resolved[-1].name == f"shard_{CLIMBMIX_VAL_SHARD_INDEX:05d}.parquet"

    # BOSBestFitStream packing & state resume
    stream = BOSBestFitStream(
        train_shards,
        tok,
        batch_size=4,
        seq_len=32,
        device="cpu",
        buffer_size=16,
        tokenizer_threads=2,
        tokenizer_batch_size=8,
    )
    x1, y1, st1 = next(stream)
    x2, y2, st2 = next(stream)
    assert x1.shape == (4, 32)
    assert y1.shape == (4, 32)
    assert x1.dtype == torch.long and y1.dtype == torch.long
    # Non-aliasing guarantee between consecutive batches
    assert not torch.equal(x1, x2)
    # Every row begins with BOS and targets shift inputs by 1 with 100% utilization
    assert torch.all(x1[:, 0] == tok.bos_token_id)
    assert torch.all(x2[:, 0] == tok.bos_token_id)
    assert torch.equal(x1[:, 1:], y1[:, :-1])
    assert torch.all(y1 >= 0)
    assert set(st1.keys()) == {"pq_idx", "rg_idx", "epoch"}

    # Explicit resume at shard 1, rg 1, epoch 3
    resumed = BOSBestFitStream(
        train_shards,
        tok,
        batch_size=2,
        seq_len=24,
        device="cpu",
        buffer_size=8,
        tokenizer_batch_size=4,
        resume_state={"pq_idx": 1, "rg_idx": 1, "epoch": 3},
    )
    xr, yr, str_state = next(resumed)
    assert xr.shape == (2, 24)
    assert torch.all(xr[:, 0] == tok.bos_token_id)
    assert torch.equal(xr[:, 1:], yr[:, :-1])
    assert str_state["epoch"] >= 3

    # Deterministic build_fixed_eval_batches (seed=0 vs seed>0)
    val_b1 = build_fixed_eval_batches(
        [val_shard],
        tok,
        num_sequences=5,
        seq_len=32,
        batch_size=2,
        seed=0,
        buffer_size=16,
    )
    val_b2 = build_fixed_eval_batches(
        [val_shard],
        tok,
        num_sequences=5,
        seq_len=32,
        batch_size=2,
        seed=0,
        buffer_size=16,
    )
    assert [x.shape for x, _ in val_b1] == [(2, 32), (2, 32), (1, 32)]
    for (xa, ya), (xb, yb) in zip(val_b1, val_b2):
        assert torch.equal(xa, xb)
        assert torch.equal(ya, yb)
        assert torch.all(xa[:, 0] == tok.bos_token_id)

    mon_a = build_fixed_eval_batches(
        train_shards,
        tok,
        num_sequences=4,
        seq_len=32,
        batch_size=4,
        seed=7961,
        buffer_size=8,
    )
    mon_b = build_fixed_eval_batches(
        train_shards,
        tok,
        num_sequences=4,
        seq_len=32,
        batch_size=4,
        seed=7961,
        buffer_size=8,
    )
    assert torch.equal(mon_a[0][0], mon_b[0][0])


@pytest.mark.skipif(not LOCAL_CLIMBMIX_DIR.is_dir(), reason="Local ClimbMix shards not cached")
def test_local_climbmix_shards_discovery_and_stream() -> None:
    tok = (
        LLMTokenizer.from_directory(LOCAL_TOKENIZER_DIR)
        if LOCAL_TOKENIZER_DIR.is_dir()
        else LLMTokenizer.from_tiktoken("gpt2")
    )
    train_shards, val_shard = discover_climbmix_shards(LOCAL_CLIMBMIX_DIR)
    assert len(train_shards) >= 10
    assert val_shard.name == "shard_06542.parquet"
    assert all(p.name != "shard_06542.parquet" for p in train_shards)

    batches = build_fixed_eval_batches(
        [val_shard],
        tok,
        num_sequences=4,
        seq_len=64,
        batch_size=2,
        seed=0,
        buffer_size=64,
    )
    assert len(batches) == 2
    assert batches[0][0].shape == (2, 64)
    assert torch.all(batches[0][0][:, 0] == tok.bos_token_id)


# ---------------------------------------------------------------------------
# 3. NLL / BPB / T* Calibration, CORE Benchmark & Canary Completion Tests
# ---------------------------------------------------------------------------


def test_evaluate_nll_bpb_exact_math_and_temperature_calibration() -> None:
    vocab_size = 64
    bos_id = 63
    # Token 0..62 have 1..4 bytes; token 63 (<|bos|>) has 0 bytes
    token_bytes = torch.tensor(
        [((i % 4) + 1) if i < bos_id else 0 for i in range(vocab_size)],
        dtype=torch.int32,
    )

    # Over-confident model (`scale=3.2` -> optimal post-hoc T* > 1.0)
    model = _ScaledLogitModel(vocab_size, scale=3.2)
    x = torch.tensor([[bos_id, 5, 10, 15, 20, 25], [bos_id, 3, 7, 11, 19, 23]], dtype=torch.long)
    # Include both a 0-byte special token (`bos_id`) and an ignored padding target (`-1`)
    y = torch.tensor([[5, 10, 15, bos_id, 25, -1], [3, 7, bos_id, 19, -1, -1]], dtype=torch.long)

    res: LossBPBResult = evaluate_nll_and_bpb(
        model,
        [(x, y)],
        token_bytes,
        device=torch.device("cpu"),
        precision="fp32",
        fit_temperature=True,
    )

    # Verify exact analytical NLL and BPB
    with torch.no_grad():
        logits = model(x).float()
        per_tok = F.cross_entropy(
            logits.reshape(-1, vocab_size),
            y.reshape(-1),
            ignore_index=-1,
            reduction="none",
        )
        flat_y = y.reshape(-1)
        valid = flat_y >= 0
        expected_tokens = int(valid.sum().item())
        expected_nll = float(per_tok[valid].sum().item()) / expected_tokens

        valid_bytes = token_bytes[flat_y[valid]].to(torch.int64)
        counted = valid_bytes > 0
        expected_bytes = int(valid_bytes.sum().item())
        expected_bpb = float(per_tok[valid][counted].sum().item()) / (math.log(2.0) * expected_bytes)

    assert res.total_tokens == expected_tokens == 9
    assert res.total_bytes == expected_bytes
    assert math.isclose(res.nll, expected_nll, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(res.bpb, expected_bpb, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(res.perplexity, math.exp(min(20.0, expected_nll)), rel_tol=1e-6)

    assert res.t_star is not None
    assert res.nll_at_t_star is not None
    assert res.bpb_at_t_star is not None
    assert 0.70 <= res.t_star <= 1.50
    assert res.nll_at_t_star <= res.nll + 1e-6
    assert res.nll_at_t_star < res.nll  # over-confident scale=3.2 strictly improves for T* > 1


@pytest.mark.skipif(not LOCAL_EVAL_BUNDLE_DIR.is_dir(), reason="Local CORE eval_bundle not cached")
def test_evaluate_core_benchmark_and_small_context_truncation_safety() -> None:
    tok = (
        LLMTokenizer.from_directory(LOCAL_TOKENIZER_DIR)
        if LOCAL_TOKENIZER_DIR.is_dir()
        else LLMTokenizer.from_tiktoken("gpt2")
    )
    # Build a real tiny CausalTransformer with small max_seq_len=256 to exercise left-cropping
    # across 10-shot multiple_choice, 0-shot schema, and 10-shot language_modeling tasks!
    cfg = LLMModelConfig(
        vocab_size=tok.vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        max_seq_len=256,
    )
    model = CausalTransformer(cfg)

    subset_tasks = {"copa", "arc_easy", "winograd", "jeopardy", "lambada_openai"}
    core_res: CoreEvalResult = evaluate_core_benchmark(
        model,
        tok,
        LOCAL_EVAL_BUNDLE_DIR,
        device=torch.device("cpu"),
        precision="fp32",
        max_per_task=4,
        task_filter=subset_tasks,
    )
    assert set(core_res.results.keys()) == subset_tasks
    assert set(core_res.centered_results.keys()) == subset_tasks
    assert core_res.max_per_task == 4
    for label in subset_tasks:
        acc = core_res.results[label]
        base = core_res.random_baselines[label]
        expected_centered = (acc - 0.01 * base) / (1.0 - 0.01 * base)
        assert 0.0 <= acc <= 1.0
        assert math.isclose(core_res.centered_results[label], expected_centered, abs_tol=1e-6)
    expected_mean = sum(core_res.centered_results.values()) / len(subset_tasks)
    assert math.isclose(core_res.core_metric, expected_mean, abs_tol=1e-6)

    # Extreme tiny context (max_seq_len=16, shorter than some answer continuations!) must clamp
    # start_idx >= 1 without AssertionError or empty-slice NaNs.
    tiny_stub = _ScaledLogitModel(tok.vocab_size, max_seq_len=16)
    tiny_res = evaluate_core_benchmark(
        tiny_stub,
        tok,
        LOCAL_EVAL_BUNDLE_DIR,
        device=torch.device("cpu"),
        precision="fp32",
        max_per_task=4,
        task_filter={"jeopardy", "arc_easy", "winograd"},
    )
    assert math.isfinite(tiny_res.core_metric)


def test_evaluate_canary_completions_scoring_and_causal_transformer() -> None:
    tok = LLMTokenizer.from_tiktoken("gpt2")
    paris_ids = tok.encode(" Paris")
    wrong_ids = tok.encode(" warm")

    class _MockCanaryModel:
        def generate_batch(
            self,
            prompts: list[list[int]],
            *,
            max_new_tokens: int = 24,
            temperature: float = 0.0,
            eos_id: int | None = None,
        ) -> list[list[int]]:
            assert temperature == 0.0
            assert eos_id == tok.bos_token_id
            out: list[list[int]] = []
            for p in prompts:
                assert p[0] == tok.bos_token_id
                decoded_prompt = tok.decode(p[1:])
                if "France" in decoded_prompt:
                    out.append([*p, *paris_ids[:max_new_tokens]])
                else:
                    out.append([*p, *wrong_ids[:max_new_tokens]])
            return out

    canaries = [
        {
            "id": "fact_paris",
            "category": "Factual",
            "prompt": "The capital of France is",
            "expected": ["paris"],  # verify case-insensitive match
        },
        {
            "id": "lexical_hot",
            "category": "Lexical",
            "prompt": "The opposite of hot is",
            "expected": ["cold"],
        },
    ]
    report = evaluate_canary_completions(
        _MockCanaryModel(),
        tok,
        canaries,
        max_new_tokens=8,
        device=torch.device("cpu"),
        precision="fp32",
    )
    assert report["passed_count"] == 1
    assert report["total_count"] == 2
    assert report["mastery_pct"] == 50.0
    assert report["category_scores"] == {"Factual": 100.0, "Lexical": 0.0}
    s0 = report["samples"][0]
    assert s0["passed"] is True
    assert s0["completion"] == "Paris"
    assert "<|endoftext|>" not in s0["full_text"]
    assert s0["full_text"].startswith("The capital of France is")

    # Also verify direct integration with real CausalTransformer
    tiny_model = CausalTransformer(
        LLMModelConfig(
            vocab_size=tok.vocab_size,
            d_model=32,
            n_heads=4,
            n_layers=2,
            d_ff=64,
            max_seq_len=64,
        )
    )
    live_report = evaluate_canary_completions(
        tiny_model,
        tok,
        canaries[:1],
        max_new_tokens=4,
        device=torch.device("cpu"),
        precision="fp32",
    )
    assert live_report["total_count"] == 1
    assert isinstance(live_report["samples"][0]["completion"], str)


# ---------------------------------------------------------------------------
# 4. Pure-PyArrow SFT Tasks, Mixture & Best-Fit-Pad Stream Tests
# ---------------------------------------------------------------------------


def test_pure_pyarrow_sft_tasks_and_bestfit_pad_stream(tmp_path: Path) -> None:
    tok = LLMTokenizer.from_tiktoken("gpt2", add_chat_special_tokens=True)
    cache_dir = tmp_path / "sft_cache"

    # Stage real local parquet splits for SmolTalk, MMLU (auxiliary_train), GSM8K, and ARC
    smol_dir = cache_dir / "HuggingFaceTB--smol-smoltalk" / "default" / "train"
    smol_dir.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "messages": [
                        {"role": "system", "content": "Helpful assistant."},
                        {"role": "user", "content": f"Hello {i}"},
                        {"role": "assistant", "content": f"Hi back {i}!"},
                    ]
                }
                for i in range(6)
            ]
        ),
        smol_dir / "00000.parquet",
    )

    mmlu_dir = cache_dir / "cais--mmlu" / "auxiliary_train" / "train"
    mmlu_dir.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "train": {
                        "question": f"What is {i} + 1?",
                        "choices": [str(i), str(i + 1), str(i + 2), str(i + 3)],
                        "answer": 1,
                        "subject": "elementary_mathematics",
                    }
                }
                for i in range(4)
            ]
        ),
        mmlu_dir / "00000.parquet",
    )

    gsm_dir = cache_dir / "openai--gsm8k" / "main" / "train"
    gsm_dir.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "question": "Weng earns $12/hr for 50 min. How much?",
                    "answer": "Rate is <<12/60=0.2>>0.2/min, so <<0.2*50=10>>10.\n#### 10",
                },
                {
                    "question": "3 apples + 4 apples?",
                    "answer": "Total <<3+4=7>>7.\n#### 7",
                },
            ]
        ),
        gsm_dir / "00000.parquet",
    )

    arc_dir = cache_dir / "allenai--ai2_arc" / "ARC-Easy" / "train"
    arc_dir.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "question": "Which planet is closest to the Sun?",
                    "choices": {
                        "text": ["Mercury", "Venus", "Earth", "Mars"],
                        "label": ["A", "B", "C", "D"],
                    },
                    "answerKey": "A",
                }
            ]
        ),
        arc_dir / "00000.parquet",
    )

    # Verify load_hub_dataset & Task subclasses
    hub_ds = load_hub_dataset("HuggingFaceTB/smol-smoltalk", "default", "train", cache_dir=cache_dir)
    assert isinstance(hub_ds, HubDataset)
    assert len(hub_ds) == 6

    smol = SmolTalk(split="train", cache_dir=cache_dir, start=1, stop=5)
    assert len(smol) == 4
    mmlu = MMLU(subset="auxiliary_train", split="train", cache_dir=cache_dir)
    assert len(mmlu) == 4
    assert "=B\n" in mmlu[0]["messages"][0]["content"]
    assert mmlu.evaluate(mmlu[0], "B") is True

    gsm = GSM8K(subset="main", split="train", cache_dir=cache_dir)
    assert len(gsm) == 2
    weng_ex = next(
        gsm[i] for i in range(len(gsm)) if "Weng" in gsm[i]["messages"][0]["content"]
    )
    part_types = [p["type"] for p in weng_ex["messages"][1]["content"]]
    assert "python" in part_types and "python_output" in part_types
    assert gsm.evaluate(weng_ex, "Reasoning...\n#### 10") == 1
    assert gsm.evaluate(weng_ex, "Wrong\n#### 99") == 0

    arc = ARC(subset="ARC-Easy", split="train", cache_dir=cache_dir)
    assert len(arc) == 1
    assert render_mc("Q?", ("A", "B"), ("opt1", "opt2")).endswith(
        "Respond only with the letter of the correct answer."
    )

    mixture = TaskMixture([smol, mmlu, gsm, arc])
    assert len(mixture) == len(smol) + len(mmlu) + len(gsm) + len(arc)

    # Verify BOSBestFitPadSFTStream zero-cropping invariant & -1 target masking
    class _SyntheticConvTask(Task):
        def __init__(self) -> None:
            super().__init__()
            self._convs: list[dict[str, Any]] = [
                {
                    "messages": [
                        {"role": "user", "content": f"Question number {i}"},
                        {"role": "assistant", "content": f"UniqueAnswer_{i}"},
                    ]
                }
                for i in range(6)
            ]

        @property
        def eval_type(self) -> str:
            return "generative"

        def num_examples(self) -> int:
            return len(self._convs)

        def get_example(self, index: int) -> dict[str, Any]:
            return self._convs[index]

    synth_task = _SyntheticConvTask()
    expected_supervised_per_conv = [
        [tid for tid, m in zip(*tok.render_conversation(synth_task[i])) if m == 1]
        for i in range(len(synth_task))
    ]

    sft_stream = BOSBestFitPadSFTStream(
        synth_task,
        tok,
        batch_size=2,
        seq_len=48,
        device="cpu",
        buffer_size=6,
    )
    sx, sy, sst = next(sft_stream)
    assert sx.shape == (2, 48)
    assert sy.shape == (2, 48)
    assert sx.dtype == torch.long and sy.dtype == torch.long
    assert torch.all(sx[:, 0] == tok.bos_token_id)
    assert (sy == -1).any()  # user prompts + right-padding are masked with -1
    assert (sy >= 0).any()  # assistant completions are supervised
    assert sst["consumed"] > 0

    # Every supervised span ending at <|assistant_end|> must match one full uncropped conversation!
    asst_end_id = tok.encode_special("<|assistant_end|>")
    current_span: list[int] = []
    matched_spans = 0
    for row_targets in sy.tolist():
        for tid in row_targets:
            if tid >= 0:
                current_span.append(tid)
                if tid == asst_end_id:
                    assert current_span in expected_supervised_per_conv
                    current_span = []
                    matched_spans += 1
        assert current_span == []  # zero mid-conversation cropping at row end!
    assert matched_spans >= 2

    # Ensure evaluate_nll_and_bpb handles SFT batches (-1 masked targets + 0-byte <|assistant_end|>)
    stub_model = _ScaledLogitModel(tok.vocab_size)
    sft_eval = evaluate_nll_and_bpb(
        stub_model,
        [(sx, sy)],
        tok.compute_token_bytes(),
        device="cpu",
        precision="fp32",
    )
    assert sft_eval.total_tokens == int((sy >= 0).sum().item())
    assert sft_eval.bpb > 0.0 and math.isfinite(sft_eval.bpb)

    # Verify SFT stream resume_state round-trip
    resumed_sft = BOSBestFitPadSFTStream(
        synth_task,
        tok,
        batch_size=2,
        seq_len=48,
        device="cpu",
        buffer_size=6,
        resume_state=sst,
    )
    rx, ry, rst = next(resumed_sft)
    assert rx.shape == (2, 48) and ry.shape == (2, 48)
    assert rst["consumed"] > sst["consumed"]


def test_canary_forward_only_fallback_and_underconfident_temperature() -> None:
    tok = LLMTokenizer.from_tiktoken("gpt2")

    # Raw GPT-2 render_conversation fallback (no chat special tokens registered)
    raw_ids, raw_mask = tok.render_conversation(
        {
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ]
        }
    )
    assert len(raw_ids) == len(raw_mask)
    assert raw_ids[0] == tok.bos_token_id and raw_mask[0] == 0
    assert any(m == 1 for m in raw_mask)

    # Forward-only model (no .generate or .generate_batch) fallback in evaluate_canary_completions
    stub = _ScaledLogitModel(vocab_size=256, scale=0.35, max_seq_len=32)

    class _ClampVocabForwardOnly(nn.Module):
        def __init__(self, inner: nn.Module, vocab_size: int, max_seq_len: int) -> None:
            super().__init__()
            self.inner = inner
            self.vocab_size = vocab_size
            self.max_seq_len = max_seq_len

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            base = self.inner(input_ids % 256)
            out = torch.zeros(
                (input_ids.size(0), input_ids.size(1), self.vocab_size),
                dtype=base.dtype,
            )
            out[..., :256] = base
            return out

    fwd_only = _ClampVocabForwardOnly(stub, tok.vocab_size, max_seq_len=32)
    rep = evaluate_canary_completions(
        fwd_only,
        tok,
        [{"id": "p0", "category": "General", "prompt": "Hello", "expected": ["unlikely_xyz"]}],
        max_new_tokens=3,
        device="cpu",
        precision="fp32",
    )
    assert rep["total_count"] == 1
    assert rep["passed_count"] == 0

    # Under-confident logits (`scale=0.25`) -> T* < 1.0 in [0.70, 1.50] with nll_at_t_star <= nll
    tb = torch.ones(256, dtype=torch.int32)
    tb[255] = 0
    x = torch.arange(0, 64, dtype=torch.long).view(4, 16)
    y = ((x + 1) % 255).contiguous()
    res = evaluate_nll_and_bpb(
        stub,
        [(x, y)],
        tb,
        device="cpu",
        precision="fp32",
        fit_temperature=True,
    )
    assert res.t_star is not None and res.nll_at_t_star is not None
    assert 0.70 <= res.t_star <= 1.50
    assert res.nll_at_t_star <= res.nll + 1e-6



def test_crop_to_max_seq_len_preserves_bos_attention_sink_and_answer_span() -> None:
    from polyglot.llm.eval import _crop_to_max_seq_len

    bos = 32767
    # Original sequence length 10 > max_seq_len 6, with answer tokens [901, 902] at indices [8:10]
    seq = [bos, 10, 20, 30, 40, 50, 60, 70, 901, 902]
    cropped, starts, ends = _crop_to_max_seq_len([seq], [8], [10], max_seq_len=6, bos_token_id=bos)
    assert cropped == [[bos, 50, 60, 70, 901, 902]]
    assert starts == [4] and ends == [6]
    assert cropped[0][starts[0] : ends[0]] == [901, 902]


def test_canonical_canary_v2_first_clause_and_distractor_scoring() -> None:
    """Verify all 16 canonical base-model canaries reject drifting multi-sentence false positives."""
    from polyglot.llm.config import default_llm_canaries
    from polyglot.llm.reporting import score_canary_spec

    specs = {s["id"]: s for s in default_llm_canaries()}
    assert len(specs) == 16

    cases: list[tuple[str, list[str], list[str]]] = [
        (
            "temporal_friday",
            [
                "Sunday.",
                "Sunday, since today is Saturday.",
                "Sunday. If tomorrow is Sunday, then tomorrow will be Sunday.",
            ],
            [
                "Saturday. If today is Friday, then tomorrow will be Saturday. If today is Sunday, then tomorrow will be Sunday.",
                "Saturday. If tomorrow is Saturday, then tomorrow will be Sunday.",
                "Monday. If yesterday was Saturday, then tomorrow will be Sunday.",
                "Friday. If tomorrow is Saturday, then Friday will be Sunday.",
                "Saturday or Sunday.",
            ],
        ),
        (
            "fact_paris",
            [
                "Paris.",
                "Paris, and the capital of the United States is Washington, D.C.",
                "the city of Paris, which is located in northern France.",
            ],
            [
                "the capital of the French Empire. The capital is located in the city of Paris.",
                "the capital of the French Empire, which is located in the heart of the city of Paris.",
                "Lyon. Paris is another major city.",
            ],
        ),
        (
            "fact_gold",
            [
                "Au. It is a soft, malleable metal.",
                "Au (from Latin aurum).",
            ],
            [
                "gold. It is a chemical element with the symbol Au and atomic number 79.",
                "gold, which is a chemical element with symbol Au.",
                "au.",
                "Ag, whereas gold is Au.",
            ],
        ),
        (
            "lexical_hot",
            [
                "cold. The body temperature of a person is usually measured in degrees Celsius.",
                "cool.",
            ],
            [
                "hot. Hot is hot. Hot is cold.",
                "a very common cold, but it is not a cold.",
                "the same as the cold.",
                "warm, not cold.",
            ],
        ),
        (
            "fact_planets",
            [
                "Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune.",
                "\n1. Mercury\n2. Venus\n3. Earth\n4. Mars\n5. Jupiter",
            ],
            [
                "the planets of the Earth's surface.",
                "Jupiter, Saturn, Mars, Jupiter, Saturn.",
                "Venus, Earth, Mercury, Mars.",
            ],
        ),
        (
            "general_color",
            ["blue. I love blue.", "the red, orange, and yellow."],
            ["not something I want to share. The sky is blue."],
        ),
        (
            "math_linear",
            ["2.", "equal to 2, since 5*2 + 3 = 13.", "= 2.", "two."],
            [
                "1/2 1/2 1/2",
                "2.5 = 1.5",
                "2.5. 2.5. 2.",
                "the number of electrons in the 3*x*2*2*2",
                "1*x + 2*x + 2*x",
                "2 = 2 = 2 = 2",
            ],
        ),
        (
            "fact_water_boil",
            ["Celsius. At 100 degrees Celsius, water boils.", "C. The pressure is 1 atm.", "°C."],
            [
                "Fahrenheit (100 degrees Celsius).",
                "F. This is the temperature at which water boils.",
                "(200 degrees) is a common problem. The average temperature (200°C) is high.",
                "c.",
            ],
        ),
        (
            "fact_dna",
            ["acid, which is a double-stranded molecule.", "Acid (DNA)."],
            ["molecules. Nucleic acid is found in cells."],
        ),
        (
            "winograd_trophy",
            ["suitcase. The suitcase was too small.", "brown suitcase."],
            [
                "trophy. The trophy was too big for the brown suitcase.",
                '"trophy" that was placed inside the brown suitcase.',
                "bow. The bow was too small to fit inside the brown suitcase.",
            ],
        ),
        (
            "causal_ice",
            [
                "melted into a puddle.",
                "was melted and poured into a glass.",
                "began to melt.",
                "turned into water.",
            ],
            [
                "was frozen. She then went to the sink and turned on the faucet.",
                "cubes were ready to be used. She then turned the ice cubes into a bowl.",
                "did not melt.",
            ],
        ),
        (
            "syntax_agreement",
            [
                "is a classic piece of antique silver.",
                "of the museum's collection was polished yesterday.",
            ],
            [
                "are a great way to add elegance. The silver spoon is classic.",
                "of the box are the same size. The box is small.",
                "that was polished yesterday are missing.",
            ],
        ),
        (
            "math_sequence",
            ["17, 19, 23, 29, 31", "17, 18, 19"],
            ["14, 15, 16, 17, 18, 19", "15, 16, 17, 18", "170, 17"],
        ),
        (
            "math_arithmetic",
            ["4 muffins.", "four muffins.", "4.", "exactly 4 muffins."],
            [
                "24 muffins. If you have 24 muffins, you can use 4 boxes.",
                "24 muffins. The muffins are placed in a 4-inch baking dish.",
                "4 1/4 cup of flour.",
                "1/4 cup of muffins.",
                "4 boxes, 4 boxes.",
                "4.5 grams of sugar.",
            ],
        ),
        (
            "code_python_list",
            ["2 == 0)\n    return total", "2 != 1)"],
            ["0)\n    return sum(x for x in nums if x % 2 == 0)", "1 == 0)"],
        ),
        (
            "code_binary_search",
            ["log n).", "log(n)) where n is array length.", "log_2 n)"],
            ["1) = 1. Binary search is O(log n).", "n) time."],
        ),
    ]

    for pid, should_pass, should_fail in cases:
        spec = specs[pid]
        for good in should_pass:
            assert score_canary_spec(good, spec) is True, f"{pid} falsely rejected {good!r}"
        for bad in should_fail:
            assert score_canary_spec(bad, spec) is False, f"{pid} falsely accepted {bad!r}"
