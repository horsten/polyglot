"""Comprehensive offline CPU unit tests for `polyglot-llm` SFT tasks, `LLMSFTTrainer`, `ChatCORE`, & Chat UI."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import threading
from typing import Any
import urllib.error
import urllib.request

import pytest
import torch
import torch.nn.functional as F
from typer.testing import CliRunner

import polyglot
from polyglot.config import OptimConfig
from polyglot.llm.chat import (
    CHATCORE_ALL_TASKS,
    LLMChatEngine,
    evaluate_chatcore,
    format_model_arch_summary,
    use_calculator,
)
from polyglot.llm.chat_web import create_chat_http_server
from polyglot.llm.checkpoint import load_llm_checkpoint, save_llm_checkpoint
from polyglot.llm.cli import app
from polyglot.llm.config import (
    LLMDataConfig,
    LLMModelConfig,
    LLMTrainingConfig,
    PolyglotLLMConfig,
)
from polyglot.llm.sft import (
    ARC,
    BOSBestFitPadSFTStream,
    CustomJSON,
    GSM8K,
    HubDataset,
    HumanEval,
    MMLU,
    SimpleSpelling,
    SmolTalk,
    SpellingBee,
    build_sft_mixture_from_specs,
    generate_polyglot_identity_conversations,
)
from polyglot.llm.sft_trainer import (
    LLMSFTConfig,
    LLMSFTTrainer,
    carve_out_sft_carnot_monitor,
    load_llm_sft_config,
    resolve_sft_output_dir,
)
from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.model.causal import CausalLMOutput, CausalTransformer
from polyglot.optim import HybridMuonAdamW

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def chat_tokenizer() -> LLMTokenizer:
    return LLMTokenizer.from_tiktoken("gpt2", add_chat_special_tokens=True)


def _synthetic_hub_datasets() -> dict[str, HubDataset]:
    smol_rows = [
        {
            "messages": [
                {"role": "user", "content": f"Explain number {i} briefly."},
                {"role": "assistant", "content": f"Number {i} is an integer."},
            ]
        }
        for i in range(12)
    ]
    mmlu_rows = [
        {
            "question": f"What is {i} + 1?",
            "choices": [str(i), str(i + 1), str(i + 2), str(i + 3)],
            "answer": 1,
            "subject": "elementary_mathematics",
        }
        for i in range(10)
    ]
    gsm_rows = [
        {
            "question": f"Alice has {i + 2} boxes of 3 apples. How many apples?",
            "answer": f"She has <<{i + 2}*3={(i + 2) * 3}>>{(i + 2) * 3} apples.\n#### {(i + 2) * 3}",
        }
        for i in range(8)
    ]
    arc_rows = [
        {
            "question": "Which state of matter has a fixed volume and fixed shape?",
            "choices": {
                "text": ["Gas", "Solid", "Plasma", "Liquid"],
                "label": ["A", "B", "C", "D"],
            },
            "answerKey": "B",
        }
        for _ in range(8)
    ]
    humaneval_rows = [
        {
            "prompt": "from typing import List\n\ndef sum_list(xs: List[int]) -> int:\n    \"\"\"Return sum of xs.\"\"\"\n",
            "canonical_solution": "    return sum(xs)\n",
            "entry_point": "sum_list",
            "test": "def check(candidate):\n    assert candidate([1, 2, 3]) == 6\n    assert candidate([]) == 0\n",
        }
        for _ in range(4)
    ]
    return {
        "smoltalk": HubDataset.from_records(smol_rows),
        "mmlu": HubDataset.from_records(mmlu_rows),
        "gsm8k": HubDataset.from_records(gsm_rows),
        "arc": HubDataset.from_records(arc_rows),
        "humaneval": HubDataset.from_records(humaneval_rows),
    }


# ---------------------------------------------------------------------------
# 1. Worktree & CPU-Only Isolation Sanity Check
# ---------------------------------------------------------------------------


def test_worktree_import_and_cpu_isolation() -> None:
    pkg_path = Path(polyglot.__file__).resolve()
    assert pkg_path.is_relative_to(REPO_ROOT / "src")
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        assert not torch.cuda.is_available()


# ---------------------------------------------------------------------------
# 2. Tokenizer `render_for_completion` Tests
# ---------------------------------------------------------------------------


def test_render_for_completion_variants(chat_tokenizer: LLMTokenizer) -> None:
    bos = chat_tokenizer.bos_token_id
    u_start = chat_tokenizer.encode_special("<|user_start|>")
    u_end = chat_tokenizer.encode_special("<|user_end|>")
    a_start = chat_tokenizer.encode_special("<|assistant_start|>")
    a_end = chat_tokenizer.encode_special("<|assistant_end|>")

    # (a) Single-turn eval [user, assistant] -> strips trailing ground-truth assistant
    eval_conv = {
        "messages": [
            {"role": "user", "content": "What is 2 + 2?"},
            {"role": "assistant", "content": "4"},
        ]
    }
    ids_eval = chat_tokenizer.render_for_completion(eval_conv)
    assert len(eval_conv["messages"]) == 2  # input not mutated
    assert ids_eval[0] == bos
    assert ids_eval[1] == u_start
    assert ids_eval[-2] == u_end
    assert ids_eval[-1] == a_start
    assert a_end not in ids_eval

    # (b) Single-turn live [user] -> identical prompt IDs to stripped [user, assistant]
    live_conv = {"messages": [{"role": "user", "content": "What is 2 + 2?"}]}
    ids_live = chat_tokenizer.render_for_completion(live_conv)
    assert ids_live == ids_eval

    # (c) Multi-turn live with leading system prompt [system, user1, asst1, user2]
    multi_live = {
        "messages": [
            {"role": "system", "content": "You are Polyglot."},
            {"role": "user", "content": "Hi!"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "Follow-up question."},
        ]
    }
    ids_multi_live = chat_tokenizer.render_for_completion(multi_live)
    decoded_multi = chat_tokenizer.decode(ids_multi_live)
    assert "You are Polyglot.\n\nHi!" in decoded_multi
    assert "Hello!" in decoded_multi
    assert "Follow-up question." in decoded_multi
    assert ids_multi_live[0] == bos
    assert ids_multi_live[-1] == a_start
    assert ids_multi_live.count(a_end) == 1

    # (d) Multi-turn eval ending with assistant [system, user1, asst1, user2, asst2]
    multi_eval = {
        "messages": [
            *multi_live["messages"],
            {"role": "assistant", "content": "Ground-truth second answer."},
        ]
    }
    assert chat_tokenizer.render_for_completion(multi_eval) == ids_multi_live

    # (e) Left-cropping via max_tokens preserves both <|bos|> and <|assistant_start|>
    cropped = chat_tokenizer.render_for_completion(multi_live, max_tokens=10)
    assert len(cropped) == 10
    assert cropped[0] == bos
    assert cropped[-1] == a_start

    # (f) Invalid endings raise ValueError
    with pytest.raises(ValueError):
        chat_tokenizer.render_for_completion({"messages": []})
    with pytest.raises(ValueError):
        chat_tokenizer.render_for_completion(
            {"messages": [{"role": "assistant", "content": "Orphan"}]}
        )
    with pytest.raises(ValueError):
        chat_tokenizer.render_for_completion(
            {
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "A1"},
                    {"role": "assistant", "content": "A2"},
                ]
            }
        )


# ---------------------------------------------------------------------------
# 3. CustomJSON, Polyglot Identity, SimpleSpelling, SpellingBee & HumanEval
# ---------------------------------------------------------------------------


def test_custom_json_and_polyglot_identity_conversations(
    tmp_path: Path,
    chat_tokenizer: LLMTokenizer,
) -> None:
    id_path = tmp_path / "identity.jsonl"
    convs_a = generate_polyglot_identity_conversations(id_path, count=90, seed=42)
    convs_b = generate_polyglot_identity_conversations(None, count=90, seed=42)
    convs_c = generate_polyglot_identity_conversations(None, count=90, seed=7)

    assert len(convs_a) == 90
    assert convs_a == convs_b
    assert convs_a != convs_c
    assert id_path.is_file()

    all_asst_text: list[str] = []
    for conv in convs_a:
        assert len(conv) in (2, 4)
        for idx, msg in enumerate(conv):
            expected_role = "user" if idx % 2 == 0 else "assistant"
            assert msg["role"] == expected_role
            assert isinstance(msg["content"], str) and msg["content"].strip()
            if expected_role == "assistant":
                all_asst_text.append(msg["content"])

    joined = "\n".join(all_asst_text)
    assert "Polyglot" in joined
    assert "HybridMuonAdamW" in joined
    assert "Carnot" in joined
    assert "dansk" in joined.lower()
    for forbidden_claim in ("I am ChatGPT", "I'm ChatGPT", "I am Claude", "I am Gemini"):
        assert forbidden_claim not in joined

    # Load generated JSONL via CustomJSON + test mixed list & {"messages": ...} lines
    task_id = CustomJSON(id_path)
    assert len(task_id) == 90
    ids0, mask0 = chat_tokenizer.render_conversation(task_id[0])
    assert ids0[0] == chat_tokenizer.bos_token_id
    assert sum(mask0) > 0

    mixed_path = tmp_path / "mixed.jsonl"
    mixed_lines = [
        json.dumps(
            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
            ]
        ),
        json.dumps(
            {
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "2+3?"},
                    {"role": "assistant", "content": "5"},
                ],
                "domain": "math",
            }
        ),
    ]
    mixed_path.write_text("\n".join(mixed_lines) + "\n", encoding="utf-8")
    mixed_task = CustomJSON(mixed_path)
    assert len(mixed_task) == 2
    assert mixed_task[1]["domain"] == "math"
    assert mixed_task[1]["messages"][0]["role"] == "system"


def test_simple_spelling_and_spelling_bee_offline(
    chat_tokenizer: LLMTokenizer,
) -> None:
    words = ["strawberry", "mississippi", "aarhus", "polyglot", "banana"]

    simple_train = SimpleSpelling(size=20, split="train", words=words)
    simple_test = SimpleSpelling(size=20, split="test", words=words)
    assert len(simple_train) == 20
    ex_s = simple_train[0]
    expected_s = ex_s["messages"][1]["content"]
    assert ":" in expected_s and "," in expected_s
    assert simple_train.evaluate(ex_s, expected_s) == 1
    assert simple_train.evaluate(ex_s, "wrong:w,r,o,n,g") == 0
    assert [simple_train[i] for i in range(6)] != [simple_test[i] for i in range(6)]

    bee = SpellingBee(size=15, split="train", words=words)
    assert len(bee) == 15
    ex_b = bee[0]
    parts = ex_b["messages"][1]["content"]
    assert isinstance(parts, list) and len(parts) == 5
    assert parts[2]["type"] == "python" and ".count(" in parts[2]["text"]
    assert parts[3]["type"] == "python_output"
    expected_count = parts[3]["text"]
    assert use_calculator(parts[2]["text"]) == expected_count
    assert f"#### {expected_count}" in parts[4]["text"]

    # Verify tool-output tokens are unsupervised (mask=0) while python call tokens are supervised (mask=1)
    ids, mask = chat_tokenizer.render_conversation(ex_b)
    py_s = chat_tokenizer.encode_special("<|python_start|>")
    py_e = chat_tokenizer.encode_special("<|python_end|>")
    out_s = chat_tokenizer.encode_special("<|output_start|>")
    out_e = chat_tokenizer.encode_special("<|output_end|>")
    assert all(m == 1 for m in mask[ids.index(py_s) : ids.index(py_e) + 1])
    assert all(m == 0 for m in mask[ids.index(out_s) : ids.index(out_e) + 1])

    assert bee.evaluate(ex_b, f"Reasoning...\n#### {expected_count}") == 1
    assert bee.evaluate(ex_b, "#### 999") == 0


def test_humaneval_isolated_subprocess_execution() -> None:
    ds = HubDataset.from_records(
        [
            {
                "prompt": (
                    "from typing import List\n\n"
                    "def dot_pair(a: List[int], b: List[int]) -> int:\n"
                    "    \"\"\"Dot product of two equal-length integer lists.\"\"\"\n"
                ),
                "canonical_solution": "    return sum(x * y for x, y in zip(a, b))\n",
                "entry_point": "dot_pair",
                "test": (
                    "def check(candidate):\n"
                    "    assert candidate([2, 3], [4, 5]) == 23\n"
                    "    assert candidate([], []) == 0\n"
                ),
            }
        ]
    )
    task = HumanEval(dataset=ds, timeout=0.4)
    assert len(task) == 1
    conv = task[0]

    # Direct full solution passes
    assert task.evaluate(conv, conv["messages"][1]["content"]) == 1

    # Fenced markdown code block (omitting top-level import, which HumanEval prepends) passes
    fenced = (
        "Here is the function:\n```python\n"
        "def dot_pair(a: List[int], b: List[int]) -> int:\n"
        "    return sum(x * y for x, y in zip(a, b))\n"
        "```\n"
    )
    assert task.evaluate(conv, fenced) == 1

    # Wrong answer fails
    wrong = "def dot_pair(a, b):\n    return 0\n"
    assert task.evaluate(conv, wrong) == 0

    # Infinite loop times out cleanly in isolated subprocess
    hang = "def dot_pair(a, b):\n    while True:\n        pass\n"
    assert task.evaluate(conv, hang) == 0


# ---------------------------------------------------------------------------
# 4. Thread-Safe AST Calculator Security & Arithmetic Tests
# ---------------------------------------------------------------------------


def test_use_calculator_math_count_threads_and_security() -> None:
    assert use_calculator("6 * 7") == "42"
    assert use_calculator("1,250 + 3,750") == "5000"
    assert use_calculator("(18 * 14 * 3) - 45") == "711"
    assert use_calculator("-12 + 30") == "18"
    assert use_calculator("17 // 5") == "3"
    assert use_calculator("17 % 5") == "2"
    assert use_calculator("7 / 2") == "3.5"
    assert use_calculator("'strawberry'.count('r')") == "3"
    assert use_calculator('"mississippi".count("ss")') == "2"
    assert use_calculator("'a,b,a'.count(',')") == "2"
    assert use_calculator(f"'{'x' * 512}'.count('x')") == "512"

    # Security & bound rejections
    rejected = [
        "",
        "   ",
        "2 ** 8",
        "9 ** 9 ** 9",
        "1 / 0",
        "1 // 0",
        "1 % 0",
        "True + 1",
        "'bare_string'",
        "'a' * 100",
        "'a' + 'b'",
        "('straw' + 'berry').count('r')",
        "'banana'.count('a', 1)",
        "'banana'.count(sub='a')",
        "'abc'.upper()",
        "__import__('os').system('id')",
        "open('/etc/passwd').read()",
        "eval('1+1')",
        "().__class__.__bases__[0]",
        "[x for x in range(5)]",
        "1 << 40",
        f"'{'x' * 513}'.count('x')",
    ]
    for bad in rejected:
        assert use_calculator(bad) is None, f"Expected None for {bad!r}"

    # Thread-pool safety (verifies zero main-thread-only signal.alarm usage)
    exprs = [f"{i} * {i + 3} + 7" for i in range(24)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(use_calculator, exprs))
    assert results == [str(i * (i + 3) + 7) for i in range(24)]


# ---------------------------------------------------------------------------
# 5. KV-Cached `LLMChatEngine` (`n_loops=2`) + Live Calculator + UTF-8 Streaming
# ---------------------------------------------------------------------------


class _ScriptedLoopedModel(CausalTransformer):
    """Real `n_loops=2` `CausalTransformer` that executes full KV-cached blocks then emits scripted tokens."""

    def __init__(self, cfg: LLMModelConfig, scripted_ids: list[int]) -> None:
        super().__init__(cfg)
        self.scripted_ids = list(scripted_ids)
        self.call_lengths: list[int] = []
        self.seen_inputs: list[int] = []
        self._cursor = 0

    def reset_script(self) -> None:
        self.call_lengths.clear()
        self.seen_inputs.clear()
        self._cursor = 0

    def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> CausalLMOutput:  # type: ignore[override]
        out = super().forward(input_ids, **kwargs)
        assert isinstance(out, CausalLMOutput) and out.logits is not None
        self.call_lengths.append(int(input_ids.size(1)))
        if input_ids.size(1) == 1:
            self.seen_inputs.append(int(input_ids[0, 0].item()))

        logits = torch.full_like(out.logits, -50.0)
        target_tok = (
            self.scripted_ids[self._cursor]
            if self._cursor < len(self.scripted_ids)
            else self.scripted_ids[-1]
        )
        logits[:, -1, target_tok] = 50.0
        self._cursor += 1
        return CausalLMOutput(logits=logits, loss=out.loss, cache=out.cache)


def test_chat_engine_looped_kv_cache_calculator_and_utf8_stream(
    chat_tokenizer: LLMTokenizer,
) -> None:
    torch.manual_seed(123)
    mcfg = LLMModelConfig(
        vocab_size=chat_tokenizer.vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=4,
        n_loops=2,  # 1 + 2*2 + 1 = 6 effective layers
        d_ff=128,
        ffn_type="relu_sq",
        max_seq_len=64,
    )
    assert mcfg.effective_layers == 6
    assert "Looped 4L×2 → 6L_eff" in format_model_arch_summary(mcfg, total_params=3_500_000)

    # (a) Exact greedy parity between CausalTransformer.generate and LLMChatEngine on n_loops=2
    base_model = CausalTransformer(mcfg).eval()
    engine_base = LLMChatEngine(base_model, chat_tokenizer, device="cpu")
    prompt = chat_tokenizer.render_for_completion(
        {"messages": [{"role": "user", "content": "Hello looped model!"}]}
    )
    ref_ids = base_model.generate(
        prompt, max_new_tokens=6, temperature=0.0, eos_id=chat_tokenizer.bos_token_id
    )
    eng_seqs, _ = engine_base.generate_batch(
        prompt, num_samples=1, max_new_tokens=6, temperature=0.0
    )
    # Match up to any `<|assistant_end|>` early stop
    assert eng_seqs[0][: len(ref_ids)] == ref_ids[: len(eng_seqs[0])]

    # Multi-sample KV-cache expansion (`num_samples=3`)
    multi_seqs, multi_masks = engine_base.generate_batch(
        prompt, num_samples=3, max_new_tokens=5, temperature=0.8, top_k=20, seed=99
    )
    assert len(multi_seqs) == 3 and len(multi_masks) == 3

    # (b) Context-window overflow left-truncation preserving `<|bos|>`
    long_history: list[dict[str, str]] = []
    for turn in range(12):
        long_history.append({"role": "user", "content": f"Turn {turn} with several words of context."})
        long_history.append({"role": "assistant", "content": f"Reply {turn} acknowledging the context."})
    long_history.append({"role": "user", "content": "Final question at the end?"})
    long_prompt = chat_tokenizer.render_for_completion({"messages": long_history})
    assert len(long_prompt) > mcfg.max_seq_len
    trunc_prompt = engine_base.prepare_prompt_tokens(long_prompt, max_new_tokens=16)
    assert len(trunc_prompt) + 16 <= mcfg.max_seq_len
    assert trunc_prompt[0] == chat_tokenizer.bos_token_id
    assert trunc_prompt[-1] == chat_tokenizer.encode_special("<|assistant_start|>")
    # Running stream_reply on the >max_seq_len multi-turn history must never crash!
    overflow_events = list(
        engine_base.stream_reply(long_history, temperature=0.0, max_new_tokens=10)
    )
    assert overflow_events[-1]["kind"] == "done"
    assert overflow_events[-1]["context_tokens"] <= mcfg.max_seq_len

    # (c) Live calculator injection + split multi-byte UTF-8 incremental decoding
    # Find two single-byte tokens that combine into valid 2-byte UTF-8 'ø' (0xC3 0xB8)
    raw_byte_to_tok: dict[bytes, int] = {}
    for tid in range(256 + 50):
        b = chat_tokenizer.decode_single_token_bytes(tid)
        if len(b) == 1:
            raw_byte_to_tok[b] = tid
    tok_c3 = raw_byte_to_tok[b"\xc3"]
    tok_b8 = raw_byte_to_tok[b"\xb8"]
    assert chat_tokenizer.decode([tok_c3]).endswith("\ufffd")
    assert chat_tokenizer.decode([tok_c3, tok_b8]) == "ø"

    py_start = chat_tokenizer.encode_special("<|python_start|>")
    py_end = chat_tokenizer.encode_special("<|python_end|>")
    out_start = chat_tokenizer.encode_special("<|output_start|>")
    out_end = chat_tokenizer.encode_special("<|output_end|>")
    asst_end = chat_tokenizer.encode_special("<|assistant_end|>")

    expr_ids = chat_tokenizer.encode("14 * 3")
    forced_len = 1 + len(chat_tokenizer.encode("42")) + 1  # <|output_start|> + "42" + <|output_end|>
    after_ids = chat_tokenizer.encode(" = 42")

    # Note: during the `forced_len` steps, the model's sampled logits are overridden by `forced_tokens`,
    # so we pad `forced_len` dummy tokens in `scripted` at those steps before `after_ids + [asst_end]`.
    scripted = (
        [tok_c3, tok_b8, py_start, *expr_ids, py_end]
        + [0] * forced_len
        + [*after_ids, asst_end]
    )
    scripted_model = _ScriptedLoopedModel(mcfg, scripted).eval()
    scripted_engine = LLMChatEngine(scripted_model, chat_tokenizer, device="cpu")

    events = list(
        scripted_engine.stream_reply(
            [{"role": "user", "content": "Compute 14 * 3"}],
            temperature=0.0,
            max_new_tokens=32,
        )
    )
    text_chunks = [e["text"] for e in events if e["kind"] == "text"]
    assert all("\ufffd" not in piece for piece in text_chunks)
    assert "".join(text_chunks) == "ø = 42"

    py_expr_evts = [e for e in events if e["kind"] == "python_expr"]
    py_out_evts = [e for e in events if e["kind"] == "python_output"]
    assert len(py_expr_evts) == 1 and py_expr_evts[0]["text"] == "14 * 3"
    assert len(py_out_evts) == 1 and py_out_evts[0]["text"] == "42"

    # Confirm the forced `<|output_start|>42<|output_end|>` tokens were actually fed into the KV cache!
    expected_forced_seq = [out_start, *chat_tokenizer.encode("42"), out_end]
    seen_str = ",".join(str(x) for x in scripted_model.seen_inputs)
    forced_str = ",".join(str(x) for x in expected_forced_seq)
    assert forced_str in seen_str

    done_evt = events[-1]
    assert done_evt["kind"] == "done"
    assert done_evt["parts"] == [
        {"type": "text", "text": "ø"},
        {"type": "python", "text": "14 * 3"},
        {"type": "python_output", "text": "42"},
        {"type": "text", "text": " = 42"},
    ]


# ---------------------------------------------------------------------------
# 6. `ChatCORE` Categorical + Generative Benchmark Tests
# ---------------------------------------------------------------------------


def test_evaluate_chatcore_categorical_and_generative(
    chat_tokenizer: LLMTokenizer,
) -> None:
    ds_map = _synthetic_hub_datasets()
    words = ["strawberry", "banana", "polyglot"]

    mcfg = LLMModelConfig(
        vocab_size=chat_tokenizer.vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=3,
        n_loops=2,
        d_ff=128,
        max_seq_len=256,
    )
    gsm_task = GSM8K(subset="main", split="test", dataset=ds_map["gsm8k"])
    first_gsm_ans = str(gsm_task[0]["messages"][-1]["content"][-1]["text"]).split("####")[-1].strip()
    letter_b_id = chat_tokenizer.encode("B")[0]
    gen_answer_ids = [
        *chat_tokenizer.encode(f"#### {first_gsm_ans}"),
        chat_tokenizer.encode_special("<|assistant_end|>"),
    ]

    class _ChatCoreStub(CausalTransformer):
        def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> CausalLMOutput:  # type: ignore[override]
            out = super().forward(input_ids, **kwargs)
            assert isinstance(out, CausalLMOutput) and out.logits is not None
            logits = torch.zeros_like(out.logits)
            # In categorical eval (`use_cache=False`), boost "B"
            if not kwargs.get("use_cache", False):
                logits[:, :, letter_b_id] = 25.0
            else:
                step_idx = (
                    0
                    if kwargs.get("cache") is None
                    else getattr(kwargs["cache"], "_step_i", 1)
                )
                tok = gen_answer_ids[min(step_idx, len(gen_answer_ids) - 1)]
                logits[:, -1, tok] = 25.0
                if out.cache is not None:
                    setattr(out.cache, "_step_i", step_idx + 1)
            return CausalLMOutput(logits=logits, loss=out.loss, cache=out.cache)

    stub = _ChatCoreStub(mcfg).eval()
    overrides = {
        "ARC-Easy": ARC(subset="ARC-Easy", split="test", dataset=ds_map["arc"]),
        "ARC-Challenge": ARC(subset="ARC-Challenge", split="test", dataset=ds_map["arc"]),
        "MMLU": MMLU(subset="all", split="test", dataset=ds_map["mmlu"]),
        "GSM8K": gsm_task,
        "SpellingBee": SpellingBee(size=4, split="test", words=words),
        "HumanEval": HumanEval(dataset=ds_map["humaneval"], timeout=0.5),
    }
    res = evaluate_chatcore(
        stub,
        chat_tokenizer,
        tasks=CHATCORE_ALL_TASKS,
        device="cpu",
        batch_size=4,
        max_cat=4,
        max_gen=2,
        max_new_tokens=16,
        task_overrides=overrides,
    )
    assert res.full_suite is True
    assert res.results["ARC-Easy"] == pytest.approx(1.0)
    assert res.results["ARC-Challenge"] == pytest.approx(1.0)
    assert res.results["MMLU"] == pytest.approx(1.0)
    assert res.centered_results["MMLU"] == pytest.approx(1.0)
    assert res.chatcore_cat == pytest.approx(1.0)
    # GSM8K has 1 of 2 synthetic rows with answer 6 => raw 0.5, centered 0.5
    assert res.results["GSM8K"] == pytest.approx(0.5)
    assert res.centered_results["GSM8K"] == pytest.approx(0.5)
    expected_overall = sum(res.centered_results[t] for t in CHATCORE_ALL_TASKS) / 6.0
    assert res.chatcore == pytest.approx(expected_overall)


# ---------------------------------------------------------------------------
# 7. Declarative YAML Presets (`sft_chat_quick.yaml` & `sft_full_nanochat_mix.yaml`)
# ---------------------------------------------------------------------------


def test_sft_yaml_presets_and_output_dir_derivation() -> None:
    quick_yaml = REPO_ROOT / "configs" / "sft_chat_quick.yaml"
    full_yaml = REPO_ROOT / "configs" / "sft_full_nanochat_mix.yaml"
    chefs_yaml = REPO_ROOT / "configs" / "sft_235m_d16_chefs_torch.yaml"

    assert quick_yaml.is_file()
    assert full_yaml.is_file()
    assert chefs_yaml.is_file()

    quick_cfg = load_llm_sft_config(quick_yaml)
    full_cfg = load_llm_sft_config(full_yaml)
    chefs_cfg = load_llm_sft_config(chefs_yaml)

    assert quick_cfg.base_checkpoint is None
    assert full_cfg.base_checkpoint is None
    assert quick_cfg.training.max_steps == 500
    assert full_cfg.training.max_steps == -1
    assert chefs_cfg.optim.muon_equipartition is True

    # Non-colliding output_dir auto-derivation across --base models & --config presets
    dir_47m_quick = resolve_sft_output_dir(
        "checkpoints_llm/llm_47m_equimuon/best.pt",
        quick_cfg.output_dir,
        preset_path=quick_cfg.preset_path,
    )
    dir_47m_full = resolve_sft_output_dir(
        "checkpoints_llm/llm_47m_equimuon/best.pt",
        full_cfg.output_dir,
        preset_path=full_cfg.preset_path,
    )
    dir_235m_quick = resolve_sft_output_dir(
        "checkpoints_llm/llm_235m_chefs_torch/best.pt",
        quick_cfg.output_dir,
        preset_path=quick_cfg.preset_path,
    )
    assert dir_47m_quick == Path("checkpoints_llm/sft_llm_47m_equimuon_chat_quick")
    assert dir_47m_full == Path("checkpoints_llm/sft_llm_47m_equimuon_full_nanochat_mix")
    assert dir_235m_quick == Path("checkpoints_llm/sft_llm_235m_chefs_torch_chat_quick")
    assert len({dir_47m_quick, dir_47m_full, dir_235m_quick}) == 3

    # Template expansion support
    templated = resolve_sft_output_dir(
        "checkpoints_llm/run_x/best.pt",
        "checkpoints_llm/custom_{base_name}_{preset_stem}",
        preset_path=quick_yaml,
    )
    assert templated == Path("checkpoints_llm/custom_run_x_chat_quick")

    # Build real declarative TaskMixtures for BOTH presets completely offline!
    ds_map = _synthetic_hub_datasets()
    words = ["apple", "strawberry", "aarhus", "polyglot"]

    assert quick_cfg.data.train_tasks is not None and quick_cfg.data.val_tasks is not None
    quick_train_mix = build_sft_mixture_from_specs(
        quick_cfg.data.train_tasks,
        dataset_overrides=ds_map,
        words_override=words,
    )
    quick_val_mix = build_sft_mixture_from_specs(
        quick_cfg.data.val_tasks,
        dataset_overrides=ds_map,
        words_override=words,
    )
    # 12 synthetic smoltalk + 1 * 1000 identity = 1012
    assert len(quick_train_mix) == 12 + 1000
    assert len(quick_val_mix) == 12

    assert full_cfg.data.train_tasks is not None and full_cfg.data.val_tasks is not None
    full_train_mix = build_sft_mixture_from_specs(
        full_cfg.data.train_tasks,
        dataset_overrides=ds_map,
        words_override=words,
    )
    full_val_mix = build_sft_mixture_from_specs(
        full_cfg.data.val_tasks,
        dataset_overrides=ds_map,
        words_override=words,
    )
    # 12 smoltalk + 2*1000 identity + 3*10 mmlu + 4*8 gsm8k + 200000 simple_spelling + 80000 spelling_bee
    assert len(full_train_mix) == 12 + 2000 + 30 + 32 + 200_000 + 80_000
    assert len(full_val_mix) == 12 + 10 + 8


# ---------------------------------------------------------------------------
# 8. Token-Weighted Gradient Accumulation & `LLMSFTTrainer` End-to-End CPU Run
# ---------------------------------------------------------------------------


def test_token_weighted_grad_accum_exactness_and_sft_trainer_run(
    tmp_path: Path,
    chat_tokenizer: LLMTokenizer,
) -> None:
    torch.manual_seed(77)
    mcfg = LLMModelConfig(
        vocab_size=chat_tokenizer.vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=4,
        n_loops=2,
        d_ff=128,
        ffn_type="relu_sq",
        max_seq_len=64,
    )

    # (a) Mathematical verification: unequal packing density micro-batches (3 vs 17 valid tokens)
    # must produce identical gradients to global token-level cross-entropy!
    model_ref = CausalTransformer(mcfg)
    model_acc = CausalTransformer(mcfg)
    model_acc.load_state_dict(model_ref.state_dict())

    x1 = torch.randint(0, 500, (2, 16))
    x2 = torch.randint(0, 500, (2, 16))
    y1 = torch.full((2, 16), -1, dtype=torch.long)
    y2 = torch.full((2, 16), -1, dtype=torch.long)
    y1[0, :3] = torch.tensor([10, 20, 30])  # only 3 supervised tokens in microbatch 1
    y2[0, :9] = torch.randint(0, 500, (9,))
    y2[1, :8] = torch.randint(0, 500, (8,))  # 17 supervised tokens in microbatch 2

    # Reference single global forward/backward
    x_cat = torch.cat([x1, x2], dim=0)
    y_cat = torch.cat([y1, y2], dim=0)
    out_ref = model_ref(x_cat)
    assert out_ref.logits is not None
    loss_ref = F.cross_entropy(
        out_ref.logits.float().reshape(-1, mcfg.vocab_size),
        y_cat.reshape(-1),
        ignore_index=-1,
        reduction="mean",
    )
    loss_ref.backward()

    # Proper-scoring token-weighted micro-batch accumulation (as in LLMSFTTrainer)
    total_valid = int((y1 != -1).sum().item() + (y2 != -1).sum().item())
    assert total_valid == 20
    for xm, ym in ((x1, y1), (x2, y2)):
        out_m = model_acc(xm)
        assert out_m.logits is not None
        l_sum = F.cross_entropy(
            out_m.logits.float().reshape(-1, mcfg.vocab_size),
            ym.reshape(-1),
            ignore_index=-1,
            reduction="sum",
        )
        (l_sum / float(total_valid)).backward()

    for (name, p_ref), (_, p_acc) in zip(
        model_ref.named_parameters(), model_acc.named_parameters(), strict=True
    ):
        assert p_ref.grad is not None and p_acc.grad is not None
        assert torch.allclose(p_ref.grad, p_acc.grad, atol=1e-6, rtol=1e-5), f"Grad mismatch on {name}"

    # (b) Save a tiny pretrained base checkpoint with optimizer state & EquiMuon=True
    base_cfg = PolyglotLLMConfig(
        model=mcfg,
        data=LLMDataConfig(
            tokenizer_dir=str(tmp_path / "tok"),
            sft_cache_dir=str(tmp_path / "sft_cache"),
            seq_len=64,
            buffer_size=8,
        ),
        optim=OptimConfig(
            muon_backend="custom",
            muon_ortho="polar_express",
            muon_lr=0.008,
            adamw_lr=0.0008,
            muon_normuon=True,
            muon_equipartition=True,
            muon_subspace_torch=True,
            muon_torch_beta=0.99,
            muon_torch_trace_norm=True,
            muon_torch_alpha=0.55,
            muon_weight_decay=0.0,
            adamw_weight_decay=0.0,
        ),
        training=LLMTrainingConfig(
            output_dir=str(tmp_path / "base_run"),
            archive_dir=None,
            device="cpu",
            precision="fp32",
            compile=False,
            device_batch_size=2,
            grad_accum_steps=2,
        ),
    )
    chat_tokenizer.save(tmp_path / "tok")
    base_opt = HybridMuonAdamW(model_ref, base_cfg.optim, compile_muon=False)
    base_opt.step()  # populate momentum buffers for warm-start testing
    base_opt.zero_grad(set_to_none=True)

    base_ckpt_path = tmp_path / "llm_tiny_chefs_torch" / "best.pt"
    save_llm_checkpoint(
        base_ckpt_path,
        model=model_ref,
        cfg=base_cfg,
        tokenizer_meta=chat_tokenizer.metadata(),
        optimizer=base_opt,
        step=1000,
        tokens_seen=32_768_000,
    )

    # (c) Run 3-step CPU SFT from `configs/sft_chat_quick.yaml` + CLI overrides
    ds_map = _synthetic_hub_datasets()
    sft_cfg: LLMSFTConfig = load_llm_sft_config(
        REPO_ROOT / "configs" / "sft_chat_quick.yaml",
        overrides=[
            f"training.base_checkpoint={base_ckpt_path}",
            f"training.archive_dir={tmp_path / 'archive'}",
            "training.device=cpu",
            "training.compile=false",
            "training.max_steps=3",
            "training.device_batch_size=2",
            "training.grad_accum_steps=2",
            "training.val_batches=2",
            "training.log_every=1",
            "training.eval_every=2",
            "training.save_every=2",
            "training.chatcore_every=3",
            "training.chatcore_tasks=ARC-Easy,GSM8K",
            "training.final_chatcore_max_cat=3",
            "training.final_chatcore_max_gen=2",
            "training.sample_max_new_tokens=6",
            "optim.warmstart_optimizer=true",
            "optim.init_lr_frac=0.25",
            "data.buffer_size=8",
            "data.train_tasks=[{'type': 'smoltalk', 'split': 'train', 'repeat': 1}, {'type': 'identity', 'count': 16, 'repeat': 1}]",
            "data.val_tasks=[{'type': 'smoltalk', 'split': 'test', 'repeat': 1}]",
        ],
    )
    # Leave output_dir=None to verify automatic `sft_<base>_chat_quick` resolution inside tmp_path
    sft_cfg.output_dir = str(tmp_path / "sft_{base_name}_{preset_stem}")

    cc_overrides = {
        "ARC-Easy": ARC(subset="ARC-Easy", split="test", dataset=ds_map["arc"]),
        "GSM8K": GSM8K(subset="main", split="test", dataset=ds_map["gsm8k"]),
    }
    trainer = LLMSFTTrainer(
        sft_cfg,
        dataset_overrides=ds_map,
        chatcore_task_overrides=cc_overrides,
    )
    assert trainer.output_dir == tmp_path / "sft_llm_tiny_chefs_torch_chat_quick"
    assert trainer.warmstarted_optimizer is True
    assert trainer.llm_cfg.optim.muon_equipartition is True  # inherited from base!
    assert trainer.llm_cfg.optim.muon_subspace_torch is False  # off during SFT warmdown!
    assert trainer.llm_cfg.optim.muon_lr == pytest.approx(0.008 * 0.25)
    assert trainer.llm_cfg.optim.adamw_lr == pytest.approx(0.0008 * 0.25)

    final_eval = trainer.train()
    assert final_eval["step"] == 3
    assert "val_loss" in final_eval and "val_bpb" in final_eval
    assert "chatcore" in final_eval
    assert len(final_eval["samples"]) == 4

    best_pt = trainer.output_dir / "best.pt"
    latest_pt = trainer.output_dir / "latest.pt"
    metrics_path = trainer.output_dir / "metrics.jsonl"
    assert best_pt.is_file()
    assert latest_pt.is_file()
    assert (trainer.output_dir / "config.yaml").is_file()
    assert (trainer.output_dir / "sft_config.yaml").is_file()
    assert metrics_path.is_file()
    # Step 2 latest.pt should have been retired to archive_dir when step 3 saved!
    assert (tmp_path / "archive" / trainer.output_dir.name / "step_000002.pt").is_file()

    rows = [json.loads(ln) for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    train_rows = [r for r in rows if r["type"] == "train"]
    eval_rows = [r for r in rows if r["type"] == "eval"]
    assert len(train_rows) == 3
    assert all(r["valid_tokens"] > 0 for r in train_rows)
    assert len(eval_rows) >= 2

    reloaded_model, reloaded_cfg, reloaded_meta = load_llm_checkpoint(
        latest_pt, device="cpu", include_optimizer=True
    )
    assert reloaded_meta["step"] == 3
    assert reloaded_cfg.model.n_loops == 2
    assert isinstance(reloaded_meta["live_model_state_dict"], dict)
    assert isinstance(reloaded_meta["ema_shadow_fp32"], list)
    assert reloaded_model.count_parameters() == model_ref.count_parameters()

    # -----------------------------------------------------------------------
    # 9. CLI `polyglot-llm chat --prompt` & Web HTTP/SSE Server Smoke Test
    # -----------------------------------------------------------------------
    runner = CliRunner()
    cli_res = runner.invoke(
        app,
        [
            "chat",
            "--checkpoint",
            str(best_pt),
            "--device",
            "cpu",
            "--temperature",
            "0.0",
            "--max-new-tokens",
            "6",
            "--system",
            "You are Polyglot.",
            "--prompt",
            "Hello Polyglot!",
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    assert "Polyglot:" in cli_res.output
    assert "tok/s" in cli_res.output

    for sub_help in (["sft", "--help"], ["chat-eval", "--help"], ["chat", "--help"]):
        h_res = runner.invoke(app, sub_help)
        assert h_res.exit_code == 0, h_res.output

    # Interactive terminal REPL slash-commands smoke test
    repl_res = runner.invoke(
        app,
        [
            "chat",
            "--checkpoint",
            str(best_pt),
            "--device",
            "cpu",
            "--max-new-tokens",
            "4",
        ],
        input="/help\n/temp 0.0\n/topk 10\n/max 4\n/system Brief.\nHi!\n/clear\n/quit\n",
    )
    assert repl_res.exit_code == 0, repl_res.output
    assert "Temperature = 0" in repl_res.output
    assert "Cleared conversation history" in repl_res.output

    # Web HTTP + SSE streaming smoke test on ephemeral localhost port (`port=0`)
    web_engine = LLMChatEngine(reloaded_model, chat_tokenizer, device="cpu")
    server = create_chat_http_server(
        web_engine,
        host="127.0.0.1",
        port=0,
        model_info={"checkpoint": "sft_tiny/best.pt", "step": 3},
    )
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base_url}/", timeout=5.0) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "Polyglot Chat" in html
            assert "/chat/completions" in html

        with urllib.request.urlopen(f"{base_url}/health", timeout=5.0) as resp:
            health = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 200
            assert health["status"] == "ok"
            assert health["model"]["checkpoint"] == "sft_tiny/best.pt"

        req_body = json.dumps(
            {
                "messages": [{"role": "user", "content": "Hi via SSE!"}],
                "system": "Be brief.",
                "temperature": 0.0,
                "top_k": 10,
                "max_new_tokens": 5,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=req_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            assert resp.status == 200
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            raw_sse = resp.read().decode("utf-8")

        sse_events = [
            json.loads(block[len("data:") :].strip())
            for block in raw_sse.split("\n\n")
            if block.strip().startswith("data:")
        ]
        assert len(sse_events) >= 1
        assert sse_events[-1]["kind"] == "done"
        assert sse_events[-1]["tokens"] <= 5

        # Malformed payload returns HTTP 400
        bad_req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=b'{"messages": []}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=5.0)
        assert exc_info.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=3.0)


# ---------------------------------------------------------------------------
# 10. Seamless Horizon-Free Continuous SFT vs. WSD Control A/B Unit Tests
# ---------------------------------------------------------------------------


def test_seamless_sft_yaml_presets_and_output_dir_derivation() -> None:
    quick_wsd = load_llm_sft_config(REPO_ROOT / "configs" / "sft_chat_quick.yaml")
    full_wsd = load_llm_sft_config(REPO_ROOT / "configs" / "sft_full_nanochat_mix.yaml")
    quick_seam_path = REPO_ROOT / "configs" / "sft_chat_quick_seamless.yaml"
    full_seam_path = REPO_ROOT / "configs" / "sft_full_nanochat_mix_seamless.yaml"

    assert quick_seam_path.is_file()
    assert full_seam_path.is_file()

    quick_seam = load_llm_sft_config(quick_seam_path)
    full_seam = load_llm_sft_config(full_seam_path)

    assert quick_wsd.training.seamless is False
    assert full_wsd.training.seamless is False
    assert quick_seam.training.seamless is True
    assert full_seam.training.seamless is True
    assert quick_seam.training.carnot_monitor_convs == 256
    assert full_seam.training.carnot_monitor_convs == 256

    # Identical mixture task specs and eval/save/ChatCORE cadences for clean A/B comparison
    assert quick_seam.data.train_tasks == quick_wsd.data.train_tasks
    assert quick_seam.data.val_tasks == quick_wsd.data.val_tasks
    assert quick_seam.training.max_steps == 500
    assert quick_seam.training.eval_every == 100
    assert quick_seam.training.save_every == 250
    assert quick_seam.training.chatcore_every == 250

    assert full_seam.data.train_tasks == full_wsd.data.train_tasks
    assert full_seam.data.val_tasks == full_wsd.data.val_tasks
    assert full_seam.training.max_steps == -1
    assert full_seam.training.eval_every == 200
    assert full_seam.training.save_every == 400
    assert full_seam.training.chatcore_every == 400

    base_ref = "checkpoints_llm/llm_235m_d16_k2_equimuon_chefs_torch_60k/best.pt"
    out_q_wsd = resolve_sft_output_dir(base_ref, quick_wsd.output_dir, preset_path=quick_wsd.preset_path)
    out_q_seam = resolve_sft_output_dir(base_ref, quick_seam.output_dir, preset_path=quick_seam.preset_path)
    out_f_wsd = resolve_sft_output_dir(base_ref, full_wsd.output_dir, preset_path=full_wsd.preset_path)
    out_f_seam = resolve_sft_output_dir(base_ref, full_seam.output_dir, preset_path=full_seam.preset_path)

    assert out_q_seam == Path(
        "checkpoints_llm/sft_llm_235m_d16_k2_equimuon_chefs_torch_60k_chat_quick_seamless"
    )
    assert out_f_seam == Path(
        "checkpoints_llm/sft_llm_235m_d16_k2_equimuon_chefs_torch_60k_full_nanochat_mix_seamless"
    )
    assert len({out_q_wsd, out_q_seam, out_f_wsd, out_f_seam}) == 4


def test_seamless_sft_substrate_carveout_carnot_and_wsd_invariance(
    tmp_path: Path,
    chat_tokenizer: LLMTokenizer,
) -> None:
    torch.manual_seed(2026)
    mcfg = LLMModelConfig(
        vocab_size=chat_tokenizer.vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=4,
        n_loops=2,
        d_ff=128,
        ffn_type="relu_sq",
        max_seq_len=64,
    )
    chat_tokenizer.save(tmp_path / "tok")

    # Build a synthetic PR-107-style pretrained checkpoint at step 60,000 with distinct W_EMA vs W_live,
    # populated EquiMuon + NorMuon + Subspace-Torch (`torch_drift_buf`) state, Law-12 caps & Carnot c=0.0146.
    ema_model = CausalTransformer(mcfg)
    live_model = CausalTransformer(mcfg)
    with torch.no_grad():
        for p_ema, p_live in zip(ema_model.parameters(), live_model.parameters(), strict=True):
            p_live.copy_(p_ema + 0.05 * torch.randn_like(p_ema))

    base_cfg = PolyglotLLMConfig(
        model=mcfg,
        data=LLMDataConfig(
            tokenizer_dir=str(tmp_path / "tok"),
            sft_cache_dir=str(tmp_path / "sft_cache"),
            seq_len=64,
            buffer_size=8,
        ),
        optim=OptimConfig(
            muon_backend="custom",
            muon_ortho="polar_express",
            muon_lr=0.0085,
            adamw_lr=0.00085,
            muon_ns_steps=5,
            muon_normuon=True,
            muon_beta2=0.95,
            muon_equipartition=True,
            muon_subspace_torch=True,
            muon_torch_beta=0.997,
            muon_torch_trace_norm=True,
            muon_torch_alpha=0.55,
            muon_torch_normalize_rms=True,
            muon_torch_carnot_coupled=True,
            muon_weight_decay=0.0,
            adamw_weight_decay=0.0,
        ),
        training=LLMTrainingConfig(
            output_dir=str(tmp_path / "pr107_mock"),
            archive_dir=None,
            device="cpu",
            precision="fp32",
            compile=False,
            device_batch_size=2,
            grad_accum_steps=2,
            ema_shadow_decay=0.996,
            ema_elastic_pull=0.04,
            homeostatic_muon_norm=-2.05,  # negative auto-cap in config; exact cap stored in trainer_state!
            homeostatic_adamw_norm=-1.60,
            homeostatic_wd_gain=0.25,
            carnot_control=True,
            carnot_gap_min=0.015,
            carnot_gap_max=0.145,
            carnot_progress_scale=1.15,
            carnot_damping=0.35,
            carnot_min_slew_per_1k=0.70,
            carnot_muon_knee_mult=1.00,
            carnot_muon_phase2_power=0.70,
            carnot_adamw_phase2_power=0.70,
            carnot_min_mult=0.005,
        ),
    )

    # Populate real non-zero momentum_buffer, second_momentum_buffer, and torch_drift_buf on live_model
    base_opt = HybridMuonAdamW(live_model, base_cfg.optim, compile_muon=False)
    x_dummy = torch.randint(0, 500, (2, 16))
    y_dummy = torch.randint(0, 500, (2, 16))
    out_dummy = live_model(x_dummy, labels=y_dummy)
    assert out_dummy.loss is not None
    out_dummy.loss.backward()
    base_opt.step()
    base_opt.zero_grad(set_to_none=True)

    saved_live_sd = {k: v.detach().clone() for k, v in live_model.state_dict().items()}
    saved_ema_list = [
        p.detach().float().clone() for p in ema_model.parameters() if p.requires_grad
    ]
    assert base_opt.muon_opt is not None
    saved_torch_drift_bufs = [
        base_opt.muon_opt.state[p]["torch_drift_buf"].detach().clone()
        for p in base_opt.routing.muon_params
    ]
    assert all(float(t.abs().sum().item()) > 0.0 for t in saved_torch_drift_bufs)

    # Set reference caps slightly below current Frobenius norm so Law-12 homeostatic WD is active (> 0)
    live_muon_frob = float(
        torch.linalg.vector_norm(
            torch.stack([p.detach().float().norm() for p in base_opt.routing.muon_params])
        ).item()
    )
    ref_muon_cap = round(live_muon_frob * 0.96, 6)
    ref_adamw_cap = 289.652
    init_carnot_c = 0.0146

    base_ckpt_path = tmp_path / "pr107_60k" / "best.pt"
    save_llm_checkpoint(
        base_ckpt_path,
        model=ema_model,  # smooth W_EMA saved in model_state_dict
        cfg=base_cfg,
        tokenizer_meta=chat_tokenizer.metadata(),
        optimizer=base_opt,
        live_model_state_dict=saved_live_sd,
        ema_shadow_fp32=saved_ema_list,
        trainer_state={
            "carnot_state_c": init_carnot_c,
            "homeo_muon_cap": ref_muon_cap,
            "homeo_adamw_cap": ref_adamw_cap,
            "last_ema_beta_eff": 0.996,
        },
        step=60_000,
        tokens_seen=1_966_080_000,
        metrics={"carnot_c": init_carnot_c},
    )

    ds_map = _synthetic_hub_datasets()
    common_overrides = [
        f"training.base_checkpoint={base_ckpt_path}",
        "training.archive_dir=null",
        "training.device=cpu",
        "training.compile=false",
        "training.max_steps=4",
        "training.device_batch_size=2",
        "training.grad_accum_steps=2",
        "training.val_batches=2",
        "training.log_every=1",
        "training.eval_every=2",
        "training.save_every=4",
        "training.chatcore_every=0",
        "training.final_chatcore=false",
        "training.sample_max_new_tokens=4",
        "data.buffer_size=8",
        # Include repeated tasks (`repeat: 2` and `repeat: 3`) to verify zero repeat-copy monitor leakage!
        "data.train_tasks=[{'type': 'smoltalk', 'split': 'train', 'repeat': 1}, {'type': 'mmlu', 'subset': 'auxiliary_train', 'split': 'train', 'repeat': 3}, {'type': 'identity', 'count': 12, 'repeat': 2}]",
        "data.val_tasks=[{'type': 'smoltalk', 'split': 'test', 'repeat': 1}]",
    ]

    # --- Arm B: Seamless Horizon-Free Continuous SFT ---
    seam_cfg = load_llm_sft_config(
        REPO_ROOT / "configs" / "sft_chat_quick_seamless.yaml",
        overrides=[
            *common_overrides,
            f"training.output_dir={tmp_path / 'sft_seamless'}",
            "training.carnot_monitor_convs=8",
        ],
    )
    seam_trainer = LLMSFTTrainer(seam_cfg, dataset_overrides=ds_map)

    # 1. Verify W_live vs W_EMA restoration & fallback order
    assert seam_trainer.restored_live_weights is True
    for k, p_cur in seam_trainer.raw_model.state_dict().items():
        assert torch.equal(p_cur, saved_live_sd[k]), f"W_live mismatch on {k}"
    assert len(seam_trainer._ema_shadow_fp32) == len(saved_ema_list)
    for t_cur, t_exp in zip(seam_trainer._ema_shadow_fp32, saved_ema_list, strict=True):
        assert torch.equal(t_cur, t_exp)
    # Confirm W_live and W_EMA are genuinely distinct tensors at handoff
    assert not torch.equal(
        seam_trainer._ema_live_params[0].float(),
        seam_trainer._ema_shadow_fp32[0],
    )

    # 2. Verify optimizer physics, torch_drift_buf warm-start, Law-12 caps (no double-inflation!), & Carnot handoff LR
    assert seam_trainer.warmstarted_optimizer is True
    assert seam_trainer.llm_cfg.optim.muon_equipartition is True
    assert seam_trainer.llm_cfg.optim.muon_subspace_torch is True
    assert seam_trainer.llm_cfg.optim.muon_torch_beta == pytest.approx(0.997)
    assert seam_trainer.llm_cfg.optim.muon_torch_trace_norm is True
    assert seam_trainer.llm_cfg.optim.muon_torch_alpha == pytest.approx(0.55)
    assert seam_trainer.llm_cfg.optim.muon_torch_normalize_rms is True
    assert seam_trainer.llm_cfg.optim.muon_torch_carnot_coupled is True
    assert seam_trainer.ema_shadow_decay == pytest.approx(0.996)
    assert seam_trainer.ema_elastic_pull == pytest.approx(0.04)

    assert seam_trainer.optimizer.muon_opt is not None
    for p_new, t_exp in zip(
        seam_trainer.optimizer.routing.muon_params,
        saved_torch_drift_bufs,
        strict=True,
    ):
        assert torch.equal(
            seam_trainer.optimizer.muon_opt.state[p_new]["torch_drift_buf"],
            t_exp,
        )

    assert seam_trainer.homeo_muon_cap == pytest.approx(ref_muon_cap)
    assert seam_trainer.homeo_adamw_cap == pytest.approx(ref_adamw_cap)
    assert seam_trainer._homeo_muon_wd_eff > 0.0

    expected_mult = init_carnot_c**0.70
    expected_muon_lr = 0.0085 * expected_mult
    expected_adamw_lr = 0.00085 * expected_mult
    assert seam_trainer._carnot_c == pytest.approx(init_carnot_c)
    assert seam_trainer.optimizer.current_lrs()["muon"] == pytest.approx(expected_muon_lr)
    assert seam_trainer.optimizer.current_lrs()["adamw"] == pytest.approx(expected_adamw_lr)
    assert seam_trainer.optimizer.current_lrs()["muon"] < 0.25 * 0.0085 * 0.25
    assert seam_trainer.optimizer.muon_opt.param_groups[0]["torch_carnot_c"] == pytest.approx(
        init_carnot_c
    )

    # 3. Verify zero Carnot monitor leakage into train_dataset (even across repeat=2 and repeat=3 tasks!)
    assert seam_trainer.carnot_mon_dataset is not None
    assert len(seam_trainer.carnot_mon_dataset) == 8
    assert len(seam_trainer.carnot_mon_batches) >= 1
    assert len(seam_trainer.carnot_mon_fingerprints) == 8
    assert len(seam_trainer.train_dataset) < seam_trainer.raw_train_dataset_size

    train_fps = {
        json.dumps(seam_trainer.train_dataset[i]["messages"], sort_keys=True, ensure_ascii=False)
        for i in range(len(seam_trainer.train_dataset))
    }
    assert seam_trainer.carnot_mon_fingerprints.isdisjoint(train_fps)

    # 4. Run 4-step seamless training loop and verify EMA beta >= 0.99 on step 1 + Carnot thermal-gap adaptation
    seam_final = seam_trainer.train()
    assert seam_final["step"] == 4

    seam_rows = [
        json.loads(ln)
        for ln in (seam_trainer.output_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    seam_train = [r for r in seam_rows if r["type"] == "train"]
    seam_eval = [r for r in seam_rows if r["type"] == "eval"]
    assert len(seam_train) == 4
    assert [r["step"] for r in seam_eval] == [0, 2, 4]

    # Step 1 uses exact Carnot handoff LR (zero warmup, zero 0.25x WSD jump!) and continuous EMA beta = 0.996!
    assert seam_train[0]["muon_lr"] == pytest.approx(expected_muon_lr, rel=1e-5)
    assert seam_train[0]["adamw_lr"] == pytest.approx(expected_adamw_lr, rel=1e-5)
    assert seam_train[0]["ema_beta_eff"] == pytest.approx(0.996, abs=1e-6)
    assert seam_train[0]["ema_beta_eff"] >= 0.99
    for req_train_key in (
        "carnot_c",
        "ema_beta_eff",
        "muon_frob",
        "adamw_frob",
        "homeo_muon_wd",
        "homeo_adamw_wd",
    ):
        assert req_train_key in seam_train[0]

    # Step 0 seeds monitor history without mutating handoff carnot_c; steps 2 & 4 adapt carnot_c!
    assert seam_eval[0]["carnot_c"] == pytest.approx(init_carnot_c, abs=1e-6)
    assert seam_eval[0]["carnot_mon_loss"] != seam_eval[0]["carnot_live_mon_loss"]
    assert seam_eval[1]["carnot_c"] != pytest.approx(seam_eval[0]["carnot_c"])
    for ev in seam_eval:
        for req_eval_key in (
            "carnot_c",
            "carnot_mon_loss",
            "carnot_live_mon_loss",
            "carnot_thermal_gap",
            "muon_frob",
            "adamw_frob",
            "homeo_muon_wd",
            "homeo_adamw_wd",
        ):
            assert req_eval_key in ev

    # Verify fallback to smooth `model_state_dict` (W_EMA) when `ema_shadow_fp32` is None in checkpoint
    no_list_ckpt = tmp_path / "pr107_no_ema_list" / "best.pt"
    save_llm_checkpoint(
        no_list_ckpt,
        model=ema_model,
        cfg=base_cfg,
        tokenizer_meta=chat_tokenizer.metadata(),
        optimizer=base_opt,
        live_model_state_dict=saved_live_sd,
        ema_shadow_fp32=None,
        trainer_state={"carnot_c": init_carnot_c, "homeo_muon_cap": ref_muon_cap},
        step=60_000,
    )
    fallback_cfg = seam_cfg.apply_overrides(
        [
            f"training.base_checkpoint={no_list_ckpt}",
            f"training.output_dir={tmp_path / 'sft_seamless_fallback'}",
        ]
    )
    fallback_trainer = LLMSFTTrainer(fallback_cfg, dataset_overrides=ds_map)
    for t_cur, t_exp in zip(fallback_trainer._ema_shadow_fp32, saved_ema_list, strict=True):
        assert torch.equal(t_cur, t_exp)
    for k, p_cur in fallback_trainer.raw_model.state_dict().items():
        assert torch.equal(p_cur, saved_live_sd[k])

    # --- Arm A Control: Verify `seamless=False` WSD behavior is 100% unchanged ---
    wsd_cfg = load_llm_sft_config(
        REPO_ROOT / "configs" / "sft_chat_quick.yaml",
        overrides=[
            *common_overrides,
            f"training.output_dir={tmp_path / 'sft_wsd_control'}",
        ],
    )
    wsd_trainer = LLMSFTTrainer(wsd_cfg, dataset_overrides=ds_map)
    assert wsd_trainer.seamless is False
    assert wsd_trainer.restored_live_weights is False
    assert wsd_trainer.warmstarted_optimizer is False
    assert wsd_trainer.llm_cfg.optim.muon_subspace_torch is False
    assert wsd_trainer.carnot_mon_dataset is None
    assert wsd_trainer.carnot_mon_batches == []
    assert len(wsd_trainer.train_dataset) == wsd_trainer.raw_train_dataset_size
    assert wsd_trainer.llm_cfg.optim.muon_lr == pytest.approx(0.0085 * 0.25)
    # WSD loads smooth model_state_dict (W_EMA), NOT W_live
    for k, p_cur in wsd_trainer.raw_model.state_dict().items():
        assert torch.equal(p_cur, ema_model.state_dict()[k])

    wsd_trainer.train()
    assert wsd_trainer._last_ema_beta_eff == pytest.approx((1.0 + 3) / (10.0 + 3))

    # Verify CLI `--seamless / --no-seamless` flags parse and toggle cleanly
    runner = CliRunner()
    help_res = runner.invoke(app, ["sft", "--help"])
    assert help_res.exit_code == 0
    assert "--seamless" in help_res.output and "--no-seamless" in help_res.output

    custom_id_path = tmp_path / "cli_conversations.jsonl"
    custom_id_path.write_text(
        "\n".join(
            json.dumps(
                [
                    {"role": "user", "content": f"CLI seamless question {i}?"},
                    {"role": "assistant", "content": f"CLI seamless answer {i}."},
                ]
            )
            for i in range(24)
        )
        + "\n",
        encoding="utf-8",
    )
    cli_out_dir = tmp_path / "sft_cli_seamless"
    cli_sft = runner.invoke(
        app,
        [
            "sft",
            "--config",
            str(REPO_ROOT / "configs" / "sft_chat_quick.yaml"),
            "--base",
            str(base_ckpt_path),
            "--output-dir",
            str(cli_out_dir),
            "--device",
            "cpu",
            "--no-compile",
            "--max-steps",
            "2",
            "--seamless",
            "--set",
            "training.archive_dir=null",
            "--set",
            "training.device_batch_size=2",
            "--set",
            "training.grad_accum_steps=1",
            "--set",
            "training.val_batches=1",
            "--set",
            "training.eval_every=2",
            "--set",
            "training.save_every=2",
            "--set",
            "training.chatcore_every=0",
            "--set",
            "training.final_chatcore=false",
            "--set",
            "training.sample_max_new_tokens=2",
            "--set",
            "training.carnot_monitor_convs=4",
            "--set",
            "data.buffer_size=4",
            "--set",
            f"data.train_tasks=[{{'type': 'custom_json', 'filepath': '{custom_id_path}', 'repeat': 1}}]",
            "--set",
            f"data.val_tasks=[{{'type': 'custom_json', 'filepath': '{custom_id_path}', 'repeat': 1}}]",
        ],
    )
    assert cli_sft.exit_code == 0, cli_sft.output
    cli_saved_sft = load_llm_sft_config(cli_out_dir / "sft_config.yaml")
    assert cli_saved_sft.training.seamless is True
    assert cli_saved_sft.training.ema_shadow_decay == pytest.approx(0.996)
    cli_saved_llm = PolyglotLLMConfig.from_yaml(cli_out_dir / "config.yaml")
    assert cli_saved_llm.optim.muon_subspace_torch is True
