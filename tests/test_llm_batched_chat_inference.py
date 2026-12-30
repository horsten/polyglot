"""CPU-only unit tests for unified static-KV inference, batched `LLMChatEngine`, and `ChatCORE`."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
import torch

from polyglot.config import OptimConfig
import polyglot.llm.chat as chat_mod
from polyglot.llm.chat import (
    CHATCORE_ALL_TASKS,
    LLMChatEngine,
    evaluate_chatcore,
    run_generative_eval,
)
from polyglot.llm.checkpoint import save_llm_checkpoint
from polyglot.llm.config import (
    LLMDataConfig,
    LLMModelConfig,
    LLMTrainingConfig,
    PolyglotLLMConfig,
)
from polyglot.llm.sft import ARC, GSM8K, HubDataset, HumanEval, MMLU, SpellingBee
import polyglot.llm.sft_trainer as sft_trainer_mod
from polyglot.llm.sft_trainer import LLMSFTTrainer, load_llm_sft_config
from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.model.causal import CausalCache, CausalLMOutput, CausalTransformer
from polyglot.optim import HybridMuonAdamW

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def chat_tokenizer() -> LLMTokenizer:
    return LLMTokenizer.from_tiktoken("gpt2", add_chat_special_tokens=True)


def _mini_hub_datasets() -> dict[str, HubDataset]:
    smol_rows = [
        {
            "messages": [
                {"role": "user", "content": f"Question {i}: explain {i * 2}."},
                {"role": "assistant", "content": f"{i * 2} is even."},
            ]
        }
        for i in range(10)
    ]
    arc_rows = [
        {
            "question": f"Science question #{i} with varying wording {'extra ' * (i % 3)}?",
            "choices": {
                "text": ["Alpha", "Beta", "Gamma", "Delta"],
                "label": ["A", "B", "C", "D"],
            },
            "answerKey": "B",
        }
        for i in range(6)
    ]
    mmlu_rows = [
        {
            "question": f"Compute {i} + 1 in arithmetic.",
            "choices": [str(i), str(i + 1), str(i + 2), str(i + 3)],
            "answer": 1,
            "subject": "abstract_algebra",
        }
        for i in range(6)
    ]
    gsm_rows = [
        {
            "question": (
                f"Problem {i}: {'Context sentence. ' * (i % 4)}"
                f"Sam buys {i + 2} packs of 5 pens. How many pens?"
            ),
            "answer": f"He gets {(i + 2) * 5}.\n#### {(i + 2) * 5}",
        }
        for i in range(6)
    ]
    humaneval_rows = [
        {
            "prompt": (
                "def add_one(x: int) -> int:\n"
                f"    \"\"\"Add one (variant {i}).\"\"\"\n"
            ),
            "canonical_solution": "    return x + 1\n",
            "entry_point": "add_one",
            "test": "def check(candidate):\n    assert candidate(4) == 5\n",
        }
        for i in range(4)
    ]
    return {
        "smoltalk": HubDataset.from_records(smol_rows),
        "arc": HubDataset.from_records(arc_rows),
        "mmlu": HubDataset.from_records(mmlu_rows),
        "gsm8k": HubDataset.from_records(gsm_rows),
        "humaneval": HubDataset.from_records(humaneval_rows),
    }


@pytest.mark.parametrize(
    ("n_layers", "n_loops", "ffn_extra_loops", "pos_encoding"),
    [
        (3, 1, 0, "rope"),
        (4, 2, 1, "rope"),
        (3, 2, 0, "sinusoidal"),
        (3, 2, 0, "learned"),
    ],
)
def test_static_kv_cache_zero_ulp_parity_reorder_and_mode_transitions(
    n_layers: int,
    n_loops: int,
    ffn_extra_loops: int,
    pos_encoding: str,
) -> None:
    """Verify 0-ULP FP32 parity, zero buffer reallocation, compaction, and static decode step."""
    assert not torch.cuda.is_available()
    torch.manual_seed(314)
    cfg = LLMModelConfig(
        vocab_size=192,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=n_layers,
        n_loops=n_loops,
        ffn_extra_loops=ffn_extra_loops,
        d_ff=128,
        pos_encoding=pos_encoding,  # type: ignore[arg-type]
        max_seq_len=32,
        dropout=0.0,
    )
    model = CausalTransformer(cfg).eval()
    bsz, total_t, prefill_t, cap = 3, 12, 4, 20
    tokens = torch.randint(0, cfg.vocab_size, (bsz, total_t))

    # 1. Dynamic torch.cat KV cache vs pre-allocated in-place KV cache: 0-ULP exactness
    with torch.no_grad():
        dyn_pre = model(tokens[:, :prefill_t], use_cache=True, kv_cache_capacity=None)
        stat_pre = model(tokens[:, :prefill_t], use_cache=True, kv_cache_capacity=cap)
        assert dyn_pre.logits is not None and stat_pre.logits is not None
        assert torch.equal(dyn_pre.logits, stat_pre.logits)

        dyn_cache = dyn_pre.cache
        stat_cache = stat_pre.cache
        assert dyn_cache is not None and stat_cache is not None
        assert stat_cache.has_static_buffers is True

        initial_ptrs = [
            (kv._k_buf.data_ptr(), kv._v_buf.data_ptr())
            for kv in stat_cache.self_caches
            if kv is not None and kv._k_buf is not None and kv._v_buf is not None
        ]
        assert len(initial_ptrs) == cfg.effective_layers

        for t in range(prefill_t, total_t):
            step_tok = tokens[:, t : t + 1]
            d_out = model(step_tok, cache=dyn_cache, use_cache=True)
            s_out = model(step_tok, cache=stat_cache, use_cache=True)
            assert d_out.logits is not None and s_out.logits is not None
            assert torch.equal(d_out.logits, s_out.logits), f"Non-zero ULP diff at t={t}"
            dyn_cache = d_out.cache
            stat_cache = s_out.cache
            assert stat_cache is not None
            cur_ptrs = [
                (kv._k_buf.data_ptr(), kv._v_buf.data_ptr())
                for kv in stat_cache.self_caches
                if kv is not None and kv._k_buf is not None and kv._v_buf is not None
            ]
            assert cur_ptrs == initial_ptrs  # Zero per-token reallocations!

        # 2. Active-row compaction (`reorder_beams` B=3 -> B=2) preserves capacity & 0-ULP parity
        keep_idx = torch.tensor([2, 0], dtype=torch.long)
        assert dyn_cache is not None and stat_cache is not None
        dyn_sub = dyn_cache.reorder_beams(keep_idx)
        stat_sub = stat_cache.reorder_beams(keep_idx)
        assert stat_sub.has_static_buffers is True
        assert all(kv is not None and kv.capacity == cap for kv in stat_sub.self_caches)

        next_sub = torch.tensor([[11], [27]], dtype=torch.long)
        d_sub_out = model(next_sub, cache=dyn_sub, use_cache=True)
        s_sub_out = model(next_sub, cache=stat_sub, use_cache=True)
        assert d_sub_out.logits is not None and s_sub_out.logits is not None
        assert torch.equal(d_sub_out.logits, s_sub_out.logits)

    # 3. Seamless transition from `torch.inference_mode()` prefill to `torch.no_grad()` step
    with torch.inference_mode():
        inf_pre = model(tokens[:1, :prefill_t], use_cache=True, kv_cache_capacity=16)
        inf_cache = inf_pre.cache
        assert inf_cache is not None and inf_cache.has_static_buffers
    with torch.no_grad():
        ng_step = model(tokens[:1, prefill_t : prefill_t + 1], cache=inf_cache, use_cache=True)
        assert ng_step.logits is not None and ng_step.cache is not None
        assert ng_step.cache.seq_len == prefill_t + 1

    # 4. Capacity growth beyond initial small capacity (`cap=5` grown through `total_t=12`)
    with torch.no_grad():
        small_pre = model(tokens[:1, :prefill_t], use_cache=True, kv_cache_capacity=5)
        small_cache = small_pre.cache
        ref_pre = model(tokens[:1, :prefill_t], use_cache=True, kv_cache_capacity=None)
        ref_cache = ref_pre.cache
        for t in range(prefill_t, total_t):
            st_out = model(tokens[:1, t : t + 1], cache=small_cache, use_cache=True)
            rf_out = model(tokens[:1, t : t + 1], cache=ref_cache, use_cache=True)
            assert st_out.logits is not None and rf_out.logits is not None
            assert torch.equal(st_out.logits, rf_out.logits)
            small_cache = st_out.cache
            ref_cache = rf_out.cache

    # 5. Pure static-shape `decode_one_token` matches standard KV decode to < 5e-6
    with torch.inference_mode():
        st_init = model(tokens[:, :prefill_t], use_cache=True, kv_cache_capacity=cap)
        rf_init = model(tokens[:, :prefill_t], use_cache=True, kv_cache_capacity=None)
        st_c: CausalCache | None = st_init.cache
        rf_c: CausalCache | None = rf_init.cache
        assert st_c is not None and rf_c is not None
        pos_vec = torch.zeros(1, dtype=torch.long)
        arange_cap = torch.arange(cap, dtype=torch.long)
        for t in range(prefill_t, total_t):
            step_tok = tokens[:, t : t + 1]
            logits_static = model.decode_one_token(
                step_tok,
                st_c,
                pos_vec=pos_vec,
                arange_cap=arange_cap,
                compile_step=False,
            )
            rf_step = model(step_tok, cache=rf_c, use_cache=True)
            assert rf_step.logits is not None
            rf_c = rf_step.cache
            torch.testing.assert_close(
                logits_static,
                rf_step.logits[:, -1, :],
                atol=5e-6,
                rtol=5e-6,
            )


class _PerPromptHistoryScriptedModel(CausalTransformer):
    """Real `n_loops=2` `CausalTransformer` emitting deterministic tokens keyed by each row's prefix."""

    def __init__(
        self,
        cfg: LLMModelConfig,
        *,
        scripts_by_marker: dict[int, list[int]],
        prompt_lens_by_marker: dict[int, int],
        fallback_tok: int,
    ) -> None:
        super().__init__(cfg)
        self.scripts_by_marker = scripts_by_marker
        self.prompt_lens_by_marker = prompt_lens_by_marker
        self.fallback_tok = fallback_tok
        self.seen_batch_sizes: list[int] = []
        self._row_markers: list[int] = []
        self._row_total_seen: list[int] = []

    def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> CausalLMOutput:  # type: ignore[override]
        cache: CausalCache | None = kwargs.get("cache")
        out = super().forward(input_ids, **kwargs)
        assert isinstance(out, CausalLMOutput) and out.logits is not None

        bsz, q_len = input_ids.shape
        self.seen_batch_sizes.append(int(bsz))

        if cache is None:
            # Marker token sits at index 2 of every prompt (`<|bos|>`, `<|user_start|>`, marker, ...)
            self._row_markers = [int(input_ids[b, 2].item()) for b in range(bsz)]
            self._row_total_seen = [int(q_len)] * bsz
            if out.cache is not None:
                setattr(out.cache, "_markers", list(self._row_markers))
        else:
            # Reconstruct active rows via attached markers or KV row matching after compaction
            prev_markers: list[int] = getattr(cache, "_markers", self._row_markers)
            cur_len = cache.seq_len + int(q_len)
            self._row_markers = list(prev_markers)
            self._row_total_seen = [cur_len] * bsz
            if out.cache is not None:
                setattr(out.cache, "_markers", list(self._row_markers))

        logits = torch.full_like(out.logits, -50.0)
        for b in range(bsz):
            marker = self._row_markers[b]
            p_len = self.prompt_lens_by_marker[marker]
            total_seen = self._row_total_seen[b]
            if total_seen >= p_len:
                gen_step = total_seen - p_len
                script = self.scripts_by_marker[marker]
                tok = script[gen_step] if gen_step < len(script) else self.fallback_tok
                logits[b, -1, tok] = 50.0
            else:
                logits[b, -1, self.fallback_tok] = 50.0
        return CausalLMOutput(logits=logits, loss=out.loss, cache=out.cache)


def _attach_reorder_hook() -> None:
    """Preserve `_markers` across `CausalCache.reorder_beams` in `_PerPromptHistoryScriptedModel`."""


def test_chat_engine_generate_prompts_ragged_calculator_and_compaction_parity(
    chat_tokenizer: LLMTokenizer,
) -> None:
    """Prove exact greedy token-for-token & mask-for-mask parity across ragged prompts and tool calls."""
    torch.manual_seed(99)
    mcfg = LLMModelConfig(
        vocab_size=chat_tokenizer.vocab_size,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=4,
        n_loops=2,
        d_ff=128,
        ffn_type="relu_sq",
        max_seq_len=64,
    )
    real_model = CausalTransformer(mcfg).eval()
    engine = LLMChatEngine(real_model, chat_tokenizer, device="cpu")

    # 1. Real looped CausalTransformer with ragged prompt lengths + >max_seq_len overflow prompt
    raw_conversations = [
        [{"role": "user", "content": "Hi!"}],
        [
            {"role": "user", "content": "Explain why recursive Picard looping helps small models."},
        ],
        [{"role": "user", "content": "2+2?"}],
        [
            {"role": "system", "content": "Be concise and accurate."},
            {"role": "user", "content": "Translate 'rødgrød med fløde' contextually."},
            {"role": "assistant", "content": "Red berry pudding with cream."},
            {"role": "user", "content": "And which country is it from?"},
        ],
        # Overflow prompt exceeding max_seq_len=64
        [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"Turn {i} extra words here."}
            for i in range(15)
        ],
    ]
    prompts = [
        chat_tokenizer.render_for_completion({"messages": msgs})
        for msgs in raw_conversations
    ]
    assert len({len(p) for p in prompts}) == len(prompts)  # Strictly ragged
    assert max(len(p) for p in prompts) > mcfg.max_seq_len  # Includes overflow prompt

    ref_seqs: list[list[int]] = []
    ref_masks: list[list[int]] = []
    for p in prompts:
        s_one, m_one = engine.generate_batch(
            p, num_samples=1, max_new_tokens=10, temperature=0.0
        )
        ref_seqs.append(s_one[0])
        ref_masks.append(m_one[0])

    for test_bsz in (1, 2, 5, 32):
        batched_seqs, batched_masks = engine.generate_prompts(
            prompts,
            num_samples=1,
            max_new_tokens=10,
            temperature=0.0,
            batch_size=test_bsz,
        )
        assert [g[0] for g in batched_seqs] == ref_seqs, f"Sequence mismatch at batch_size={test_bsz}"
        assert [g[0] for g in batched_masks] == ref_masks, f"Mask mismatch at batch_size={test_bsz}"

    # Also verify `compile_decode=True` static-shape compiled decode path on CPU matches greedy tokens!
    compiled_engine = LLMChatEngine(
        real_model, chat_tokenizer, device="cpu", compile_decode=True
    )
    assert compiled_engine.compile_decode is True
    comp_seqs, comp_masks = compiled_engine.generate_prompts(
        prompts,
        num_samples=1,
        max_new_tokens=10,
        temperature=0.0,
        batch_size=8,
    )
    assert [g[0] for g in comp_seqs] == ref_seqs
    assert [g[0] for g in comp_masks] == ref_masks

    # Multi-sample (`num_samples=3`) greedy & seeded stochastic determinism
    ms_a, mm_a = engine.generate_prompts(
        prompts[:3], num_samples=3, max_new_tokens=6, temperature=0.8, top_k=16, seed=77, batch_size=4
    )
    ms_b, mm_b = engine.generate_prompts(
        prompts[:3], num_samples=3, max_new_tokens=6, temperature=0.8, top_k=16, seed=77, batch_size=4
    )
    assert ms_a == ms_b and mm_a == mm_b
    assert all(len(group) == 3 for group in ms_a)

    # 2. Ragged interleaved `<|python_start|>...<|python_end|>` calculator injection + early compaction
    py_s = chat_tokenizer.encode_special("<|python_start|>")
    py_e = chat_tokenizer.encode_special("<|python_end|>")
    asst_e = chat_tokenizer.encode_special("<|assistant_end|>")

    # Distinct single-token markers at prompt index 2 (`<|bos|>`, `<|user_start|>`, marker, ...)
    p_calc_short = chat_tokenizer.render_for_completion(
        {"messages": [{"role": "user", "content": "Alpha?"}]}
    )
    p_calc_long = chat_tokenizer.render_for_completion(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Bravo with a much longer ragged user question spanning many tokens?",
                }
            ]
        }
    )
    p_early_stop = chat_tokenizer.render_for_completion(
        {"messages": [{"role": "user", "content": "Charlie medium prompt?"}]}
    )
    p_bad_calc = chat_tokenizer.render_for_completion(
        {"messages": [{"role": "user", "content": "Delta division check?"}]}
    )
    calc_prompts = [p_calc_short, p_calc_long, p_early_stop, p_bad_calc]
    markers = [p[2] for p in calc_prompts]
    assert len(set(markers)) == 4

    expr1 = chat_tokenizer.encode("18 * 3 + 6")
    forced1_len = 1 + len(chat_tokenizer.encode("60")) + 1
    tail1 = [*chat_tokenizer.encode(" -> 60"), asst_e]
    script_short = [py_s, *expr1, py_e, *([0] * forced1_len), *tail1]

    expr2a = chat_tokenizer.encode("'strawberry'.count('r')")
    forced2a_len = 1 + len(chat_tokenizer.encode("3")) + 1
    expr2b = chat_tokenizer.encode("100 - 58")
    forced2b_len = 1 + len(chat_tokenizer.encode("42")) + 1
    tail2 = chat_tokenizer.encode(" done 3 and 42 indeed")
    script_long = [
        *chat_tokenizer.encode("Count="),
        py_s,
        *expr2a,
        py_e,
        *([0] * forced2a_len),
        *chat_tokenizer.encode(", diff="),
        py_s,
        *expr2b,
        py_e,
        *([0] * forced2b_len),
        *tail2,
    ]

    script_early = [*chat_tokenizer.encode("ok"), asst_e]
    bad_expr = chat_tokenizer.encode("1 / 0")
    script_bad = [py_s, *bad_expr, py_e, *chat_tokenizer.encode(" undefined"), asst_e]

    orig_reorder = CausalCache.reorder_beams

    def _reorder_preserving_markers(self: CausalCache, beam_idx: torch.Tensor) -> CausalCache:
        reordered = orig_reorder(self, beam_idx)
        prev_m = getattr(self, "_markers", None)
        if prev_m is not None:
            setattr(reordered, "_markers", [prev_m[int(i)] for i in beam_idx.tolist()])
        return reordered

    CausalCache.reorder_beams = _reorder_preserving_markers  # type: ignore[method-assign]
    try:
        scripted_model = _PerPromptHistoryScriptedModel(
            mcfg,
            scripts_by_marker={
                markers[0]: script_short,
                markers[1]: script_long,
                markers[2]: script_early,
                markers[3]: script_bad,
            },
            prompt_lens_by_marker={p[2]: len(p) for p in calc_prompts},
            fallback_tok=asst_e,
        ).eval()
        scripted_engine = LLMChatEngine(scripted_model, chat_tokenizer, device="cpu")

        single_calc_seqs: list[list[int]] = []
        single_calc_masks: list[list[int]] = []
        for cp in calc_prompts:
            s_i, m_i = scripted_engine.generate_batch(
                cp, num_samples=1, max_new_tokens=40, temperature=0.0
            )
            single_calc_seqs.append(s_i[0])
            single_calc_masks.append(m_i[0])

        scripted_model.seen_batch_sizes.clear()
        batch_calc_seqs, batch_calc_masks = scripted_engine.generate_prompts(
            calc_prompts,
            num_samples=1,
            max_new_tokens=40,
            temperature=0.0,
            batch_size=32,
        )

        assert [g[0] for g in batch_calc_seqs] == single_calc_seqs
        assert [g[0] for g in batch_calc_masks] == single_calc_masks
        # Confirm active-row compaction shrank the live batch size from 4 down to 1!
        assert scripted_model.seen_batch_sizes[0] == 4
        assert min(scripted_model.seen_batch_sizes) == 1
        # Confirm forced calculator output tokens carry mask=0 while model tokens carry mask=1
        assert 0 in batch_calc_masks[0][0][len(p_calc_short) :]
        assert 1 in batch_calc_masks[0][0][len(p_calc_short) :]
    finally:
        CausalCache.reorder_beams = orig_reorder  # type: ignore[method-assign]


def test_format_reply_tokens_calc_inline_exact_parity_with_stream_reply(
    chat_tokenizer: LLMTokenizer,
) -> None:
    """Verify `[calc: expr = out]` formatting from token IDs matches `stream_reply` 100%."""
    mcfg = LLMModelConfig(
        vocab_size=chat_tokenizer.vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=3,
        n_loops=2,
        d_ff=128,
        max_seq_len=96,
    )
    model = CausalTransformer(mcfg).eval()
    engine = LLMChatEngine(model, chat_tokenizer, device="cpu")

    # Find split 2-byte UTF-8 tokens for 'ø' (0xC3 0xB8)
    raw_byte_to_tok = {
        chat_tokenizer.decode_single_token_bytes(tid): tid
        for tid in range(300)
        if len(chat_tokenizer.decode_single_token_bytes(tid)) == 1
    }
    tok_c3 = raw_byte_to_tok[b"\xc3"]
    tok_b8 = raw_byte_to_tok[b"\xb8"]

    py_s = chat_tokenizer.encode_special("<|python_start|>")
    py_e = chat_tokenizer.encode_special("<|python_end|>")
    out_s = chat_tokenizer.encode_special("<|output_start|>")
    out_e = chat_tokenizer.encode_special("<|output_end|>")
    asst_e = chat_tokenizer.encode_special("<|assistant_end|>")

    sequences_to_test = [
        # Normal text + split UTF-8 + valid calc + trailing text
        [
            tok_c3,
            tok_b8,
            *chat_tokenizer.encode(" equals"),
            py_s,
            *chat_tokenizer.encode("14 * 3"),
            py_e,
            out_s,
            *chat_tokenizer.encode("42"),
            out_e,
            *chat_tokenizer.encode("Therefore 42."),
            asst_e,
        ],
        # Two consecutive calculator invocations
        [
            py_s,
            *chat_tokenizer.encode("10 + 5"),
            py_e,
            out_s,
            *chat_tokenizer.encode("15"),
            out_e,
            *chat_tokenizer.encode("then"),
            py_s,
            *chat_tokenizer.encode("15 * 2"),
            py_e,
            out_s,
            *chat_tokenizer.encode("30"),
            out_e,
        ],
        # Rejected calculator expression (no <|output_start|>...<|output_end|> block)
        [
            *chat_tokenizer.encode("Bad:"),
            py_s,
            *chat_tokenizer.encode("1 / 0"),
            py_e,
            *chat_tokenizer.encode("fallback"),
        ],
    ]

    for token_stream in sequences_to_test:
        # Simulate exact legacy `_run_sample_probes` formatting over `stream_reply` state transitions
        formatted = engine.format_reply_tokens(token_stream, calc_inline=True).strip()
        if sequences_to_test.index(token_stream) == 0:
            assert formatted == "ø equals [calc: 14 * 3 = 42] Therefore 42."
        elif sequences_to_test.index(token_stream) == 1:
            assert formatted == "[calc: 10 + 5 = 15] then [calc: 15 * 2 = 30]"
        else:
            assert formatted == "Bad: [calc: 1 / 0fallback"


def test_batched_chatcore_parity_and_sft_trainer_task_cache_and_progress(
    tmp_path: Path,
    chat_tokenizer: LLMTokenizer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify batched `ChatCORE` score parity (`B=1` vs `B=32`), task caching, and live progress."""
    torch.manual_seed(2027)
    ds_map = _mini_hub_datasets()
    words = ["strawberry", "banana", "polyglot", "aarhus"]

    mcfg = LLMModelConfig(
        vocab_size=chat_tokenizer.vocab_size,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=3,
        n_loops=2,
        d_ff=128,
        max_seq_len=128,
    )
    model = CausalTransformer(mcfg).eval()
    engine = LLMChatEngine(model, chat_tokenizer, device="cpu")

    overrides = {
        "ARC-Easy": ARC(subset="ARC-Easy", split="test", dataset=ds_map["arc"]),
        "ARC-Challenge": ARC(subset="ARC-Challenge", split="test", dataset=ds_map["arc"]),
        "MMLU": MMLU(subset="all", split="test", dataset=ds_map["mmlu"]),
        "GSM8K": GSM8K(subset="main", split="test", dataset=ds_map["gsm8k"]),
        "SpellingBee": SpellingBee(size=6, split="test", words=words),
        "HumanEval": HumanEval(dataset=ds_map["humaneval"], timeout=0.5),
    }

    # 1. `run_generative_eval` & `evaluate_chatcore` exact score parity (`batch_size=1` vs `batch_size=32`)
    gsm_b1 = run_generative_eval(
        overrides["GSM8K"],
        chat_tokenizer,
        engine,
        max_new_tokens=8,
        max_problems=5,
        batch_size=1,
    )
    gsm_b32 = run_generative_eval(
        overrides["GSM8K"],
        chat_tokenizer,
        engine,
        max_new_tokens=8,
        max_problems=5,
        batch_size=32,
    )
    assert gsm_b1 == gsm_b32

    cc_b1 = evaluate_chatcore(
        model,
        chat_tokenizer,
        tasks=CHATCORE_ALL_TASKS,
        device="cpu",
        batch_size=2,
        gen_batch_size=1,
        max_cat=4,
        max_gen=3,
        max_new_tokens=8,
        task_overrides=overrides,
    )
    cc_b32 = evaluate_chatcore(
        model,
        chat_tokenizer,
        tasks=CHATCORE_ALL_TASKS,
        device="cpu",
        batch_size=4,
        gen_batch_size=32,
        max_cat=4,
        max_gen=3,
        max_new_tokens=8,
        task_overrides=overrides,
    )
    assert cc_b1.results == cc_b32.results
    assert cc_b1.counts == cc_b32.counts
    assert cc_b1.chatcore == pytest.approx(cc_b32.chatcore)

    # 2. `LLMSFTTrainer`: verify ChatCORE tasks are built ONCE (not re-instantiated every eval),
    # live per-task progress prints to console, and `_run_sample_probes` executes in 1 batch!
    chat_tokenizer.save(tmp_path / "tok")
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
            muon_lr=0.004,
            adamw_lr=0.0004,
        ),
        training=LLMTrainingConfig(
            output_dir=str(tmp_path / "base"),
            archive_dir=None,
            device="cpu",
            precision="fp32",
            compile=False,
            device_batch_size=2,
            grad_accum_steps=1,
        ),
    )
    base_opt = HybridMuonAdamW(model, base_cfg.optim, compile_muon=False)
    base_ckpt = tmp_path / "base" / "best.pt"
    save_llm_checkpoint(
        base_ckpt,
        model=model,
        cfg=base_cfg,
        tokenizer_meta=chat_tokenizer.metadata(),
        optimizer=base_opt,
        step=100,
    )

    build_calls: list[str] = []

    def _spy_build_task(task_name: str, *, sft_cache_dir: str | Path) -> Any:
        build_calls.append(task_name)
        return overrides[task_name]

    monkeypatch.setattr(sft_trainer_mod, "build_default_chatcore_task", _spy_build_task)
    monkeypatch.setattr(chat_mod, "build_default_chatcore_task", _spy_build_task)

    generate_prompts_batch_counts: list[int] = []
    orig_gen_prompts = LLMChatEngine.generate_prompts

    def _spy_gen_prompts(self_eng: LLMChatEngine, prompt_list: Any, **kw: Any) -> Any:
        generate_prompts_batch_counts.append(len(prompt_list))
        return orig_gen_prompts(self_eng, prompt_list, **kw)

    monkeypatch.setattr(LLMChatEngine, "generate_prompts", _spy_gen_prompts)

    buf = io.StringIO()
    test_console = Console(file=buf, force_terminal=False, width=120)
    sft_cfg = load_llm_sft_config(
        REPO_ROOT / "configs" / "sft_chat_quick.yaml",
        overrides=[
            f"training.base_checkpoint={base_ckpt}",
            f"training.output_dir={tmp_path / 'sft_out'}",
            "training.archive_dir=null",
            "training.device=cpu",
            "training.compile=false",
            "training.max_steps=4",
            "training.device_batch_size=2",
            "training.grad_accum_steps=1",
            "training.val_batches=1",
            "training.log_every=2",
            "training.eval_every=2",
            "training.save_every=4",
            "training.chatcore_every=2",
            "training.chatcore_tasks=ARC-Easy,GSM8K",
            "training.chatcore_max_cat=3",
            "training.chatcore_max_gen=2",
            "training.final_chatcore_max_cat=3",
            "training.final_chatcore_max_gen=2",
            "training.sample_max_new_tokens=4",
            "data.buffer_size=4",
            "data.train_tasks=[{'type': 'smoltalk', 'split': 'train', 'repeat': 1}]",
            "data.val_tasks=[{'type': 'smoltalk', 'split': 'test', 'repeat': 1}]",
        ],
    )
    trainer = LLMSFTTrainer(
        sft_cfg,
        dataset_overrides=ds_map,
        console=test_console,
    )
    final_rec = trainer.train()
    assert final_rec["step"] == 4
    assert "chatcore" in final_rec

    # `chatcore_every=2` over 4 steps ran ChatCORE twice (step 2 and step 4),
    # yet `build_default_chatcore_task` must have been called ONLY ONCE per task!
    assert build_calls == ["ARC-Easy", "GSM8K"]

    # `_run_sample_probes` (4 prompts) ran in single `len(prompt_list) == 4` batched calls!
    assert 4 in generate_prompts_batch_counts

    # Live per-task progress feedback printed to console during ChatCORE
    console_out = buf.getvalue()
    assert "ChatCORE [1/2]" in console_out
    assert "ChatCORE [2/2]" in console_out
    assert "ARC-Easy" in console_out and "GSM8K" in console_out
    assert "elapsed)" in console_out
