"""CPU-only unit tests for `polyglot.llm.auto_consensus` (`Auto-Fan-Out` & Replay Ablations)."""

from __future__ import annotations

from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from polyglot.llm.auto_consensus import (
    AutoConsensusProblem,
    CandidateEvaluation,
    _content_to_plain_text,
    build_curriculum_replay_events,
    build_symmetric_verifiable_curriculum,
    check_candidate_hygiene,
    compute_picard_depth_signature,
    generate_deduplicated_fanout,
    run_auto_consensus_loop,
    run_controlled_optimizer_replay,
    select_diverse_consensus_candidates,
    select_intrinsic_unlabeled_consensus,
)
from polyglot.llm.chat import LLMChatEngine
from polyglot.llm.chat_train import ChatOnlineTrainer
from polyglot.llm.config import LLMModelConfig
from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.model.causal import CausalTransformer


def _build_looped_cpu_engine() -> tuple[LLMChatEngine, LLMTokenizer]:
    tok = LLMTokenizer.from_tiktoken("gpt2", add_chat_special_tokens=True)
    torch.manual_seed(9001)
    mcfg = LLMModelConfig(
        vocab_size=tok.vocab_size,
        d_model=64,
        n_heads=4,
        n_layers=4,
        n_loops=2,
        d_ff=128,
        ffn_type="relu_sq",
        max_seq_len=128,
    )
    model = CausalTransformer(mcfg)
    return LLMChatEngine(model, tok, device="cpu"), tok


def test_curriculum_verifiers_and_disjointness_from_blind_probes() -> None:
    """Ensure every procedural training problem verifies valid answers, rejects opposite polarity, and is disjoint from BLIND_PROBES_40."""
    from scripts.run_pr118a_surgical_decomposition_4090 import BLIND_PROBES_40

    blind_prompts = {p.prompt.strip().lower() for p in BLIND_PROBES_40}
    curriculum = build_symmetric_verifiable_curriculum(use_calculator_tools=True)
    assert len(curriculum) == 25
    assert sum(1 for p in curriculum if p.domain == "spatial_small") == 4
    assert sum(1 for p in curriculum if p.domain == "spatial_big") == 4

    for prob in curriculum:
        user_txt = prob.messages[-1]["content"].strip().lower()
        assert user_txt not in blind_prompts
        assert prob.verifier is not None
        for gold in prob.fallback_gold_candidates:
            gold_txt = _content_to_plain_text(gold)
            assert check_candidate_hygiene(user_txt, gold_txt, tokens=12)
            assert prob.verifier(gold_txt), f"Gold failed verifier on {prob.problem_id}: {gold_txt}"

    events = build_curriculum_replay_events(curriculum)
    assert len(events) == 25
    quant_ev = next(e for e in events if e["problem_id"] == "quant_1")
    assert isinstance(quant_ev["target_turn_candidates"][0], list)

    # Verify opposite-polarity rejection on paired spatial problems
    sp_small = next(p for p in curriculum if p.problem_id == "sp_small_1")
    sp_big = next(p for p in curriculum if p.problem_id == "sp_big_1")
    assert sp_small.verifier is not None and sp_big.verifier is not None
    assert sp_small.verifier("The nylon pouch was too small.") is True
    assert sp_small.verifier("The sleeping bag was too small.") is False
    assert sp_big.verifier("The sleeping bag was too large.") is True
    assert sp_big.verifier("The sleeping bag isn't too large.") is False
    assert sp_big.verifier("The nylon pouch was too small.") is False
    assert sp_big.verifier("The nylon pouch was too large.") is False
    assert (
        check_candidate_hygiene(
            "The wool blanket wouldn't slide into the laundry slot. Which object was too thick?",
            "The wool blanket didn't slip into the laundry slot. Which object was too thick?",
            tokens=16,
        )
        is False
    )


def test_hygiene_diversity_picard_signature_and_intrinsic_cluster() -> None:
    """Verify bluff/loop hygiene rejection, paraphrase diversity selection, and Looped K=2 Picard signature."""
    engine, _ = _build_looped_cpu_engine()
    trainer = ChatOnlineTrainer(engine)

    prompt = "Why do water droplets form on a cold glass?"
    assert not check_candidate_hygiene(
        prompt,
        "This is a concept that's been studied extensively by scientists, including Albert Einstein.",
        tokens=16,
    )
    assert not check_candidate_hygiene(
        prompt,
        "The glass is cold because it is cold and the glass is cold because it is cold.",
        tokens=18,
    )
    assert check_candidate_hygiene(
        prompt,
        "Humid air cools against the glass, causing water vapor to condense into droplets.",
        tokens=15,
    )

    conv = [
        {"role": "user", "content": prompt},
        {
            "role": "assistant",
            "content": "Water vapor in the air condenses on the cold glass.",
        },
    ]
    inp, lbl, _, _ = trainer.prepare_conversation_tensors(
        conv, target_message_indices=[1]
    )
    sig = compute_picard_depth_signature(engine.model, inp, lbl)
    assert sig.h_end_unit.shape == (64,)
    assert abs(float(sig.h_end_unit.norm().item()) - 1.0) < 1e-4
    assert sig.picard_gain == sig.pass1_nll - sig.pass2_nll

    # Test intrinsic cluster consensus vs dispersed noise
    u_anchor = torch.zeros(64)
    u_anchor[0] = 1.0
    u_near = torch.zeros(64)
    u_near[0] = 0.96
    u_near[1] = 0.28
    u_near = u_near / u_near.norm()
    u_orth = torch.zeros(64)
    u_orth[7] = 1.0

    cands = [
        CandidateEvaluation(
            text="Water vapor condenses into liquid on the cold glass surface.",
            content="Water vapor condenses into liquid on the cold glass surface.",
            tokens=11,
            seed=1,
            temperature=0.7,
            hygiene_ok=True,
            verified_ok=True,
            pass1_nll=3.2,
            pass2_nll=2.9,
            picard_gain=0.3,
            h_end_unit=u_anchor,
        ),
        CandidateEvaluation(
            text="Humid air cools near the glass and forms condensed water droplets.",
            content="Humid air cools near the glass and forms condensed water droplets.",
            tokens=12,
            seed=2,
            temperature=0.7,
            hygiene_ok=True,
            verified_ok=True,
            pass1_nll=3.1,
            pass2_nll=2.8,
            picard_gain=0.3,
            h_end_unit=u_near,
        ),
        CandidateEvaluation(
            text="Random unrelated hallucination about tectonic crust cycles.",
            content="Random unrelated hallucination about tectonic crust cycles.",
            tokens=9,
            seed=3,
            temperature=0.9,
            hygiene_ok=True,
            verified_ok=True,
            pass1_nll=5.0,
            pass2_nll=5.4,
            picard_gain=-0.4,
            h_end_unit=u_orth,
        ),
    ]
    chosen = select_intrinsic_unlabeled_consensus(
        cands, min_k=2, max_k=2, min_cluster_cosine=0.85, min_picard_gain=0.0
    )
    assert len(chosen) == 2
    assert all("condens" in c.text.lower() for c in chosen)
    assert len(select_diverse_consensus_candidates(cands[:2], min_k=2, max_k=2)) == 2


def test_auto_consensus_loop_circuit_breaker_and_optimizer_replay_modes() -> None:
    """Verify `generate_deduplicated_fanout`, `run_auto_consensus_loop` circuit breaker, and `run_controlled_optimizer_replay`."""
    engine, _ = _build_looped_cpu_engine()
    trainer = ChatOnlineTrainer(engine)

    fan_cands = generate_deduplicated_fanout(
        engine,
        [{"role": "user", "content": "Which is larger: a whale or an ant?"}],
        count=3,
        base_temperature=0.0,
        max_new_tokens=6,
    )
    assert len(fan_cands) == 3
    assert len({c["text"].strip() for c in fan_cands}) == 3

    # Test Auto-Consensus loop + Circuit Breaker rollback when val_bpb spikes
    bpb_readings = iter([1.0000, 1.0050, 1.0010, 1.0008])
    problems = build_symmetric_verifiable_curriculum()[:2]
    res = run_auto_consensus_loop(
        trainer,
        problems,
        fanout_count=2,
        min_consensus_k=2,
        max_new_tokens=10,
        lr_scale=0.8,
        allow_fallback_on_zero_pass=True,
        val_bpb_fn=lambda: next(bpb_readings),
        circuit_breaker_every=1,
        max_bpb_drift=0.0020,
    )
    assert res.problems_seen == 2
    assert res.problems_stepped == 2
    assert res.circuit_breaker_trips == 1

    # Test controlled optimizer replay across EquiMuon vs AdamW vs Sequential
    events = [
        {
            "event": "train",
            "messages": [
                {"role": "user", "content": "Which was too wide?"},
                {"role": "assistant", "content": "The truck was too wide."},
            ],
            "steps": 1,
            "lr_scale": 1.0,
            "target_message_indices": [1],
            "target_turn_candidates": [
                "The truck was too wide.",
                "The delivery truck exceeded the archway width.",
            ],
        }
    ]
    for opt_mode, cons_mode in (
        ("equimuon_torch", "accumulated"),
        ("equimuon_no_torch", "sequential_unaveraged"),
        ("adamw_all", "single_first"),
    ):
        eng_i, _ = _build_looped_cpu_engine()
        tr_i = ChatOnlineTrainer(eng_i)
        out = run_controlled_optimizer_replay(
            tr_i,
            events,
            optimizer_mode=opt_mode,  # type: ignore[arg-type]
            consensus_mode=cons_mode,  # type: ignore[arg-type]
            readout_lr_mult=1.0 / 12.0,
        )
        assert out["steps_executed"] >= 1
        assert out["mean_loss_after"] < out["mean_loss_before"]
        assert out["mean_grad_norm"] > 0.0
