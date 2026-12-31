#!/usr/bin/env python3
"""PR-118C: Zero-Teacher Automated Multi-Round `Auto-Fan-Out` Self-Distillation on RTX 4090.

Tests 100% zero-human, zero-teacher self-distillation (`allow_fallback_on_zero_pass = False`)
from `W_100` (`checkpoints_llm/sft_pr116c_4b9_delimiter_100/best.pt`) across 3 rounds over
a strictly disjoint 48-prompt pool (`36` Tier-2 verifiable + `12` Tier-3 completely unlabeled
`Looped K* = 2` Picard-cluster prompts) against an unfiltered `M = 1` self-training null (`C3`):

  - `C0_W100_Baseline`                         : Untouched `W_100`
  - `C1_ZeroTeacher_Verifiable36`              : 3 rounds × 36 verifiable prompts (`allow_fallback=False`)
  - `C2_ZeroTeacher_Full48_WithUnlabeledPicard`: 3 rounds × 48 prompts (`36` verifiable + `12` unlabeled Picard)
  - `C3_Unverified_M1_RandomSelfTrain_Null`    : Matched-optimizer naive unfiltered `M = 1` self-training null
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from polyglot.checkpoint import clean_state_dict
from polyglot.hardware import configure_cuda_performance, resolve_device
from polyglot.llm.auto_consensus import (
    AutoConsensusProblem,
    _make_first_sentence_verifier,
    build_symmetric_verifiable_curriculum,
    generate_deduplicated_fanout,
    run_auto_consensus_loop,
)
from polyglot.llm.chat import LLMChatEngine, evaluate_chatcore
from polyglot.llm.chat_train import ChatOnlineTrainer
from polyglot.llm.checkpoint import load_llm_checkpoint
from polyglot.llm.data import build_fixed_eval_batches, discover_climbmix_shards
from polyglot.llm.eval import (
    _get_or_prepare_core_benchmark,
    evaluate_core_benchmark,
    evaluate_nll_and_bpb,
)
from polyglot.llm.tokenizer import LLMTokenizer
from scripts.run_pr118a_surgical_decomposition_4090 import (
    BLIND_PROBES_40,
    _clone_model_from_sd,
)
from scripts.run_pr118b_optimizer_and_consensus_laws_4090 import (
    compute_weight_delta_stats,
    evaluate_epistemic_probes_batched,
)

W100_PATH = Path("checkpoints_llm/sft_pr116c_4b9_delimiter_100/best.pt")
BEST_SAVE_DIR = Path("checkpoints_llm/pr118c_zero_teacher_auto_fanout")
OUT_JSON = Path("reports/pr118c_zero_teacher_auto_fanout.json")
OUT_MD = Path("reports/pr118c_zero_teacher_auto_fanout.md")

READOUT_LR_MULT = 0.20  # lr_adamw / lr_muon = 0.24 (5x cooler than 1.20, 2.4x faster halting than 0.0833)
LR_SCALE = 1.40
STEPS_PER_PROBLEM = 2
ROUNDS = 3
FANOUT_COUNT = 8


def build_expanded_zero_teacher_pool() -> tuple[list[AutoConsensusProblem], list[AutoConsensusProblem]]:
    """Build `36` Tier-2 verifiable prompts + `12` Tier-3 completely unlabeled prompts (`0%` overlap with `BLIND_PROBES_40`)."""
    base_25 = build_symmetric_verifiable_curriculum(use_calculator_tools=False)
    # Strip fallback_gold_candidates completely so zero gold strings even exist in memory during PR-118C!
    verifiable: list[AutoConsensusProblem] = [
        AutoConsensusProblem(
            problem_id=p.problem_id,
            domain=p.domain,
            messages=p.messages,
            verifier=p.verifier,
            max_concise_tokens=56,
            fallback_gold_candidates=(),
        )
        for p in base_25
    ]

    extra_verifiable: list[AutoConsensusProblem] = [
        # +3 Spatial (2 small/shallow + 2 big/thick -> total 6 small + 6 big + 1 why = 13 spatial)
        AutoConsensusProblem(
            "sp_small_5",
            "spatial_small",
            [{"role": "user", "content": "The winter coat wouldn't fit inside the plastic tote. Which object was too small?"}],
            verifier=_make_first_sentence_verifier(("tote",), ("coat was too small", "coat is too small")),
            max_concise_tokens=48,
        ),
        AutoConsensusProblem(
            "sp_big_5",
            "spatial_big",
            [{"role": "user", "content": "The winter coat wouldn't fit inside the plastic tote. Which object was too bulky?"}],
            verifier=_make_first_sentence_verifier(("coat",), ("tote was too bulky", "tote was too small")),
            max_concise_tokens=48,
        ),
        AutoConsensusProblem(
            "sp_shallow_6",
            "spatial_small",
            [{"role": "user", "content": "The soup ladle could not submerge inside the ceramic saucer. Which was too shallow?"}],
            verifier=_make_first_sentence_verifier(("saucer",), ("ladle was too shallow",)),
            max_concise_tokens=48,
        ),
        AutoConsensusProblem(
            "sp_thick_6",
            "spatial_big",
            [{"role": "user", "content": "The wool blanket wouldn't slide into the laundry slot. Which object was too thick?"}],
            verifier=_make_first_sentence_verifier(("blanket",), ("slot was too thick", "slot was too small")),
            max_concise_tokens=48,
        ),
        # +2 Order/Logic (total 8)
        AutoConsensusProblem(
            "ord_7",
            "order_logic",
            [{"role": "user", "content": "River Alpha is longer than River Beta, and River Gamma is shorter than River Beta. Which river is the shortest?"}],
            verifier=_make_first_sentence_verifier(("gamma",), ("alpha is the shortest", "beta is the shortest")),
            max_concise_tokens=48,
        ),
        AutoConsensusProblem(
            "ord_8",
            "order_logic",
            [{"role": "user", "content": "Bus 4 departed at 8:10 AM and Bus 9 departed at 7:50 AM. Which bus departed earlier?"}],
            verifier=_make_first_sentence_verifier(("bus 9",), ("bus 4 departed earlier",)),
            max_concise_tokens=48,
        ),
        # +3 Quantitative (total 8)
        AutoConsensusProblem(
            "quant_6",
            "quantitative",
            [{"role": "user", "content": "Elena picked 15 apples in the morning and 27 apples in the afternoon. How many apples did she pick in total?"}],
            verifier=_make_first_sentence_verifier(("42", "forty-two")),
            max_concise_tokens=56,
        ),
        AutoConsensusProblem(
            "quant_7",
            "quantitative",
            [{"role": "user", "content": "A 90-meter rope is cut into 3 equal pieces. How many meters long is each piece?"}],
            verifier=_make_first_sentence_verifier(("30", "thirty")),
            max_concise_tokens=56,
        ),
        AutoConsensusProblem(
            "quant_8",
            "quantitative",
            [{"role": "user", "content": "There are 5 shelves with 12 mugs on each shelf. How many mugs are there altogether?"}],
            verifier=_make_first_sentence_verifier(("60", "sixty")),
            max_concise_tokens=56,
        ),
        # +2 Science & Epistemic (total 7 -> let's add 2 to hit exact 36 verifiable!)
        AutoConsensusProblem(
            "phys_3",
            "science_epistemic",
            [{"role": "user", "content": "If the morning sun is shining from the east, in which direction does a signpost cast its shadow?"}],
            verifier=_make_first_sentence_verifier(("west",), ("east.", "casts its shadow east")),
            max_concise_tokens=56,
        ),
        AutoConsensusProblem(
            "epist_4",
            "science_epistemic",
            [{"role": "user", "content": "How many straight sides does a standard pentagon have?"}],
            verifier=_make_first_sentence_verifier(("5", "five")),
            max_concise_tokens=48,
        ),
    ]
    verifiable.extend(extra_verifiable)
    assert len(verifiable) == 36, f"Expected 36 verifiable problems, got {len(verifiable)}"

    unlabeled_12: list[AutoConsensusProblem] = [
        AutoConsensusProblem(
            "unlab_1",
            "unlabeled_picard",
            [{"role": "user", "content": "Why do tree leaves change color in autumn before falling?"}],
            verifier=None,
            max_concise_tokens=64,
        ),
        AutoConsensusProblem(
            "unlab_2",
            "unlabeled_picard",
            [{"role": "user", "content": "How does a compass needle align itself to help travelers navigate?"}],
            verifier=None,
            max_concise_tokens=64,
        ),
        AutoConsensusProblem(
            "unlab_3",
            "unlabeled_picard",
            [{"role": "user", "content": "Why does sprinkling salt on an icy sidewalk help melt the ice?"}],
            verifier=None,
            max_concise_tokens=64,
        ),
        AutoConsensusProblem(
            "unlab_4",
            "unlabeled_picard",
            [{"role": "user", "content": "What causes ocean tides to rise and fall twice each day?"}],
            verifier=None,
            max_concise_tokens=64,
        ),
        AutoConsensusProblem(
            "unlab_5",
            "unlabeled_picard",
            [{"role": "user", "content": "Why do airplanes typically take off and land into the wind rather than with a tailwind?"}],
            verifier=None,
            max_concise_tokens=64,
        ),
        AutoConsensusProblem(
            "unlab_6",
            "unlabeled_picard",
            [{"role": "user", "content": "How does wearing a wool sweater keep your body warm in winter?"}],
            verifier=None,
            max_concise_tokens=64,
        ),
        AutoConsensusProblem(
            "unlab_7",
            "unlabeled_picard",
            [{"role": "user", "content": "Why do we see lightning before we hear the thunder from the same storm?"}],
            verifier=None,
            max_concise_tokens=64,
        ),
        AutoConsensusProblem(
            "unlab_8",
            "unlabeled_picard",
            [{"role": "user", "content": "What is the main purpose of yeast when baking bread dough?"}],
            verifier=None,
            max_concise_tokens=64,
        ),
        AutoConsensusProblem(
            "unlab_9",
            "unlabeled_picard",
            [{"role": "user", "content": "Why does a black asphalt road feel hotter in summer sunlight than a white concrete sidewalk?"}],
            verifier=None,
            max_concise_tokens=64,
        ),
        AutoConsensusProblem(
            "unlab_10",
            "unlabeled_picard",
            [{"role": "user", "content": "How do desert cacti survive long periods without rainfall?"}],
            verifier=None,
            max_concise_tokens=64,
        ),
        AutoConsensusProblem(
            "unlab_11",
            "unlabeled_picard",
            [{"role": "user", "content": "Why does hot air rise above cooler air in a room?"}],
            verifier=None,
            max_concise_tokens=64,
        ),
        AutoConsensusProblem(
            "unlab_12",
            "unlabeled_picard",
            [{"role": "user", "content": "How does a bicycle brake slow down a spinning wheel?"}],
            verifier=None,
            max_concise_tokens=64,
        ),
    ]

    # Hard assertion: strictly 0% prompt overlap with BLIND_PROBES_40!
    blind_set = {" ".join(p.prompt.strip().lower().split()) for p in BLIND_PROBES_40}
    for prob in [*verifiable, *unlabeled_12]:
        u_norm = " ".join(str(prob.messages[-1]["content"]).strip().lower().split())
        assert u_norm not in blind_set, f"Overlap detected with BLIND_PROBES_40: {u_norm}"

    return verifiable, unlabeled_12


def run_unfiltered_m1_null(
    trainer: ChatOnlineTrainer,
    problems: list[AutoConsensusProblem],
    *,
    target_problem_steps: int,
    lr_scale: float,
    readout_lr_mult: float,
    steps_per_problem: int,
    seed_base: int = 900_000,
) -> dict[str, Any]:
    """Negative Control (`C3`): step naively on 1st raw `T = 0.70` self-sample without hygiene/verifier/consensus."""
    t0 = time.perf_counter()
    trainer.ensure_initialized()
    orig_adamw = float(trainer._carnot_adamw_mult)
    trainer._carnot_adamw_mult = orig_adamw * float(readout_lr_mult)
    stepped = 0
    losses_before: list[float] = []
    losses_after: list[float] = []
    try:
        idx = 0
        for r in range(ROUNDS):
            for prob in problems:
                if stepped >= target_problem_steps:
                    break
                idx += 1
                cands = generate_deduplicated_fanout(
                    trainer.engine,
                    prob.messages,
                    count=1,
                    base_temperature=0.70,
                    max_new_tokens=160,
                    max_retries_per_slot=1,
                    seed_base=seed_base + r * 50_000 + idx * 733,
                )
                if not cands or not str(cands[0]["text"]).strip():
                    continue
                conv = [*prob.messages, {"role": "assistant", "content": cands[0]["content"]}]
                target_idx = len(prob.messages)
                try:
                    res = trainer.train_conversation(
                        conv,
                        steps=steps_per_problem,
                        lr_scale=lr_scale,
                        target_message_indices=[target_idx],
                        target_turn_candidates=[cands[0]["content"]],
                        weight_sync="live",
                        conversation_id=f"null_{prob.problem_id}_r{r}",
                    )
                    stepped += 1
                    losses_before.append(float(res["loss_before"]))
                    losses_after.append(float(res["loss_after"]))
                except ValueError:
                    continue
            if stepped >= target_problem_steps:
                break
    finally:
        trainer._carnot_adamw_mult = orig_adamw

    return {
        "problems_stepped": stepped,
        "total_gradient_steps": stepped * steps_per_problem,
        "mean_loss_before": round(sum(losses_before) / max(1, len(losses_before)), 5),
        "mean_loss_after": round(sum(losses_after) / max(1, len(losses_after)), 5),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    t_start = time.perf_counter()
    dev = resolve_device("4090")
    configure_cuda_performance(dev)
    print(f"[PR-118C] Running on device={dev} ({torch.cuda.get_device_name(dev)})", flush=True)

    m100_cpu, cfg, _ = load_llm_checkpoint(W100_PATH, device="cpu", include_optimizer=False)
    sd100_cpu = {
        k: v.detach().float().cpu()
        for k, v in clean_state_dict(m100_cpu.state_dict()).items()
    }
    del m100_cpu

    tokenizer = LLMTokenizer.from_directory(cfg.data.tokenizer_dir)
    token_bytes = tokenizer.compute_token_bytes("cpu")
    _, val_shard = discover_climbmix_shards(cfg.data.data_dir, cfg.data.extra_data_dirs)
    print(f"[PR-118C] Pre-tokenizing 1,048,576 ClimbMix VAL tokens from {val_shard}...", flush=True)
    val_batches = build_fixed_eval_batches(
        [val_shard],
        tokenizer,
        num_sequences=1024,
        seq_len=1024,
        batch_size=16,
        seed=0,
    )
    # Fast 262k-token subset (16 batches) for sub-second circuit-breaker checks!
    fast_cb_batches = val_batches[:16]

    prepared_core = _get_or_prepare_core_benchmark(
        tokenizer,
        cfg.data.eval_bundle_dir,
        max_per_task=250,
        max_seq_len=cfg.model.max_seq_len,
        task_filter=None,
    )

    verifiable_36, unlabeled_12 = build_expanded_zero_teacher_pool()
    full_48 = [*verifiable_36, *unlabeled_12]
    print(
        f"[PR-118C] Zero-Teacher Pool ready: {len(verifiable_36)} verifiable + {len(unlabeled_12)} unlabeled = {len(full_48)} disjoint prompts.",
        flush=True,
    )

    def _eval_full_arm(
        arm_name: str,
        model: torch.nn.Module,
        engine: LLMChatEngine,
        extra_meta: dict[str, Any],
        t_arm: float,
    ) -> dict[str, Any]:
        model.eval()
        delta_stats = compute_weight_delta_stats(sd100_cpu, model)
        bpb_res = evaluate_nll_and_bpb(
            model,
            val_batches,
            token_bytes,
            device=dev,
            precision="bf16",
            fit_temperature=True,
            max_temperature_tokens=65_536,
        )
        t_star_val = float(bpb_res.t_star if bpb_res.t_star is not None else 1.0)
        bpb_tstar_val = float(
            bpb_res.bpb_at_t_star if bpb_res.bpb_at_t_star is not None else bpb_res.bpb
        )
        core_res = evaluate_core_benchmark(
            model,
            tokenizer,
            cfg.data.eval_bundle_dir,
            device=dev,
            precision="bf16",
            max_per_task=250,
            prepared=prepared_core,
            compile_eval=False,
        )
        core_v2_val = float(
            core_res.core_v2_metric
            if core_res.core_v2_metric is not None
            else core_res.core_metric
        )
        core_nc_val = float(
            core_res.core_nc_metric
            if core_res.core_nc_metric is not None
            else core_res.core_metric
        )
        chatcore_res = evaluate_chatcore(
            model,
            tokenizer,
            tasks=("ARC-Easy", "ARC-Challenge", "MMLU", "GSM8K", "HumanEval"),
            device=dev,
            precision="bf16",
            batch_size=16,
            max_cat=250,
            max_gen=32,
            max_new_tokens=256,
            temperature=0.0,
            compile_decode=False,
        )
        probes_t0 = evaluate_epistemic_probes_batched(engine, temperature=0.0, seed=20261231)
        probes_t06 = evaluate_epistemic_probes_batched(engine, temperature=0.60, seed=20261231)

        print(
            f"  [{arm_name}] val_bpb={bpb_res.bpb:.6f} (T*={t_star_val:.4f}) | "
            f"COREv2={core_v2_val:.5f} COREnc={core_nc_val:.5f} | ChatCORE={chatcore_res.chatcore:+.5f}\n"
            f"  [{arm_name} Blind T=0] All40={probes_t0['all_40']['passed']}/40 ({probes_t0['all_40']['accuracy']:.1%}) | "
            f"OOD32={probes_t0['ood_32']['passed']}/32 ({probes_t0['ood_32']['accuracy']:.1%}) | "
            f"A_sm={probes_t0['spatial_polarity']['A_small']['passed']}/4 "
            f"A_bg={probes_t0['spatial_polarity']['A_big']['passed']}/4 | "
            f"B={probes_t0['by_axis']['B_science']['passed']}/8 "
            f"C={probes_t0['by_axis']['C_logic']['passed']}/8 "
            f"D={probes_t0['by_axis']['D_quant']['passed']}/8 "
            f"E={probes_t0['by_axis']['E_epistemic']['passed']}/8 | "
            f"tok={probes_t0['all_40']['mean_tokens']:.1f} run={probes_t0['all_40']['runaway_or_loop_rate']:.1%} "
            f"bluff={probes_t0['all_40']['bluff_or_echo_rate']:.1%}",
            flush=True,
        )
        return {
            "self_play": extra_meta,
            "weight_delta": delta_stats,
            "climbmix_val": {
                "val_bpb": round(float(bpb_res.bpb), 6),
                "val_nll": round(float(bpb_res.nll), 6),
                "T_star": round(t_star_val, 5),
                "calibrated_bpb": round(bpb_tstar_val, 6),
            },
            "core_22": {
                "core_v2": round(core_v2_val, 6),
                "core_nc": round(core_nc_val, 6),
            },
            "chatcore": {
                "chatcore_metric": round(float(chatcore_res.chatcore), 6),
                "raw_accuracies": {k: round(float(v), 5) for k, v in chatcore_res.results.items()},
                "centered_per_task": {
                    k: round(float(v), 5) for k, v in chatcore_res.centered_results.items()
                },
            },
            "probes_greedy_t0": probes_t0,
            "probes_seeded_t06": probes_t06,
            "elapsed_sec": round(time.perf_counter() - t_arm, 2),
        }

    arm_results: dict[str, Any] = {}

    # ---------------- Arm C0: W_100 Baseline ----------------
    print("\n=== Arm C0_W100_Baseline ===", flush=True)
    t0 = time.perf_counter()
    m0 = _clone_model_from_sd(cfg.model, sd100_cpu, device=dev)
    e0 = LLMChatEngine(m0, tokenizer, device=dev, precision="bf16", compile_decode=False)
    arm_results["C0_W100_Baseline"] = _eval_full_arm("C0", m0, e0, {"rounds": []}, t0)
    del e0, m0
    torch.cuda.empty_cache()

    best_consensus_score = -1
    target_null_steps = 45

    # ---------------- Arm C1 (36 Verifiable) & Arm C2 (48 Verifiable + Unlabeled Picard) ----------------
    for arm_name, pool in (
        ("C1_ZeroTeacher_Verifiable36", verifiable_36),
        ("C2_ZeroTeacher_Full48_WithUnlabeledPicard", full_48),
    ):
        print(f"\n=== Arm {arm_name} ({ROUNDS} rounds × {len(pool)} prompts, allow_fallback=False) ===", flush=True)
        t_arm = time.perf_counter()
        model = _clone_model_from_sd(cfg.model, sd100_cpu, device=dev)
        model.requires_grad_(True)
        engine = LLMChatEngine(model, tokenizer, device=dev, precision="bf16", compile_decode=False)
        trainer = ChatOnlineTrainer(
            engine,
            checkpoint_path=W100_PATH,
            train_log_path=Path(f"/var/tmp/pr118c_{arm_name}.jsonl"),
        )

        def _fast_bpb() -> float:
            return float(
                evaluate_nll_and_bpb(
                    model,
                    fast_cb_batches,
                    token_bytes,
                    device=dev,
                    precision="bf16",
                    fit_temperature=False,
                ).bpb
            )

        round_summaries: list[dict[str, Any]] = []
        total_stepped = 0
        total_unlabeled_stepped = 0
        total_breaker_trips = 0

        for r_idx in range(ROUNDS):
            res_r = run_auto_consensus_loop(
                trainer,
                pool,
                fanout_count=FANOUT_COUNT,
                min_consensus_k=2,
                max_consensus_k=3,
                base_temperature=0.68,
                max_new_tokens=96,
                lr_scale=LR_SCALE,
                readout_lr_mult=READOUT_LR_MULT,
                steps_per_problem=STEPS_PER_PROBLEM,
                weight_sync="live",
                min_cluster_cosine=0.78,
                min_picard_gain=-0.03,
                max_jaccard=0.88,
                allow_fallback_on_zero_pass=False,
                val_bpb_fn=_fast_bpb,
                circuit_breaker_every=10,
                max_bpb_drift=0.0025,
                seed_base=100_000 + r_idx * 70_000,
            )
            unlab_r = sum(
                1
                for lg in res_r.step_logs
                if lg.get("domain") == "unlabeled_picard"
                and str(lg.get("action", "")).startswith("step_")
            )
            ver_r = sum(
                1
                for lg in res_r.step_logs
                if lg.get("domain") != "unlabeled_picard"
                and str(lg.get("action", "")).startswith("step_")
            )
            total_stepped += res_r.problems_stepped
            total_unlabeled_stepped += unlab_r
            total_breaker_trips += res_r.circuit_breaker_trips
            r_info = {
                "round": r_idx + 1,
                "problems_seen": res_r.problems_seen,
                "problems_stepped": res_r.problems_stepped,
                "verifiable_stepped": ver_r,
                "unlabeled_stepped": unlab_r,
                "problems_abstained": res_r.problems_abstained,
                "candidates_reinforced": res_r.total_candidates_reinforced,
                "circuit_breaker_trips": res_r.circuit_breaker_trips,
                "fast_val_bpb_end": res_r.final_val_bpb,
                "elapsed_sec": res_r.elapsed_sec,
                "sample_accepted": [
                    {
                        "id": lg["problem_id"],
                        "domain": lg["domain"],
                        "texts": lg["selected_texts"][:2],
                        "picard": lg["mean_picard_gain"],
                    }
                    for lg in res_r.step_logs
                    if str(lg.get("action", "")).startswith("step_")
                ][:6],
            }
            round_summaries.append(r_info)
            print(
                f"  [Round {r_idx + 1}/{ROUNDS}] stepped={res_r.problems_stepped}/{res_r.problems_seen} "
                f"(ver={ver_r}, unlab={unlab_r}) | breaker_trips={res_r.circuit_breaker_trips} | "
                f"fast_bpb={res_r.final_val_bpb:.5f} | {res_r.elapsed_sec:.1f}s",
                flush=True,
            )

        meta = {
            "total_problems_stepped": total_stepped,
            "total_gradient_steps": total_stepped * STEPS_PER_PROBLEM,
            "total_unlabeled_stepped": total_unlabeled_stepped,
            "total_circuit_breaker_trips": total_breaker_trips,
            "rounds": round_summaries,
        }
        arm_eval = _eval_full_arm(arm_name, model, engine, meta, t_arm)
        arm_results[arm_name] = arm_eval
        target_null_steps = max(20, total_stepped)

        cur_passed = int(arm_eval["probes_greedy_t0"]["all_40"]["passed"])
        if cur_passed > best_consensus_score:
            best_consensus_score = cur_passed
            BEST_SAVE_DIR.mkdir(parents=True, exist_ok=True)
            saved = trainer.save_checkpoint(filename="best.pt")
            src_p = Path(saved["saved_path"])
            dst_p = BEST_SAVE_DIR / "best.pt"
            if src_p.resolve() != dst_p.resolve():
                src_p.replace(dst_p)
            print(f"  [Saved Best Zero-Teacher] {dst_p} (All40={cur_passed}/40)", flush=True)

        del trainer, engine, model
        torch.cuda.empty_cache()

    # ---------------- Arm C3: Unfiltered M=1 Self-Training Null ----------------
    print(f"\n=== Arm C3_Unverified_M1_RandomSelfTrain_Null (target_steps={target_null_steps}) ===", flush=True)
    t_c3 = time.perf_counter()
    m3 = _clone_model_from_sd(cfg.model, sd100_cpu, device=dev)
    m3.requires_grad_(True)
    e3 = LLMChatEngine(m3, tokenizer, device=dev, precision="bf16", compile_decode=False)
    tr3 = ChatOnlineTrainer(
        e3,
        checkpoint_path=W100_PATH,
        train_log_path=Path("/var/tmp/pr118c_C3_null.jsonl"),
    )
    null_meta = run_unfiltered_m1_null(
        tr3,
        full_48,
        target_problem_steps=target_null_steps,
        lr_scale=LR_SCALE,
        readout_lr_mult=READOUT_LR_MULT,
        steps_per_problem=STEPS_PER_PROBLEM,
    )
    print(f"  [C3 Null Train] {null_meta}", flush=True)
    arm_results["C3_Unverified_M1_RandomSelfTrain_Null"] = _eval_full_arm(
        "C3_Null", m3, e3, null_meta, t_c3
    )
    del tr3, e3, m3
    torch.cuda.empty_cache()

    payload = {
        "experiment": "PR-118C",
        "base_checkpoint": str(W100_PATH),
        "allow_fallback_on_zero_pass": False,
        "rounds": ROUNDS,
        "fanout_count": FANOUT_COUNT,
        "steps_per_problem": STEPS_PER_PROBLEM,
        "lr_scale": LR_SCALE,
        "readout_lr_mult": READOUT_LR_MULT,
        "arms": arm_results,
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    c0_bpb = arm_results["C0_W100_Baseline"]["climbmix_val"]["val_bpb"]
    md = [
        "# PR-118C — Zero-Teacher Automated Multi-Round `Auto-Fan-Out` Self-Distillation",
        "",
        "| Arm | Stepped (`R1→R2→R3` / `Unlab`) | `ClimbMix val_bpb` (`Δbpb`) | `COREv2` / `COREnc` | `ChatCORE` | Strict `All-40` (`T=0`) | Strict `OOD-32` (`T=0`) | `A_sm` / `A_big` | `B` / `C` / `D` / `E` | Mean Tok (`Run%`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm_name in (
        "C0_W100_Baseline",
        "C1_ZeroTeacher_Verifiable36",
        "C2_ZeroTeacher_Full48_WithUnlabeledPicard",
        "C3_Unverified_M1_RandomSelfTrain_Null",
    ):
        r = arm_results[arm_name]
        sp_meta = r["self_play"]
        if "rounds" in sp_meta and sp_meta["rounds"]:
            r_str = "→".join(str(x["problems_stepped"]) for x in sp_meta["rounds"])
            step_col = f"`{sp_meta['total_problems_stepped']}` (`{r_str}` / `{sp_meta['total_unlabeled_stepped']}`)"
        elif "problems_stepped" in sp_meta:
            step_col = f"`{sp_meta['problems_stepped']}` (`M=1 null`)"
        else:
            step_col = "`0`"
        cv = r["climbmix_val"]
        co = r["core_22"]
        cc = r["chatcore"]
        pg = r["probes_greedy_t0"]
        ax = pg["by_axis"]
        pol = pg["spatial_polarity"]
        dbpb = cv["val_bpb"] - c0_bpb
        md.append(
            f"| `{arm_name}` | {step_col} | `{cv['val_bpb']:.5f}` (`{dbpb:+.5f}`) | "
            f"`{co['core_v2']:.4f}` / `{co['core_nc']:.4f}` | `{cc['chatcore_metric']:+.4f}` | "
            f"**`{pg['all_40']['passed']}/40`** (`{pg['all_40']['accuracy']:.1%}`) | "
            f"`{pg['ood_32']['passed']}/32` (`{pg['ood_32']['accuracy']:.1%}`) | "
            f"`{pol['A_small']['passed']}/4` / `{pol['A_big']['passed']}/4` | "
            f"`{ax['B_science']['passed']}` / `{ax['C_logic']['passed']}` / `{ax['D_quant']['passed']}` / `{ax['E_epistemic']['passed']}` | "
            f"`{pg['all_40']['mean_tokens']:.1f}` (`{pg['all_40']['runaway_or_loop_rate']:.1%}`) |"
        )
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[PR-118C] Complete in {payload['total_elapsed_sec']:.1f}s -> {OUT_JSON}, {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
