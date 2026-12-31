#!/usr/bin/env python3
"""PR-118D: Law-8 Readout Impedance (`1/12`) + Negation/Echo-Guarded Zero-Teacher `Auto-Fan-Out`.

Tests the 3 exact algorithmic fixes isolated by `PR-118C` starting from `W_100`
(`checkpoints_llm/sft_pr116c_4b9_delimiter_100/best.pt`, `allow_fallback_on_zero_pass = False`):
  1. `readout_lr_mult = 1/12` (`lr_adamw / lr_muon = 0.1000`, exact Law-8 impedance)
  2. Trailing-`?` & prompt-question-echo rejection in `check_candidate_hygiene`
  3. Negation-guarded entity-predicate verification in `_make_first_sentence_verifier`
  4. Persistent cross-round `W_100`-anchored 4-step rolling `ClimbMix val_bpb` circuit breaker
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
from polyglot.llm.auto_consensus import run_auto_consensus_loop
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
from scripts.run_pr118a_surgical_decomposition_4090 import _clone_model_from_sd
from scripts.run_pr118b_optimizer_and_consensus_laws_4090 import (
    compute_weight_delta_stats,
    evaluate_epistemic_probes_batched,
)
from scripts.run_pr118c_zero_teacher_auto_fanout_4090 import (
    build_expanded_zero_teacher_pool,
)

W100_PATH = Path("checkpoints_llm/sft_pr116c_4b9_delimiter_100/best.pt")
C0_C3_REF_JSON = Path("reports/pr118c_zero_teacher_auto_fanout.json")
BEST_SAVE_DIR = Path("checkpoints_llm/pr118d_law8_zero_teacher_autofanout")
OUT_JSON = Path("reports/pr118d_law8_negation_guarded_autofanout.json")
OUT_MD = Path("reports/pr118d_law8_negation_guarded_autofanout.md")

LAW8_READOUT_LR_MULT = 1.0 / 12.0
LR_SCALE = 1.40
STEPS_PER_PROBLEM = 2
ROUNDS = 4
FANOUT_COUNT = 8


def main() -> None:
    t_start = time.perf_counter()
    dev = resolve_device("4090")
    configure_cuda_performance(dev)
    print(f"[PR-118D] Running on device={dev} ({torch.cuda.get_device_name(dev)})", flush=True)

    m100_cpu, cfg, _ = load_llm_checkpoint(W100_PATH, device="cpu", include_optimizer=False)
    sd100_cpu = {
        k: v.detach().float().cpu()
        for k, v in clean_state_dict(m100_cpu.state_dict()).items()
    }
    del m100_cpu

    tokenizer = LLMTokenizer.from_directory(cfg.data.tokenizer_dir)
    token_bytes = tokenizer.compute_token_bytes("cpu")
    _, val_shard = discover_climbmix_shards(cfg.data.data_dir, cfg.data.extra_data_dirs)
    print(f"[PR-118D] Pre-tokenizing 1,048,576 ClimbMix VAL tokens from {val_shard}...", flush=True)
    val_batches = build_fixed_eval_batches(
        [val_shard],
        tokenizer,
        num_sequences=1024,
        seq_len=1024,
        batch_size=16,
        seed=0,
    )
    fast_cb_batches = val_batches[:16]
    prepared_core = _get_or_prepare_core_benchmark(
        tokenizer,
        cfg.data.eval_bundle_dir,
        max_per_task=250,
        max_seq_len=cfg.model.max_seq_len,
        task_filter=None,
    )

    # Rebuild 36 verifiable + 12 unlabeled pool using the upgraded negation-guarded verifiers!
    verifiable_36, unlabeled_12 = build_expanded_zero_teacher_pool()
    full_48 = [*verifiable_36, *unlabeled_12]

    ref_data = json.loads(C0_C3_REF_JSON.read_text(encoding="utf-8"))
    c0_ref = ref_data["arms"]["C0_W100_Baseline"]
    c3_ref = ref_data["arms"]["C3_Unverified_M1_RandomSelfTrain_Null"]

    arm_results: dict[str, Any] = {
        "C0_W100_Baseline": c0_ref,
    }
    best_passed = -1

    for arm_name, pool in (
        ("D1_ZeroTeacher_Verifiable36_Law8", verifiable_36),
        ("D2_ZeroTeacher_Full48_Picard_Law8", full_48),
    ):
        print(f"\n=== Arm {arm_name} ({ROUNDS} rounds × {len(pool)} prompts, readout_lr_mult=1/12) ===", flush=True)
        t_arm = time.perf_counter()
        model = _clone_model_from_sd(cfg.model, sd100_cpu, device=dev)
        model.requires_grad_(True)
        engine = LLMChatEngine(model, tokenizer, device=dev, precision="bf16", compile_decode=False)
        trainer = ChatOnlineTrainer(
            engine,
            checkpoint_path=W100_PATH,
            train_log_path=Path(f"/var/tmp/pr118d_{arm_name}.jsonl"),
        )

        anchor_fast_bpb = float(
            evaluate_nll_and_bpb(
                model,
                fast_cb_batches,
                token_bytes,
                device=dev,
                precision="bf16",
                fit_temperature=False,
            ).bpb
        )

        def _anchored_bpb_delta_guard() -> float:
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
        total_verifiable_stepped = 0
        total_unlabeled_stepped = 0
        total_breaker_trips = 0

        for r_idx in range(ROUNDS):
            cur_start_bpb = _anchored_bpb_delta_guard()
            # Keep ceiling strictly anchored to W_100's initial fast_bpb + 0.0025 across ALL 4 rounds!
            rem_budget = max(0.0005, (anchor_fast_bpb + 0.0025) - cur_start_bpb)
            res_r = run_auto_consensus_loop(
                trainer,
                pool,
                fanout_count=FANOUT_COUNT,
                min_consensus_k=2,
                max_consensus_k=3,
                base_temperature=0.68,
                max_new_tokens=96,
                lr_scale=LR_SCALE,
                readout_lr_mult=LAW8_READOUT_LR_MULT,
                steps_per_problem=STEPS_PER_PROBLEM,
                weight_sync="live",
                min_cluster_cosine=0.78,
                min_picard_gain=-0.03,
                max_jaccard=0.88,
                allow_fallback_on_zero_pass=False,
                val_bpb_fn=_anchored_bpb_delta_guard,
                circuit_breaker_every=4,
                max_bpb_drift=rem_budget,
                seed_base=200_000 + r_idx * 70_000,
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
            total_verifiable_stepped += ver_r
            total_unlabeled_stepped += unlab_r
            total_breaker_trips += res_r.circuit_breaker_trips
            round_summaries.append(
                {
                    "round": r_idx + 1,
                    "problems_seen": res_r.problems_seen,
                    "problems_stepped": res_r.problems_stepped,
                    "verifiable_stepped": ver_r,
                    "unlabeled_stepped": unlab_r,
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
            )
            print(
                f"  [Round {r_idx + 1}/{ROUNDS}] stepped={res_r.problems_stepped}/{res_r.problems_seen} "
                f"(ver={ver_r}, unlab={unlab_r}) | breaker_trips={res_r.circuit_breaker_trips} | "
                f"fast_bpb={res_r.final_val_bpb:.5f} (anchor={anchor_fast_bpb:.5f}) | {res_r.elapsed_sec:.1f}s",
                flush=True,
            )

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

        arm_results[arm_name] = {
            "self_play": {
                "total_problems_stepped": total_stepped,
                "total_verifiable_stepped": total_verifiable_stepped,
                "total_unlabeled_stepped": total_unlabeled_stepped,
                "total_gradient_steps": total_stepped * STEPS_PER_PROBLEM,
                "total_circuit_breaker_trips": total_breaker_trips,
                "rounds": round_summaries,
            },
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

        cur_passed = int(probes_t0["all_40"]["passed"])
        if cur_passed > best_passed:
            best_passed = cur_passed
            BEST_SAVE_DIR.mkdir(parents=True, exist_ok=True)
            saved = trainer.save_checkpoint(filename="best.pt")
            src_p = Path(saved["saved_path"])
            dst_p = BEST_SAVE_DIR / "best.pt"
            if src_p.resolve() != dst_p.resolve():
                src_p.replace(dst_p)
            print(f"  [Saved Best Law-8 Zero-Teacher] {dst_p} (All40={cur_passed}/40)", flush=True)

        del trainer, engine, model
        torch.cuda.empty_cache()

    arm_results["C3_Unverified_M1_RandomSelfTrain_Null"] = c3_ref

    payload = {
        "experiment": "PR-118D",
        "base_checkpoint": str(W100_PATH),
        "allow_fallback_on_zero_pass": False,
        "rounds": ROUNDS,
        "readout_lr_mult": LAW8_READOUT_LR_MULT,
        "lr_scale": LR_SCALE,
        "steps_per_problem": STEPS_PER_PROBLEM,
        "arms": arm_results,
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    c0_bpb = c0_ref["climbmix_val"]["val_bpb"]
    md = [
        "# PR-118D — Law-8 Readout Impedance (`1/12`) + Negation/Echo-Guarded Zero-Teacher `Auto-Fan-Out`",
        "",
        "| Arm | Stepped (`Ver` / `Unlab` / `Trips`) | `ClimbMix val_bpb` (`Δbpb`) | `COREv2` / `COREnc` | Strict `All-40` (`T=0`) | Strict `OOD-32` | `A_sm` / `A_big` | `B` / `C` / `D` / `E` | Mean Tok (`Run%` / `Bluff%`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm_name in (
        "C0_W100_Baseline",
        "D1_ZeroTeacher_Verifiable36_Law8",
        "D2_ZeroTeacher_Full48_Picard_Law8",
        "C3_Unverified_M1_RandomSelfTrain_Null",
    ):
        r = arm_results[arm_name]
        sp = r["self_play"]
        if "rounds" in sp and sp["rounds"]:
            v_str = "→".join(str(x["verifiable_stepped"]) for x in sp["rounds"])
            scol = f"`{sp['total_problems_stepped']}` (`{v_str}` / `{sp['total_unlabeled_stepped']}` / `{sp['total_circuit_breaker_trips']}`)"
        elif "problems_stepped" in sp:
            scol = f"`{sp['problems_stepped']}` (`M=1 null`)"
        else:
            scol = "`0`"
        cv = r["climbmix_val"]
        co = r["core_22"]
        pg = r["probes_greedy_t0"]
        ax = pg["by_axis"]
        pol = pg["spatial_polarity"]
        md.append(
            f"| `{arm_name}` | {scol} | `{cv['val_bpb']:.5f}` (`{cv['val_bpb'] - c0_bpb:+.5f}`) | "
            f"`{co['core_v2']:.4f}` / `{co['core_nc']:.4f}` | "
            f"**`{pg['all_40']['passed']}/40`** (`{pg['all_40']['accuracy']:.1%}`) | "
            f"`{pg['ood_32']['passed']}/32` (`{pg['ood_32']['accuracy']:.1%}`) | "
            f"`{pol['A_small']['passed']}/4` / `{pol['A_big']['passed']}/4` | "
            f"`{ax['B_science']['passed']}` / `{ax['C_logic']['passed']}` / `{ax['D_quant']['passed']}` / `{ax['E_epistemic']['passed']}` | "
            f"`{pg['all_40']['mean_tokens']:.1f}` (`{pg['all_40']['runaway_or_loop_rate']:.1%}` / `{pg['all_40']['bluff_or_echo_rate']:.1%}`) |"
        )
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[PR-118D] Complete in {payload['total_elapsed_sec']:.1f}s -> {OUT_JSON}, {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
