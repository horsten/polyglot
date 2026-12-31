#!/usr/bin/env python3
"""PR-119: Flagship 5.90B (`PR-116c @ 114,000`) Delimiter+Calculator SFT & Zero-Teacher/Consensus Pipeline.

Executes on RTX 4090 (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`):
  1. `F0_Delimiter100_5b9`                  — 100-step `sft_delimiter_bootstrap_seamless.yaml` on `PR-116c/best.pt`
  2. `F1_DelimCalc100_5b9`                  — 100-step `sft_delimiter_and_calc_bootstrap_seamless.yaml` (`Law 15d`)
  3. `F2_Flagship_ZeroTeacher_AutoFanOut`   — 4-round 48-prompt Zero-Teacher `Auto-Fan-Out` + Unlabeled Picard on `F1`
  4. `F3_Flagship_ConciseCalc_Consensus`    — 2-epoch 25-problem `<|python_start|>` Polar Consensus + 2-round `Auto-Fan-Out` on `F1`

Saves ready-to-chat flagship `.pt` snapshots inside `checkpoints_llm/sft_pr116c_5b9_delim_calc_100_interactive/`
so `polyglot-llm chat --web` automatically pairs them against `F1` (`step 100`) in Dual-Stream Compare!
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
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
    build_curriculum_replay_events,
    build_symmetric_verifiable_curriculum,
    run_auto_consensus_loop,
    run_controlled_optimizer_replay,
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
from scripts.run_pr118a_surgical_decomposition_4090 import _clone_model_from_sd
from scripts.run_pr118b_optimizer_and_consensus_laws_4090 import (
    compute_weight_delta_stats,
    evaluate_epistemic_probes_batched,
)
from scripts.run_pr118c_zero_teacher_auto_fanout_4090 import (
    build_expanded_zero_teacher_pool,
)

BASE_5B9_CKPT = Path(
    "checkpoints_llm/llm_235m_d16_k2_chefs_torch_sb128k_fork92k_ctrl_94k5/best.pt"
)
F0_DIR = Path("checkpoints_llm/sft_pr116c_5b9_delimiter_100")
F1_DIR = Path("checkpoints_llm/sft_pr116c_5b9_delim_calc_100")
INTERACTIVE_DIR = Path("checkpoints_llm/sft_pr116c_5b9_delim_calc_100_interactive")

OUT_JSON = Path("reports/pr119_flagship_5b9_sft_and_consensus.json")
OUT_MD = Path("reports/pr119_flagship_5b9_sft_and_consensus.md")

LAW8_READOUT_LR_MULT = 1.0 / 12.0
MAX_BPB_DRIFT = 0.0065


def _run_sft_if_needed(config_path: str, output_dir: Path) -> Path:
    best_pt = output_dir / "best.pt"
    if best_pt.is_file():
        print(f"[PR-119] Reusing existing 100-step SFT checkpoint: {best_pt}", flush=True)
        return best_pt

    cmd = [
        str(REPO_ROOT / ".venv" / "bin" / "polyglot-llm"),
        "sft",
        "--base",
        str(BASE_5B9_CKPT),
        "--config",
        config_path,
        "--output-dir",
        str(output_dir),
        "--device",
        "4090",
        "--overwrite",
    ]
    print(f"\n[PR-119] Running 100-step Seamless SFT: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=os.environ.copy())
    assert best_pt.is_file(), f"Expected SFT checkpoint missing: {best_pt}"
    return best_pt


def main() -> None:
    t_start = time.perf_counter()
    f0_pt = _run_sft_if_needed(
        "configs/sft_delimiter_bootstrap_seamless.yaml",
        F0_DIR,
    )
    f1_pt = _run_sft_if_needed(
        "configs/sft_delimiter_and_calc_bootstrap_seamless.yaml",
        F1_DIR,
    )

    dev = resolve_device("4090")
    configure_cuda_performance(dev)
    print(f"\n[PR-119] Running 4-arm evaluation & consensus pipeline on {dev} ({torch.cuda.get_device_name(dev)})", flush=True)

    m_f0_cpu, cfg, _ = load_llm_checkpoint(f0_pt, device="cpu", include_optimizer=False)
    sd_f0_cpu = {
        k: v.detach().float().cpu()
        for k, v in clean_state_dict(m_f0_cpu.state_dict()).items()
    }
    del m_f0_cpu

    m_f1_cpu, _, _ = load_llm_checkpoint(f1_pt, device="cpu", include_optimizer=False)
    sd_f1_cpu = {
        k: v.detach().float().cpu()
        for k, v in clean_state_dict(m_f1_cpu.state_dict()).items()
    }
    del m_f1_cpu

    tokenizer = LLMTokenizer.from_directory(cfg.data.tokenizer_dir)
    token_bytes = tokenizer.compute_token_bytes("cpu")
    _, val_shard = discover_climbmix_shards(cfg.data.data_dir, cfg.data.extra_data_dirs)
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

    verifiable_36, unlabeled_12 = build_expanded_zero_teacher_pool()
    full_48 = [*verifiable_36, *unlabeled_12]
    calc_curriculum_25 = build_symmetric_verifiable_curriculum(use_calculator_tools=True)
    calc_events_50 = build_curriculum_replay_events(
        [*calc_curriculum_25, *calc_curriculum_25],
        steps_per_problem=1,
        lr_scale=1.35,
        weight_sync="live",
    )

    def _eval_arm(
        arm_name: str,
        model: torch.nn.Module,
        engine: LLMChatEngine,
        ref_sd_cpu: dict[str, torch.Tensor],
        extra_meta: dict[str, Any],
        t_arm: float,
    ) -> dict[str, Any]:
        model.eval()
        delta_stats = compute_weight_delta_stats(ref_sd_cpu, model)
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
            f"COREv2={core_v2_val:.5f} COREnc={core_nc_val:.5f} | "
            f"ChatCORE={chatcore_res.chatcore:+.5f} (GSM8K={chatcore_res.results.get('GSM8K', 0.0):.2%})\n"
            f"  [{arm_name} Blind T=0] All40={probes_t0['all_40']['passed']}/40 ({probes_t0['all_40']['accuracy']:.1%}) | "
            f"OOD32={probes_t0['ood_32']['passed']}/32 ({probes_t0['ood_32']['accuracy']:.1%}) | "
            f"A_sm={probes_t0['spatial_polarity']['A_small']['passed']}/4 "
            f"A_bg={probes_t0['spatial_polarity']['A_big']['passed']}/4 | "
            f"B={probes_t0['by_axis']['B_science']['passed']}/8 "
            f"C={probes_t0['by_axis']['C_logic']['passed']}/8 "
            f"D={probes_t0['by_axis']['D_quant']['passed']}/8 (calc={probes_t0['by_axis']['D_quant']['calculator_used']}) "
            f"E={probes_t0['by_axis']['E_epistemic']['passed']}/8 | "
            f"tok={probes_t0['all_40']['mean_tokens']:.1f} run={probes_t0['all_40']['runaway_or_loop_rate']:.1%} "
            f"bluff={probes_t0['all_40']['bluff_or_echo_rate']:.1%}",
            flush=True,
        )
        return {
            "meta": extra_meta,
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

    # ---------------- Arm F0: Delimiter-Only 100-Step SFT ----------------
    print("\n=== Evaluating F0_Delimiter100_5b9 ===", flush=True)
    t_f0 = time.perf_counter()
    m0 = _clone_model_from_sd(cfg.model, sd_f0_cpu, device=dev)
    e0 = LLMChatEngine(m0, tokenizer, device=dev, precision="bf16", compile_decode=False)
    arm_results["F0_Delimiter100_5b9"] = _eval_arm(
        "F0_Delimiter100_5b9", m0, e0, sd_f0_cpu, {"checkpoint": str(f0_pt)}, t_f0
    )
    del e0, m0
    torch.cuda.empty_cache()

    # ---------------- Arm F1: Delimiter + 5.8% Calculator 100-Step SFT ----------------
    print("\n=== Evaluating F1_DelimCalc100_5b9 ===", flush=True)
    t_f1 = time.perf_counter()
    m1 = _clone_model_from_sd(cfg.model, sd_f1_cpu, device=dev)
    e1 = LLMChatEngine(m1, tokenizer, device=dev, precision="bf16", compile_decode=False)
    arm_results["F1_DelimCalc100_5b9"] = _eval_arm(
        "F1_DelimCalc100_5b9", m1, e1, sd_f1_cpu, {"checkpoint": str(f1_pt)}, t_f1
    )
    del e1, m1
    torch.cuda.empty_cache()

    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------- Arm F2: 100% Zero-Teacher Auto-Fan-Out + Unlabeled Picard (4 Rounds on F1) ----------------
    print("\n=== Running F2_Flagship_ZeroTeacher_AutoFanOut_5b9 (4 rounds × 48 prompts, allow_fallback=False) ===", flush=True)
    t_f2 = time.perf_counter()
    m2 = _clone_model_from_sd(cfg.model, sd_f1_cpu, device=dev)
    m2.requires_grad_(True)
    e2 = LLMChatEngine(m2, tokenizer, device=dev, precision="bf16", compile_decode=False)
    tr2 = ChatOnlineTrainer(
        e2,
        checkpoint_path=f1_pt,
        train_log_path=INTERACTIVE_DIR / "zero_teacher_autofanout_log.jsonl",
    )

    def _fast_bpb_m2() -> float:
        return float(
            evaluate_nll_and_bpb(
                m2, fast_cb_batches, token_bytes, device=dev, precision="bf16", fit_temperature=False
            ).bpb
        )

    anchor_f1_bpb = _fast_bpb_m2()
    f2_rounds: list[dict[str, Any]] = []
    f2_stepped = 0
    f2_ver = 0
    f2_unlab = 0
    f2_trips = 0

    for r_idx in range(4):
        cur_bpb = _fast_bpb_m2()
        rem_budget = max(0.0005, (anchor_f1_bpb + MAX_BPB_DRIFT) - cur_bpb)
        res_r = run_auto_consensus_loop(
            tr2,
            full_48,
            fanout_count=8,
            min_consensus_k=2,
            max_consensus_k=3,
            base_temperature=0.68,
            max_new_tokens=96,
            lr_scale=1.40,
            readout_lr_mult=LAW8_READOUT_LR_MULT,
            steps_per_problem=2,
            weight_sync="live",
            min_cluster_cosine=0.78,
            min_picard_gain=-0.03,
            max_jaccard=0.88,
            allow_fallback_on_zero_pass=False,
            val_bpb_fn=_fast_bpb_m2,
            circuit_breaker_every=4,
            max_bpb_drift=rem_budget,
            seed_base=300_000 + r_idx * 70_000,
        )
        unlab_r = sum(
            1
            for lg in res_r.step_logs
            if lg.get("domain") == "unlabeled_picard" and str(lg.get("action", "")).startswith("step_")
        )
        ver_r = sum(
            1
            for lg in res_r.step_logs
            if lg.get("domain") != "unlabeled_picard" and str(lg.get("action", "")).startswith("step_")
        )
        f2_stepped += res_r.problems_stepped
        f2_ver += ver_r
        f2_unlab += unlab_r
        f2_trips += res_r.circuit_breaker_trips
        f2_rounds.append(
            {
                "round": r_idx + 1,
                "problems_stepped": res_r.problems_stepped,
                "verifiable_stepped": ver_r,
                "unlabeled_stepped": unlab_r,
                "circuit_breaker_trips": res_r.circuit_breaker_trips,
                "fast_val_bpb_end": res_r.final_val_bpb,
            }
        )
        print(
            f"  [F2 Round {r_idx + 1}/4] stepped={res_r.problems_stepped}/48 (ver={ver_r}, unlab={unlab_r}) | "
            f"trips={res_r.circuit_breaker_trips} | fast_bpb={res_r.final_val_bpb:.5f} | {res_r.elapsed_sec:.1f}s",
            flush=True,
        )

    f2_saved = tr2.save_checkpoint(filename="flagship_zero_teacher_autofanout.pt")
    print(f"  [Saved F2 Flagship] {f2_saved['saved_path']}", flush=True)
    arm_results["F2_Flagship_ZeroTeacher_AutoFanOut_5b9"] = _eval_arm(
        "F2_Flagship_ZeroTeacher_AutoFanOut_5b9",
        m2,
        e2,
        sd_f1_cpu,
        {
            "saved_checkpoint": f2_saved["saved_path"],
            "total_problems_stepped": f2_stepped,
            "total_verifiable_stepped": f2_ver,
            "total_unlabeled_stepped": f2_unlab,
            "total_circuit_breaker_trips": f2_trips,
            "rounds": f2_rounds,
        },
        t_f2,
    )
    del tr2, e2, m2
    torch.cuda.empty_cache()

    # ---------------- Arm F3: Unified Tier-1 `<|python_start|>` Polar Consensus + 2-Round Auto-Fan-Out ----------------
    print("\n=== Running F3_Flagship_ConciseCalc_Consensus_5b9 (50-step Calc Consensus + 2-round Auto-Fan-Out) ===", flush=True)
    t_f3 = time.perf_counter()
    m3 = _clone_model_from_sd(cfg.model, sd_f1_cpu, device=dev)
    m3.requires_grad_(True)
    e3 = LLMChatEngine(m3, tokenizer, device=dev, precision="bf16", compile_decode=False)
    tr3 = ChatOnlineTrainer(
        e3,
        checkpoint_path=f1_pt,
        train_log_path=INTERACTIVE_DIR / "online_train_log.jsonl",
    )

    def _fast_bpb_m3() -> float:
        return float(
            evaluate_nll_and_bpb(
                m3, fast_cb_batches, token_bytes, device=dev, precision="bf16", fit_temperature=False
            ).bpb
        )

    anchor_f3_bpb = _fast_bpb_m3()
    replay_summary = run_controlled_optimizer_replay(
        tr3,
        calc_events_50,
        optimizer_mode="equimuon_torch",
        consensus_mode="accumulated",
        readout_lr_mult=LAW8_READOUT_LR_MULT,
        lr_scale_override=1.35,
    )
    print(f"  [F3 Stage 1 (50-step Calc Consensus)] {replay_summary}", flush=True)

    f3_rounds: list[dict[str, Any]] = []
    f3_auto_stepped = 0
    for r_idx in range(2):
        cur_bpb = _fast_bpb_m3()
        rem_budget = max(0.0005, (anchor_f3_bpb + MAX_BPB_DRIFT) - cur_bpb)
        res_r = run_auto_consensus_loop(
            tr3,
            full_48,
            fanout_count=8,
            min_consensus_k=2,
            max_consensus_k=3,
            base_temperature=0.68,
            max_new_tokens=96,
            lr_scale=1.20,
            readout_lr_mult=LAW8_READOUT_LR_MULT,
            steps_per_problem=1,
            weight_sync="live",
            min_cluster_cosine=0.78,
            min_picard_gain=-0.03,
            max_jaccard=0.88,
            allow_fallback_on_zero_pass=False,
            val_bpb_fn=_fast_bpb_m3,
            circuit_breaker_every=6,
            max_bpb_drift=rem_budget,
            seed_base=500_000 + r_idx * 70_000,
        )
        f3_auto_stepped += res_r.problems_stepped
        f3_rounds.append(
            {
                "round": r_idx + 1,
                "problems_stepped": res_r.problems_stepped,
                "circuit_breaker_trips": res_r.circuit_breaker_trips,
                "fast_val_bpb_end": res_r.final_val_bpb,
            }
        )
        print(
            f"  [F3 Stage 2 Auto-Fan-Out Round {r_idx + 1}/2] stepped={res_r.problems_stepped}/48 | "
            f"fast_bpb={res_r.final_val_bpb:.5f} | {res_r.elapsed_sec:.1f}s",
            flush=True,
        )

    f3_saved = tr3.save_checkpoint(filename="flagship_concise_calc_consensus.pt")
    print(f"  [Saved F3 Flagship] {f3_saved['saved_path']}", flush=True)
    arm_results["F3_Flagship_ConciseCalc_Consensus_5b9"] = _eval_arm(
        "F3_Flagship_ConciseCalc_Consensus_5b9",
        m3,
        e3,
        sd_f1_cpu,
        {
            "saved_checkpoint": f3_saved["saved_path"],
            "stage1_replay": replay_summary,
            "stage2_auto_stepped": f3_auto_stepped,
            "stage2_rounds": f3_rounds,
        },
        t_f3,
    )
    del tr3, e3, m3
    torch.cuda.empty_cache()

    payload = {
        "experiment": "PR-119",
        "base_5b9_checkpoint": str(BASE_5B9_CKPT),
        "arms": arm_results,
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# PR-119 — Flagship `5.90B`-Token (`PR-116c @ 114,000`) Delimiter+Calculator SFT & Consensus Pipeline",
        "",
        "| Flagship Arm | `ClimbMix val_bpb` (`T*`) | `COREv2` / `COREnc` | `ChatCORE` (`GSM8K`) | Strict `All-40` (`T=0`) | Strict `OOD-32` | `A_sm` / `A_big` | `B` / `C` / `D` (`calc`) / `E` | Mean Tok (`Run%` / `Bluff%`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm_name, r in arm_results.items():
        cv = r["climbmix_val"]
        co = r["core_22"]
        cc = r["chatcore"]
        pg = r["probes_greedy_t0"]
        ax = pg["by_axis"]
        pol = pg["spatial_polarity"]
        gsm = cc["raw_accuracies"].get("GSM8K", 0.0)
        md.append(
            f"| `{arm_name}` | `{cv['val_bpb']:.5f}` (`{cv['T_star']:.3f}`) | "
            f"`{co['core_v2']:.4f}` / `{co['core_nc']:.4f}` | "
            f"`{cc['chatcore_metric']:+.4f}` (`{gsm:.1%}`) | "
            f"**`{pg['all_40']['passed']}/40`** (`{pg['all_40']['accuracy']:.1%}`) | "
            f"`{pg['ood_32']['passed']}/32` (`{pg['ood_32']['accuracy']:.1%}`) | "
            f"`{pol['A_small']['passed']}/4` / `{pol['A_big']['passed']}/4` | "
            f"`{ax['B_science']['passed']}` / `{ax['C_logic']['passed']}` / `{ax['D_quant']['passed']}` (`{ax['D_quant']['calculator_used']}`) / `{ax['E_epistemic']['passed']}` | "
            f"`{pg['all_40']['mean_tokens']:.1f}` (`{pg['all_40']['runaway_or_loop_rate']:.1%}` / `{pg['all_40']['bluff_or_echo_rate']:.1%}`) |"
        )
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[PR-119] Complete in {payload['total_elapsed_sec']:.1f}s -> {OUT_JSON}, {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
