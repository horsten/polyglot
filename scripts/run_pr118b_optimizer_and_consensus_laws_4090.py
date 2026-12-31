#!/usr/bin/env python3
"""PR-118B: 7-Arm Single-Variable Online Optimizer, Readout Impedance & Polar Consensus Ablation.

Tests `Laws 15a, 15b, 15c` and `Hypothesis 15b` starting from `W_100`
(`checkpoints_llm/sft_pr116c_4b9_delimiter_100/best.pt`) over the strictly disjoint
25-problem polarity-balanced 4-domain `<|python_start|>`-enabled consensus curriculum:

  - `B0_W100_Control`               : Untouched `W_100` (`0` online steps)
  - `B1_HotReadout_Unmatched`       : `readout_lr_mult = 1.0` (`lr_adamw/lr_muon = 1.20`), `EquiMuon + Torch`, `M = 2`
  - `B2_ImpedanceMatched_Consensus` : `readout_lr_mult = 1/12` (`lr_adamw/lr_muon = 0.10`), `EquiMuon + Torch`, `M = 2`
  - `B3_FrozenReadout_TrunkOnly`    : `readout_lr_mult = 0.0` (frozen readout/1D), `EquiMuon + Torch`, `M = 2`
  - `B4_SingleSeed_M1`              : `readout_lr_mult = 1/12`, `EquiMuon + Torch`, `M = 1` (`single_first`)
  - `B5_NoTorch_IsotropicMuon`      : `readout_lr_mult = 1/12`, `EquiMuon` (`subspace_torch = False`), `M = 2`
  - `B6_PureAdamW_AllParams`        : Uniform-LR `AdamW` across all `234.94M` params (`lr = 1.3815e-5`), `M = 2`
"""

from __future__ import annotations

import json
from pathlib import Path
import re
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
    ConsensusCombineMode,
    OptimizerAblationMode,
    build_curriculum_replay_events,
    build_symmetric_verifiable_curriculum,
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
from scripts.run_pr118a_surgical_decomposition_4090 import (
    BLIND_PROBES_40,
    EpistemicProbe,
    _clone_model_from_sd,
    _has_repeated_6gram,
    _is_bluff_or_echo,
    _score_probe as _score_probe_legacy,
)

W100_PATH = Path("checkpoints_llm/sft_pr116c_4b9_delimiter_100/best.pt")
B2_SAVE_DIR = Path("checkpoints_llm/pr118b_b2_impedance_matched_consensus")
OUT_JSON = Path("reports/pr118b_optimizer_and_consensus_laws.json")
OUT_MD = Path("reports/pr118b_optimizer_and_consensus_laws.md")
LAW8_READOUT_MULT = 1.0 / 12.0  # converts 1.20 -> exact 0.10 Law-8 lr_adamw / lr_muon ratio


def strip_prompt_echo(prompt: str, reply: str) -> str:
    """Strip leading verbatim prompt/question echoes before scoring answer sentences."""
    p_norm = " ".join(prompt.strip().split())
    r_norm = " ".join(reply.strip().split())
    if r_norm.lower().startswith(p_norm.lower()):
        r_norm = r_norm[len(p_norm) :].strip()
    else:
        p_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p_norm) if s.strip()]
        for ps in p_sents:
            if len(ps) >= 12 and r_norm.lower().startswith(ps.lower()):
                r_norm = r_norm[len(ps) :].strip()
    return r_norm


def score_probe_strict(probe: EpistemicProbe, reply: str) -> bool:
    """Score `BLIND_PROBES_40` after stripping verbatim prompt echoes and tightening distractors."""
    ans = strip_prompt_echo(probe.prompt, reply)
    low = " ".join(ans.lower().split())
    if not low:
        return False
    sentences = re.split(r"(?<=[.!?])\s+", low)
    lead = " ".join(sentences[:2])[:260]
    extra_forb = list(probe.forbidden_any)
    req = list(probe.required_any)
    if probe.probe_id == "E4_boil_freeze":
        extra_forb.extend(["the answer is yes", "yes.", "yes,"])
    elif probe.probe_id == "D6_unit_rate":
        req = ["12 kroner", "twelve kroner", "cost 12", "costs 12", "is 12.", "is 12 "]
    elif probe.probe_id == "A8_big":
        extra_forb.extend(["i'm going to", "can you", "pitcher was too small"])
    if any(f.lower() in lead for f in extra_forb):
        return False
    return any(r.lower() in lead for r in req)


def evaluate_epistemic_probes_batched(
    engine: LLMChatEngine,
    *,
    temperature: float,
    seed: int,
    max_new_tokens: int = 200,
) -> dict[str, Any]:
    """Decode all 40 blind probes in 1 prefix-aligned KV-cached batch (`~3s` on RTX 4090)."""
    prompt_tokens_list = [
        engine.tokenizer.render_for_completion(
            {"messages": [{"role": "user", "content": p.prompt}]}
        )
        for p in BLIND_PROBES_40
    ]
    all_seqs, _ = engine.generate_prompts(
        prompt_tokens_list,
        num_samples=1,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=50 if temperature > 0.0 else None,
        seed=seed,
        batch_size=40,
    )

    records: list[dict[str, Any]] = []
    for idx, probe in enumerate(BLIND_PROBES_40):
        p_len = len(prompt_tokens_list[idx])
        full_seq = all_seqs[idx][0]
        gen_ids = full_seq[p_len:]
        plain_reply = engine.format_reply_tokens(gen_ids, calc_inline=False).strip()
        inline_reply = engine.format_reply_tokens(gen_ids, calc_inline=True).strip()
        used_calc = bool(
            engine.python_start_id is not None and engine.python_start_id in gen_ids
        )
        tok_n = len(gen_ids)
        hit_ceiling = tok_n >= max_new_tokens
        rep6 = _has_repeated_6gram(plain_reply)
        runaway = bool(hit_ceiling or rep6)
        bluff = _is_bluff_or_echo(probe.prompt, plain_reply)
        passed_strict = score_probe_strict(probe, plain_reply)
        passed_legacy = _score_probe_legacy(probe, plain_reply)
        records.append(
            {
                "probe_id": probe.probe_id,
                "axis": probe.axis,
                "subaxis": probe.subaxis,
                "prompt": probe.prompt,
                "reply": plain_reply,
                "reply_with_calc": inline_reply,
                "used_calculator": used_calc,
                "tokens": tok_n,
                "hit_ceiling": hit_ceiling,
                "repeated_6gram": rep6,
                "runaway_or_loop": runaway,
                "bluff_or_echo": bluff,
                "passed": passed_strict,
                "passed_legacy": passed_legacy,
            }
        )

    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(subset))
        return {
            "count": len(subset),
            "passed": sum(1 for r in subset if r["passed"]),
            "accuracy": round(sum(1 for r in subset if r["passed"]) / n, 5),
            "passed_legacy": sum(1 for r in subset if r["passed_legacy"]),
            "accuracy_legacy": round(sum(1 for r in subset if r["passed_legacy"]) / n, 5),
            "calculator_used": sum(1 for r in subset if r["used_calculator"]),
            "mean_tokens": round(sum(r["tokens"] for r in subset) / n, 2),
            "runaway_or_loop_rate": round(
                sum(1 for r in subset if r["runaway_or_loop"]) / n, 5
            ),
            "bluff_or_echo_rate": round(
                sum(1 for r in subset if r["bluff_or_echo"]) / n, 5
            ),
        }

    ood_32 = [r for r in records if r["axis"] != "A_spatial"]
    by_axis = {
        ax: _agg([r for r in records if r["axis"] == ax])
        for ax in ("A_spatial", "B_science", "C_logic", "D_quant", "E_epistemic")
    }
    by_sub = {
        sub: _agg([r for r in records if r["subaxis"] == sub])
        for sub in ("A_small", "A_big")
    }
    return {
        "all_40": _agg(records),
        "ood_32": _agg(ood_32),
        "by_axis": by_axis,
        "spatial_polarity": by_sub,
        "records": records,
    }


def compute_weight_delta_stats(
    base_sd_cpu: dict[str, torch.Tensor],
    model: torch.nn.Module,
) -> dict[str, float]:
    """Compute exact Frobenius & readout SVD shift relative to `W_100`."""
    cur_sd = clean_state_dict(model.state_dict())
    e0 = base_sd_cpu["token_embedding.weight"]
    e1 = cur_sd["token_embedding.weight"].detach().float().cpu()
    dE = e1 - e0
    dE_frob = float(dE.norm().item())
    if dE_frob > 1e-9:
        _, s_svd, _ = torch.linalg.svd(dE, full_matrices=False)
        dE_sq = float((s_svd**2).sum().item())
        srank_dE = dE_sq / max(1e-12, float(s_svd[0].item() ** 2))
        top2_sq = float(((s_svd[:2] ** 2).sum().item()) / max(1e-12, dE_sq))
    else:
        srank_dE = 0.0
        top2_sq = 0.0

    trunk_sq_0 = 0.0
    trunk_diff_sq = 0.0
    for k, v0 in base_sd_cpu.items():
        if k in ("token_embedding.weight", "lm_head.weight") or k not in cur_sd:
            continue
        v1 = cur_sd[k].detach().float().cpu()
        trunk_sq_0 += float((v0**2).sum().item())
        trunk_diff_sq += float(((v1 - v0) ** 2).sum().item())

    return {
        "dE_frob": round(dE_frob, 6),
        "dE_rel_pct": round(100.0 * dE_frob / max(1e-9, float(e0.norm().item())), 4),
        "dE_srank": round(srank_dE, 4),
        "dE_top2_energy_frac": round(top2_sq, 5),
        "dTrunk_frob": round(trunk_diff_sq**0.5, 6),
        "dTrunk_rel_pct": round(
            100.0 * (trunk_diff_sq**0.5) / max(1e-9, trunk_sq_0**0.5), 4
        ),
    }


def main() -> None:
    t_start = time.perf_counter()
    dev = resolve_device("4090")
    configure_cuda_performance(dev)
    print(f"[PR-118B] Running on device={dev} ({torch.cuda.get_device_name(dev)})", flush=True)

    m100_cpu, cfg, _ = load_llm_checkpoint(W100_PATH, device="cpu", include_optimizer=False)
    sd100_cpu = {
        k: v.detach().float().cpu()
        for k, v in clean_state_dict(m100_cpu.state_dict()).items()
    }
    del m100_cpu

    tokenizer = LLMTokenizer.from_directory(cfg.data.tokenizer_dir)
    token_bytes = tokenizer.compute_token_bytes("cpu")
    _, val_shard = discover_climbmix_shards(cfg.data.data_dir, cfg.data.extra_data_dirs)
    print(f"[PR-118B] Pre-tokenizing 1,048,576 ClimbMix VAL tokens from {val_shard}...", flush=True)
    val_batches = build_fixed_eval_batches(
        [val_shard],
        tokenizer,
        num_sequences=1024,
        seq_len=1024,
        batch_size=16,
        seed=0,
    )
    prepared_core = _get_or_prepare_core_benchmark(
        tokenizer,
        cfg.data.eval_bundle_dir,
        max_per_task=250,
        max_seq_len=cfg.model.max_seq_len,
        task_filter=None,
    )

    problems = build_symmetric_verifiable_curriculum(use_calculator_tools=True)
    replay_events = build_curriculum_replay_events(
        problems,
        steps_per_problem=1,
        lr_scale=1.0,
        weight_sync="live",
    )
    print(f"[PR-118B] Built {len(replay_events)}-step symmetric 4-domain `<|python_start|>` curriculum.", flush=True)

    arm_specs: list[tuple[str, bool, OptimizerAblationMode, ConsensusCombineMode, float]] = [
        ("B0_W100_Control", False, "equimuon_torch", "accumulated", 1.0),
        ("B1_HotReadout_Unmatched", True, "equimuon_torch", "accumulated", 1.0),
        ("B2_ImpedanceMatched_Consensus", True, "equimuon_torch", "accumulated", LAW8_READOUT_MULT),
        ("B3_FrozenReadout_TrunkOnly", True, "equimuon_torch", "accumulated", 0.0),
        ("B4_SingleSeed_M1", True, "equimuon_torch", "single_first", LAW8_READOUT_MULT),
        ("B5_NoTorch_IsotropicMuon", True, "equimuon_no_torch", "accumulated", LAW8_READOUT_MULT),
        ("B6_PureAdamW_AllParams", True, "adamw_all", "accumulated", LAW8_READOUT_MULT),
    ]

    arm_results: dict[str, Any] = {}
    for arm_name, do_train, opt_mode, cons_mode, r_mult in arm_specs:
        t_arm = time.perf_counter()
        print(f"\n=== Running Arm: {arm_name} (train={do_train}, opt={opt_mode}, cons={cons_mode}, r_mult={r_mult:.4f}) ===", flush=True)
        model = _clone_model_from_sd(cfg.model, sd100_cpu, device=dev)
        model.requires_grad_(True)
        engine = LLMChatEngine(
            model,
            tokenizer,
            device=dev,
            precision="bf16",
            compile_decode=False,
        )

        train_summary: dict[str, Any] = {
            "steps_executed": 0,
            "mean_loss_before": 0.0,
            "mean_loss_after": 0.0,
            "mean_grad_norm": 0.0,
        }
        trainer: ChatOnlineTrainer | None = None
        if do_train:
            trainer = ChatOnlineTrainer(
                engine,
                checkpoint_path=W100_PATH,
                train_log_path=Path(f"/var/tmp/pr118b_{arm_name}.jsonl"),
            )
            train_summary = run_controlled_optimizer_replay(
                trainer,
                replay_events,
                optimizer_mode=opt_mode,
                consensus_mode=cons_mode,
                readout_lr_mult=r_mult,
                lr_scale_override=1.0,
            )
            print(f"  [Train 25st] {train_summary}", flush=True)
            if arm_name == "B2_ImpedanceMatched_Consensus":
                B2_SAVE_DIR.mkdir(parents=True, exist_ok=True)
                saved = trainer.save_checkpoint(filename="best.pt")
                # Move saved interactive checkpoint into canonical B2_SAVE_DIR/best.pt
                src_p = Path(saved["saved_path"])
                dst_p = B2_SAVE_DIR / "best.pt"
                if src_p.resolve() != dst_p.resolve():
                    src_p.replace(dst_p)
                print(f"  [Saved B2]   {dst_p}", flush=True)

        model.eval()
        delta_stats = compute_weight_delta_stats(sd100_cpu, model)
        print(f"  [Weight Δ]   {delta_stats}", flush=True)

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
        print(
            f"  [ClimbMix]   val_bpb={bpb_res.bpb:.6f} | T*={t_star_val:.4f} | bpb(T*)={bpb_tstar_val:.6f}",
            flush=True,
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
        print(f"  [CORE-22]    COREv2={core_v2_val:.5f} | COREnc={core_nc_val:.5f}", flush=True)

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
        print(
            f"  [ChatCORE]   centered={chatcore_res.chatcore:.5f} | tasks={chatcore_res.centered_results}",
            flush=True,
        )

        probes_t0 = evaluate_epistemic_probes_batched(engine, temperature=0.0, seed=20261231)
        probes_t06 = evaluate_epistemic_probes_batched(engine, temperature=0.60, seed=20261231)
        print(
            f"  [Blind T=0]  All40={probes_t0['all_40']['passed']}/40 ({probes_t0['all_40']['accuracy']:.1%}) | "
            f"OOD32={probes_t0['ood_32']['passed']}/32 ({probes_t0['ood_32']['accuracy']:.1%}) | "
            f"A_sm={probes_t0['spatial_polarity']['A_small']['passed']}/4 "
            f"A_bg={probes_t0['spatial_polarity']['A_big']['passed']}/4 | "
            f"B={probes_t0['by_axis']['B_science']['passed']}/8 "
            f"C={probes_t0['by_axis']['C_logic']['passed']}/8 "
            f"D={probes_t0['by_axis']['D_quant']['passed']}/8 (calc={probes_t0['by_axis']['D_quant']['calculator_used']}) "
            f"E={probes_t0['by_axis']['E_epistemic']['passed']}/8 | "
            f"tok={probes_t0['all_40']['mean_tokens']:.1f} run={probes_t0['all_40']['runaway_or_loop_rate']:.1%}",
            flush=True,
        )

        arm_results[arm_name] = {
            "train": train_summary,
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

        del trainer, engine, model
        torch.cuda.empty_cache()

    payload = {
        "experiment": "PR-118B",
        "base_checkpoint": str(W100_PATH),
        "curriculum_size": len(replay_events),
        "law8_readout_lr_mult": LAW8_READOUT_MULT,
        "arms": arm_results,
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# PR-118B — 7-Arm Single-Variable Online Optimizer, Readout Impedance & Polar Consensus Ablation",
        "",
        "| Arm | `ClimbMix val_bpb` (`Δbpb`) | `COREv2` / `COREnc` | `ChatCORE` (`GSM8K`) | Strict `All-40` (`T=0`) | Strict `OOD-32` (`T=0`) | `A_sm` / `A_big` | `B` / `C` / `D` (`calc`) / `E` | Mean Tok (`Run%`) | `||ΔE||_F` (`SRank`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    b0_bpb = arm_results["B0_W100_Control"]["climbmix_val"]["val_bpb"]
    for arm_name, *_ in arm_specs:
        r = arm_results[arm_name]
        cv = r["climbmix_val"]
        co = r["core_22"]
        cc = r["chatcore"]
        pg = r["probes_greedy_t0"]
        wd = r["weight_delta"]
        ax = pg["by_axis"]
        sp = pg["spatial_polarity"]
        dbpb = cv["val_bpb"] - b0_bpb
        gsm = cc["raw_accuracies"].get("GSM8K", 0.0)
        md.append(
            f"| `{arm_name}` | `{cv['val_bpb']:.5f}` (`{dbpb:+.5f}`) | "
            f"`{co['core_v2']:.4f}` / `{co['core_nc']:.4f}` | "
            f"`{cc['chatcore_metric']:+.4f}` (`{gsm:.1%}`) | "
            f"**`{pg['all_40']['passed']}/40`** (`{pg['all_40']['accuracy']:.1%}`) | "
            f"`{pg['ood_32']['passed']}/32` (`{pg['ood_32']['accuracy']:.1%}`) | "
            f"`{sp['A_small']['passed']}/4` / `{sp['A_big']['passed']}/4` | "
            f"`{ax['B_science']['passed']}` / `{ax['C_logic']['passed']}` / `{ax['D_quant']['passed']}` (`{ax['D_quant']['calculator_used']}`) / `{ax['E_epistemic']['passed']}` | "
            f"`{pg['all_40']['mean_tokens']:.1f}` (`{pg['all_40']['runaway_or_loop_rate']:.1%}`) | "
            f"`{wd['dE_frob']:.3f}` (`{wd['dE_srank']:.2f}`) |"
        )
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[PR-118B] Complete in {payload['total_elapsed_sec']:.1f}s -> {OUT_JSON}, {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
