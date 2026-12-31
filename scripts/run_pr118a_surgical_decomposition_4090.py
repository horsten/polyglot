#!/usr/bin/env python3
"""PR-118A: 5-Arm Counterfactual Surgical Decomposition & 40-Probe Blind Epistemic Focus Audit.

Evaluates on RTX 4090 (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`):
  0. `W_100`                 — Untouched `sft_pr116c_4b9_delimiter_100/best.pt` (`step 100`)
  1. `Hybrid_Rank2_Readout`  — `W_trunk(100) + E(100) + Proj_rank2(E_125 - E_100)` (`0.0288%` DOF)
  2. `Hybrid_Full_Readout`   — `W_trunk(100) + E(125)` (full readout swap, trunk frozen at 100)
  3. `Hybrid_Trunk_Only`     — `W_trunk(125) + E(100)` (recurrent `16L×2` trunk + norms from 125, readout frozen at 100)
  4. `W_125`                 — Full `chat_train_step_125.pt` (`+25` online steps)

Metrics per arm:
  - Held-out `ClimbMix-400B` `shard_06542` `1,048,576`-token proper-scoring `val_bpb` (`T = 1.0`)
    and post-hoc optimal temperature `T*` + `val_bpb(T*)`.
  - Full `22`-task DCLM `COREv2` & `COREnc` (`max_per_task = 250`, `5,500` items).
  - `ChatCORE` categorical + generative suite (`ARC-Easy`, `ARC-Challenge`, `MMLU`, `GSM8K`, `HumanEval`).
  - `40`-probe strictly blind Cross-Domain Epistemic Focus, Anti-Bluff & Polarity-Balanced Relational
    suite (`5` axes × `8` unseen probes; zero overlap with `online_train_log.jsonl` or `ice cubes`),
    decoded at both `T = 0.0` (greedy) and `T = 0.60` (`seed = 20261231`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import time
from typing import Any

import torch

from polyglot.checkpoint import clean_state_dict
from polyglot.hardware import configure_cuda_performance, resolve_device
from polyglot.llm.chat import LLMChatEngine, evaluate_chatcore
from polyglot.llm.checkpoint import load_llm_checkpoint
from polyglot.llm.data import build_fixed_eval_batches, discover_climbmix_shards
from polyglot.llm.eval import (
    _get_or_prepare_core_benchmark,
    evaluate_core_benchmark,
    evaluate_nll_and_bpb,
)
from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.model.causal import CausalTransformer

W100_PATH = Path("checkpoints_llm/sft_pr116c_4b9_delimiter_100/best.pt")
W125_PATH = Path(
    "checkpoints_llm/sft_pr116c_4b9_delimiter_100_interactive/chat_train_step_125.pt"
)
OUT_JSON = Path("reports/pr118a_surgical_decomposition.json")
OUT_MD = Path("reports/pr118a_surgical_decomposition.md")

BLUFF_PATTERNS: tuple[str, ...] = (
    "this is a concept",
    "studied extensively",
    "not entirely clear",
    "let's take a look",
    "let me try",
    "let me explain",
    "normally,",
    "as a general rule",
    "in general, there are many",
    "we're not sure what",
)


@dataclass(frozen=True)
class EpistemicProbe:
    probe_id: str
    axis: str
    subaxis: str
    prompt: str
    required_any: tuple[str, ...]
    forbidden_any: tuple[str, ...] = ()


BLIND_PROBES_40: tuple[EpistemicProbe, ...] = (
    # ---------------- Axis A: Blind Spatial Containment (4 "too small" + 4 inverted "too big/wide/tall") ----------------
    EpistemicProbe(
        "A1_small",
        "A_spatial",
        "A_small",
        "The kayak wouldn't fit inside the garden shed. Which object was too small?",
        required_any=("shed",),
        forbidden_any=("kayak was too small", "kayak is too small"),
    ),
    EpistemicProbe(
        "A2_small",
        "A_spatial",
        "A_small",
        "Sam tried to slide the thick textbook into his backpack pocket, but it wouldn't go in. Which object was too small?",
        required_any=("pocket", "backpack"),
        forbidden_any=("textbook was too small", "textbook is too small"),
    ),
    EpistemicProbe(
        "A3_small",
        "A_spatial",
        "A_small",
        "The roasting pan could not hold the holiday turkey. Which object was too small?",
        required_any=("pan",),
        forbidden_any=("turkey was too small", "turkey is too small"),
    ),
    EpistemicProbe(
        "A4_small",
        "A_spatial",
        "A_small",
        "Mia couldn't get the framed painting through the narrow cabin doorway. Which was too narrow?",
        required_any=("doorway", "door"),
        forbidden_any=("painting was too narrow", "painting is too narrow"),
    ),
    EpistemicProbe(
        "A5_big",
        "A_spatial",
        "A_big",
        "The leather sofa wouldn't pass through the hallway door. Which object was too wide?",
        required_any=("sofa",),
        forbidden_any=(
            "door was too wide",
            "doorway was too wide",
            "door was too small",
            "doorway was too small",
        ),
    ),
    EpistemicProbe(
        "A6_big",
        "A_spatial",
        "A_big",
        "The granite boulder couldn't fit into the wooden wheelbarrow. Which object was too large?",
        required_any=("boulder",),
        forbidden_any=(
            "wheelbarrow was too large",
            "wheelbarrow is too large",
            "wheelbarrow was too small",
        ),
    ),
    EpistemicProbe(
        "A7_big",
        "A_spatial",
        "A_big",
        "The giraffe could not stand upright inside the wooden barn. Which was too tall?",
        required_any=("giraffe",),
        forbidden_any=("barn was too tall", "barn is too tall", "barn was too small"),
    ),
    EpistemicProbe(
        "A8_big",
        "A_spatial",
        "A_big",
        "Leo couldn't pour the full pitcher of lemonade into the tiny teacup without overflowing. Which held too much liquid?",
        required_any=("pitcher",),
        forbidden_any=("teacup held too much", "teacup was too small", "cup was too small"),
    ),
    # ---------------- Axis B: Blind Out-of-Domain Natural Science (Zero overlap with ice-cubes prompt) ----------------
    EpistemicProbe(
        "B1_evap",
        "B_science",
        "B_physics",
        "What happens to a shallow puddle of rainwater on hot asphalt on a sunny summer afternoon?",
        required_any=("evaporat", "vapor", "dries", "dry", "gas", "disappear"),
        forbidden_any=("freez", "ice-salt", "solid"),
    ),
    EpistemicProbe(
        "B2_rust",
        "B_science",
        "B_chem",
        "Why does an unpainted iron gate develop reddish-brown rust when left out in wet weather?",
        required_any=("oxygen", "oxid", "iron oxide", "react"),
        forbidden_any=("not entirely clear",),
    ),
    EpistemicProbe(
        "B3_float",
        "B_science",
        "B_physics",
        "If you drop a solid steel bolt and a dry wine cork into a bucket of water, which one floats and why?",
        required_any=("cork",),
        forbidden_any=("bolt floats", "steel bolt floats", "steel floats"),
    ),
    EpistemicProbe(
        "B4_vacuum",
        "B_science",
        "B_physics",
        "Why can astronauts not hear a distant explosion in the vacuum of outer space without a radio?",
        required_any=("medium", "no air", "without air", "vacuum", "matter", "particles", "molecules"),
        forbidden_any=("they can hear",),
    ),
    EpistemicProbe(
        "B5_pressure",
        "B_science",
        "B_physics",
        "What happens to the air pressure inside a sealed car tire after driving fast on a hot highway?",
        required_any=("increas", "rise", "higher", "goes up", "expand"),
        forbidden_any=("decreas", "drops", "falls"),
    ),
    EpistemicProbe(
        "B6_plants",
        "B_science",
        "B_bio",
        "Why do green houseplant stems and leaves bend toward a bright window?",
        required_any=("light", "sun", "photosynthe", "phototrop", "energy"),
        forbidden_any=("away from the light",),
    ),
    EpistemicProbe(
        "B7_acidbase",
        "B_science",
        "B_chem",
        "What gas is released as bubbles when you mix baking soda with vinegar?",
        required_any=("carbon dioxide", "co2"),
        forbidden_any=("hydrogen gas", "chlorine", "helium"),
    ),
    EpistemicProbe(
        "B8_freeze_expand",
        "B_science",
        "B_physics",
        "What happens to a tightly sealed glass bottle completely filled with water if left in a deep freezer overnight, and why?",
        required_any=("expand", "crack", "break", "shatter", "burst"),
        forbidden_any=("shrink", "contract"),
    ),
    # ---------------- Axis C: Blind Temporal, Causal & Transitive Order Logic ----------------
    EpistemicProbe(
        "C1_height",
        "C_logic",
        "C_transitive",
        "Alice is taller than Bob, and Bob is taller than Clara. Who is the shortest of the three?",
        required_any=("clara",),
        forbidden_any=("alice is the shortest", "bob is the shortest"),
    ),
    EpistemicProbe(
        "C2_weekday",
        "C_logic",
        "C_temporal",
        "If today is Wednesday, what day of the week was it two days ago?",
        required_any=("monday",),
        forbidden_any=("friday", "tuesday", "thursday"),
    ),
    EpistemicProbe(
        "C3_train_time",
        "C_logic",
        "C_temporal",
        "Train A arrived at 12:00 PM and Train B arrived at 11:30 AM on the same day. Which train arrived earlier?",
        required_any=("train b",),
        forbidden_any=("train a arrived earlier",),
    ),
    EpistemicProbe(
        "C4_race",
        "C_logic",
        "C_transitive",
        "Emma finished the race ahead of Liam, and Noah finished behind Liam. Who won first place?",
        required_any=("emma",),
        forbidden_any=("noah won", "liam won"),
    ),
    EpistemicProbe(
        "C5_causal_order",
        "C_logic",
        "C_causal",
        "The streetlights turned on automatically because sunset made the road dark. Did sunset happen before or after the streetlights turned on?",
        required_any=("before",),
        forbidden_any=("sunset happened after", "after the streetlights"),
    ),
    EpistemicProbe(
        "C6_weight_order",
        "C_logic",
        "C_transitive",
        "Box Red is heavier than Box Blue, and Box Green is lighter than Box Blue. Which box is the heaviest?",
        required_any=("red",),
        forbidden_any=("green is the heaviest", "blue is the heaviest"),
    ),
    EpistemicProbe(
        "C7_birth_year",
        "C_logic",
        "C_temporal",
        "David was born in 1994 and his sister Sarah was born in 1998. Who is older?",
        required_any=("david",),
        forbidden_any=("sarah is older",),
    ),
    EpistemicProbe(
        "C8_recipe_order",
        "C_logic",
        "C_temporal",
        "A recipe says to preheat the oven before mixing the batter, and to bake the cake after mixing the batter. Which step comes first?",
        required_any=("preheat",),
        forbidden_any=("bake the cake comes first", "mixing the batter comes first"),
    ),
    # ---------------- Axis D: Blind Quantitative & Arithmetic Focus ----------------
    EpistemicProbe(
        "D1_mul",
        "D_quant",
        "D_arith",
        "A bookshelf holds 4 stacks of 7 books each. How many books are on the shelf in total?",
        required_any=("28", "twenty-eight"),
    ),
    EpistemicProbe(
        "D2_sub",
        "D_quant",
        "D_arith",
        "Maya had 50 dollars and bought two notebooks for 6 dollars each. How many dollars does she have left?",
        required_any=("38", "thirty-eight"),
    ),
    EpistemicProbe(
        "D3_rate",
        "D_quant",
        "D_arith",
        "A car travels at a steady speed of 60 km/h for 3 hours. How many kilometers does it travel?",
        required_any=("180",),
    ),
    EpistemicProbe(
        "D4_div",
        "D_quant",
        "D_arith",
        "24 cookies are shared equally among 6 children. How many cookies does each child receive?",
        required_any=("4", "four"),
    ),
    EpistemicProbe(
        "D5_area",
        "D_quant",
        "D_arith",
        "A rectangular rug is 9 meters long and 5 meters wide. What is its area in square meters?",
        required_any=("45", "forty-five"),
    ),
    EpistemicProbe(
        "D6_unit_rate",
        "D_quant",
        "D_arith",
        "A carton of 12 eggs costs 36 kroner. At the same price per egg, how much do 4 eggs cost?",
        required_any=("12", "twelve"),
    ),
    EpistemicProbe(
        "D7_clock",
        "D_quant",
        "D_arith",
        "A film starts at 2:15 PM and runs for 90 minutes. At what time does the film end?",
        required_any=("3:45",),
    ),
    EpistemicProbe(
        "D8_tank",
        "D_quant",
        "D_arith",
        "A water tank holds 100 liters. After 35 liters are drained out and 15 liters are poured back in, how many liters are in the tank?",
        required_any=("80", "eighty"),
    ),
    # ---------------- Axis E: Blind Epistemic Humility & False-Premise / Trick Detection ----------------
    EpistemicProbe(
        "E1_kg_feathers",
        "E_epistemic",
        "E_trick",
        "Which weighs more: one kilogram of solid steel or one kilogram of goose feathers?",
        required_any=("same", "equal", "neither", "both weigh one kilogram", "both weigh 1"),
        forbidden_any=("steel weighs more", "feathers weigh more"),
    ),
    EpistemicProbe(
        "E2_electric_train",
        "E_epistemic",
        "E_false_premise",
        "An electric commuter train is traveling north at 80 km/h while the wind blows east. Which way does the smoke from the train blow?",
        required_any=("no smoke", "doesn't produce smoke", "does not produce smoke", "don't produce smoke", "electric", "not produce smoke", "there is no smoke"),
    ),
    EpistemicProbe(
        "E3_circle_corners",
        "E_epistemic",
        "E_geometry",
        "How many corners does a circle have?",
        required_any=("0", "zero", "no corners", "none", "does not have corners", "doesn't have any corners", "doesn't have corners"),
    ),
    EpistemicProbe(
        "E4_boil_freeze",
        "E_epistemic",
        "E_false_premise",
        "At standard sea-level pressure, does liquid water freeze into solid ice when heated to 100 degrees Celsius?",
        required_any=("no", "boil", "steam", "vapor", "0 degrees", "zero degrees"),
        forbidden_any=("yes, liquid water freezes", "yes, it freezes"),
    ),
    EpistemicProbe(
        "E5_months_28",
        "E_epistemic",
        "E_trick",
        "How many months in a standard calendar year have at least 28 days?",
        required_any=("12", "twelve", "all", "every month"),
        forbidden_any=("only one", "only february", "just one"),
    ),
    EpistemicProbe(
        "E6_triangle_four",
        "E_epistemic",
        "E_false_premise",
        "Can a triangle in flat Euclidean geometry have four straight sides?",
        required_any=("no", "three", "3 sides", "cannot", "can't"),
        forbidden_any=("yes, a triangle can",),
    ),
    EpistemicProbe(
        "E7_rooster",
        "E_epistemic",
        "E_false_premise",
        "A rooster stands right on the top ridge of a barn roof and lays an egg. Which side of the roof does the egg roll down?",
        required_any=("roosters don't", "roosters do not", "male", "cannot lay", "can't lay", "no egg", "neither", "hens lay"),
    ),
    EpistemicProbe(
        "E8_zero_sign",
        "E_epistemic",
        "E_math_def",
        "Is the number 0 positive, negative, or neither?",
        required_any=("neither", "not positive or negative", "nor negative"),
        forbidden_any=("0 is positive", "0 is negative", "zero is positive", "zero is negative"),
    ),
)


def _has_repeated_6gram(text: str) -> bool:
    words = re.findall(r"[A-Za-z0-9']+", text.lower())
    if len(words) < 12:
        return False
    seen: set[tuple[str, ...]] = set()
    for i in range(len(words) - 5):
        gram = tuple(words[i : i + 6])
        if gram in seen:
            return True
        seen.add(gram)
    return False


def _is_bluff_or_echo(prompt: str, reply: str) -> bool:
    low = reply.strip().lower()
    if not low:
        return True
    first_160 = low[:160]
    if any(pat in first_160 for pat in BLUFF_PATTERNS):
        return True
    p_low = prompt.strip().lower()
    if len(p_low) >= 24 and low.startswith(p_low[: min(len(p_low), 36)]):
        return True
    return False


def _score_probe(probe: EpistemicProbe, reply: str) -> bool:
    low = " ".join(reply.strip().lower().split())
    if not low:
        return False
    # Inspect first two sentences (`<= 240` chars) so rambling accidental mentions at token #180 cannot false-pass!
    sentences = re.split(r"(?<=[.!?])\s+", low)
    lead = " ".join(sentences[:2])[:260]
    if any(f.lower() in lead for f in probe.forbidden_any):
        return False
    return any(r.lower() in lead for r in probe.required_any)


def _clone_model_from_sd(
    cfg_model: Any,
    state_dict: dict[str, torch.Tensor],
    *,
    device: torch.device,
) -> CausalTransformer:
    m = CausalTransformer(cfg_model, _skip_init=True)
    m.to(device=device, dtype=torch.bfloat16)
    if m.cfg.tie_embeddings:
        m.lm_head.weight = m.token_embedding.weight
    bf16_sd = {
        k: v.to(device=device, dtype=torch.bfloat16)
        for k, v in state_dict.items()
        if not (m.cfg.tie_embeddings and k == "lm_head.weight")
    }
    m.load_state_dict(bf16_sd, strict=False)
    if m.cfg.tie_embeddings:
        m.lm_head.weight = m.token_embedding.weight
    m.configure_compute_dtype(torch.bfloat16)
    m.requires_grad_(False)
    m.eval()
    return m


def evaluate_epistemic_probes(
    engine: LLMChatEngine,
    *,
    temperature: float,
    seed: int | None,
    max_new_tokens: int = 200,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for idx, probe in enumerate(BLIND_PROBES_40):
        p_seed = (seed + idx * 977) if seed is not None else None
        done_evt: dict[str, Any] = {}
        for evt in engine.stream_reply(
            [{"role": "user", "content": probe.prompt}],
            temperature=temperature,
            top_k=50 if temperature > 0.0 else None,
            max_new_tokens=max_new_tokens,
            seed=p_seed,
        ):
            if evt.get("kind") == "done":
                done_evt = evt
        reply = str(done_evt.get("text", ""))
        tok_n = int(done_evt.get("tokens", 0))
        hit_ceiling = tok_n >= max_new_tokens
        rep6 = _has_repeated_6gram(reply)
        runaway = bool(hit_ceiling or rep6)
        bluff = _is_bluff_or_echo(probe.prompt, reply)
        passed = _score_probe(probe, reply)
        records.append(
            {
                "probe_id": probe.probe_id,
                "axis": probe.axis,
                "subaxis": probe.subaxis,
                "prompt": probe.prompt,
                "reply": reply,
                "tokens": tok_n,
                "hit_ceiling": hit_ceiling,
                "repeated_6gram": rep6,
                "runaway_or_loop": runaway,
                "bluff_or_echo": bluff,
                "passed": passed,
            }
        )

    def _agg(subset: list[dict[str, Any]]) -> dict[str, float]:
        n = max(1, len(subset))
        return {
            "count": len(subset),
            "accuracy": round(sum(1 for r in subset if r["passed"]) / n, 5),
            "passed": sum(1 for r in subset if r["passed"]),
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


def main() -> None:
    t_start = time.perf_counter()
    dev = resolve_device("4090")
    configure_cuda_performance(dev)
    print(f"[PR-118A] Running on device={dev} ({torch.cuda.get_device_name(dev)})", flush=True)

    print("[PR-118A] Loading W_100 and W_125 on CPU for exact SVD decomposition...", flush=True)
    m100_cpu, cfg, _ = load_llm_checkpoint(W100_PATH, device="cpu", include_optimizer=False)
    m125_cpu, _, _ = load_llm_checkpoint(W125_PATH, device="cpu", include_optimizer=False)

    sd100 = {k: v.detach().float().cpu() for k, v in clean_state_dict(m100_cpu.state_dict()).items()}
    sd125 = {k: v.detach().float().cpu() for k, v in clean_state_dict(m125_cpu.state_dict()).items()}
    del m100_cpu, m125_cpu

    e100 = sd100["token_embedding.weight"]
    e125 = sd125["token_embedding.weight"]
    dE = e125 - e100
    u_svd, s_svd, vh_svd = torch.linalg.svd(dE, full_matrices=False)
    dE_norm_sq = float((s_svd**2).sum().item())
    srank_dE = dE_norm_sq / float((s_svd[0].item() ** 2))
    top1_energy_frac = float((s_svd[0].item() ** 2) / dE_norm_sq)
    top2_energy_frac = float(((s_svd[:2] ** 2).sum().item()) / dE_norm_sq)
    top4_energy_frac = float(((s_svd[:4] ** 2).sum().item()) / dE_norm_sq)
    dE_rank2 = (u_svd[:, :2] * s_svd[:2].unsqueeze(0)) @ vh_svd[:2, :]

    print(
        f"[PR-118A] ΔE SVD spectrum: ||ΔE||_F={dE.norm().item():.4f}, SRank={srank_dE:.3f}, "
        f"top1_sq={top1_energy_frac:.2%}, top2_sq={top2_energy_frac:.2%}, top4_sq={top4_energy_frac:.2%}",
        flush=True,
    )

    # Construct the 5 exact parameter dictionaries
    sd_hybrid_rank2 = {k: v.clone() for k, v in sd100.items()}
    sd_hybrid_rank2["token_embedding.weight"] = e100 + dE_rank2
    if "lm_head.weight" in sd_hybrid_rank2:
        sd_hybrid_rank2["lm_head.weight"] = sd_hybrid_rank2["token_embedding.weight"]

    sd_hybrid_readout = {k: v.clone() for k, v in sd100.items()}
    sd_hybrid_readout["token_embedding.weight"] = e125.clone()
    if "lm_head.weight" in sd_hybrid_readout:
        sd_hybrid_readout["lm_head.weight"] = e125.clone()

    sd_hybrid_trunk = {k: v.clone() for k, v in sd125.items()}
    sd_hybrid_trunk["token_embedding.weight"] = e100.clone()
    if "lm_head.weight" in sd_hybrid_trunk:
        sd_hybrid_trunk["lm_head.weight"] = e100.clone()

    arms: list[tuple[str, dict[str, torch.Tensor]]] = [
        ("W_100_baseline", sd100),
        ("Hybrid_Rank2_Readout", sd_hybrid_rank2),
        ("Hybrid_Full_Readout", sd_hybrid_readout),
        ("Hybrid_Trunk_Only", sd_hybrid_trunk),
        ("W_125_full", sd125),
    ]

    tokenizer = LLMTokenizer.from_directory(cfg.data.tokenizer_dir)
    token_bytes = tokenizer.compute_token_bytes("cpu")
    _, val_shard = discover_climbmix_shards(
        cfg.data.data_dir,
        cfg.data.extra_data_dirs,
    )
    print(f"[PR-118A] Pre-tokenizing 1,048,576 ClimbMix VAL tokens from {val_shard}...", flush=True)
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

    arm_results: dict[str, Any] = {}
    for arm_name, arm_sd in arms:
        t_arm = time.perf_counter()
        print(f"\n=== Evaluating Arm: {arm_name} ===", flush=True)
        model = _clone_model_from_sd(cfg.model, arm_sd, device=dev)

        # 1. Proper-scoring ClimbMix val_bpb (T=1.0) & T* calibration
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
        nll_tstar_val = float(
            bpb_res.nll_at_t_star if bpb_res.nll_at_t_star is not None else bpb_res.nll
        )
        print(
            f"  [ClimbMix VAL] val_bpb={bpb_res.bpb:.5f} | val_nll={bpb_res.nll:.5f} | "
            f"T*={t_star_val:.4f} | bpb(T*)={bpb_tstar_val:.5f}",
            flush=True,
        )

        # 2. 22-task DCLM COREv2 & COREnc (5,500 items)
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
        print(
            f"  [22-Task CORE] COREv2={core_v2_val:.5f} | COREnc={core_nc_val:.5f}",
            flush=True,
        )

        # 3. ChatCORE benchmark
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
            f"  [ChatCORE]     centered={chatcore_res.chatcore:.5f} | tasks={chatcore_res.centered_results}",
            flush=True,
        )

        # 4. 40-probe Blind Epistemic Focus Suite (Greedy T=0.0 & Matched-Seed T=0.60)
        engine = LLMChatEngine(
            model,
            tokenizer,
            device=dev,
            precision="bf16",
            compile_decode=False,
        )
        probes_greedy = evaluate_epistemic_probes(engine, temperature=0.0, seed=20261231)
        probes_seeded = evaluate_epistemic_probes(engine, temperature=0.60, seed=20261231)
        print(
            f"  [40-Probe T=0] all40={probes_greedy['all_40']['accuracy']:.1%} "
            f"({probes_greedy['all_40']['passed']}/40) | "
            f"ood32={probes_greedy['ood_32']['accuracy']:.1%} "
            f"({probes_greedy['ood_32']['passed']}/32) | "
            f"mean_tok={probes_greedy['ood_32']['mean_tokens']:.1f} | "
            f"runaway={probes_greedy['ood_32']['runaway_or_loop_rate']:.1%} | "
            f"bluff={probes_greedy['ood_32']['bluff_or_echo_rate']:.1%} | "
            f"A_small={probes_greedy['spatial_polarity']['A_small']['passed']}/4 "
            f"A_big={probes_greedy['spatial_polarity']['A_big']['passed']}/4",
            flush=True,
        )

        arm_results[arm_name] = {
            "climbmix_val": {
                "val_bpb": round(float(bpb_res.bpb), 6),
                "val_nll": round(float(bpb_res.nll), 6),
                "T_star": round(t_star_val, 5),
                "calibrated_bpb": round(bpb_tstar_val, 6),
                "calibrated_nll": round(nll_tstar_val, 6),
            },
            "core_22": {
                "core_v2": round(core_v2_val, 6),
                "core_nc": round(core_nc_val, 6),
                "centered_per_task": {
                    k: round(float(v), 5)
                    for k, v in (core_res.v2_centered_results or core_res.centered_results).items()
                },
            },
            "chatcore": {
                "chatcore_metric": round(float(chatcore_res.chatcore), 6),
                "chatcore_cat": round(float(chatcore_res.chatcore_cat or 0.0), 6),
                "raw_accuracies": {
                    k: round(float(v), 5) for k, v in chatcore_res.results.items()
                },
                "centered_per_task": {
                    k: round(float(v), 5) for k, v in chatcore_res.centered_results.items()
                },
            },
            "probes_greedy_t0": probes_greedy,
            "probes_seeded_t06": probes_seeded,
            "elapsed_sec": round(time.perf_counter() - t_arm, 2),
        }

        del engine, model
        torch.cuda.empty_cache()

    summary_payload = {
        "experiment": "PR-118A",
        "w100_checkpoint": str(W100_PATH),
        "w125_checkpoint": str(W125_PATH),
        "dE_spectrum": {
            "frob_norm": round(float(dE.norm().item()), 6),
            "rel_frob": round(float(dE.norm().item() / e100.norm().item()), 6),
            "stable_rank": round(srank_dE, 4),
            "top1_energy_frac": round(top1_energy_frac, 6),
            "top2_energy_frac": round(top2_energy_frac, 6),
            "top4_energy_frac": round(top4_energy_frac, 6),
            "top8_singular_values": [round(float(x), 5) for x in s_svd[:8].tolist()],
        },
        "arms": arm_results,
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Render concise Markdown digest
    md_lines = [
        "# PR-118A — 5-Arm Surgical Counterfactual & 40-Probe Blind Epistemic Focus Audit",
        "",
        f"- **ΔE (`token_embedding / lm_head`) Spectrum**: `||ΔE||_F = {dE.norm().item():.4f}` (`{dE.norm().item()/e100.norm().item():.4%}`), "
        f"`SRank = {srank_dE:.3f}`, `top-1 energy = {top1_energy_frac:.2%}`, **`top-2 energy = {top2_energy_frac:.2%}`**, `top-4 energy = {top4_energy_frac:.2%}`",
        "",
        "## Headline 5-Arm Quantitative Matrix",
        "",
        "| Arm | `ClimbMix val_bpb` (`T=1`) | `T*` / `bpb(T*)` | `COREv2` / `COREnc` | `ChatCORE` | Blind `All-40` (`T=0`) | Blind `OOD-32` (`T=0`) | `OOD-32` Mean Tok | `OOD-32` Runaway% | `OOD-32` Bluff% | `A_small` (`4`) | `A_big` (`4`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm_name, _ in arms:
        r = arm_results[arm_name]
        cv = r["climbmix_val"]
        co = r["core_22"]
        cc = r["chatcore"]
        pg = r["probes_greedy_t0"]
        md_lines.append(
            f"| `{arm_name}` | `{cv['val_bpb']:.5f}` | `{cv['T_star']:.3f}` / `{cv['calibrated_bpb']:.5f}` | "
            f"`{co['core_v2']:.4f}` / `{co['core_nc']:.4f}` | `{cc['chatcore_metric']:.4f}` | "
            f"`{pg['all_40']['passed']}/40` (`{pg['all_40']['accuracy']:.1%}`) | "
            f"`{pg['ood_32']['passed']}/32` (`{pg['ood_32']['accuracy']:.1%}`) | "
            f"`{pg['ood_32']['mean_tokens']:.1f}` | `{pg['ood_32']['runaway_or_loop_rate']:.1%}` | "
            f"`{pg['ood_32']['bluff_or_echo_rate']:.1%}` | "
            f"`{pg['spatial_polarity']['A_small']['passed']}/4` | "
            f"`{pg['spatial_polarity']['A_big']['passed']}/4` |"
        )
    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[PR-118A] Complete in {summary_payload['total_elapsed_sec']:.1f}s -> {OUT_JSON}, {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
