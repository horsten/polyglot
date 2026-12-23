"""02_audit_revival_trajectories_and_geometry.py — CPU telemetry, thermal-replay, chord-angle & SVD audit.

Audits Tier-1 & Linked Tier-2 empirical claims strictly on CPU (`0` GPU memory):
  1. Raw `metrics.jsonl` + `backfill_cache.json` trajectory audit (Step-1 NLL, max transitional
     spike, final/best NLL, live-vs-shadow thermal gap, greedy BLEU, and 32-probe 5-Axis Mastery)
     across `flagship_tempered_200k`, `flagship_hybrid_200k`, `probe_tempered_resurrect_300k`,
     `revival_r1..r4`, `flagship_neocortex_350k`, `s2_quad_lr`, and `probe_s2_pe32_fp64_60k`.
  2. Exact blind verification of Memoryless L(eta_muon) Thermal Replay (`resurrect_300k` vs.
     historical `tempered_200k` interpolated at matched instantaneous `eta_muon`).
  3. 32-Stage Square-Gram FP64 Precision Negative Control (`probe_s2_pe32_fp64_60k` vs `s2_quad_lr`).
  4. Local CPU checkpoint weight-space audit (`best.pt` / `latest.pt`): Muon Frobenius norm,
     displacement `||W - W_199k||_F`, chord/vector angle (`36.0°` re-melt vs `5.74°..20.73°` revival),
     local transverse orthogonality against productive `199k -> 224k -> 350k` valley descent,
     tied embedding `||E||_F` (`-5.0%` deflation vs preservation), `RMSNorm` gains, and `beta_out`.
  5. Principal-Core SVD Perturbation Audit (Law 7) & Homeostatic `RMSNorm` Compensation (Law 8):
     `R2` exact `U_64^T W V_64 == Sigma_64` verification, `R1` `+6.76%` sigma_1 inflation,
     `core / core<->tail / tail<->tail` energy split, and `R2` vs `R1` `RMSNorm` gain shift.
  6. Graceful External Archive Check (`/run/media/th/Library/scratch/polyglot/checkpoints/...`):
     automatically computes `180k -> 199k` (`58.66` units) & `224k..230k` soup orthogonality when
     `/run/media/th/Library` is accessible outside the workspace-only sandbox.

Usage (strictly CPU, zero GPU memory):
    CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
        reviews/03_Crystal_Melting_and_Revival/scripts/02_audit_revival_trajectories_and_geometry.py
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from polyglot.config import load_config
from polyglot.optim.scheduler import LRSchedule
from polyglot.reporting import (
    _SUPERSEDED_PROMPT_SRCS,
    _classify_prompt,
    compute_axis_scores,
    score_online_eval_mastery,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
CKPT_ROOT = REPO_ROOT / "checkpoints"
ARCHIVE_ROOT = Path("/run/media/th/Library/scratch/polyglot/checkpoints")


def load_metrics_dedup(run_name: str) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    """Load `metrics.jsonl` for `run_name`, deduplicating resumed `eval` rows by step."""
    path = CKPT_ROOT / run_name / "metrics.jsonl"
    eval_by_step: dict[int, dict[str, Any]] = {}
    train_rows: list[dict[str, Any]] = []
    if not path.is_file():
        return eval_by_step, train_rows
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        rec = json.loads(raw)
        rtype = rec.get("type")
        if rtype == "eval" and "step" in rec:
            eval_by_step[int(rec["step"])] = rec
        elif rtype == "train":
            train_rows.append(rec)
    return dict(sorted(eval_by_step.items())), train_rows


def score_cached_beam4_mastery(run_name: str) -> tuple[float, int, int, str]:
    """Score cached `beams=4` 32-probe translations in `backfill_cache.json` on CPU (0 GPU decodes)."""
    cache_file = CKPT_ROOT / run_name / "backfill_cache.json"
    if not cache_file.is_file():
        return 0.0, 0, 0, "none"
    payload = json.loads(cache_file.read_text(encoding="utf-8"))
    saved_beams = payload.get("saved_beams", {})
    best_pct = -1.0
    best_good = 0
    best_step = 0
    best_tag = "none"
    for key, entry in saved_beams.items():
        if not key.endswith("::4"):
            continue
        trans = entry.get("translations", {})
        filtered = {
            k: v
            for k, v in trans.items()
            if "::" in k and k.split("::", 1)[1] not in _SUPERSEDED_PROMPT_SRCS
        }
        if not filtered:
            continue
        prompts = [
            _classify_prompt(k.split("::", 1)[0], k.split("::", 1)[1], idx)
            for idx, k in enumerate(sorted(filtered.keys()))
        ]
        scores, _, milestones = compute_axis_scores(prompts, filtered)
        good = sum(
            1 for p in prompts if any(b.get("kind") == "good" for b in milestones.get(p.key, []))
        )
        pct = float(scores.get("composite", 0.0))
        if (pct, good) > (best_pct, best_good):
            best_pct = pct
            best_good = good
            best_step = int(entry.get("step", 0))
            best_tag = key.split("::", 1)[0]
    return max(0.0, best_pct), best_good, best_step, best_tag


def is_muon_2d(name: str, tensor: torch.Tensor) -> bool:
    return (
        tensor.ndim == 2
        and "embedding" not in name
        and "lm_head" not in name
    )


def load_model_state_cpu(ckpt_path: Path) -> tuple[dict[str, torch.Tensor], int, float | None]:
    """Load only `model_state_dict` (in float32) and metadata on CPU without optimizer overhead."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd_raw = raw["model_state_dict"]
    clean_sd: dict[str, torch.Tensor] = {}
    for k, v in sd_raw.items():
        ck = k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k
        clean_sd[ck] = v.detach().to(dtype=torch.float32)
    step = int(raw.get("step", 0))
    bvl = float(raw["best_val_loss"]) if raw.get("best_val_loss") is not None else None
    del raw
    return clean_sd, step, bvl


def audit_section_1_trajectories() -> dict[str, dict[int, dict[str, Any]]]:
    print("=" * 118)
    print("SECTION 1 — RAW `metrics.jsonl` + `backfill_cache.json` REVIVAL & PRECISION TRAJECTORY AUDIT")
    print("=" * 118)

    runs = [
        ("flagship_tempered_200k", None, None),
        ("flagship_hybrid_200k", None, None),
        ("probe_tempered_resurrect_300k", "flagship_tempered_200k", 190000),
        ("revival_r1_tikhonov_spring", "flagship_tempered_200k", 199000),
        ("revival_r2_svd_corelock", "flagship_tempered_200k", 199000),
        ("revival_r3_zpd_kl_practice", "flagship_tempered_200k", 199000),
        ("revival_r4_neocortex_ema", "flagship_tempered_200k", 199000),
        ("flagship_neocortex_350k", "revival_r4_neocortex_ema", 224000),
        ("s2_quad_lr", None, None),
        ("probe_s2_pe32_fp64_60k", "s2_quad_lr", 20000),
    ]

    all_evals: dict[str, dict[int, dict[str, Any]]] = {}
    all_trains: dict[str, list[dict[str, Any]]] = {}
    for rname, _, _ in runs:
        ev, tr = load_metrics_dedup(rname)
        all_evals[rname] = ev
        all_trains[rname] = tr

    print(
        f"{'Run Name':<30} | {'Span':<11} | {'Step1 NLL (Δp)':<17} | {'MaxSpike (Δp)':<16} | "
        f"{'Best NLL @Step':<16} | {'Peak Greedy BLEU':<17} | {'Peak B4 Mastery'}"
    )
    print("-" * 118)

    for rname, parent_name, parent_step in runs:
        ev = all_evals[rname]
        steps = sorted(ev.keys())
        s_first, s_last = steps[0], steps[-1]
        parent_nll: float | None = None
        if parent_name is not None and parent_step is not None:
            pev = all_evals[parent_name]
            if parent_step in pev:
                parent_nll = float(pev[parent_step]["val_loss"])

        # For branched runs, examine only steps > parent_step
        post_steps = [s for s in steps if (parent_step is None or s > parent_step)]
        s1 = post_steps[0]
        nll_s1 = float(ev[s1]["val_loss"])
        s_max = max(post_steps, key=lambda s: float(ev[s]["val_loss"]))
        nll_max = float(ev[s_max]["val_loss"])
        s_best = min(post_steps, key=lambda s: float(ev[s]["val_loss"]))
        nll_best = float(ev[s_best]["val_loss"])

        peak_da_en = max((float(ev[s].get("da_en_bleu", 0.0)) for s in post_steps), default=0.0)
        peak_en_da = max((float(ev[s].get("en_da_bleu", 0.0)) for s in post_steps), default=0.0)

        b4_pct, b4_good, b4_step, _ = score_cached_beam4_mastery(rname)
        if b4_pct <= 0.0:
            # Fallback to online greedy mastery
            best_g = (0.0, 0, 0)
            for s in post_steps:
                mpct, mgood, _ = score_online_eval_mastery(ev[s])
                if (mpct, mgood) > (best_g[0], best_g[1]):
                    best_g = (mpct, mgood, s)
            mast_str = f"{best_g[0]:5.2f}% ({best_g[1]}/32 G)"
        else:
            mast_str = f"{b4_pct:5.2f}% ({b4_good}/32 @{b4_step//1000}k)"

        if parent_nll is not None:
            s1_str = f"{nll_s1:.4f} ({nll_s1 - parent_nll:+.4f})"
            sp_str = f"{nll_max:.4f} ({nll_max - parent_nll:+.4f})"
        else:
            s1_str = f"{nll_s1:.4f} (from 0)"
            sp_str = "—"

        span_str = f"{(parent_step or 0)//1000}k->{s_last//1000}k"
        best_str = f"{nll_best:.4f} @{s_best//1000}k"
        bleu_str = f"{peak_da_en:5.2f} / {peak_en_da:5.2f}"
        print(
            f"{rname:<30} | {span_str:<11} | {s1_str:<17} | {sp_str:<16} | "
            f"{best_str:<16} | {bleu_str:<17} | {mast_str}"
        )

    # Check live vs shadow thermal gap on R4 and flagship_neocortex_350k if logged
    for rname in ("revival_r4_neocortex_ema", "flagship_neocortex_350k"):
        ev = all_evals[rname]
        gaps = [(s, ev[s]["val_live_loss"], ev[s]["val_loss"], ev[s]["thermal_gap"]) for s in ev if "thermal_gap" in ev[s]]
        if gaps:
            print(
                f"  [Thermal-Gap Log {rname}]: start @{gaps[0][0]} live={gaps[0][1]:.4f} vs shadow={gaps[0][2]:.4f} "
                f"(gap={gaps[0][3]:+.4f}) -> end @{gaps[-1][0]} live={gaps[-1][1]:.4f} vs shadow={gaps[-1][2]:.4f} (gap={gaps[-1][3]:+.4f})"
            )

    return all_evals


def audit_section_2_thermal_replay_and_pe32(all_evals: dict[str, dict[int, dict[str, Any]]]) -> None:
    print("\n" + "=" * 118)
    print("SECTION 2 — BLIND MEMORYLESS L(eta_muon) THERMAL REPLAY (`probe_tempered_resurrect_300k` vs `tempered_200k`)")
    print("=" * 118)

    ev_t200 = all_evals["flagship_tempered_200k"]
    ev_res = all_evals["probe_tempered_resurrect_300k"]
    cfg_t200 = load_config(CKPT_ROOT / "flagship_tempered_200k" / "config.yaml")
    cfg_res = load_config(CKPT_ROOT / "probe_tempered_resurrect_300k" / "config.yaml")
    sch_t200 = LRSchedule(cfg_t200.optim, max_steps=200000)
    sch_res = LRSchedule(cfg_res.optim, max_steps=300000)

    t200_steps = np.array(sorted(ev_t200.keys()), dtype=np.float64)
    t200_nlls = np.array([float(ev_t200[int(s)]["val_loss"]) for s in t200_steps], dtype=np.float64)

    print(
        f"{'Resurrect Step':>14} | {'eta_muon(s)':>12} | {'Matched s_orig':>14} | "
        f"{'Interp L_200k(s_orig)':>21} | {'Actual L_res(s)':>15} | {'Replay Diff':>11}"
    )
    print("-" * 100)
    errs: list[float] = []
    for s in range(191000, 231000, 1000):
        if s not in ev_res:
            continue
        # Step `s` in metrics.jsonl corresponds to 0-indexed optimizer step `s - 1`
        lr_m = cfg_res.optim.muon_lr * sch_res.multiplier(s - 1)
        # Solve (1 - (s_orig - 2500)/197500)^1.5 = (1 - (s - 2500)/297500)^1.5
        s_orig = 2500.0 + (197500.0 / 297500.0) * (float(s) - 2500.0)
        pred_nll = float(np.interp(s_orig, t200_steps, t200_nlls))
        act_nll = float(ev_res[s]["val_loss"])
        diff = act_nll - pred_nll
        if s >= 202000:
            errs.append(diff)
        if s in (191000, 194000, 198000, 202000, 206000, 210000, 213000, 216000, 220000, 225000, 230000):
            print(
                f"{s:>14,d} | {lr_m:>12.4e} | {s_orig:>14.1f} | "
                f"{pred_nll:>21.4f} | {act_nll:>15.4f} | {diff:>+11.4f}"
            )

    rmse_202_230 = math.sqrt(sum(e * e for e in errs) / max(1, len(errs)))
    max_abs_202_230 = max(abs(e) for e in errs)
    # Linear glide slope comparison across 202k..230k vs matched s_orig 134,948..153,538
    xs_res = np.arange(202000, 231000, 1000, dtype=np.float64) / 1000.0
    ys_res = np.array([float(ev_res[int(x * 1000)]["val_loss"]) for x in xs_res])
    slope_res = float(np.polyfit(xs_res, ys_res, 1)[0])

    xs_orig = np.arange(135000, 154000, 1000, dtype=np.float64) / 1000.0
    ys_orig = np.array([float(ev_t200[int(x * 1000)]["val_loss"]) for x in xs_orig])
    slope_orig = float(np.polyfit(xs_orig, ys_orig, 1)[0])

    print(
        f"\n  [Thermal Replay Verdict (202k..230k, N={len(errs)} evals)]:\n"
        f"    RMSE vs historical L_200k(eta_muon) = {rmse_202_230:.4f} nats (max |diff| = {max_abs_202_230:.4f} nats)\n"
        f"    Glide slope dL/d(1k): resurrect = {slope_res:+.5f} vs historical = {slope_orig:+.5f} "
        f"(ratio = {slope_res / slope_orig:.3f}x vs theoretical schedule stretch 197.5/297.5 = {197.5 / 297.5:.3f}x)"
    )

    print("\n" + "=" * 118)
    print("SECTION 3 — 32-STAGE SQUARE-GRAM FP64 NEGATIVE CONTROL (`probe_s2_pe32_fp64_60k` vs `s2_quad_lr`)")
    print("=" * 118)
    ev_s2 = all_evals["s2_quad_lr"]
    ev_pe32 = all_evals["probe_s2_pe32_fp64_60k"]
    _, tr_s2 = load_metrics_dedup("s2_quad_lr")
    _, tr_pe32 = load_metrics_dedup("probe_s2_pe32_fp64_60k")
    med_tok_s2 = float(np.median([float(r["tok_per_sec"]) for r in tr_s2 if r.get("step", 0) > 20000]))
    med_tok_pe32 = float(np.median([float(r["tok_per_sec"]) for r in tr_pe32 if r.get("step", 0) > 20500]))

    print(f"{'Step':>8} | {'s2_quad_lr PE(8,BF16)':>22} | {'probe PE(32,FP64/FP32)':>24} | {'Delta NLL':>11}")
    print("-" * 76)
    for s in (21000, 25000, 30000, 35000, 40000, 45000, 50000, 55000, 59000, 60000):
        if s in ev_s2 and s in ev_pe32:
            v8 = float(ev_s2[s]["val_loss"])
            v32 = float(ev_pe32[s]["val_loss"])
            print(f"{s:>8,d} | {v8:>22.4f} | {v32:>24.4f} | {v32 - v8:>+11.4f}")
    best_s2 = min(float(v["val_loss"]) for v in ev_s2.values())
    best_pe32 = min(float(v["val_loss"]) for v in ev_pe32.values())
    print(
        f"  Best VAL NLL: PE(8, BF16) = {best_s2:.4f} vs PE(32, FP64) = {best_pe32:.4f} (Δ = {best_pe32 - best_s2:+.4f} nats)\n"
        f"  Median Throughput: PE(8, BF16) = {med_tok_s2:,.0f} tok/s vs PE(32, FP64) = {med_tok_pe32:,.0f} tok/s "
        f"({med_tok_s2 / max(1.0, med_tok_pe32):.2f}x throughput cost)"
    )


def audit_section_4_and_5_weight_geometry_and_svd() -> None:
    print("\n" + "=" * 118)
    print("SECTION 4 — LOCAL CPU WEIGHT-SPACE GEOMETRY, CHORD ANGLE, EMBEDDING NORM, RMSNORM & BETA_OUT AUDIT")
    print("=" * 118)

    ckpt_specs = [
        ("tempered_200k (best)", CKPT_ROOT / "flagship_tempered_200k" / "best.pt"),
        ("hybrid_200k (best)", CKPT_ROOT / "flagship_hybrid_200k" / "best.pt"),
        ("resurrect_300k (230k)", CKPT_ROOT / "probe_tempered_resurrect_300k" / "latest.pt"),
        ("revival_r1_spring", CKPT_ROOT / "revival_r1_tikhonov_spring" / "best.pt"),
        ("revival_r2_corelock64", CKPT_ROOT / "revival_r2_svd_corelock" / "best.pt"),
        ("revival_r3_zpd_kl", CKPT_ROOT / "revival_r3_zpd_kl_practice" / "best.pt"),
        ("revival_r4_neocortex", CKPT_ROOT / "revival_r4_neocortex_ema" / "best.pt"),
        ("neocortex_350k (best)", CKPT_ROOT / "flagship_neocortex_350k" / "best.pt"),
    ]

    states: dict[str, dict[str, torch.Tensor]] = {}
    steps_map: dict[str, int] = {}
    for label, path in ckpt_specs:
        sd, step, _ = load_model_state_cpu(path)
        states[label] = sd
        steps_map[label] = step

    base_label = "tempered_200k (best)"
    sd0 = states[base_label]
    muon_keys = sorted([k for k, v in sd0.items() if is_muon_2d(k, v)])
    norm_keys = sorted([k for k, v in sd0.items() if v.ndim == 1 and "norm" in k and k != "decoder_norm.weight"])
    assert len(muon_keys) == 108, f"Expected 108 Muon matrices, got {len(muon_keys)}"

    def flat_muon(sd: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([sd[k].reshape(-1) for k in muon_keys])

    # Legacy `probe_crystal_geometry.py` L134 filter (`"shared_embedding" not in k and "lm_head" not in k`),
    # which retained tied `encoder_embedding.weight` + `decoder_embedding.weight` aliases in §5.2/§5.4:
    legacy_keys = sorted(
        [k for k, v in sd0.items() if v.ndim == 2 and "shared_embedding" not in k and "lm_head" not in k]
    )

    def flat_legacy(sd: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([sd[k].reshape(-1) for k in legacy_keys])

    w0_flat = flat_muon(sd0).double()
    w0_norm = float(torch.linalg.vector_norm(w0_flat).item())
    w0_leg = flat_legacy(sd0).double()
    w0_leg_norm = float(torch.linalg.vector_norm(w0_leg).item())
    e0_norm = float(sd0["shared_embedding.weight"].double().norm().item())

    print(
        f"{'Checkpoint':<22} | {'Step':>6} | {'||W||_F':>8} | {'||W-W0||_F':>10} | {'MuonAng':>8} | "
        f"{'Leg(||W||/Δ/Ang)':<23} | {'||E||_F (Δ%)':>16} | {'HidNorm γ':>9} | {'beta_out':>8}"
    )
    print("-" * 130)

    flat_vecs: dict[str, torch.Tensor] = {}
    for label, _ in ckpt_specs:
        sd = states[label]
        wf = flat_muon(sd).double()
        flat_vecs[label] = wf.float()
        wn = float(torch.linalg.vector_norm(wf).item())
        dw_n = float(torch.linalg.vector_norm(wf - w0_flat).item())
        cos_w = max(-1.0, min(1.0, float(torch.dot(wf, w0_flat).item() / max(1e-30, wn * w0_norm))))
        ang_deg = math.degrees(math.acos(cos_w))

        wl = flat_legacy(sd).double()
        wln = float(torch.linalg.vector_norm(wl).item())
        dw_ln = float(torch.linalg.vector_norm(wl - w0_leg).item())
        cos_wl = max(-1.0, min(1.0, float(torch.dot(wl, w0_leg).item() / max(1e-30, wln * w0_leg_norm))))
        ang_leg = math.degrees(math.acos(cos_wl))
        leg_str = f"{wln:6.1f}/{dw_ln:6.2f}/{ang_leg:5.2f}°"

        emb = sd["shared_embedding.weight"]
        en = float(emb.double().norm().item())
        edelta = 100.0 * (en - e0_norm) / e0_norm
        mean_row_l2 = float(emb.norm(dim=-1).mean().item())
        dec_g = float(sd["decoder_norm.weight"].mean().item())
        hid_g = float(torch.cat([sd[k].reshape(-1) for k in norm_keys]).mean().item())
        beta_out = mean_row_l2 * dec_g

        print(
            f"{label:<22} | {steps_map[label]:>6,d} | {wn:>8.2f} | {dw_n:>10.2f} | {ang_deg:>7.2f}° | "
            f"{leg_str:<23} | {en:>7.2f} ({edelta:+6.2f}%) | {hid_g:>9.5f} | {beta_out:>8.4f}"
        )

    # Local Transverse Gauge-Shear Orthogonality Check against Productive Valley Descent (R4 & 350k)
    w0_flat_f32 = w0_flat.float()
    dw_res = flat_vecs["resurrect_300k (230k)"] - w0_flat_f32
    dw_r4 = flat_vecs["revival_r4_neocortex"] - w0_flat_f32
    dw_350 = flat_vecs["neocortex_350k (best)"] - w0_flat_f32

    for ref_name, dw_ref in (("199k->224k (R4 Neocortex)", dw_r4), ("199k->350k (Stage-2 Neocortex)", dw_350)):
        cos_align = float(F.cosine_similarity(dw_res.unsqueeze(0), dw_ref.unsqueeze(0)).item())
        par_norm = abs(cos_align) * float(dw_res.norm().item())
        perp_norm = math.sqrt(max(0.0, float(dw_res.pow(2).sum().item()) - par_norm * par_norm))
        perp_energy_pct = 100.0 * (1.0 - cos_align * cos_align)
        z_sigma = cos_align * math.sqrt(dw_res.numel())
        print(
            f"\n  [Local Valley-Alignment Audit vs {ref_name}]:\n"
            f"    ||W_230k - W_199k||_F = {dw_res.norm().item():.2f} units | cos = {cos_align:+.4f} ({z_sigma:+.0f} sigma in {dw_res.numel():,d}-D)\n"
            f"    Parallel downhill component = {par_norm:.2f} units | Transverse orthogonal component = {perp_norm:.2f} units "
            f"({perp_energy_pct:.2f}% squared step energy is transverse!)"
        )

    # Graceful External Archive Check (/run/media/th/Library/scratch/...)
    arch_t200 = ARCHIVE_ROOT / "flagship_tempered_200k"
    arch_res = ARCHIVE_ROOT / "probe_tempered_resurrect_300k"
    p_180k = arch_t200 / "step_180000.pt"
    p_190k = arch_t200 / "step_190000.pt"
    if os.access(p_180k, os.R_OK) and os.access(p_190k, os.R_OK):
        sd_180, _, _ = load_model_state_cpu(p_180k)
        sd_190, _, _ = load_model_state_cpu(p_190k)
        w180 = flat_muon(sd_180)
        w190 = flat_muon(sd_190)
        v_180_199 = w0_flat_f32 - w180
        cos_180 = float(F.cosine_similarity(dw_res.unsqueeze(0), v_180_199.unsqueeze(0)).item())
        par_180 = cos_180 * float(dw_res.norm().item())
        perp_180 = math.sqrt(max(0.0, float(dw_res.pow(2).sum().item()) - par_180 * par_180))
        print(
            f"\n  [External Archive Audit (180k->199k Crystal Descent vs 230k Re-Melt)]:\n"
            f"    ||W_199k - W_180k||_F = {v_180_199.norm().item():.2f} | ||W_199k - W_190k||_F = {(w0_flat_f32 - w190).norm().item():.2f}\n"
            f"    cos(W_230k - W_199k, W_199k - W_180k) = {cos_180:+.4f} -> parallel = {par_180:.2f}, "
            f"transverse = {perp_180:.2f} ({100.0 * (1.0 - cos_180**2):.2f}% transverse squared energy!)"
        )
        soup_files = sorted(arch_res.glob("step_*.pt"))[-6:]
        if soup_files:
            soup_vecs = [flat_muon(load_model_state_cpu(p)[0]) for p in soup_files] + [flat_vecs["resurrect_300k (230k)"]]
            w_soup = sum(soup_vecs) / len(soup_vecs)
            dw_soup = w_soup - w0_flat_f32
            cos_soup = float(F.cosine_similarity(dw_soup.unsqueeze(0), v_180_199.unsqueeze(0)).item())
            print(
                f"    7-ckpt Resurrect Soup (224k..230k): ||W_soup - W_199k||_F = {dw_soup.norm().item():.2f}, "
                f"cos with 180k->199k = {cos_soup:+.4f} ({100.0 * (1.0 - cos_soup**2):.2f}% transverse squared energy!)"
            )
    else:
        print(
            "\n  [External Archive Note]: `/run/media/th/Library/scratch` is outside the workspace-only sandbox "
            "(skipping archived `step_180000.pt` / `step_224000..229000.pt` reads; run outside sandbox or see "
            "`scripts/03_full_crystal_soup_and_tstar_audit.py` to reproduce `||W_199k-W_180k||_F = 58.66` & soup checks)."
        )

    print("\n" + "=" * 118)
    print("SECTION 5 — PRINCIPAL-CORE SVD PERTURBATION AUDIT (LAW 7) & HOMEOSTATIC RMSNORM COMPENSATION (LAW 8)")
    print("=" * 118)

    # Compute SVD basis of W_199k across all 108 Muon matrices once on CPU
    svd_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    srank_w0: list[float] = []
    for k in muon_keys:
        w = sd0[k]
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        svd_cache[k] = (u, s, vh)
        srank_w0.append(float(s.pow(2).sum().item() / max(1e-30, float(s[0].item()) ** 2)))

    print(f"Parent `W_199k` Mean Muon Stable Rank across 108 matrices: {np.mean(srank_w0):.2f}")
    print(
        f"\n{'Revival Run':<22} | {'Core64 Err':>10} | {'Δσ_1 (%)':>9} | {'Δσ_1..64':>9} | "
        f"{'E[Core64]':>9} | {'E[Core256]':>10} | {'E[Out256]':>9} | {'Mean SRank':>10}"
    )
    print("-" * 118)

    for label in (
        "resurrect_300k (230k)",
        "revival_r1_spring",
        "revival_r2_corelock64",
        "revival_r3_zpd_kl",
        "revival_r4_neocortex",
        "neocortex_350k (best)",
    ):
        sd = states[label]
        core64_err_sq = 0.0
        tot_dw_sq = 0.0
        e_c64 = 0.0
        e_c256 = 0.0
        ds1_pcts: list[float] = []
        ds64_pcts: list[float] = []
        sranks: list[float] = []

        for k in muon_keys:
            u, s, vh = svd_cache[k]
            w_cur = sd[k]
            dw = w_cur - sd0[k]
            # Transform dW into W_199k's singular basis: M = U^T dW V (512 x 512)
            m_basis = u.T @ dw @ vh.T
            tot_sq = float(dw.pow(2).sum().item())
            c64_mat = m_basis[:64, :64]
            c256_mat = m_basis[:256, :256]

            core64_err_sq += float(c64_mat.pow(2).sum().item())
            tot_dw_sq += tot_sq
            e_c64 += float(c64_mat.pow(2).sum().item())
            e_c256 += float(c256_mat.pow(2).sum().item())

            diag_dw = torch.diagonal(m_basis)
            ds1_pcts.append(100.0 * float(diag_dw[0].item() / s[0].item()))
            ds64_pcts.append(100.0 * float((diag_dw[:64] / s[:64]).mean().item()))

            # Fast exact spectral norm of w_cur via matrix_norm(ord=2)
            s1_cur = float(torch.linalg.matrix_norm(w_cur, ord=2).item())
            sranks.append(float(w_cur.pow(2).sum().item() / max(1e-30, s1_cur * s1_cur)))

        pct_c64 = 100.0 * e_c64 / max(1e-30, tot_dw_sq)
        pct_c256 = 100.0 * e_c256 / max(1e-30, tot_dw_sq)
        pct_out256 = 100.0 - pct_c256
        print(
            f"{label:<22} | {math.sqrt(core64_err_sq):>10.4f} | {np.mean(ds1_pcts):>+8.2f}% | "
            f"{np.mean(ds64_pcts):>+8.2f}% | {pct_c64:>8.2f}% | {pct_c256:>9.2f}% | "
            f"{pct_out256:>8.2f}% | {np.mean(sranks):>10.2f}"
        )

    # Law 8: Block-by-block RMSNorm gain comparison (W_199k vs R1 vs R2)
    sd_r1 = states["revival_r1_spring"]
    sd_r2 = states["revival_r2_corelock64"]
    r2_gt_r1 = 0
    print("\n  [Law 8 Homeostatic RMSNorm Compensation Check (`R2` locked k=64 vs `R1` unlocked)]:")
    sample_norms = [
        "encoder_layers.5.self_attn_norm.weight",
        "encoder_layers.5.ffn_norm.weight",
        "decoder_layers.5.self_attn_norm.weight",
        "decoder_layers.5.cross_attn_norm.weight",
        "decoder_layers.5.ffn_norm.weight",
        "decoder_norm.weight",
    ]
    for nk in norm_keys + ["decoder_norm.weight"]:
        if float(sd_r2[nk].mean().item()) > float(sd_r1[nk].mean().item()):
            r2_gt_r1 += 1
    for nk in sample_norms:
        if nk in sd0:
            g0 = float(sd0[nk].mean().item())
            g1 = float(sd_r1[nk].mean().item())
            g2 = float(sd_r2[nk].mean().item())
            print(
                f"    {nk:<40}: W_199k={g0:.5f} -> R1={g1:.5f} -> R2={g2:.5f} "
                f"(R2 vs R1: {100.0 * (g2 - g1) / g1:+.2f}%, R2 vs W_199k: {100.0 * (g2 - g0) / g0:+.2f}%)"
            )
    print(
        f"    Across all {len(norm_keys) + 1} RMSNorm vectors, R2 mean gain > R1 mean gain in "
        f"{r2_gt_r1}/{len(norm_keys) + 1} layers (while R1 & R2 converged to identical 1.3658 VAL NLL)."
    )


def main() -> None:
    t0 = time.perf_counter()
    assert not torch.cuda.is_available(), "CUDA must be hidden (CPU-only audit)!"
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    all_evals = audit_section_1_trajectories()
    audit_section_2_thermal_replay_and_pe32(all_evals)
    audit_section_4_and_5_weight_geometry_and_svd()
    print(f"\n[OK] Completed 02_audit_revival_trajectories_and_geometry.py on CPU in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
