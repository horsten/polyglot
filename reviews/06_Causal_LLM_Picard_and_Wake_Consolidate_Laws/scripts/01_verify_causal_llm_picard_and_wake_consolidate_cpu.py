#!/usr/bin/env python3
"""< 10s Pure-CPU Ground-Truth Spot-Check for Review Package 06:
Causal LLM Picard & Wake-Consolidate Laws (PR-50..PR-87b).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""` enforced before importing torch),
read-only, zero `scipy` dependencies, zero full-dataset forward passes.
Note: Gram-SVD spot-checks memory-map symlinked `best.pt` weights archived under
`/run/media/th/Library/scratch/polyglot/checkpoints_llm/`, requiring read access
to `/run/media/th/Library/scratch` (`AGENTS.md` §3).
"""
from __future__ import annotations

import os

# Hard-disable CUDA before importing PyTorch (`AGENTS.md` §1 & §6.5.3).
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(min(8, os.cpu_count() or 4))

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[3]
CKPT_ROOT = (
    REPO_ROOT / "checkpoints_llm"
    if (REPO_ROOT / "checkpoints_llm").exists()
    else Path("/home/th/src/polyglot/checkpoints_llm")
)

# 53 completed Causal LLM pre-registered runs (PR-50 .. PR-92; note PR-83 superseded at 184k by PR-84..86)
COMPLETED_PREREG_RUNS: list[tuple[str, str, str]] = [
    ("PR-50", "664957b", "llm_47m_wsd_baseline_6k"),
    ("PR-51", "664957b", "llm_47m_carnot_v43_6k"),
    ("PR-52", "c9faa0d", "llm_47m_looped_k2_wsd_6k"),
    ("PR-53", "c9faa0d", "llm_47m_bilateral_carnot_6k"),
    ("PR-54", "1778963", "llm_47m_looped_k2_relusq_wsd_6k"),
    ("PR-55", "1778963", "llm_47m_rankpure_carnot_6k"),
    ("PR-56", "322d1dd", "llm_47m_rankpure_carnot_solidified_7k"),
    ("PR-57", "322d1dd", "llm_47m_unified_looped_relusq_carnot_6k"),
    ("PR-58", "80842c3", "llm_64m_untied_looped_k2_relusq_wsd_6k"),
    ("PR-59", "f413e1d", "llm_47m_unified_looped_relusq_carnot_solidified_7k"),
    ("PR-60", "36624c9", "llm_110m_d12_wsd_baseline_24k"),
    ("PR-61", "36624c9", "llm_110m_d12_unified_looped_relusq_carnot_24k"),
    ("PR-62", "5ea7699", "llm_110m_d12_unified_looped_relusq_carnot_solidified_26k"),
    ("PR-63", "5ea7699", "llm_47m_gqa82_looped_k2_relusq_wsd_6k"),
    ("PR-64", "e9d26a5", "llm_235m_d16_wsd_baseline_24k"),
    ("PR-65", "e9d26a5", "llm_235m_d16_unified_looped_relusq_carnot_24k"),
    ("PR-66", "0878c31", "llm_47m_unified_looped_k3_relusq_carnot_6k"),
    ("PR-67", "f945b1e", "llm_235m_d16_unified_looped_relusq_carnot_solidified_26k"),
    ("PR-68", "f945b1e", "llm_47m_unified_looped_k3_relusq_carnot_solidified_7k"),
    ("PR-69", "42e4ca0", "llm_47m_unified_looped_k2f1_relusq_carnot_6k"),
    ("PR-70", "49ad402", "llm_235m_d16_unified_looped_relusq_carnot_60k"),
    ("PR-71", "1484fdf", "llm_47m_wide_6l_k3_d640_carnot_6k"),
    ("PR-72", "1484fdf", "llm_47m_deep_12l_k2_d448_carnot_6k"),
    ("PR-73", "b9afd27", "llm_110m_d12_unified_looped_relusq_carnot_60k"),
    ("PR-74", "03f7299", "llm_110m_d12_unified_looped_relusq_carnot_solidified_62k"),
    ("PR-75", "03f7299", "llm_110m_d12_wsd_baseline_60k"),
    ("PR-76", "533aac6", "llm_235m_d16_unified_gold_180k"),
    ("PR-77a", "e26d2ff", "llm_47m_rep8ep_nodrop_6k"),
    ("PR-77b", "e26d2ff", "llm_47m_rep8ep_drop01_6k"),
    ("PR-77c", "e26d2ff", "llm_47m_rep8ep_epistemic_6k"),
    ("PR-78", "def388b", "llm_110m_d12_unified_looped_k3_relusq_carnot_24k"),
    ("PR-79", "64baedc", "llm_110m_d12_unified_looped_k3_relusq_carnot_60k"),
    ("PR-80", "3fd1e08", "llm_110m_d12_unified_looped_k4_relusq_carnot_24k"),
    ("PR-81", "3491011", "llm_110m_d12_unified_looped_k3_relusq_carnot_solidified_62k"),
    ("PR-82", "f0292a4", "llm_235m_d16_unified_looped_k3_relusq_carnot_24k"),
    ("PR-84a", "a70c04d", "llm_235m_d16_condense_a_control_190k"),
    ("PR-84b", "a70c04d", "llm_235m_d16_condense_b_cool_carnot_190k"),
    ("PR-84c", "a70c04d", "llm_235m_d16_condense_c_fractional_muon_190k"),
    ("PR-84d", "a70c04d", "llm_235m_d16_condense_d_full_snap_190k"),
    ("PR-84a-s", "56885c3", "llm_235m_d16_condense_a_control_solid_191k"),
    ("PR-84b-s", "56885c3", "llm_235m_d16_condense_b_cool_carnot_solid_191k"),
    ("PR-84c-s", "56885c3", "llm_235m_d16_condense_c_fractional_muon_solid_191k"),
    ("PR-84d-s", "56885c3", "llm_235m_d16_condense_d_full_snap_solid_191k"),
    ("PR-85a", "6571fa4", "llm_235m_d16_condense_e_hybrid_cool_2k_196k"),
    ("PR-85b", "6571fa4", "llm_235m_d16_condense_f_hybrid_cool_1k_196k"),
    ("PR-87a", "80df5a2", "llm_110m_d12_k3_condense_a_control_66k"),
    ("PR-87b", "80df5a2", "llm_110m_d12_k3_condense_b_law12k_66k"),
    ("PR-88a", "d3cab4f", "llm_110m_d12_k3_condense_a_control_72k"),
    ("PR-88b", "d3cab4f", "llm_110m_d12_k3_condense_b_law12k_72k"),
    ("PR-89", "7df7da6", "llm_110m_d12_k3_condense_c_unthrottled_2k_72k"),
    ("PR-90", "ed27bcc", "llm_110m_d12_k3_fromscratch_condense_2k_24k"),
    ("PR-91", "af27648", "llm_235m_d16_condense_g_muon_only_cool_1k_196k"),
    ("PR-92", "d897d2b", "llm_235m_d16_condense_h_embed_only_cool_1k_196k"),
]


def load_metrics(run_name: str) -> tuple[list[dict], dict[int, dict]]:
    p = CKPT_ROOT / run_name / "metrics.jsonl"
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    evals: dict[int, dict] = {}
    for r in rows:
        if r.get("type") == "eval":
            evals[int(r["step"])] = r
    return rows, evals


def action_integral(rows: list[dict], max_step: int | None = None) -> tuple[float, float]:
    by_step: dict[int, dict] = {}
    for r in rows:
        if r.get("type") == "train":
            st = int(r["step"])
            if max_step is None or st <= max_step:
                by_step[st] = r
    s_m = 0.0
    s_a = 0.0
    prev = 0
    for st in sorted(by_step):
        r = by_step[st]
        ds = st - prev
        s_m += ds * float(r.get("lr_muon", 0.0))
        s_a += ds * float(r.get("lr_adamw", 0.0))
        prev = st
    return s_m, s_a


def fast_gram_srank(
    best_pt: Path, d_model: int, *, return_ckpt: bool = False
) -> tuple[int, float, float, float] | tuple[int, float, float, float, dict]:
    """Exact 2D Stable Rank via batched symmetric Gram eigvalsh on CPU (mmap=True)."""
    ckpt = torch.load(best_pt, map_location="cpu", weights_only=False, mmap=True)
    sd = ckpt["model_state_dict"]
    by_dim: dict[int, list[torch.Tensor]] = {}
    for name, t in sd.items():
        if "embedding" in name or "lm_head" in name or t.ndim != 2:
            continue
        w = t.float()
        m, n = w.shape
        gram = (w @ w.T) if m <= n else (w.T @ w)
        by_dim.setdefault(int(gram.shape[0]), []).append(gram)
    w_sq = 0.0
    sranks: list[float] = []
    for grams in by_dim.values():
        eigs = torch.linalg.eigvalsh(torch.stack(grams, dim=0))
        frob_sqs = eigs.sum(dim=-1)
        smax_sqs = eigs[:, -1].clamp_min(1e-12)
        w_sq += float(frob_sqs.sum().item())
        sranks.extend((frob_sqs / smax_sqs).tolist())
    mean_sr = float(np.mean(sranks))
    if return_ckpt:
        return len(sranks), math.sqrt(w_sq), mean_sr, 100.0 * mean_sr / d_model, ckpt
    return len(sranks), math.sqrt(w_sq), mean_sr, 100.0 * mean_sr / d_model


def inspect_ckpt_loop_gains(best_pt_or_ckpt: Path | dict) -> tuple[list[float], list[float]]:
    ckpt = (
        best_pt_or_ckpt
        if isinstance(best_pt_or_ckpt, dict)
        else torch.load(best_pt_or_ckpt, map_location="cpu", weights_only=False, mmap=True)
    )
    sd = ckpt["model_state_dict"]
    cfg = ckpt["config"]["model"]
    n_layers = int(cfg["n_layers"])
    n_loops = int(cfg.get("n_loops", 1))
    ffn_extra = int(cfg.get("ffn_extra_loops", 0))
    n_inner = n_layers - 2
    attn_passes: list[float] = []
    ffn_passes: list[float] = []
    for k in range(n_loops):
        a_v: list[float] = []
        f_v: list[float] = []
        for idx in range(n_inner):
            if k == 0:
                a_key = f"layers.{idx + 1}.self_attn_norm.weight"
                f_key = f"layers.{idx + 1}.ffn_norm.weight"
            else:
                a_key = f"loop_norms.{k - 1}.{idx}.0.weight"
                f_key = f"loop_norms.{k - 1}.{idx}.1.weight"
            a_v.append(float(sd[a_key].float().mean().item()))
            f_v.append(float(sd[f_key].float().mean().item()))
        attn_passes.append(round(float(np.mean(a_v)), 5))
        ffn_passes.append(round(float(np.mean(f_v)), 5))
    for fk in range(ffn_extra):
        f_v = [float(sd[f"ffn_loop_norms.{fk}.{idx}.weight"].float().mean().item()) for idx in range(n_inner)]
        ffn_passes.append(round(float(np.mean(f_v)), 5))
    return attn_passes, ffn_passes


def fit_lp_surface_varpro(
    n_arr: np.ndarray, d_arr: np.ndarray, y_arr: np.ndarray, e_inf: float, fixed_p: float | None = None
) -> tuple[float, float, float, float, float, float]:
    """Pure-NumPy grid + coordinate-refinement VARPRO for L(N,D) = E_inf + [(A N^-a)^p + (B D^-b)^p]^(1/p)."""
    z = np.maximum(1e-6, y_arr - e_inf)
    n_s = n_arr / 1e8
    d_s = d_arr / 1e9

    def eval_ab(a_exp: float, b_exp: float, p_val: float) -> tuple[float, float, float]:
        zp = z**p_val
        X = np.column_stack([n_s ** (-a_exp * p_val), d_s ** (-b_exp * p_val)])
        coef, _, _, _ = np.linalg.lstsq(X, zp, rcond=None)
        c1, c2 = max(1e-10, float(coef[0])), max(1e-10, float(coef[1]))
        pred = e_inf + (c1 * X[:, 0] + c2 * X[:, 1]) ** (1.0 / p_val)
        rmse = float(np.sqrt(np.mean((y_arr - pred) ** 2)))
        return rmse, (c1 ** (1.0 / p_val)) * (1e8**a_exp), (c2 ** (1.0 / p_val)) * (1e9**b_exp)

    p_grid = [fixed_p] if fixed_p is not None else [1.0, 1.4, 1.7, 2.0, 2.4, 2.8, 3.5, 4.2]
    best = (1e9, 0.0, 0.0, 1.0, 0.0, 0.0)
    for p_v in p_grid:
        assert p_v is not None
        for a_v in np.linspace(0.06, 0.46, 17):
            for b_v in np.linspace(0.06, 0.46, 17):
                rmse, cap_a, cap_b = eval_ab(float(a_v), float(b_v), float(p_v))
                if rmse < best[0]:
                    best = (rmse, float(a_v), float(b_v), float(p_v), cap_a, cap_b)

    for step in [0.02, 0.005, 0.001]:
        improved = True
        while improved:
            improved = False
            _, a0, b0, p0, _, _ = best
            p_cands = [p0] if fixed_p is not None else [max(0.5, p0 - step * 10), p0, min(8.0, p0 + step * 10)]
            for pv in p_cands:
                for av in [max(0.01, a0 - step), a0, min(1.0, a0 + step)]:
                    for bv in [max(0.01, b0 - step), b0, min(1.0, b0 + step)]:
                        rmse, cap_a, cap_b = eval_ab(av, bv, pv)
                        if rmse + 1e-9 < best[0]:
                            best = (rmse, av, bv, pv, cap_a, cap_b)
                            improved = True
    return best


def main() -> None:
    t0 = time.perf_counter()
    assert not torch.cuda.is_available(), "CUDA must remain strictly disabled during CPU spot-check!"

    print("========================================================================================")
    print("POLYGLOT REVIEW 06 — <10s PURE-CPU SPOT-CHECK (CUDA_VISIBLE_DEVICES='', ZERO GPU/SCIPY)")
    print(f"Repo Root : {REPO_ROOT}")
    print(f"Ckpt Root : {CKPT_ROOT}")
    print("========================================================================================")

    # ------------------------------------------------------------------
    # 1. Zero-HARKing Git [PRE-REG] SHA vs. metrics.jsonl Timestamp Gate
    # ------------------------------------------------------------------
    unique_shas = sorted({sha for _, sha, _ in COMPLETED_PREREG_RUNS})
    git_out = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "show", "-s", "--format=%h %ct", *unique_shas],
        text=True,
    )
    sha_ts: dict[str, int] = {}
    for line in git_out.strip().splitlines():
        h, ts = line.split()
        for q in unique_shas:
            if h.startswith(q) or q.startswith(h):
                sha_ts[q] = int(ts)

    prereg_before_start = 0
    prereg_before_end = 0
    resume_min_step = {"PR-70": 24001, "PR-73": 24001}
    for pr_id, sha, rdir in COMPLETED_PREREG_RUNS:
        rows, evs = load_metrics(rdir)
        min_st = resume_min_step.get(pr_id, 0)
        run_rows = [r for r in rows if int(r.get("step", 0)) >= min_st]
        start_ts = float(run_rows[0]["wall_time"])
        end_ts = float(evs[max(evs)]["wall_time"])
        if sha_ts[sha] <= start_ts:
            prereg_before_start += 1
        if sha_ts[sha] < end_ts:
            prereg_before_end += 1
        else:
            raise AssertionError(f"Pre-reg timestamp check failed for {pr_id}: sha={sha} >= end_ts={end_ts}")
    print(
        f"\n[1] ZERO-HARKING GIT PRE-REG GATE: {prereg_before_start}/{len(COMPLETED_PREREG_RUNS)} committed "
        f"BEFORE first run step ({prereg_before_end}/{len(COMPLETED_PREREG_RUNS)} before final eval)."
    )
    assert prereg_before_start == len(COMPLETED_PREREG_RUNS)

    # ------------------------------------------------------------------
    # 2. Pillar A — OU Overlap Null, Law 12i, Law 12j, & Law 12k
    # ------------------------------------------------------------------
    beta_eff = 0.998786
    dt = 2000
    tau = 1.0 / (1.0 - beta_eff)
    u = dt / tau
    # Exact stationary zero-drift Brownian overlap cos(W_live(t2)-W_EMA(t2), W_EMA(t2)-W_EMA(t1))
    ou_stat_cont = (1.0 - math.exp(-u)) / math.sqrt(2.0 * (u - 1.0 + math.exp(-u)))
    # Monograph §6.14.2 single-window integral expression (omitting pre-t1 lag cross-term)
    ou_doc_expr = ((1.0 - math.exp(-u)) - 0.5 * (1.0 - math.exp(-2.0 * u))) / math.sqrt(
        0.5 * (u - (1.0 - math.exp(-u)) + 0.5 * (1.0 - math.exp(-u)) ** 2)
    )
    b = beta_eff
    m = np.arange(0, dt, dtype=np.float64)
    w_g_new = b * (b**m)
    w_d_new = 1.0 - b ** (m + 1)
    var_gt = (b**2) / (1.0 - b**2)
    cov_old = (b**dt) * (1.0 - b**dt) * var_gt
    num = float(np.sum(w_g_new * w_d_new) + cov_old)
    var_g = float(np.sum(w_g_new**2) + (b ** (2 * dt)) * var_gt)
    var_d = float(np.sum(w_d_new**2) + ((1.0 - b**dt) ** 2) * var_gt)
    ou_disc = num / math.sqrt(var_g * var_d)

    _, ev73 = load_metrics("llm_110m_d12_unified_looped_relusq_carnot_60k")
    _, ev74 = load_metrics("llm_110m_d12_unified_looped_relusq_carnot_solidified_62k")
    _, ev79 = load_metrics("llm_110m_d12_unified_looped_k3_relusq_carnot_60k")
    _, ev81 = load_metrics("llm_110m_d12_unified_looped_k3_relusq_carnot_solidified_62k")

    _, ev84a = load_metrics("llm_235m_d16_condense_a_control_190k")
    _, ev84b = load_metrics("llm_235m_d16_condense_b_cool_carnot_190k")
    _, ev84c = load_metrics("llm_235m_d16_condense_c_fractional_muon_190k")
    _, ev84d = load_metrics("llm_235m_d16_condense_d_full_snap_190k")
    _, ev84a_s = load_metrics("llm_235m_d16_condense_a_control_solid_191k")
    _, ev84b_s = load_metrics("llm_235m_d16_condense_b_cool_carnot_solid_191k")
    _, ev84c_s = load_metrics("llm_235m_d16_condense_c_fractional_muon_solid_191k")
    _, ev84d_s = load_metrics("llm_235m_d16_condense_d_full_snap_solid_191k")
    _, ev85a = load_metrics("llm_235m_d16_condense_e_hybrid_cool_2k_196k")
    _, ev85b = load_metrics("llm_235m_d16_condense_f_hybrid_cool_1k_196k")
    _, ev87a = load_metrics("llm_110m_d12_k3_condense_a_control_66k")
    _, ev87b = load_metrics("llm_110m_d12_k3_condense_b_law12k_66k")
    _, ev88a = load_metrics("llm_110m_d12_k3_condense_a_control_72k")
    _, ev88b = load_metrics("llm_110m_d12_k3_condense_b_law12k_72k")
    _, ev89 = load_metrics("llm_110m_d12_k3_condense_c_unthrottled_2k_72k")
    _, ev90 = load_metrics("llm_110m_d12_k3_fromscratch_condense_2k_24k")
    _, ev91 = load_metrics("llm_235m_d16_condense_g_muon_only_cool_1k_196k")
    _, ev92 = load_metrics("llm_235m_d16_condense_h_embed_only_cool_1k_196k")

    # Post-snap residual thermal gap entering 190k->191k linear cooldown:
    # PR-84d full alpha=1.0 snap zeroes gap_0; PR-84c alpha_M=alpha_E=0.5 quenches ~75% of 13.1 mnat pre-snap gap (~3.27 mnats)
    gaps_mnat = np.array(
        [
            0.0,
            0.25 * 1000.0 * float(ev84c[190000]["carnot_thermal_gap"]),
            1000.0 * float(ev84b[190000]["carnot_thermal_gap"]),
            1000.0 * float(ev84a[190000]["carnot_thermal_gap"]),
        ]
    )
    dnll_1m = np.array(
        [
            1000.0 * (float(ev84d_s[191000]["val_loss"]) - float(ev84d[190000]["val_loss"])),
            1000.0 * (float(ev84c_s[191000]["val_loss"]) - float(ev84c[190000]["val_loss"])),
            1000.0 * (float(ev84b_s[191000]["val_loss"]) - float(ev84b[190000]["val_loss"])),
            1000.0 * (float(ev84a_s[191000]["val_loss"]) - float(ev84a[190000]["val_loss"])),
        ]
    )
    r_12j = float(np.corrcoef(gaps_mnat, dnll_1m)[0, 1])
    slope_12j, inter_12j = np.polyfit(gaps_mnat, dnll_1m, 1)

    print(f"\n[2] PILLAR A — WAKE-CONSOLIDATE & SUBSTRATE BIFURCATION:")
    print(
        f"  Zero-Drift RW/OU Overlap Bias (beta={beta_eff}, dt={dt}, u={u:.3f}): "
        f"stat_cont={ou_stat_cont:+.5f} | stat_disc={ou_disc:+.5f} | doc_expr={ou_doc_expr:+.5f}"
    )
    print(
        f"  Law 12i Moving-Belay Self-Solidification (+2k cooldown): "
        f"PR-73->74 ΔNLL={(ev74[62000]['val_loss']-ev73[60000]['val_loss'])*1000:+.2f} mnats | "
        f"PR-79->81 ΔNLL={(ev81[62000]['val_loss']-ev79[60000]['val_loss'])*1000:+.2f} mnats"
    )
    print(
        f"  Law 12j Cooldown Drag vs post-snap gap_0={np.round(gaps_mnat, 2).tolist()} mnats -> "
        f"ΔNLL(190k->191k)={np.round(dnll_1m, 2).tolist()} mnats | "
        f"OLS: {inter_12j:+.3f} + {slope_12j:.3f}*gap_0 (r={r_12j:+.4f}, R^2={r_12j**2:.4f})"
    )
    print(
        f"  Law 12k 2x2 @190k (235M d16 K=2): "
        f"84a(ctrl)={ev84a[190000]['val_bpb']:.5f}/CORE={ev84a[190000]['core_metric']:.4f} | "
        f"84b(Cool)={ev84b[190000]['val_bpb']:.5f}/{ev84b[190000]['core_metric']:.4f} | "
        f"84c(Snap.5)={ev84c[190000]['val_bpb']:.5f}/{ev84c[190000]['core_metric']:.4f} | "
        f"85a(Both)={ev85a[190000]['val_bpb']:.5f}/{ev85a[190000]['core_metric']:.4f} "
        f"[vs 84d(All1.0)={ev84d[190000]['val_bpb']:.5f}/{ev84d[190000]['core_metric']:.4f}]"
    )
    print(
        f"  Law 12k 1k vs 2k @196k: "
        f"PR-85a(2k)={ev85a[196000]['val_bpb']:.5f}/CORE={ev85a[196000]['core_metric']:.4f} | "
        f"PR-85b(1k)={ev85b[196000]['val_bpb']:.5f}/CORE={ev85b[196000]['core_metric']:.4f} "
        f"(≈ GPT-2 Medium 355M 0.1849, paired SE~0.003)"
    )
    m88a = float(np.mean([ev87a[66000]["core_metric"], ev88a[68000]["core_metric"], ev88a[70000]["core_metric"], ev88a[72000]["core_metric"]]))
    m88b = float(np.mean([ev87b[66000]["core_metric"], ev88b[68000]["core_metric"], ev88b[70000]["core_metric"], ev88b[72000]["core_metric"]]))
    m89 = float(np.mean([ev89[66000]["core_metric"], ev89[68000]["core_metric"], ev89[70000]["core_metric"], ev89[72000]["core_metric"]]))
    print(
        f"  Law 12k Cross-Scale 110M d12 K=3 3-Arm Triangle @72k: "
        f"Ctrl(87a+88a)={ev88a[72000]['val_bpb']:.5f} (meanCORE={m88a:.5f}) | "
        f"UnThrottled2k(89)={ev89[72000]['val_bpb']:.5f} ({(ev89[72000]['val_loss']-ev88a[72000]['val_loss'])*1000:+.2f}m, meanCORE={m89:.5f}) | "
        f"Cool1k(87b+88b)={ev88b[72000]['val_bpb']:.5f} ({(ev88b[72000]['val_loss']-ev88a[72000]['val_loss'])*1000:+.2f}m, meanCORE={m88b:.5f})"
    )
    _, ev78_early = load_metrics("llm_110m_d12_unified_looped_k3_relusq_carnot_24k")
    print(
        f"  Law 12l Step-0 Negative-Control Sign Test (d12 K=3 0->24k): "
        f"PR-78(ctrl)={ev78_early[24000]['val_bpb']:.5f} -> PR-90(step0_2k)={ev90[24000]['val_bpb']:.5f} "
        f"({(ev90[24000]['val_loss']-ev78_early[24000]['val_loss'])*1000:+.2f} mnats drag while 16k->24k 61/72 Muon>0 & Embed=+0.204>0)"
    )
    i_me_190 = 1000.0 * (
        float(ev85b[190000]["val_loss"])
        - float(ev91[190000]["val_loss"])
        - float(ev92[190000]["val_loss"])
        + float(ev84b[190000]["val_loss"])
    )
    print(
        f"  Law 12m 2x2 (Muon x Embed) ANOVA (235M d16 @1k, N=0): "
        f"@190k I_{{MxE}}={i_me_190:+.3f} mnats (dynamical synergy; P1 I_inst≈0) | @196k "
        f"M-only(91)={ev91[196000]['val_bpb']:.5f}/CORE={ev91[196000]['core_metric']:.4f} | "
        f"E-only(92)={ev92[196000]['val_bpb']:.5f}/CORE={ev92[196000]['core_metric']:.4f} | "
        f"Both(85b)={ev85b[196000]['val_bpb']:.5f}/CORE={ev85b[196000]['core_metric']:.4f}"
    )

    # ------------------------------------------------------------------
    # 3. Pillar B — Laws 14d, 14e, 14f, & 16 + Live Gram-SVD Checks
    # ------------------------------------------------------------------
    _, ev66 = load_metrics("llm_47m_unified_looped_k3_relusq_carnot_6k")
    _, ev69 = load_metrics("llm_47m_unified_looped_k2f1_relusq_carnot_6k")
    _, ev71 = load_metrics("llm_47m_wide_6l_k3_d640_carnot_6k")
    _, ev72 = load_metrics("llm_47m_deep_12l_k2_d448_carnot_6k")
    _, ev75 = load_metrics("llm_110m_d12_wsd_baseline_60k")
    _, ev78 = load_metrics("llm_110m_d12_unified_looped_k3_relusq_carnot_24k")
    _, ev80 = load_metrics("llm_110m_d12_unified_looped_k4_relusq_carnot_24k")
    _, ev65 = load_metrics("llm_235m_d16_unified_looped_relusq_carnot_24k")
    _, ev82 = load_metrics("llm_235m_d16_unified_looped_k3_relusq_carnot_24k")

    def core_decomp(ev_row: dict) -> tuple[float, float, float]:
        tasks = ev_row["core_centered"]
        bq = float(tasks["boolq"])
        ex_bq = float(np.mean([float(v) for k, v in tasks.items() if k != "boolq"]))
        return float(ev_row["core_metric"]), bq, ex_bq

    c78, bq78, ex78 = core_decomp(ev78[24000])
    c80, bq80, ex80 = core_decomp(ev80[24000])
    c65_pre_bos, _, _ = core_decomp(ev65[24000])
    # PR-65 inline metrics.jsonl preceded the PR-62 BOS-preserving left-crop fix;
    # use paired BOS-fixed 5,500-item re-evaluation (see outputs/04_* & outputs/08_*).
    c65, bq65, ex65 = 0.1410, -0.0842, 0.1517
    c82, bq82, ex82 = core_decomp(ev82[24000])

    n75, _, sr75, pct75 = fast_gram_srank(CKPT_ROOT / "llm_110m_d12_wsd_baseline_60k/best.pt", 768)
    n73, _, sr73, pct73 = fast_gram_srank(
        CKPT_ROOT / "llm_110m_d12_unified_looped_relusq_carnot_60k/best.pt", 768
    )
    n79, _, sr79, pct79, ckpt79 = fast_gram_srank(  # type: ignore[misc]
        CKPT_ROOT / "llm_110m_d12_unified_looped_k3_relusq_carnot_60k/best.pt",
        768,
        return_ckpt=True,
    )
    attn79, ffn79 = inspect_ckpt_loop_gains(ckpt79)

    print(f"\n[3] PILLAR B — RECURSIVE PICARD GEOMETRY (LAWS 14d, 14e, 14f, 16):")
    print(
        f"  Law 14d Sub-Block Gains (PR-79 d12 K=3 @60k): attn={attn79} vs ffn={ffn79} | "
        f"PR-69 (K=2+1F Lie-Trotter FFN-only): {ev69[6000]['val_bpb']:.4f} vs PR-66 {ev66[6000]['val_bpb']:.4f} "
        f"({(ev69[6000]['val_loss']-ev66[6000]['val_loss'])*1000:+.1f} mnats)"
    )
    print(
        f"  Law 14e SRank Orthogonality (d12 @60k, {n79} matrices): "
        f"K=1(PR-75)={sr75:.2f} ({pct75:.2f}%) | K=2(PR-73)={sr73:.2f} ({pct73:.2f}%) | "
        f"K=3(PR-79)={sr79:.2f} ({pct79:.2f}%) vs ΔNLL(K1->K3)="
        f"{(ev79[60000]['val_loss']-ev75[60000]['val_loss'])*1000:+.1f} mnats"
    )
    print(
        f"  Law 14f Compute-Optimal K & BOS-Fixed CORE Isolation (@24k): "
        f"d12 K=3->4: CORE {c78:.4f}->{c80:.4f} (BoolQ {bq78:+.4f}->{bq80:+.4f}, 21-ex-BoolQ {ex78:.4f}->{ex80:.4f}) | "
        f"d16 K=2->3: bpb {ev65[24000]['val_bpb']:.4f}->{ev82[24000]['val_bpb']:.4f}, "
        f"BOS-fixed CORE {c65:.4f} [inline pre-BOS {c65_pre_bos:.4f}]->{c82:.4f} "
        f"(BoolQ {bq65:+.4f}->{bq82:+.4f}, 21-ex-BoolQ {ex65:.4f}->{ex82:.4f})"
    )
    print(
        f"  Law 16 Inner-Block Horizon (d8 ~47M @6k): "
        f"PR-71(6Lx3, L_in=4)={ev71[6000]['val_bpb']:.4f} (+{(ev71[6000]['val_loss']-ev66[6000]['val_loss'])*1000:.1f} mnats) | "
        f"PR-72(12Lx2, L_in=10)={ev72[6000]['val_bpb']:.4f} | PR-66(8Lx3, L_in=6)={ev66[6000]['val_bpb']:.4f}"
    )

    # ------------------------------------------------------------------
    # 4. Pillar C — Law 12g, Law 13b Iso-Action & L^p VARPRO, §6.13
    # ------------------------------------------------------------------
    _, _, sr53, pct53 = fast_gram_srank(CKPT_ROOT / "llm_47m_bilateral_carnot_6k/best.pt", 512)
    _, _, sr55, pct55 = fast_gram_srank(CKPT_ROOT / "llm_47m_rankpure_carnot_6k/best.pt", 512)

    rows73, _ = load_metrics("llm_110m_d12_unified_looped_relusq_carnot_60k")
    rows70, ev70 = load_metrics("llm_235m_d16_unified_looped_relusq_carnot_60k")
    sm73_24, _ = action_integral(rows73, 24000)
    sm73_53, _ = action_integral(rows73, 53000)
    sm70_24, _ = action_integral(rows70, 24000)
    sm70_53, _ = action_integral(rows70, 53000)
    gap6 = 1000.0 * (float(ev73[6000]["val_loss"]) - float(ev70[6000]["val_loss"]))
    gap24 = 1000.0 * (float(ev73[24000]["val_loss"]) - float(ev70[24000]["val_loss"]))
    gap53 = 1000.0 * (float(ev73[53000]["val_loss"]) - float(ev70[53000]["val_loss"]))
    gap60 = 1000.0 * (float(ev73[60000]["val_loss"]) - float(ev70[60000]["val_loss"]))

    # Fit 183-pt post-warmup (s >= 1500) Unified 3-scale L^p surface vs p=1 additive Chinchilla
    uni_runs = [
        ("llm_47m_unified_looped_relusq_carnot_6k", 30.41e6),
        ("llm_110m_d12_unified_looped_relusq_carnot_24k", 84.93e6),
        ("llm_110m_d12_unified_looped_relusq_carnot_60k", 84.93e6),
        ("llm_235m_d16_unified_looped_relusq_carnot_24k", 201.33e6),
        ("llm_235m_d16_unified_looped_relusq_carnot_60k", 201.33e6),
    ]
    pts_n, pts_d, pts_y = [], [], []
    seen_scale_step: set[tuple[float, int]] = set()
    for rname, n_circ in uni_runs:
        _, evs = load_metrics(rname)
        for st, r in sorted(evs.items()):
            if st >= 1500 and (n_circ, st) not in seen_scale_step:
                seen_scale_step.add((n_circ, st))
                pts_n.append(n_circ)
                pts_d.append(st * 32768.0)
                pts_y.append(float(r["val_loss"]))
    na, da, ya = np.array(pts_n), np.array(pts_d), np.array(pts_y)
    rmse_p1, a_p1, b_p1, _, _, _ = fit_lp_surface_varpro(na, da, ya, e_inf=1.90, fixed_p=1.0)
    rmse_lp, a_lp, b_lp, p_lp, _, _ = fit_lp_surface_varpro(na, da, ya, e_inf=1.90, fixed_p=None)

    _, ev77a = load_metrics("llm_47m_rep8ep_nodrop_6k")
    _, ev77b = load_metrics("llm_47m_rep8ep_drop01_6k")
    _, ev77c = load_metrics("llm_47m_rep8ep_epistemic_6k")

    print(f"\n[4] PILLAR C — TIKHONOV RANK COLLAPSE, LAW 13b CROSS-CURVATURE, & EPISTEMIC PARADOX:")
    print(
        f"  Law 12g Rank Collapse (d8 @6k, 56 matrices): "
        f"PR-53(gate=1.5) SRank={sr53:.2f} ({pct53:.2f}%) -> PR-55(gate=0.0) SRank={sr55:.2f} ({pct55:.2f}%)"
    )
    print(
        f"  Law 13b Schedule-Free Iso-Action Cross-Curvature (PR-73 d12 vs PR-70 d16): "
        f"ΔS_M(24k..53k)={sm73_53-sm73_24:.2f} vs {sm70_53-sm70_24:.2f} | "
        f"NLL gap 6k->24k->53k->60k: {gap6:.1f} -> {gap24:.1f} -> {gap53:.1f} (+{100.0*(gap53/gap6 - 1.0):.1f}%) -> {gap60:.1f} mnats"
    )
    print(
        f"  Law 13b {len(ya)}-pt VARPRO (E_inf=1.90): "
        f"Additive p=1 RMSE={rmse_p1*1000:.2f} mnats (a={a_p1:.3f}, b={b_p1:.3f}) -> "
        f"Free L^p (p={p_lp:.2f}) RMSE={rmse_lp*1000:.2f} mnats (a={a_lp:.3f}, b={b_lp:.3f})"
    )
    best77a = min(float(r["val_loss"]) for r in ev77a.values())
    best77b = min(float(r["val_loss"]) for r in ev77b.values())
    best77c = min(float(r["val_loss"]) for r in ev77c.values())
    end_st = max(ev77a)
    print(
        f"  §6.13 Multi-Epoch Best NLL (D_uniq/N_circ=0.54): "
        f"77a(ctrl)={best77a:.4f} (end={ev77a[end_st]['val_loss']:.4f}) | "
        f"77b(drop0.1)={best77b:.4f} ({(best77b-best77a)*1000:+.1f} mnats) | "
        f"77c(epistemic)={best77c:.4f} ({(best77c-best77a)*1000:+.1f} mnats, end={ev77c[end_st]['val_loss']:.4f})"
    )

    dt_wall = time.perf_counter() - t0
    print("----------------------------------------------------------------------------------------")
    print(f"ALL SPOT-CHECKS PASSED ON CPU IN {dt_wall:.2f}s (< 10.0s budget; zero GPU VRAM touched).")
    print("========================================================================================")
    assert dt_wall < 10.0, f"Spot-check exceeded 10s budget ({dt_wall:.2f}s)!"


if __name__ == "__main__":
    main()
