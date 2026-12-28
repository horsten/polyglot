# Review 05 — Independent External Review Notes

**Package:** `reviews/05_Law13_Vitrification_and_MultiScale_Saturation` (Law 13 / 13b / 13c, 3-Scale Chinchilla–Carnot `VARPRO` surface, `SwiGLU → ReLU²`, Wave-2 `PR-17..PR-42`)
**Reviewer:** Independent cross-model Scientific Reviewer (Claude Opus 5.5), Antigravity conversation `2e27a44e-579d-4918-8e33-68f6a7ebeada`
**Date:** 2026-12-28 · **Repo HEAD at review:** `b58827e` (package written against `45cbdcd`)
**Execution:** All commands strictly CPU (`CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1`), zero GPU/`tmux` contact, zero state-changing `git`, sole repo write = this file. No GPU probes were requested; two optional GPU items are listed in §9 as Orchestrator follow-ups.

Reviewer CPU scripts and raw outputs (copy into `outputs/reviewer_repro/` if you want them in git):
- `<scratch>/r05_varpro_reanalysis.{py,txt}`: block bootstrap, matched-horizon fits, fixed-`L_inf` profiles, per-trajectory horizon drift, PR-19 tail, ReLU² iso-wall-clock
- `<scratch>/r05_shared_linf.{py,txt}`: shared-`L_inf` joint fit of the two regimes, model-free matched-step gap ratios
- `<scratch>/tb_pr11_pr15.json`, `tb_analyze.{py,txt}`: 56-probe CPU re-decode of PR-11@150k, PR-15@149k, PR-11@249k and solidified@270k, with per-probe discordance and a regex audit

where `<scratch>` = `/home/th/.gemini/antigravity/brain/2e27a44e-579d-4918-8e33-68f6a7ebeada/scratch`.

---

## 0. Executive Summary

The engineering and bookkeeping in this package are strong. The audit script reproduces bit-for-bit, so do the action integrals and `VARPRO` fits, the pre-registration timestamps are clean, and the Wave-2 headline gains are real and large: Unified vs. Baseline at `n = 3` gives `t₂ = −46.3`; PR-34, PR-39 and PR-42 beat their baselines with paired-bootstrap significance. The weak part is the **inferential layer** stacked on top: the "Laws", the "walls" and the exponents.

1. **Law 13 is a real within-lineage correlation, but not a Tier-1 physical law.** Its founding evidence is in-sample: the probes were screened on the same checkpoints that Law 13 was derived from, 2.5 min apart (`b8be73a` → `609364e`). The quantity is confounded with radius, LR schedule and label smoothing. The "no single inversion" claim is false once `carnot_v3_solidified` is included, and ρ falls to `+0.52` once the package's own looped runs are added. The stated mechanism, a nucleation barrier against Moving-Belay pullback, is **quantitatively refuted**: the tether relaxes only `~5%` between sparse impulses.
2. **PR-15 does not support the claims made for it.**
   - It was not a single-mechanism test: `k` also changes Phase 1, adding `+28.9` Epoch-1 Muon action.
   - Its Tiebreaker lift is not significant (Reasoning McNemar `7/3`, `p = 0.344`; overall graded `12/6`, `p = 0.238`; reproduced on CPU).
   - Its `−7.8`-mnat `VAL` lead is `~1.7σ` for a single-seed pair.
   - Its own `[OUTCOME]` breaks the strict-binary rule of `AGENTS.md` §6.2.2: scored strictly it is **2/6 CONFIRMED**.
3. **Law 13b (AdamW "vitrification" caused PR-15's `−0.29` BLEU dip) is not supported at 60M.** The dip is within seed noise (`z ≈ −1.3`). The package's own later runs contradict the proposed `S_AdamW` mechanism at `d ≥ 512`: PR-25/34/35/39 reach `Subword/Rare = 37–45%` with `S_AdamW = 25–29`, and PR-48 *raised* `S_AdamW` and *lowered* Rare. Only weak, borderline support remains at 25.8M (`p_sign = 0.057`).
4. **The 3-scale surface reproduces, but its precision and its "wall" language are overstated.**
   - Residual lag-1 autocorrelation is `0.75–0.94`, so a moving-block bootstrap inflates the SEs `2.1–2.8×` (`α ± 0.028`, not `± 0.011`).
   - Fitting all scales over the matched `15k..80k` horizon moves `L_sat(60.3M)` by **`−24 mnats`** (`1.2901 → 1.2664`).
   - PR-19 reached `1.2908` and was still falling at `−2.0 mnats/10k`. The "hard container wall" and the "IMPOSSIBLE" row are refuted.
   - The same horizon-dependent drift of `L_sat` appears in the *non-vitrified* PR-25 trajectory, so it is **not** a Law-13 signature.
5. **"+36.1% α steepening" is mis-framed.**
   - With a shared `L_inf`, which physics requires (same corpus, same tokenizer), the exponents are equal: `α_base = 0.387`, `α_unif = 0.382`.
   - The model-free fact is that **the Unified gain shrinks with scale** (`−70 / −57 / −44` mnats at 80k for 26M / 60M / 119M).
   - Taken literally, the package's two free fits **cross at `N_circ ≈ 0.29–0.30B`**: Unified would become *worse* than Baseline above that size. Do not market this result as better scaling.
6. **The ReLU² claim "−0.0004 nats at T*" mixes calibrated and uncalibrated values.** Compared like for like, the gap is `≈ +5.5 mnats`, which PR-18 later confirmed at exact parity. At iso-wall-clock, 60M `SwiGLU` beats 49M `ReLU²` by `25 mnats` at 60k.

---

## 1. Reproduction & Governance Checks

| Check | Result |
| :--- | :--- |
| `01_audit_*.py` re-run on CPU (8.2 s wall) | **Bit-identical** to `outputs/01_*.txt`; only the two timing lines differ. |
| Pre-reg SHAs precede launch & completion (`PR-11..PR-16`) | **PASS** (outputs/01 §1). |
| Probe freeze `b8be73a` (2026-12-24 01:04:30) precedes PR-15 pre-reg `7b44307` (03:46:12) | **CONFIRMED**. `configs/tiebreaker_probes.yaml` has a single commit and has never been modified. |
| Law 13 derivation `609364e` (01:06:57) vs. suite freeze `b8be73a` (01:04:30) | Law 13 was derived **2.5 min after** the suite, from the **same** checkpoints used to screen the probes, so its founding correlation is in-sample. PR-15 is the first genuine out-of-sample test. |
| `_carnot_multipliers` C⁰ at `c = 1` | **CONFIRMED**: both branches return `(min(1,k), 1)`. The map is C⁰ but not C¹: the slopes change from `(k, 0)` to `(k·p_m, p_a)`, which is harmless at `±15%/eval` multiplicative steps. Now at `trainer.py#L767-L776` (anchors have drifted with HEAD; hooks are now `#L1159-L1231`). |
| Trapezoidal `S_Muon`, `S_AdamW` from 50-step `train` rows | **CONFIRMED** (script `#L412-L451`). `S_θ` for runs without `muon_frob` logging (neocortex, tempered, hybrid, s2, s5) uses a constant fallback radius, so it is approximate only. |
| PR-15 `[OUTCOME]` strict-binary compliance (§6.2.2) | **VIOLATION.** "PARTIAL" is used for two missed numeric thresholds. See §2.3. |
| "Law" naming gate (§6.2.4: null model and `N_runs ≥ 5×DOF`) | **Not met** for Law 13b, 13c, 13d and 14b (one or two run pairs each). |

**Internal inconsistencies to fix:**
- `outputs/05` header says `PR-15 … S_M=333`; every other source says `247.7–248.5`.
- Neocortex `Θ`: `~2.34` (outputs/01) vs. `~2.9 rad` (outputs/06). These are also two different definitions: `∫η/‖W‖dt` in outputs/01 vs. `S_M/‖W‖_final` in outputs/06–12.
- `ARCHITECTURE.md` §7.3 says `L_sat(60M) = 1.2901 ± 0.0020` and "94.1% harvested"; outputs/01 says `± 0.0010` and "93.0%".
- `ARCHITECTURE.md` §7.4 says "+0.000 nats at T*"; FINDINGS says "−0.0004" and RESEARCH_LOG says "−0.0005".
- The PR-19 corridor is labelled both "13:1" and "8.6:1".
- The 96-matrix count typo (`84`) is already acknowledged.

---

## 2. Law 13 / 13b (Tier-1 P1): Challenges 4 & 6A

### 2.1 Spearman monotonicity: real within lineage, overstated as a law

I recomputed the rank correlations with exact one-sided permutation p-values:

| Checkpoint set (60.31M, cooled ≥150k) | n | ρ | perm. p |
| :--- | :-: | :-: | :-: |
| Package's 7 | 7 | +0.982 | 0.0008 |
| + `carnot_v3_solidified@270k` (S=190.3, Reas 36.5%), omitted by the script's run filter | 8 | +0.916 | 0.0018 |
| + solidified + PR-19@246k (S=275.2, Reas 40.5%) | 9 | +0.924 | 0.0004 |
| Capped (`W ≤ 300`) Carnot runs only | 6 | +0.754 | 0.047 |
| + PR-25@250k (S=173.9, 47.3%) and PR-34@269k (S=177.9, 55.4%): same `N_circ`, looped, no dropout | 11 | **+0.521** | — |

What this shows:
- **"Without a single inversion" is false.** The solidified checkpoint has more `S_Muon` than PR-11@249k but lower Reasoning. The script's filter list ([`01_audit…py#L551-L558`](scripts/01_audit_law13_vitrification_and_3scale_cpu.py#L551-L558)) silently excludes it.
- **Pseudo-replication.** PR-11@150k and PR-11@249k are the same run.
- **Confounding.** The three high-`S` anchors (hybrid, tempered, neocortex) also differ in radius (uncapped, `‖W‖ = 497–632`), schedule (WSD / D2Z), label smoothing (`0.1 / 0.1 / 0.0385` vs. `0`), and EMA/pull settings. Across 60.31M runs, `S_Muon` is collinear with "uncapped high-LR regime".
- **Circularity.** Four of the seven points (neocortex, tempered, solidified, gold_v3@148k ≈ @150k) were in the 6-checkpoint *screening set* that selected the 56 probes.
- **Θ is not monotone either among the top three.** Tempered `Θ ≈ 2.83` > neocortex `≈ 2.34`, yet Reasoning is 54.1% vs. 74.3%. That argues against the package's own Challenge-4 resolution that `Θ` is "the true invariant".
- **The package itself shows the larger exception.** PR-34 (`S = 178`) beats tempered (`S = 1,404`) on Reasoning, so architecture and regularization dominate `S_Muon`.

**Verdict: OVERSTATED.** Restate Law 13 as: *"Within a fixed architecture/regularizer/radius lineage, post-Epoch-1 Muon action correlates positively with 56-probe Reasoning (ρ ≈ 0.75–0.92, n = 6–9, partly in-sample)."* Classify it **Tier-2 empirical regularity**, not Tier-1, until a dose-response test exists (see §9).

### 2.2 Mechanism: the "nucleation barrier against Moving-Belay pullback" is quantitatively refuted

In [`_apply_post_step_substrate_hooks`](../../src/polyglot/training/trainer.py#L1201-L1214) the per-step tether is `lerp(live, shadow, η_M·κ)`. In PR-11's Phase 2, `η_M = 2.11e-4` and `κ = 0.06`, so `γ_tether = 1.27e-5`/step and the relaxation time is `1/γ ≈ 79,000 steps`. Between sparse impulses (`Δt = 1,000–4,000` steps), the fractional pullback is only `γ·Δt ≈ 1.3–5%`. Review 02 found the same smallness (`γτ_ema = 0.014`). Isolated sparse updates are therefore **not** "damped by exponential relaxation toward the shadow crystal". Persistence is governed by interference from dense gradients and by homeostatic shrinkage (`∝ η_M·homeo_wd`), and both scale with `η` just as the signal does.

The "glass transition / `T_g` / supercooled" vocabulary is unmeasured metaphor. No aging, no two-time correlation, and no barrier height has been observed. If the physics framing is kept, measure it: compute the two-time weight autocorrelation `C(t_w, t_w+τ)` across archived `step_*.pt` files (a CPU job), as Baity-Jesi et al. (2018) did, and show `t_w`-dependent relaxation.

**Verdict: mechanism REFUTED as written. Recommended replacement:** *"Under a sphere cap with closed-loop LR decay, late-phase Muon step size sets the total angular travel available for low-frequency gradient directions. Low-frequency (rare-pattern) directions accumulate displacement ∝ η × exposures, so throttling Muon 4.55× in Phase 2 cuts their late-phase travel proportionally."* Cite `li2019towards` (large-LR vs. small-LR pattern learning; missing from the bib) and `wen2024understanding` (river-valley).

### 2.3 PR-15: confounded, under-powered, and mis-scored

**Not single-mechanism.** `carnot_muon_knee_mult` is `k` in **both** phases ([`trainer.py#L771-L776`](../../src/polyglot/training/trainer.py#L771-L776): Phase 1 returns `k·c`, and `c_max = 1/k` changes from `4.55` to `2.0`). Epoch-1 action rose from `145.9` to `174.8` (`+28.9`), which is 39% of the total `+78.7` `S_Muon` difference at 150k. The pre-reg's "Single Isolated Mechanism Changed … Phase-2 (`c < 1.0`)" is therefore inaccurate. Four knobs changed, and the early (Epoch-1) and late (post-Epoch-1) contributions cannot be separated.

**Significance, reproduced on CPU** (`scripts/tiebreak.py --device cpu`, byte-identical scores: PR-11@150k `28.6/32.4/21.1`, PR-15 `36.6/43.2/23.7`):

| Contrast | Δ | 95% CI | Binary McNemar | Graded sign | Bootstrap p |
| :--- | :-: | :-: | :-: | :-: | :-: |
| PR-15 vs. PR-11@150k, all 56 | +8.0 pp | [−3.6, +19.6] | 7/4, p = 0.549 | 12/6, p = 0.238 | 0.194 |
| PR-15 vs. PR-11@150k, Reasoning 37 | +10.8 pp | [−4.1, +27.0] | 7/3, p = 0.344 | 8/4, p = 0.388 | 0.196 |
| PR-11@249k vs. PR-11@150k (same run) | +9.8 pp | [0.0, +20.5] | 7/2, p = 0.180 | 9/2, p = 0.065 | 0.059 |

The same run, 100k steps later, moves the score as much as the intervention does. The monograph (§6.7 item 4, L796) already concedes that the lift "requires multi-seed or larger-probe confirmation". The FINDINGS dossier and RESEARCH_LOG headline ("DECISIVELY CONFIRMED") are out of step with the monograph and must be aligned with it.

**Bulk NLL.** `−7.8 mnats` against an `n = 3` `VAL` seed SD of `0.0032` gives `z ≈ −1.7` for two single runs; it is also only `~1.6×` the `±0.005` cross-GPU floor from Review 02. Suggestive, not established.

**Strict-binary rescoring of the PR-15 pre-reg** (`7b44307`, [`RESEARCH_LOG.md#L268-L272`](../../docs/RESEARCH_LOG.md#L268-L272)):

| # | Prediction | Observed | Strict verdict |
| :-: | :--- | :--- | :-: |
| 1 | `S_Muon ∈ [280, 460]` | 248.5 | **FALSIFIED** (logged as "PARTIAL") |
| 2a | Tiebreaker `≥ 38.0%` | 36.6% | **FALSIFIED** (logged as "PARTIAL") |
| 2b | `≥ +10.0 pp` vs. 27.7% | +8.9 pp | **FALSIFIED** |
| 3a | 60k `VAL ≤ 1.398` | 1.3934 | CONFIRMED |
| 3b | 150k `VAL ≤ 1.326–1.340` | 1.3265 | CONFIRMED |
| 3c | `TEST B4 ≥ 37.55` | 37.25 | **FALSIFIED** |
| — | Kill rule (`< +6 pp`, or `VAL > 1.348`) | +8.9 pp, 1.3265 | Not triggered |

Total: **2/6 CONFIRMED, 4/6 FALSIFIED.** Law 13 survives its kill rule, but that rule (`+6 pp`) sits inside the noise of a single-pair comparison (seed SD of overall Tiebreaker `3.7–5.4 pp`, so SD of a difference `5.2–7.6 pp`). Surviving it is weak evidence.

### 2.4 PR-15's Stable-Rank gain

`+2.88` mean SR (`FFNin +6.7`, `FFNdn +7.3`) reproduces. Because `SR = ‖W‖²_F/σ²_max` and `‖W‖` is capped identically, this is a **reduction in the top singular value** (Review 02's Gavish–Donoho identity, `SR·σ²_max·108/‖W‖² ∈ [0.93, 1.07]`), not new "modes". **CONFIRMED as a tensor fact; reword** "un-vitrification rank gain" as "lower spectral-norm concentration at fixed Frobenius radius".

### 2.5 Law 13b: refuted as a 60M mechanism, weakly supported at 25.8M

**(a) The founding effect is noise-level.** `−0.29` mean `TEST` BLEU, against an `n = 3` seed SD of mean BLEU of `0.16` (baseline) or `0.11` (unified), gives `z = −1.3 / −1.9` for a single-run pair. Paired-bootstrap CI half-widths elsewhere in this package (`~0.45–0.85` per direction) imply `p ≈ 0.15–0.25` for a `−0.29` mean. No paired bootstrap was run for this contrast.

**(b) The proposed cause is contradicted by the package's own data at `d ≥ 512`:**

| Run (`d ≥ 512`) | `S_AdamW` | `Subword/Rare` (19 probes) |
| :--- | :-: | :-: |
| PR-25@250k / PR-34@269k | 28.8 / 29.0 | **44.7% / 44.7%** |
| PR-35 / PR-39 (119M) | 25.3 / 25.7 | 36.8% / 36.8% |
| PR-25@60k (3 seeds) | 23.9–24.1 | 36.8 / 23.7 / 23.7% |
| **PR-48** (`p_a = 0.20`, `S_AdamW ↑ +74%`) | 41.7 | **18.4% (↓)** |
| PR-11@249k (`S_A` 88.8) | 88.8 | 36.8% |

`S_AdamW ≳ 50`, proposed in Challenge 4 as a necessary condition, is violated by every Wave-2 60M and 119M champion. The −0.29 BLEU dip disappears in PR-19, which changed `p_a`, `p_m`, `k` and `c_min` simultaneously, so its resolution cannot be attributed to AdamW either.

**(c) At 25.8M**, PR-45 vs. PR-41 (graded `10/4`, `p = 0.18`) and PR-47 vs. PR-42 (`11/3`, `p = 0.057`) point the same way, and the BLEU/chrF evidence is mixed. Two non-significant results in the same direction are suggestive. The same-checkpoint PR-42 score changes by 1 Rare probe between cuda:0 and cuda:1 (`0.0% vs. 5.3%`), which illustrates the hardware noise floor on 19-probe sub-scores.

**Verdict:**
- Law 13b as "AdamW lexical vitrification caused PR-15's BLEU dip": **REFUTED / not supported**.
- As "at small `d` (embeddings ≥ 20% of params), keeping late AdamW LR higher may help rare subwords": **hypothesis, unreplicated**.
- **Rename** to Observation 13b. Fold "Law 13d" (scale-dependent sign) into the same observation: Law 13d is the package's own forensic record that Law 13b does not generalize.

### 2.6 The 10.18:1 "Golden Corridor" (PR-17)

PR-17 was **FALSIFIED** by its own clamp (`c_min = 0.10` stalled `VAL` at `1.379`), and this is honestly recorded. The later "bilateral corridor `[6:1, 15:1]`" in `NOVELTY` rests on two bracketing runs that change 4 knobs each, plus PR-19, whose live ratio is described both as "13:1" and as "8.6:1". **No corridor has been mapped.** A corridor claim needs a ratio sweep at fixed `k` and `c_min` (§9).

### 2.7 Challenge 4: necessary conditions for any surviving Law-13 statement

If a Law-13-type statement is kept, state its domain explicitly. All conditions must hold:
1. Fixed architecture, depth, loop count, dropout and label smoothing.
2. Fixed `N_circ` and fixed radius policy (same `W_cap`).
3. Condensed terminal state (`|thermal_gap| ≤ 0.0015`).
4. The independent variable is **post-Epoch-1 angular travel** `∫_{t_ep1}^T η_M/‖W‖ dt` (identical to `S_Muon` within a fixed-radius lineage).
5. The outcome is evaluated on probes **not** screened on the compared checkpoints.

Even inside this domain the effect size is not yet established above Tiebreaker noise (§4).

---

## 3. 3-Scale `VARPRO` Surface (Tier 2): Challenges 1, 2, 3

### 3.1 Reproduction and what is solid

My independent grid + LM `VARPRO` reproduces both fits to 4 decimals:
- Baseline: `n = 368`, `L_inf = 0.8621`, `α = 0.3245`, `β = 0.9340`, `RMSE = 3.90 m`.
- Unified: my `n = 408` vs. the package's 403; `α = 0.4449` vs. `0.4415`, `L_sat` within 0.4 mnat.

**Rock-solid, model-free:**
- Matched-step offsets over 40k–80k (`Δ26−60 = +0.160 ± 0.0015`, `Δ119−60 = −0.0854 ± 0.0009`).
- Scale ordering.
- The in-span interpolation at 40.9M (PR-16 within `~6 mnats`).
- Observed-range step-to-target crossovers (`1.400` at `55k` vs. `29k` steps).

**Caveat.** 26M's `β_N = 0.778 ± 0.030` differs from 60M/119M (`0.86–0.87`) by about 2.3σ, so separability is mildly violated at the small end.

### 3.2 Precision is overstated: autocorrelation and horizon dependence

| Quantity | Package (i.i.d. Gauss–Newton) | Moving-block bootstrap (L = 15 evals) | Matched `15k..80k` all scales |
| :--- | :-: | :-: | :-: |
| α (baseline) | 0.3245 ± 0.0110 | ± **0.028** | **0.359** |
| β (baseline) | 0.9340 ± 0.0079 | ± **0.019** | **0.835** |
| `L_inf` | 0.862 ± 0.016 | ± **0.037** | 0.882 |
| `L_sat(60.3M)` | 1.2901 ± 0.0010 | ± **0.0021** | **1.2664** |
| `L_sat(25.8M)` | 1.4504 ± 0.0013 | ± 0.0037 | **1.4285** |
| `L_sat(118.7M)` | 1.1994 ± 0.0013 | ± 0.0028 | **1.1774** |

Lag-1 residual ACF per trajectory is `0.935 / 0.908 / 0.752` (baseline) and `0.781 / 0.875 / 0.943` (unified), i.e. effective n is `~10–30` per trajectory, not 66–236. Even block SEs exclude **structural** uncertainty, which is dominated by horizon mismatch: the 26M and 119M runs stop at 80k while 60M runs to 250k, so the pooled β is driven by the 60M tail (Challenge 2.2: **yes**, 236/368 points and the only long horizon).

### 3.3 `L_sat(60.3M) = 1.2901` is not a wall (Challenge 3)

Per-trajectory `L_sat` drifts with the fit horizon in **both** regimes:

| Fit window | PR-11 (Carnot v3) | PR-25 (v4.2, "un-vitrified") | PR-19 (v4.2, unlooped, dropout 0.1) |
| :--- | :-: | :-: | :-: |
| 15k..80k | 1.2719 (β 0.87) | 1.2229 (β 0.77) | 1.1949 (β 0.62) |
| 15k..120k | 1.2944 | 1.2427 | 1.2236 |
| 15k..250k | 1.2926 (β 0.96) | 1.2435 (β 0.87) | 1.2389 (β 0.74) |

1. The upward bend of the extrapolated asymptote with longer horizon appears just as strongly in PR-25 (`+20 mnats`, 80k→120k), which the package calls non-vitrified. It is a generic property of closed-loop Carnot trajectories and of power-law misspecification, **not** evidence that "Carnot v3 tail vitrification (Law 13)" created the 1.2901 floor (FINDINGS §3.2 item 2). **REFUTED.**
2. PR-19 has the same architecture, `W ≤ 300` and `dropout = 0.1` as PR-11. Its best is `1.2908 @ 246k`, still descending at `−2.0 mnats/10k`, with a self-extrapolated asymptote of `1.239`. "Touching `L_sat` within 0.0007" is a **crossing**, not convergence. The "IMPOSSIBLE (< `L_sat`)" row and "hard container wall" are **REFUTED**.
3. **Decomposition of the `−15.9`-mnat gap to neocortex (1.2742):**
   - (c) calibration: PR-11's `T* = 1.065` costs `6.8 mnats` (`1.3154 → 1.3086`), while neocortex's `T* = 0.970` costs `≲ 1 mnat`, so **about 6 mnats**.
   - (a) the Carnot-v3 allocation plus horizon window: PR-19 at the identical cap is already at 1.2908 and falling, so this accounts for **the remainder and more**.
   - (b) the radius: PR-29 shows a larger `W_cap` is a clock rescaling that *slows* fixed-step progress, with normalized spectra unchanged, so **≈ 0 as a capacity limit**.

   Neocortex's lower value reflects its far larger angular travel (and `ls`, EMA/pull differences), not a radius-limited capacity.

### 3.4 β ≈ 0.93 is not a Polyak–Ruppert rate (Challenge 2.1)

Polyak–Juditsky `O(1/t)` concerns the **uniform** average of iterates under decaying steps in a (locally) strongly convex basin. Here the EMA has a **fixed** window (`τ = 667`; `ema_action_sync_power` is unset in Gold v3), which cannot produce `t⁻¹` asymptotics. The observed decay is set by the closed-loop LR descent of the controller. Supporting evidence:
- β is horizon-dependent (`0.83` matched vs. `0.93` pooled).
- β is controller-dependent (PR-19 `0.74`, PR-25 `0.87`).

**REFUTED as a physical interpretation.** It is also not comparable with Chinchilla's `D⁻⁰·²⁸`, as the package correctly notes: `t` here is re-passes over a fixed 11.11M-pair corpus. A literal `t → ∞` limit would eventually enter multi-epoch over-fitting (`muennighoff2023scaling`), so "infinite-step ceiling" must read "**asymptote of the fitted transient within the observed window**".

Also remove "α = 0.3254 matches Hoffmann's 0.34 within 1.3 SE". Hoffmann's α is estimated jointly with a data term over hundreds of runs. Here the scale part is **exactly identified** (3 distinct N for 3 parameters `L_inf`, `A`, `α`, so zero residual dof across N): the power-law form is untestable, and the SE comes entirely from temporal residuals.

---

## 4. 56-Probe Tiebreaker (Challenge 5)

1. **Power.** Seed SD (n = 3) of 37-probe Reasoning is `4.1 pp` (unified) to `8.8 pp` (baseline). For two single runs, SD of the difference is `5.8–12.4 pp`, so the **95% minimum detectable difference is ≈ 11–24 pp.** Within-run drift is of the same size (PR-11 150k→249k: +9.8 pp). The 19-probe Rare sub-score moves `5.26 pp` per probe and changed by a full probe across GPUs on one checkpoint (PR-42). Treat any Rare difference under `~4` probes as noise.
2. **Screening bias: regression to the mean.** Probes were kept *because* they discriminated among 6 checkpoints that included `gold_v3@148k`. Probes PR-11@148k failed by chance were preferentially retained, so **any** new checkpoint (PR-15, PR-19, …) is expected to improve on PR-11 by regression alone. This bias favours exactly the comparisons that founded Law 13. Fix: freeze a **fresh held-out probe set**, screened only on checkpoints never used in a claim, or re-screen with leave-checkpoint-out.
3. **Regex false negatives (spot audit of PR-15 vs. PR-11@150k discordances).** Two of PR-15's four "losses" are valid translations graded as traps:
   - `tb_cult_06`: "Statsministeren **henvendte sig til** Folketinget" (= "addressed") is graded ⚠ like "*Premierministeren".
   - `tb_prag_03`: "down from the **docks**" for "nede fra havnen" is graded ⚠ "dropped 'nede fra havnen'".

   Separately, `tb_synt_03` gets 0.0 with no rule hit although the targeted `Jo … desto` → "The longer…, the less…" construction is correct (lexical slip "lust"). And `tb_homo_02` only accepts the literal string "light the lighthouse", so "lit the lighthouse" would fail. Regex grading carries **±1–2 probes of error per checkpoint**, comparable to the effects being claimed.
4. **Recommendation.** Report every Tiebreaker contrast with the paired CI and McNemar/sign p (the tool already computes them). Never call a single-pair Tiebreaker difference "decisive" unless `p < 0.05`. Add an LLM-judge or bilingual-human second grader on discordant probes only (cheap: ~10–20 probes per contrast).

---

## 5. `SwiGLU → ReLU²` (PR-16 / PR-18, Tier 2): Challenge 6B

- Degree-2 stability (`‖W‖/250.7 = 1.0137`), throughput `+16.8–18%`, and `VAL = 1.4288` inside the pre-registered `[1.415, 1.431]`: **CONFIRMED.**
- "**−0.0004 nats at T\***": **REFUTED as a comparison.** `1.4225` is PR-16's *calibrated* `VAL`; `1.4229` is the *uncalibrated* (`T = 1`) `SwiGLU` locus. The `n = 3` baseline calibration gain at 60k is `5.8 mnats` (`TEST 1.3747 → 1.3689`), so the like-for-like gap is `≈ +5.5 mnats`. PR-18 confirmed exactly that at iso-parameter / iso-FLOP: `TEST(cal) 1.3737` vs. `1.3682`, `+5.5 mnats`.
- "99.6% identical bits/param": replace with "**ReLU² trails SwiGLU by 5–9 mnats at matched parameters (60k), ≈ 0.4–0.6% of NLL**". That gap is `~7σ` of the baseline TEST seed SD, so it is real, if small.
- **Iso-wall-clock (new).** PR-16@60k `= 1.4288` vs. PR-11@51k (`60k/1.168`) `= 1.4039`. The 60M `SwiGLU` wins by **25 mnats** at equal 4090 time, so the 49M ReLU² is **not** Pareto-better at this horizon. PR-44's later Unified-regime result is cross-regime and does not change this baseline-regime verdict.

---

## 6. Wave-2 Resolution Audit (§7, outputs/05..12)

| Item | Verdict | Key reason |
| :--- | :-: | :--- |
| **Law 13c**: SVD truncation localizes "100%" of neocortex's +30.4 pp in modes 385..480 | **OVERSTATED** | Convergence-under-damage, not localization. At `k = 384`, neocortex loses `5.1%` energy vs. PR-11 `4.0%` and suffers 2× the NLL hit (`+0.104` vs. `+0.052`). Both fall toward a common floor. PR-11 *gains* +5.4 pp at `k = 448`, and PR-15 loses 8 pp Reasoning at `k = 480` for `+0.005` nats. That is the probe noise floor showing through. Causal localization needs **band-stop** (remove only 385..480) and **transplant** (graft neo's 385..480 into PR-11) experiments, both CPU-feasible. "Reconciling LASER with LLM-KICK" is unsupported. |
| **Law 8c**: dropout removal raises SRank +22.6% across `d ∈ {384, 512, 640}` | **CONFIRMED WITH REFINEMENT** | Robust at `n = 3` (`63.69 ± 0.28` vs. `51.96 ± 0.24`). Interpret as lower `σ_max` at fixed `‖W‖`. Replace "zero 6.54-epoch overfitting" with "**non-increasing generalization gap (val − mon ≈ 0.114–0.132 nats) through 6.5 epochs**". The "5-regime inverse `GD_spikes` law" is a 5-point descriptive trend, so do not name it a law. |
| **Law 12d**: projective spectral invariance & 1.40× time dilation | **CONFIRMED WITH REFINEMENT** | Already correctly Tier-3 for the formula: it is a consequence of RMSNorm scale invariance plus normalized Muon steps (`arora2019theoretical`, `li2020reconciling`, `kosson2024rotational`). The time-rescaled gap `−1.8 ± 2.6 mnats` (8 autocorrelated points) is *consistent with*, not proof of, Θ-clocking. Corollary the package missed: PR-29 lags PR-25 by 22% in Θ yet has spectra identical to `< 0.04 pp`, so these normalized spectral statistics are **insensitive to Θ late in training** and cannot carry the Tiebreaker gap (39–42% vs. 46%). |
| **Law 14 / 14b**: `K = 1, 2, 3` Picard contraction `ρ = 0.255`, `K* = 2` | **OVERSTATED** | `ρ` is a ratio of two single-seed differences (0 dof). NLL improves **monotonically** to `K = 3` (`TEST −7.8 mnats`). K=3 vs. K=2: BLEU da→en `p_ar = 0.0499`, en→da `p = 0.55`, Tiebreaker `p = 0.58`, so "peaks at `K* = 2`" is not established beyond throughput. The Pass-3 RMSNorm "damping keeps the map contractive" claim needs a measured Jacobian spectral radius. |
| **n = 3 Unified vs. Baseline** (`t₂ = −46.33`, `p = 0.00047`) | **CONFIRMED** | Recomputed `p = 0.00046`. The robust headline of the whole package. |
| **"1.35× super-additivity"** | **OVERSTATED** | At 60k seed 42 (`VAL`): loop `−17.5`, dropout0 `−27.3`, Carnot v4.2 alone `+0.8`, Unified `−60.4` mnats, so the interaction is `≈ −16 mnats`. That rests on single-seed components from an **incomplete** 2³ design (no loop+dropout0 without v4.2, etc.). Var(interaction) `≈ 8σ²`, so SE `≈ 9 mnats` (`VAL σ = 3.2`) and the interaction is `~1.8 SE`. Not established. |
| **"+36.1% α steepening"** (`0.3245 → 0.4415`) | **OVERSTATED / mis-framed** | (i) **Shared `L_inf`** (required: same corpus and tokenizer): `L_inf* = 0.94`, `α_base = 0.387`, `α_unif = 0.382`, so **no steepening**; the difference becomes a 15% drop in `A`, at +11.5% SSE. (ii) The free fits move `L_inf` `0.862 → 0.986`, i.e. the supposedly irreducible da↔en entropy *rises* by 124 mnats, which is non-physical (`corr(L_inf, α) = 0.996`). (iii) **Model-free:** the matched-step gap ratio `R = (L26 − L60)/(L60 − L119)` is `1.86` (baseline, stable 40–80k) vs. `2.02` (unified). The robust fact is that **Unified gains shrink with N: −70 / −57 / −44 mnats at 80k.** (iv) Taken literally, the two free fits **cross at `N_circ ≈ 0.29–0.30B`**, where Unified would be worse. Never present this as "better scaling". |
| **PR-42** "−5.8 mnats = 4.5 SE below PR-13's t→∞ wall" | **REFUTED (framing)**; raw gains **CONFIRMED** | Cross-regime comparison to a regime-specific, horizon-dependent extrapolation whose SE is understated 2.8×. With matched horizon, `L_sat(26M) = 1.4285`, and PR-42 (1.4446) lies *above* it. The raw improvement over PR-13 is real: TEST `−84 mnats`, B4 `+1.26 / +1.52`, `p ≤ 0.0003`. |
| **PR-34**: 60.3M beats 118.7M PR-14 by "−35.7σ" and +1.04 BLEU | **CONFIRMED (Δ, BLEU p)**; **σ-multiples misused** | PR-34 used about 1.7× PR-14's training FLOPs (`60M × 269k` vs. `2 × 60M × 80k` per-step-equivalent), and in a different regime. The fair cross-scale contrast is PR-39 vs. PR-34, which the 119M wins. "σ" is the 60M Baseline 60k seed SD (`0.0008`) applied to single-run pairs at other scales and steps. Use `Δ/(√2·σ)` with the matching-regime σ (Unified `0.0025` gives `≈ 8.4`, still decisive), or a sentence-level paired bootstrap of `TEST` NLL. The same applies to −74σ, −83.3σ, −100.1σ and −158σ throughout. |
| **PR-39**: `TEST(cal) = 1.1996`, `B4 = 39.42`, Tiebreaker +17 pp (`p = 0.012`) | **CONFIRMED** | Zero-VAL `T*` taken from monitor pairs, so no TEST leakage. Screening-bias caveat (§4.2) is mild here because neither checkpoint was in the screening set. |

---

## 7. Prior-Art Positioning (Challenge 6B and Tier claims)

Already present and appropriate: `baityjesi2018comparing`, `chang2024how`, `tissue2024scaling`, `polyak1992acceleration`, `hoffmann2022training`, `besiroglu2024chinchilla`, `muennighoff2023scaling`, `gadre2024language`, `shazeer2020glu`, `so2021primer`, `wan2021spherical`, `kosson2024rotational`, `arora2019theoretical`, `li2020reconciling`, `wen2024understanding`, `hagele2024scaling`, `power2022grokking`, `feldman2020does`, `lyle2023understanding`, `dohare2024loss`.

**Missing; add before camera-ready:**
- **Li, Wei & Ma (2019)**, *Towards Explaining the Regularization Effect of Initial Large Learning Rate in Training Neural Networks* (NeurIPS). This is the closest prior art to Law 13's "large late LR learns hard/rare patterns" thesis; currently absent.
- **Kandpal et al. (2023)**, *Large Language Models Struggle to Learn Long-Tail Knowledge* (ICML), on rare-item exposure.
- **van Laarhoven (2017)**, *L2 Regularization versus Batch and Weight Normalization*; **Hoffer et al. (2018)**, *Norm matters*; **Zhang et al. (2019)**, *Three Mechanisms of Weight Decay Regularization*. These are the effective-LR / scale-invariance lineage behind Law 12d and the Θ clock.
- **Bjorck et al. (2024/25)**, *Scaling Optimal LR Across Token Horizons*: horizon dependence of LR schedules, relevant to the horizon-conditional `L_sat`.
- Contrast `tissue2024scaling` more sharply. Its "LR area" `S₁ = ∫η dt` **is** `S_Muon` for single-optimizer models. The new element here is only the per-subsystem split, so claim novelty for the *split* and for the bulk-vs-tail inversion, not for "action" itself.

**Tier re-classification recommended:** Law 13 → **Tier 2** (empirical, within-lineage); Law 13b / 13d → **Observation** (unreplicated, sign flips with scale); Law 13c → **Tier 3** until band-stop/transplant; Unified α-steepening → remove as a claim; keep the Unified recipe gain as **Tier 2** (`n = 3`, robust).

---

## 8. Exact Camera-Ready Edits

**`ARCHITECTURE.md` §7.3**
1. Replace "Hard Infinite-Compute Capacity Ceilings" with "**Window-Conditional Extrapolated Asymptotes** `L_sat(N; arch, W_cap, p_drop, Carnot-map, t ≤ t_max)`". Report `L_sat(60.3M) = 1.290 ± 0.002` (block bootstrap) **and** the matched-horizon value `1.266`, stating that the difference is structural (horizon) uncertainty.
2. Delete the "`≤ 1.290` | IMPOSSIBLE" row and the phrase "hard container wall". Add: "PR-19 (same cap and dropout) reached 1.2908 at 246k and was still descending (−2.0 mnats/10k)."
3. Relabel `L_inf` "da↔en floor" as "**nuisance intercept (not identifiable with 3 scales; varies 0.86–0.99 across regimes)**".
4. Delete "matches Hoffmann 0.34 within 1.3 SE" and "Approaches the information-theoretic O(1/t) Polyak–Ruppert minimax rate". Replace with: "β ≈ 0.83–0.96 (horizon-dependent) is a closed-loop controller property of fixed-corpus multi-epoch training; not a data-scaling exponent."
5. Rows `1.300` and below in the Effort table: mark "**extrapolated beyond observed horizon**".
6. §7.4: replace "+0.000 nats at T\*" and "99.6% identical bits/param" with "+5.5 to +8.8 mnats at matched calibration and parameters (PR-16, PR-18); ReLU² is faster per step, but 60M SwiGLU wins at iso-wall-clock at 60k (−25 mnats)".

**`docs/OPTIMIZER_LAWS_AND_DYNAMICS.md` §6.6**
1. Retitle: "Law 13 → **Empirical Regularity 13**: Post-Epoch-1 Muon Action vs. Long-Tail Reasoning (within-lineage)". Add the domain conditions of §2.7 and the ρ table of §2.1, including the solidified, PR-19 and PR-25/34 points.
2. Replace the "Metallurgical Supercooling / nucleation barrier vs. Moving-Belay" derivation (item 2) with the §2.2 replacement text, and add the one-line computation `γ_tether·Δt_sparse ≈ 0.013–0.05`.
3. "zero-shot ordering … predicts monotonically": add "(in-sample: these checkpoints screened the probe set)".
4. PR-15 corollary: state that `k` also changes Phase 1 (`+28.9` Epoch-1 action) and give the PR-15 Tiebreaker CI and p-values.
5. Law 13b paragraph: downgrade to "Observation 13b (unsupported at d ≥ 512; see PR-25/34/35/39/48)". Delete "Theorem 12c: lr_muon ≈ 7.6–8.0e-4 is the exact maximum…": two runs cannot establish an "exact maximum".

**`docs/RESEARCH_LOG.md`** (append-only; do not edit past blocks)
- Append `[OUTCOME-ERRATUM]` for PR-15 with the strict-binary rescoring of §2.3 (**2/6 CONFIRMED, 4/6 FALSIFIED**; kill rule not triggered) and the CPU-reproduced Tiebreaker CI/p-values.
- Append a note that PR-19's "touching `L_sat`" was a crossing (still descending), and that the matched-horizon `L_sat(60.3M) = 1.266`.

**`paper/NOVELTY_AND_PRIOR_ART.md`**
- Row L44 (Law 13/13b/13c): Tier 1 → Tier 2 / Observation / Tier 3 as in §7. Remove "proves `[6:1, 15:1]` bilateral corridor" and "re-isolates cleanly at 25.8M".
- Row L48 (Unified α-steepening): remove "+36.1% steepening" as a claim. Replace with "Unified gain decreases with scale (−70/−57/−44 mnats @80k); with a shared `L_inf` the exponents coincide (0.387 / 0.382); free-`L_inf` fits imply a crossover near `N_circ ≈ 0.3B`, so no out-of-span claims". Replace "1.35× super-additive" with "main-effect contrast `t₂ = −46.3`; interaction not established (incomplete factorial)".
- Add the missing citations listed in §7.
- Global: replace "−Nσ" rhetoric with `Δ` (mnats) ± paired-bootstrap CI, plus seed SD as context.

**`FINDINGS_AND_METHODOLOGY.md` / README.md** (package housekeeping, if re-dispatched)
- Update anchors to HEAD (`trainer.py#L767-L776`, `#L1159-L1231`). Fix `S_M = 333` in outputs/05. Unify the Θ definition. Include `carnot_v3_solidified` in the Spearman set.

---

## 9. Recommended Follow-Ups (cheapest first)

| Priority | Item | Device |
| :-: | :--- | :--- |
| P0 | Paired bootstrap / AR of PR-15@149k vs. PR-11@150k `TEST` Beam-4 BLEU (`polyglot evaluate --compare --save-hyps`), to settle the founding Law-13b effect. | GPU (Orchestrator); not blocking this review |
| P0 | Band-stop (remove only modes 385..480) and transplant (graft neo 385..480 into PR-11 at matched `‖W‖`) for Law 13c, scored on Tiebreaker plus VAL512. | CPU (as in PR-23-CPU) |
| P1 | Held-out fresh probe set (≥ 100 probes, screened on unrelated checkpoints) plus a second grader on discordant probes. | CPU |
| P1 | Clean Law-13 dose-response: from one shared Epoch-1 checkpoint (e.g. PR-25@40k), branch 3 arms that vary **only** the Phase-2 Muon floor (`k` fixed, `p_a` fixed), × 2 seeds, to 150k. | GPU (~6 runs) |
| P2 | A 4th scale (`N_circ ≈ 200–300M`) under both regimes, at matched horizons, to test the predicted α / crossover behaviour. | GPU |
| P2 | Two-time weight autocorrelation `C(t_w, t_w+τ)` from archived `step_*.pt` files, if the "glass" language is kept. | CPU |

---

## 10. Claim-by-Claim Verdict Table

| # | Claim | Verdict |
| :-: | :--- | :-: |
| 1 | Audit script, action integrals, `VARPRO` fits, Git pre-reg gates | **CONFIRMED** |
| 2 | `_carnot_multipliers` C⁰ continuity | **CONFIRMED** (C⁰ only; `k` acts in both phases) |
| 3 | Law 13 monotone `S_Muon → Reasoning` (Tier 1) | **OVERSTATED** → Tier-2 within-lineage regularity |
| 4 | Law 13 nucleation / Moving-Belay mechanism | **REFUTED** (γ·Δt ≈ 1–5%) |
| 5 | PR-15 single-mechanism proof; "+10.8 pp decisively confirmed" | **OVERSTATED** (Phase-1 confound; p = 0.34 / 0.24; strict 2/6) |
| 6 | PR-15 `−7.8 mnats VAL` | **CONFIRMED WITH REFINEMENT** (≈1.7σ single pair) |
| 7 | PR-15 `+2.88` SRank "un-vitrification" | **CONFIRMED WITH REFINEMENT** (`σ_max` reduction at fixed radius) |
| 8 | Law 13b AdamW vitrification caused the −0.29 BLEU dip | **REFUTED** at 60M; weak hypothesis at 25.8M |
| 9 | 10.18:1 Golden Corridor (PR-17) / `[6:1, 15:1]` corridor | **FALSIFIED** (own run) / **not established** |
| 10 | 56-probe Tiebreaker as a decisive instrument | **OVERSTATED** (MDE 11–24 pp; screening bias; regex ±1–2 probes) |
| 11 | ~1-mnat scale-time separability (40k–80k) | **CONFIRMED** |
| 12 | Parameter SEs (α ± 0.011, `L_sat ± 0.001`) | **OVERSTATED** (×2.1–2.8 under block bootstrap; plus horizon structural error) |
| 13 | `L_sat(60.3M) = 1.2901` "hard container wall"; "IMPOSSIBLE" | **REFUTED** |
| 14 | Tail bend of `L_sat` caused by Law-13 vitrification | **REFUTED** (same drift in PR-25) |
| 15 | β = 0.934 ≈ Polyak–Ruppert O(1/t) | **REFUTED** (interpretation) |
| 16 | α ≈ Hoffmann 0.34 | **OVERSTATED** (not comparable; scale part exactly identified) |
| 17 | PR-16 ReLU² in band, stable, +17% throughput | **CONFIRMED** |
| 18 | ReLU² "−0.0004 nats at T\*", "99.6% bits/param" | **REFUTED** (mixed calibration; true gap ≈ +5.5 mnats) |
| 19 | Law 13c `k = 385..480` holds 100% of the edge | **OVERSTATED** |
| 20 | Law 8c dropout de-blurring (SRank +22.6%) | **CONFIRMED WITH REFINEMENT** |
| 21 | Law 12d projective invariance / time dilation | **CONFIRMED WITH REFINEMENT** (Tier 3 formula) |
| 22 | Law 14 / 14b `K* = 2`, `ρ = 0.255` | **OVERSTATED** |
| 23 | n = 3 Unified vs. Baseline, `t₂ = −46.33` | **CONFIRMED** |
| 24 | 1.35× super-additivity | **OVERSTATED** |
| 25 | +36.1% α steepening | **OVERSTATED / mis-framed** (shared `L_inf` gives equal α; crossover ≈ 0.3B) |
| 26 | PR-42 "4.5 SE below the wall" | **REFUTED** (framing); raw gains **CONFIRMED** |
| 27 | PR-34 beats PR-14 (Δ TEST, +1.04 BLEU) | **CONFIRMED**; σ-multiples and compute framing **OVERSTATED** |
| 28 | PR-39 all-time records | **CONFIRMED** |

**Bottom line.** Keep the empirical engine:
- the Unified recipe (`n = 3`, robust);
- the solidification gains;
- the model-free separability;
- PR-39, PR-34 and PR-42 as records.

Demote or rewrite the Law-13 family, the "wall" / asymptote language, the α-steepening claim and the σ rhetoric before Paper A.

---

## 11. Second-Pass Rejoinder & Final Sign-Off

*(2026-12-28, responding to `AUTHOR_RESPONSE_AND_COUNTER_AUDIT.md` at `b02f556`; CPU-only. New script and outputs: `outputs/reviewer_repro/` candidates `r05_bandstop_law13c.{py,txt,json}` in my `scratch/`.)*

### 11.1 Sign-off on §2 (six adopted corrections)

**Signed off**, with four precision notes:

1. **Shared `L_inf* = 0.940`.**
   - This is the *constrained optimum* of a 3-scale fit, not an identified corpus entropy. The fit costs +11.5% SSE vs. free `L_inf`, and with 3 scales `L_inf` remains unidentifiable.
   - Phrase it as *"Under a shared intercept, α_base ≈ α_unif (0.387 vs. 0.382, block-bootstrap SE ≈ ±0.03 each) and Unified lowers A by ≈15%."* Keep the model-free `−70/−57/−44` mnat offsets as the primary statement.
   - The `t₂ = −46.33` statistic belongs to the 60M main contrast, not to the α item, so do not co-cite them.
2. **PR-15 erratum.** "Historical block predates codification" is acceptable context, but the erratum must still list all six strict verdicts. Add one sentence noting that the `+6 pp` kill rule was underpowered (single-pair SD of difference ≈ 5–8 pp), so surviving it is weak evidence.
3. **Observation 13b.** Agreed. Also retire the `[6:1, 15:1]` "bilateral corridor" and "Theorem 12c: exact maximum exploration temperature" wording (my §2.6 and §8). Neither is mentioned in your §2.
4. **Regex.** Agreed to keep v1 immutable. The v2 freeze must also fix the *screening-set regression-to-the-mean bias* (my §4.2): screen on checkpoints never used in a claim. The regex false-traps are the smaller problem.

**Gaps:** items from my §6, §8 and §10 that your §2 does not address (please adopt them, or rebut explicitly):

| My item | Status in response |
| :--- | :--- |
| Law 14/14b `K* = 2` and `ρ = 0.255` overstated (NLL monotone to K=3; BLEU/TB not significant) | **Not addressed** |
| "1.35× super-additivity" (incomplete 2³ factorial, single-seed components, interaction ≈ 1.8 SE) | **Not addressed** |
| "−Nσ" rhetoric (−35.7σ … −158σ) using the 60M baseline seed SD for single-run pairs across scales; PR-34 vs. PR-14 ≈ 1.7× training-FLOP and regime confound | **Not addressed** |
| PR-42 "4.5 SE below PR-13's wall" (cross-regime; matched-horizon `L_sat(26M) = 1.4285` < 1.4446) | **Not addressed** |
| Tiebreaker MDE (11–24 pp per single pair) as a reporting rule | **Not addressed** |
| Law 8c wording ("zero overfitting" → "non-increasing ≈ 0.12-nat gap"; GD_spikes "law" → trend) | **Not addressed** |
| Law 12d corollary: spectra are identical despite a 22% Θ lag, so they cannot carry the TB gap | **Not addressed** |
| Housekeeping: `S_M = 333` typo (outputs/05), two Θ definitions, `±0.0020`/`94.1%` vs. `±0.0010`/`93.0%`, drifted anchors, script filter omitting `carnot_v3_solidified` | **Not addressed** |

### 11.2 Gate-3 nuance (a): Law 13c — I ran the CPU band-stop test

Per 2D matrix (all 108 have rank 512), I zeroed **only** the listed singular-mode band and kept all others. Base and `k = 448` rows reproduce `outputs/05` exactly. Paired tests are within-checkpoint vs. undamaged (56 probes).

| Checkpoint | Intervention | E removed | ΔVAL512 (mn) | Tiebreaker (Reas / Rare) | Graded W/L vs. base (sign p) | Binary W/L (p) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: |
| Neo_350k | none | — | — | 68.8% (74.3 / 57.9) | — | — |
| Neo_350k | LP `k=448` (zero 449..512) | 1.87% | +25.2 | 57.1% (64.9 / 42.1) | +3/−11 (**0.057**) | +2/−7 (0.180) |
| Neo_350k | **BS zero 385..480** | 4.36% | +76.2 | **42.9%** (43.2 / 42.1) | **+3/−19 (0.001)** | **+1/−15 (0.001)** |
| Neo_350k | BS zero 289..384 (control) | 8.46% | +195.0 | 33.9% (32.4 / 36.8) | +3/−27 (<0.001) | +2/−18 (<0.001) |
| PR-11@249k | none | — | — | 38.4% (39.2 / 36.8) | — | — |
| PR-11@249k | LP `k=448` | 1.43% | +14.2 | 43.8% (48.6 / 34.2) | +5/−1 (0.219) | +4/−1 (0.375) |
| PR-11@249k | **BS zero 385..480** | 3.38% | +41.8 | **37.5%** (39.2 / 34.2) | **+7/−8 (1.000)** | +4/−4 (1.000) |
| PR-11@249k | BS zero 289..384 (control) | 6.81% | +142.1 | 22.3% (24.3 / 18.4) | +4/−14 (0.031) | +3/−12 (0.035) |

**Assessment:**
- **`k = 448` alone** (your counter-point) is *suggestive, not decisive*. Neo's drop is borderline (`p = 0.057`), and PR-11's `+5.4 pp` rise is noise (`p = 0.22`). The cross-model absolute-NLL argument (Neo@448 "still sharper than undamaged PR-11") is not the relevant axis. Within-model damage is: Neo's NLL hit (+25 mn) is 1.8× PR-11's (+14 mn).
- **The band-stop gives a clean dissociation.**
  - Removing the same 385..480 band costs Neo **−25.9 pp** (`p = 0.001`). PR-11 loses **−0.9 pp** (`p = 1.0`), even though PR-11 takes a substantial **+41.8 mn** NLL hit.
  - Per unit of NLL damage, Neo's Tiebreaker is ≈ 15× more sensitive to this band (−0.34 vs. −0.02 pp/mn).
  - At *matched* post-damage NLL (Neo-BS 1.3275 vs. PR-11-BS 1.3324), Neo retains only a +5.4 pp edge, inside noise. The band therefore accounts for **≈ 85% (≈ 26 of 30.4 pp)** of Neo's advantage, not "100%".
  - The 289..384 control shows PR-11 is not immune to spectral damage in general (−16 pp at +142 mn). Its Tiebreaker passes simply do not depend on the 385..480 band, while Neo's do.
- **Remaining caveats:**
  - This is *necessity* evidence only. It does not show sufficiency or localization; a transplant test (graft Neo's 385..480 into PR-11) is still needed.
  - Screening bias makes Neo's passes partly "marginal by selection", so it inflates fragility under any damage. The PR-11 null under +42 mn damage argues that this is not the whole story.
  - n = 1 checkpoint per lineage.
- **Revised verdict for claim #19 (Law 13c): OVERSTATED → CONFIRMED WITH REFINEMENT (Tier 2 necessity / dissociation; not Tier 1).** Suggested wording: *"Band-stop ablation of singular modes 385..480 (≈4% Frobenius energy) removes ≈85% of Neo_350k's 56-probe advantage (−25.9 pp, sign p = 0.001) while leaving PR-11's score unchanged (−0.9 pp, p = 1.0) despite +42 mn NLL damage."* Drop the LASER / LLM-KICK "reconciliation" language until a transplant and an out-of-sample probe set agree.

### 11.3 Gate-3 nuance (b): cross-regime ReLU² presentation

**Accept the two-regime table, but not its causal caption.**

1. **Dropout is not isolated.** PR-43 differs from PR-18 in **three** factors: dropout 0.1→0, loop K=1→2, and Carnot v3→v4.2. So "post-activation dropout kurtosis costs +5.5 mn and vanishes at dropout 0" is a hypothesis. Isolating it needs an unlooped, dropout-0, Carnot-v3 60M ReLU² run vs. PR-24 (unlooped dropout-0 SwiGLU, `TEST = 1.3479`). No such run exists in `checkpoints/`.
2. **"Matches SwiGLU" is underpowered.** PR-43 `TEST = 1.3192` vs. the n = 3 mean `1.3178 ± 0.0025` gives Δ = +1.4 mn with a 95% CI ≈ [−4.3, +7.1] mn (single run vs. mean of 3). That interval **contains the +5.5 mn dropout-regime gap**. Write: *"consistent with parity; cannot exclude a ≈5-mn gap"*.
3. **Report the adverse PR-43 metrics alongside.**
   - Tiebreaker en→da is **21.4% vs. 41.1%** for SwiGLU (overall 28.6% vs. 38.4%; pre-reg ≥ 33% FALSIFIED).
   - BLEU is −0.39 / −0.19 (NS).
   - da→en chrF2++ is −0.35 (`p_boot = 0.027`).
4. **Speed claims must specify the mode.** At iso-parameter / iso-FLOP the 60M ReLU² trains at ≈ the same tok/s as SwiGLU (257k vs. 255k on the 4090). The +14.2% advantage is **Beam-4 decode only** (fewer GEMM launches). The +17% *training* speedup belongs to the 49.3M parameter-reduced variant only. At 60k iso-wall-clock, 60M SwiGLU beats that variant by 25 mn in the dropout-0.1 regime.
5. **PR-54 (LLM, −13.9/−14.0 mn)** is a single seed at 6k steps (197M tokens), in a different task and lane. It is also dropout 0 with K = 2 looping, so it is equally confounded for the dropout hypothesis. Cite it as a *single-seed causal-LM observation*.

### 11.4 Final status

- **Signed off:** §2 corrections 1–6 (with the §11.1 precision notes).
- **Upgraded:** Law 13c → CONFIRMED WITH REFINEMENT (§11.2).
- **Still open (please adopt or rebut):** the eight §11.1 gap items and the §11.3 caption changes.
- All other verdicts in §10 stand.
