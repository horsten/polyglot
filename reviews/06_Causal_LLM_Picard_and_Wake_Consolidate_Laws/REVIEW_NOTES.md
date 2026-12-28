# REVIEW_NOTES — Review 06: Causal LLM Wake-Consolidate Laws (§6.14, Laws 12i–12m), Recursive Picard Geometry (Laws 14d–14f, 16), and Container/Epistemic Dynamics (PR-50 to PR-92)

- **Reviewer**: independent cross-model external reviewer (Claude Opus family), CPU-only, read-only on all tracked files.
- **Date**: 2026-12-28. **Repo state audited**: `HEAD = b2f2665` (the package text says `d3cab4f`; the package has since been updated through PR-92, and I audited the current text).
- **Inputs**: `REVIEWER_PROMPT.md`, `FINDINGS_AND_METHODOLOGY.md`, `outputs/01..07`, the listed code and monograph anchors, the run `metrics.jsonl` / `config.yaml` files, and five independent CPU audits of my own (A1–A5, §2). Their scripts are in the reviewer's conversation `scratch/` directory, outside the repo.
- **GPU usage**: none. I touched no `tmux` session and ran no state-changing `git` command. `REVIEW_NOTES.md` is the only file I wrote in the repo.

---

## 0. Executive Verdict

The package is unusually transparent. All 53/53 pre-registration gates pass. Falsifications are kept verbatim. Most raw numbers reproduce from `metrics.jsonl`. The core NLL-level empirics are real: Muon anti-persistence, the effect of un-clamping `gap_min` on NLL, 1k/2k pulse equivalence, iso-wall-clock K optimality, Polar-Express Tikhonov rank damping, and iso-action non-separability.

The interpretive layer, however, outruns the evidence in four recurring ways:

1. **CORE differences of about 0.01 or less are inside the measured CORE noise floor** (§2, A1). Several "Law" scopings rest on such differences: the Law 12k Ξ band, the Law 12m Muon-drives-CORE claim, PR-89's "99% recovery", and the PR-88b "falsification".
2. **Ratios with noise-level denominators**: "6.85× sum-of-parts" and "1.76× synergy".
3. **Statistical tests that assume independence they don't have**: per-matrix sign tests, and n = 4 normal-theory p-values.
4. **Mechanism claims already anticipated by 2024–2026 prior art.** AMUSE's river-valley analysis of Muon and Wen et al.'s river-valley WSD paper both predate the canyon-wall mechanism. Lu et al. (2019) already framed the Transformer as a Lie–Trotter splitting.

| Claim (package tier) | Verdict | One-line reason |
|---|---|---|
| **A1** Muon disjoint-window anti-persistence (`Tier 1`) | **CONFIRMED WITH REFINEMENT** (recommend `Tier 2` measurement / `Tier 3` mechanism) | My nulls exclude weight decay, elastic pull and sphere curvature, and show the effect is tangential. But it is scale-free (H ≈ 0.44), not single-rate OU, and AMUSE already proposed the mechanism. |
| **A1b** Overlap-cosine "independent corroboration" (`+0.5238` null) | **REFUTED as independent evidence** | One OU parameter reproduces all three statistics jointly. The overlap cosine is a re-expression of the same anti-persistence. |
| **A1c** Sub-norm anatomy (`final_norm` servo vs. `inner_loop_norms`) | **CONFIRMED WITH REFINEMENT** | `final_norm` drift is 98.7% pure radial scale growth. The EMA lag is 0.33% of logit scale, so a snap costs about 0.3 mnat (estimate). The norm-protection benefit (α_N = 0) has never been isolated. |
| **A2** Selective multi-hop ReLU² ambiguity bifurcation (`Tier 1`) | **OVERSTATED** | There is no perturbation null. The flip concentration on low-margin and near-threshold units is near-tautological, and the per-bucket NLL gains track the global gain. |
| **Law 12i** EMA self-solidification | **CONFIRMED** (`Tier 3`) | Extra cooldown changes NLL by ≤ 0.3 mnat. The τ_μ/τ_eff formula is heuristic and its scaling is untested. |
| **Law 12j** stranded canyon-wall trap | **CONFIRMED WITH REFINEMENT** (rename) | The ordering is robust. The statistics are overclaimed (n = 4, and the numbers are inconsistent across files). The fitted slope of 0.22 contradicts the "stranded" Frobenius narrative. |
| **Law 12k** un-clamping + fractional pulses; Ξ ∈ [16, 22] | **NLL part CONFIRMED; Ξ band OVERSTATED** | The NLL gains are paired and deterministic. The Ξ band is fitted post hoc to 3 points, and its CORE outcome axis is noise. |
| **Law 12l** early-to-late sign inversion | **CONFIRMED** (`Tier 3`) | Early averaging hurts, as is well known. AMUSE's time-varying interpolation already anticipates this. The early c2 values are about 0, and the early windows use T = 4k vs. 2k late. |
| **Law 12m** Muon × Embed "6.85×" gauge synergy | **OVERSTATED** | The main effects are within noise, so the ratio is undefined. The 196k (0,0) cell is missing and the CORE attributions are noise. The qualitative joint effect (about −0.8 mnat at 187k–190k) is real. |
| **Law 14d** sub-block horizon splitting / "Lie-Trotter" (`Tier 1`) | **OVERSTATED** (`Tier 2` observation, `Tier 3` framing) | Lu et al. 2019 already used the Lie–Trotter framing. PR-69 is confounded by initialization and optimization: the deficit is already +190 mnat at step 250. |
| **Law 14e** SRank ⟂ K vs. Xiao & Li (`Tier 1`) | **OVERSTATED** | There is a small monotone SRank decrease with K in 3/3 matched pairs (the Xiao–Li direction). Stable rank is blind to tail pruning, K = 1 is schedule-confounded, and the arXiv ID in `outputs/03` is wrong. |
| **Law 14f** L_eff* ≈ 30–32 / BoolQ prompt-echo (`Tier 2`) | **Iso-wall-clock CONFIRMED; BoolQ mechanism REFUTED as framed** | CORE BoolQ is 10-shot multiple-choice, centered on a 62% majority baseline. d16 K = 2 reaches BoolQ −0.351 within its own trajectory, and the logit-lens rests on one 0-shot prompt. |
| **Law 16** L_inner ≥ 6 aspect saddle | **OVERSTATED** (exploratory) | 3 single-seed points, confounded with width. The PR-71 gap is closing and looks like an optimization or LR-transfer artifact. The L_eff for PR-71 is mis-stated (14, not 16). |
| **Law 12g** Tikhonov rank collapse | **CONFIRMED** | The algebra (σ/√(σ² + τ²)) and the numerics check out. |
| **ReLU² > SwiGLU** (causal) | **CONFIRMED** (`Tier 3`); **"1.76× synergy" OVERSTATED** | The ratio is computed against architecture-alone, not sum-of-parts. Report the interaction in mnats. |
| **Law 13b** model-free iso-action cross-curvature | **CONFIRMED WITH REFINEMENT** (`Tier 2` method / `Tier 3` phenomenon) | This replicates Kaplan-style non-separability under a schedule-free protocol. |
| **Law 13b** "algebraically identical to Kaplan Eq. 1.5" | **REFUTED as stated** | The identity holds only on the β = 1/p submanifold, while the fitted surface has p·β = 0.667. L_p is a one-DOF generalization of Kaplan. |
| **§6.13** epistemic self-exoneration (PR-77) | **CONFIRMED** (single seed, exploratory) | — |
| **§6.13.4** "Tail-Overconfidence Calibration Theorem" | **OVERSTATED** → "Effect (exploratory)" | n = 16, four buckets tested, a mislabeled bucket and estimator caveats. |

---

## 1. Verification Log

1. **The one-command spot-check fails inside the default sandbox.** It raises `FileNotFoundError` on `checkpoints_llm/llm_110m_d12_wsd_baseline_60k/best.pt`, which is a symlink into `/run/media/th/Library/scratch/...`. With archive read access (AGENTS.md §3 note) it passes in 5.02 s, and all printed values match the package. **Fix**: add a note to `README.md` / `REVIEWER_PROMPT.md` that the script needs read access to the archive (or ship a `--no-svd` mode).
2. **Internal inconsistencies in the spot-check output and the package**:
   - Script line `[3] Law 14f` prints the **pre-BOS-fix** inline d16 K = 2 values (`CORE 0.1199`, `BoolQ −0.4561 → −0.3474`, `21-ex-BoolQ 0.1473 → 0.1628`). These say BoolQ *improved* from K = 2 to K = 3, the opposite of the narrative, which uses the BOS-fixed re-evaluation (`0.1410`, `BoolQ −0.084`, `21-ex 0.1517`). Use the BOS-fixed values or label them.
   - The script prints a `179-pt VARPRO`; the docs say 183 points.
   - Law 12j appears in three versions. FINDINGS L65 gives `gap₀(84c) = 3.27`, `+1.158 + 0.227·gap₀`, `r = 0.9705`. `outputs/02` §5 gives `+1.218 + 0.224·gap₀`, `r = 0.9711`. The script gives `gap₀ = 3.68` on 1.05M tokens, `+1.604 + 0.191·gap₀`, `r = 0.9422`. I could not reproduce FINDINGS' `1.158/0.227/0.9705` from either `gap₀` value (A1-C).
   - §6.13 bootstrap: `p = 0.0145`, CI `[−0.2519, −0.0265]` in `outputs/07` §3 vs. `p = 0.0165`, CI `[−0.2520, −0.0227]` in the disclosure paragraph and the REVIEWER_PROMPT. Bucket 1C's "`p_bs = 0.622`" is actually the Wilcoxon p; the bootstrap p is 0.4915.
   - `outputs/03` L63 cites Xiao & Li as `arXiv:2603.23121`. That ID resolves to an unrelated PDE paper; `paper/references.bib` has `2612.33405`.
   - `outputs/04` §3 lists PR-71 (6L × 3) with `L_eff = 16L`. By the package's own formula, 1 + 3·4 + 1 = **14L**.
   - `paper/NOVELTY_AND_PRIOR_ART.md` L182 and L198 and `docs/EXECUTIVE_SUMMARY.md` L181 still say "subtracting **+0.423** OU overlap bias". The monograph L981 has already been corrected to +0.5236.

---

## 2. Independent CPU Audits (Reviewer-Generated, Reproducible)

**A1 — CORE noise floor.** Source: `metrics.jsonl` only.
- **Same-anchor re-evaluation**: every 1k-pulse arm (PR-85b/91/92/93) logs a baseline eval at 184k with `nll = 2.70308` and `CORE = 0.1943`. The 2k / control arms log `nll = 2.70310` and `CORE = 0.18826`. Two models that differ by **0.02 mnat** in NLL differ by **+0.0060** in CORE.
- **Within-run eval-to-eval jitter**, measured as the residual SD after a local quadratic fit, or as SD(first difference)/√2, in slowly varying late segments:
  - PR-76 gold: 0.0040 / 0.0043
  - PR-70 d16: 0.0052 / 0.0045
  - PR-73 d12: 0.0050 / 0.0054
  - PR-86 marathon: 0.0022 / 0.0025
- **Consequence**: a single-checkpoint CORE difference needs |Δ| ≳ 0.012 (about 2σ of a difference at σ ≈ 0.0045) to be distinguishable. The following are all **within noise**:
  - PR-91 vs. PR-92 at 196k (0.0037), and their 4-eval means (0.1858 vs. 0.1830, Δ = 0.0028)
  - PR-88b vs. PR-88a at 72k (0.0071) and over {66k–72k} (0.0025)
  - PR-89's "99% recovery" (per-checkpoint Δ vs. control = +0.0001, +0.0005, +0.0039, −0.0047)
  - the Law 12k CORE "main effects" (+54 and +61 pts)
  - "CORE 0.1888 > GPT-2 Medium 0.1849" (+0.004)
- **BoolQ specifically**: DCLM CORE scores BoolQ **10-shot multiple-choice** with **random baseline = 62%** (majority class) (`eval_bundle/core.yaml`, `eval_meta_data.csv`). Centered BoolQ = (acc − 0.62)/0.38, so −0.347 means 48.8% accuracy and always-"no" gives −0.63. The per-eval binomial SE at 250 items is about 0.083 centered.

**A2 — Exact discrete linear-Gaussian nulls** (`β = 0.998786`, T = 2000). I computed c1 = corr(Δ1L, Δ2L), c2 = corr(δW1, Δ2L) and c3 = overlapping cos(g₂, E₂ − E₁) under two models: OU toward a fixed anchor, and OU toward the moving EMA.
- **OU-fixed, κ = 6.5e-5/step**: c1 = −0.061, c2 = −0.056, c3 = +0.492. Observed d16 values: −0.0606, −0.0624, +0.486.
- **OU-EMA**: matching c1 needs k ≈ 2.5e-4. It then predicts c2 ≈ −0.075 and c3 ≈ +0.475.
- **Conclusion**: one parameter fits all three statistics, so the "+0.5238 overlap corroboration" is not independent evidence. The data also cannot tell a fixed-anchor pull from an EMA pull.

**A3 — Excluding mundane restoring forces** (PR-87a 62/64/66k archived full-state checkpoints).
- **Homeostatic WD**: the checkpoint has `homeo_muon_wd_eff = 0.00222` and `muon_weight_decay = 0`. That gives κ_WD = η·λ ≈ 3.84e-4 × 0.00222 = 8.5e-7/step, which is **about 1%** of the required κ.
- **Elastic pull toward the EMA**: κ = η·0.04 ≈ 1.5e-5. Under OU-EMA this predicts c1 ≈ −0.004, about **5%** of the observed −0.083.
- **Sphere curvature**: the spherical-curvature null is c1 ≈ −‖Δ‖²/(4‖W‖²) = −6.5e-4 (relative step 4.2%), about **1%** of the observed value.
- **Geometry**: the radial share of ‖Δ‖² is 0.08% on average, and the tangential-only c1 is −0.0737 (72/72 negative).
- **Random-walk self-consistency**: the predicted ‖live − EMA‖ is √(σ²τ/2) = 10.49, against 10.36 observed.
- **Verdict**: the anti-persistence is curvature-driven, genuine optimizer–landscape dynamics. This *strengthens* A1.
- **`final_norm.weight`**: ‖γ‖ = 69.1. Drift per 2k steps is 0.83% of ‖γ‖, with cos(Δ1, Δ2) = +0.998, and **98.7% of it is radial** (pure growth of the logit inverse temperature). The live − EMA lag is 0.33% of ‖γ‖ (98.6% radial). So a full norm snap lowers β_out by 0.33%. With T*_val = 0.985 and cal_gain ≈ 0.0002 bpb (≈ 0.7 mnat at ε = 1.5%), the quadratic calibration cost of the snap is about 3,070·(0.0183² − 0.015²) ≈ **0.3 mnat** on W_live, before AdamW re-adapts. This is an estimate, not a measurement.

**A4 — Multi-lag test** (PR-87a 62/64/66k + bit-exact continuation PR-88a 68/70/72k).

| | T = 2k (4 windows) | T = 4k (2 windows) |
|---|---|---|
| ALL_MUON c1 | −0.0826, −0.0783, −0.0786, −0.0780 (mean −0.0794) | −0.0865, −0.0831 (mean −0.0848) |

- A single-rate OU fitted at 2k predicts **−0.146** at 4k. A stiff-plus-flat two-component mixture predicts **−0.043**. The observed value is **≈ constant across lags**, which is the signature of an anti-persistent, scale-free process: fBm-like with c1 = 2^(2H−1) − 1, giving **H ≈ 0.44**. Equivalently, the curvature spectrum is broad. (Var(Δ_2T)/Var(Δ_T) = 1.80 is implied by c1 through the stationary-increment identity, so it is not independent evidence.)
- **Embed**: c1 = +0.028 at 2k but **+0.159 at 4k**. The tied embedding is *not* "isotropic zero-mean diffusion" at longer lags; it shows slow persistent drift.
- Caveats: one run, two overlapping 4k windows.

**A5 — BoolQ trajectories within fixed-K runs.**
- d16 K = 2, BOS-fixed (PR-70, 30k–60k): BoolQ = −0.316, −0.158, −0.211, −0.193, **−0.351**, −0.246.
- d16 K = 3 (PR-82): −0.453, −0.295, −0.347, −0.347.
- d12 K = 2, BOS-fixed (PR-73, 30k–60k): −0.123 to −0.263. d12 K = 3: −0.084 to −0.284 (PR-78/79). d12 K = 4 (PR-80): −0.211, −0.284, **−0.400, −0.379**.
- **PR-71 vs. PR-66 gap trajectory**: +175 mnat at step 250, peaking at **+361 at 750**, then shrinking monotonically to +167 at 6k.

---

## 3. Challenge-by-Challenge Resolution

### Challenge 1 — Overlap formula, the #L981 update, and sub-norm anatomy

- **The derivation is correct.** I re-derived it independently. With g_t = ∫e^{−(t−s)/τ}dW_s and D = ∫_{t1}^{t2}(1 − e^{−(t2−s)/τ})dW_s + (1 − e^{−u})g_{t1}:
  - Cov(g_{t2}, D) = σ²τ(1 − e^{−u})/2
  - Var(D) = σ²τ[u − (1 − e^{−u})]
  - Hence cos = (1 − e^{−u})/√(2(u − 1 + e^{−u})) = **+0.52360** at u = 2.428, and the discrete value +0.52376 matches exactly (A2).
  - Monograph L981 already carries the corrected expression and is fine as it stands.
- **Remaining camera-ready points**:
  1. Fix the stale "+0.423" in `NOVELTY_AND_PRIOR_ART.md` L182 and L198 and in `EXECUTIVE_SUMMARY.md` L181. Better still, stop describing the result as "subtracting an overlap bias": the primary evidence is the disjoint-window c1/c2, whose zero-drift null is exactly **0**.
  2. Delete the claim that ALL_MUON below +0.5238 "independently corroborates" anti-persistence (A2).
  3. **Statistics**: the 96/96 and 72/72 per-matrix sign tests (p = 2.5e-29) and the matrix-block bootstrap treat matrices as independent units, but all matrices share one data stream and one optimizer trajectory. The real replication units are *windows × runs*. Report "c1 < 0 in 4/4 disjoint T = 2k windows plus 2/2 T = 4k windows on d12, and 2/2 on d16, at two scales". Note that the d16 W1/W2 triplets share the 186k→188k increment, so they are not independent replications either.
  4. The **180k→182k→184k** row is contaminated by the pre-`35892de` resume (W_live(180k) := W_EMA(180k)). Label it a transient and drop it from the primary table.
  5. Add the A3 null ledger (WD ≈ 1%, elastic pull ≈ 5%, curvature ≈ 1%, tangential share ≈ 99.9%). It is the strongest argument the package can make, and it is currently missing.
  6. Replace "OU restoring rate" with "anti-persistent, broad-spectrum (H ≈ 0.44 over 2k–4k lags)" (A4). The κ = 5e-4 OU number on L981 / `outputs/01` comes from an unspecified model: neither the OU-fixed nor the OU-EMA formulation reproduces its table. Specify the model or drop it.
- **Sub-norm refinement — yes, refine.** Suggested wording: *"`final_norm.weight` — the only 1D gain not followed by a scale-invariant map — grows monotonically and almost purely radially (98.7%), acting as Law 8's logit inverse-temperature servo. Scale-invariant `inner_loop_norms` are mildly anti-persistent like the Muon trunk. Tied embeddings are uncorrelated at 2k lags but persistent at 4k."*
- **Whether α_N = 0 "works by protecting final_norm" is not established.** The A3 estimate bounds the instantaneous temperature cost of a full norm snap at about 0.3 mnat. That is comparable to the effects in question, but no run isolates α_N:
  - PR-84c vs. PR-84d changes α_M, α_E and α_N together.
  - Live PR-93 (1, 1, 0) vs. PR-84d (1, 1, 1) also differs in pulse cadence (1k vs. 2k) and gap_min (0.0075 vs. 0.015).
  - Requested probe: P1 (instantaneous) and P5 (a (0.5, 0.5, 0.5) arm).

### Challenge 2 — Law 12m 2×2 ANOVA and prior art

- **Arithmetic** (A1-D): at 190k, ΔM = −0.01, ΔE = −0.12, Δboth = −0.89, I = −0.76 mnat. Correct.
- **Stability across steps**: the pattern holds 187k–190k (I = −0.70, −0.76, −0.68, −0.76; ΔM and ΔE both stay in [−0.15, +0.08]). These evals are serially correlated, so they are not independent replications.
- **Noise yardstick**: paired PR-85a − PR-85b differences fluctuate ±0.1–0.2 mnat step-to-step.
- **Robust statement**: *"Muon-only and Embed-only half-snaps produced no detectable change (|Δ| ≤ 0.15 mnat). Co-condensing both gave −0.7 to −0.9 mnat."* The **"6.85× sum-of-parts / 85.4%" ratio must be dropped**: its denominator (−0.13) is inside noise, so the ratio is unbounded.
- **At 196k there is no (0,0) cell** (PR-84b stops at 190k), so no interaction can be computed there. The "Muon drives CORE / Embed drives tail perplexity" split rests on CORE Δ = 0.0037 (noise, A1) and on NLL Δ = 0.65 mnat between two arms that both lack a control at 196k. At 190k the CORE ordering is the reverse (M-only 0.1864 > joint 0.1804).
- **Mechanism**: I could not find the advertised "bilinear tied-gauge shear derivation (E_out^T ∘ F ∘ E_in)" anywhere in the package. A minimal model: for a snap W_live → W_live + αP_S δ with δ = W_EMA − W_live, the instantaneous loss change is ΔL_S = αg^T P_S δ + ½α²δ^T P_S H P_S δ. First-order terms are additive, so the **instantaneous interaction is exactly α²·δ_M^T H_ME δ_E**, a cross-Hessian term between trunk and tied-embedding displacements. That makes "gauge phase-locking" testable in about 8 forward passes (P1):
  - If the instantaneous interaction reproduces the sign and magnitude, Law 12m is a static geometric coupling.
  - If it does not, Law 12m is a dynamical effect, and the gauge story needs a real derivation.
- **Prior art**:
  - **Hare & Tortoise** (`lee2024slow`): periodic full reset of all parameters to the slow weights, i.e. PR-84d. The distinction holds.
  - **AMUSE** (`kim2026amuse`, arXiv:2605.22432) is **much closer than the package admits**. (i) It explicitly analyzes Muon through a river-valley lens: Muon accelerates progress along the river and amplifies valley-wall oscillation, which is Pillar A's canyon-wall mechanism. (ii) It evaluates gradients at an interpolation between the fast and averaged sequences, which is a continuous analogue of fractional snapping. (iii) It uses a *time-varying* interpolation coefficient that starts near the fast sequence and moves toward the average, which is Law 12l's early-harm / late-benefit pattern.
  - **Wen et al. 2024** (`wen2024understanding`, river-valley WSD) is in the `.bib` but not cited for §6.14. It should be the primary `Tier 3` credit for "high-LR iterate oscillates across hill directions while progress accumulates along the river; decay or averaging reveals it".
  - **What remains distinctive**: substrate-selective α (norms excluded), punctuated discrete pulses rather than continuous interpolation, the disjoint-window diagnostic, and the null ledger. That is `Tier 2`, not `Tier 1`.
  - **PACE** (`au2026training`) and **SF-NorMuon** (`apte2026anytime`) are fine as credited.

### Challenge 3 — 3-arm d12 triangle, Ξ, and Law 12j

- **Ξ ∈ [16, 22] does not unify cleanly.**
  1. The band rests on three operating points (d12 Ξ ≈ 18.8 and 9.4; d16 ≈ 20) and two fitted edges. That violates AGENTS.md §6.2.4 (N_runs ≥ 5 × DOF).
  2. Its discriminating outcome is CORE, where all the relevant differences (−25 pts mean; PR-89's "99% recovery") are inside the 0.004–0.005 jitter (A1).
  3. PR-86 (gap_min = 0.005) sits at Ξ ≈ 13.5 at 196k and ≈ 16.6 averaged over 196k–231k (P_1k ≈ 0.30 mnat/1k). It is the flagship, so the band's lower edge is chosen to admit it.
- **What does stand on deterministic paired NLL**: lowering gap_min improves val_loss at both scales, and 1k ≈ 2k pulses (|Δ| ≤ 0.22 mnat). On d16 the clean gap_min main effect is −2.18 mnat at 190k. On d12 the combined gap_min + 1k-pulse arm gives −3.42 mnat at 72k vs. −0.73 for pulses alone (PR-89), so about −2.7 mnat is attributable to gap_min, inferred across arms. Keep Ξ as a **pre-registered hypothesis**: predict NLL and CORE at a new Ξ before running it, with CORE judged on ≥ 4-eval means with a paired item-level bootstrap (P2).
- **Law 12j inference**: with n = 4 arms the exact permutation p cannot go below 1/24 = 0.042 one-sided (0.083 two-sided), so the normal-theory p = 0.0295 is not meaningful. On the 1.05M split, r = 0.94, p = 0.058 and ρ_s = 0.8 (A1-C). The four points are also four different *treatments* (full snap, fractional snap, cooling, control), not doses of one variable.
- **The mechanism is actually clearer than the narrative.**
  - During solidification the configs set `ema_action_sync_power = 0` and `ema_shadow_decay = 0.996` (τ = 250). After 1k steps, 98.2% of the EMA weight therefore sits on cooldown iterates, so ΔNLL ≈ L(cooled live) − L(long-τ EMA at 190k).
  - The fitted slope of 0.22 means **the 1k cooldown removes about 78% of the live thermal excess**. The intercept (+1.0 to +1.6 mnat at gap₀ = 0) is the cost of replacing the τ ≈ 833 average with a τ = 250 average of re-heated iterates. The full-snap arm re-heated to gap = 5.2 mnat by 190.5k.
  - "W_live moves only about 0.1 Frobenius units (70× less than the wall displacement)" is a **non sequitur**: the thermal loss sits in stiff directions, which relax quickly with small Frobenius motion. That is exactly what the 78% quench shows.
- **Suggested rename**: *"Law 12j — short-τ cooldowns forfeit long-EMA averaging. The shortfall grows with the live–EMA thermal gap at cooldown onset; a 1k cooldown removes about 78% of it."* This is the mirror image of Law 12i, and the two should be presented together.

### Challenge 4 — "Lie-Trotter" terminology and Xiao & Li

- **Terminology**: alternating residual Attn and FFN sub-steps is a first-order Lie–Trotter splitting of dx/dt = A(x) + F(x). This framing is published: **Lu et al. 2019** ("Understanding and Improving Transformer From a Multi-Particle Dynamic System Point of View", arXiv:1906.02762, Macaron Net / Strang splitting). It must be credited as `Tier 3`.
- **PR-69 is not a test of a splitting invariant.** Dropping A from pass 3 integrates a *different* vector field (F alone) over that interval. The striking empirical fact is that adding six FFN-only applications is **worse than not adding them at all** (+138 mnat vs. K = 2 PR-57).
  - Because the deficit is already +190 mnat at step 250 (vs. both K = 2 and K = 3), an **initialization or optimization confound** (six extra un-gated residual increments with fresh `ffn_loop_norms`) is at least as likely as "subspace collision".
  - Controls needed before naming a mechanism: zero-init or gated FFN-only outputs (start as identity), or FFN-only passes with untied FFN weights.
  - Suggested Paper D phrasing: *"Interleaving matters: FFN-only recursion is harmful even relative to no recursion."* Call it "interleaved contextual transport" only as a hypothesis.
  - The gain-profile regularity (attention gain peaks at pass 2, FFN gain monotone) replicates across three scales and is a fair `Tier 2` descriptive observation.
- **Law 14e**:
  1. **Stable rank** ‖W‖_F²/σ₁² is governed by the top singular value, whereas Xiao & Li predict **pruning of weak tail directions**. Use tail-sensitive measures (entropy effective rank, Gavish–Donoho count, energy above the MP bulk edge).
  2. Matched pairs are not invariant but show a **small monotone decrease with K in 3/3 cases**: d12 at 60k K = 2 → 3 by −0.6%; d12 at 24k K = 3 → 4 by −1.3%; d16 at 24k K = 2 → 3 by −1.7%. That is the Xiao–Li direction, at small magnitude. The K = 1 point (PR-75) is confounded by schedule and by action (S_M = 240 vs. 124–129).
  3. **Broken assumptions**: the theorem is for gradient descent on linear in-context regression. Here the most consequential violation is **Polar-Express msign**, which flattens every update's singular spectrum to about 1 and is a strong *rank-preserving* prior. Untied per-pass RMSNorm, RoPE attention and ReLU² nonlinearity come next.
  - **Reframe** as *"Under spectrally-flattened (Muon) updates, the looping-induced tail pruning predicted for linear GD is at most a ≤ 2% stable-rank effect."* That is a boundary-of-applicability observation, not a refutation.
  - Fix the arXiv ID in `outputs/03`.

### Challenge 5 — Law 14f and BoolQ leverage

- **The premise is wrong.** CORE BoolQ is **10-shot** multiple-choice with delimiter `"\nAnswer: "`, centered on a **62% majority** baseline, not 0-shot. All the models sit near coin-flip accuracy (48–60%), so centered BoolQ mostly reads out **yes/no prior bias** (−0.63 ≈ always "no").
- **The d16 leg fails on the package's own data.** K = 2 BOS-fixed BoolQ wanders from −0.158 to **−0.351** within PR-70 (A5), so K = 3's −0.347 is inside K = 2's range. The −0.084 comparator is K = 2's best checkpoint.
- **The d12 leg is suggestive**: K = 4 sits at −0.400 and −0.379 at 18k and 24k, below every K = 3 value, but n = 2.
- **The logit-lens evidence is a single prompt.** It is 0-shot, uses "Answer:" without the trailing space, and its "echo" metric counts the generic token " The". It cannot carry a mechanism claim.
- **21-ex-BoolQ CORE moves in opposite directions**: −0.011 on d12 K = 3 → 4, +0.011 on d16 K = 2 → 3. Both are about 2σ of jitter.
- **Recommendations**:
  1. Restrict Law 14f to the robust result: **iso-GPU-wall-clock sub-optimality of K beyond 3 (d12) and beyond 2 (d16)** (−16.9 and −30.9 mnat). Frame it as a compute-optimal-K statement, not an "attractor ceiling". At iso-step, deeper K kept improving val_bpb.
  2. Report CORE with and without BoolQ, plus the median-task CORE.
  3. Run a contextual-calibration BoolQ re-score (Zhao et al. 2021): mean P(yes)/P(no) shift, and accuracy at a calibrated threshold. This tests whether the "collapse" is pure label bias (P2).

### Challenge 6 — Law 13b presentation

- **"Algebraically identical to Kaplan Eq. 1.5" is false as stated.** Matching terms gives β = α_D and p = 1/α_D, so Kaplan's form is the **β·p = 1 submanifold** of L_p at E_∞ = 0, and L_p has one extra DOF. The fitted E_∞ = 0 surface has p = 3.88, β = 0.172, so p·β = 0.667 ≠ 1: it is *not* Kaplan's law. Correct wording: *"L_p generalizes Kaplan Eq. (1.5) (recovered at E_∞ = 0, βp = 1) and Chinchilla (p = 1)."*
- **Cleanest presentation**:
  - (i) **Model-free result first**: under self-thermostatted, nearly equal LR and equal incremental action, the d12 − d16 NLL gap grows with log D. Report the slope over 24k–60k (≈ 16.7 mnat per e-fold of D) rather than "+45.6% vs. 6k", which depends on the baseline chosen. Note that Kaplan (2020) already established non-separability; the contribution is removing the schedule confound (Porian et al. 2024).
  - (ii) **The L_p fit as in-span phenomenology only.** p ∈ [1.70, 3.88] is not identified (it trades off against E_∞ and β), but **p = 1 is rejected in-span** under every E_∞ and holdout.
  - (iii) **PR-76 OOS**: the +26 mnat miss is an out-of-sample *falsification* of the surface. The Law 12h explanation stays a hypothesis until a refit that excludes < 24k points is re-extrapolated (CPU-only).

### Challenge 7 — §6.13.4 sample size

- **Rename to "Tail-Overconfidence Calibration Effect (exploratory)".** Reasons beyond power:
  1. **Bucket validity**: by my reading of the 16 Bucket-1A tokens, at least 10 are legitimate continuations ("rockets", "Great Attract[er]" is the correct spelling, "[v]matrix", "[ I]onian", "farmer's [ stall]", "[(]Optional)", …). Only a few are true typos (wig[lers], Bortez[em]ib). The bucket measures a low-precision filter. "Rejected tokens help" largely means "most flagged tokens weren't noise".
  2. **Multiplicity**: four buckets were tested, and only 1A reaches bootstrap p < 0.05 (Bonferroni-adjusted 0.06). Wilcoxon p = 0.051; sign test p = 0.21.
  3. **Estimator caveat**: if u_Muon(z_i) is msign of the single-token gradient (rank ≤ K), it discards the token's gradient magnitude, and it is *not* the token's marginal effect on msign of the batch momentum, because the polar map is nonlinear. The script that computes it was not included in the package. Ship it, and add (a) the JVP of the polar factor at the actual batch momentum and (b) a magnitude-preserving SGD influence for comparison.
  4. **Null**: the expected influence of a random training token on a same-distribution reference is not zero. Add a random-token control bucket.
- **Sample size**: the observed d ≈ 0.136/0.241 = 0.56 needs n ≈ 25 per bucket for 80% power at α = 0.05, about 45 at α = 0.005 (multiplicity), and about 52 for the sign test at p₁ = 0.69. **n ≥ 100 per bucket with blinded typo/legit labels** (P4) is therefore adequate.

---

## 4. Additional Findings Outside the Seven Challenges

1. **The ReLU² X-ray (§2.2) needs a perturbation null.** Two of its headline statistics are near-automatic under *any* perturbation of the same size: units near zero flip sign and strong units do not (12.22% vs. 0.00%), and low-margin tokens flip argmax 31.8× more often than certain ones. Halving the perturbation (α = 0.5) halves the flips, as it would for any perturbation. Per-bucket NLL gains track the global gain (PR-84b: ALL −2.36, knife-edge −2.83, open −2.92 mnat), so there is no selectivity beyond the overall improvement. PR-84d's "entropy collapse" on open contexts is −0.0105 nats while that bucket's NLL *improved* by 1.45 mnat, which is mild sharpening, not over-commitment. LoopGain = NLL_P1 − NLL_P2 uses an untrained pass-1 logit lens, so 18–36 mnat shifts in it are hard to interpret. Requested: P3 (isotropic matched-norm perturbation null).
2. **Law 16 (PR-71)**: the deficit peaks at +361 mnat at step 750 and has closed to +167 by 6k and is still closing (A5). That shape fits optimization or LR-transfer at d = 640 (Muon and Carnot tuned at d = 512) better than a capacity ceiling. A width-matched test is needed (e.g. d = 512, 6L × 4 vs. 8L × 3, same 2D params) before calling it a Law. PR-57 (also 14L_eff, d = 512) is only +11 mnat, so L_eff is not the driver.
3. **"1.76× super-additive synergy"**: −122.6/−69.9 = 1.75 is the ratio to *architecture alone*. Against the sum of parts it is −122.6/(−69.9 + 17.1) = 2.32 un-solidified, or −122.6/(−69.9 − 22.7) = 1.32 solidified. Report the interaction in mnats with the solidification state stated, and confirm that PR-53 → PR-55 (v4.4 → v4.5) changed only `tikhonov_gate`.
4. **Law 12i**: Hägele et al. 2024 (`hagele2024scaling`) found weight averaging only *partly* replaces a cooldown at constant LR. Here Carnot has already cooled the LR about 30×, which is why the residual is ≤ 0.3 mnat. State that boundary condition. The (τ_μ/τ_eff) linear-response formula takes momentum time as the correlation time, but A4 shows the fluctuation spectrum is broad, so present the 0.41 mnat as an order-of-magnitude bound.
5. **Law 12l**: the early windows use T = 4k (late ones 2k), and the early c2 values are about 0 (+0.0022, +0.0065) rather than clearly positive. Early c1 is *negative* (−0.10, −0.05). The +13.9 mnat drag is better explained by the standard reason averaging hurts early (the EMA lags fast descent: Sanyal et al. 2024; Kaddour 2022; AMUSE's schedule) than by a sign inversion. `Tier 3`.

---

## 5. Camera-Ready Edit List

**`docs/OPTIMIZER_LAWS_AND_DYNAMICS.md`**
- **§6.14 (L975–L1000)**:
  - Add the A3 null ledger (WD ≈ 1%, elastic pull ≈ 5%, curvature ≈ 1%, tangential ≈ 99.9%) and the A4 multi-lag result (c1 ≈ −0.08 at both 2k and 4k, so broad-spectrum anti-persistence with H ≈ 0.44; embed persistent at 4k).
  - Delete "ALL_MUON below +0.5238 corroborates", or replace it with "the overlap statistic is jointly reproduced by the same one-parameter OU fit".
  - Replace per-matrix p-values with window × run replication counts.
  - Label the 180k→184k window as a post-resume transient.
  - Replace "ballistic norms" with the final-norm-servo / anti-persistent-loop-norm wording (§3, Challenge 1).
  - Credit `wen2024understanding` and `kim2026amuse` for the river-valley / valley-wall mechanism.
- **Law 12j**: rename (§3, Challenge 3), remove the Frobenius "70×" argument, reconcile the three fit versions, and report the exact-permutation bound and the 1.05M-split numbers.
- **Law 12k**: separate the NLL result (confirmed) from the Ξ band (hypothesis). Strike the "−25 CORE pts trade".
- **Law 12m**: strike "6.85× / 85.4%". Report ΔM and ΔE as null and Δboth as −0.7 to −0.9 mnat over 187k–190k. State that 196k has no control cell. Add the cross-Hessian formulation and P1.
- **Law 14d**: credit Lu et al. 2019. Restate PR-69 as "FFN-only recursion worse than none" with the initialization confound noted.
- **Law 14e**: "≤ 2% stable-rank decrease with K (3/3 pairs)", a tail-metric caveat, and the reframing to a boundary-of-applicability observation.
- **Law 14f (L956–L962)**: restrict to iso-wall-clock compute-optimal K. Move BoolQ to a footnote with the 10-shot / 62%-baseline and within-run-range caveats.
- **§6.13.4**: Theorem → Effect (exploratory). Fix the p-value and CI inconsistencies and the bucket-1C label.

**`ARCHITECTURE.md` §7.5–§8.3 (L200–L284)**: the same Law 14d/14e/14f/16 rewording. Mark Law 16 "exploratory, width-confounded" and correct PR-71 L_eff to 14.

**`paper/NOVELTY_AND_PRIOR_ART.md`**
- L182 and L198: replace "+0.423" with the disjoint-window framing.
- §5.2 / L215 / L245:
  - Pillar A disjoint-window anti-persistence: **Tier 2** (diagnostic and null ledger); mechanism **Tier 3** (`wen2024understanding`, `kim2026amuse`).
  - Multi-hop ReLU² bifurcation: **Exploratory** pending P3.
  - Law 12m: **Exploratory** pending P1.
  - Law 14d: **Tier 2** (add `lu2019understanding`, arXiv:1906.02762, to `.bib`).
  - Law 14e: **Tier 2 boundary note**.
  - Law 13b model-free: **Tier 2 method / Tier 3 phenomenon**.
  - §6.13.4: **Exploratory**.

**`docs/EXECUTIVE_SUMMARY.md` L181**: fix "+0.423". Replace "CORE > GPT-2 Medium" with "CORE ≈ GPT-2 Medium (within ±0.005 eval noise)" wherever Δ < 0.01.

**Review package**
- `outputs/03` L63: arXiv ID.
- `outputs/04` §3: PR-71 L_eff = 14.
- `outputs/07`: reconcile p = 0.0145 vs. 0.0165, and Bucket 1C "p_bs".
- Spot-check script: use BOS-fixed d16 K = 2 values; 183 vs. 179 points; note the archive-access requirement.

---

## 6. Prioritized Follow-Up Probes (for the Orchestrator GPU Broker; none blocks this review)

| ID | Probe | Cost | Decides |
|---|---|---|---|
| **P1** | Instantaneous snap geometry on the 184k anchor and on the PR-84a 190k full-state checkpoint. Evaluate 2.1M-token val NLL at W_live + P_S·0.5δ for S ∈ {∅, M, E, N, M+E, M+E+N}, plus `final_norm`-only and `inner_loop_norms`-only full snaps. | ~8–10 forward evals, minutes | Whether Law 12m is a static cross-Hessian (δ_M^T H_ME δ_E) or a dynamical effect; the instantaneous cost of norm snapping (A3 predicts ≈ 0.3 mnat for `final_norm`). |
| **P2** | Re-run CORE with **per-item** correctness logging for PR-91/92/85b at 196k, PR-88a/88b/89 at 72k, PR-65 (BOS-fixed)/PR-82 at 24k and PR-78/80 at 24k. Compute paired item-bootstrap CIs, plus a contextual-calibration BoolQ re-score. | ~10 × 80 s | Which CORE claims survive. Whether the BoolQ "collapse" is pure label bias. |
| **P3** | ReLU² X-ray null: isotropic random perturbation with per-matrix Frobenius norm equal to ‖δW‖, on the same 65,536 tokens. | minutes | Whether "selective multi-hop bifurcation" exceeds a generic-perturbation baseline. |
| **P4** | Counterfactual influence with n ≥ 100 per bucket, a random-token control bucket, blinded typo/legit labels, and a batch-marginal (JVP-of-polar-factor) influence alongside per-token msign. | ~1 GPU-hour | §6.13.4 elevation. |
| **P5** (training slot) | N-isolation arm (0.5, 0.5, **0.5**), 1k cadence, gap_min 0.0075, 184k → 190k, vs. PR-85b. Optionally a width-matched Law 16 arm. | 6k steps | Whether α_N = 0 matters at all. Law 16. |

**CPU-only (anyone)**
- Keep `save_every = 1000` archives for one control window (e.g. in PR-86 or a future control) so c1(T) can be measured at T ∈ {1k, 2k, 4k, 8k}. That is the decisive test of the scale-free (H ≈ 0.44) picture.
- Refit Law 13b excluding steps < 24k and re-extrapolate to PR-76.

---

## 7. Bottom Line for Paper D

- **Lead with**:
  1. The disjoint-window anti-persistence diagnostic, with the null ledger and the multi-lag scale-free result. This is a clean, reproducible measurement that explains *why* EMA and fractional condensation help Muon, credited to the river-valley literature for the mechanism.
  2. The paired-NLL gains from un-clamping and 1k/2k pulses.
  3. Iso-wall-clock compute-optimal K.
  4. Schedule-free iso-action non-separability.
- **Demote to exploratory until P1–P4 land**:
  - the multi-hop ReLU² bifurcation
  - the Law 12m gauge synergy ratio
  - the Ξ band
  - the BoolQ prompt-echo mechanism
  - Law 16
  - the §6.13.4 "theorem"
- **Global rule**: no CORE-based claim from a single-checkpoint difference below about 0.012, and no ratio whose denominator is within noise.
