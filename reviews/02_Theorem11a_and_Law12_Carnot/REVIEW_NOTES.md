# REVIEW_NOTES — Package `02_Theorem11a_and_Law12_Carnot` (Paper A core)

*Independent cross-model reviewer (Claude Opus 5.5, Antigravity conversation `d9cb3c05-340f-4742-87e6-4362c9676775`).*
*Reviewed at `HEAD = af69da8`, whose package content is the same as the `e25fdb6` manifest. All commands ran CPU-only (`CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1`). No git state changed. No GPU requests were needed.*
*Reviewer scratch scripts and raw outputs (copy them into `outputs/` if you want them in the pack):*
`/home/th/.gemini/antigravity/brain/d9cb3c05-340f-4742-87e6-4362c9676775/scratch/`
- `r1_carnot_metrics_audit.py` → `r1_out.txt` — noise floor, controller dynamics, monitor parity, `PR-10` vs `PR-08`, `PR-11` vs `PR-12`
- `r2_polar_whitening_sim.py` → `r2_out.txt` — orthogonalization whitening and `V²(100/250)` under the exact calibration update
- `r3_mp_spike_audit.py` → `r3_out.txt` — Gavish–Donoho spike/bulk split on 9 `best.pt` checkpoints (22 s, mmap)
- `r4_tstar_decomposition.py` → `r4_out_pr11_512.txt` — `T*` decomposition: domain vs. generalization vs. dropout

---

## (a) Executive Area-Chair Verdict on Paper A

**Recommendation: major revision. In its current framing I would rate it weak reject at NeurIPS/ICML. It could become a solid accept after a reframing plus about 4–6 GPU-days of controls.**

**What is real and strong**
1. The engineering result:
   - A horizon-free, unquenched, closed-loop schedule (Homeostatic cap + Carnot + Moving-Belay EMA) reaches `1.3154 VAL / 1.3029 TEST` on a 60M model in a single trajectory, with honest held-out `TEST` reporting.
   - The flagship gaps are 0.03–0.06 nats against the in-house quenched baselines. That is ≈10× the noise floor I measured (≈±0.005 nats, see C.3).
2. The pre-registration discipline (Git-timestamped `[PRE-REG]` / `[OUTCOME]`) is unusually good, and the falsifications are preserved.
3. The `train_monitor` code path is correctly implemented. I traced it: it leaks no gradient, and the controller never reads `VAL`.

**What does not survive adversarial scrutiny as currently claimed**
1. **Theorem 11a is mathematically correct but neither Tier-1 nor "quantitatively matched".**
   - The AR(2) bounce law and the 3-pole contour law are exact for linear SDEs (I re-derived both, see B.1–B.2).
   - The "0.695→0.916 match" is a one-parameter inversion, not a prediction.
   - The "four-decimal 0.03 % match" at τ=250 comes from offsetting neglected effects. The same experiment misses by ≈17 % at τ=100.
   - The "gauge" attribution is unidentified: any near-flat Hessian-bulk mode gives the same V².
   - The claimed "Polar Express whitening" is refuted by simulation: exact orthogonalization moves V² by < 1 % (B.2b).
   - The negative bounce covariance is exactly the signal Pflug's (1983) stationarity diagnostic exploits. That literature is not cited.
2. **The `PR-12` "Moving-Belay Duality" is not established.** Four separate problems:
   - The `-0.0044`-nat effect sits inside the hardware-nondeterminism envelope (±0.005) and is confounded with GPU type (4090 vs 5090).
   - `+0.24` BLEU and `+3.5` probe items (of 37) have no significance test. Even best case, exact McNemar gives p ≥ 0.125.
   - The pre-registered mechanism (larger gap → premature throttling) is directly falsified by the telemetry: gaps and `c_k` are indistinguishable.
   - The post-hoc Lie-group chord-shrinkage explanation is quantitatively short by about 4–5 orders of magnitude at the paper's own learning rates (C.5).
3. **The "Law-8 exact gauge cancellation" is half right.**
   - The MLE stationarity `T*_train = 1` holds, but only in train mode (dropout on). My CPU probe on `PR-11` `best.pt` confirms this: `T*` = 0.995 on trained pairs with dropout on.
   - Switching dropout off at evaluation already pushes `T*` to 1.046 on the same trained pairs. That is ≈ 75 % of the `T*` excess, with generalization contributing ≈ 25 % and domain shift ≈ 0. It is not an `‖E‖`-gauge effect (C.6).
   - The invariance is also not an exact network symmetry, because `E` is tied to the input embeddings.
4. **"Stable Rank crush" narratives are an artifact of the metric.**
   - Across all 13 checkpoints, `SRank ≈ ‖W‖²_F / (108 · SpecMax²)` to ±7 %.
   - Gavish–Donoho spike counts show that the W≤300 Carnot runs keep **5–7× more** resolved singular directions than `s5_fast_adamw` / `tempered_200k` (36–49 vs 6.7–6.9 per matrix). What they lose is bulk energy (C.4).
5. **Statistics and baselines.**
   - Everything is single-seed. No BLEU significance testing.
   - No external matched-compute baselines (tuned WSD, Schedule-Free, passive-EMA/BEMA, Muon-Hyperball).
   - "0.00 bits of VAL" is overstated: `VAL` still selects `best.pt`, and it chose the controller hyperparameters (`progress_scale`, knee, `E_cap = 300` from `VAL` `T*`) over `PR-05..08`.

**Suggested reframe for Paper A.** Lead with the controller and cap as an empirical method, backed by seeds, baselines and significance. Present Theorem 11a as a linear-response proposition that explains why the two simplest feedback signals fail; it should be motivation, not the headline. Demote `PR-12` and Law 8 to "hypotheses for future work" until they are replicated.

---

## (b) Mathematical & Control-Theory Audit

### B.1 Theorem 11a.1 — AR(2) Hessian bounce: algebra VERIFIED, interpretation over-stated

**Independent re-derivation.** Heavy-ball on `L = ½hw²` with `g_t = hw_t + ξ_t`. Stationarity of `E[w²]` gives `E[w_t b_t] = αE[b²]/2`, hence `E[b_{t-1} w_t] = −αE[b²]/2`.

Expanding `b_t = μb_{t-1} + hw_t + ξ_t` gives `αE[b²](1+μ) = 2hE[w²]`. Therefore:
- `E[b_{t-1}g_t] = −hαE[b²]/2 = −h²E[w²]/(1+μ)` ✓
- `(1−μ²)E[b²] = σ² + h²E[w²](1−μ)/(1+μ)` ✓
- Eliminating σ² gives `E[b²]/E[v] = (1−μ²)/(1−μ²+μαh)` ✓

The numbers 0.6918 and 0.9099 check out.

**Over-statements**
1. **The match is an inversion, not a prediction.** `αh` (0.018 → 0.004) was chosen to reproduce 0.695 → 0.916. It only becomes a test if `αh` is measured independently, e.g. Hessian-vector products along `B_{t-1}`, or a Rayleigh quotient of `H` on the momentum direction at the same checkpoints. *(Action P1-6.)*
2. **Linear vs. orthogonalized Muon.** The package's own 32×32 orthogonalized simulation gives a median of 0.985, far closer to 1 than the live 0.695–0.916. The heavy-ball law explains the sign. The magnitude needs Polar-Express + Tikhonov + NorMuon physics.
3. **Can a universal baseline shift rescue the gate? No, and the reason is sharper than heterogeneity.** In the noise-only regime the ratio is a function of `μα_eff h/(1−μ²)`, not of the SNR. Gating on `ratio/c − 1` with a fixed `c < 1` closes a negative-feedback loop whose fixed point is `μα_eff h_eff/(1−μ²) = 1/c − 1`, i.e. `α_eff ∝ 1/h_eff`. That turns the gate into a **curvature-normalized constant step-size servo**: σ² never enters the setpoint, so the gate cannot anneal noise. Heterogeneous, time-varying `h_i(t)` then make a fixed `c` ill-posed on top.
4. **Missing prior art.** This negative inner product is exactly the stationarity signal of **Pflug (1983)**. Its known unreliability is analysed in **Pesme, Dieuleveut & Flammarion (ICML 2020)**. Theorem 11a.1 should be positioned as "the gradient-SNR gate is the mirror image of Pflug's diagnostic". As a standalone obstruction it is Tier 3 at best.

### B.2 Theorem 11a.2 — 3-pole master contour law: algebra VERIFIED, empirical match NOT robust

**Independent re-derivation.**
- `X̃ = αX/(s+α)` gives `X = σN(s+α)/P(s)` with `P = s² + (α+γ_w+γ_t)s + αγ_w`.
- `X − X̃ = σNs/P`, and `X̃ − X̃_s = ασNs/((s+α)P)`.
- The degree-2 James–Nichols–Phillips formula gives `D = σ²/(2b₁)`. This stays valid at `b₀ = 0`, where `s/P = 1/(s+b₁)`.
- The degree-3 formula gives `N = 1/(2(a₁a₂−a₀))` with `a₁a₂−a₀ = b₁(b₀+αb₁+α²)` ✓.
- Hence `N/D = 1/(2+2γ_wτ+γ_tτ)` ✓. The numbers 0.405680, 0.4348 and 0.3846 check out.

**Consequences**
1. **Erratum.** The monograph's §6.4 formula `1/(2(1+γτ))` is the `γ_t = 0` special case. Feeding it `γ_tether·τ = 0.30` was a mis-application. Please append an erratum to §6.4 rather than rewriting it.
2. **The "0.03 % match" is not robust.**
   - It matches one of three live checkpoints; the other two (0.3955 / 0.3954) are 2.5 % lower.
   - The matched quantity is the *stationary, white-noise* limit. The experiment is a finite T=800 window (white-noise prediction 0.3875) driven by μ=0.97 Nesterov momentum (linear prediction 0.4509). The agreement comes from offsetting neglected effects.
   - In the same experiment at τ=100, the white-noise discrete model predicts 0.4265 (finite) / 0.4345 (stationary), while live gives 0.5045–0.5094: a miss of 15–19 %.
   - Report V² as "bracketed by the white-noise and μ-colored linear models", not as a four-decimal match.
3. **Gauge symmetry is not identified.**
   - Nothing in the SDE requires a symmetry orbit: any mode with `ηhτ ≪ 1` gives the same V². The Hessian bulk near zero is well documented (Sagun 2017; Ghorbani 2019; Papyan 2019).
   - For an exactly invariant loss, the stochastic gradient has *zero* component along the orbit. Motion along exact gauge orbits therefore comes only from second-order geometry (orbit curvature, discrete steps) and from normalization/WD conservation-law breaking (**Kunin et al., ICLR 2021**, *Neural Mechanics*; **Li, Lyu & Arora, NeurIPS 2020**). Writing `σ dB` along the gauge manifold is phenomenological.
   - To claim "gauge diffusion", project `W − W̃` onto head-wise gauge tangents (for each head, solve `min_Ω ‖ΔQ − QΩ‖² + ‖ΔK − KΩ‖²` with skew Ω, and similarly for V/O and SwiGLU rescalings). Report the explained fraction. This requires saving live weights; checkpoints currently store only the shadow `model_state_dict`. *(Action P1-7.)*
4. **Why does Polar Express "whiten" μ=0.97 coloration?** It does not, at least not enough to matter (B.2b). The explanation needs replacing.

### B.2b Polar whitening simulation (`r2_polar_whitening_sim.py`)

**Setup.** 64×64 matrices, 96 trials, i.i.d. Gaussian gradients on a flat mode. Exact `calibrate_neo_v2_5090.py` update: Nesterov μ=0.97, lr 0.015, wd 0.022, pull 0.08 toward `sh250`. The update map is one of: linear, exact polar (`UVᵀ`), or the Tikhonov-gated polar with τ = 1.5/√64.

| Update map | T=800 V²(100) | T=800 V²(250) | Stationary V²(100) | Stationary V²(250) | Lag-1 corr of update |
| :--- | :---: | :---: | :---: | :---: | :---: |
| linear | 0.5542 | 0.4530 | 0.5609 | 0.4611 | 0.869 |
| exact polar | 0.5486 | 0.4491 | 0.5547 | 0.4578 | 0.742 |
| Tikhonov polar (τ=0.1875) | 0.5534 | 0.4512 | 0.5600 | 0.4604 | 0.865 |
| *live RTX 5090* | *0.5045–0.5094* | *0.3954–0.4058* | | | |

**Findings**
- Orthogonalization does decorrelate. The lag-1 correlation drops 0.869 → 0.742, the matrix analogue of the Van Vleck arcsine law for clipped noise.
- But that **moves V² by < 1 %** (0.4530 → 0.4491), against the 0.065 gap between the colored model and the white-noise prediction (0.3875).
- The gated version, which is what actually runs, is almost linear at this τ.
- **"Polar Express whitens the μ=0.97 coloration" is therefore refuted** as the explanation for live V²(250) ≈ 0.40.

**Most parsimonious alternative.** The measured `W − W̃` is a mixture of flat and *curved* (OU-confined) modes. Confinement lowers V² toward the point-OU value (0.3846), which is consistent with live values sitting between point-OU and the colored flat-mode prediction. That again argues against attributing the floor specifically to gauge diffusion. Testable by projecting `W − W̃` onto the Hessian top-k and bulk subspaces.

### B.3 Law 12b — Carnot stability: log-linear analysis correct only as a static limit; empirically stable

1. **The static limit is correct.** With `Δ = Ac^p`, `e_{k+1} = (1−γp)e_k`.
2. **What it misses: measurement delay.** The gap at eval `k` reflects `c` over roughly the last `τ_ema = 667` steps plus the orbit relaxation time.
   - With a one-interval delay the loop becomes `z² − z + γp = 0`: stable for `γp < 1` (`p < 2.86`), but complex/underdamped once `γp > 1/4` (`p > 0.71`).
   - So "overdamped" holds only above the knee (`p_eff ≈ 0.39–0.62`). Below the knee, with `p ∈ [1, 2]`, expect damped ringing, not monotone convergence.
3. **What it misses: target–plant coupling.**
   - `Δ*(c) = 0.006 + 3.5·prog(c)` changes the effective loop gain to `p − ε_prog`, with `ε_prog = ∂logΔ*/∂logc`.
   - In the ballistic phase `prog ∝ c` and `3.5·prog ≫ 0.006`, so `ε_prog ≈ 1 > p_above`. That is **local positive feedback**, and it explains the telemetry: `c` pins at `1/knee = 4.545` and `Δ*` pins at `gap_max = 0.08` from 1k to ≈13k (`r1_out.txt` §B).
   - Negative feedback only takes over once progress stops depending on `c`.
4. **In-vivo evidence (`r1_out.txt` §B)**

   | Run | Slew-clamp hits (evals) | Target pinned at max / min | Lag-1 autocorr of `log(gap/target)` | Median \|tracking error\| late |
   | :--- | :---: | :---: | :---: | :---: |
   | `PR-05` E1 | 2.8 % | 4.4 % / 13.3 % | +0.10 | 0.117 |
   | `PR-08` | 1.0 % | 11.1 % / 0 % | +0.29 | 0.123 |
   | `PR-10` | 1.7 % | 18.6 % / 0 % | +0.27 | 0.187 |
   | `PR-11` | 1.2 % | 4.4 % / 12.4 % | +0.03 (late −0.04) | 0.145 |
   | `PR-12` | 1.7 % | 18.6 % / 1.7 % | +0.29 | 0.147 |

   - White measurement noise around a fixed setpoint would give `AC1 = −γp/2 < 0`.
   - The observed AC1 ≥ 0 indicates the loop is lagging a drifting setpoint. There is **no evidence of a limit cycle**, but there is ±12–19 % gap jitter, which feeds back into roughly ±5 %/eval multiplicative jitter of `c`.
   - The claimed band λ ∈ [0.30, 0.65] has not been validated in vivo: `p` was fitted from 300-step surfaces started from other states. *(Action P1-9: ±20 % step tests in `c` at 40k / 120k, then fit an ARX model.)*
5. **Secular-lag compensation (Challenge 2.2).**
   - Write `r = τ/1000 = 0.667`. Uncompensated with `α' = 3.5 − r = 2.833` and compensated `(0.006 + 3.5P)/(Δ_m + rP)` have identical fixed points whenever no clamp is active.
   - Away from equilibrium the compensated loop's gain on `Δ_m` is reduced by the factor `Δ_m/Δ̂`.
   - The clamps genuinely differ. The compensated form gets a progress-dependent ceiling `0.08 − rP` (non-monotone in `P`) and floor `0.006 − rP`. The shifted form has fixed `[0.006, 0.08]`.
   - They diverge only for `P ≳ 0.021/1k` (s ≲ 13–15k). There `c` is pinned at `c_max` anyway, and the negative early gap (−0.138 at 1k) is masked by warmup and `c_max`.
   - Conclusion: absorbed into `progress_scale` to first order, with no practical consequence in `v3`.

### B.4 Order of the `Arm E2` +0.0306-nat shadow penalty (Challenge 4.1)

1. **Order counting.** For an orbit with covariance Σ ∝ η, take mode `i` with relaxation rate `κ_i = ηh_i`. The EMA (rate `α = 1/τ`) leaves a residual variance fraction `α/(α+κ_i) = 1/(1+κ_iτ)`.
   - Thermal gap (live − shadow): `Σ E_i κ_iτ/(1+κ_iτ)`.
   - Shadow excess over the quench: `Σ E_i/(1+κ_iτ)`.
   - Both are **first order in η**. The `(1−β)/(1+β) = 10⁻³` attenuation in the monograph (§6.4 L597) holds only for modes that decorrelate within about one step. For slow functional modes (`κτ ≲ 1`) the EMA removes ≤50 %, so "99.9 % of the thermal cloud stripped" is wrong for exactly the modes that matter.
2. **Third-order valley skewness** shifts the stationary mean by `δ = −½H⁻¹∇³L[Σ] = O(η)`. That costs `½δᵀHδ = O(η²)` at a minimum, or `O(η)·‖g‖` while still descending (the implicit-regularization drift of Barrett & Dherin 2021 and Smith et al. 2021).
3. **Softmax Jensen convexity is not a separate mechanism.** The log-partition's second cumulant *is* the Gauss–Newton `H`, and its third cumulant is part of `∇³L`.
4. **The data fit the first-order mechanism.**
   - `ΔL_shadow(E2 − E1) = +0.0306` against `Δgap = 0.0434 − 0.0135 = +0.0299`, a ratio of 1.02.
   - The slow-mode model reproduces this with an energy-weighted median `κτ ≈ 1`; no third-order effect is needed.
   - Caveat: E1 and E2 have different schedule histories (integrated action), so this is consistent but not identified.
5. **Two cheap decisive probes** *(Action P1-8)*, resuming a 60k checkpoint for about 3k steps each:
   - (i) Sweep `τ_ema` at fixed open-loop LR. The residual-variance penalty falls as `Σ 1/(1+κτ)`; the skew mean-shift is τ-invariant, because the EMA preserves the mean.
   - (ii) Scale η by 2× at fixed τ. The residual-variance penalty is linear in η; the skew penalty is quadratic.

### B.5 Law 12b ↔ Law 13 boundary (Challenge 4.2)

`S_Muon` is collinear with the Muon norm cap and with bulk spectral energy across the 4–10 checkpoints:
- Bulk energy (from C.4): `tempered_200k` 234k and `neocortex_350k` 366k, versus Carnot 62–67k.
- The monograph itself concedes `L_sat` is set by `W ≤ 300`.

The 56-probe ordering therefore cannot separate "plastic action" from "long-tail capacity stored below the spike threshold". `PR-15` (same cap, more Muon action, +8 pp) is suggestive, but it is again single-seed with no significance test. To identify Law 13 you need a W-cap sweep at fixed `S_Muon`, and an `S_Muon` sweep at fixed cap *(Action P1-11)*.

---

## (c) Audit of `PR-03`–`PR-12` and Resolution of Challenges 1–6

### C.1 Pre-registration integrity

- **Ordering is plausible but cannot be checked independently.** The `PRE-REG` SHAs precede their outcome commits. However, `metrics.jsonl` rows and `config.yaml` carry no wall-clock time or git SHA, so a reviewer cannot confirm launch-after-commit. *(Action P2-13: log `git rev-parse HEAD` and `time.time()` in every row.)*
- **Verdict hygiene.** Several crisp, pre-registered falsification thresholds were exceeded and then relabeled `PARTIAL`:

  | Run | Pre-registered threshold | Observed | Strict verdict |
  | :--- | :--- | :--- | :--- |
  | `PR-07` | "plateauing above 1.350 at 200k" | 1.3530 | falsified |
  | `PR-10` | "> 1.3959 at 60k" | 1.3962 | falsified |
  | `PR-05` | "SRank ≥ 66" | 52 | falsified |

  `PR-11` TEST B4 (37.84 vs. ≥ 37.85) also missed its band. Score each criterion as binary `CONFIRMED` / `FALSIFIED` and keep commentary separate. Small misses are fine scientifically; relabeling them weakens the protocol.
- **"Four preserved falsifications"** (FINDINGS §1) lists five.
- **Factual error in FINDINGS Challenge 2.1.** It says `PR-10` kept `c` "~15 % warmer (0.2927 vs. 0.270)" at 60k. The metrics show `PR-08` at `c = 0.3063` at 60k, so `PR-10` was *cooler* at the endpoint. It was warmer only over 35–55k, by 3–18 % (`r1_out.txt` §D).

### C.2 Challenge 2 — `train_monitor` hygiene

**Code verified**
- `trainer.py` L175–196: a deterministic `seed + 7919` permutation removes *both directions* of every monitor pair from `_train_allowed_indices`.
- `collator.py` L280–284: the sampler permutes only allowed indices.
- `trainer.py` L1316–1340: the monitor is evaluated with `shuffle=False` (identical batches for live and shadow, so the difference is exactly paired). When `use_train_mon` is set, the controller reads only `(mon_shad_nll, mon_gap)`.
- Resume restores the `carnot_mon_loss` history (L245–251).

Zero gradient leakage and zero `VAL` bits in the online control signal: **confirmed**.

**Caveats**
1. `VAL` still selects `best.pt` (`best_val_loss`), and every reported `TEST` number is computed on that `VAL`-selected checkpoint. All controller hyperparameters were also tuned on `VAL` in `PR-05..08`. Rename the claim to *"VAL-free online control signal"*.
2. Deduplication is exact-match only, but there is **no evidence of near-duplicate leakage**: the monitor−`VAL` offset moves −0.120 → −0.116 over 6.5 epochs, i.e. *less* negative.

**Parity is proportional, not additive**
- The through-origin slope of `mon_gap` on `val_gap` is 0.956 / 0.948 / 0.951 for `PR-10/11/12`, with r = 0.994–0.997.
- The headline "0.00089-nat median" is essentially the systematic bias (mean difference −0.00089). Relative error is 5–8 %.
- Mechanism: a Fisher-weighted thermal gap scales with predictive entropy. The monitor/`VAL` loss ratio is 0.915–0.921, the same sign and ≈60 % of the gap bias.

**Why `PR-10` ran warmer and lost NLL (Challenge 2.1)**
- Progress parity is ≈1: the monitor/`VAL` `prog_1k` ratio is 1.01 / 1.00 / 1.05 over 5–20k / 20–40k / 40–60k.
- So the warmer `c` in 35–55k comes from the ≈5 % gap *under-read*, which is equivalent to Δ* × 1.05, not from steeper progress.
- The NLL penalty is persistent: `PR-10 − PR-08 = +0.0065 ± 0.0023` over 20–60k and never crosses zero. It is probably real.
- **But `PR-10` vs. `PR-08` is not a single-variable contrast.** Carving 1,024 pairs changes the `LengthBucketBatchSampler` permutation, so data order is completely different.
- The `+0.58` BLEU "record" rests largely on `PR-08`'s `en→da` outlier (36.06), which `PR-08`'s own `[OUTCOME]` already flagged as a beam-brevity dip. Without a paired bootstrap it cannot be attributed to the monitor.

### C.3 Noise floor from hardware non-determinism (new, decisive for second-order claims)

`PR-10` (4090) and `PR-11` (5090) have **byte-identical configs apart from `E_cap`**, and the cap does not engage before ≈9.5k. Their 1k–9k `VAL` differences are:

`−0.0076, +0.0001, +0.0050, +0.0012, +0.0037, +0.0027, +0.0033, +0.0048, +0.0023`

GPU/kernel non-determinism alone therefore produces about **±0.005 nats** divergence at matched step (`r1_out.txt` §A).

`PR-12` (4090) vs. `PR-11` (5090) is GPU-confounded on top. Over 20–60k, `PR-11 − PR-12` = mean +0.0033, sd 0.0028, range **−0.0062 … +0.0059**, so the sign is not stable. The 60k `−0.0044` is within the envelope.

### C.4 Challenge 3 — Stable Rank: Frobenius cap, not crushed circuits (`r3_out.txt`)

1. **Stable rank is redundant with the norms.** `k = SRank·SpecMax²·108/‖W‖²_tot` lies between 0.93 and 1.07 across all 13 checkpoints. The ~30-point gap is simply `(302/395)²` to `(302/497)²` at comparable spectral norms. Stable rank carries no information beyond the norm cap here.
2. **Gavish–Donoho (2014) median-threshold split, per matrix (selected rows)**

   | Run | Spikes / matrix | QK spikes | Spike energy | Bulk energy |
   | :--- | :---: | :---: | :---: | :---: |
   | `PR-10` @60k | 47.7 | 51.4 | 30.2k | 62.3k |
   | `PR-12` @60k | 48.7 | 53.5 | 29.9k | 62.5k |
   | `PR-11` @249k | 35.9 | 41.5 | 23.8k | 67.1k |
   | `PR-08` @100k | 43.3 | 48.1 | 27.7k | 63.7k |
   | `PR-06` W≤520 @30k | 34.7 | 22.6 | 79.0k | 196.2k |
   | `s5_fast_adamw` @60k | 6.9 | 9.4 | 8.0k | 148.3k |
   | `tempered_200k` | 6.7 | 9.3 | 12.9k | 234.1k |
   | `neocortex_350k` | 9.8 | 14.2 | 33.2k | 366.4k |

   - The cap and Tikhonov gate remove **bulk** (Marchenko–Pastur-like) energy while keeping 5–7× more resolved spikes. This supports the de-noising hypothesis. The caveat is that Gavish–Donoho assumes an i.i.d. noise bulk.
3. **QK is not pinched.** Within W≤300 runs, QK has the *most* spikes (41–54), and more than W≤520's 22.6, even though W≤520 has the higher QK stable rank.
4. **The "v2 Stable Rank crushed 51.8 vs 67.5" story (§6.5) should be re-evaluated** with spike counts rather than stable rank.
5. **New observation.** Spike count falls from ≈48 at 60k to ≈36 at 249k at constant cap. That is consistent with progressive condensation, and is worth a sentence.

### C.5 Challenge 5 — `PR-12` vs `PR-11` chord-averaging hypothesis: algebra right, magnitude negligible

**Algebra.** `E[e^Ω] = I − ½M + O(Ω⁴)` with `M = E[ΩᵀΩ]`, so `Q̃K̃ᵀ = Q₀(I − M + ¼M²)K₀ᵀ` ✓. The shadow-relative gauge variance `∝ 1/(α + γ_t)` ✓, which is D of the 3-pole law.

**Magnitude, in three steps**
1. **Difference between arms.** The pull=0 / pull=0.06 variance ratio is `1 + γ_tτ`.
   - At 60k, `lr_muon = 3.5e-4` (train rows at step 60000), so `γ_tτ = 3.5e-4 × 0.06 × 667 = 0.014`.
   - That is a **1.4 %** difference in `M`, or ≤2.1 % for the shadow's internal spread `N`.
   - Only the last ~2–3 τ matter, because the EMA forgets earlier gauge excursions, and gauge motion is functionally null for the live model.
2. **Absolute scale.** Scale the live 350k calibration (`‖W − W̃‖ ≈ 109` at `lr = 0.015`, τ=250, `‖W‖ = 632`) to `lr = 3.5e-4`, τ=667, `‖W‖ = 304`. This gives `‖W − W̃‖/‖W‖ ≈ 1.4 %`, so `M ≲ 2×10⁻⁴` even if all of `W − W̃` were gauge.
3. **Result.** The QKᵀ attenuation difference between arms is ~3×10⁻⁶. That cannot produce a "1.70×" reasoning gap. Uniform shrinkage would also hit all attention, not selectively multi-hop circuits.

**Telemetry falsifies the pre-registered mechanism too**

| Step | `PR-11` `c` | `PR-12` `c` | `PR-11` `mon_gap` | `PR-12` `mon_gap` |
| :---: | :---: | :---: | :---: | :---: |
| 30k | 1.061 | 1.067 | 0.0434 | 0.0440 |
| 60k | 0.281 | 0.284 | 0.0079 | 0.0060 |

Spectral spike counts at 60k are also indistinguishable: `PR-12` 48.7 vs. `PR-10` 47.7.

**Statistics**
- Reasoning: 23.0 % vs. 13.5 % of 37 items is 8.5 vs. 5.0 items. Even if every net item were one-way discordant (≈4 pairs), exact McNemar gives p ≥ 0.125.
- The 32-probe "+6.7 %" in `PR-09` is 2 probes (p ≥ 0.5).
- A ±0.24 BLEU difference on 1,951 sentences is typically inside paired-bootstrap noise (SE ≈ 0.3–0.5 for close systems; Koehn 2004).

**Verdict.** Treat the duality as an unreplicated observation. Remove "first single-trajectory proof" and the Git Re-Basin analogy from the Tier-1/2 table. Re-test with ≥3 seeds per arm on the same GPU type, plus `sacrebleu --paired-bs`.

### C.6 Challenge 6 — Law-8 `decoder_norm` servo and the `T*` gap (`r4_out_pr11_512.txt`)

1. **Not an exact network symmetry.**
   - `logits = (γ ⊙ RMSNorm(h))Eᵀ` is invariant under `(E, γ) → (sE, γ/s)` *at the readout only*.
   - `E` is tied to the encoder and decoder input embeddings (`embed_scale = √d`, `transformer.py` L152/L173). In a Pre-Norm stack, rescaling the initial residual stream changes its weight relative to the sublayer outputs.
   - Restate as "readout-scale gauge, with input-side side effects".
2. **What is exact.** Because `γ_dec` is per-dimension with zero WD, `∂L/∂γ_j = 0 ∀j` implies stationarity along `γ → sγ`. So `T* = 1` on the *training distribution, in train mode (dropout 0.1 on), in expectation over minibatches*.
3. **Decomposition of `T*` (`PR-11` `best.pt` @249k, CPU)**

   Setup: 512 pairs × 2 directions per split. Monitor indices were reconstructed exactly (`seed + 7919`). "Train-seen" pairs are a random non-monitor sample, trained on for 6.5 epochs.

   | Split | Mode | NLL(T=1) | T* |
   | :--- | :--- | :---: | :---: |
   | train-seen | **train (dropout on, MC=2)** | 1.2417 | **0.995** ← MLE stationarity confirmed |
   | train-seen | eval | 1.1544 | **1.046** |
   | `carnot_monitor` (unseen, same distribution) | train | 1.3485 | 1.013 |
   | `carnot_monitor` | eval | 1.2658 | **1.066** |
   | `VAL` (OPUS-100, 512-pair subsample; full 1,963 → 1.0655) | eval | 1.2703 | 1.058 |

   **Decomposition of the ≈+0.065 `T*` excess**
   - **Dropout train→eval mismatch: ≈ +0.05 (≈ 75 %).** Measured as 0.995 → 1.046 on identical trained pairs.
   - **Generalization gap: ≈ +0.02 (≈ 25 %).** The seen → unseen step is the same size in both modes: 1.046 → 1.066 in eval, 0.995 → 1.013 in train.
   - **Domain shift (monitor → `VAL`): ≈ 0**, within the ±0.008 subsample noise.

   **Consequences**
   - The gap is not an `‖E‖_F`-gauge phenomenon. Any eval-mode network trained with dropout will be over-confident relative to its train-mode MLE fixed point.
   - This also explains why tightening `E_cap` could not move `T*`: the servo fixes `T* = 1` in the wrong mode.
   - The `PR-11` `T*` "falsification" therefore has a simpler cause than the "Law-8 servo discovery" narrative.
   - **Predictions:** `dropout = 0` should yield `T*_val ≈ 1.02`. Alternatively, fitting `γ_dec` in eval mode on the monitor split (a 1-parameter post-hoc fix) should remove ≈ 2/3 of the 0.0066-nat gap. *(Action P1-10.)*

4. **Cross-width `d^{-1/2}`.** With `‖E‖_F` fixed at 300 across widths and a fixed vocabulary, `‖e_v‖` does not depend on `d`, while `‖γ ⊙ RMSNorm(h)‖ = γ̄√d`. Holding the logit scale fixed therefore forces `γ̄ ∝ d^{-1/2}`. This is dimensional analysis following from the shared cap, not a substitute for μP: μP also prescribes per-width LR and init scaling, which this setup neither needs nor tests at 3 widths. Tone down "zero manual μP multipliers".

### C.7 Challenge 1 summary

- The 3-pole law is verified algebraically.
- The monograph §6.4 needs an erratum.
- The live V² is bracketed by the white-noise and μ-colored linear models. The "0.03 %" claim must go.
- Orthogonalization does not whiten enough to matter: < 1 % change in V² (B.2b). A flat + curved mode mixture is the parsimonious explanation.

---

## (d) Prioritized Camera-Ready Action Items

**P0 — blocking for submission**
1. **Seeds and noise floor.** Run ≥3 seeds × {`PR-11`, `PR-12`} @60k on the *same* GPU type (or a GPU-crossover design), plus 2 seeds × {`PR-08`, `PR-10`}. Report mean ± sd at 20k / 40k / 60k. The current floor is ±0.005 nats from hardware alone (C.3). Estimated cost: 3.5h per 60k run on the 5090, ≈1.5–2 GPU-days total.
2. **Significance.** Run `sacrebleu --paired-bs` (n=1000) and approximate randomization on every BLEU claim. Use exact McNemar or bootstrap CIs on the 32- and 56-probe suites. `polyglot evaluate` currently doesn't save hypotheses, so add `--save-hyps`.
3. **External matched-compute baselines at 60k on 60.3M, with disclosed equal tuning budget:**
   - Muon + AdamW WSD (10–20 % linear decay)
   - Schedule-Free
   - Muon + passive EMA / BEMA
   - Muon-Hyperball
   - Homeostatic cap alone (no Carnot)
   - Carnot alone (origin WD)

   Without these, Tier-1 claims for Law 12b are not reviewable.
4. **Claim hygiene.**
   - Theorem 11a → "Proposition (linear response)" with Pflug / Pesme positioning.
   - Drop "four-decimal 0.03 % match".
   - Append a §6.4 erratum (2-pole vs. 3-pole).
   - Correct §6.4 L597 ("99.9 % stripped"; see B.4).
   - `PR-12` duality → "unreplicated observation".
   - Law 8 → "readout-scale servo; `T*` gap dominated by dropout eval/train mismatch" (C.6).
   - "0.00 bits" → "VAL-free online control signal".
   - Fix the `PR-10` `c` factual error.
5. **Verdict re-scoring.** `PR-05` SRank, `PR-07` 200k, `PR-10` 60k → `FALSIFIED`, scored binary per criterion and appended as an `[OUTCOME-ERRATUM]`, never rewritten.

**P1 — strengthens mechanisms (cheap, 4090)**

6. Measure curvature independently for Theorem 11a.1 (HVP / Rayleigh quotient along `B_{t-1}` at 1k / 20k / 60k).
7. Save live weights alongside the shadow. Measure the gauge-tangent fraction of `W − W̃` and the live-vs-shadow QKᵀ spectra under pull 0 vs. 0.06.
8. τ_ema sweep and η sweep from a 60k checkpoint, to separate residual-variance from skew (B.4).
9. Carnot system identification: ±20 % `c` step tests at 40k / 120k; fit delay and gain; report `c` jitter.
10. Ablate dropout (eval in train mode / MC) and freeze or decay `γ_dec`, to confirm the `T*` decomposition (C.6). Re-run `r4` at 60k / 100k / 249k.
11. Law 13 identification: W-cap sweep at fixed `S_Muon`, and `S_Muon` sweep at fixed cap.

**P2**

12. One 124M decoder-only causal-LM transfer run.
13. Log wall-clock time and git SHA in `metrics.jsonl` / `config.yaml`.
14. Prior art to add:
    - Pflug 1983 (IIASA CP-83-025)
    - Pesme, Dieuleveut & Flammarion, ICML 2020
    - Kunin et al., ICLR 2021
    - Li, Lyu & Arora, NeurIPS 2020
    - Sagun et al. 2017; Ghorbani, Krishnan & Xiao, ICML 2019; Papyan 2019
    - Barrett & Dherin, ICLR 2021; Smith, Dherin, Barrett & De, ICLR 2021
    - Sandler et al. 2023 (arXiv:2301.02312)
    - Gavish & Donoho, IEEE TIT 2014
    - Martin & Mahoney, JMLR 2021
    - Koehn, EMNLP 2004
    - Van Vleck & Middleton 1966 (clipped-noise arcsine law, see B.2b)

    I did not run a web search. These citations come from reviewer memory, so the Prior-Art Analyst should verify them before they enter `references.bib`.
