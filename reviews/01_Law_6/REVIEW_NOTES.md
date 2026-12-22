# Independent Scientific Review — Law 6 (`cd17742`) / Review Package `ac56ffa`

*Reviewer: independent Antigravity thread `fd7966c2-8bf8-49ed-ab49-daa3e3e33d9d`. Date: 2026-12-22.*
*Everything below was re-derived from `src/polyglot/optim/{muon,scheduler}.py`, raw `checkpoints/*/metrics.jsonl`, 76 archived `step_*.pt` checkpoints, and four new cooldown-probe micro-runs on the RTX 4090 (`cuda:0` only; the RTX 5090 was never touched). Scratch scripts and raw logs live in the reviewer's conversation scratch dir (`r1`–`r7`, `P1`–`P4`), not in the repo.*

---

## 0. Executive Verdict

| Claim (doc / dossier) | Verdict | Key evidence (this review) |
| :--- | :--- | :--- |
| **Law 6.1** radial recurrence with $C_{\text{eff}} = 240$ | ✅ **Confirmed, and upgraded to truly zero-parameter** | $C_{\text{eff}}$ follows from the Nesterov-momentum filter alone: analytic $C_0\sqrt{\kappa} = 242.8$, white-noise simulation of the project's own `Muon` gives `234.3`. The interior of training tracks the recurrence to within `−10% → +3%`, with a slow drift that depends on step, not schedule (§2). |
| "$C_{\text{eff}}/C_0 = 5.67$ comes from gradient autocorrelation $\rho_{\text{eff}} \approx 0.94$" | ⚠️ **Refined** | Gradients don't need to be autocorrelated: Nesterov μ = 0.95 acting on **white** gradients already gives $\sqrt{\kappa} = 5.74$. The measured radial alignment $\cos(W, -O)$ matches the white-noise prediction at every checkpoint (§2.3). Real gradient signal adds only `≈ 0–3%`. |
| "$\|W\|_F$ is functionally irrelevant (RMSNorm scale invariance)" | ❌ **Incorrect as stated** | $W_Q W_K^\top$ norms set the attention temperature, SwiGLU's SiLU gate is not scale-invariant, and residual-branch-vs-embedding ratios depend on norms. RMSNorm gains only partly compensate (§1.3). |
| **Law 5.4 / 6.2–6.3**: `wsd_hybrid` lost because it left `Hot/Mid` too early (**H2**, permanent macro-subspace starvation) | ❌ **Refuted at 60k** | Matched-compute cooldown probes: `hybrid_120k@60k → 68k` lands at **`1.4712`** and `hybrid_200k@60k → 68k` at **`1.4797`**, versus `tempered@60k → 68k` at **`1.5013`**. Despite 2.2–2.6× fewer `Hot` radians, the hybrid's *latent* state at 60k is **`0.022–0.030` better** (§3.2). |
| **H1** (reversible thermal + odometer surface from `03_*`, "will catch up") | ❌ **Refuted as a predictive law** | Out-of-sample, the `03` surface is too optimistic on all 4 probes (`−0.018` to `−0.080`). Leave-one-run-out (LORO) errors are `−0.054` (`hybrid_200k`) and `−0.071` (`tempered`), and its coefficients flip sign. The `0.0061` RMSE is an in-sample artifact of collinear features (corr(ln∫η, ln t) = `0.92`) (§3.1). |
| **What actually happened to `wsd_hybrid`** | 🟢 **Resolved (time-allocation, not early damage)** | The hybrid's early lead is real. The deficit builds **later**, during the long `m ≈ 0.22 → 0.10` glide: `hybrid_200k@100k` plus an optimal-ish 20k quench lands at **`1.4209`** at 120k, versus `1.4061` for `tempered` (**`+0.015`** at matched compute). Low-LR steps buy less irreversible progress than `tempered`'s mid-LR steps (§3.2). |
| **H3** (shared multiplier starves AdamW) | ⚪ **Not separable with current data; dossier evidence not diagnostic** | `dec_norm_γ` rises monotonically as LR anneals in **every** run. Embedding-norm decline matches the AdamW analogue of $R^* \propto \sqrt{\eta/\lambda}$. $\beta_{\text{out}}$(`hybrid_200k@130k`) = `4.65` > `tempered` = `3.88`. The claim "slower than `s6`" is wrong (§3.3). |
| **H4** (epoch-1 boundary kink) | ❌ **Refuted** | No slope kink at `38,226` in smooth runs and no train-loss discontinuity. The hybrid bend tracks its schedule knee (§3.4). |
| Model A vs. Model B (`04_*`) can locate $q_{\text{LR}}^*$ | ❌ **No** | LORO endpoint RMSE (`0.038` / `0.060`) is **5–8× larger** than either model's whole predicted spread across $q \in [1, 2]$ (`0.0075` / `0.008`). Pre-registered probe predictions miss by up to `−0.08`, and neither model orders all probes correctly (§4.1). |
| **Cooling-Exponent Sum Rule** $q_{\text{LR}} + q_{\text{WD}} \approx 1.65$–`1.95` | ❌ **Not an invariant; retract or downgrade to hypothesis** | Ill-posed under `coupled_lr(0.35)` (local exponent runs from `1.65q` down to `q`). Late-phase angles are non-adiabatic, so the √ relation fails. No direct data supports it (§4.2). |
| Tempered beats Synth via "singular-subspace preservation" (Ambiguity 6) | ⚠️ **NLL edge is real at the val-sampling level; mechanism and linguistic claims are unsupported** | Paired bootstrap: Δ = **`−0.0064 ± 0.0019`** (95% CI `[−0.0101, −0.0027]`, val-sentence sampling only; training-seed variance is unknown). Test BLEU is a split decision within noise. 5-Axis Mastery is `25/32` for both. `"hen"` probabilities are identical (§5). |
| Next run `flagship_linear_tempered_120k`, predicted `[1.397, 1.408]` | ⚠️ **OK to launch as a q-bracket; prediction and rationale need correcting** | It cannot discriminate Model A from B. My pre-registered prediction is **`1.413` (80% interval `[1.403, 1.425]`; P(beats `1.4061`) ≈ 25%)**. A decoupled-AdamW tempered run is the more decisive *mechanistic* experiment (§6). |

---

## 1. Code Audit (`muon.py`, `scheduler.py`, `transformer.py`)

### 1.1 Confirmed update equations
- Nesterov momentum: $B_t = \mu B_{t-1} + G_t$, input $U_t = G_t + \mu B_t$ (`muon.py` L347–351). This is then orthogonalized by Polar Express(8) with a Frobenius-normalized start and `safety_factor = 1.01`.
- NorMuon (L364–381) strictly preserves $\|O_t\|_F$ ($v_{\text{norm}}$ rescaling). ✅
- Weight decay is `p *= 1 - lr*wd` with the **un-scaled** `lr` (L393). The step is `-lr*scale*O` with `scale = sqrt(max(1, d_out/d_in))` (L384). So $\eta\lambda$ in the recurrence is exactly `group["lr"]*group["weight_decay"]`. ✅ Single-step displacement is $\eta C_0$ with $C_0 = \sqrt{1792} = 42.33$ for `FFNin` and $\sqrt{512} = 22.63$ for `QK/VO/FFNdn`. ✅
- `set_lr_multiplier` (L580–587) scales **all** groups, Muon and both AdamW groups. Torch AdamW's decoupled decay is `lr*wd`, so **AdamW weight decay is throttled by the multiplier too**. `coupled_lr` gives $\lambda = \lambda_0[0.35 + 0.65m]$. ✅

### 1.2 Initial radius assumption is wrong (minor quantitative impact)
`transformer.py` L113–123 initialises with std $d^{-1/2} = 0.0442$, so $\|W_0\|_F = 42.3$ for `FFNin`, i.e. $R_0/C_{\text{eff}} = 0.176$, **not 1.0** as in `02_*`/`04_*`. Measured `FFNin` at step 2k is `88.9`. The recurrence predicts `98.3` with the true init but `194.4` with $R_0/C = 1$. The terminal norm is unaffected (memory is erased by $\int\eta\lambda \ge 8$), but early angles and band residence shift: `Hot` gains `+1.4k–1.8k` steps and `+80–87` rad in every run (`r6_out.txt`). This doesn't change any ranking, but it should be fixed.

### 1.3 The network is *not* scale-invariant to Muon norms
Law 6.1 says that "Pre-Norm RMSNorm makes forward activations scale-invariant to $R_t$". That holds only for the radial/angular *optimizer* dynamics. Functionally:
- attention logits scale with $\|W_Q\|\,\|W_K\|\cdot\gamma_{\text{attn}}^2$,
- SiLU in SwiGLU is nonlinear in the scale of $W_{\text{gate}}x$,
- branch outputs add to a residual stream whose embedding component is set by AdamW.

The learned RMSNorm gains partly compensate: `ffn_γ × FFNin` is `0.532×81.3 = 43` (`tempered`) vs `0.700×45.3 = 32` (`synth`). So container size is a *functional* knob, mediated by slow AdamW gains. Attribution claims ("container preserves peripheral subspaces") need an intervention, e.g. rescaling $W$ and $\gamma$ jointly at fixed function, not correlation.

---

## 2. Law 6.1 & Ambiguity 3 — Where $C_{\text{eff}} \approx 240$ Comes From

### 2.1 Closed form from the Nesterov filter (no free parameter)
For white gradients $g_t$, the Nesterov input is $u_t = (1+\mu)g_t + \mu\sum_{k\ge1}\mu^k g_{t-k}$, so:

$$\kappa \;=\; \frac{\text{long-run var}}{\text{per-step var}} \;=\; \frac{(1-\mu)^{-2}}{(1+\mu)^2 + \mu^4/(1-\mu^2)} \;=\; 32.90 \quad(\mu = 0.95), \qquad \sqrt{\kappa} = 5.74$$

Orthogonalization fixes the per-step norm $C_0$, so the random-walk diffusion constant is $C_{\text{eff}} = C_0\sqrt{\kappa}$. That gives **`242.8` for FFNin** (fitted value: `240`) and **`129.8` for 512-wide outputs** (`FFNdn`, `QK`, `VO`).

### 2.2 White-noise simulation through the project's own `Muon` (RTX 4090, `r2_whitenoise_muon.py`)
Setup: `polar_express(8)` + NorMuon + Nesterov 0.95 + spectral scale, η = 0.0175, λ = 0.025, 12k steps.

| Gradient model | `QK/VO` 512×512 $C_{\text{eff}}$ | `FFNin` 1792×512 $C_{\text{eff}}$ | `FFNdn` 512×1792 $C_{\text{eff}}$ | mean $\cos(W,\Delta W)$ (`FFNin`) |
| :--- | :---: | :---: | :---: | :---: |
| **white** | **112.4** | **234.3** | **125.4** | `+0.079` |
| AR(1) ρ = 0.5 | 124.5 | 256.9 | 137.2 | `+0.087` |
| AR(1) ρ = 0.9 | 153.2 | 312.0 | 166.8 | `+0.107` |
| white + persistent signal (5%) | 368.4 | 780.9 | 417.4 | `+0.276` |
| **Empirical (`best.pt` fit)** | `QK` 120–135, `VO` 111–114 | **240** | **127–128** | — |

**Interpretation:** radially, Muon's hidden matrices behave like a momentum-filtered **noise-dominated** random walk. Even a 5% persistent gradient signal would inflate norms 3×, and that is clearly not observed. The "Green-Kubo ρ_eff = 0.94" wording should be replaced by "Nesterov(0.95) variance inflation κ = 32.9". It is a property of the optimizer, not of gradient autocorrelation.

### 2.3 Longitudinal check on archived checkpoints (`r3_archive_audit.py`, 76 checkpoints, 6 runs)
Ratio = measured `FFNin` ÷ recurrence prediction (true-init $R_0$, $C_{\text{eff}} = 240$):

| Step | `tempered` | `synth` | `hybrid_200k` | `hybrid_120k` | `s2_quad` | `d2z_120k` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 2k–4k | 0.904–0.922 | 0.904–0.921 | 0.905–0.919 | 0.903–0.921 | — | 0.902 |
| 10k | 0.940 | 0.940 | 0.941 | 0.942 | 0.930 | — |
| 30k | 0.960 | 0.962 | 0.963 | 0.961 | 0.971 | 0.952 (40k) |
| 60k | 0.972 | 0.974 | 0.977 | 0.976 (59k) | 1.012 | 0.959 |
| 90k–100k | 0.987–0.991 | 1.000 | 0.981–0.982 | — | — | 0.996 |
| end | 0.995 | (0.97 @120k*) | 0.986 (130k) | — | 1.012 | 1.031 |

\*`synth` @120k from Table 2.2: `45.3` / `44.0`.

Radial alignment, measured $\cos(W_t, -\mathrm{polar}(B_t))$ vs. the white-noise prediction $\eta C_0(\kappa-1)/(2R)$:

| `tempered` step | 10k | 20k | 30k | 50k | 70k | 90k | 100k | 110k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| measured | .087 | .072 | .065 | .049 | .028 | .019 | .012 | .003 |
| white-noise pred. | .081 | .071 | .062 | .046 | .031 | .016 | .010 | .004 |

`hybrid_200k` (60k–130k): measured `.030 → .018` vs. predicted `.026 → .016`.

**Findings:**
1. The ratio is a **function of training step, not of schedule**: all runs share `≈0.90 → 0.94 → 0.96 → 0.98 → ~1.0`. So $C_{\text{eff}}(t)$ drifts from `≈ 225` (10k) to `≈ 240` (late). This fits slowly growing gradient temporal coherence (the late value is slightly above the white-noise `234`, matching AR(1) ρ ≈ 0.1–0.2), not schedule-dependent alignment.
2. $\langle W, -O\rangle$ does **not** vary systematically across schedules beyond what the noise model predicts.
3. **True per-step angle** = coherent angle ÷ 5.7: about `0.30°/step` at peak. The `Hot/Mid/Fine/Quench` thresholds in Law 6.3 are therefore in *momentum-horizon* units. Single-step `Hot` means `> 0.20°`. That's fine as a convention, but it should be labelled.

---

## 3. Root Cause of the `wsd_hybrid` Post-Knee Behaviour

### 3.1 The `03_*` two-state surface does not generalize (H1 as stated is refuted)
`r1_cpu_reanalysis.py`:
- Within the family, corr(ln∫η, ln t) = `0.924` and cond(X) = `1.5e4`.
- Leave-one-run-out:
  - holding out `tempered`: endpoint err **`−0.0710`** (pred `1.3351`);
  - holding out `hybrid_200k`: err `+0.0007` @50k → `−0.0231` @70k → `−0.0368` @100k → **`−0.0544`** @135k;
  - the ln∫η coefficient flips from `−0.042` to `+0.050`.
- Temporal split (fit ≤ 60k, predict > 60k): RMSE `0.060`, `tempered` endpoint predicted `1.18` (!).
- In-sample, the `03` surface already misses the single most important point, `tempered@120k`, by `−0.015`.
- At $\eta_T = 0$ the thermal terms vanish, so the surface is **monotone in ∫η**. It structurally always prefers lower $q$ and cannot have an interior optimum. Its predictions (`hybrid_200k@200k = 1.3755`, `linear_tempered@120k = 1.3819`, `hybrid_120k@120k = 1.4103`) are **not credible**.

**Answer to Ambiguity 2's explicit question:** the `0.0088`-RMSE surface predicts `hybrid_200k → 1.3755` at 200k and `linear_tempered → 1.3819`. Both are artifacts: see the probe falsifications below.

### 3.2 Decisive experiment: matched-compute cooldown probes (RTX 4090)
**Method:** resume an archived checkpoint (same data order via the trainer's deterministic fast-forward), then linearly decay the *shared* multiplier from its current $m_0$ to 0 over $K$ steps. All other settings are identical. This measures each state's quenched (thermal-free) value at matched compute, the standard WSD-branch methodology. Predictions from all three models were computed **before** running (`r5_out.txt`).

| Probe | Start state (val, m₀) | Lands @ | **Actual** | `03` surface | Model A | Model B | Comparator |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **P2** `tempered@60k`, K = 8k | 1.6561, 0.363 | 68k | **`1.5013`** | 1.4216 (−.080) | 1.4491 (−.052) | 1.4295 (−.072) | — |
| **P3** `hybrid_120k@60k`, K = 8k | 1.5612, 0.175 | 68k | **`1.4712`** | 1.4408 (−.030) | 1.4230 (−.048) | 1.4483 (−.023) | P2: **hybrid −0.030 better** |
| **P4** `hybrid_200k@60k`, K = 8k | 1.5822, 0.208 | 68k | **`1.4797`** | 1.4375 (−.042) | 1.4253 (−.054) | 1.4436 (−.036) | P2: **hybrid −0.022 better** |
| **P1** `hybrid_200k@100k`, K = 20k | 1.5196, 0.149 | 120k | **`1.4209`** | 1.4032 (−.018) | 1.3880 (−.033) | 1.4178 (−.003) | `tempered@120k` 1.4061: **hybrid +0.015 worse** |

P1 trajectory (every 2k): `1.5136, 1.5029, 1.4923, 1.4833, 1.4705, 1.4584, 1.4472, 1.4351, 1.4254, 1.4209`.

**Conclusions:**
1. **H2 is refuted** as "permanent damage from leaving Hot after 0.35 epochs": at 60k the hybrid states are *ahead* of `tempered` at matched compute (P3, P4 vs P2), even though `tempered` had 2.6× more `Hot` radians.
2. **H1 ("reversible quench, will catch up") is refuted:** by 100k, `hybrid_200k` plus a 20k quench is **`+0.015` behind** `tempered`. The lead turned into a deficit between 60k and 100k.
   Within the *same* schedule (`hybrid_200k`): **`−0.022` ahead at 60k (P4 vs P2) → `+0.015` behind at 100k→120k (P1 vs `tempered`)**. The flip happens during the post-knee glide, not during Phase 1.
3. **Mechanism (resolved):** this is a **time-allocation** problem. The hybrid spends most of its compute at `m ≈ 0.22 → 0.10`. Irreversible progress per step at that temperature is lower than `tempered`'s progress at `m ≈ 0.36 → 0.07` over the same 60k–100k window, and the "thermal" component is not instantly cashable. P2 shows an 8k quench from `m = 0.363` recovers only `0.155` of the `0.219` "thermal reserve" claimed by the `03` decomposition. Every model **overestimates quench speed** because it treats the fast term as an instantaneous function of $\eta_t$.
4. The "post-knee crawl" is not a pathology of the knee. Across `50k → 135k`, `hybrid_200k` descends at a **constant** `−0.0071 / 5k` (5k-segment noise ±0.004). The `03` decomposition attributes about `−0.004` to thermal release of a slow linear LR decay, `−0.0017` to ∫η and `−0.004` to ln t. Comparing it at equal *step* with a 120k schedule that is quenching (the 81k "crossover") conflates schedule position with progress. **Only quenched, matched-compute endpoints are comparable.**

### 3.3 H3 (shared-multiplier AdamW starvation)
- It cannot be separated from H2 or time-allocation with existing data: every hybrid run reduces Muon and AdamW together. A decoupled run is required (§6).
- The dossier's geometric evidence is **not diagnostic**:
  - `dec_norm_γ` rises monotonically as LR anneals in *every* run: `tempered 0.82 → 1.91`, `synth 0.81 → 1.82`, `d2z 1.26 → 2.09`, `s2 1.32 → 1.76`, `hybrid_200k 0.89 → 2.52`.
  - Embedding norm peaks at 30–40k in every run (`tempered 334`, `synth 333`, `hybrid_200k 288`) and then shrinks with $m$. That is the AdamW analogue of $R^* \propto \sqrt{\eta/\lambda}$ (normalized AdamW steps vs. decoupled `lr*wd`), i.e. an equilibrium effect, not lag.
  - $\beta_{\text{out}}$(`hybrid_200k@130k`) = `1.84 × 2.524 = 4.65` > `tempered@120k` `3.88`, so output logits are not under-sharpened.
- Factual correction: `s6_slow_adamw` averaged `1.2e-4` (2.4e-4 peak, linear D2Z) over its run, whereas `hybrid_200k` post-knee averages `1.65e-4`, so it is **not** slower than `s6`. Also, from 81k on, `hybrid_200k`'s AdamW LR is *higher* than `tempered`'s (`m = 0.177` vs `0.190` at 81k, `0.149` vs `0.070` at 100k). Only **cumulative** AdamW travel is lower (∫m `37.1k` vs `48.2k` by 120k), exactly as for Muon.

### 3.4 H4 (epoch boundary) — refuted
Validation slope per 1k:

| Run | 30–34k | 34–38k | 38–42k | 42–46k |
| :--- | :---: | :---: | :---: | :---: |
| `tempered` | −.0055 | −.0049 | −.0064 | −.0045 |
| `synth` | −.0036 | −.0036 | −.0045 | −.0063 |
| `d2z_120k` | −.0060 | −.0042 | −.0060 | −.0043 |
| `hybrid_120k` (knee 44.5k) | −.0086 | −.0071 | −.0047 | −.0040 |
| `hybrid_200k` (knee 51.9k) | −.0065 | −.0074 | −.0064 | −.0051 |

`hybrid_200k` was still at `−0.023/5k` over 45–50k. Train loss at 250-step resolution across `37k–39.5k` and `75.5k–77.5k` shows no step at the epoch boundaries. The bend tracks the schedule knee.

---

## 4. Global ODEs and the Sum Rule

### 4.1 Model A vs. Model B (Ambiguity 1)
- **Researcher degrees of freedom:** 23 hand-chosen basis functions plus NNLS, with fixed α, β, the frequency grid, $\Theta_0 \in \{350, 900, 2200\}$, the 1.75° scar threshold and the 0.23/0.45 radius penalties. That is far more than 13 runs can identify. The same data scored with unweighted early-loss leverage explains why endgame RMSE and LORO disagree.
- **Resolution limit:** LORO endpoint RMSE (`0.038` A, `0.060` B) ≫ predicted spread across $q \in [1, 2]$ (`0.0075` A, `0.008` B). Neither model can locate $q^*$, and the statement "Model B places $q^* \approx 1.0$–`1.1`" has no statistical content.
- **Pre-registered probes:** Model A ranks P3/P4 < P2 correctly but is worst on P1 (`−0.033`). Model B is closest on P1 (`−0.003`) but ranks P2 vs P3/P4 the wrong way round. All models are biased optimistic by `0.02–0.08` on short quenches. Neither mechanism "survives out-of-sample".
- **Recommended replacement (low-DOF, literature-grounded):** a forward-area plus *annealing-area-with-memory* law, e.g. Tissue et al. 2024, "Scaling Law with Learning Rate Annealing":

  $$L(s) = L_0 + A\,S_1^{-\alpha} - C\,S_2, \qquad S_1 = \sum_{i \le s}\eta_i, \qquad S_2 = \sum_{i \le s}\sum_{k \le i}(\eta_{k-1} - \eta_k)\,\xi^{\,i-k}$$

  It has a finite relaxation memory $\xi$ for the annealing gain, which is exactly the missing ingredient exposed by P2. Add a WD-forgetting factor only if a held-out probe demands it. **Fit and validate on quenched probe endpoints, not on raw mid-schedule curves.**

### 4.2 Cooling-Exponent Sum Rule (Ambiguity 4) — retract as a law
Local log-slopes $d\ln X / d\ln(1-p)$ (`r6_out.txt`):

| Schedule | $\eta\lambda$ at p = 0.1 / 0.5 / 0.8 / 0.95 | recurrence $\Delta\theta_{\text{rec}}$ at p = 0.1 / 0.5 / 0.8 / 0.95 |
| :--- | :---: | :---: |
| q = 1.0, coupled(0.35) | 1.63 / 1.48 / 1.27 / 1.08 | 0.82 / 0.78 / 0.82 / 0.97 |
| q = 1.5, coupled(0.35) | 2.42 / 2.09 / 1.71 / 1.53 | 1.23 / 1.15 / 1.34 / 1.49 |
| q = 1.5, const | 1.50 (all) | 0.77 / 0.84 / 1.15 / 1.48 |
| q = 2.0, const | 2.00 (all) | 1.04 / 1.18 / 1.75 / 1.99 |

1. $q_{\text{WD,eff}}$ is not a constant: it runs from `0.65q` (early) to `0` (late). "$q_{\text{LR}} + q_{\text{WD}}$" is therefore schedule-dependent, not a number.
2. Late in training the hoop freezes (non-adiabatic), so the realized angle exponent tends to $q_{\text{LR}}$, not $(q_{\text{LR}} + q_{\text{WD}})/2$. The $\sqrt{2\eta\lambda}$ equilibrium formula is invalid exactly where the rule is applied.
3. The only quantitative support is the A/B optima, which disagree (1.65 vs 1.05) and lie below their own resolution (§4.1). There are **zero** direct data points for $q$ under coupled WD.
4. A side observation that *does* follow from the recurrence: by realized-angle exponent, `q = 1.0 coupled` ≈ `q = 1.5 const` (`synth`), and `q = 1.5 coupled` (`tempered`) sits between `q = 1.5` and `q = 2.0 const`. If the angle trajectory were the whole story, `linear_tempered` would land near `synth`.

**Proposed sharper formulation:** treat the schedule as choosing the realized trajectory $\Delta\theta_{\text{rec}}(p)$ (from the exact recurrence) and the LR-area functionals $(S_1, S_2)$. Optimize an explicit, probe-validated objective (§4.1) instead of an exponent-sum heuristic.

---

## 5. Linguistic / Statistical Robustness (Ambiguity 6)

- **Val NLL `tempered` vs `synth`:** a per-sentence re-evaluation on CPU reproduces `1.4061` / `1.4125`. Paired bootstrap over the 1,963 source pairs gives Δ = **`−0.0064`**, SE `0.0019`, 95% CI `[−0.0101, −0.0027]`, per-sentence win rate `53.3%`. This is robust to **val-set sampling**. It is *not* a seed-variance estimate: all runs use seed 42 with identical data order, and chaotic divergence between optimizer settings still makes the run-to-run noise floor unknown. I'd guess `~0.003–0.006` for a 60M model; measure it.
- **Test BLEU:** `37.15/37.42` vs `36.93/37.61`. The directions split (`+0.22`, `−0.19`), both well inside a typical ±0.4–0.5 bootstrap SE on 1,951 sentences, so it is a tie.
- **5-Axis Mastery:** `81.5%` vs `80.0%`, both `25/32 ✓`. With N = 32 graded probes, the SE is around 7 points, so a 1.5-point gap is noise.
- **`"hen"`:** $P$ = `26.5%` vs `25.9%`; `synth` has *more* greedy `"hen"` checkpoints (`26` vs `23`). `"sagde jo"` and `"will it?"` are single beam decodes (N = 1 each).
- **Verdict:** tempered's NLL edge is real at the val-sampling level, but there is **no** evidence for the "singular-subspace preservation (`FFNin = 81.3` vs `45.3`)" mechanism over the alternatives: gentler mid-run cooling, longer survival window, or norm-mediated attention-temperature differences (§1.3). The wording "#1 on both NLL and pragmatic mastery" (§4.5.2) and "confirming every prediction" (§5.1) should be softened.

### Doc/dossier inconsistencies to fix
- Law 6.2 still quotes `2.2089 / 248 checkpoints / R² = 0.9964 / RMSE = 0.0091`. Script `03` now gives `2.1711 / 282 / 0.99655 / 0.0088`.
- "1,050 checkpoints" (Law 6 intro) vs `1,063` (`04` output).
- `04` docstring says Model A gives hybrid `1.3813`; its output gives `1.3845`.
- $\Theta_0$ = 350 rad (Law 6.2) vs 900 rad (dossier).
- `linear_tempered` band spectrum `44.4k/45.4k/22.5k/6.4k` (doc) vs `44.9k/45.7k/22.6k/6.8k` (`02` output).
- "zero-parameter" for a fitted $C_{\text{eff}}$ is now justified by §2.1, but the doc should say why.

---

## 6. Recommendation: What to Run Next on the RTX 4090

1. **`flagship_linear_tempered_120k` — acceptable to launch, but reframe it.**
   - It is the **first-ever data point for $q$ under coupled WD**, so it is informative whatever happens.
   - It does **not** discriminate Model A from Model B: their predicted gap is below their own error.
   - **Pre-registered prediction (reviewer):** `val_nll = 1.413`, 80% interval `[1.403, 1.425]`, P(< 1.4061) ≈ 25%.
   - Reasoning:
     - every constant-WD comparison favoured $q \ge 1.5$ over $q = 1$ (`s2` vs `s0`: `−0.0135`; `synth` vs `d2z`: `−0.031`, of which about `−0.02` is the AdamW LR per Law 3);
     - by realized-angle exponent, linear-coupled ≈ `synth`;
     - the probes show low-LR time is inefficient, which helps linear (it spends only 22% of steps at `m < 0.22`, vs 36% for q = 1.5 and 47% for q = 2), so I widen the interval downward.
   - Expected trajectory: warmer than `tempered` by `+0.03–0.06` through ~105k, then a steep final plunge.
2. **More decisive mechanistic experiment (recommended next, on whichever GPU frees first): `flagship_tempered_120k` with a decoupled AdamW schedule.**
   - Keep Muon on `wsd_power(1.5)` + `coupled_lr(0.35)`. Put AdamW on its own slower decay, e.g. linear D2Z, or `wsd_power(1.0)` with its own peak `1.5e-3`. This needs a small `adamw_scheduler` option.
   - It isolates H3 directly and has real upside: Law 3's elasticity is about `−0.02` NLL per 2.5× AdamW LR, and tempered's AdamW averages only 41% of peak.
   - Prediction: `1.400–1.406` if H3 matters; `≈1.406–1.409` if it doesn't.
3. **Adopt cooldown probes as the standard schedule-comparison tool.** About 15–40 min of RTX 4090 time each (8k–20k steps) gives quenched, matched-compute answers that no global ODE fit can currently provide. Concrete cheap follow-ups:
   - `tempered@80k → 100k` vs `hybrid_200k@80k → 100k`, to pin down when the lead flips;
   - `hybrid_200k@134k`, quenched over 20k, to forecast its 200k endpoint early.
4. **Seed replicate** (`tempered` with `seed: 43`) when a GPU is free. Every schedule effect discussed here is `0.005–0.015` nats, and the training-noise floor is unmeasured.
5. **`flagship_hybrid_200k` endpoint forecast (reviewer):** `1.385–1.400` (centre `≈1.392`), using the steady `−0.0071/5k` glide plus a final linear-tail plunge. The `03` surface's `1.3755` is likely about `0.015` too optimistic (cf. P1).

---

## 7. Reproducibility (reviewer scratch, not committed)

| Script | Purpose |
| :--- | :--- |
| `r1_cpu_reanalysis.py` | `03`-surface LORO and temporal split, extrapolations, thermal-release slope decomposition, epoch-boundary slopes |
| `r2_whitenoise_muon.py` | white/AR(1)/signal gradient simulation through `polyglot.optim.muon.Muon` (4090) |
| `r3_archive_audit.py` | 76 archived checkpoints: family norms, recurrence ratio, embedding/γ, $\cos(W, -\mathrm{polar}(B))$ (4090) |
| `r4_cooldown_probe.py` | Trainer-based quench probes P1–P4 (4090; outputs in `/tmp/rv_probe`, no repo writes) |
| `r5_probe_predictions.py` | pre-registered `03`/A/B predictions for the probes |
| `r6_sumrule.py` | local exponents and band sensitivity to $R_0$ |
| `r7_val_bootstrap.py` | per-sentence paired bootstrap of val NLL (CPU) |
