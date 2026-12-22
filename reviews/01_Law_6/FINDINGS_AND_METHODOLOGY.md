# Law 6 Deep-Dive: Findings, Derivation Methodology, and Open Ambiguities

*Prepared by Orchestrator (`9de72506-78f8-4195-a46a-28c60dfaf744`) at commit `cd17742` for independent critical review.*

---

## 1. The Empirical Puzzle That Motivated This Deep-Dive

In [docs/OPTIMIZER_LAWS_AND_DYNAMICS.md](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) (**Law 5**), we designed a $C^1$-smooth two-regime quadratic-to-linear schedule (`scheduler: wsd_hybrid` in [src/polyglot/optim/scheduler.py](../../src/polyglot/optim/scheduler.py#L70-L84)):
- **Original hypothesis (Law 5)**: `s2_quad_lr` (`(1 - p)^2` with constant `wd = 0.025`) achieved the fastest Epoch-1 convergence of our `60k` sweep (`1.5483` at `46k`), then flattened over `46k → 60k` (`1.4922`) because once $m(p) < 0.15$, $\|W_t\|_F$ stopped shrinking and actual angular step size $\Delta\theta_t = \eta_t C / \|W_t\|_F$ collapsed quadratically (`< 10` rad over the tail). We hypothesized that joining a steep quadratic Phase-1 ramp down to `m_k = 0.22` at knee `p_k` (`p_k = 0.36` on `120k`; `p_k = 0.25` on `200k`) onto a linear Phase-2 glide (`c_lin * (1 - p)`), *combined with* Tempered Coupled Weight Decay (`muon_wd_schedule: coupled_lr`, `muon_wd_min_ratio: 0.35`) and fast AdamW (`adamw_lr = 1.5e-3`), would get `s2_quad_lr`'s fast start **without** late flattening.

**What actually happened when we ran `flagship_hybrid_120k` and `flagship_hybrid_200k`:**
1. **Phase 1 (`1k → 45k`)**: Both hybrid runs jumped out to an all-time record early lead (`flagship_hybrid_200k` reached `1.6208` at `45k` vs. `flagship_tempered_120k`'s `1.7389`, a `-0.118` NLL lead!).
2. **Phase 2 (`50k → 129k`)**: Immediately past the knee, **both hybrid runs bent sharply into a shallow crawl (`~ -0.0073` NLL per `5,000` steps)**—reproducing the exact mid-run flattening we were trying to avoid!
   - Meanwhile, **`flagship_tempered_120k`** (`wsd_power(1.5)` + `coupled_lr(0.35)` + `adamw = 1.5e-3`) dove smoothly past `flagship_hybrid_200k` at `s = 81,000` and finished at **`val_nll = 1.4061`** (`#1` all-time record; held-out `TEST` BLEU **`37.15 / 37.42`**, chrF2++ **`56.94 / 58.02`**, 32-probe 5-Axis Mastery **`81.5%`**), followed closely by constant-WD **`flagship_synth_120k`** (`wsd_power(1.5)` + const `wd = 0.025`, `val_nll = 1.4126`, `TEST` BLEU `36.93 / 37.61`).
   - User terminated `flagship_hybrid_120k` at `s = 60,000` (`val_nll = 1.5612`, `best = 1.5578 @ 59k`) on the RTX 4090 so we can pivot to `configs/flagship_linear_tempered_120k.yaml` (`wsd_linear`, $q_{\text{LR}} = 1.00$), while `flagship_hybrid_200k` continues running on the RTX 5090 (currently past `s = 129,000 / 200,000`, `val_nll = 1.4815`).

Before launching `flagship_linear_tempered_120k` on the RTX 4090, we paused to derive a unified mathematical theory of all five observed curve shapes (`wsd50` plateau, `wsd_linear` late plunge, `s2_quad_lr` tail freeze, `wsd_hybrid` post-knee crawl, and `wsd_power(1.5)` dominance).

---

## 2. Step-by-Step Derivation Trail (How We Arrived at Law 6)

Every calculation below corresponds directly to one of the four scripts in `reviews/01_Law_6/scripts/` and its captured output in `reviews/01_Law_6/outputs/`.

### Step 1 — Direct Tensor, SVD & Sub-Surface Logit Audit on RTX 4090
- **Script**: [scripts/01_audit_4090_geometry.py](scripts/01_audit_4090_geometry.py) → [outputs/01_audit_4090_geometry.txt](outputs/01_audit_4090_geometry.txt)
- **What we measured**: Loaded `best.pt` across all 13 augmented runs on `cuda:0` (RTX 4090) and computed:
  1. Mean Frobenius norm across 4 Muon parameter families (`QK` `512×512`, `VO` `512×512`, `FFNin` `1792×512`, `FFNdn` `512×1792`), mean Spectral norm $\sigma_{\max}$, mean Stable Rank $\|W\|_F^2 / \sigma_{\max}^2$, and mean training `grad_norm`.
  2. AdamW `shared_embedding.weight` Frobenius norm, frequent (`IDs 6..1006`) vs. rare (`IDs 14000..16384`) BPE row L2 norms, hidden `RMSNorm` gains, final `decoder_norm` gain $\gamma_{\text{dec}}$, and composite output logit inverse-temperature $\beta_{\text{out}} = \overline{\|e_v\|}_2 \cdot \bar{\gamma}_{\text{dec}}$.
  3. Teacher-forced conditional probabilities $P(\text{"hen"} \mid \text{"- En af os skal"})$ vs. $P(\text{"til"} \mid \text{"- En af os skal"})$, full sequence log-likelihoods for `skal/må [hen] til bilen...`, and `beams=4` decodes at `length_penalty ∈ {0.6, 1.0}`.
  4. Held-out `TEST` (`1,951` leak-free `opus-100` pairs, `beams=4`, `α=0.6`) head-to-head via `uv run polyglot evaluate --checkpoint checkpoints/flagship_synth_120k/best.pt --compare checkpoints/flagship_tempered_120k/best.pt --split test --beams 4 --device 4090`.

### Step 2 — Zero-Parameter Discrete Radial Recurrence & 4-Band Angular Residence
- **Script**: [scripts/02_radial_and_band_spectrum.py](scripts/02_radial_and_band_spectrum.py) → [outputs/02_radial_and_band_spectrum.txt](outputs/02_radial_and_band_spectrum.txt)
- **How we arrived at it**:
  - Instead of assuming instantaneous equilibrium $R_t = R^*(t) = \frac{C}{\sqrt{2}}\sqrt{\eta_t / \lambda_t}$ (which breaks whenever $\eta_t\lambda_t$ becomes small), we integrated the exact 1D normalized variance recurrence from step `0` to `T` with $R_0 / C_{\text{eff}} = 1.0$:
    $$r_{t+1}^2 = (1 - \eta_t \lambda_t)^2 r_t^2 + \eta_t^2, \qquad r_t \equiv R_t / C_{\text{eff}}$$
  - Multiplying $r_t$ by a **single global constant** $C_{\text{eff}} = 240.0$ predicted `FFNin` Frobenius norms at `best.pt` across all 13 runs (`39.4` to `136.4`) with **mean absolute relative error `1.89%` (max `4.10%`; `+0.42%` on `flagship_tempered_120k`)**!
  - We then computed:
    1. **Exact weight-decay survival factor** $S_{\text{surv}}(s \to T) = \exp(-\sum_{u=s}^{T-1} \eta_u\lambda_u)$, measuring what fraction of a raw displacement written at step $s$ survives multiplicative `(1 - η_u λ_u)` shrinkage to step $T$.
    2. **4-band angular residence** of $\Delta\theta_{\text{coh}}(t) = \eta_t / r_t$ across `Hot (> 1.15°)`, `Mid (0.55°–1.15°)`, `Fine (0.15°–0.55°)`, and `Quench (<= 0.15°)`.
  - **Key structural observation**: `flagship_hybrid_120k` and `flagship_hybrid_200k` spent only **`12.8k–14.5k` steps (`302–346` rad, `~0.35` epochs!)** in `Hot` and `25.6k–29.9k` steps (`357–414` rad) in `Mid`, dumping `65k–127k` steps into `Fine` before completing a single pass over the `38,226`-step corpus—whereas `flagship_tempered_120k` (`32.2k / 41.2k / 29.7k / 17.0k`) and `flagship_synth_120k` (`45.6k / 41.6k / 21.4k / 11.4k`) distributed steps evenly across macro, mid, and fine bands.

### Step 3 — Local Two-State Basin-Odometer + Reversible Thermal Jitter Fit (and Its Out-of-Family Breakdown)
- **Script**: [scripts/03_two_state_coupled_regression.py](scripts/03_two_state_coupled_regression.py) → [outputs/03_two_state_coupled_regression.txt](outputs/03_two_state_coupled_regression.txt)
- **How we arrived at it**:
  - Initially, we asked whether `flagship_tempered_120k`, `flagship_hybrid_120k`, and `flagship_hybrid_200k` (which share identical data, model, `adamw_lr = 1.5e-3`, and `coupled_lr(0.35)` rules, varying *only* LR schedule shape) lie on a single state surface separating **irreversible basin progress** $\int_0^t \eta_s\,ds$ from **instantaneous reversible thermal jitter** $\Delta\mathcal{L}_{\text{thermal}}(\eta_t)$:
    $$\mathcal{L}_{\text{val}}(t) \approx 2.1711 - 0.0420 \ln\!\left(\int_0^t \eta_s\,ds\right) - 0.0426 \ln t + 1.0725\sqrt{\eta_t} + 20.9639\,\eta_t$$
  - Across all **`282` post-10k checkpoints** of those 3 runs (now up to `s = 129,000` on `flagship_hybrid_200k`!), this 5-parameter OLS surface achieves **$R^2 = 0.99655$, `RMSE = 0.0088` NLL** (predicting `flagship_hybrid_200k` at `s = 129,000` as **`1.4823` vs. actual `1.4815`**, within `0.0008` NLL!).
  - It immediately illuminated the **thermal-quench illusion**: peak $\eta_0 = 0.0175$ carries **`+0.509` NLL** of reversible jitter elevation, and dropping to `22%` LR at the knee cashed in **`71.1%` (`-0.362` NLL)** of that reversible quench early!
  - **Self-falsification check**: Before trusting unweighted $\int_0^t \eta\,ds$ globally, we tested that formula out-of-family ([outputs/03_two_state_coupled_regression.txt](outputs/03_two_state_coupled_regression.txt#L10-L18)): it **failed badly** on `augmented_wsd50_60m` (predicting `1.3656` vs. actual `1.4741`, `err = -0.1085`, because `wsd50` has huge $\int\eta\,dt = 1,557.5$!) and inverted `s2_quad_lr` vs. `s0_d2z_anchor`. That falsification forced us to incorporate **weight-decay exponential forgetting**.

### Step 4 — Global Zipf-Langevin Learning-vs-Forgetting ODEs (`Model A` vs. `Model B`)
- **Script**: [scripts/04_zipf_langevin_odes.py](scripts/04_zipf_langevin_odes.py) → [outputs/04_zipf_langevin_odes.txt](outputs/04_zipf_langevin_odes.txt)
- **How we arrived at it**:
  - Modeling a log-spaced Zipfian bank of linguistic feature firing probabilities $f_k \in [2 \times 10^{-5},\; 4 \times 10^{-2}]$ alongside AdamW token-frequency tiers, fast thermal jitter ($\sqrt{\Delta\theta_t}, \Delta\theta_t$), high-$\Delta\theta$ curvature scar (`> 1.75°`), and container-radius boundary penalties (`R < 0.23` over-compression, `R > 0.45` inertia), solved by Non-Negative Least Squares (NNLS) across **all `1,063` checkpoints (`step >= 3,000`) of all 13 augmented runs**:
    1. **Model A (Pure Independent-Mode Zipf-Langevin)**: Each mode $e_k \in [0, 1]$ evolves independently via $\dot{e}_k = -\alpha f_k \Delta\theta_t e_k + \beta \eta_t\lambda_t (1 - e_k)$. Global fit: **$R^2 = 0.99043$, `RMSE = 0.0236` NLL**, `LORO-CV Endpoint RMSE = 0.0378` NLL.
    2. **Model B (Cascaded Hierarchical Zipf-Langevin)**: Modes can only relax down to an upstream hidden-subspace misalignment floor $u_{\text{err}}(t) = \exp(-\Theta(t) / \Theta_0)$ ($\Theta_0 = 900\text{ rad}$), reflecting that fine compositional features cannot lock in until upstream cross-attention/encoder subspaces finish coarse rotation. Global fit: **$R^2 = 0.99144$, `RMSE = 0.0223` NLL**, `Endgame (>=30k) RMSE = 0.0198` NLL (improved over Model A's `0.0235`), **but `LORO-CV Endpoint RMSE = 0.0605` NLL** (worse than Model A on held-out endpoints!).

---

## 3. Six Explicit Ambiguities & Potential Flaws for the Reviewer to Attack

We want an **unvarnished, adversarial check** on the root causes before committing hundreds of thousands of GPU steps to the new law. Here are the six sharpest ambiguities and potential confounds we identified during our analysis:

### Ambiguity 1 — `Model A` vs. `Model B` Disagreement & Unweighted Early-Loss Dominance in Global NNLS
Look closely at [outputs/04_zipf_langevin_odes.txt](outputs/04_zipf_langevin_odes.txt):
- **Opposite extrapolations on `wsd_hybrid` and $q_{\text{LR}}^*$**:
  - **Model A** (independent modes) predicts `wsd_hybrid(0.36, 0.22)` would reach **`1.3845`** at `120k` (beating `tempered_120k`'s `1.3954`!) and places optimal power-law $q_{\text{LR}}^* \approx 1.65$ (`1.3952` vs. `1.4027` at $q_{\text{LR}} = 1.00$). Yet when `flagship_hybrid_200k` is held out in Leave-One-Run-Out CV, Model A predicts `1.4208` at `s = 129,000` whereas `flagship_hybrid_200k` is actually sitting at **`1.4815`** (`-0.0607` NLL too optimistic!).
  - **Model B** (cascaded upstream $\Theta(t)$) fixes `wsd_hybrid` (`1.4277` at `120k`; `1.5107` vs. `1.4815` at `129k` on `hybrid_200k`) and shifts the `120k` minimum down to **$q_{\text{LR}}^* \approx 1.00\text{–}1.10$** (`1.4115` vs. `1.4142` at $q_{\text{LR}} = 1.50$). **However**, Model B has systematically negative endpoint errors (`-0.05` to `-0.09` NLL too optimistic!) on constant-WD linear runs (`s0_d2z_anchor`: `1.4324` vs. `1.5057`; `augmented_d2z_60m`: `1.3887` vs. `1.4433`; `augmented_wsd50_60m`: `1.3842` vs. `1.4741`), hurting its LORO-CV endpoint RMSE (`0.0605` vs. `0.0378`)!
- **Likely statistical culprit**: Across `step ∈ [3k, 120k]`, `val_loss` spans `~2.85 → 1.40` (`1.45` nats). Unweighted least squares across all `1,063` checkpoints spends most of its leverage fitting the `2.85 → 1.75` early curve rather than the `0.03`-nat endgame spread (`1.406` vs. `1.443`), and 23 correlated exponential basis functions can trade off weights even under non-negativity (`10/23` active).
- *Question for Reviewer*: If you re-weight or restrict fitting to endgame dynamics, or formulate a lower-DOF ODE, which physical mechanism actually survives out-of-sample cross-validation?

### Ambiguity 2 — The Shared Multiplier Confound: Muon Angular Starvation vs. Post-Knee AdamW Interface Throttling!
Inspect [src/polyglot/optim/muon.py](../../src/polyglot/optim/muon.py#L580-L588) (`HybridMuonAdamW.set_lr_multiplier`):
```python
for group in self.param_groups:
    group["lr"] = float(group["initial_lr"]) * multiplier
```
A single scalar `multiplier = LRSchedule.multiplier(step)` scales **both Muon AND AdamW** simultaneously!
- In Law 3 (`S6 → S0 → S5`), we proved that starving AdamW (`adamw_lr = 2.4e-4` in `s6_slow_adamw` vs. `1.5e-3` in `s5_fast_adamw`) degrades `60k` validation NLL by `+0.0416` NLL and forces `decoder_norm.weight` ($\bar{\gamma}_{\text{dec}}$) to spike upward to compensate for sluggish `tok_emb` norms.
- When `flagship_hybrid_200k` hit its `m_k = 0.22` knee at `s = 50,000`, it didn't just drop Muon LR—**it throttled `adamw_lr` to `1.5e-3 × 0.22 = 3.3e-4` at `50k` (`2.1e-4` at `117k`, averaging `1.65e-4` across steps `50k..200k`—slower than `s6_slow_adamw`!)**.
- Look at `Table 2.2` and [outputs/01_audit_4090_geometry.txt](outputs/01_audit_4090_geometry.txt#L86-L92) for `flagship_hybrid_200k` advancing from `113k → 129k`: `tok_emb` Frobenius norm actually *shrank* from `242.8 → 236.2` (`freq = 1.779 < rare = 1.848`), while **`dec_norm_γ` climbed even higher from `2.291 → 2.511 ± 0.41` ($\beta_{\text{out}} = 4.62$, by far the highest `dec_norm_γ` compensation of any run in the project!)**.
- *Question for Reviewer*: How much of `wsd_hybrid`'s post-knee crawl is actually **Muon `Hot/Mid` angular starvation** (Law 6.3) versus **post-knee AdamW embedding/thermostat starvation** (Law 3 triggered by a shared steep Muon schedule)? Note also that `03_two_state_coupled_regression.py` fits `tempered_120k`, `hybrid_120k`, and `hybrid_200k` jointly to `RMSE = 0.0088` NLL using *only* $\ln(\int\eta\,ds)$, $\ln t$, and $\Delta\mathcal{L}_{\text{thermal}}(\eta_t)$—Wait: if `03_two_state_coupled_regression.py` already explains `hybrid_200k`'s `50k → 129k` trajectory to **`0.0061` NLL RMSE** *without* any "permanent early cooling damage" term, does `hybrid_200k` actually have permanent subspace starvation, or is it simply accumulating $\int\eta\,ds$ slowly during its low-LR Phase 2 glide (and would catch up once $\ln\int\eta$ + final quench finish at `200k`)?! **Check this carefully!** Look at `03_two_state_coupled_regression.py`: what does that `0.0088`-RMSE surface predict `flagship_hybrid_200k` will hit at `s = 200,000` (`η_T → 0`), and what does it predict `flagship_linear_tempered_120k` will hit at `s = 120,000`?!

### Ambiguity 3 — Single-Step Step Norm $C_0 = \sqrt{1792} = 42.33$ vs. Empirical $C_{\text{eff}} = 240.0$ (`5.67×` Factor!)
In [src/polyglot/optim/muon.py](../../src/polyglot/optim/muon.py#L225-L238) and `Muon.step` ([lines 364–395](../../src/polyglot/optim/muon.py#L364-L395)):
- `Polar Express(8)` produces a matrix $O_t$ with all `512` singular values $\approx 1.000$, so $\|O_t\|_F = \sqrt{512} \approx 22.627$ (and `NorMuon` lines `378–381` strictly preserves $\|O_t\|_F$).
- For `FFNin` (`1792 × 512`), `compute_muon_lr_scale("spectral")` multiplies `lr` by $\sqrt{1792 / 512} = \sqrt{3.5} = 1.8708$, so the **actual single-step Frobenius displacement** is $\eta_t C_0$ with **$C_0 = \sqrt{1792} = 42.332$** (and for `512 × 512` `QK`/`VO` and `512 × 1792` `FFNdn`, `scale = 1.0`, so $C_0 = \sqrt{512} = 22.627$).
- Why, then, does the uncorrelated random-walk recurrence $R_{t+1}^2 = (1 - \eta_t\lambda_t)^2 R_t^2 + \eta_t^2 C_{\text{eff}}^2$ require **$C_{\text{eff}} = 240.0 = 5.67 \times C_0$** (and `~100 = 4.4 × C_0` on `QK`) to match measured Frobenius norms to `1.89%` across all 13 runs?
- **Green-Kubo / Momentum Autocorrelation Hypothesis**: Because `Muon` uses Nesterov momentum $\mu = 0.95$, consecutive orthogonalized updates $O_t, O_{t-k}$ are positively autocorrelated over $\tau_{\text{coh}} \sim 30$ steps ($\mathbb{E}\langle W_t, -O_t\rangle > 0$). An AR(1) update process with autocorrelation $\rho_{\text{eff}} = 0.9397$ inflates stationary variance by $\kappa = \frac{1 + \rho}{1 - \rho} = 32.14 = 5.67^2$ while keeping the *time dependence* of $R_t^2$ identical whenever $\tau_{\text{coh}} \ll (\eta\lambda)^{-1}$!
- **Consequence & test**: If single-step displacement is $\eta_t C_0$ while $\|W_t\|_F \approx R_t$ scales with $C_{\text{eff}} = 5.67\,C_0$, then **single-step** angular rotation is `5.67×` smaller (`~0.30°/step` at peak, not `1.69°/step`; `1.69°` is the *coherence-horizon* sweep over `~6` steps or effective $\sqrt{\kappa}$-scaled step!). Furthermore, archived checkpoints `step_004000.pt ... step_120000.pt` in `/run/media/th/Library/scratch/polyglot/checkpoints/<run>/` let you check directly on the RTX 4090 whether $\|W_t\|_F / r_t$ is actually constant (`≈ 240`) *throughout the middle of training* (`4k → 120k`), or whether $\rho_{\text{eff}}(t)$ drifts across epochs and schedules!

### Ambiguity 4 — Affine Floor in `coupled_lr(0.35)` vs. the Additive Sum Rule $q_{\text{LR}} + q_{\text{WD}} \approx 1.75$
In Law 6.3, we wrote $\Delta\theta^*(p) = \sqrt{2\eta(p)\lambda(p)} \propto (1 - p)^{(q_{\text{LR}} + q_{\text{WD}})/2}$ and treated `coupled_lr` with `min_ratio = 0.35` ($\lambda(p) = \lambda_0[0.35 + 0.65(1 - p)^{q_{\text{LR}}}]$) as contributing "$q_{\text{WD,eff}} \approx 0.65$".
- Mathematically, near $p = 0$, $\frac{d\ln\lambda}{d\ln(1-p)} = 0.65\,q_{\text{LR}}$ (*multiplicative* with $q_{\text{LR}}$, so at $q_{\text{LR}} = 1.5$ initial slope is $0.975$, whereas at $q_{\text{LR}} = 1.0$ initial slope is $0.65$!), and near $p \to 1$, $\lambda(p) \to 0.35\lambda_0$ so local $q_{\text{WD}}(p) \to 0$!
- *Question for Reviewer*: Is the "Cooling-Exponent Sum Rule" a sound physical invariant, or should it be replaced by a cleaner exact functional (e.g., matching early slope $1.65\,q_{\text{LR}}$ vs. tail exponent, or optimizing an explicit integral objective)?

### Ambiguity 5 — Epoch-1 Boundary (`38,226` Steps) Mutual-Information Knee vs. Schedule Knee
Every `augmented_da_en` run has `38,226` steps/epoch (`11.11M` pairs at `32,768` bidirectional tokens/step).
- `flagship_hybrid_120k`'s knee was at `s = 43,920` (`1.15` ep) and `flagship_hybrid_200k`'s knee was at `s = 51,875` (`1.36` ep)—both right around the **Epoch 1 → Epoch 2 transition** where the model finishes seeing novel sentences for the first time!
- *Question for Reviewer*: Comparing $-\Delta\mathcal{L}/\Delta t$ across `25k → 38k` vs. `38k → 55k` on smooth schedules (`augmented_d2z_60m`, `flagship_tempered_120k`, `flagship_synth_120k`) against `flagship_hybrid_{120k,200k}`, how much of the slope bend around `40k–50k` is an intrinsic **Epoch-1 completion kink** vs. the `wsd_hybrid` schedule knee?

### Ambiguity 6 — Causal Attribution of `"hen"` / `"sagde jo"` Preservation (`FFNin = 81.3` vs. $\beta_{\text{out}}$ vs. Run Variance)
At `120k` steps, **both** `flagship_tempered_120k` (`FFNin = 81.3`, $\beta_{\text{out}} = 3.88$) and constant-WD `flagship_synth_120k` (`FFNin = 45.3`, $\beta_{\text{out}} = 3.64$) emit `"- En af os skal hen til bilen..."` on `Car #2` (`P("hen" | "skal") = 26.5%` vs. `25.9%`! In fact `flagship_synth_120k` had `26/120` greedy `"hen"` checkpoints vs. `flagship_tempered_120k`'s `23/120`!). Where they differed on Beam-4 was `"Jeg sagde jo..."` (`tempered` kept `"jo"`, `synth` omitted `"jo"`), `"will it?"` (`tempered` kept `"will it?"`, `synth` omitted), and overall 5-Axis Mastery (`81.5%` vs. `80.0%`) + Val NLL (`1.4061` vs. `1.4126`).
- *Question for Reviewer*: Did Tempered Hoop Relaxation (`coupled_lr(0.35)`) genuinely win via singular-subspace preservation (`FFNin = 81.3` vs. `45.3`), or via gentler mid-run angular cooling / reduced weight-decay forgetting (`1.68` ep `10%`-survival window vs. `1.28` ep), and how statistically robust is the `+0.0065` NLL / `+1.5%` Mastery edge?
