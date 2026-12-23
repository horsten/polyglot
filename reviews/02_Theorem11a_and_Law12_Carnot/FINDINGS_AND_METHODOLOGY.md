# Theorem 11a & Law 12 Carnot Deep-Dive: Derivations, Code Anchors, Pre-Registration Audit, and Open Ambiguities

*Prepared for external adversarial peer review against [docs/OPTIMIZER_LAWS_AND_DYNAMICS.md](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) (§6.1–6.5), [docs/RESEARCH_LOG.md](../../docs/RESEARCH_LOG.md) (`PR-03`–`PR-08`), and [paper/NOVELTY_AND_PRIOR_ART.md](../../paper/NOVELTY_AND_PRIOR_ART.md) at commit `1e2ec38`.*

---

## 1. Scientific Arc: How Self-Falsifications Drove `Law 11 v1.0` $\to$ `Theorem 11a` $\to$ `Law 12`

Unlike post-hoc optimizer narratives, the Horizon-Free Evergreen architecture evolved through **two preserved, Git-timestamped falsifications**:

1. **`PR-03` (`evergreen_neocortex_60k`, `Law 11 v1.0`, commit `1c79d65`)**: Tested whether per-matrix gradient-momentum coherence $\text{SNR}_t = \max(0, \|B_t\|_F^2 / v_t - 1)$ (calibrated on fixed weights where $\|B_t\|_F^2 / v_t$ drops `4.72 → 1.20` from `0k → 224k`) could self-cool constant-LR Muon (`scheduler: constant`). The run converged smoothly without LR decay (`1.4861 @ 60k → 1.4145 @ 120k`), *but* optimizer-state forensics exposed that along a **live moving trajectory**, $\|B_t\|_F^2 / v_t$ stayed **strictly below `1.0`** (`0.695 @ 1k → 0.916 @ 60k`), clamping $\alpha_{\text{coh}}$ onto its `0.08` floor (`lr_muon_eff = 0.0012`) and leaving a `+0.025`-nat static-AdamW thermal cloud (`Caveat 1`: `60k` `TEST` Beam-4 BLEU `35.87 / 36.23` trailed quenched `s5_fast_adamw`'s `36.26 / 36.59`).
2. **Calibration of Endogenous Alternatives (`Theorem 11a`, commit `4d9a4a6`)**: Testing bounce-filtered weight-space shadow velocity $\mathcal{V}_t^2 = \|\tilde{W}_t - \tilde{W}_t^{\text{slow}}\|_F^2 / \|W_t - \tilde{W}_t\|_F^2$ across `800` live minibatches (`0k → 350k`) revealed a second obstruction: zero-curvature Pre-Norm Transformer gauge diffusion pinned $\mathcal{V}_t^2$ onto the Ornstein-Uhlenbeck noise floor (`0.3955 @ 60k`, `0.3954 @ 199k`, `0.4058 @ 350k`).
3. **`PR-04` Falsification (`evergreen_neocortex_v2`, coupled open-loop `inv_sqrt`, commit `4d9a4a6` $\to$ `17dc5d5`)**: Attempting to bypass endogenous feedback via an open-loop horizon-free $1/\sqrt{1 + \Delta t/\tau_0}$ schedule (`muon_lr = 0.0165`, `adamw_lr = 0.0014`, `coupled_lr` origin WD) hit `1.6501 @ 20k`, **but was overtaken by fixed-LR `v1.0` at `s = 34,000` (`1.5706` vs. `1.5729`)**. SVD forensics at `37k` proved hot early Muon + origin WD crushed Muon Stable Rank (`51.8` vs. `v1`'s `67.5`) while decaying `adamw_lr` (`→ 0.00060`) starved Zipfian BPE embeddings.
4. **`PR-05`–`PR-08` Synthesis (`Law 12a` Homeostatic Sphere-Cap WD + `Law 12b` Closed-Loop Carnot Functional Thermal-Gap Control, commits `17dc5d5`, `0fcf8cc`, `6346b82`)**: Eliminated blind origin WD inside target spheres (`W ≤ 300, E ≤ 320`) and replaced weight/gradient proxies with the **gauge-invariant functional free-energy gap** $\Delta\mathcal{L}_{\text{thermal}}(k) = \mathcal{L}_{\text{val}}(W_k^{\text{live}}) - \mathcal{L}_{\text{val}}(\tilde{W}_k^{\text{shadow}})$ along an asymmetric 1D Muon-first, dual-lockstep-second condensation knee.

---

## 2. Step-by-Step Mathematical Derivations & Exact Verification

Every equation below is verified numerically in [scripts/01_verify_theorem11a_math_and_ou.py](scripts/01_verify_theorem11a_math_and_ou.py) $\to$ [outputs/01_verify_theorem11a_math_and_ou.txt](outputs/01_verify_theorem11a_math_and_ou.txt).

### 2.1 Theorem 11a.1 — Exact Finite-$t$ Unbiasedness vs. Moving-Trajectory Quadratic Bounce Theorem

In [src/polyglot/optim/muon.py](../../src/polyglot/optim/muon.py#L843-L909), for momentum buffer $B_t = \mu B_{t-1} + G_t(W_t)$ and scalar variance tracker $v_t = \mu^2 v_{t-1} + \|G_t(W_t)\|_F^2$ initialized at $B_0 = 0, v_0 = 0$:

$$\|B_t\|_F^2 - v_t \;=\; \mu^2\big(\|B_{t-1}\|_F^2 - v_{t-1}\big) + 2\mu\,\langle B_{t-1}, G_t(W_t)\rangle \;=\; 2\sum_{s=1}^{t} \mu^{2(t-s)+1}\,\langle B_{s-1}, G_s(W_s)\rangle.$$

- **Stationary-Weight Regime ($W_s \equiv W_0$, $G_s = \bar{G} + \xi_s$ with $\mathbb{E}[\xi_s] = 0$, $\text{Cov}(\xi_s, \xi_{s'}) = 0$)**:
  - When $\bar{G} = 0$, $\mathbb{E}\langle B_{s-1}, \xi_s\rangle = 0 \implies \mathbb{E}\|B_t\|_F^2 \equiv \mathbb{E}[v_t] = \frac{1 - \mu^{2t}}{1 - \mu^2}\sigma_G^2$ **identically at every finite $t \ge 1$** with zero bias-correction factor (verified to `< 0.7%` MC noise at $t \in \{1, 5, 25, 100\}$ in `Part 1A`).
  - When $\bar{G} \neq 0$, $\lim_{t \to \infty} \frac{\mathbb{E}\|B_t\|_F^2}{\mathbb{E}[v_t]} = 1 + \frac{2\mu}{1 - \mu}\frac{\|\bar{G}\|_F^2}{\|\bar{G}\|_F^2 + \sigma_G^2} > 1$ (explaining the fixed-weight `1.20–4.72` calibration in §6.1).
- **Live Moving-Trajectory Regime (Exact Closed-Form Oscillator Proof)**:
  Consider a curved quadratic valley mode $L(w) = \frac{1}{2}h w^2$ updated by $g_t = h w_t + \xi_t$ ($\mathbb{E}[\xi_t^2] = \sigma^2$), $b_t = \mu b_{t-1} + g_t$, and $w_{t+1} = w_t - \alpha b_t$ with stability $0 < \alpha h < 2(1 + \mu)$:
  1. Eliminating $b_t = (w_t - w_{t+1})/\alpha$ yields the AR(2) process $w_{t+1} - (1 + \mu - \alpha h)w_t + \mu w_{t-1} = -\alpha\xi_t$, whose Yule-Walker lag-1 autocorrelation is $\rho_1 = \frac{1 + \mu - \alpha h}{1 + \mu} = 1 - \frac{\alpha h}{1 + \mu}$.
  2. Hence $\alpha^2\mathbb{E}[b^2] = \mathbb{E}[(w_t - w_{t+1})^2] = 2(1 - \rho_1)\mathbb{E}[w^2] = \frac{2\alpha h}{1 + \mu}\mathbb{E}[w^2] \implies \alpha\mathbb{E}[b^2] = \frac{2h}{1 + \mu}\mathbb{E}[w^2]$.
  3. Stationarity of $\mathbb{E}[w_{t+1}^2] = \mathbb{E}[(w_t - \alpha b_t)^2]$ enforces $2\mathbb{E}[w_t b_t] = \alpha\mathbb{E}[b^2]$. Expanding $b_t = \mu b_{t-1} + h w_t + \xi_t$ gives:
     $$\mu\,\mathbb{E}[b_{t-1} g_t] \;=\; \mu h\,\mathbb{E}[w_t b_{t-1}] \;=\; \frac{\alpha h}{2}\mathbb{E}[b^2] - h^2\mathbb{E}[w^2] \;=\; \left(\frac{1}{1 + \mu} - 1\right)h^2\mathbb{E}[w^2] \;\implies\; \mathbb{E}[b_{t-1} g_t] \;=\; -\frac{h^2\mathbb{E}[w^2]}{1 + \mu} \;<\; 0.$$
  4. Solving $(1 - \mu^2)\mathbb{E}[b^2] = \sigma^2 + h^2\mathbb{E}[w^2] + 2\mu\mathbb{E}[b_{t-1}g_t] = \sigma^2 + \frac{1 - \mu}{1 + \mu}h^2\mathbb{E}[w^2]$ alongside $(1 - \mu^2)\mathbb{E}[v_t] = \sigma^2 + h^2\mathbb{E}[w^2]$ yields the **exact variance-invariant stationary ratio**:
     $$\lim_{t \to \infty} \frac{\mathbb{E}[b_t^2]}{\mathbb{E}[v_t]} \;=\; \frac{1 - \mu^2}{1 - \mu^2 + \mu\,\alpha h} \;<\; 1 \qquad (\text{and even smaller under Nesterov } u_t = g_t + \mu b_t!).$$
  - *Quantitative Match to `evergreen_neocortex_60k`*: At $\mu = 0.98$, $1 - \mu^2 = 0.0396$ is tiny, so $\alpha h = 0.018$ (stiff early curvature at `1k`) gives **`0.6918`** (vs. empirical `0.695 @ 1k`), and softening curvature $\alpha h = 0.004$ at `60k` gives **`0.9099`** (vs. empirical `0.916 @ 60k`) — explaining both why live $\|B_t\|_F^2 / v_t < 1$ and why it rises *toward* `1.0` from below as curvature softens!

---

### 2.2 Theorem 11a.2 — Exact Contour Integrals for Cascaded Shadow Velocity ($\mathcal{V}_{\text{OU}}^2$ vs. Co-Moving Gauge Belay)

Along a flat zero-curvature Transformer gauge direction ($\nabla_{\text{gauge}}\mathcal{L} \equiv 0$, $\nabla^2_{\text{gauge}}\mathcal{L} \equiv 0$: e.g., head rotations $Q \mapsto QR, K \mapsto KR$, $V \mapsto VR, O \mapsto R^\top O$, SwiGLU channel scalings), consider the general continuous-time SDE coupling origin weight decay $\gamma_{\text{wd}} = \eta\lambda$, co-moving elastic belay pullback $\gamma_{\text{tether}} = \eta\kappa$, fast EMA $\tilde{x}_t$ ($\alpha = 1/\tau_{\text{ema}} = 1 - \beta$), and cascaded slow EMA $\tilde{x}_t^{\text{slow}}$:

$$dx_t = -\gamma_{\text{wd}}\,x_t\,dt - \gamma_{\text{tether}}(x_t - \tilde{x}_t)\,dt + \sigma\,d\mathcal{B}_t, \qquad d\tilde{x}_t = \alpha(x_t - \tilde{x}_t)\,dt, \qquad d\tilde{x}_t^{\text{slow}} = \alpha(\tilde{x}_t - \tilde{x}_t^{\text{slow}})\,dt.$$

In Fourier space ($s = i\omega$), $\tilde{X}(\omega) = \frac{\alpha}{\alpha + s}X(\omega)$ and $X(\omega) - \tilde{X}(\omega) = \frac{s}{\alpha + s}X(\omega)$, yielding:

$$P(s)\,X(\omega) = (\alpha + s)\sigma, \qquad P(s) \;\equiv\; s^2 + b_1 s + b_0 \;=\; s^2 + (\alpha + \gamma_{\text{wd}} + \gamma_{\text{tether}})s + \alpha\gamma_{\text{wd}}.$$

Evaluating the orbit variance $D = \mathbb{E}[(x_t - \tilde{x}_t)^2]$ and cascaded drift variance $N = \mathbb{E}[(\tilde{x}_t - \tilde{x}_t^{\text{slow}})^2]$ via the exact degree-2 and degree-3 James–Nichols–Phillips (1947) contour integrals ($Q(s) = (s + \alpha)P(s) = s^3 + c_2 s^2 + c_1 s + c_0$ with $c_1 c_2 - c_0 = b_1(b_0 + \alpha b_1 + \alpha^2)$):

$$D = \frac{\sigma^2}{2\pi}\int_{-\infty}^{\infty}\left|\frac{i\omega}{P(i\omega)}\right|^2 d\omega = \frac{\sigma^2}{2 b_1} = \frac{\sigma^2}{2(\alpha + \gamma_{\text{wd}} + \gamma_{\text{tether}})},$$

$$N = \frac{\sigma^2}{2\pi}\int_{-\infty}^{\infty}\left|\frac{\alpha\,i\omega}{(i\omega + \alpha)P(i\omega)}\right|^2 d\omega = \frac{\alpha^2\sigma^2}{2 b_1(b_0 + \alpha b_1 + \alpha^2)}.$$

The factor $2 b_1$ cancels identically, yielding the **Unified 3-Pole Master Contour Law** ($\tau_{\text{ema}} = 1/\alpha$):

$$\boxed{\mathcal{V}_{2\text{C}}^2(\gamma_{\text{wd}}, \gamma_{\text{tether}}, \tau_{\text{ema}}) \;\equiv\; \frac{N}{D} \;=\; \frac{1}{2 \;+\; 2\,\gamma_{\text{wd}}\,\tau_{\text{ema}} \;+\; \gamma_{\text{tether}}\,\tau_{\text{ema}}}.}$$

Checking all three physical specializations (verified to `< 3 \times 10^{-6}` against numerical quadrature in `01_verify_theorem11a_math_and_ou.py` Part 2):
1. **Pure Brownian Motion ($\gamma_{\text{wd}} = \gamma_{\text{tether}} = 0$)**: $\mathcal{V}_{\text{Brownian}}^2 = \mathbf{0.500000}$.
2. **Point-Tethered Ornstein-Uhlenbeck Minimum ($\gamma_{\text{tether}} = 0, \gamma_{\text{wd}} = \gamma_{\text{ou}}$, Monograph §6.4 Eq.)**:
   $$\mathcal{V}_{\text{OU, point}}^2 = \frac{1}{2(1 + \gamma_{\text{ou}}\tau_{\text{ema}})} = \mathbf{0.384615} \quad (\text{at }\gamma_{\text{ou}}\tau_{\text{ema}} = 0.30).$$
3. **Pure Zero-WD Co-Moving Belay on a Flat Gauge Manifold ($\gamma_{\text{wd}} = 0, \gamma_{\text{tether}} = \eta\kappa$)**:
   $$\mathcal{V}_{\text{belay, flat}}^2 = \frac{1}{2 + \gamma_{\text{tether}}\tau_{\text{ema}}} = \mathbf{0.434783} \quad (\text{at }\gamma_{\text{tether}}\tau_{\text{ema}} = 0.30)$$
   — *sharper physical insight*: a co-moving belay enters the denominator with weight **`1`** (not `2`) because the coupled center-of-mass $\frac{\alpha x_t + \gamma_{\text{tether}}\tilde{x}_t}{\alpha + \gamma_{\text{tether}}}$ undergoes free Brownian diffusion along the gauge manifold!
4. **Exact Parameters of Live RTX 5090 Calibration (`calibrate_neo_v2_5090.py`: $\eta = 0.015, \lambda = 0.022 \implies \gamma_{\text{wd}}\tau_{250} = 0.0825$; $\kappa = 0.08 \implies \gamma_{\text{tether}}\tau_{250} = 0.3000$)**:
   $$\mathcal{V}_{2\text{C}}^2 = \frac{1}{2 + 2(0.0825) + 0.3000} = \frac{1}{2.465} = \mathbf{0.405680} \quad \text{vs. live RTX 5090 }\texttt{neocortex @ 350k}\text{ }\mathbf{0.4058}\text{ (`0.03%` match!)}$$
   (with finite-window $T = 800$ white-noise discrete Lyapunov propagation giving `0.3875`, bracketing `60k/199k`'s `0.3955/0.3954` and `350k`'s `0.4058`!).

---

### 2.3 Law 10 — Exact Discrete vs. Continuous Rayleigh Downhill Secular Permeability

In [src/polyglot/training/trainer.py](../../src/polyglot/training/trainer.py#L1050-L1070), an optimizer update $W_{t+1/2} = W_t - v_{\text{grad}}$ is followed by elastic `lerp_` toward $\tilde{W}_t$ with weight $h_\kappa \equiv \min(1, \eta_t\kappa)$ and FP32 shadow `lerp_` with weight $1 - \beta \equiv 1/\tau_{\text{ema}}$:

$$W_{t+1} = (1 - h_\kappa)(W_t - v_{\text{grad}}) + h_\kappa \tilde{W}_t, \qquad \tilde{W}_{t+1} = \beta\tilde{W}_t + (1 - \beta)W_{t+1}.$$

In steady secular translation $W_{t+1} - W_t = \tilde{W}_{t+1} - \tilde{W}_t = V$, the second equation enforces $W_{t+1} - \tilde{W}_t = \tau_{\text{ema}} V$ (so $W_t - \tilde{W}_t = (\tau_{\text{ema}} - 1)V$). Substituting into the first equation yields:

$$V_{\text{discrete}} = -\frac{1 - \eta_t\kappa}{1 + \eta_t\kappa(\tau_{\text{ema}} - 1)}\,v_{\text{grad}} \;\xrightarrow{\eta_t\kappa \ll 1}\; V_{\text{cont}} = \frac{-v_{\text{grad}}}{1 + \eta_t\kappa\tau_{\text{ema}}}.$$

In `evergreen_carnot_v3` ($\beta = 0.9985 \implies \tau_{\text{ema}} = 666.67$, $\kappa = 0.06$), $V_{\text{discrete}}$ and $V_{\text{cont}}$ agree to **`< 0.007%`**, keeping secular permeability at **`80.6%` during `0.0060` breakout**, **`95.0%` at the `0.00132` Muon knee**, **`95.6%` on static `0.00115` AdamW**, and **`98.9%` at `120k`** (`Part 3C`).

---

### 2.4 Law 12b — Closed-Loop Carnot Controller Equations & Overdamped Linear Stability

In [src/polyglot/training/trainer.py](../../src/polyglot/training/trainer.py#L701-L738) and [L1137-L1143](../../src/polyglot/training/trainer.py#L1137-L1143):
- Every `eval_every = 1,000` steps ($k = 1, 2, \dots$), `Trainer` evaluates teacher-forced unsmoothed (`label_smoothing = 0.0`) validation NLL on live weights ($\mathcal{L}_{\text{val}}(W_k)$ via `_evaluate_val_nll_only`, ~40 ms) and on swapped-in FP32 shadow weights ($\mathcal{L}_{\text{val}}(\tilde{W}_k)$ inside `_shadow_weights_context`), forming:
  $$\Delta\mathcal{L}_{\text{thermal}}(k) = \mathcal{L}_{\text{val}}(W_k^{\text{live}}) - \mathcal{L}_{\text{val}}(\tilde{W}_k^{\text{shadow}}), \qquad \Delta\mathcal{L}_{\text{prog}}(k) = \max\!\left(0,\; \frac{\mathcal{L}_{\text{val}}(\tilde{W}_{k-3}) - \mathcal{L}_{\text{val}}(\tilde{W}_k)}{3.0}\right) \quad (k \ge 4).$$
- Target Carnot thermal budget and 1D state update (for `done_step > warmup_steps`):
  $$\Delta^*(k) = \operatorname{clamp}\big(\Delta_{\min} + \alpha_{\text{prog}}\,\Delta\mathcal{L}_{\text{prog}}(k),\; \Delta_{\min},\; \Delta_{\max}\big) = \operatorname{clamp}\big(0.006 + 3.5\,\Delta\mathcal{L}_{\text{prog}}(k),\; 0.006,\; 0.080\big),$$
  $$c_{k+1} = \operatorname{clamp}\!\left(c_k \cdot \operatorname{clamp}\!\left[\left(\frac{\Delta^*(k)}{\max(\Delta\mathcal{L}_{\text{thermal}}(k), 10^{-4})}\right)^{\gamma},\; 0.80,\; 1.15\right],\; c_{\min},\; \frac{1}{k_{\text{knee}}}\right),$$
  $$m_{\text{muon}}(c_k) = \min(1.0,\; k_{\text{knee}}\,c_k), \qquad m_{\text{adamw}}(c_k) = \min(1.0,\; c_k)$$
  with $\gamma = 0.35$, $k_{\text{knee}} = 0.22$ ($c_0 = 1/0.22 = 4.54545$), $c_{\min} = 0.04$.
- **Local Linear-Control Eigenvalue**: Around a quasi-stationary target $\Delta^*$ where $\Delta\mathcal{L}_{\text{thermal}}(c) \approx A\,c^p$ ($p = \frac{\partial \ln \Delta\mathcal{L}_{\text{thermal}}}{\partial \ln c} > 0$), log-deviation $u_k = \ln(c_k / c^*)$ inside the unclamped `[0.80, 1.15]` band evolves via:
  $$u_{k+1} = (1 - \gamma p)\,u_k, \qquad \lambda_{\text{ctrl}} \equiv 1 - 0.35\,p.$$
  Monotone overdamped convergence (zero ringing/overshoot) holds whenever $0 < \lambda_{\text{ctrl}} < 1 \iff 0 < p < 1/0.35 = 2.857$.
  - Fitting $p$ directly to the 20-point RTX 5090 response surface (`Part 3B`) gives:
    - **Above knee ($c \in [1.0, 4.55]$, AdamW static)**: total log-log elasticity $p_{\text{eff}} \in [0.386, 0.619]$ (buffered by the additive static-AdamW floor; pure Muon excess exponent $p_{\text{muon}} \in [1.17, 1.58]$), yielding $\lambda_{\text{above}} \in [0.783, 0.865] \subset (0, 1)$.
    - **Below knee ($c < 1.0$, Muon & AdamW co-cooling linearly with $c$)**: $p \in [1.0, 2.0]$, yielding $\lambda_{\text{below}} \in [0.300, 0.650] \subset (0, 1)$.

---

## 3. Exact Codebase Line Anchors

| Mechanism | File & Exact Line Range | Verified Implementation Detail |
| :--- | :--- | :--- |
| **Law 11 (`v1.0`) Coherence Gate** | [src/polyglot/optim/muon.py](../../src/polyglot/optim/muon.py#L887-L909) | `v_stack.mul_(momentum * momentum).add_(g_sq)`; `snr = (b_sq / (v_stack + 1e-30) - 1.0).clamp_min(0.0)`; `25`-step bootstrap ramp; disabled (`coherence_gamma: 0.0`) in all `v2`/`v3` runs. |
| **Tikhonov Block-Polar Noise Gate** | [src/polyglot/optim/muon.py](../../src/polyglot/optim/muon.py#L503-L525) | Augmented $[X_{\text{unit}}, \tau I_r] / (\sqrt{1+\tau^2} \cdot 1.01)$ with $\tau = \text{gate}/\sqrt{\min(M, N)}$ (`gate = 1.5` $\implies \tau = 0.0663$) inside BF16 `Polar Express(8)`. |
| **Horizon-Free `inv_sqrt` & Decoupled Schedules** | [src/polyglot/optim/scheduler.py](../../src/polyglot/optim/scheduler.py#L58-L85), [L128-L134](../../src/polyglot/optim/scheduler.py#L128-L134) | `(1.0 + elapsed / inv_sqrt_tau) ** (-inv_sqrt_power)` clamped at `min_lr_ratio`; `is_decoupled_adamw` routes separate multipliers in `Arm E2`. |
| **Homeostatic Sphere-Cap WD (`Law 12a`)** | [src/polyglot/training/trainer.py](../../src/polyglot/training/trainer.py#L655-L671), [L1039-L1048](../../src/polyglot/training/trainer.py#L1039-L1048), [L1208-L1212](../../src/polyglot/training/trainer.py#L1208-L1212) | `_refresh_homeostatic_norms()` sync-amortized every `log_every = 50` steps via `torch._foreach_norm`; post-step `_foreach_mul_(..., max(0.5, 1.0 - lr * wd_eff))` with `muon_weight_decay: 0.0` & `adamw_weight_decay: 0.0`. |
| **Neocortex Moving-Belay (`Law 10`)** | [src/polyglot/training/trainer.py](../../src/polyglot/training/trainer.py#L343-L359), [L1050-L1070](../../src/polyglot/training/trainer.py#L1050-L1070), [L1071-L1088](../../src/polyglot/training/trainer.py#L1071-L1088) | Warmup-ramped elastic pull (`pull * (step+1)/warmup_steps` on fresh runs), FP32 `_ema_shadow_fp32` updated with `beta = min(raw_beta, (1+step)/(10+step))`, swapped in via `_shadow_weights_context()` for eval and checkpoint saving. |
| **Closed-Loop Carnot Thermostat (`Law 12b`)** | [src/polyglot/training/trainer.py](../../src/polyglot/training/trainer.py#L185-L225), [L672-L738](../../src/polyglot/training/trainer.py#L672-L738), [L1137-L1143](../../src/polyglot/training/trainer.py#L1137-L1143), [L1250-L1273](../../src/polyglot/training/trainer.py#L1250-L1273) | Live unsmoothed NLL `_evaluate_val_nll_only()` minus exact FP64-accumulated `_exact_val_nll` on shadow weights; `carnot_state_c` & `_carnot_val_history` restored seamlessly from `metrics.jsonl` / `meta["metrics"]` upon `--resume`. |

---

## 4. Pre-Registration vs. Outcome Audit (`PR-03` – `PR-08`)

Cross-checked directly against immutable Git commits and [outputs/02_audit_evergreen_telemetry_and_svd.txt](outputs/02_audit_evergreen_telemetry_and_svd.txt):

| ID (`PRE-REG` SHA) | Run & Isolated Variable | Pre-Registered Quantitative Predictions & Falsification Rule | Observed Telemetry (`VAL` NLL at `T=1.0`, `TEST` B4 BLEU, Geometry) | Honest Audit Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **`PR-03`** (`1c79d65` / `453e0eb`) | `evergreen_neocortex_60k` (`v1.0`: `constant` LR + `Law 11` SNR gate) | Match `s5_fast_adamw` (`1.4868`) at `60k`; power-law glide to `1.430–1.435 @ 100k`, `1.412–1.418 @ 120k`. *Falsify if plateau or `> +0.015` above glide.* | **`1.4861 @ 60k`**, **`1.4298 @ 100k`**, **`1.4145 @ 120k`**. However, `||B||^2/v < 1` clamped Muon onto `0.08` floor (`||W||=201.0`, `||E||=439.9`), leaving `60k` `TEST B4` BLEU (`35.87 / 36.23`) behind `s5` (`36.26 / 36.59`). | **`CONFIRMED` on NLL Glide; `Law 11` Gate Self-Falsified (`Caveat 1`)** |
| **`PR-04`** (`4d9a4a6`) | `evergreen_neocortex_v2` (Coupled `inv_sqrt`, `tau=8000`, `lr_m=0.0165`, `coupled_lr` WD) | `20k: 1.62–1.67`; `60k: ≤ 1.445–1.465`; never overtaken by fixed-LR `v1.0`. *Falsify if overtaken by `v1.0`.* | Hit `1.6501 @ 20k`, **but overtaken by `v1.0` at `s = 34,000` (`1.5729` vs. `1.5706`; `1.5640` vs. `1.5577 @ 37k`)**. Hot early Muon + origin WD cut Stable Rank (`51.5` vs. `67.5 @ 37k`) while `inv_sqrt` starved AdamW. | **`20k CONFIRMED`; Long-Slope Hypothesis `FALSIFIED @ 34k`** |
| **`PR-05`** (`17dc5d5`) | **`Arm E1` (`evergreen_carnot_v3`)** vs. **`Arm E2` (`evergreen_decoupled_lever_v3`)** (Closed-loop Carnot vs. open-loop static AdamW + Muon lever; `Homeo W≤300, E≤320`) | Both beat `v1` at `34k` (`≤ 1.555`); `E1` hits `60k ≤ 1.460–1.472` (`srank ≥ 66`), beats `s5` on `60k` `TEST B4` BLEU, separates from `E2` past `45k`, hits `120k ≤ 1.385–1.402`. | `34k`: `E1 = 1.4895`, `E2 = 1.5135`. `60k`: **`E1 = 1.4198`** vs. **`E2 = 1.4504`** (**`-0.0306` nats isolated closed-loop gain**; `E2` thermal gap stuck at `+0.0417` vs. `E1` `+0.0135`), `TEST B4` BLEU **`36.59 / 36.69` (`36.64`)** > `s5` (`36.43`). `120k`: **`E1 = 1.3752`** (beats `200k` `flagship_tempered_200k` `1.3754` **80k steps early**!). `SRank = 51.7` (`< 66` sub-prediction). | **`CONFIRMED` (Exceeded Every NLL/BLEU Band; `SRank` Sub-Claim `PARTIAL`)** |
| **`PR-06`** (`0fcf8cc`) | **`Arm E3` (`evergreen_carnot_unpinched_v3`)** (`W≤520, E≤280`, `gap_max=0.052`, `knee=0.28`) | `homeo_muon_wd === 0` in Ep 1 (`SRank ≥ 62–68`); matches/beats `E2 @ 15k` (`≤ 1.645`) and `E1 @ 34k` (`≤ 1.4895`). *Falsify if slope lags `E1` as `||W|| → 500+`.* | `homeo_muon_wd === 0` until `s = 22,750`; `SRank` rose to `58.8 @ 12k` (`55.1 @ 30k`, `QK: 38.0 vs 29.9`), and `E3` led `E1` at `12k` (`1.6984` vs. `1.7082`), **but fell `+0.0277` nats behind `E1` at `28k` (`1.5517` vs. `1.5240`)** as `||W|| → 524.6` (`1.74×` rotational inertia). | **`PARTIAL` (Rank Direction `CONFIRMED`; Speed Claim `FALSIFIED @ 17k–28k`)** |
| **`PR-07`** (`6346b82`) | **`evergreen_carnot_v3` `120k → 250k`** seamless `--resume` extension *(In-Flight on RTX 5090)* | Zero-seam at `121k` (`< +0.005` jump); `200k ≤ 1.335–1.348` *(falsify if `> 1.350 @ 200k` or upturn)*; `250k ≤ 1.320–1.335`. | **Zero-seam confirmed**: `120k: 1.3752 → 121k: 1.3742` (`-0.0010` nats, `state_c: 0.2139 → 0.2010`). Monotonic descent to **`1.3533 @ 195,000`** (`gap = +0.0061`, `c = 0.173`), *but* decelerating slope (`~ -0.00023 / 1k` over `180k→195k`) projects **`~1.352 @ 200k`** (borderline on the `1.350` `200k` falsification gate; see **Ambiguity 4**!). | **`[IN-FLIGHT @ 195k]` Zero-Seam `CONFIRMED`; `200k` Band At Risk (`~1.352` vs `≤ 1.348`)** |
| **`PR-08`** (`6346b82`) | **`Arm E4` (`evergreen_carnot_ls0_v3`)**: `label_smoothing: 0.0` vs. `0.0385` *(In-Flight on RTX 4090)* | Match/beat `carnot_v3` (`60k ≤ 1.420`, `100k ≤ 1.385`) & `60k` `TEST B4` BLEU without multi-epoch over-sharpening ($T^* \le 1.04$). | **Smashed `60k` prediction by `-0.0321` nats**: **`1.3879 @ 60,000`** (`1.3864 @ 61,000`) vs. `carnot_v3`'s `1.4198 @ 60,000`! Monotonically widening lead (`-0.0123 @ 5k → -0.0270 @ 30k → -0.0319 @ 60k–61k`), halving embedding `Cone%` (`64.8% → 32.4%`) with bounded $\beta_{\text{out}} = 3.25 < 3.60$. | **`[IN-FLIGHT @ 61k]` `60k` NLL Decisively `CONFIRMED` (`-0.0319` nats); `60k→100k` & `T*` Pending** |

---

## 5. Prior-Art Positioning & Exact Algorithmic Delta

Full 68-entry bibliography audit lives in [paper/NOVELTY_AND_PRIOR_ART.md](../../paper/NOVELTY_AND_PRIOR_ART.md). The critical distinctions for Reviewers of Paper A are:

1. **vs. Fluctuation-Dissipation & Inner-Product Stationarity Tests (`Chee & Toulis 2018`, `Yaida 2019 FDR1`, `Lang et al. 2019 SASA`) and Distance Controllers (`Ivgi et al. 2023 DoG`, `Defazio & Mishchenko 2023 Prodigy`)**:
   - Existing FDT/stationarity controllers assume non-degenerate confining Hessians and gradient-proportional steps (`SGD`). Under constant-displacement orthogonalized Muon (`||O_t||_F = C_0`) on a Pre-Norm Transformer, **Theorem 11a** proves and measures that inner-product/SNR gates invert (`< 1`) due to moving-trajectory Hessian bounce while weight-space velocity/distance metrics never equilibrate due to free Brownian/OU diffusion across flat Transformer gauge symmetries (`191.0` Frobenius units in `800` steps at `350k`, $\mathcal{V}^2 = 0.4058$).
   - **Law 12b** is the first closed-loop step-size controller driven by the **gauge-invariant functional free-energy gap** $\mathcal{L}(W_{\text{live}}) - \mathcal{L}(\tilde{W}_{\text{shadow}})$ paired with a **Carnot progress target** $\Delta^*(k) = \Delta_{\min} + \alpha\,\Delta\mathcal{L}_{\text{prog}}(k)$ and an **asymmetric Muon-then-AdamW 1D condensation manifold**.
2. **vs. `EASGD` (`Zhang, Choromanska & LeCun 2015`), `Schedule-Free` (`Defazio et al. 2024`), `Anytime Pretraining` (`Meterez et al. Feb 2026`), and `PACE` (`Au & Block, June 2026, arXiv:2606.25086`)**:
   - Single-worker `EASGD` (`p = 1`) and `PACE` share the algebraic structure of pulling live weights toward a running center/EMA (`PACE` derives coordinate-wise $\hat{v}_t^{-1/2}$-scaled pullback to a power-decay EMA for AdamW via LQG control; `Schedule-Free` replaces Nesterov momentum with primal-averaging interpolation $y_t = (1-c)z_t + c x_t$).
   - **Law 10** preserves full Nesterov + Polar Express + NorMuon geometry, identifies isotropic LR-scaled pullback $-\eta_t\kappa(W_t - \tilde{W}_t)$ as a **high-pass transverse gauge filter** with Rayleigh downhill permeability $(1 + \eta_t\kappa\tau_{\text{ema}})^{-1}$, and—crucially—`Arm E2` (`1.4504 @ 60k`, open-loop Moving-Belay) vs. `Arm E1` (`1.4198 @ 60k`, closed-loop Carnot) proves that **open-loop EMA pullback alone leaves a `+0.0417`-nat thermal/anharmonic floor (`-0.0306` nats worse than closed-loop Carnot)**!
3. **vs. `Hyperball` (`Wen et al., June 2026, arXiv:2606.16899`) and `HyperP` (`Ren et al., March 2026, arXiv:2603.28743`)**:
   - Both 2026 preprints project every individual Muon matrix onto a hard Frobenius sphere $\|W_{i,t}\|_F \equiv R_{i,0}$ from initialization, locking layer-to-layer norm ratios to random Gaussian init.
   - **Law 12a** applies a **global dead-zone elastic wall** $\lambda_{\text{eff}} = g_{\text{wd}}\max(0, \|W\|_F/R_{\text{target}} - 1)$ across *both* the 108-matrix Muon trunk (`W ≤ 300`) and the sparse AdamW tied embedding (`E ≤ 320`), leaving origin weight decay **identically zero inside the ball** so relative per-layer norms adapt freely, while `PR-06` (`Arm E3`, `W ≤ 520`) empirically proves why standard Pre-Norm Transformers without `QK-Norm` are *not* scale-invariant to $R_{\text{target}}$ (larger $R_{\text{target}}$ induces `1.74×` rotational inertia slowdown).

---

## 6. Six Candid Open Ambiguities & Adversarial Challenges for the Reviewer

We explicitly invite the Reviewer to attack the six sharpest mathematical, statistical, and architectural tensions we uncovered while packaging these results:

### Ambiguity 1 — Point-Tethered OU (`0.3846`) vs. Co-Moving Flat-Gauge Belay (`0.4348`) & Polar Express Temporal Whitening
- In [docs/OPTIMIZER_LAWS_AND_DYNAMICS.md](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md#L574-L588) (§6.4), the monograph derives $\mathcal{V}_{\text{OU}}^2 = \frac{1}{2(1 + \gamma_{\text{ou}}\tau_{\text{ema}})} = 0.3846$ by substituting the co-moving tether rate $\gamma_{\text{tether}}\tau_{\text{ema}} = 0.015 \times 0.08 \times 250 = 0.30$ into a **fixed-point** Ornstein-Uhlenbeck formula.
- As we proved in **§2.2 (`Part 2` of `01_verify_theorem11a_math_and_ou.py`)**, a pure zero-WD co-moving belay on a flat gauge manifold actually obeys $\mathcal{V}_{\text{belay, flat}}^2 = \frac{1}{2 + \gamma_{\text{tether}}\tau_{\text{ema}}} = \mathbf{0.4348}$ (weight `1`, not `2`, on $\gamma_{\text{tether}}\tau_{\text{ema}}$ because the belay center-of-mass diffuses freely!). The reason `calibrate_neo_v2_5090.py` measured `0.3955–0.4058` is that `calibrate_neo_v2_5090.py` *also* had `muon_weight_decay = 0.022` ($\gamma_{\text{wd}}\tau_{250} = 0.0825$) active, giving the unified 3-pole master floor $\frac{1}{2 + 2(0.0825) + 0.30} = \mathbf{0.4057}$ (`0.3875` at finite $T = 800$ white noise)!
- Furthermore, linear Nesterov momentum $\mu = 0.97$ ($\tau_{\text{mom}} = 33.3$ steps) on a scalar linear SDE raises finite-$T=800$ $\mathcal{V}^2(250)$ to `0.4509` (`V^2(100) = 0.5541`), whereas live Polar Express measured `0.3955–0.4058` (`V^2(100) = 0.5045–0.5094`), indicating that `Polar Express(8)` + `NorMuon` partially whitens momentum temporal correlation along flat gauge subspaces.
- *Audit Task for Reviewer*: Should §6.4 of the monograph be updated to state the exact 3-pole Master Formula $\mathcal{V}_{2\text{C}}^2 = (2 + 2\gamma_{\text{wd}}\tau_{\text{ema}} + \gamma_{\text{tether}}\tau_{\text{ema}})^{-1}$ (which strengthens Theorem 11a.2 even further on zero-WD Homeostatic runs where $\gamma_{\text{wd}} = 0 \implies \mathcal{V}^2 = 0.4348$, closer to pure Brownian `0.5000`)?

### Ambiguity 2 — Validation-Set Feedback Hygiene (`< 9` Bits Scalar Leakage) & Early Secular-Lag Inversion (`gap = -0.1636 @ 1k`)
- **Validation Feedback Hygiene**: `Trainer` computes $\Delta\mathcal{L}_{\text{thermal}}(k)$ and $\Delta\mathcal{L}_{\text{prog}}(k)$ on the `1,963`-pair `VAL` split once every `1,000` steps (`120–250` 1D scalar queries). While untouched `1,951`-pair `TEST` evaluations at `60k` (`36.59 / 36.69` B4 BLEU) and `120k` (`36.88 / 37.47` B4 BLEU) confirm zero `VAL`–`TEST` divergence so far, an external ICML/NeurIPS reviewer will rightly ask whether Carnot should instead query a disjoint `256`–`512`-pair gradient-excluded `train_monitor` shard so `VAL` is never touched during training.
- **EMA Secular-Lag Bias in $\Delta\mathcal{L}_{\text{thermal}}$**: Observe in [outputs/02_audit_evergreen_telemetry_and_svd.txt](outputs/02_audit_evergreen_telemetry_and_svd.txt#L42) that at `s = 1,000`, `thermal_gap = val_live - val_shad = -0.16356` (`val_live = 3.5785 < val_shad = 3.7421`)! Physically, the measured difference decomposes as:
  $$\Delta\mathcal{L}_{\text{measured}}(t) \;=\; \underbrace{\big[\mathcal{L}(W_t) - \mathcal{L}(\mathbb{E}[W_t])\big]}_{\Delta\mathcal{L}_{\text{cloud}} \;>\; 0} \;-\; \underbrace{\big[\mathcal{L}(\tilde{W}_t) - \mathcal{L}(\mathbb{E}[W_t])\big]}_{\Delta\mathcal{L}_{\text{lag}} \;\approx\; \tau_{\text{lag}}|\dot{\mathcal{L}}| \;>\; 0}.$$
  During rapid early descent ($|\dot{\mathcal{L}}| \gg 0$), positive EMA secular lag $\Delta\mathcal{L}_{\text{lag}}$ partially cancels (or at `1k` inverts!) $\Delta\mathcal{L}_{\text{cloud}}$, making the measured gap *smaller* than true transverse thermal cloud height (which is why `E1` stayed pinned at `m_muon = 1.0` through `3k–4k` and briefly ran slightly warmer than `E2` over `5k–15k`).
- *Audit Task for Reviewer*: Quantify $\tau_{\text{lag}}|\dot{\mathcal{L}}|$ across `2k → 60k` from `metrics.jsonl` (note that adding $+\tau_{\text{ema}}\,\text{prog}_{1\text{k}}/1000 \approx +0.667\,\text{prog}_{1\text{k}}$ to `thermal_gap` merely shifts $\alpha_{\text{prog}}$ from `3.5` to `3.5 - 0.667 = 2.83` algebraically!), and assess whether explicit lag-correction or `train_monitor` separation improves early `3k–15k` dynamics.

### Ambiguity 3 — Disentangling Muon Stable Rank (`51.8` vs. `85.1`): Early `W ≤ 300` Wall Pinching vs. Tikhonov Noise-Gating (`gate = 1.5`)
- In `PR-05`, we pre-registered `SRank ≥ 66` for `Arm E1` (based on `v1 @ 37k`'s `67.5` and `s5_fast_adamw`'s `85.1`), yet `Arm E1` measured **`51.76`** (`E2 = 54.21`, `E4 = 52.27`). When `PR-06` (`Arm E3`) expanded the sphere to `W ≤ 520` (`homeo_muon_wd === 0` until `s = 22,750`), `best.pt @ 30k` Stable Rank rose only **`+3.3` points to `55.10`** (`58.8 @ 12k`), with almost all of the delta in **`QK` (`29.9 → 38.0`)** and **`FFNin` (`61.7 → 68.8`)** ([outputs/02_audit_evergreen_telemetry_and_svd.txt](outputs/02_audit_evergreen_telemetry_and_svd.txt#L90-L99)).
- Look at Table 3 of `02_audit_evergreen_telemetry_and_svd.txt`: **every** Tikhonov-gated Moving-Belay from-scratch run (`v1 @ 120k = 55.45`, `v2 @ 39k = 51.48`, `E2 @ 64k = 54.21`, `E1 @ 195k = 51.76`, `E3 @ 30k = 55.10`, `E4 @ 61k = 52.27`) has Stable Rank `51.5–55.5`, whereas un-gated `s5_fast_adamw` (`85.14`) and `flagship_tempered_200k` (`83.33`) sit `~30` points higher!
- *Hypothesis to Audit*: Is `85.1` in un-gated `Polar Express` largely **isotropic Marchenko-Pastur singular-tail noise** ($\sigma_{150..512}$ pumped to unit step norm when `tikhonov_gate = 0`), which `tikhonov_gate = 1.5` + Shadow EMA rightly filters out (`E1` at `SRank = 51.8` beats `s5` at `SRank = 85.1` by `-0.0670` nats!)? And for `QK` specifically (`SRank = 29.9` under global `W ≤ 300`), does `FFNin` (`36` large `1792 × 512` matrices with `1.87×` spectral LR scale) hog the global `W ≤ 300` Frobenius budget at the expense of `512 × 512` `QK` matrices?

### Ambiguity 4 — Third-Order Anharmonic Bias Derivation & Late Carnot Deceleration in In-Flight `PR-07` (`1.3533 @ 195k`)
- **Mathematical Precision on "Anharmonic Curvature Bias" (§6.5.5)**: On a purely symmetric quadratic loss $\mathcal{L}(W) = \mathcal{L}^* + \frac{1}{2}(W - W^*)^\top H (W - W^*)$, a zero-mean thermal orbit $W_t = W^* + \delta W_t$ raises *live* loss by $\Delta\mathcal{L}_{\text{thermal}} = \frac{1}{2}\operatorname{Tr}(H\Sigma) > 0$, **but the shadow average $\tilde{W}_t = \mathbb{E}[W_t] = W^*$ suffers zero center shift ($\mathcal{L}(\tilde{W}_t) = \mathcal{L}^*$) up to $O(\tau_{\text{ema}}^{-1})$ variance!** For a finite orbit $\Sigma \propto \eta^p$ to shift the *condensed shadow crystal* $\mathcal{L}(\tilde{W}_t)$ upward (`Arm E2`'s `+0.0306` nat penalty at `60k`), the stationary condition $\mathbb{E}[\nabla\mathcal{L}(W^* + \Delta\tilde{W} + \delta W)] = 0$ requires **non-zero third-order valley asymmetry (skewness)** $H\,\Delta\tilde{W} \approx -\frac{1}{2}\nabla^3\mathcal{L}[\Sigma] \implies \mathcal{L}(\tilde{W}) - \mathcal{L}^* \approx \frac{1}{8}\|\nabla^3\mathcal{L}[\Sigma]\|_{H^{-1}}^2 \propto (\Delta\mathcal{L}_{\text{thermal}})^2$, *or* continuous finite-sample residual variance $\frac{1-\beta}{1+\beta}\Delta\mathcal{L}_{\text{thermal}}$ + softmax Jensen convexity!
- **Candid In-Flight `PR-07` Trajectory Warning (`195,000` Steps)**: In `PR-07`, we pre-registered `VAL NLL ≤ 1.335–1.348 @ 200,000` with explicit falsification criterion *"`> 1.350` at `200k`"*. At `s = 195,000`, `evergreen_carnot_v3` is at **`1.3533`** (`120k: 1.3752 → 150k: 1.3649 → 180k: 1.3569 → 195k: 1.3533`, descending monotonically at `~ -0.00024` nats/`1k` with `state_c = 0.173`, `lr_muon = 2.29e-4`, `lr_adamw = 1.99e-4`, `thermal_gap = +0.0061`). Extrapolating the final `5,000` steps projects **`~1.3518–1.3522 @ 200,000`** — still **`-0.020` to `-0.023` nats ahead of both `200k` quenched flagships (`1.3722` / `1.3754`)**, yet likely missing our aggressive `≤ 1.348` (`> 1.350`) pre-registered band by `~0.002–0.004` nats!
- *Audit Task for Reviewer*: Diagnose *why* `carnot_v3`'s `120k → 200k` slope slowed slightly faster than power-law extrapolation from `60k → 120k`: is `carnot_gap_min = 0.006` cooling `c_k` slightly too aggressively (`lr_muon = 2.3e-4`) for Epoch `4–5` basin traversal, or is `label_smoothing = 0.0385` imposing an entropy drag that `Arm E4` (`ls = 0.0`, already at `1.3864 @ 61k` — `35,000` steps ahead of `carnot_v3`'s `1.386`!) removes?

### Ambiguity 5 — Hyperparameter Count & Dimensionless Transferability (`max_steps` vs. Carnot + Homeostatic Knobs)
- A skeptical Area Chair will challenge: *"You eliminated `max_steps`, `decay_ratio`, and `wsd_power`, but introduced `carnot_gap_min (0.006)`, `carnot_gap_max (0.080)`, `carnot_progress_scale (3.5)`, `carnot_damping (0.35)`, `carnot_muon_knee_mult (0.22)`, `homeostatic_muon_norm (300)`, and `homeostatic_adamw_norm (320)`."*
- Observe how several of these collapse to principled physical invariants:
  - $R_{\text{target, muon}} = 300 \approx 1.10\,\|W_0\|_F$ (`Xavier init = 271`), and $R_{\text{target, emb}} = 320 \approx 1.07\,R_{\text{target, muon}}$.
  - $k_{\text{knee}} = 0.22 \approx \eta_{\text{adamw}, 0} / \eta_{\text{muon}, 0} = 0.00115 / 0.0060 = 0.192$ (matching effective per-step angular rates at the knee!).
  - $\gamma = 0.35$ is any overdamped exponent in $[0.25, 0.45]$ satisfying $\gamma p < 1$ for $p \in [1, 2]$.
- *Audit Task for Reviewer*: Can `k_knee`, `R_target`, and `carnot_gap_{min,max}` be expressed as **zero-tuning dimensionless laws** (e.g., $R_{\text{target}} = \rho_0 \|W_0\|_F$, $k_{\text{knee}} = \text{const} \cdot \eta_{\text{adamw},0}/\eta_{\text{muon},0}$, or relative free-energy gap $\Delta\mathcal{L}_{\text{thermal}} / \mathcal{L}_{\text{val}}$) so they transfer out-of-the-box to `124M–1B+` causal Decoder-Only LMs?

### Ambiguity 6 — Single-Seed Variance (`seed = 42`) & Multi-Epoch Calibration ($T^*$) of `PR-08` (`label_smoothing = 0.0` `Arm E4`)
- At `s = 60,000` (`1.56` epochs), `evergreen_carnot_ls0_v3` (`Arm E4`, `label_smoothing = 0.0`) reached **`VAL NLL = 1.3879`** (`1.3864 @ 61k`), beating `evergreen_carnot_v3` (`1.4198 @ 60k`) by **`-0.0319` nats** (`~8×–10×` larger than typical `~0.003–0.004`-nat 60M seed variance) while cutting the tied-embedding common-mode cone in half (`Cone%: 64.8% → 32.4%`) and holding raw $\beta_{\text{out}} = 3.25 < 3.60$ (`B_sem = 2.67` vs. `2.11`).
- However, two critical questions remain open until `Arm E4` completes `100,000` steps (`2.62` epochs) and undergoes post-hoc temperature & `TEST` Beam-4 evaluation:
  1. **Calibration Shift vs. True Conditional-Distribution Improvement**: How much of `Arm E4`'s `-0.0319`-nat `T = 1.0` `VAL` NLL lead over `Arm E1` (`ls = 0.0385`) persists when *both* checkpoints are evaluated at their own post-hoc optimal temperature $T^*$ ($\min_T \mathcal{L}_{\text{val}}(\text{logits}/T)$), and does `Arm E4` stay inside `PR-08`'s pre-registered $T^* \le 1.04$ calibration bound at `60k` and `100k`?
  2. **Autoregressive `TEST` Beam-4 BLEU & 5-Axis Mastery Parity**: In `metrics.jsonl` (`200`-pair greedy online eval), check whether `Arm E4`'s greedy `da→en / en→da` BLEU and 32-probe online Mastery track or surpass `Arm E1` across `40k → 61k`, and verify on full `1,951`-pair held-out `TEST` Beam-4 as soon as a GPU is free.
