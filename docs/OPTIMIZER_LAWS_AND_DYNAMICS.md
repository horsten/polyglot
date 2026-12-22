# Empirical Laws & Sub-Surface Dynamics of Hybrid Muon + AdamW Optimization

*Living research notes and paper foundation for `polyglot` (`60.31M` Pre-Norm Bidirectional `da <-> en` Encoder-Decoder Transformer).*

---

## 1. Motivation & Experimental System

Modern matrix-orthogonalizing optimizers (**Muon** via quintic Newton-Schulz or **Polar Express** iterations, optionally normalized per neuron via **NorMuon**) change the fundamental geometry of gradient descent. Unlike standard SGD or AdamW—where step size scales with gradient magnitude—an orthogonalized update feeds every hidden weight matrix $W \in \mathbb{R}^{m \times n}$ a semi-orthogonal step $U_t$ of **nearly constant Frobenius norm** $\|U_t\|_F = C$, regardless of how small the loss gradient becomes near convergence.

Because neural networks combine dense 2D linear operators with sparse dictionary lookups (token embeddings / tied readout) and 1D per-channel gain vectors (`RMSNorm`), practical training requires a **hybrid optimizer** (`HybridMuonAdamW` in [src/polyglot/optim/muon.py](../src/polyglot/optim/muon.py)):

| Parameter Group | Tensors | Parameters | Share | Optimizer | Geometric Role |
| :--- | ---: | ---: | ---: | :--- | :--- |
| Internal 2D Hidden Projections (`Q, K, V, O`, SwiGLU `gate, up, down`) | 108 | `51,904,512` | `86.06%` | **Muon** (`polar_express(8)` + `normuon`) | Orthogonal subspace rotation & feature routing ("hydraulic ram") |
| Shared Byte-Level BPE Embedding & Tied Readout (`16,384 × 512`) | 1 | `8,388,608` | `13.91%` | **AdamW** | Input coordinate anchors & output logit basis |
| Pre-Norm & Final `RMSNorm` Gain Vectors (`32 × 512`) | 32 | `16,384` | `0.03%` | **AdamW** (`wd = 0.0`) | Per-channel sublayer valves & output inverse-temperature thermostat |
| **Total (`6` Encoder + `6` Decoder Layers)** | **141** | **`60,309,504`** | **`100.00%`** | **Hybrid Muon + AdamW** | — |

### 1.1 Dataset Regimes & Leak-Free Evaluation Protocol
To separate **out-of-vocabulary subword guessing** from **syntactic/pragmatic learning** (audited via `polyglot coverage`), experiments span two parallel corpora tokenized into a lossless `16,384`-token Byte-Level BPE vocabulary:
1. **Baseline `opus100_da_en`** ([configs/default_60m.yaml](../configs/default_60m.yaml)): `890,303` cleaned `Helsinki-NLP/opus-100` (`da-en`) training pairs (`2,219` bidirectional `32,768`-token steps/epoch).
2. **Multi-Domain `augmented_da_en`** ([configs/augmented_d2z_60m.yaml](../configs/augmented_d2z_60m.yaml), [configs/sweep_60k_base.yaml](../configs/sweep_60k_base.yaml)): `11,108,785` deduplicated parallel pairs (`517.2M` raw tokens / `~1.10B` bidirectional training tokens per epoch; `38,226` steps/epoch) combining OPUS-100, WikiMatrix, Europarl, Tatoeba, Danish ELRC public-institution corpora, TED talks, Global Voices, and high-confidence `quickmt` shards.
3. **Zero Test-Set Leakage**: All `1,963` validation and `1,951` test pairs from `Helsinki-NLP/opus-100` are hashed into `forbidden_hashes` (normalized case/whitespace on source, target, and pair) before ingesting any secondary dataset. Every run in this document is evaluated on the **exact same** `1,963` validation pairs (teacher-forced NLL) and `1,951` held-out test pairs (`beams=4`, `length_penalty=0.6`, SacreBLEU & chrF2++).

---

## 2. Complete Experimental Matrix & Master Scoreboard

Across 14 completed training runs and 2 active/diagnostic hybrid-schedule probes—spanning our controlled **7-arm `60,000`-step (`1.56`-epoch, `~1.73B`-token) factorial sweep** ([scripts/overnight_5090.sh](../scripts/overnight_5090.sh), [scripts/overnight_4090.sh](../scripts/overnight_4090.sh)) and **`120,000`–`200,000`-step multi-epoch flagship syntheses**—each experiment isolates a specific dynamical mechanism relative to control anchor `S0` (`polar_express(8)`, `normuon(β2=0.9)`, `muon_lr=0.0175`, `muon_wd=0.025`, `adamw_lr=6e-4`, `adamw_wd=0.01`, `1,500`-step warmup + `100%` linear Decay-to-Zero):

### 2.1 Validation NLL Trajectory & Held-Out Test Generalization (`1,951` Pairs, `beams=4`)

| Run | Corpus (`Steps`, `Epochs`) | Varied Mechanism / Configuration | Val NLL Trajectory (`10k → 30k → 60k [→ 120k]`) | Best Val NLL | Held-Out `TEST` BLEU (`da→en` / `en→da`) | Held-Out `TEST` chrF2++ (`da→en` / `en→da`) | 32-Probe 5-Axis Mastery |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **`flagship_tempered_120k`** | Aug (`120k`, `3.12 ep`) | **`wsd_power(1.5)` + `adamw=1.5e-3` + `coupled_lr(0.35)` WD** | `2.043 → 1.815 → 1.656 →` **`1.4061`** | **`1.4061`** | **`37.15`** / `37.42` | **`56.94`** / `58.02` | **`81.5%` (`25/32 ✓`)** |
| **`flagship_synth_120k`** | Aug (`120k`, `3.12 ep`) | **`wsd_power(1.5)` + `adamw=1.5e-3` + const `wd=0.025`** | `2.047 → 1.855 → 1.712 →` **`1.4126`** | **`1.4126`** | `36.93` / **`37.61`** | `56.85` / **`58.05`** | `80.0%` (`25/32 ✓`) |
| **`augmented_d2z_60m`** | Aug (`120k`, `3.12 ep`) | Full `120k` `100%` Linear D2Z (`wd=0.025, adamw=6e-4`) | `2.161 → 1.903 → 1.768 → 1.4433` | `1.4433` | `36.58` / `36.90` | `56.60` / `57.46` | `81.2%` (`25/32 ✓`) |
| **`augmented_wsd50_60m`** | Aug (`120k`, `3.12 ep`) | Full `120k` `50%` Plateau + `50%` Linear D2Z (`wd=0.025`) | `2.203 → 1.955 → 1.907 → 1.4741` | `1.4741` | `36.24` / `36.72` | `56.34` / `57.41` | `74.2%` (`21/32 ✓`) |
| **`s5_fast_adamw`** | Aug (`60k`, `1.56 ep`) | **`60k` #1: `adamw_lr = 1.5e-3` (`2.5×`), `adamw_wd = 0.025`** | **`2.036`** `→ 1.793 →` **`1.4868`** | **`1.4868`** (`-0.0189` vs `S0`) | **`36.26`** / `36.59` | **`56.30` / `57.23`** | `75.6%` (`23/32 ✓`) |
| **`s2_quad_lr`** | Aug (`60k`, `1.56 ep`) | **Quadratic D2Z `(1 - p)²` (`wsd_quad`), const `wd=0.025`** | `2.092 →` **`1.724`** `→ 1.4923` | `1.4922` (`-0.0135` vs `S0`) | `36.07` / **`36.73`** | `56.19` / **`57.23`** | `74.2%` (`20/32 ✓`) |
| **`s0_d2z_anchor`** | Aug (`60k`, `1.56 ep`) | Control: Linear D2Z, `muon=0.0175, wd=0.025, adamw=6e-4` | `2.134 → 1.824 → 1.5057` | `1.5057` (`0.0000`) | `35.79` / `36.51` | `55.90` / `57.05` | `70.1%` (`21/32 ✓`) |
| **`s1_isoradius_wd`** | Aug (`60k`, `1.56 ep`) | Coupled WD `wd_t = 0.025 · m_t` (`lr_t / wd_t = const`) | `2.136 → 1.781 → 1.5114` | `1.5114` (`+0.0057`) | `35.92` / `36.46` | `55.87` / `57.01` | `71.6%` (`21/32 ✓`) |
| **`s3_stiff_hoop`** | Aug (`60k`, `1.56 ep`) | Stiffer constant hoop `muon_wd = 0.045` (`1.8×`) | `2.141 → 1.885 → 1.5150` | `1.5150` (`+0.0093`) | `35.86` / `36.49` | `55.96` / `56.95` | `76.2%` (`21/32 ✓`) |
| **`s6_slow_adamw`** | Aug (`60k`, `1.56 ep`) | Starved interfaces `adamw_lr = 2.4e-4` (`0.4×`) | `2.251 → 1.872 → 1.5284` | `1.5284` (`+0.0227`) | `35.94` / `36.23` | `55.98` / `56.83` | `67.8%` (`21/32 ✓`) |
| **`s4_hot_ram_iso`** | Aug (`60k`, `1.56 ep`) | Hotter ram `lr=0.025, wd=0.0357` (iso-$R^*$, `+43%` $\Delta\theta^*$) | `2.284 → 1.955 → 1.5418` | `1.5418` (`+0.0361`) | `35.50` / `35.84` | `55.58` / `56.56` | `58.9%` (`17/32 ✓`) |
| `flagship_hybrid_200k` | Aug (`117k/200k`, *live*) | `wsd_hybrid(0.25, 0.22)` + `adamw=1.5e-3` + `coupled_lr(0.35)` | `2.012 → 1.713 → 1.582 (→ 1.496 @ 117k)` | `1.4964` *(live)* | — | — | `76.5%` (`@113k`) |
| `flagship_hybrid_120k` | Aug (`60k/120k`, *stopped*) | `wsd_hybrid(0.36, 0.22)` + `adamw=1.5e-3` + `coupled_lr(0.35)` | **`1.999 → 1.691`** `→ 1.561` *(post-knee crawl)* | `1.5578` (`@59k`) | — | — | `61.9%` (`@59k`) |
| `augmented_60m` | Aug (`50k`, `1.30 ep`) | Early augmented baseline (`wd=0.01`, `60%` plateau + `40%` D2Z) | `2.446 → 2.294 → 1.797 (@50k)` | `1.7970` | — | — | `51.0%` (`14/32 ✓`) |
| `default_60m` | OPUS (`50k`, `20.4 ep`) | `newton_schulz(5), lr=0.02, wd=0.01, wsd(d=0.2, min=0.1)` | `2.341 → 2.113 → 1.710 (@50k)` | `1.7103` | `33.80` / `34.75` | `53.98` / `55.05` | `44.6%` (`10/32 ✓`) |
| `polar_express_60m` | OPUS (`50k`, `22.6 ep`) | `polar_express(16), normuon, lr=0.0175, wd=0.01, min=0.1` | `2.332 → 2.235 → 1.790` (`→ 1.764 @ 54k`) | `1.7895` (`1.7641`) | `32.47` / `33.62` | `53.03` / `54.12` | `48.6%` (`11/32 ✓`) |

### 2.2 Internal Tensor & SVD Geometry at `best.pt`

| Run (`best.pt`) | Muon Mean Frobenius (`QK` / `VO` / `FFNin` / `FFNdn`) | Exact ODE Pred `FFNin` ($240 \cdot R_T/C$) | Muon Mean Spectral Norm | Muon Mean Stable Rank | Run Mean `grad_norm` | AdamW `tok_emb` Frob (`freq` / `rare` row L2) | Hidden `RMSNorm` (`attn_γ` / `ffn_γ`) | Final Decoder `dec_norm_γ` | Composite Logit Scale $\beta_{\text{out}} = \overline{\|e_v\|}_2 \cdot \bar{\gamma}_{\text{dec}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`flagship_tempered_120k`** (`120k`) | **`40.9 / 38.6 / 81.3 / 43.1`** | **`81.6` (`+0.4%`)** | `5.70` | `83.1` | **`0.26`** | `259.9` (`2.006 / 2.016`) | `0.512 / 0.532` | `1.914 ± 0.30` | **`3.88`** |
| **`flagship_synth_120k`** (`120k`) | `24.8 / 20.3 / 45.3 / 23.4` | `43.9` (`-3.1%`) | `3.20` | `84.2` | `0.30` | `256.3` (`1.978 / 1.994`) | `0.703 / 0.700` | `1.819 ± 0.27` | `3.64` |
| **`s5_fast_adamw`** (`60k`) | `30.0 / 26.9 / 59.6 / 31.3` | `59.5` (`-0.2%`) | `4.05` | **`85.1`** | `0.27` | **`288.3` (`2.246 / 2.235`)** | `0.595 / 0.619` | `1.336 ± 0.18` | `2.99` |
| **`s2_quad_lr`** (`59k`) | `24.8 / 23.2 / 53.0 / 28.2` | `52.3` (`-1.3%`) | `3.62` | `79.5` | `0.35` | `183.8` (`1.428 / 1.430`) | `0.748 / 0.756` | `1.762 ± 0.18` | `2.52` |
| **`s0_d2z_anchor`** (`60k`) | `28.4 / 26.5 / 59.5 / 31.6` | `59.5` (`0.0%`) | `4.04` | `81.5` | `0.33` | `210.4` (`1.623 / 1.638`) | `0.659 / 0.691` | `1.727 ± 0.19` | `2.82` |
| **`s1_isoradius_wd`** (`60k`) | **`58.9 / 64.0 / 136.4 / 75.2`** | `142.1` (`+4.2%`) | **`9.19`** | `80.2` | `0.29` | `216.6` (`1.656 / 1.696`) | `0.627 / 0.636` | `1.804 ± 0.19` | `3.02` |
| **`s3_stiff_hoop`** (`60k`) | **`20.7 / 16.7 / 39.4 / 20.4`** | `38.2` (`-3.0%`) | **`2.69`** | `84.7` | `0.37` | `199.7` (`1.552 / 1.553`) | `0.712 / 0.726` | `1.722 ± 0.20` | `2.67` |
| **`s6_slow_adamw`** (`60k`) | `25.7 / 25.8 / 59.6 / 32.0` | `59.5` (`-0.2%`) | `3.91` | `80.1` | `0.38` | **`139.3` (`1.126 / 1.063`)** | **`0.833 / 0.808`** | **`1.891 ± 0.13`** | **`2.08`** |
| **`s4_hot_ram_iso`** (`60k`) | `24.7 / 21.5 / 50.8 / 26.6` | `49.7` (`-2.2%`) | `3.35` | `85.7` | `0.34` | `194.8` (`1.524 / 1.508`) | `0.650 / 0.663` | `1.695 ± 0.19` | `2.57` |
| **`augmented_d2z_60m`** (`120k`) | `27.6 / 22.7 / 51.4 / 26.5` | `49.9` (`-2.9%`) | `3.58` | `84.5` | `0.33` | `230.5` (`1.796 / 1.798`) | `0.615 / 0.651` | `2.087 ± 0.31` | `3.75` |
| **`augmented_wsd50_60m`** (`120k`) | `31.9 / 26.6 / 61.0 / 31.4` | `59.0` (`-3.3%`) | `4.09` | `86.6` | `0.29` | `306.1` (`2.391 / 2.386`) | `0.506 / 0.528` | `1.636 ± 0.27` | `3.91` |
| `flagship_hybrid_200k` (`113k`) | `40.1 / 39.3 / 81.7 / 43.6` | `83.5` (`+2.2%`) | `5.74` | `81.9` | `0.29` | `242.8` (`1.831 / 1.898`) | `0.577 / 0.589` | `2.291 ± 0.36` | `4.33` |
| `flagship_hybrid_120k` (`59k`) | `43.9 / 44.0 / 92.3 / 49.7` | `94.6` (`+2.5%`) | `6.25` | `84.5` | `0.25` | `258.6` (`1.962 / 2.008`) | `0.524 / 0.563` | `1.626 ± 0.23` | `3.28` |

*(In Table 2.2, `freq` is the mean L2 norm across BPE token IDs `6..1,006` and `rare` across IDs `14,000..16,384`; stable rank is $\|W\|_F^2 / \sigma_{\max}(W)^2$.)*

---

## 3. Six Quantitative Laws of Hybrid Muon + AdamW Dynamics

### Law 1: Orthogonal Separation of Container Radius ($R^*$) and Angular Packing Violence ($\Delta\theta^*$)

Consider a 2D hidden matrix $W_t$ updated by decoupled weight decay $\lambda_t$ and an orthogonalized Polar Express step $U_t$ of effective Frobenius norm $\|U_t\|_F = C$ (incorporating spectral shape scaling $\sqrt{\max(1, m/n)}$):

$$W_{t+1} = (1 - \eta_t \lambda_t)\, W_t - \eta_t U_t$$

At quasi-stationary packing equilibrium in high dimensions, fresh update directions are nearly orthogonal to the radial vector ($\mathbb{E}\langle W_t, U_t\rangle \approx 0$), giving $\|W_{t+1}\|_F^2 \approx (1 - \eta_t \lambda_t)^2 \|W_t\|_F^2 + \eta_t^2 C^2$. Solving $\|W_{t+1}\|_F^2 = \|W_t\|_F^2 = (R^*)^2$ for $\eta_t \lambda_t \ll 1$ splits the dynamics into **two orthogonal physical coordinates**—one governed by the **ratio** $\eta_t / \lambda_t$ and the other by the **product** $\eta_t \cdot \lambda_t$:

$$R^*(t) = \frac{C}{\sqrt{2}} \sqrt{\frac{\eta_t}{\lambda_t}} \qquad\text{(Equilibrium Container Radius)}$$

$$\Delta\theta^*(t) = \frac{\eta_t \|U_t\|_F}{R^*(t)} = \sqrt{2\,\eta_t\,\lambda_t} \qquad\text{(Equilibrium Angular Twist per Step, in radians)}$$

In physical terms:
- **Muon / Polar Express acts as a constant-displacement hydraulic ram** forcefully packing unit-singular-value orthogonal blocks into each layer's weight matrix. Because Pre-Norm `RMSNorm` makes downstream activations scale-invariant to $\|W_t\|_F$, weight magnitude does not directly amplify forward signals—instead, $\|W_t\|_F$ acts as the **rotational inertia (container radius)** determining how violently each step $\eta_t U_t$ rotates the layer's singular subspaces.
- **Weight decay acts as the elastic hoop counter-pressure** holding the container walls in against the outward radial walk of orthogonal steps.

**Empirical verification across `S0`, `S1`, `S3`, and `S4`:**
1. **Exact verification of $R^* \propto \sqrt{\eta/\lambda}$ (`S1` vs. `S0` vs. `S3`)**:
   - In `s1_isoradius_wd`, coupling $\lambda_t = \lambda_0 m_t$ kept $\eta_t / \lambda_t$ constant all the way to `lr = 0`. As predicted, the container **never shrank**: `FFNin = 136.4` and `QK = 58.9` (`2.3×` larger than `S0`'s `59.5` and `28.4`).
   - In `s3_stiff_hoop`, raising constant $\lambda$ by `1.8×` (`0.025 → 0.045`) compressed `FFNin` from `59.5 → 39.4` and `QK` from `28.4 → 20.7`.
2. **Independence of $\Delta\theta^* = \sqrt{2\eta\lambda}$ and the Curvature Ceiling (`s4_hot_ram_iso`)**:
   - `s4_hot_ram_iso` scaled *both* $\eta_0$ (`0.0175 → 0.025`, `+43%`) and $\lambda_0$ (`0.025 → 0.035714`, `+43%`) in lockstep so $R^*$ matched `S0` (`FFNin = 50.8` vs. `59.5`). Yet `S4` finished **dead last** on every metric (`1.5418` val NLL, `+0.0361` behind `S0`; `35.50 / 35.84` test BLEU).
   - Raising $\Delta\theta^*_0$ from `0.0296` to `0.0423 rad/step` exceeded the Transformer's angular curvature tolerance from step `2,000` onward (`+0.151` NLL worse at `10k`), leaving permanent representational scar tissue that late cooling could not heal.
3. **Goldilocks Hoop Stiffness**: Across $\lambda \in \{0.002\text{ (divergent plateau)},\; 0.010\text{ (1.797)},\; \mathbf{0.025\text{ (1.5057)}},\; 0.045\text{ (1.5150)}\}$ at $\eta_0 = 0.0175$, validation NLL forms a convex U-curve minimizing around **$\lambda \approx 0.025$** ($\eta_0 \lambda_0 \approx 4.4 \times 10^{-4}$, peak angular twist $\Delta\theta^*_0 \approx 0.030\text{ rad/step}$).

---

### Law 2: Angular Twist $\Delta\theta(t)$ Is the True Annealing Clock—and Gentle Late Hoop Compression Aids Generalization (`S2` vs. `S1` vs. `S0`)

Under standard Linear Decay-to-Zero (`S0`: $\eta_t = \eta_0(1 - p)$ with constant $\lambda_0$, where $p \in [0, 1]$ is warmdown progress), the equilibrium angular step size cools only as a **square root**:

$$\Delta\theta^*_{\text{linear-LR, const-WD}}(p) = \sqrt{2\,\eta_0(1 - p)\,\lambda_0} = \Delta\theta^*_0 \sqrt{1 - p}$$

At `50%` of training (`p = 0.5`), LR is down by half, **but angular subspace rotation is still at `70.7%` of peak violence**. There are exactly two ways to linearize angular cooling so $\Delta\theta^*(p) = \Delta\theta^*_0 (1 - p)$:
- **Path A (`s1_isoradius_wd`)**: Linear LR $\eta_0(1 - p)$ + Coupled Linear WD $\lambda_0(1 - p)$ $\implies$ $\Delta\theta^*(p) \propto (1 - p)$ at **constant container radius** $R^*(p) = R^*_0$.
- **Path B (`s2_quad_lr`)**: Quadratic LR $\eta_0(1 - p)^2$ + Constant WD $\lambda_0$ $\implies$ $\Delta\theta^*(p) \propto (1 - p)$ with **shrinking container radius** $R^*(p) = R^*_0(1 - p)$.

**What the head-to-head race revealed:**
1. **Mid-run proof (`10k → 50k`)**: *Both* linear-angle arms (`S1` and `S2`) dramatically outperformed `S0` across the entire middle of training. At `s = 40,000`, `S0` sat at `1.7406`, `S1` reached `1.6782` (`-0.0624`), and **`S2` reached `1.6089` (`-0.1317` NLL ahead—surpassing `S0`'s `50k` loss 10,000 steps early)**. Thus $\Delta\theta(t)$, not raw $\eta_t$, is the true thermal clock of Muon.
2. **End-of-run crossover (`50k → 60k`, `S2 = 1.4922` vs. `S1 = 1.5114`)**:
   - Why did `S1` slow down in the final `10k` steps (`-0.0685` NLL vs. `S0`'s `-0.1175`) while `S2` held on for `#2` overall (`1.4922` val NLL, **`36.73` `#1` test `en→da` BLEU**)?
   - **Finite-horizon container inertia**: Because actual single-step angular travel is $\Delta\theta_t = \eta_t C / \|W_t\|_F$, holding $\|W_t\|_F$ `2.3×` larger in `S1` (`FFNin = 136.4`) divided fine-tuning angular travel by `2.3×` near the tail, freezing subspaces prematurely. Conversely, in `S2`, as $\eta_t \lambda_0 \to 0$, hoop relaxation slows naturally so $\|W_t\|_F$ settles smoothly to `FFNin = 53.0` (nearly identical to `120k` `augmented_d2z_60m`'s `51.4`) rather than collapsing to zero.
   - **SVD noise-floor pruning**: Constant late weight decay gently shrinks unreinforced low-singular-value directions while active circuits resist decay via coherent gradients and downstream `RMSNorm` rescaling.
   - **Exponent refinement**: `S2` (`(1 - p)^2`) peaked at `s = 59,000` (`1.4922` vs. `1.4923` at `60k`) because $(1 - p)^2 < 0.0025$ over the final `5%` of steps (`57k..60k`). An intermediate power schedule $m(p) = (1 - p)^q$ with **$q \in [1.5, 1.7]$** preserves rapid mid-run angular cooling without coasting over the final `3,000` steps.

---

### Law 3: Interface Impedance Matching & the Output Inverse-Temperature Law (`S5` vs. `S0` vs. `S6`)

Holding **every Muon hyperparameter identical** (`polar_express(8)`, `lr = 0.0175`, `wd = 0.025`, Linear D2Z) and sweeping only **AdamW** (`13.94%` of parameters) across `S6 (2.4e-4) → S0 (6.0e-4) → S5 (1.5e-3, wd=0.025)` produced the **#1 overall winner** (`s5_fast_adamw`: **`1.4868` val NLL**, **`36.26 / 36.59` test BLEU**, **`56.30 / 57.23` test chrF2++**), with strictly monotonic gains at every checkpoint from `s = 1,000` (`3.589 → 3.260 → 2.994`, a **`-0.594` NLL** gap!) to `s = 60,000` (`1.5284 → 1.5057 → 1.4868`, **`-0.0416` NLL**).

Three coupled mechanisms explain why the standard `~29:1` Muon:AdamW LR ratio (`0.0175 : 6e-4`) starves the network and why **`~11.7:1` (`0.0175 : 1.5e-3`)** unlocks both faster convergence and better final generalization:

1. **Muon Has Zero Direct Authority Over Output Logit Scale (Inverse Softmax Temperature)**:
   In a Pre-Norm Transformer with tied input/output embeddings (`lm_head.weight === shared_embedding.weight`), `decoder_norm` normalizes final hidden states to unit RMS (`1.0`) multiplied by the AdamW vector $\gamma_{\text{dec}}$ before taking inner products against AdamW embedding rows $e_v$. Every Muon matrix norm cancels out of the output scale; cross-entropy logit sharpness is controlled **exclusively by AdamW**:

   $$\beta_{\text{out}} \;\propto\; \overline{\|e_v\|}_2 \times \bar{\gamma}_{\text{dec}}$$

   Table 2.2 catches the thermostat compensating red-handed: when `tok_emb` lagged in `s6_slow_adamw` ($\overline{\|e_v\|}_2 = 1.10$, `Emb Frob = 139.3`), AdamW drove `dec_norm_γ` up to `1.891` (and hidden `attn_γ` up to `0.833`) to amplify logits—**yet still stalled at $\beta_{\text{out}} = 2.08$**, whereas `s5_fast_adamw` grew clean token representations ($\overline{\|e_v\|}_2 = 2.24$, `Emb Frob = 288.3`), allowed `dec_norm_γ` to relax to `1.336`, and reached **$\beta_{\text{out}} = 2.99$**.
2. **Eliminating Rare-Subword Starvation**:
   Because BPE token frequencies follow a steep Zipfian distribution and AdamW updates rows sparsely, slow AdamW leaves tail vocabulary vectors under-moved: at `60k` steps, `s6_slow_adamw` had a `6%` norm deficit on rare BPE tokens (`1.063` vs. `1.126` on frequent tokens), whereas `s5_fast_adamw` achieved `<0.5%` parity across all `16,384` tokens (`2.235` vs. `2.246`) within `1.56` epochs.
3. **Eliminating Interface Back-Pressure Improves *Muon's Own* Matrices**:
   Even though Muon's optimizer settings were unchanged across `S6 → S0 → S5`, **Muon's mean Stable Rank rose from `80.1 → 81.5 → 85.1`** while **mean `grad_norm` fell `29%` (`0.38 → 0.33 → 0.27`, the quietest gradients of all runs)**. Physically, Muon is a high-speed 108-matrix core sandwiched between an AdamW intake manifold (`tok_emb`) and an AdamW exhaust nozzle (`decoder_norm` + tied `lm_head`). When AdamW lags, Muon's orthogonal rotations collide against sluggish token coordinates, generating corrective back-pressure gradients; matching their update impedance lets Muon distribute capacity cleanly across more orthogonal singular modes.

---

### Law 4: Continuous Multi-Scale Decay-to-Zero Beats Constant-LR Plateaus (`120k` `d2z` vs. `wsd50`)

At equal `120,000`-step (`3.12`-epoch, `3.46B`-token) compute on `augmented_da_en`:
- **`augmented_d2z_60m`** (`100%` linear Decay-to-Zero from step `2,000` to `120,000`): **`1.4433` val NLL** (`ppl = 4.23`), **`36.58 / 36.90` test BLEU**, **`56.60 / 57.46` test chrF2++**.
- **`augmented_wsd50_60m`** (`50%` peak-LR plateau to `60,000` + `50%` linear warmdown): **`1.4741` val NLL** (`+0.0308` worse), **`36.24 / 36.72` test BLEU** (matched by `s5_fast_adamw` and `s2_quad_lr` in **half the compute** at `60,000` steps!).

Holding peak LR constant across steps `2k–60k` trapped Muon at peak angular temperature $\Delta\theta^*_0 = 0.030\text{ rad/step}$ (`val_nll` plateaued near `~1.91` from `40k` to `60k`) while inflating `tok_emb` Frobenius norm to `306.1` and crushing hidden `attn_γ` to `0.506`. Continuous Decay-to-Zero acts as a **multi-scale coarse-to-fine annealer**, locking in macro-syntactic subspaces early and progressively banking finer lexical and idiomatic structure across all 3 epochs without ever stalling.

---

### Law 5: The Adiabatic-to-Frozen Phase Transition & the $C^1$ Two-Regime Hybrid Schedule (`wsd_hybrid`)

Zooming into the `5,000`-step convergence velocity $-\Delta\mathcal{L}/\Delta t$ of `s2_quad_lr` (`(1 - p)^2`) vs. `s0_d2z_anchor` / `s5_fast_adamw` (`1 - p`) reveals why pure quadratic LR dominates the entire first epoch (`1.5483` at `s = 46,000`, beating `s5_fast_adamw`'s `1.6517` by **`-0.1034` NLL** even with `2.5×` slower AdamW) yet bends horizontal and stalls over the final `14,000` steps (`46k → 60k`, gaining only `-0.056` NLL vs. `s5`'s `-0.165` NLL):

1. **Regime I — Adiabatic Hoop Tracking ($2\,\eta_t\,\lambda_t \gg |\dot{\eta}_t / \eta_t|$, roughly $m(p) \gtrsim 0.15$)**:
   While per-step weight-decay contraction $\eta_t \lambda_0$ outpaces relative LR decay, $\|W_t\|_F$ tracks its instantaneous equilibrium $R^*(t) \propto \sqrt{\eta_t}$ within `2–12%`. Because the denominator shrinks alongside the numerator, actual angular velocity scales as the **square root** of LR:
   $$\Delta\theta_{\text{actual}}(t) = \frac{\eta_t\,C}{\|W_t\|_F} \;\propto\; \frac{\eta_t}{\sqrt{\eta_t}} = \sqrt{\eta_t}$$
   In Regime I, **quadratic LR** $m(p) = (1 - p)^2$ produces **constant-rate linear angular cooling** $\Delta\theta_{\text{actual}}(p) \propto (1 - p)$ (`~ -0.0028 rad / 5k`), plunging rapidly out of the overheated bounce zone ($\Delta\theta > 0.018\text{ rad}$) into the high-yield condensation band ($\Delta\theta \in [0.005, 0.015]\text{ rad}$).

2. **Regime II — Non-Adiabatic Hoop Freeze ($2\,\eta_t\,\lambda_t \lesssim |\dot{\eta}_t / \eta_t|$, roughly $m(p) < 0.15$)**:
   Once $\eta_t$ drops below `~15%` of peak (`s > 38,000` in `s2_quad_lr`), $\eta_t \lambda_0 \to 0$ and the sphere stops shrinking, freezing at a nonzero terminal radius $R_{\text{term}} > 0$ (`R / R*` diverges from `1.12×` at `30k` → `1.54×` at `44k` → `21.7×` at `59k`). **The instant $\|W_t\|_F \to R_{\text{term}}$ freezes, the angular scaling law flips from $\sqrt{\eta_t}$ to $\eta_t$:**
   $$\Delta\theta_{\text{actual}}(t) \approx \frac{\eta_t\,C}{R_{\text{term}}} \;\propto\; \eta_t$$
   Under quadratic LR, $\Delta\theta_{\text{actual}}$ suddenly collapses quadratically (`< 20 rad` total travel across `46k → 60k`), starving the tail; under **linear LR**, frozen-hoop $\Delta\theta_{\text{actual}}(p) \propto (1 - p)$ maintains constant angular cooling right into `p = 1`.

3. **Closed-Form $C^1$ Quadratic-to-Linear Spline (`scheduler: wsd_hybrid`)**:
   To achieve constant-rate angular cooling across **both** regimes—and on multi-epoch runs (`120k–200k` steps), to bank `s2_quad_lr`'s fast Epoch-1 condensation before gliding linearly across Epochs `2–5`—`wsd_hybrid` joins a convex quadratic Phase 1 on $[0, p_k]$ to a linear Decay-to-Zero glide on $[p_k, 1]$ at knee $(p_k, m_k)$ with exact $C^0$ value and $C^1$ derivative continuity ($c_{\text{lin}} = \frac{m_k}{1 - p_k} \in (0, 1]$):

   $$m_{\text{hybrid}}(p) = \begin{cases} \displaystyle c_{\text{lin}}\,(1 - p) + (1 - c_{\text{lin}})\left(1 - \frac{p}{p_k}\right)^2, & 0 \le p < p_k \\[8pt] \displaystyle c_{\text{lin}}\,(1 - p), & p_k \le p \le 1 \end{cases}$$

   Placing the knee just after Epoch 1 ($p_k = 0.36, m_k = 0.22$ on `120k`; $p_k = 0.25, m_k = 0.22$ on `200k`) condenses macro-syntax into the $\Delta\theta \approx 0.010\text{ rad}$ sweet spot within the first pass over the corpus and sustains active linear annealing with nonzero landing slope $-c_{\text{lin}}$ all the way to `max_steps`.

4. **Empirical Test & Crucial Post-Knee Flattening Discovery (`flagship_hybrid_120k` & `flagship_hybrid_200k`)**:
   - In Phase 1 (`1k → 31k`), `flagship_hybrid_200k` and `flagship_hybrid_120k` outperformed **every historical run**—beating even `s2_quad_lr` (`1.8096` vs. `1.8682` at `20k`) and opening a `-0.118` NLL lead over `flagship_tempered_120k` at `45k` (`1.6208` vs. `1.7389`).
   - **However, immediately past the knee (`52k → 117k`), both hybrid curves bent sharply into a shallow crawl (`~ -0.0075` NLL per `5k` steps)**—allowing `flagship_tempered_120k` (`wsd_power(1.5)`) to overtake `flagship_hybrid_200k` at `s = 81,000` and `flagship_synth_120k` to overtake it at `s = 94,000` (`1.4662` vs. `1.5296` at `98k`). Why did `wsd_hybrid` exhibit the exact early-quench / mid-run flattening trap it was designed to avoid? Law 6 resolves the complete differential geometry of curve shapes.

---

### Law 6: Multi-Scale Zipf-Langevin Relaxation, Exponential Weight-Decay Forgetting, and the Cooling-Exponent Sum Rule ($q_{\text{LR}} + q_{\text{WD}} \approx 1.75$)

Why do five seemingly reasonable Decay-to-Zero schedules produce five dramatically different curve geometries—constant-LR thermal plateaus (`wsd50`), late concave-down plunges (`wsd_linear`), early breakthroughs followed by tail freeze-out (`s2_quad_lr`), post-knee crawls (`wsd_hybrid`), and smooth multi-epoch dominance (`flagship_tempered_120k`)? Integrating the **exact non-equilibrium radial recurrence** alongside **Zipfian learning-vs-forgetting dynamics** explains all `1,050` validation checkpoints across all 13 augmented runs with **$R^2 = 0.9914$ (`RMSE = 0.0222` NLL)** using strictly non-negative physical weights.

#### 6.1 Exact Non-Adiabatic Radial Recurrence & True Hypersphere Odometer $\Theta(t)$
Dropping the quasi-stationary $R_t \approx R^*(t)$ approximation, the exact expected squared Frobenius norm $R_t^2 = \|W_t\|_F^2$ evolves via the deterministic 1D recurrence (with initial normalized radius $R_0 / C \approx 1.0$, where $C \approx 240$ for `512 → 1792` SwiGLU projections):

$$R_{t+1}^2 \;=\; (1 - \eta_t \lambda_t)^2 R_t^2 \;+\; \eta_t^2 C^2, \qquad \Delta\theta_t \;=\; \frac{\eta_t C}{R_t}, \qquad \Theta(t) \;=\; \sum_{s=0}^{t-1} \Delta\theta_s$$

As shown in Table 2.2 ("Exact ODE Pred `FFNin`"), this single zero-parameter recurrence predicts the terminal Frobenius norm of every 2D matrix block across all 13 runs (`39.4` to `136.4`) to within **`0.4%–4.2%`** (`81.6` predicted vs. **`81.3` measured** on `flagship_tempered_120k`). Because Pre-Norm `RMSNorm` makes forward activations scale-invariant to $R_t$, **$\Delta\theta_t = \eta_t C / R_t$—not Euclidean $\eta_t$—is the true Riemannian step velocity on the operator hypersphere**.

#### 6.2 Exponential Weight-Decay Forgetting Horizon vs. Zipfian Feature Accumulation
Unrolling $W_{t+1} = (1 - \eta_t\lambda_t)W_t - \eta_t U_t$ reveals why naive Euclidean odometer $\mathcal{S}(T) = \int_0^T \eta_t\,dt$ **cannot** be maximized blindly (`wsd50` had the largest $\int\eta\,dt = 1,557.5$ yet lost by `+0.0308` NLL; `s2_quad_lr` had `-32.5%` smaller $\int\eta\,dt$ than `s0` yet won by `-0.0135` NLL):

$$W_T \;=\; -\sum_{s=0}^{T-1} S_{\text{surv}}(s \to T)\,\eta_s U_s, \qquad S_{\text{surv}}(s \to T) \;\approx\; \exp\!\left(-\int_s^T \eta_u \lambda_u\,du\right)$$

Because full-run $\int_0^T \eta_u\lambda_u\,du$ spans `13` to `39` (`e^{-26} ≈ 5 × 10^{-12}`), **early displacements are exponentially erased unless carried forward by macro-subspace alignment**:
- Consider a linguistic circuit $k$ whose corpus trigger fires with Zipfian batch probability $f_k \in [2 \times 10^{-5},\; 4 \times 10^{-2}]$ (from core syntax firing every `25` steps down to `ATTESTED` idioms firing `1–6` times per `38,226`-step epoch), conditioned on upstream hidden-layer alignment $u(t) = 1 - e^{-\Theta(t)/\Theta_0}$ ($\Theta_0 \approx 350\text{ rad}$):

$$\frac{dw_k}{dt} \;=\; \underbrace{\alpha\,f_k\,\Delta\theta_t\,\big(u(t) - w_k(t)\big)}_{\text{Zipfian data-driven learning}} \;-\; \underbrace{\beta\,\eta_t\lambda_t\,w_k(t)}_{\text{Weight-decay & orthogonal forgetting}}$$

- Using $\eta_t\lambda_t \approx \frac{1}{2}(\Delta\theta_t)^2$, the quasi-stationary ceiling of tier $f_k$ at angular temperature $\Delta\theta_t$ is:

$$w_k^*(\Delta\theta_t) \;=\; \frac{u(t)}{1 \;+\; \Delta\theta_t / \theta_{\text{crit}}(f_k)}, \qquad \theta_{\text{crit}}(f_k) \;=\; \frac{2\alpha}{\beta}\,f_k$$

Every feature frequency tier $f_k$ therefore has a **critical condensation temperature $\theta_{\text{crit}}(f_k) \propto f_k$**:
1. **Why Constant-LR Plateaus Stall Hard (`augmented_wsd50_60m`, `30k → 60k` stuck at `val_nll ≈ 1.91`)**: At constant $\Delta\theta_0 = 1.69^\circ$, all tail features with $f_k \ll \frac{\beta}{2\alpha}\Delta\theta_0$ decay by $e^{-\eta_0\lambda_0/f_k} \ll 1$ *between consecutive sightings*. Over `99%` of weights written before `s = 84,000` are erased ($S_{\text{surv}} < 0.01$), leaving only `25k` steps (`0.66` epochs) of surviving memory.
2. **Why Linear D2Z Accelerates Downward at the Tail (`s0`, `s5`, `augmented_d2z_60m`)**: In addition to slow Zipfian modes, fast local high-curvature jitter contributes a concave reversible thermal elevation $\Delta\mathcal{L}_{\text{thermal}}(\eta_t) \approx c_1\sqrt{\eta_t} + c_2\eta_t$ (`+0.50` NLL at peak `η = 0.0175`). Because $\frac{d}{dp}\sqrt{1 - p} = -\frac{1}{2\sqrt{1 - p}} \to -\infty$ as $p \to 1$, draining the remaining thermal cloud produces a characteristic concave-down plunge over the final `15%` of linear warmdown.
3. **Why `wsd_hybrid` Looked `-0.12` Ahead Early, Then Flattened Post-Knee (`flagship_hybrid_120k` & `200k`)**:
   - Along the coupled-WD fast-AdamW family (`tempered_120k`, `hybrid_120k`, `hybrid_200k`), all `248` post-10k checkpoints obey the two-state decomposition ($R^2 = 0.9964$, `RMSE = 0.0091` NLL):
     $$\mathcal{L}_{\text{val}}(t) \;\approx\; 2.2089 \;-\; 0.0382\,\ln\!\left(\int_0^t \eta\,ds\right) \;-\; 0.0480\,\ln t \;+\; \underbrace{1.076\,\sqrt{\eta_t} \;+\; 20.48\,\eta_t}_{\Delta\mathcal{L}_{\text{thermal}}(\eta_t)}$$
   - Dropping rapidly to `22%` LR at the knee cashed in **`71%` (`-0.355` NLL) of the reversible thermal quench up front**—creating the illusion of deeper macro-convergence at `40k` while actually traveling *less* basin distance (`∫η = 397` vs. `tempered_120k`'s `531`). Once $\mathcal{L}_{\text{val}}(t)$ caught up to the moving equilibrium floor at the knee, $d\mathcal{L}/dt$ collapsed onto the slow Phase-2 glide (`-0.0075` NLL / `5k`), allowing `flagship_tempered_120k` (having banked `∫η = 843.5` and `782` `Hot` + `607` `Mid` radians across full corpus passes) to dive past `hybrid_200k` at `s = 81k`.

#### 6.3 Angular-Band Residence Spectrum & The Cooling-Exponent Sum Rule ($q_{\text{LR}} + q_{\text{WD}} \approx 1.75$)
Partitioning each run's exact Riemannian trajectory $\Delta\theta_t = \eta_t C / R_t$ into four physical angular bands exposes why `flagship_tempered_120k` (`1.4061`) achieved balanced multi-scale coverage while both `wsd50` and `wsd_hybrid` starved critical bands:

| Run (`Horizon`) | `10%` Survival Span ($S_{\text{surv}} \ge 0.10$) | `Hot` (`> 1.15°`) Steps (`Rad`) | `Mid` (`0.55°–1.15°`) Steps (`Rad`) | `Fine` (`0.15°–0.55°`) Steps (`Rad`) | `Quench` (`< 0.15°`) Steps (`Rad`) | Outcome (`Best NLL`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `augmented_wsd50_60m` (`120k`) | `25k` (`0.66 ep`) | **`88.6k` (`2,471`)** | `20.8k` (`321`) | `8.1k` (`51`) | `2.5k` (`3.3`) | Over-boiled (`1.4741`) |
| `augmented_d2z_60m` (`120k`) | `35k` (`0.92 ep`) | `61.7k` (`1,537`) | `40.4k` (`625`) | `13.9k` (`89`) | `4.0k` (`5.3`) | Balanced const-WD (`1.4433`) |
| `s0` / `s5` (`60k`, linear) | `24k` (`0.65 ep`) | `29.7k` (`730`) | `20.2k` (`311`) | `7.8k` (`49`) | `2.4k` (`3.2`) | `1.5057` / **`1.4868`** |
| `s2_quad_lr` (`60k`, quad) | `37k` (`0.99 ep`) | `16.9k` (`405`) | `19.0k` (`283`) | `13.1k` (`78`) | `11.0k` (`9.9`) | `1.4922` *(tail freeze)* |
| `flagship_synth_120k` (`120k`) | `49k` (`1.28 ep`) | `45.6k` (`1,124`) | `41.6k` (`628`) | `21.4k` (`132`) | `11.4k` (`12.2`) | **`1.4126`** *(`FFNin=45.3`)* |
| **`flagship_tempered_120k` (`120k`)** | **`64k` (`1.68 ep`)** | **`32.2k` (`782`)** | **`41.2k` (`607`)** | **`29.7k` (`180`)** | **`17.0k` (`18.2`)** | **`1.4061` (#1 Record)** |
| `flagship_hybrid_120k` (`120k`) | `87k` (`2.29 ep`) | **`12.8k` (`302`)** | `25.6k` (`357`) | `65.1k` (`420`) | `16.4k` (`21.9`) | Starved `Hot/Mid` (`1.558 @ 59k`) |
| `flagship_hybrid_200k` (`200k`) | `128k` (`3.35 ep`) | **`14.5k` (`346`)** | `29.9k` (`414`) | **`127.0k` (`830`)** | `28.6k` (`38.5`) | Starved `Hot/Mid` (`1.496 @ 117k`) |
| *`linear_tempered_120k` (`120k`)* | *`48k` (`1.27 ep`)* | *`44.4k` (`1,104`)* | *`45.4k` (`685`)* | *`22.5k` (`142`)* | *`6.4k` (`9.0`)* | *Bracketing $q_{\text{LR}} = 1.0$ test* |

Why did `wsd_hybrid` + `coupled_lr(0.35)` starve `Hot` (`0.35` epochs!) and `Mid` (`0.7` epochs)? Because for power-law LR $\eta(p) \propto (1 - p)^{q_{\text{LR}}}$ and effective WD decay $\lambda(p) \propto (1 - p)^{q_{\text{WD}}}$, equilibrium angular cooling obeys:

$$\Delta\theta^*(p) \;=\; \sqrt{2\,\eta(p)\,\lambda(p)} \;\propto\; (1 - p)^{\frac{q_{\text{LR}} + q_{\text{WD}}}{2}}$$

Achieving log-balanced multi-scale residence across `Hot`, `Mid`, and `Fine` requires an invariant **Cooling-Exponent Sum Rule**:

$$q_{\text{LR}} \;+\; q_{\text{WD}} \;\approx\; 1.65\text{–}1.95$$

- Under **constant WD ($q_{\text{WD}} = 0$)**: optimal $q_{\text{LR}}^* \approx 1.5\text{–}1.8$ (explaining why `s2_quad_lr` beat `s0` at `60k` and `flagship_synth_120k` reached `1.4126`).
- Under **Tempered Coupled WD (`coupled_lr` with `min_ratio = 0.35`, which already contributes $q_{\text{WD,eff}} \approx 0.65$ AND holds container inertia $R_t$ `1.8×` larger at `FFNin = 81.3` vs. `45.3`)**:
  - `wsd_hybrid` **double-counted angular cooling** ($q_{\text{LR,eff}} + q_{\text{WD}} > 3.3$), plunging out of `Hot` and `Mid` before completing a single corpus pass.
  - Conversely, the Sum Rule shifts the optimal LR exponent down to **$q_{\text{LR}}^* \in [1.00,\; 1.40]$**—bracketed directly by `flagship_tempered_120k` ($q_{\text{LR}} = 1.50$, $q_{\text{LR}} + q_{\text{WD}} \approx 2.15$) from above and `flagship_linear_tempered_120k` ($q_{\text{LR}} = 1.00$, $q_{\text{LR}} + q_{\text{WD}} \approx 1.65$, whose `44k / 45k / 23k / 6k` angular spectrum matches `flagship_synth_120k` while delivering `+24.5%` greater Euclidean AdamW/Muon travel `∫η = 1,050` and zero container over-compression) from below!

---

## 4. Sub-Surface Linguistic Dynamics: The `"hen"` Case Study

Once validation NLL drops below `~1.53`, final-checkpoint translations on standard clauses look nearly human-perfect across all runs (`Car #1`: `"- One of us has to find the car!"`, `Station`: `"Vi skal over til stationen, før det sidste tog går."`, `Rødgrød`: `"It can't be true that you've never tasted red porridge with cream!"`). At that point, **subtle non-isomorphic target-language nuances** become our sharpest microscope into how optimizer dynamics shape the learned distribution under the surface.

### 4.1 Why `Car #2` (`"- One of us have to get to the car..."`) Is a Precision Probe
In `Station / Train` (`"We need to get over to the station..."`), English explicitly supplies `"over"`, so every model trivially maps `"get over to"` → `"over til"`. In `Car #2` (`"- One of us have to get to the car..."`), English has **only** `"get to"`. Both of the following Danish translations are grammatical:
- **Economical backbone (`9` BPE tokens)**: `"- En af os skal til bilen..."` (or `"må til bilen..."`)
- **Idiomatic directional construction (`10` BPE tokens)**: `"- En af os skal hen til bilen..."` (or `"må hen til bilen..."` / `"er nødt til at komme hen til bilen..."`), inserting the unprompted Danish directional particle **`"hen"`** (*over/across toward a distal target*).

### 4.2 Exact Per-Checkpoint `"hen"` Emergence & Sub-Surface Logit Probe (`best.pt`)

To connect surface canary timelines in [reports/canary_comparison.md](../reports/canary_comparison.md) with internal probability mass, we audited every `1,000`-step greedy eval in `metrics.jsonl` alongside exact teacher-forced conditional probabilities $P(w \mid \text{"- En af os skal"})$, full sequence log-likelihoods $\sum \log P(w_t \mid w_{<t}, x)$, and beam-search length-penalty sensitivity (`α = 0.6` vs. `α = 1.0`) at `best.pt`:

| Run | Greedy Eval `"hen"` Count (`metrics.jsonl`) | First `"hen"` Step | `"hen"` in Final `15k` Steps | $P(\text{"hen"})$ vs. $P(\text{"til"})$ after `"- En af os skal"` | Raw $\sum \log P$: `skal_til` (`L=9`) vs. `skal_hen_til` (`L=10`) | Raw $\sum \log P$: `maa_til` (`L=9`) vs. `maa_hen_til` (`L=10`) | `best.pt` Beam-4 Decode (`α = 0.6`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`flagship_tempered_120k`** | **`23 / 120`** | `88,000` (`2.30 ep`) | **`12 / 15` (`80%`)** | **`26.5%` > `12.5%`** | `-5.315` < **`-4.608`** | `-5.331` < **`-4.744`** | **`- En af os skal hen til bilen...`** |
| **`flagship_synth_120k`** | **`26 / 120`** | `59,000` (`1.54 ep`) | **`14 / 15` (`93%`)** | **`25.9%` > `11.3%`** | `-5.211` < **`-4.607`** | `-5.978` < **`-5.085`** | **`- En af os skal hen til bilen...`** |
| **`s5_fast_adamw`** | `7 / 60` | **`18,000`** (`0.47 ep`) | `2 / 15` (`48k, 52k`) | `16.6%` vs. `32.4%` | `-4.177` vs. `-5.094` | `-4.396` vs. `-5.057` | `- En af os skal til bilen...` |
| **`s1_isoradius_wd`** | **`10 / 60`** | `46,000` (`1.20 ep`) | **`10 / 15` (`67%`)** | **`26.5%` > `18.5%`** | `-5.498` < **`-5.339`** | `-5.849` < **`-5.409`** | **`- En af os skal hen til bilen...`** |
| **`s6_slow_adamw`** | **`6 / 60`** | `50,000` (`1.31 ep`) | **`6 / 15` (`55%` of `50k–60k`)** | **`21.8%` > `21.3%`** | `-4.876` vs. `-5.152` | `-5.011` < **`-4.981`** | **`- En af os må hen til bilen...`** |
| **`s2_quad_lr`** | `3 / 60` | `42,000` (`1.10 ep`) | `1 / 15` (`51k`) | `10.8%` vs. `22.0%` | `-5.013` vs. `-5.848` | `-5.650` < **`-5.443`** | `- En af os skal til bilen...` |
| **`s3_stiff_hoop`** | `3 / 60` | `54,000` (`1.41 ep`) | `3 / 15` (`54k, 55k, 58k`) | `9.0%` vs. `25.1%` | `-4.728` vs. `-6.150` | `-5.155` vs. `-5.618` | `- En af os skal til bilen...` |
| **`s0_d2z_anchor`** | `0 / 60` | *never* | `0 / 15` | `10.3%` vs. `30.2%` | `-4.528` vs. `-5.919` | `-5.390` vs. `-6.056` | `- En af os skal til bilen...` |
| **`s4_hot_ram_iso`** | **`0 / 60`** | *never* | **`0 / 15`** | **`6.5%`** vs. `20.2%` | `-4.685` vs. `-6.167` | `-5.363` vs. `-6.308` | `- En af os skal til bilen...` |
| **`augmented_d2z_60m`** | `5 / 120` | `94,000` (`2.46 ep`) | `4 / 15` (`105k, 115k, 118k`) | **`17.8%`** vs. `22.4%` | `-4.567` vs. **`-5.050`** | `-5.676` < **`-5.548`** | `- En af os skal til bilen...` |
| **`augmented_wsd50_60m`** | **`0 / 120`** | *never* | **`0 / 15`** | **`6.7%`** vs. `22.8%` | `-4.587` vs. `-6.129` | `-5.045` vs. `-5.764` | `- En af os skal til bilen...` |
| `default_60m` (`OPUS`) | `1 / 50` | `45,000` (`18.4 ep`) | `1 / 15` (`45k`) | `9.9%` vs. `33.5%` | `-4.950` vs. `-6.034` | `-5.070` vs. `-5.286` | `- En af os skal til bilen...` *(α=1.0 → `må hen til`)* |

### 4.3 Two Competing Sub-Surface Forces Governing Pragmatic Nuance

Table 4.2 uncovers a striking **two-force tug-of-war** beneath surface decoding:

1. **Force 1 — Fast Interface Alignment Accelerates Pragmatic Discovery by `2.5×` (`s5_fast_adamw` at `s = 18,000`)**:
   - `s5_fast_adamw` emitted `"- En af os skal hen til bilen."` at **`s = 18,000` (`0.47` epochs)**—**`24,000` to `36,000` steps earlier** than any other `60k` run (`s2` at `42k`, `s1` at `46k`, `s6` at `50k`, `s3` at `54k`) and `76,000` steps earlier than `augmented_d2z_60m` (`94k`), repeating `"hen"` across `18k, 26k, 30k, 42k, 45k, 48k, 52k`.
   - Even at `s = 60,000`, `s5_fast_adamw` assigns **`+1.00 nat` (`2.7×` higher sequence probability)** to `"- En af os må hen til bilen..."` (`-5.057`) than `s0_d2z_anchor` (`-6.056`), and `1.6×` higher conditional probability $P(\text{"hen"} \mid \text{"skal"}) = 16.6\%$ vs. `S0`'s `10.3%`. Because `2.5×` faster AdamW settled basic lexical coordinates within the first `6k` steps, Muon's cross-attention and decoder subspaces could differentiate optional pragmatic particles inside the first half-epoch.
   - Conversely, **excessive angular violence** (`s4_hot_ram_iso`: `0 / 60`, $P(\text{"hen"}) = 6.5\%$) and **prolonged hot plateaus** (`augmented_wsd50_60m`: `0 / 120`, $P(\text{"hen"}) = 6.7\%$) continuously scrambled low-energy pragmatic directions, erasing `"hen"` across the entire run.

2. **Force 2 — Late Hoop Compression & Sharp Output Temperature Favor Brevity Over Optional Particles (`S1` & `S6` vs. `S5` & `S3` in `53k–60k`)**:
   - Why did `s1_isoradius_wd` (`10 / 15` checkpoints in `46k–60k`) and `s6_slow_adamw` (`6 / 11` checkpoints in `50k–60k`) emit `"hen"` across the **majority of late checkpoints** (and win `best.pt` `beams=4` decoding with `"hen"`), whereas `s5_fast_adamw` shifted its argmax mode from `"må hen til bilen..."` (`s = 52k`) to `"må/skal til bilen..."` (`s = 53k–60k`)?
   - **An optional particle costs one extra autoregressive probability factor**: For a `10`-token sequence (`skal hen til bilen...`) to beat a `9`-token sequence (`skal til bilen...`) under argmax or low length penalty (`α = 0.6`), the product $P(\text{"hen"} \mid \text{"skal"}) \cdot P(\text{"til"} \mid \text{"skal hen"})$ must exceed $P(\text{"til"} \mid \text{"skal"})$. In noisy parallel corpora (`OPUS-100` / subtitles), bare `"til"` is the majority reference (~65%) and `"hen til"` is the idiomatic minority (~25%).
   - **Container compression acts as Minimum-Bayes-Risk singular-value shrinkage**: Keeping the container un-shrunk in `s1_isoradius_wd` (`FFNin = 136.4`) preserved the full peripheral singular subspace encoding spatial displacement, making **`"hen"` the #1 conditional token (`26.5% > 18.5%`) and beating `skal_til` in raw unpenalized log-likelihood (`-5.339 > -5.498`)**. Conversely, squeezing the hoop to `wd = 0.045` (`s3_stiff_hoop`, `FFNin = 39.4`) crushed $P(\text{"hen"})$ down to `9.0%`.
   - **Output temperature concentration**: As $\beta_{\text{out}}$ sharpened from `2.08` (`s6_slow_adamw`, where softer logits kept `"hen"` at `21.8%–22.4%` > `"til"`) to `2.99` (`s5_fast_adamw`) and `3.75` (`augmented_d2z_60m`), probability mass concentrated slightly further onto the high-prior `9`-token mode—improving corpus-wide BLEU (`+0.32` to `+0.65` test BLEU) while making the `10`-token `"hen"` branch require either milder length penalty (`α ≈ 1.0`, which flips `default_60m` directly to `"- En af os må hen til bilen..."` and `s1..s4` to `"- En af os er nødt til at komme til bilen..."`) or a moderated late container squeeze.

> **Key Qualitative-Quantitative Synthesis**: Corpus NLL and BLEU measure **mode calibration and risk minimization** (rewarding gentle late hoop compression), whereas idiomatic particles like `"hen"` measure **preservation of minority pragmatic subspaces** (acquired fastest when AdamW interfaces keep pace with Muon, damaged by high $\Delta\theta^*$ violence, and attenuated if late weight decay over-compresses $\|W\|_F$ or decoding penalizes length via small `α`).

### 4.4 Multi-Probe Longitudinal Validation: 8 Non-Isomorphic Pragmatic Canaries

Because a single qualitative canary (`N = 1`) is inherently sensitive to decision-boundary ties, we expanded the canonical canary suite ([src/polyglot/config.py](../src/polyglot/config.py)) with **8 bidirectional non-isomorphic pragmatic probes** (`4 en→da` + `4 da→en`) where one language naturally uses a subtle particle, reflexive, or grammatical construction absent in the other, and backfilled every archived checkpoint (`step_*.pt` in `/run/media/th/Library/scratch/polyglot/checkpoints/`) into `checkpoints/*/backfill_cache.json` and [reports/canary_comparison.html](../reports/canary_comparison.html).

Corpus coverage audits (`polyglot coverage`) confirm that the first seven target expressions are **`COMMON` (`100+` training pairs in both OPUS-100 and `augmented_da_en`)**—`sagde jo` (`147` OPUS / `804` Aug), `vel` (`2,554` / `15,964`), `glæder mig` (`614` / `5,487`), `derhjemme` (`203` / `3,608`), `Vent lige` (`146` / `265`), `slipper` (`299` / `2,104`), `gør ikke noget` (`155` / `515`)—while the high-bar multi-word idiom `kom noget til` is **`ATTESTED` (`5` OPUS / `25` Aug)**, cleanly separating single-epoch pragmatic alignment from multi-epoch idiom crystallization:

| Probe (`Direction`) | Non-Isomorphic Target Nuance | `s5_fast_adamw` (`#1` NLL) | `s2_quad_lr` (`#2` NLL) | `s0_d2z_anchor` (Control) | `s1_isoradius_wd` (Un-shrunk $R^*$) | `s3_stiff_hoop` (`wd = 0.045`) | `s4_hot_ram_iso` (`+43%` $\Delta\theta^*$) | `d2z` vs. `wsd50` (`120k`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`"I told you it wouldn't be as easy..."`** (`en→da`) | Zero-trigger presupposition **`sagde jo`** | **`✓ jo`** (`60k` G & B4) | omits `jo` | **`✓ jo`** (`60k` G & B4) | **`✓ jo`** (`60k` G & B4) | `60k` G only (*B4 strips `jo`!*) | **never (`0/6`)** | **`d2z`: `✓ jo`** / `wsd50`: **never (`0/30`)** |
| **`"You haven't forgotten..., have you?"`** (`en→da`) | Tag **`vel?`** (vs. calque `har du?`) | **`20k..60k` (`5/6` ✓)**, B4 `✓` | **`20k, 40k..60k` (`5/7` ✓)**, B4 `✓` | `40k..60k` (`3/6` ✓), B4 `✓` | `40k..60k` (`3/6` ✓), B4 `✓` | `40k..60k` (`3/6` ✓), B4 `✓` | **regresses to `⚠ har du?` (`50k, 60k` & B4!)** | **`d2z`: `16k` (`17/30`)** / `wsd50`: `48k` (`12/30`) |
| **`"I'm really looking forward to..."`** (`en→da`) | Reflexive **`glæder mig`** + **`derhjemme`** | `4/6` ✓, B4 **`✓ glæder mig`** | **`6/7` ✓ (`30k..60k`)**, B4 **`✓`** | `4/6` ✓, B4 **`✓ glæder mig`** | `4/6` ✓, B4 **`✓ glæder mig`** | `3/6` ✓, **B4 regresses to `ser frem til`!** | `4/6` ✓, B4 `✓` | **`d2z`: `4k` (`25/30`)** / `wsd50`: `8k` (`20/30`) |
| **`"Wait a second, let me check..."`** (`en→da`) | High-bar minimizer **`Vent lige...`** | `0/6` *(B4 truncates clause)* | `0/7` | `0/6` | `0/6` | `0/6` | `0/6` | **Emerges at `116k–120k` (`>3.0 ep`)** in G! |
| **`"Så slipper vi i det mindste for..."`** (`da→en`) | **`slippe for at`** → `"don't have to / avoid"` | **B4: `✓ "don't have to"`** *(only `60k` native!)* | `"get out of here..."` | `"get out of here..."` | `"get out of here..."` | B4: `✓ "get away from driving"` | `"get out of the way..."` | **`d2z` (`96k..120k`): `✓`** / `wsd50`: `"can go"` (*inverted!*) |
| **`"Det gør vel ikke noget, hvis..."`** (`da→en`) | **`gør ikke noget`** + **`vel`** appeal | **B4: `✓ "doesn't matter...?"`** | B4: `"Doesn't it matter...?"` | **B4: `✓ "doesn't matter"`** | B4: `⚠ "won't do anything?"` | **B4: `✓ "doesn't matter...?"`** | B4: `⚠ "won't do anything?"` | **`d2z`: `✓ "I guess it doesn't matter"`** (`8/30` G) |
| **`"Der sad to gamle mænd ... skak."`** (`da→en`) | **`sad ... og spillede`** → `"sitting ... playing"` | `50k..60k` (`2/6` ✓), B4 **`✓`** | **`40k..60k` (`4/7` ✓)**, B4 **`✓`** | `50k..60k` (`2/6` ✓), B4 **`✓`** | `0/6` G, B4 **`✓`** | **`0/6` G & B4 fails (`"sat ... and played"`)!** | `50k..60k` (`2/6` ✓), B4 `✓` | **`d2z` (`72k..120k`, `10/30`): `✓`** / `wsd50` B4: `"sat...played"` |
| **`"...at ingen kom noget til i ulykken."`** (`da→en`) | High-bar **`kom noget til`** → `"got hurt"` | `"was involved"` (`0/6`) | `"got into"` (`0/7`) | `"got into"` (`0/6`) | `⚠ "came into"` (`0/6`) | `⚠ "came to"` (`6/6` ⚠) | `⚠ "came into"` (`5/6` ⚠) | **ONLY `d2z` (`120k`) cracks `✓ "no one got hurt"`!** |

**Four Cross-Probe Regularities Confirmed by the Backfilled Archive:**
1. **Exact Replication of `"hen"` on Zero-Trigger `"sagde jo"`**: Just like `"hen"`, the unprompted Danish presupposition particle **`"jo"`** is completely wiped out (`0` checkpoints) by high angular violence (`s4_hot_ram_iso`) and prolonged hot plateaus (`augmented_wsd50_60m`), stripped out of Beam-4 by excessive hoop stiffness (`s3_stiff_hoop`, `wd = 0.045`), and cleanly preserved in both greedy and Beam-4 by `s0`, `s1`, `s5`, `s6`, and `augmented_d2z_60m`.
2. **`2×` Faster Idiomatic Stabilization Under Fast AdamW (`S5`) & Linear Angular Cooling (`S2`)**: On epistemic tag conversion (`"have you?"` → `"vel?"`), both `s5_fast_adamw` and `s2_quad_lr` escaped the Anglophone `"har du?"` calque at **`s = 20,000`** (`20,000` steps ahead of `s0`, `s1`, `s3` at `40,000`), while `augmented_d2z_60m` unlocked `"vel?"` `32,000` steps earlier than `augmented_wsd50_60m` (`16k` vs. `48k`). On `"slippe for at"`, `s5_fast_adamw` was the **only** `60k` run to synthesize `"At least we don't have to..."`.
3. **Over-Stiff Hoop Compression (`s3_stiff_hoop`, `wd = 0.045`) Systematically Prunes Non-Isomorphic Constructions**: Across three separate probes, `wd = 0.045` (`FFNin = 39.4`) stripped `"jo"` in Beam-4, regressed `"glæder mig til"` back to the calque `"ser virkelig frem til"`, and failed to convert `"sad ... og spillede"` into `"sitting ... playing"`.
4. **Multi-Epoch (`>3.0 ep`) Cooling Horizon Unlocks Rare Compositional Idioms**: High-bar constructions (`"Vent lige..."` and `"ingen kom noget til"` → `"no one got hurt"`) remained unsolved at `60k` (`1.56 ep`) across all 7 arms and only emerged at `116k–120k` (`3.0–3.1 ep`) under continuous Decay-to-Zero (`augmented_d2z_60m`).

### 4.5 Corpus-Audited 32-Probe 5-Axis Reasoning Benchmark & Discrete Crystallization Dynamics

To track higher-order linguistic reasoning alongside continuous NLL and SacreBLEU, we curated a **32-probe (`16 en→da` + `16 da→en`) diagnostic suite** ([src/polyglot/reporting.py](../src/polyglot/reporting.py)) weighted `0..5` across five capability axes (**Semantic** polysemy/negation scope, **Syntactic** V2/BIFF/clefts, **Pragmatic** modal particles & deictics, **Lexical** idioms & false friends, and **Morphology** `sin/hans` reflexivity, compounds & gender agreement) and audited every probe against all `890,303` `OPUS-100` and `11,108,785` `augmented_da_en` parallel pairs:

1. **Separating Corpus Poisoning from True `60M` Reasoning Ceilings**:
   - Auditing bilingual aligned co-occurrences revealed that the only three probes initially solved by `0/16` runs were **corpus-poisoned or unattested** (`"slå koldt vand i blodet"` had `5:1` literal `quickmt` machine-translation noise *"put/beat cold water in the blood"* over `"calm down"`; passive `"renten blev sat op"` occurred `0×` while `"blev sat op"` aligned `17:1` with `"was set up"`; `"stand out in"` aligned `21:2` with metaphorical `"skille sig ud"`). Replacing them with verified corpus-fair probes (`"stand outside in the heavy rain"`, `"renten blev hævet"`, `"slå to fluer med ét smæk"`, `36:0` clean `"two birds with one stone"`) immediately jumped the first two to `17/17 ✓` and `16/17 ✓`, while confirming that `36 / 11.1M` (`3 ppm`) multi-word opaque idiom memorization (`"slå to fluer med ét smæk"`) marks a genuine `60M`-parameter exposure ceiling.
   - Genuinely hard low-solve probes—anti-reflexive world-knowledge binding (`"listen to his heart"` → `"hans hjerte"` vs. clause-subject `"sit hjerte"`), triple polysemy (`"ticket was fine ... gave her a fine ... phone had no charge"` → `"i orden ... bøde ... strøm"`), embedded dummy-subject `"hvad der ... hvem der ... lade stå åben"`, and false-friend `"grinede af"` (`"laughed at/about"`, not `"*grinned"`)—are all richly attested (`39×–519×` clean pairs), testing true compositional disambiguation.
2. **Tempered Hoop Relaxation (`flagship_tempered_120k`) Wins Both NLL and Pragmatic Mastery**:
   - Across all 17 runs, **`flagship_tempered_120k`** ranks **#1 on both Val NLL (`1.4061`) and 32-Probe Composite Mastery (`81.5%`, Pragmatic `85.2%`, Morphology `84.2%`, Syntactic `82.6%`, Semantic `75.3%`)**. Crucially, on held-out Beam-4 decoding it simultaneously emits **`"- En af os skal hen til bilen..."`** (`P("hen" | "skal") = 26.5% > P("til") = 12.5%`, raw sequence `log P = -4.608 > -5.315`), **`"Jeg sagde jo, det ikke ville være så nemt..."`** (which constant-WD `flagship_synth_120k` stripped!), and **`"It won't matter if I open the window for a moment, will it?"`** (preserving `vel` appeal).
3. **Post-Epoch-1 Argmax Crystallization & NLL-Plateau / BLEU-Jump Transitions**:
   - Plotting 5-Axis Mastery on a fixed common-probe denominator reveals a sharp **argmax crystallization jump** right after Epoch `1.0` (`s ≈ 38.2k`) whenever per-step angular jitter $\Delta\theta_t$ drops below **`~0.58°–0.60°` (`0.010 rad`)**: competing calque and idiomatic modes already learned continuously in log-probability cross `50%` posterior mass once step-to-step subspace jitter stops scrambling the decision boundary.
   - Similarly, transient `1k–2k` plateaus or `+0.005` bumps in teacher-forced Validation NLL frequently coincide with **positive `+1.0` to `+1.8` jumps in autoregressive SacreBLEU**: reorganizing a shared cross-attention/decoder subspace out of a high-entropy mixtures-of-phrasings saddle point briefly increases token-level teacher-forced surprise on multi-modal references while immediately sharpening coherent full-sentence beam generation.

---

## 5. Confirmed Synthesis & Active Variational Bracketing

1. **Confirmation of Section 5 Synthesis Predictions (`flagship_synth_120k` & `flagship_tempered_120k`)**:
   - Combining `s5_fast_adamw` (`adamw_lr = 1.5e-3, wd = 0.025`) with `wsd_power(1.5)` reached **`val_nll = 1.4126`** (`TEST` BLEU `36.93 / 37.61`) in `flagship_synth_120k`, and adding **Tempered Hoop Relaxation** (`coupled_lr` with `muon_wd_min_ratio = 0.35`, holding terminal `FFNin = 81.3` vs. `45.3`) reached **`val_nll = 1.4061`** (`TEST` BLEU **`37.15 / 37.42`**, chrF2++ **`56.94 / 58.02`**) while preserving `"hen"`, `"sagde jo"`, and `"vel → will it?"` simultaneously in top-beam decoding—confirming every prediction from the `60k` sweep.
2. **Active Variational Bracketing of the Sum Rule (`flagship_linear_tempered_120k` on RTX 4090 & `flagship_hybrid_200k` on RTX 5090)**:
   - **`flagship_linear_tempered_120k`** ([configs/flagship_linear_tempered_120k.yaml](../configs/flagship_linear_tempered_120k.yaml)): Isolates $q_{\text{LR}} = 1.00$ (`wsd_linear`, $\int\eta\,dt = 1,050.0$, $q_{\text{LR}} + q_{\text{WD,eff}} \approx 1.65$) against `flagship_tempered_120k` ($q_{\text{LR}} = 1.50$, $\int\eta\,dt = 843.5$, $q_{\text{LR}} + q_{\text{WD,eff}} \approx 2.15$) and `flagship_hybrid_120k` ($q_{\text{LR,eff}} + q_{\text{WD,eff}} > 3.3$) with **100% identical** model, data, AdamW (`1.5e-3`), and coupled-WD (`0.35`) settings.
     - *Falsifiable trajectory prediction*: Expected to run `+0.03` to `+0.06` NLL warmer than `flagship_tempered_120k` from `20k → 108k` before quenching steeply over `108k → 120k` into **`val_nll ∈ [1.397, 1.408]`**—directly distinguishing the Cascaded Hierarchical ODE optimum ($q_{\text{LR}}^* \approx 1.05$, predicting `~1.397–1.404`) from the Pure Independent-Mode Forgetting ODE optimum ($q_{\text{LR}}^* \approx 1.50$, predicting `~1.408–1.413`). Regardless of which side wins by a few thousandths of an NLL, those three points (`1.00`, `1.50`, `hybrid`) lock down the exact vertex $q_{\text{LR}}^*$ for any future `200k+` flagship run (`q_LR ≈ 1.15–1.35`).
   - **`flagship_hybrid_200k`** (`117k / 200k` on RTX 5090): Expected to maintain its steady `~ -0.0075` NLL / `5k` linear-glide slope through `~150k` (`~1.455`) before its remaining concave `1.08·√η` thermal reserve accelerates descent over `160k → 200k` toward **`~1.385–1.395`**.
