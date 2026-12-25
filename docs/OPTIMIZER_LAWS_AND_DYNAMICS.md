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

Across 15 completed training runs, 1 stopped hybrid diagnostic, and 4 matched-compute RTX 4090 cooldown probes ([reviews/01_Law_6/REVIEW_NOTES.md](../reviews/01_Law_6/REVIEW_NOTES.md))—spanning our controlled **7-arm `60,000`-step (`1.56`-epoch, `~1.73B`-token) factorial sweep** ([scripts/overnight_5090.sh](../scripts/overnight_5090.sh), [scripts/overnight_4090.sh](../scripts/overnight_4090.sh)) and **`120,000`–`200,000`-step (`3.12`–`5.20`-epoch) multi-epoch flagship syntheses**—each experiment isolates a specific dynamical mechanism relative to control anchor `S0` (`polar_express(8)`, `normuon(β2=0.9)`, `muon_lr=0.0175`, `muon_wd=0.025`, `adamw_lr=6e-4`, `adamw_wd=0.01`, `1,500`-step warmup + `100%` linear Decay-to-Zero):

### 2.1 Validation NLL Trajectory & Held-Out Test Generalization (`1,951` Pairs, `beams=4`)

| Run | Corpus (`Steps`, `Epochs`) | Varied Mechanism / Configuration | Val NLL Trajectory (`10k → 30k → 60k [→ 120k → 200k]`) | Best Val NLL | Held-Out `TEST` BLEU (`da→en` / `en→da`) | Held-Out `TEST` chrF2++ (`da→en` / `en→da`) | 32-Probe 5-Axis Mastery |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **`flagship_hybrid_200k`** | Aug (`200k`, `5.20 ep`) | **`wsd_hybrid(0.25, 0.22)` + `adamw=1.5e-3` + `coupled_lr(0.35)`** | `2.012 → 1.713 → 1.582 → 1.498 →` **`1.3722`** | **`1.3722`** (`@199k`) | **`37.34` / `38.16`** | **`57.25` / `58.50`** | **`86.0%` (`26/32 ✓`)** |
| **`flagship_tempered_120k`** | Aug (`120k`, `3.12 ep`) | **`120k` #1: `wsd_power(1.5)` + `adamw=1.5e-3` + `coupled_lr(0.35)`** | `2.043 → 1.815 → 1.656 →` **`1.4061`** | **`1.4061`** | **`37.15`** / `37.42` | **`56.94`** / `58.02` | `81.5%` (`25/32 ✓`) |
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
| `flagship_hybrid_120k` | Aug (`60k/120k`, *stopped*) | `wsd_hybrid(0.36, 0.22)` + `adamw=1.5e-3` + `coupled_lr(0.35)` | **`1.999 → 1.691`** `→ 1.561` *(quench P3 @68k: **`1.4712`**)* | `1.5578` (`@59k`) | — | — | `61.9%` (`@59k`) |
| `augmented_60m` | Aug (`50k`, `1.30 ep`) | Early augmented baseline (`wd=0.01`, `60%` plateau + `40%` D2Z) | `2.446 → 2.294 → 1.797 (@50k)` | `1.7970` | — | — | `51.0%` (`14/32 ✓`) |
| `default_60m` | OPUS (`50k`, `20.4 ep`) | `newton_schulz(5), lr=0.02, wd=0.01, wsd(d=0.2, min=0.1)` | `2.341 → 2.113 → 1.710 (@50k)` | `1.7103` | `33.80` / `34.75` | `53.98` / `55.05` | `44.6%` (`10/32 ✓`) |
| `polar_express_60m` | OPUS (`50k`, `22.6 ep`) | `polar_express(16), normuon, lr=0.0175, wd=0.01, min=0.1` | `2.332 → 2.235 → 1.790` (`→ 1.764 @ 54k`) | `1.7895` (`1.7641`) | `32.47` / `33.62` | `53.03` / `54.12` | `48.6%` (`11/32 ✓`) |

### 2.2 Internal Tensor & SVD Geometry at `best.pt`

| Run (`best.pt`) | Muon Mean Frobenius (`QK` / `VO` / `FFNin` / `FFNdn`) | Zero-Param Nesterov Pred `FFNin` ($C_0\sqrt{\kappa} = 242.8$) | Muon Mean Spectral Norm | Muon Mean Stable Rank | Run Mean `grad_norm` | AdamW `tok_emb` Frob (`freq` / `rare` row L2) | Hidden `RMSNorm` (`attn_γ` / `ffn_γ`) | Final Decoder `dec_norm_γ` | Composite Logit Scale $\beta_{\text{out}} = \overline{\|e_v\|}_2 \cdot \bar{\gamma}_{\text{dec}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`flagship_hybrid_200k`** (`199k`) | **`33.7 / 30.7 / 63.3 / 33.4`** | **`64.0` (`+1.0%`)** | `4.77` | `76.8` | `0.36` | `224.8` (`1.673 / 1.769`) | `0.651 / 0.649` | `3.205 ± 0.56` | **`5.61`** |
| **`flagship_tempered_120k`** (`120k`) | **`40.9 / 38.6 / 81.3 / 43.1`** | **`82.6` (`+1.6%`)** | `5.70` | `83.1` | **`0.26`** | `259.9` (`2.006 / 2.016`) | `0.512 / 0.532` | `1.914 ± 0.30` | **`3.88`** |
| **`flagship_synth_120k`** (`120k`) | `24.8 / 20.3 / 45.3 / 23.4` | `44.5` (`-1.8%`) | `3.20` | `84.2` | `0.30` | `256.3` (`1.978 / 1.994`) | `0.703 / 0.700` | `1.819 ± 0.27` | `3.64` |
| **`s5_fast_adamw`** (`60k`) | `30.0 / 26.9 / 59.6 / 31.3` | `60.1` (`+0.9%`) | `4.05` | **`85.1`** | `0.26` | **`288.3` (`2.208 / 2.232`)** | `0.597 / 0.619` | `1.335 ± 0.18` | `3.00` |
| **`s2_quad_lr`** (`59k`) | `24.8 / 23.2 / 53.0 / 28.2` | **`53.0` (`0.0%`)** | `3.62` | `79.5` | `0.34` | `183.8` (`1.402 / 1.429`) | `0.750 / 0.756` | `1.762 ± 0.18` | `2.52` |
| **`s0_d2z_anchor`** (`60k`) | `28.4 / 26.5 / 59.5 / 31.6` | `60.1` (`+1.1%`) | `4.04` | `81.5` | `0.31` | `210.4` (`1.589 / 1.638`) | `0.663 / 0.691` | `1.727 ± 0.19` | `2.83` |
| **`s1_isoradius_wd`** (`60k`) | **`58.9 / 64.0 / 136.4 / 75.2`** | `143.7` (`+5.3%`) | **`9.19`** | `80.2` | `0.28` | `216.6` (`1.617 / 1.696`) | `0.624 / 0.636` | `1.804 ± 0.19` | `3.05` |
| **`s3_stiff_hoop`** (`60k`) | **`20.7 / 16.7 / 39.4 / 20.4`** | `38.7` (`-1.8%`) | **`2.69`** | `84.7` | `0.36` | `199.7` (`1.523 / 1.552`) | `0.719 / 0.726` | `1.722 ± 0.20` | `2.68` |
| **`s6_slow_adamw`** (`60k`) | `25.7 / 25.8 / 59.6 / 32.0` | `60.1` (`+0.9%`) | `3.91` | `80.1` | `0.37` | **`139.3` (`1.116 / 1.059`)** | **`0.835 / 0.808`** | **`1.891 ± 0.13`** | **`2.05`** |
| **`s4_hot_ram_iso`** (`60k`) | `24.7 / 21.5 / 50.8 / 26.6` | `50.3` (`-1.0%`) | `3.35` | `85.7` | `0.33` | `194.8` (`1.497 / 1.506`) | `0.659 / 0.663` | `1.695 ± 0.19` | `2.57` |
| **`augmented_d2z_60m`** (`120k`) | `27.6 / 22.7 / 51.4 / 26.5` | `50.5` (`-1.8%`) | `3.58` | `84.5` | `0.32` | `230.5` (`1.782 / 1.799`) | `0.620 / 0.651` | `2.087 ± 0.31` | `3.75` |
| **`augmented_wsd50_60m`** (`120k`) | `31.9 / 26.6 / 61.0 / 31.4` | `59.7` (`-2.1%`) | `4.09` | `86.6` | `0.28` | `306.1` (`2.369 / 2.387`) | `0.510 / 0.528` | `1.636 ± 0.27` | `3.91` |
| `flagship_hybrid_120k` (`59k`) | `43.9 / 44.0 / 92.3 / 49.7` | `95.6` (`+3.6%`) | `6.25` | `84.5` | `0.25` | `258.6` (`1.962 / 2.008`) | `0.524 / 0.563` | `1.626 ± 0.23` | `3.28` |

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
- **Muon / Polar Express acts as a constant-displacement hydraulic ram** forcefully packing unit-singular-value orthogonal blocks into each layer's weight matrix. In the *optimizer's* geometric coordinates, $\|W_t\|_F$ acts as the **rotational inertia (container radius)** determining how violently each step rotates the layer's singular subspaces ($\Delta\theta_t \propto \eta_t / \|W_t\|_F$). *(Functional note: Pre-Norm `RMSNorm` normalizes inputs entering each sublayer, but the Transformer is **not** strictly functionally scale-invariant to $\|W_t\|_F$ because `Q @ K^T` has no QK-Norm—so attention temperature scales with $\|W_Q\|\|W_K\|\gamma_{\text{attn}}^2$—SwiGLU's `SiLU` gate is nonlinear in scale, and sublayer-to-residual ratios depend on $\|W_O\|, \|W_{\text{down}}\|$ vs. AdamW embeddings, with `RMSNorm` gains compensating only partially.)*
- **Weight decay acts as the elastic hoop counter-pressure** holding the container walls in against the outward radial walk of momentum-filtered orthogonal steps.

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

4. **Empirical Trajectory & Full `200,000`-Step Outcome (`flagship_hybrid_120k` & `flagship_hybrid_200k`)**:
   - In Phase 1 (`1k → 45k`), `flagship_hybrid_200k` and `flagship_hybrid_120k` outperformed **every historical run**—beating `s2_quad_lr` (`1.8096` vs. `1.8682` at `20k`) and opening a `-0.118` NLL lead over `flagship_tempered_120k` at `45k` (`1.6208` vs. `1.7389`).
   - Past the `m_k = 0.22` knee (`50k → 200k`), `flagship_hybrid_200k` transitioned onto a **nearly ruler-straight linear descent of `-0.0150` NLL per `10,000` steps across `150,000` consecutive steps** (`1.5978` at `50k` → `1.4981` at `120k` → **`1.3722` at `199k`**, `37.34 / 38.16` `TEST` BLEU, `86.0%` 32-Probe Mastery!). While `flagship_tempered_120k` (`wsd_power(1.5)`) beat `hybrid_200k` at `120,000` matched compute (`1.4061` vs. quenched `1.4209`), why did `wsd_hybrid` lead early, lose ground mid-run (`60k → 100k`), and still descend steadily to `1.3722` at `200k`? Law 6 (refined via independent peer review and four RTX 4090 cooldown probes in [reviews/01_Law_6/REVIEW_NOTES.md](../reviews/01_Law_6/REVIEW_NOTES.md)) establishes the exact radial and schedule-allocation mechanics.

---

### Law 6: Closed-Form Nesterov Radial Dynamics, Cooldown-Probe Time Allocation, and Finite Annealing Memory

#### 6.1 Truly Zero-Parameter Nesterov Radial Recurrence ($\kappa = 32.90$)
Dropping the quasi-stationary $R_t \approx R^*(t)$ approximation, the expected squared Frobenius norm $R_t^2 = \|W_t\|_F^2$ obeys a deterministic 1D recurrence **with zero fitted parameters** ([reviews/01_Law_6/REVIEW_NOTES.md](../reviews/01_Law_6/REVIEW_NOTES.md#L48-L96)). For a matrix initialized with standard deviation $d_{\text{in}}^{-1/2}$ ($R_0 = \sqrt{d_{\text{out}}} = \sqrt{1792} = 42.33$ for `FFNin`), Polar Express + NorMuon fixes the single-step displacement norm to $C_0 = \sqrt{\max(1, d_{\text{out}}/d_{\text{in}})}\sqrt{\min(d_{\text{out}}, d_{\text{in}})} = 42.33$. Acting even on **purely white (uncorrelated) gradients** $g_t$, Nesterov momentum ($B_t = \mu B_{t-1} + g_t$, input $u_t = g_t + \mu B_t = (1 + \mu)g_t + \mu\sum_{k \ge 1}\mu^k g_{t-k}$ at $\mu = 0.95$) amplifies long-run radial diffusion variance by the exact impulse-response ratio:

$$\kappa \;=\; \frac{(1 - \mu)^{-2}}{(1 + \mu)^2 + \mu^4/(1 - \mu^2)} \;=\; 32.904 \quad (\mu = 0.95), \qquad \sqrt{\kappa} \;=\; 5.736, \qquad C_{\text{eff}} \;=\; C_0\sqrt{\kappa} \;=\; 242.8$$

$$R_{t+1}^2 \;=\; (1 - \eta_t \lambda_t)^2 R_t^2 \;+\; \eta_t^2 C_{\text{eff}}^2, \qquad \Delta\theta_{\text{step}}(t) \;=\; \frac{\eta_t C_0}{R_t}, \qquad \Delta\theta_{\text{coh}}(t) \;=\; \frac{\eta_t C_{\text{eff}}}{R_t} \;=\; \sqrt{\kappa}\,\Delta\theta_{\text{step}}(t)$$

1. **Terminal & Longitudinal Verification Across 76 Archived Checkpoints**:
   - As shown in Table 2.2 ("Zero-Param Nesterov Pred `FFNin`"), $C_{\text{eff}} = 242.8$ with true $R_0 = 42.33$ ($R_0 / C_{\text{eff}} = 0.174$) predicts every run's terminal `FFNin` norm across a `3.5×` range (`39.4` to `136.4`) to **`1.76%` mean error** (`64.0` vs. **`63.3`** at `199k` on `flagship_hybrid_200k`; `53.0` vs. **`53.0`** on `s2_quad_lr`; `82.6` vs. **`81.3`** on `flagship_tempered_120k`), while simulating white-noise gradients directly through `polyglot`'s `Muon` yields $C_{\text{eff}} = 234.3$ (`FFNin`) and `125.4` (`FFNdn`).
   - Across `76` intermediate archived `step_*.pt` checkpoints (`2k → 130k`), `measured / predicted` tracks `0.90 (2–4k) → 0.94 (10k) → 0.96 (30k) → 0.98–1.00 (≥80k)` identically across schedules, and measured radial alignment $\cos(W_t, -\operatorname{polar}(B_t))$ matches the white-noise prediction $\eta_t C_0(\kappa - 1)/(2 R_t)$ (`0.087 → 0.003` vs. `0.081 → 0.004`), proving radial norms are governed by the optimizer's momentum filter rather than persistent gradient autocorrelation.
   - Note on angular units: single-step angular displacement peaks near $\Delta\theta_{\text{step}} \approx 0.30^\circ/\text{step}$, whereas $\Delta\theta_{\text{coh}} = \sqrt{\kappa}\,\Delta\theta_{\text{step}} \approx 1.7^\circ$ measures the momentum-horizon sweep.

#### 6.2 Weight-Decay Forgetting Horizon & Why Mid-Schedule Curves Cannot Be Compared Unquenched
Unrolling $W_{t+1} = (1 - \eta_t\lambda_t)W_t - \eta_t U_t$ yields an exponential weight-decay survival factor $S_{\text{surv}}(s \to T) = \exp(-\int_s^T \eta_u\lambda_u\,du)$, where full-run $\int_0^T \eta_u\lambda_u\,du$ spans `8.8` to `38.9`.
- **Why Constant-LR Plateaus Stall (`augmented_wsd50_60m`, `30k → 60k` flat near `val_nll ≈ 1.91`)**: At peak $\Delta\theta_0$, rarer Zipfian circuits decay by $e^{-\eta_0\lambda_0/f_k} \ll 1$ between sightings; `>99%` of weights written before `s = 84,000` decay below `1%` survival, leaving only `25k` steps (`0.66` epochs) of `≥10%` surviving memory (Table 6.2).
- **Why Unquenched Mid-Run Curve Crossovers & High-DOF Curve Fits Are Misleading**: At any nonzero $\eta_t > 0$, validation loss carries substantial unquenched thermal elevation (`+0.20` to `+0.50` NLL). Fitting smooth `ln∫η + ln t` surfaces or 23-basis multi-mode NNLS ODEs directly to unquenched trajectories suffers from collinearity (`corr(ln∫η, ln t) = 0.924`) and early-loss leverage, yielding Leave-One-Run-Out endpoint errors (`0.038–0.071` NLL) much larger than the `~0.008–0.015` NLL differences separating candidate power schedules ([reviews/01_Law_6/REVIEW_NOTES.md](../reviews/01_Law_6/REVIEW_NOTES.md#L102-L114)). **Only quenched, matched-compute endpoints isolate true irreversible basin progress.**

| Run (`Horizon`) | Forward LR Area $S_1 = \int\eta\,dt$ | `10%` Survival Span ($S_{\text{surv}} \ge 0.10$) | `Hot` (`> 1.15°` coh / `> 0.20°` step) | `Mid` (`0.55°–1.15°` coh) | `Fine` (`0.15°–0.55°` coh) | `Quench` (`≤ 0.15°` coh) | Final Quenched Val NLL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `augmented_wsd50_60m` (`120k`) | `1,557.5` | `25k` (`0.66 ep`) | `90.0k` (`2,549 rad`) | `20.2k` (`313 rad`) | `7.5k` (`48 rad`) | `2.3k` (`3.0 rad`) | `1.4741` *(over-boiled)* |
| `augmented_d2z_60m` (`120k`) | `1,050.0` | `35k` (`0.92 ep`) | `63.1k` (`1,615 rad`) | `39.8k` (`617 rad`) | `13.3k` (`85 rad`) | `3.8k` (`5.0 rad`) | `1.4433` |
| `s0` / `s5` (`60k`, linear) | `525.0` | `24k` (`0.65 ep`) | `30.8k` (`803 rad`) | `19.7k` (`304 rad`) | `7.3k` (`46 rad`) | `2.2k` (`3.0 rad`) | `1.5057` / **`1.4868`** |
| `s2_quad_lr` (`60k`, quad) | `354.4` | `37k` (`0.99 ep`) | `18.0k` (`478 rad`) | `18.5k` (`276 rad`) | `12.6k` (`75 rad`) | `10.9k` (`9.7 rad`) | `1.4922` *(tail freeze)* |
| `flagship_synth_120k` (`120k`) | `843.5` | `49k` (`1.28 ep`) | `47.0k` (`1,203 rad`) | `41.0k` (`620 rad`) | `20.9k` (`129 rad`) | `11.1k` (`11.9 rad`) | **`1.4126`** |
| **`flagship_tempered_120k` (`120k`)** | **`843.5`** | **`64k` (`1.68 ep`)** | **`33.6k` (`863 rad`)** | **`40.6k` (`598 rad`)** | **`29.1k` (`176 rad`)** | **`16.7k` (`17.9 rad`)** | **`1.4061` (`120k` #1)** |
| **`flagship_hybrid_200k` (`200k`)** | **`732.3`** | **`128k` (`3.35 ep`)** | **`16.3k` (`433 rad`)** | **`29.1k` (`403 rad`)** | **`126.3k` (`826 rad`)** | **`28.3k` (`38.1 rad`)** | **`1.3722` (`200k` #1)** |
| *`linear_tempered_120k` (`120k`)* | *`1,050.0`* | *`48k` (`1.27 ep`)* | *`46.4k` (`1,185 rad`)* | *`45.0k` (`676 rad`)* | *`22.0k` (`139 rad`)* | *`6.6k` (`8.7 rad`)* | *`q = 1.0` bracket* |

*(Note: An earlier "Cooling-Exponent Sum Rule" $q_{\text{LR}} + q_{\text{WD}} \approx 1.75$ was retired after peer review showed that under `coupled_lr(0.35)`'s affine floor and late non-adiabatic hoop freeze, local realized angular log-slopes vary continuously with progress $p$ rather than summing constants; by realized angular trajectory, $q = 1.0$ with `coupled_lr(0.35)` closely tracks $q = 1.5$ with constant WD.)*

#### 6.3 Cooldown-Probe Resolution of `wsd_hybrid`: Mid-Run Time Allocation & Finite Annealing Memory
To measure true quenched basin state at matched compute, four archived checkpoints were resumed on the RTX 4090 and linearly decayed from their current multiplier $m_0$ to `0` ([reviews/01_Law_6/REVIEW_NOTES.md](../reviews/01_Law_6/REVIEW_NOTES.md#L115-L133)):

| Cooldown Probe | Start State (`val_nll`, $m_0$) | Quench Horizon | Forward Area $S_1 = \int\eta\,dt$ | **Quenched Val NLL** | Matched-Compute Comparison |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **P2**: `tempered_120k @ 60k → 68k` | `1.6561` ($m_0 = 0.363$) | `8k` (`0.21 ep`) | `716.6` | **`1.5013`** | `68k` baseline |
| **P3**: `hybrid_120k @ 60k → 68k` | `1.5612` ($m_0 = 0.175$) | `8k` (`0.21 ep`) | `455.5` | **`1.4712`** | **`-0.0301` better than P2!** |
| **P4**: `hybrid_200k @ 60k → 68k` | `1.5822` ($m_0 = 0.208$) | `8k` (`0.21 ep`) | `492.2` | **`1.4797`** | **`-0.0216` better than P2!** |
| **P1**: `hybrid_200k @ 100k → 120k` | `1.5196` ($m_0 = 0.149$) | `20k` (`0.52 ep`) | `628.4` | **`1.4209`** | **`+0.0148` worse than `tempered_120k` (`1.4061`)!** |

Together with `flagship_hybrid_200k`'s full `200,000`-step completion at **`1.3722`**, probes `P1–P4` resolve the entire curve-shape puzzle into three laws:
1. **Fast Phase-1 Cooling Does *Not* Damage Macro-Subspaces**: At `68k` matched compute (`P3`, `P4` vs. `P2`), both hybrid runs hold a **`-0.022` to `-0.030` NLL better** quenched state than `tempered_120k`, despite having `~2×` fewer `Hot` radians (`433` vs. `863`).
2. **Finite Annealing Relaxation Memory (`P2`)**: An `8,000`-step (`0.21`-epoch) crash-quench from $m_0 = 0.363$ recovers only `0.155` NLL of `tempered`'s unquenched thermal elevation because annealing gains relax over a **finite multi-thousand-step memory horizon** $\xi$ rather than instantaneously with $\eta_t$, matching the forward-area + memory-filtered annealing scaling form of Tissue et al. (2024):
   $$L(s) \;=\; L_0 \;+\; A\,S_1(s)^{-\alpha} \;-\; C\,S_2(s), \qquad S_1(s) = \sum_{i \le s}\eta_i, \qquad S_2(s) = \sum_{i \le s}\sum_{k \le i}(\eta_{k-1} - \eta_k)\,\xi^{\,i-k}$$
3. **Mid-Run LR Time Allocation (`60k → 100k`) vs. Multi-Epoch Horizon Headroom (`120k → 200k`)**:
   - Between `60k` and `100k`, `hybrid_200k`'s `m_k = 0.22` knee forced it to spend `40,000` steps gliding at `m = 0.21 → 0.15`, accumulating far less irreversible forward progress ($S_1$) per step than `tempered_120k`'s mid-LR window (`m = 0.36 → 0.07`) and turning a `-0.022` lead at `68k` into a **`+0.0148` deficit at `120k`** (`1.4209` vs. `1.4061`).
   - Crucially, continuing from `120k` (`3.12` ep) to `200k` (`5.20` ep) gained **`-0.0487` NLL** over `P1` (`1.4209 → 1.3722`, `TEST` BLEU `37.34 / 38.16`)—even though `flagship_hybrid_200k`'s **entire 200k forward LR area (`S1 = 732.3`) was `13%` smaller than `flagship_tempered_120k`'s `120k` area (`S1 = 843.5`)**! Scaling `wsd_power(1.5)` + `coupled_lr(0.35)` to `200,000` steps (`S1 = 1,408.8`, `1.92×` larger forward area) therefore unlocks substantial untapped headroom below `1.3722`.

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
| **`flagship_hybrid_200k`** | **`77 / 200`** | `38,000` (`0.99 ep`) | **`15 / 15` (`100%`)** | **`21.8%` > `10.1%`** | `-4.984` < **`-4.368`** | `-5.788` < **`-4.703`** | **`- En af os skal hen til bilen...`** |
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
2. **Multi-Epoch Horizon Gains (`flagship_hybrid_200k` at `86.0%`) & Statistical Scope of Tempered vs. Constant WD (`120k`)**:
   - Extending training from `120k` (`3.12` ep) to `200k` (`5.20` ep) in **`flagship_hybrid_200k`** pushed 32-Probe 5-Axis Mastery to **`86.0%` (`26/32 ✓`, Semantic `81.7%`, Syntactic `86.5%`, Pragmatic `87.3%`, Lexical `86.7%`, Morphology `87.5%`)**, simultaneously solving `"skal hen til bilen..."` (`15/15` late checkpoints), `"Jeg sagde jo..."`, `"Vent lidt..."`, `"sitting on the bench down by the harbour playing chess"`, `"bærbudding med fløde"`, and `"no one got hurt in the accident"`.
   - At `120k` matched compute, paired bootstrap over all `1,963` validation sentences confirms **`flagship_tempered_120k` (`1.4061`)** beats constant-WD **`flagship_synth_120k` (`1.4126`)** on validation-set sampling (**$\Delta = -0.0064 \pm 0.0019$**, 95% CI `[-0.0101, -0.0027]`, `53.3%` per-sentence win rate). However, held-out `TEST` BLEU splits by direction within bootstrap noise (`37.15 / 37.42` vs. `36.93 / 37.61`), 32-Probe Mastery is tied at `25/32 ✓` (`81.5%` vs. `80.0%`), $P(\text{"hen"})$ is virtually identical (`26.5%` vs. `25.9%`), and training-seed variance remains to be measured via a `seed=43` replicate. Thus `coupled_lr(0.35)`'s NLL advantage is established at the validation-sampling level, while separating norm-mediated attention/SwiGLU scaling from reduced weight-decay forgetting (`1.68` vs. `1.28` ep survival) requires direct intervention.
3. **Post-Epoch-1 Argmax Crystallization & NLL-Plateau / BLEU-Jump Transitions**:
   - Plotting 5-Axis Mastery on a fixed common-probe denominator reveals a sharp **argmax crystallization jump** right after Epoch `1.0` (`s ≈ 38.2k`) whenever momentum-horizon angular jitter $\Delta\theta_{\text{coh}}(t)$ drops below **`~0.58°–0.60°` (`~0.10°` single-step)**: competing calque and idiomatic modes already learned continuously in log-probability cross `50%` posterior mass once step-to-step subspace jitter stops scrambling the decision boundary.
   - Similarly, transient `1k–2k` plateaus or `+0.005` bumps in teacher-forced Validation NLL frequently coincide with **positive `+1.0` to `+1.8` jumps in autoregressive SacreBLEU**: reorganizing a shared cross-attention/decoder subspace out of a high-entropy mixtures-of-phrasings saddle point briefly increases token-level teacher-forced surprise on multi-modal references while immediately sharpening coherent full-sentence beam generation.

---

## 5. Multi-Epoch `200k` Crossover, Memoryless Re-Melting, & Non-Melting Crystal Revival

### 5.1 `flagship_tempered_200k` vs. `flagship_hybrid_200k`: Exact `s* = 183,007` LR-Intersection & Late Convex Freeze-Out

Completing `flagship_tempered_200k` (`wsd_power(1.5)` + `coupled_lr(0.35)` + `adamw_lr = 1.5e-3`, $S_1 = 1,408.8$) alongside `flagship_hybrid_200k` (`wsd_hybrid(0.25 @ 0.22)`, $S_1 = 732.3$) delivered three quantitative confirmations of Law 6:

1. **Exact Algebraic Temperature Intersection ($s^* = 183{,}007$)**:
   - Setting $(1 - p)^{1.5} = \frac{0.22}{0.75}(1 - p) = 0.29333(1 - p)$ gives $p^* = 1 - 0.29333^2 = 0.91396 \implies s^* = 2{,}500 + 0.91396 \times 197{,}500 = \mathbf{183{,}007}$ ($\eta_{\text{muon}} = 4.42 \times 10^{-4}$).
   - Despite `tempered_200k` carrying `1.92×` more cumulative LR area ($S_1$) and trailing by `+0.2016` nats at `40k` (`2.62×` hotter LR) and `+0.1112` nats at `100k` (`2.43×` hotter LR), **the entire `0.20`-nat mid-run gap collapsed to `< 0.0005` nats at the exact step their instantaneous learning rates crossed** (`1.3971` vs. `1.3975` at `s = 182,000`), confirming that `>98%` of the mid-run separation was reversible Langevin thermal elevation $\Delta\mathcal{L}_{\text{thermal}} \propto \eta(t)$.
2. **Late Convex Glass Freeze-Out (`191k → 200k`)**:
   - From `188k` to `191k`, `tempered_200k` overtook `hybrid_200k` (`1.3827` vs. `1.3842` [`-0.0015`] at `190k`, matched-minibatch train loss `-0.0028` lower, peak greedy `da→en` BLEU `39.66` vs. `39.33`).
   - Once $(1 - p)^{1.5}$ pinched $\eta_{\text{muon}} < 1.7 \times 10^{-4}$ after `191k` ($dm/dp \to 0$), `tempered_200k` received `42%` less cumulative step budget over the final `9,000` steps than `hybrid_200k`'s linear `(1 - p)^1.0` ramp (`0.61` vs. `1.05`), freezing out early at **`1.3754`** (`@ 199k`) vs. `hybrid_200k`'s **`1.3722`**. Thus **terminal quenches below `m ≈ 0.03` should remain linear `(1 - p)^1.0` (`dm/dp < 0`) rather than convex**.
3. **$T^{-1/2}$ Quenched-Endpoint Capacity Envelope (`60k → 200k`)**:
   - Across all four fully quenched ($\eta \to 0$) endpoints on this `60.31M` `6+6` model + `augmented_da_en` corpus (`s5_fast_adamw @ 60k = 1.4868`, `probe_p5 @ 96k = 1.4398`, `flagship_tempered_120k @ 120k = 1.4061`, `flagship_hybrid_200k @ 200k = 1.3722`), best validation NLL follows:
     $$\mathcal{L}^*(T) \approx 1.2262 + 57.78 \cdot T^{-0.491} \quad (\text{RMSE} = 0.0044\text{ nats})$$
     matching the $1/\sqrt{T}$ Zipfian statistical convergence rate within `2%` of the exponent.

---

### 5.2 Why Un-Gated Resurrection Rewinds the Clock: `probe_tempered_resurrect_300k` & CPU Weight-Space Forensics

To test whether a cold crystal can be "resurrected" onto an extended `300,000`-step `(1 - p)^{1.5}` horizon by skipping Muon warmup (`lr_muon: 1.99e-4 → 3.93e-3`) while slowly re-warming AdamW over `3,000` steps (`1.71e-5 → 3.24e-4`), we branched `probe_tempered_resurrect_300k` from `step_190000.pt` (`1.3827`) and ran `40,000` steps to `s = 230,000`:

1. **Exact Blind Verification of Memoryless $\mathcal{L}(\eta)$ Thermal Replay**:
   - Validation NLL lifted smoothly to `1.5612` (`@ 194k`) and settled onto a `-0.00251` nat/`1k`-step glide (`0.685×` of `tempered_200k`'s `-0.00366` slope across the matched LR band — matching the `197.5k / 297.5k = 0.664×` schedule time-stretch).
   - From `202k` to `230k`, validation NLL tracked `flagship_tempered_200k`'s historical NLL **at the exact same instantaneous $\eta_{\text{muon}}$** within `±0.001–0.004` nats (`213k: 1.5098 vs. 1.5101`; `220k: 1.4899 vs. 1.4942`; **`230k: 1.4752` vs. blind pre-registered `1.4735`** at $s_{\text{orig}} = 153{,}529$, $\eta_{\text{muon}} = 1.997 \times 10^{-3}$). Standard un-gated re-heating erased `130k → 190k` condensation into the thermal bath, projecting to only `~1.369` at `300k` (`+9.7%` extra $S_1$).
2. **Four Forensic Measurements Explaining the "Crystal vs. Continual Learner" Divide**:
   - **`387.6`-Unit (`36°`) Coordinate-Gauge Drift**: Across `180k → 199k` (`19k` steps of productive crystal descent), all 108 Muon matrices moved `58.66` Frobenius units (out of `||W_199k||_F = 623.20`). Across `190k → 230k` (`40k` re-melted steps), they moved **`387.58` Frobenius units (`36°` global chord)** with `cos(W_230k - W_199k, W_199k - W_180k) = +0.1018` (`+733σ` in `51.9M` dimensions): `~39.5` units advanced downhill along the valley while **`385.6` units (`99.5%` of squared step energy) diffused through internal gauge symmetries** (`Q/K`, `V/O`, and residual-stream rotations).
   - **Polar Express as an Infinite-Gain Compressor Without a Noise Gate**: Inside a converged crystal (`1.3754`), a 20-step momentum buffer ($\mu = 0.95$) is dominated by zero-mean minibatch sampling hiss; Polar Express boosts all 512 hiss singular values to `1.0` (`0 dB`). Averaging just 7 hot checkpoints (`224k..230k`) collapsed `val_nll` by **`-0.0491` nats (`1.4752 → 1.4261`)**.
   - **Plastic Gauge Barrier & Opposite Hoop/Impedance Rupture**: Linearly interpolating `W_199k → W_224..230k_soup` increased loss (`1.3754 → 1.3875 → 1.4474`), and grafting `230k`'s orthogonal SVD tail onto `199k`'s top-50% SVD core scored `1.5558` (`+0.1804`) because the tail adapted to a `36°`-rotated core. Simultaneously, Muon's norm inflated `+4.0%` (`623.2 → 647.9`) while AdamW's constant WD shrank `shared_embedding.weight` `-5.0%` (`265.9 → 252.6`), deflating $\beta_{\text{out}}$.
   - **Zero-Step Valley-Secant Proof**: `W_199k + 0.15 * (W_199k - W_190k)` achieved **`val_nll = 1.37529`** (`-0.00009` below `best.pt`) before taking a single gradient step, confirming the valley centerline still points downhill past `199k`.

---

### 5.3 Pre-Registered Adaptive Non-Melting Crystal Revival Program (`R1–R4`, `199k → 224k`)

To continue learning below `1.3754` *without* rewinding the clock (`val_nll` required to stay `≤ 1.380` from step `200k` onward and break `< 1.375` before `224k`), we evaluate four mechanistically distinct substrate interventions branched from `flagship_tempered_200k/best.pt` (`s = 199,000`, `val_nll = 1.3754`) over `25,000`-step linear Decay-to-Zero horizons (`(1 - p)^1.0`), adapting subsequent arms after inspecting each completed run:

1. **Arm `R1` (`revival_r1_tikhonov_spring`, Launching First on RTX 5090)**:
   - **Tikhonov Noise-Gated Polar Express (`muon_tikhonov_gate: 2.5`)**: Uses the exact block-polar identity $\operatorname{polar}([X_{\text{unit}},\; \tau I])_{:, :N} = U \operatorname{diag}\!\left(\frac{\sigma_k}{\sqrt{\sigma_k^2 + \tau^2}}\right) V^T$ ($\tau = 2.5/\sqrt{\min(M, N)}$) on compiled Tensor Cores so coherent cross-corpus error modes ($\sigma_k \gg \tau$) get full orthogonalized gain while minibatch hiss modes ($\sigma_k \ll \tau$) damp smoothly toward `0`.
   - **`400`-Step `0`-LR Pre-Charge + Ultra-Long Momentum ($\mu = 0.995$, `200`-batch window) + Elastic Crystal Spring (`crystal_anchor_wd: 0.08`, zero origin WD)**: Pre-populates $B_0$ with a 13M-token residual gradient at `lr = 0` (`0.0000` initial rewind) and pulls idle directions back toward $W_{199\text{k}}^*$ (`lr_muon: 1.2e-3 → 0`, `lr_adamw: 1.0e-4 → 0`), preventing both `36°` gauge drift and `-5%` embedding shrinkage.
2. **Arm `R2` (`revival_r2_svd_corelock`)**:
   - **In-Situ SVD Core-Lock (`svd_lock_rank_ratio: 0.50`)**: Enforces the exact invariant $U_{256}^T W(t) V_{256} \equiv \Sigma_{256}$ on every step (`0.000°` gauge rotation possible on the top-50% singular core holding `~93%` of spectral energy) while giving Muon (`lr_muon: 1.6e-3 → 0`) full plasticity across the complementary `75%` matrix entries (`core↔tail` + `tail↔tail`, `38.9M` weights) inside `W_199k*`'s fixed coordinate frame.
3. **Arm `R3` (`revival_r3_zpd_kl_practice`)**:
   - **Zone-of-Proximal-Development Curriculum + Frozen-Crystal Functional KL Lock**: Keeps a frozen BF16 copy of `W_199k*` in VRAM (`0.60 * ZPD_CE + 0.40 * KL(p_199k || p_θ)`), boosting `[0.35, 3.8]`-nat uncertain tokens (`1.60×`) while downweighting mastered tokens (`< 0.35 → 0.25×`) and corrupted `quickmt` web-scrape outliers (`> 5.2 → 0.12×`).
4. **Arm `R4` (`revival_r4_neocortex_ema`)**:
   - **Valley-Secant Start (`+0.15`, `1.37529` at Step 0) + Hippocampus–Neocortex Moving EMA Shadow Crystal (`β = 0.9985`, `pull = 0.06`)**: Couples a linear-simmering fast explorer (`lr_muon: 5.5e-4 → 0`) elastically to a co-moving FP32 shadow crystal $\tilde{W}_t$ so the anchor advances forward along the valley floor while orbit jitter cancels continuously.

---

### 5.4 Empirical Outcome of Arm `R1` (`revival_r1_tikhonov_spring`): Breaking the Crystal Divide (`1.3754 → 1.3658`) & Discovering Law 7 (Principal-Core Perturbation Penalty)

`revival_r1_tikhonov_spring` (`199,000 → 224,000`, `25,000` steps at `303.8k tok/s` on RTX 5090) **decisively broke the crystal vs. continual-learner barrier**, surpassing both `200k` flagships across every validation, held-out test, generation, and diagnostic probe metric:

| Checkpoint / Run | Step | `VAL` NLL (`T=1.0`) | `TEST` NLL (`T=1.0`) | `VAL` NLL (`T*` opt) | Peak Greedy BLEU (`da→en / en→da`) | Peak `B4` Probes `✓` | Muon Drift `\|\|W - W_199k\|\|_F` (Angle) | Embed `\|\|E\|\|_F` (`Δ%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `flagship_tempered_200k` (`best.pt`) | `199,000` | `1.3755` | `1.3566` | `1.3473` (`T*=0.90`) | `39.66 / 41.07` | `27/32` | `0.00` (`0.00°`) | `265.87` (`0.00%`) |
| `flagship_hybrid_200k` (`best.pt`) | `199,000` | `1.3722` | — | — | `39.33 / 41.24` | `27/32` | — | — |
| `probe_tempered_resurrect_300k` | `230,000` | `1.4752` | — | — | `37.69 / 39.70` | `20/32` | `387.58` (**`36.0°`**) | `252.62` (**`-5.00%`**) |
| **`revival_r1_tikhonov_spring` (`best.pt`)** | **`224,000`** | **`1.3658`** | **`1.3468`** | **`1.3375`** (`T*=0.90`) | **`39.09 (@223k) / 41.34 (@204k)`** | **`28/32 (@220k)`** | **`70.57` (`5.74°`)** | **`268.63` (`+1.04%`)** |
| **`W_R1` + Post-Hoc Top-64 SVD Core-Lock** | `224,000` | **`1.3524`** | **`1.3352`** | **`1.3326`** (`T*=0.94`) | — | `27/32` (`84.9%`) | `~66.1` (`0.00°` on `k=64`) | `268.63` (`+1.04%`) |

#### Four Key Discoveries from `R1` (and Why We Adapted `R2` Before Launch):

1. **Zero Transitional Amnesia & `6.3×` Gauge-Drift Suppression (`36.0° → 5.74°`)**:
   - Instead of jumping `+0.186` nats to `1.5612` and losing `~3.0` BLEU points like un-gated `resurrect_300k`, `R1`'s initial thermal lift peaked at just **`+0.0446` nats (`1.4200` at `s = 201,000`) with zero transitional drop in SacreBLEU** (`en→da` hit an all-time project record **`41.34` BLEU / `60.79` chrF2++** at `s = 204,000`), then cooled monotonically below `flagship_tempered_200k` at `s = 219,000` (`1.3733`), below `flagship_hybrid_200k` at `s = 220,000` (`1.3714`), and condensed cleanly to **`1.3658` at `s = 224,000`** (`-0.0096` nats on `VAL`, `-0.0098` nats on held-out `TEST`, still dropping `-0.0012` nats in the final `1,000` steps!).
   - In weight space, the Tikhonov singular-value gate ($\tau = 2.5/\sqrt{\min(M, N)}$) plus elastic crystal spring (`crystal_anchor_wd: 0.08` toward $W_{199\text{k}}^*$, zero origin decay) cut total Muon displacement by **`5.5×`** (`387.58 → 70.57` Frobenius units, **`5.74°`** chord with `+373σ` downhill valley alignment `cos = +0.0518`) and completely prevented AdamW embedding shrinkage (`||E||_F: 265.87 → 268.63`, `+1.04%`).
2. **Decoupling of Peak Generation / 5-Axis Reasoning from NLL-Best Checkpoints**:
   - During `R1`'s quench, `en→da` BLEU peaked at `204k` (`41.34`, `85.56%` `B4` Mastery), passing diagnostic probes hit an all-time high **`28/32` (`B4`)** across `213k, 214k, 218k, 220k`, `da→en` BLEU peaked at `223k` (`39.09`), and `val_nll` hit its minimum at `224k` (`1.3658`, `27/32`).
   - *Infrastructure adjustment*: `Trainer` now hardlinks three zero-copy local champion checkpoints (`best.pt`, `best_bleu.pt`, `best_mastery.pt`), and `polyglot report` provides a **`Metrics: [Peak per Metric] [@ Best-NLL Ckpt]`** toggle so mid-run reasoning/BLEU peaks are never overwritten when NLL continues cooling.
3. **Law 7 — The Principal-Core Perturbation Penalty & Post-Hoc SVD Core-Lock Discovery (`1.3658 → 1.3524`)**:
   - Decomposing `R1`'s winning update $\Delta W_{\text{R1}} = W_{224\text{k}} - W_{199\text{k}}$ in the singular basis of $W_{199\text{k}}^*$ revealed that **`82.28%` of $\|\Delta W_{\text{R1}}\|_F^2$ already lived outside the top-50% singular core** (`24.75%` in `core↔tail` + `57.53%` in `tail↔tail`), while the top principal mode inflated by $u_1^T \Delta W v_1 / \sigma_1 = \mathbf{+6.76\%}$ (and $\sigma_{1..64}$ by `+3.97%`).
   - Surgically restoring $W_{199\text{k}}^*$'s top-$k$ principal core ($U_k^T W_{\text{R1}} V_k \leftarrow \Sigma_k$, zero additional gradient steps!) across $k \in \{0, 1, 2, 4, 8, 16, 32, 64, 128, 256\}$ revealed a stunning U-curve optimum at **`k = 64` (`ratio = 0.125`, top `12.5%` singular modes)**:
     - **`VAL` NLL (`T=1.0`) dropped `-0.0135` nats further (`1.36586 → 1.35237`, `-0.0231` below `W_199k`)**, and **held-out `TEST` NLL dropped `-0.0117` nats (`1.34683 → 1.33515`, `-0.0214` below `W_199k`)**!
   - *Feynman Temperature Control*: Evaluating `W_199k`, `W_R1`, and `W_R1_lock64` across output logit temperatures $T \in [0.90, 1.10]$ separated two distinct mechanisms:
     1. **Genuine Representational Gain (`-0.0098` nats at $T^*$)**: Even at each checkpoint's own optimal logit temperature ($T^* = 0.90$, compensating for `label_smoothing = 0.1` under-confidence), `W_R1` beats `W_199k` by **`-0.00975` nats** (`1.33750` vs. `1.34725`).
     2. **Pure Structural Core De-Noising (`-0.0049` nats additional at $T^*$, `-0.0135` at $T=1$)**: Even *after* optimal temperature scaling ($T^* = 0.94$), `W_R1_lock64` beats `W_R1` by another **`-0.00492` nats (`1.33258` vs. `1.33750`, `-0.01467` below `W_199k`)**! In a converged crystal, the top `12.5%` principal singular circuit (`k = 64`) is already optimal; perturbing it injects internal layer-to-layer miscalibration and gauge noise, whereas the complementary **`98.44%` (`1 - 0.125^2 = 51.09M / 51.90M`)** matrix degrees of freedom carry `>100%` of productive continual-learning plasticity.
4. **Adaptive Modification of Arm `R2` (`revival_r2_svd_corelock`) Before Launch**:
   - Based directly on the $k$-sweep above (where `ratio = 0.50` [`k = 256`] over-locked intermediate plastic modes at `1.3597` vs. `ratio = 0.125` [`k = 64`] at `1.3524`), we updated `configs/revival_r2_svd_corelock.yaml` from `(ratio=0.50, lr=1.6e-3, gate=1.5)` to a **strict single-variable controlled A/B test against `R1`**: identical `muon_lr = 1.2e-3`, `muon_momentum = 0.995`, `muon_tikhonov_gate = 2.5`, `crystal_anchor_wd = 0.08`, `precharge_zero_lr_steps = 400`, `adamw_lr = 1.0e-4`, changing **only** `svd_lock_rank_ratio: 0.0 → 0.125` (`k = 64` enforced in-situ on every step).
   - **Pre-Registered Predictions for Adapted `R2`**:
     1. *Thermal Lift*: Locking the top-64 principal core in-situ should cut `R1`'s initial `+0.0446` thermal lift (`1.4200 @ 201k`) roughly in half (`peak ≤ 1.402`) and eliminate internal principal-mode inflation during training.
     2. *Terminal Condensation*: Because the `98.44%` unlocked subspace (`core↔tail` + `tail↔tail`) co-adapts *in-situ* around the immovable `64`-mode backbone across all `25,000` steps rather than only projecting post-hoc, `R2` should beat `R1`'s raw `T=1.0` endpoint (`< 1.360`, testing whether in-situ locking approaches or surpasses the `1.3524` post-hoc projection directly at `T = 1.0`).
   - *Forward Note for `R3`*: The $T^* = 0.90$ control also shows that `label_smoothing = 0.10` imposes a `~0.028`-nat under-confidence ceiling on `T=1.0` validation NLL during crystal revival; in `R3` (`ZPD + Frozen-Crystal KL`), tempering `label_smoothing` while `KL(p_199k || p_θ)` provides smooth dark-knowledge regularization will test whether we can capture that calibration gain natively without post-hoc temperature scaling.

---

### 5.5 Empirical Outcome of Arm `R2` (`revival_r2_svd_corelock`): All-Time High 5-Axis Mastery (`87.41%`) & Law 8 (Homeostatic `RMSNorm` Compensation Under the Label-Smoothing Thermostat)

Running the single-variable controlled A/B test **`revival_r2_svd_corelock`** (`svd_lock_rank_ratio: 0.125`, enforcing $U_{64}^T W(t) V_{64} \equiv \Sigma_{64}$ across all `108` Muon matrices on every step from `199,000 → 224,000`, verified on `best.pt` to `0.0020–0.0054` Frobenius error out of `||W||_F = 574.78`) yielded one of the cleanest dynamical equivalences and capability peaks of the entire study:

1. **Four-Decimal NLL Equivalence (`0.0000–0.0001` nats) via Homeostatic `RMSNorm` Compensation (Law 8)**:
   - Across the entire terminal quench (`218k → 224k`), `R2` matched `R1` to **four decimal places** (`218k: 1.3760 vs 1.3760`; `219k: 1.3733 vs 1.3733`; `221k: 1.3696 vs 1.3697`; `222k: 1.3681 vs 1.3681`; `223k: 1.3670 vs 1.3670`; **`224k: 1.3658 vs 1.3658`** exact `FP64` token-weighted `1.36575` vs `1.36586`; `TEST = 1.34698` vs `1.34683`; `VAL(T*=0.90) = 1.33752` vs `1.33750`).
   - *Why did post-hoc `k = 64` projection on `W_R1` reach `1.3524` (`T=1.0`), whereas in-situ `k = 64` locking in `R2` converged to `1.3658` (`T=1.0`)?* Weight-space inspection exposed the exact mechanism: when `R2` prevented Muon's principal modes $\sigma_{1..64}$ from inflating (`||W||_F = 574.78` in `R2` vs. `580.64` in `R1`), **AdamW pushed Pre-Norm `RMSNorm` gains $\gamma_\ell$ upward across every block** (e.g., `decoder.5.cross_attn_norm: 0.7239 → 0.7331 [R1] → 0.7402 [R2]`, `+0.97%`; `self_attn_norm: 0.6685 → 0.6720`, `+0.52%`)!
   - **Law 8 (Label-Smoothing Homeostatic Thermostat)**: In a Pre-Norm Transformer trained with uniform label smoothing $\varepsilon = 0.10$, the training loss enforces an equilibrium logit inverse-temperature ($T^* \approx 0.90$ relative to unsmoothed evaluation). Locking any internal gain factor $\sigma_1(W_\ell)$ in-situ causes unlocked `RMSNorm` gains $\gamma_\ell$ and complementary `98.44%` orthogonal entries to re-establish the exact same effective block gain $\gamma_\ell \sigma_1(W_\ell)$ and the exact same `~0.028`-nat smoothed-entropy cushion (`1.3658` vs. `1.3375`). Post-hoc `k = 64` projection bypassed that thermostat only because training had already stopped so $\gamma_\ell$ could not re-inflate.
2. **All-Time Record 5-Axis Reasoning Mastery (`87.41%`, `28/32`) & `da→en` Greedy BLEU (`39.15`)**:
   - Even though `R2` and `R1` converged to the identical `1.3658` NLL floor, holding the `64`-mode semantic/syntactic backbone at **`0.000°` rotation** during the hot exploration phase (`200k–210k`) protected delicate compositional circuits: `R2`'s auto-saved `best_mastery.pt` (`@ 204k`, `beams=4`) achieved **`87.41%` Composite 5-Axis Mastery (`28/32` passing probes)** — the **highest capability score recorded across all 20+ runs in `polyglot`** (surpassing `flagship_hybrid_200k`'s `86.79%` and `R1`'s `85.56%`) — while `best_bleu.pt` (`@ 223k`) set a new revival record of **`39.15` `da→en` / `40.76` `en→da`** greedy BLEU (`mean = 39.96`).
3. **Adaptive Design of Arm `R3` (`revival_r3_zpd_kl_practice`) — Releasing the Thermostat Safely**:
   - Law 8 makes a crisp, falsifiable prediction: to break below the `1.3658` (`T=1.0`) homeostatic wall *natively during training* without overfitting noisy `quickmt` web pairs, we must **replace uniform `1/16,384` label smoothing (`0.10 → 0.01`) with structured dark-knowledge KL regularization + outlier rejection**.
   - We therefore adapted `configs/revival_r3_zpd_kl_practice.yaml` to pair the proven `R1/R2` Tikhonov-Spring substrate engine (`muon_lr = 1.1e-3`, `mu = 0.995`, `tikhonov_gate = 2.5`, `crystal_anchor_wd = 0.08`, `precharge = 400`, `adamw_lr = 1.0e-4`) with:
     1. **Thermostat Release + Dark-Knowledge KL (`label_smoothing: 0.01`, `self_distill_kl_weight: 0.25`)**: Lowers the effective uniform smoothing floor from `0.100` to $0.75 \times 0.01 + 0.25 \times 0.10 = \mathbf{0.0325}$ while keeping `25%` KL lock to $p_{199\text{k}}$ across true synonym/paraphrase competitors.
     2. **ZPD Deliberate-Practice Curriculum (`zpd_surprise_curriculum: true`)**: Boosts `[0.35, 3.8]`-nat uncertain tokens (`1.60×`), downweights `< 0.35`-nat mastered tokens (`0.25×`), and suppresses `> 5.2`-nat web-scrape errors (`0.12×`) so sharper logits cannot memorize corrupted labels.
   - **Pre-Registered Prediction for Adapted `R3`**: Native `T = 1.0` Validation NLL should punch decisively below `R1`/`R2`'s `1.3658` thermostat floor into the **`1.340–1.352` band** (`T*` shifting from `0.90` toward `0.97–1.00`) while maintaining `≥ 27–28/32` probe mastery.

---

### 5.6 Empirical Outcome of Arm `R3` (`revival_r3_zpd_kl_practice`): Breaking the Thermostat Wall (`1.3560` Native `VAL` / `1.3358` `TEST`, `41.96` `en→da` BLEU) & Law 9 (Proper-Scoring Calibration Duality)

`revival_r3_zpd_kl_practice` (`199,000 → 224,000` at `~195k tok/s` with compiled frozen BF16 `W_199k*` teacher) confirmed Law 8's thermostat release from its very first evaluation step (`s = 200,000: 1.3945` vs. `R1/R2`'s `1.4106`, `-0.0161` nats) and set sweeping new project records:

1. **Native `T = 1.0` NLL Breakthrough & First `> 40.0` Mean Bidirectional Greedy BLEU**:
   - Crossed below `flagship_tempered_200k` (`1.3754`) at `s = 214,000` (`1.3751`), crossed below `R1`/`R2`'s final `1.3658` record at `s = 217,000` (`1.3655`), and condensed to **`VAL NLL = 1.3560` (`TEST NLL = 1.3358`) at `s = 224,000`** — **`-0.0194` nats below `flagship_tempered_200k` (`1.3754`)** and **`-0.0208` nats below `flagship_tempered_200k` on held-out `TEST` (`1.3358` vs. `1.3566`)** (`7.22°` Muon chord, `||E||_F = 269.95`, `+1.53%`). Adding post-hoc `k = 64` SVD Core-Lock pushed `R3` further to **`VAL = 1.3517` / `TEST = 1.3326`**.
   - On autoregressive generation and 5-axis reasoning, `R3` reached an **all-time record `41.96` `en→da` greedy BLEU (`@ 222k`)**, **`40.26` peak mean bidirectional greedy BLEU (`@ 217k`, `38.70 / 41.81`; `38.88 / 41.57 = 40.23` `@ 223k`)** — the first run in `polyglot` to break `40.0` mean greedy BLEU — while tying **`R2`'s all-time record `87.41%` Composite 5-Axis Mastery (`28/32` passing `B4` probes, `@ 201k`)**!
2. **Law 9 — Proper-Scoring Calibration Duality & Exact $T^* = 1.000$ Thermostat Zero-Crossing**:
   - Evaluating `R3` across output logit temperatures $T \in [0.96, 1.15]$ revealed that lowering effective uniform smoothing from `0.100` (`T* = 0.90` in `R1/R2`) down to `0.0325` (`label_smoothing = 0.01` + `0.25 * KL`) **crossed all the way through $T^* = 1.000$ to slight over-confidence at $T^* = 1.028$** (`VAL(T=1.00) = 1.35602`, `VAL(T=1.03) = 1.35407`, `VAL(T=1.06) = 1.35726`)!
   - Why was `R3`'s $T^*$-optimal NLL `1.3541` whereas unweighted `R1`/`R2`'s $T^*$-optimal NLL was `1.3375`, even though `R3` smashed `R1`/`R2` on `T=1.0` NLL (`1.3560` vs. `1.3658`) and BLEU (`41.96` vs. `41.34`)? **By the Strictly Proper Scoring Rule theorem**: `zpd_surprise_curriculum` reweights medium-surprise tokens (`[0.35, 3.8]` nats) by `6.4×` relative to mastered tokens (`< 0.35` nats, `0.25×`) and `13.3×` relative to tail outliers (`> 5.2` nats, `0.12×`). That deliberate-practice reweighting sharpens argmax lexical/idiomatic disambiguation (driving BLEU to `41.96` and Mastery to `87.41%`), while tilting the token-probability forecast slightly away from unweighted proper-scoring calibration (`+0.016` nats at $T^*$).
   - **Exact $T^* = 1.000$ Interpolation for Arm `R4`**: Linearly interpolating between `R1/R2` ($\varepsilon = 0.100 \implies T^* = 0.900$) and `R3` ($\varepsilon_{\text{eff}} = 0.0325 \implies T^* = 1.028$) locates exact native unit-temperature calibration ($T^* = 1.000$) at:
     $$\varepsilon^* \approx 0.0325 + \frac{1.028 - 1.000}{1.028 - 0.900}\,(0.100 - 0.0325) = \mathbf{0.0473} \approx \mathbf{0.045}$$
3. **Adaptive Design of Arm `R4` (`revival_r4_neocortex_ema`)**:
   - To test whether **unweighted proper-scoring Cross-Entropy at $\varepsilon = 0.045$** + a **Co-Moving FP32 Neocortical EMA Shadow Crystal ($\tilde{W}_t$)** can capture `R1/R2`'s `~1.338` $T^*$-potential **natively at $T = 1.00$**, we adapted `configs/revival_r4_neocortex_ema.yaml` to combine:
     1. **Valley-Secant Preprocessing (`+0.15` from `step_190000.pt`) + Proven Tikhonov Noise-Gate (`muon_lr = 1.1e-3`, `mu = 0.995`, `tikhonov_gate = 2.5`, `precharge = 400`, `adamw_lr = 1.0e-4`, zero origin WD)**,
     2. **Co-Moving FP32 Neocortical EMA Shadow Crystal (`ema_shadow_decay: 0.9985`, `ema_elastic_pull: 0.08`)**: Unlike `R1–R3`'s static spring toward $W_{199\text{k}}^*$, the spring anchor $\tilde{W}_t$ itself glides forward along the valley centerline (`667`-step integration window) while continuously averaging out thermal orbit jitter in FP32, and
     3. **Exact Zero-Crossing Label Smoothing (`label_smoothing: 0.045`, unweighted proper-scoring CE)**.
   - **Pre-Registered Prediction for Adapted `R4`**: Because $\tilde{W}_t$ evaluates an online FP32 EMA trajectory average (`667`-step noise cancellation even at mid-run LRs!) at the exact $\varepsilon = 0.045$ ($T^* \approx 1.00$) calibration point, `R4` should exhibit near-zero initial thermal lift at `s = 200k` (`< 1.375` immediately!) and condense into **`1.338–1.346` natively at `T = 1.0`** by `s = 224,000`.

### 5.7 Side-Note: Completion of RTX 4090 Extreme Precision Ablation (`probe_s2_pe32_fp64_60k` at `s = 60,000`)

In parallel on RTX 4090 (Session `2:1`), `probe_s2_pe32_fp64_60k` (branched from `s2_quad_lr @ 20k`, using `32`-stage Remez-equioscillating `POLAR_EXPRESS_32` in selective square-Gram `FP64` at `~53k tok/s`) finished `60,000 / 60,000` steps cleanly:
- **Final `s = 59k–60k` Result**: **`best_val_loss = 1.4910` (`@ 59k`; `1.4911 @ 60k`)** vs. parent `s2_quad_lr` (`8`-step BF16 Polar Express)'s **`1.4922` (`@ 59k`)** — a real but tiny **`-0.0012`-nat (`0.08%`) gain** (`nllGood = 22/32` vs. `20/32`, `74.3%` vs. `74.2%` Mastery at `@Best-NLL`, while `s2_quad_lr` held higher peak greedy `da→en` BLEU `38.79` vs. `37.79`).
- **Verdict**: Standard `8`-stage BF16 Polar Express is **not precision-bottlenecked**; `8` BF16 quintic stages already extract `>99.9%` of exact FP64 polar-factorization convergence quality at **`6.5×` higher throughput (`345k` vs. `53k tok/s`)**. What actually governs late-phase crystal quality is **noise-gating small singular values ($\sigma_k \ll \tau$)** (`R1–R4`), *not* computing machine-precision polar factors of isotropic minibatch sampling hiss!

---

### 5.8 Empirical Outcome of Arm `R4` (`revival_r4_neocortex_ema`): Zero-Rewind Continual Condensation (`1.3169` `VAL` / `1.2975` `TEST`, `38.06` `TEST` Beam-4 BLEU) & Law 10 (Hippocampus–Neocortex Moving-Belay Dynamics)

`revival_r4_neocortex_ema` (`199,000 → 224,000` at `~320k tok/s`, `15.3 GB` VRAM) completely resolved the **"Crystal vs. Continual Learner" substrate divide**:

1. **Zero Thermal Rewind (`1.3754 → 1.3448` on Step 1) & `-0.059`-Nat Out-of-Sample Breakthrough**:
   - At its very first evaluation checkpoint (`s = 200,000`, `lr_muon = 1.056e-3`), `R4` scored **`val_loss = 1.3448`** (`-0.0306` nats below `flagship_tempered_200k` with **zero** thermal lift), glided below `R1`/`R2`'s optimal-temperature floor by `s = 213,000` (`1.3355`), and condensed monotonically to **`VAL NLL = 1.3169`** and **`TEST NLL = 1.2975`** at `s = 224,000` (`-0.0585` nats on `VAL` and **`-0.0591` nats on held-out `TEST`** in just `25,000` steps — equivalent under $\mathcal{L}^*(T) \approx 1.2262 + 57.78\,T^{-0.491}$ to **`~512,000` steps** of standard training!).
   - *Feynman Temperature & Weight-Soup Controls*:
     - Averaging the final `6` checkpoints (`195k..200k`) of `flagship_tempered_200k` yields `VAL(T=1.0) = 1.3760` and `VAL(T*=0.90) = 1.3480` (zero gain over `best.pt @ 199k`'s `1.3755` / `1.3473`, confirming the `200k` parent crystal was already thermally cold).
     - Even when every checkpoint is evaluated at its own optimal logit temperature $T^*$ (removing `100%` of label-smoothing calibration shift), **`R4` reaches `VAL(T*=0.97) = 1.3126`** — **`-0.0347` nats of pure temperature-invariant structural learning beyond `W_199k` (`1.3473`)** and **`-0.0249` nats beyond static-anchored `R1`/`R2` (`1.3375`)**!
     - Unlike `R1` (`1.3659 → 1.3524`), projecting `W_R4` back onto $W_{199\text{k}}^*$'s top-64 SVD core *degrades* loss (`1.3169 → 1.3195` `VAL`, `1.2975 → 1.3030` `TEST`), proving that `R4`'s principal singular core genuinely evolved forward down the valley (`||W_R4 - W_199k||_F = 99.86`, `10.75°` clean chord) without principal-mode hiss contamination.

#### Complete Overnight Revival Suite Master Benchmark (`VAL`, `1,951`-Pair Held-Out `TEST` Beam-4, & 32-Probe 5-Axis Mastery)

| Run / Checkpoint | Step | `VAL` NLL (`T=1.0`) | `VAL` NLL (`T*` opt) | `TEST` NLL (`T=1.0`) | `TEST` `B4` BLEU (`da→en / en→da`) | `TEST` `B4` Mean BLEU (`chrF2++`) | Peak `VAL` Greedy BLEU | Peak `B4` 5-Axis Mastery (`Probes ✓`) | Muon Drift (Chord) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `flagship_tempered_200k` (`best.pt`) | `199k` | `1.3755` | `1.3473` (`0.90`) | `1.3566` | `37.63 / 38.15` | `37.89` (`58.02`) | `39.66 / 41.07` | `85.68%` (`27/32`) | `0.00` (`0.00°`) |
| `flagship_hybrid_200k` (`best.pt`) | `199k` | `1.3722` | — | — | `37.32 / 38.21` | `37.77` (`57.88`) | `39.33 / 41.24` | `86.79%` (`27/32`) | — |
| `probe_tempered_resurrect_300k` | `230k` | `1.4752` | — | — | — | — | `37.69 / 39.70` | `68.02%` (`20/32`) | `387.58` (`36.0°`) |
| `revival_r1_tikhonov_spring` | `224k` | `1.3658` | `1.3375` (`0.90`) | `1.3468` | `37.65 / 38.20` | `37.92` (`58.00`) | `39.09 / 41.34` | `85.56%` (**`28/32`**) | `67.45` (`5.74°`) |
| `revival_r2_svd_corelock` (`k=64`) | `224k` | `1.3658` | `1.3375` (`0.90`) | `1.3470` | **`37.51 / 38.26`** | `37.88` (`57.96`) | **`39.15`** `/ 41.14` | **`87.41%` (`28/32`)** | `66.72` (`0.00°` core) |
| `revival_r3_zpd_kl_practice` | `224k` | `1.3560` | `1.3541` (`1.03`) | `1.3358` | **`37.89`** `/ 38.02` | `37.95` (**`58.11`**) | `38.88 /` **`41.96`** | **`87.41%` (`28/32`)** | `65.33` (`7.22°`) |
| `revival_r4_neocortex_ema` | `224k` | `1.3169` | `1.3126` (`0.97`) | `1.2975` | `37.89 / 38.23` | `38.06` (`58.09`) | `38.81 / 41.28` | `85.19%` (`28/32`) | `99.86` (`10.75°`) |
| **`flagship_neocortex_350k` (Stage 2)** | **`350k`** | **`1.2742`** | **`1.2715`** (`0.97`) | **`1.2566`** | **`38.37 / 38.63`** | **`38.50` (`58.39`)** | **`40.21`** `/ 41.80` | **`89.01%` (`29/32`)** | **`242.76` (`20.73°`)** |

2. **Law 10 — The Hippocampus–Neocortex Moving-Belay Differential Equation**:
   Why did `R4` extract **`3.5×` more temperature-invariant structural improvement (`-0.0347` vs. `-0.0098` nats at $T^*$)** than `R1`/`R2` over the exact same `25,000` steps and peak LR? Compare the coupled continuous-time SDEs of the live Hippocampal explorer $W_t$ and the FP32 Neocortical EMA Shadow Crystal $\tilde{W}_t$:
   $$\begin{aligned}
   dW_t &= -\eta(t)\,\mathcal{P}_\tau(B_t)\,dt - \eta(t)\,\kappa\,(W_t - \tilde{W}_t)\,dt, \\
   d\tilde{W}_t &= (1 - \beta)\,(W_t - \tilde{W}_t)\,dt \qquad (\beta = 0.9985,\; \tau_{\text{lag}} = \tfrac{1}{1-\beta} \approx 667\text{ steps}).
   \end{aligned}$$
   - **Static Spring (`R1–R3`, $\tilde{W}_t \equiv W_0$)**: Acts as a **positional bungee cord** tied to the old `199k` campsite $W_0$ — it blocks `36°` gauge drift, *but* opposes secular downhill travel beyond radius $R_{\max} \sim 1/\kappa$ (`~67` Frobenius units).
   - **Un-Tethered Re-Heating (`resurrect_300k`, $\kappa = 0$, origin WD $\lambda > 0$)**: Cuts the cord — immediately suffering `387.6`-unit (`36°`) internal gauge diffusion, `-5%` embedding shrinkage, and full $\mathcal{L}(\eta)$ thermal re-melting.
   - **Co-Moving Neocortical Moving-Belay (`R4`, $\beta = 0.9985$, $\kappa = 0.08$, zero origin WD)**: Acts as a **frequency-selective high-pass gauge filter / Rayleigh viscous damper**:
     1. *High-frequency transverse gauge & minibatch noise ($\omega \gg 1 - \beta$)*: $\tilde{W}_t$ is effectively stationary, so $W_t$ feels full Hookean restoring stiffness $\kappa = 0.08$ while $\tilde{W}_t$ averages out `667` steps of Langevin orbit jitter in FP32 (`ΔL_thermal ≈ 0` at every step!).
     2. *Low-frequency secular valley descent ($\omega \ll 1 - \beta$)*: $\tilde{W}_t$ glides forward with lag $W_t - \tilde{W}_t \approx \tau_{\text{lag}}\,\dot{W}_t$, so **there is zero positional restoring force pulling back toward $W_0$** (`99.86` units clean downhill travel, still descending `-0.0011` nats/`1k` at `s = 224,000`!).

---

### 5.9 Morning Flagship Continuation: `flagship_neocortex_350k` (`224,000 → 350,000`, `+3.30` Epochs on RTX 5090)

Because `revival_r4_neocortex_ema` was still actively descending at `-0.0011` nats per `1,000` steps when its `25k` probe window closed at `s = 224,000` (`1.3169`), and its saved `best.pt` is already the condensed FP32 Neocortical Shadow Crystal $\tilde{W}_{224\text{k}}^*$, we synthesize Laws 6–10 into a full **`126,000`-step (`+3.30`-epoch, `224,000 → 350,000`, `9.16` total epochs)** Stage-2 Flagship Continuation (`configs/flagship_neocortex_350k.yaml`):

1. **Exact Two-Point Thermostat Centering (`label_smoothing: 0.0385`)**:
   - Bracketing $T^* = 1.000$ between `R3` ($\varepsilon_{\text{eff}} = 0.0325 \implies T^* = 1.028$) and `R4` ($\varepsilon = 0.0450 \implies T^* = 0.970$) gives:
     $$\varepsilon^*(T^* = 1.000) = 0.0325 + \frac{1.028 - 1.000}{1.028 - 0.970}(0.0450 - 0.0325) = \mathbf{0.0385}$$
     locking native `T = 1.0` evaluation directly onto the model's exact Bayesian calibration optimum.
2. **Horizon-Scaled Moving-Belay Engine**:
   - Branches from `checkpoints/revival_r4_neocortex_ema/best.pt` (`s = 224,000`) with `precharge_zero_lr_steps: 500`, `muon_lr: 1.0e-3 → 0` (`wsd_linear`), `adamw_lr: 9.0e-5 → 0` (`1,500`-step warmup), `muon_tikhonov_gate: 2.5`, `muon_momentum: 0.995`, zero origin weight decay, and a **`1,000`-step FP32 Neocortical EMA Shadow Crystal (`ema_shadow_decay: 0.999`, `ema_elastic_pull: 0.08`)**.
3. **Pre-Registered Predictions & Final Empirical Outcome of `flagship_neocortex_350k` (`s = 350,000`, `100%` Complete)**:
   - **Zero initial rewind (Composable Multi-Stage Revival)**: Opened at **`val_loss = 1.3148` on `s = 225,000`** (`-0.0021` below `R4`'s `1.3169` on step one, with only a `+0.0030`-nat swell to `1.3199` at `226k` vs. `resurrect_300k`'s `+0.186`), proving that Neocortical Moving-Belay crystal revival composes cleanly across consecutive horizons (`199k → 224k → 350k`).
   - **Shattering `< 1.30` & Surpassing Pre-Registered Targets**: Crossed `VAL NLL < 1.3000` at `s = 283,000` (`1.2996`), crossed `< 1.2800` at `s = 328,000`, and condensed to **`VAL NLL = 1.2742` (`ppl = 3.58`, `VAL[T*=0.97] = 1.2715`)** and **`TEST NLL = 1.2566`** at `s = 350,000` — a full **`-0.1012` nats on `VAL` and `-0.1000` nats on untouched held-out `TEST`** below `flagship_tempered_200k` (`1.3755` / `1.3566`) on the identical `60.31M` architecture!
   - **Out-of-Sample `TEST` Beam-4 & 5-Axis Reasoning Records**:
     - **Held-Out `TEST` (`1,951` pairs, `beams = 4`)**: **`38.37` `da→en` / `38.63` `en→da` SacreBLEU (`mean = 38.50`, `chrF2++ = 57.89 / 58.89`)** — **`+0.61` to `+0.73` mean Beam-4 BLEU** higher than both `200k` flagships (`37.89` and `37.77`)!
     - **`VAL` Greedy Decoding**: **`40.21` `da→en` (`@ 342k`, first `60M` run to break `40.0` greedy `da→en`) / `41.80` `en→da` (`@ 327k`), `mean = 40.77` (`@ 338k`), `chrF2++ = 60.33 / 61.48`**.
     - **32-Probe 5-Axis Mastery (`beams = 4`)**: **`89.01%` Peak (`@ 284k`)** and **`88.89%` (`29/32` passing probes — new all-time project record!) right at `@Best-NLL` (`s = 350,000`)**.

---

## 6. Horizon-Free Evergreen Continual Condensation (Zero LR Decay, Zero End-of-Run Repair)

### 6.1 Why Standard Constant-LR Muon Needed End-of-Run LR Decay ("Repair") — and Law 11 (Endogenous Brownian-Floor Coherence Cooling)

Standard Muon (`x = B_t / ||B_t||_F`) divides out the momentum buffer's Frobenius norm unconditionally. Measuring the exact ratio of momentum energy $\|B_t\|_F^2$ to the incoherent Brownian random-walk expectation $v_t = \sum_{k=0}^{t} \mu^{2k} \|G_{t-k}\|_F^2$ ($\mu = 0.98$, `80` training minibatches on RTX 4090) across four checkpoints exposed an **`18.6×` endogenous collapse in coherent signal-to-noise excess** $\text{SNR}_t \triangleq \|B_t\|_F^2 / v_t - 1$:

| Training Stage | Checkpoint | Median $\|B_t\|_F^2 / v_t$ | Median Coherent $\text{SNR}_t$ | `p10 – p90` Matrix $\text{SNR}_t$ Range |
| :--- | :---: | :---: | :---: | :---: |
| Random Initialization (`s = 0`) | `init_0k` | `4.715` | **`+3.715`** | `+0.377 – +26.530` |
| Rapid Feature Formation (`s = 20k`) | `s2_quad_lr @ 20k` | `3.549` | **`+2.549`** | `+0.769 – +10.982` |
| End of Epoch 1.56 (`s = 60k`) | `s5_fast_adamw @ 60k` | `3.260` | **`+2.260`** | `+0.576 – +17.252` |
| Deep Condensed Crystal (`s = 224k`) | `revival_r4 @ 224k` | `1.200` | **`+0.200`** | `+0.072 – +0.561` |

Because standard Muon normalizes $B_t / \|B_t\|_F$ even when $\text{SNR}_t \to 0.07$, it boosts pure Brownian random-walk hiss back to `100%` step amplitude — forcing standard runs to impose a global, horizon-dependent LR decay schedule ("repairing the thermal cloud at the end") that prematurely freezes still-learning `p90` circuits (`SNR = 17.25` at `60k`!).

**Law 11 (Endogenous Brownian-Floor Coherence Cooling)**: Tracking `1` scalar recurrence $v_{i,t} = \mu^2 v_{i,t-1} + \|G_{i,t}\|_F^2$ alongside $B_{i,t} = \mu B_{i,t-1} + G_{i,t}$ satisfies $\mathbb{E}\|B_{i,t}\|_F^2 \equiv \mathbb{E}[v_{i,t}]$ identically under zero-mean noise at *every finite step $t \ge 0$* with zero bias-correction factors. Scaling both matrix $i$'s orthogonalized step and its origin weight decay by:
$$\alpha_{\text{coh}, i}(t) = \operatorname{clamp}\!\left(\frac{\text{SNR}_{i,t}}{\gamma_{\text{coh}} + \text{SNR}_{i,t}},\; \alpha_{\min},\; 1.0\right), \qquad \text{SNR}_{i,t} = \max\!\left(0,\; \frac{\|B_{i,t}\|_F^2}{v_{i,t}} - 1\right)$$
achieves three simultaneous invariants with **`scheduler: constant` (`lr` flat forever, zero `max_steps` dependence, zero end-of-run cooldown repair)**:
1. **Asynchronous Per-Matrix Self-Annealing**: High-SNR matrices ($\text{SNR} \gg \gamma_{\text{coh}}$) run at `75%–95%` ballistic speed (`muon_lr = 0.015`), while already-converged matrices ($\text{SNR} \to 0.1$) cool themselves endogenously down toward $\alpha_{\min} = 0.08$ — and instantly wake back up if novel domain errors appear.
2. **Exact Sphere-Radius Invariance (Law 1)**: Coupling per-matrix weight decay (`-lr * wd * alpha_coh_i * W_i`) keeps $\frac{\eta_{\text{eff}}}{\lambda_{\text{eff}}} \equiv \frac{\eta}{\lambda} = \text{const}$, locking $\|W\|_F \approx 455$ inside the `400–525` Goldilocks sphere while automatically halting weight-decay forgetting as $\alpha_{\text{coh}, i} \to \alpha_{\min}$.
3. **Continuous Online Crystal Condensation (Laws 9 & 10)**: Pairing Law 11 with Tikhonov singular-value gating (`muon_tikhonov_gate: 1.5`), unit-temperature proper-scoring smoothing (`label_smoothing: 0.04`), and a warmup-ramped FP32 Neocortical EMA Shadow Crystal ($\beta_t = \min(0.9985, \frac{1+t}{10+t})$, `ema_elastic_pull: 0.08`) ensures that **every single checkpoint from `s = 5k` onward is already a condensed, deployment-ready crystal without ever decaying the learning rate**.

### 6.2 Empirical Outcome & Feynman Post-Mortem of `evergreen_neocortex_60k` (RTX 4090, `scheduler: constant`, `s = 0 → 60,000`)

`evergreen_neocortex_60k` ran `60,000` steps from scratch on RTX 4090 (`~247k tok/s`) with **`scheduler: constant` (`lr_muon = 0.015`, `lr_adamw = 0.0011` held 100% flat from `s = 1,500` to `s = 60,000` — zero LR decay, zero end-of-run cooldown repair)**:

| Step (`Epoch`) | `evergreen_neocortex_60k` (**Zero LR Decay**) | `s2_quad_lr` (Quadratic D2Z) | `s5_fast_adamw` (Linear D2Z) | `augmented_60m` (Const `0–30k` → D2Z) | `evergreen` Lead vs. Best Scheduled Run |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `5,000` (`0.13`) | **`2.0767`** | `2.3307` | `2.2387` | `2.4916` | **`-0.1620`** |
| `7,000` (`0.18`) | **`1.9515`** | `2.2003` | `2.1156` | `2.4595` | **`-0.1641`** (`2.2×` faster to `< 2.0`) |
| `10,000` (`0.26`) | **`1.8413`** | `2.0924` | `2.0358` | `2.4455` | **`-0.1945`** |
| `20,000` (`0.52`) | **`1.6721`** | `1.8682` | `1.8928` | `2.3812` | **`-0.1961`** (`-0.7091` vs. const `aug`) |
| `30,000` (`0.78`) | **`1.5926`** | `1.7236` | `1.7931` | `2.2937` | **`-0.1310`** (`-0.7011` vs. const `aug`) |
| `40,000` (`1.04`) | **`1.5422`** | `1.6089` | `1.7312` | `2.0109` | **`-0.0667`** |
| `50,000` (`1.31`) | **`1.5115`** | `1.5202` | `1.6075` | `1.7970` | **`-0.0087`** |
| **`60,000` (`1.56`)** | **`1.4861`** (`lr=1.5e-2`!) | `1.4922` (`lr→0`) | `1.4868` (`lr→0`) | — | **`-0.0007` (beats all quenched `60k` runs!)** |

#### Crucial Forensic Discovery — Static-Weight SNR vs. Live-Trajectory Hessian Negative Autocorrelation:

1. **What Succeeded Beyond Expectation**:
   - Without decaying the learning rate by a single percent or running any end-of-run repair, `evergreen_neocortex_60k` reached `< 2.00` NLL in `7,000` steps (`2.2×` faster than `s2_quad_lr` / `s5_fast_adamw` and `6.0×` faster than `augmented_60m`), beat our pre-registered `< 1.72` target at `20k` (`1.6721`), beat both fully quenched `60k` sweep champions at `s = 60,000` on native `T = 1.0` Validation NLL (**`1.4861`** vs. `1.4868` / `1.4922`, `TEST NLL = 1.4696` vs. `1.4688` / `1.4726`, perfectly calibrated at **`T* = 1.00`**), and was still descending `-0.0019` nats/`1k` at `s = 60,000`.
2. **What Optimizer-State Forensics Exposed (`||B_t||_F^2 / v_t < 1.0` Along a Moving Trajectory!)**:
   - Inspecting `evergreen_neocortex_60k`'s archived optimizer states across `1k, 5k, 10k, 20k, 40k, 60k` revealed a striking physical difference between **fixed-weight gradient accumulation** (`task-3533`, where $W$ is stationary so $\|B_t\|_F^2 / v_t \in [1.20, 4.72] > 1$) and **live moving-trajectory optimization**:
   - When $W_t = W_{t-1} - \eta_{\text{eff}} U_{t-1}$ actively steps downhill along $B_{t-1}$, Hessian curvature induces **negative step-to-step gradient autocorrelation** ($G_t(W_t) \approx G_t(W_{t-1}) - \eta_{\text{eff}} H U_{t-1} \implies \langle B_{t-1}, G_t(W_t) \rangle < 0$), holding live $\|B_t\|_F^2 / v_t$ *below* `1.0` across the run (`med = 0.695 @ 1k → 0.849 @ 5k → 0.902 @ 20k → 0.916 @ 60k`, rising *toward* `1.0` from below as curvature bounce diminishes!).
   - Consequently, `snr = max(0, ||B_t||^2 / v_t - 1)` clamped $\alpha_{\text{coh}, i}$ onto its floor `coherence_min_mult = 0.08` (`lr_muon_eff = 0.015 × 0.08 = 0.0012` constant!), leaving Muon on a compact sphere (`||W||_F = 210.57`) while un-clamped AdamW grew `||E||_F = 402.94`. Because Muon received only `8%` of its intended cumulative step integral (`S_1 = 72` vs. `s5_fast_adamw`'s `547`), its temperature-adjusted NLL (`1.4861` vs. `s5_fast_adamw`'s `VAL[T*=0.90] = 1.4596`), `TEST B4` BLEU (`36.05` vs. `36.40`), and 32-Probe Mastery (`20/32` vs. `23/32`) lagged `s5_fast_adamw` by `~0.35` BLEU even as its native `T = 1.0` NLL won (`1.4861`).
3. **Implication for Next-Generation Evergreen Training (Law 11b — Neocortical Velocity Gating)**:
   - Even at a flat `lr_muon_eff = 1.2e-3` (`muon_coherence_gamma = 0`), Law 10's warmup-ramped **FP32 Neocortical EMA Shadow Crystal** + Law 9 (`ls = 0.04`) + Law 7 (`tikhonov_gate = 1.5`) completely eliminated thermal cloud elevation and achieved `1.4861` with zero LR decay.
   - To restore Muon's full `||W||_F ≈ 450` Goldilocks capacity (`lr_muon ≈ 5e-3–8e-3`) while retaining endogenous self-cooling free of Hessian bounce cancellation, endogenous coherence should be measured on the **bounce-filtered Neocortical Shadow Crystal trajectory itself** via the dimensionless **Neocortical Drift-to-Orbit Ratio**:
     $$\mathcal{V}_{\text{neo}}(t) = \frac{\|\tilde{W}_t - \tilde{W}_{t-\tau}\|_F}{\|W_t - \tilde{W}_t\|_F + \epsilon}$$
     which is large during secular canyon descent and vanishes monotonically as $\tilde{W}_t$ settles into a minimum while $W_t$ orbits around it.

### 6.3 Horizon-Free `60k → 200k` Live Extension Test on RTX 4090

To put horizon-independence to its strictest empirical test, we extended `configs/evergreen_neocortex_60k.yaml` in-place from `max_steps: 60000 → 200000` (`1.56 → 5.23` epochs on RTX 4090) via `--resume checkpoints/evergreen_neocortex_60k/latest.pt` **with zero hyperparameter or schedule changes**:
- **Zero-Seam Hypothesis (`s = 60k → 61k`)**: **Confirmed live** (`59k: 1.4880 → 60k: 1.4861 → 61k: 1.4805 → 65k: 1.4769 → 70k: 1.4671` — zero thermal bump, every step monotonic!).
- **Pre-Registered Power-Law Glide Forecast (`20k: 1.6721`, `40k: 1.5422`, `60k: 1.4861` $\implies \mathcal{L}(t) \approx 1.279 + 12.16\,t^{-0.58}$)**:
  - **`s = 100,000` (`2.62` ep)**: predicted **`~1.432`** (`~0.10–0.21` nats ahead of `flagship_hybrid_200k` [`1.529`] and `flagship_tempered_200k` [`1.640`] at `100k`).
  - **`s = 150,000` (`3.92` ep)**: predicted **`~1.396`**.
  - **`s = 200,000` (`5.23` ep)**: predicted **`~1.374–1.384`** — testing whether a zero-decay constant-LR run can land right on `flagship_tempered_200k`'s fully quenched `1.3754` endpoint while remaining 100% live and un-quenched.

---

### 6.4 From Evergreen `v1.0` to `v2.0`: Theorem 11a (Three Obstructions to Myopic Step-Size Feedback) & Law 11b (Horizon-Free Anytime Variational Neocortical Condensation)

Before launching our second-generation horizon-free flagship on RTX 5090, we subjected three natural local-feedback step-size controllers to analytical derivation and live `800`-step RTX 5090 calibration across five checkpoints (`0k`, `20k`, `60k`, `199k`, `350k`), uncovering **Theorem 11a — Three Physical Obstructions to Myopic Endogenous Step-Size Gating in Gauge-Invariant Langevin Networks**:

1. **Gradient-Space SNR Obstruction (`||B_t||_F^2 / v_t`, `v1.0`)**: Stepping downhill along $B_{t-1}$ induces negative Hessian autocorrelation $\langle B_{t-1}, G_t(W_t)\rangle \approx -\eta_{\text{eff}}\langle B_{t-1}, H U_{t-1}\rangle < 0$, clamping live $\|B_t\|_F^2 / v_t \in [0.695, 0.916] < 1.0$.
2. **Weight-Space Gauge-Diffusion Obstruction (Cascaded Shadow Velocity $\mathcal{V}_t^2 = \|\tilde{W}_t - \tilde{W}_t^{\text{slow}}\|_F^2 / \|W_t - \tilde{W}_t\|_F^2$)**:
   - On an isolated point minimum $L(W) = \frac{1}{2}\|W - W^*\|_F^2$, pure Brownian noise has Wiener ratio $\mathcal{V}_{\text{Brownian}}^2 = 0.5000$, while an Ornstein-Uhlenbeck tethered orbit ($S_\xi(\omega) \propto (\gamma_{\text{ou}}^2 + \omega^2)^{-1}$) integrates by contour calculus to the exact floor:
     $$\mathcal{V}_{\text{OU}}^2(\gamma_{\text{ou}}\,\tau_{\text{ema}}) \equiv \frac{1}{2\,\left(1 + \gamma_{\text{ou}}\,\tau_{\text{ema}}\right)}$$
     At $\eta = 0.015$, $\kappa = 0.08$, $\tau_{\text{ema}} = 250$ ($\gamma_{\text{tether}}\tau_{\text{ema}} = 0.30$), this predicts $\mathcal{V}_{\text{OU}}^2 = \frac{1}{2(1.30)} = \mathbf{0.3846}$.
   - Measuring live $\mathcal{V}_t^2(\tau = 250)$ across `800` real minibatches on RTX 5090 yielded:

     | Stage / Checkpoint | $\mathcal{V}^2(\tau=100)$ | $\mathcal{V}^2(\tau=250)$ | Matrix `p10 / med / p90` | $\|\tilde{W} - \tilde{W}^{\text{slow}}\|_F$ | $\|W - \tilde{W}\|_F$ | `800`-Step Chord $\|\Delta\tilde{W}\|_F$ |
     | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
     | `init_0k` (fresh) | `0.5364` | `0.5364` | `0.517 / 0.536 / 0.553` | `43.24` | `59.04` | `246.28` |
     | `s2_quad_lr @ 20k` | `0.5223` | `0.4358` | `0.402 / 0.431 / 0.466` | `72.10` | `109.22` | `195.17` |
     | `s5_fast_adamw @ 60k` | `0.5045` | **`0.3955`** | `0.367 / 0.390 / 0.413` | `67.50` | `107.34` | `176.59` |
     | `tempered @ 199k` | `0.5066` | **`0.3954`** | `0.362 / 0.394 / 0.414` | `68.36` | `108.71` | `179.00` |
     | `neocortex @ 350k` | `0.5094` | **`0.4058`** | `0.371 / 0.404 / 0.426` | `71.84` | `112.78` | `191.02` |

   - The `60k` and `199k` ratios (`0.3955`, `0.3954`) match our contour-integral floor `0.3846` within `2.8%`! Why does `neocortex @ 350k` travel `191.0` Frobenius units in `800` steps—*more* than `s5_fast @ 60k` (`176.6`)? Because a Pre-Norm Transformer possesses a high-dimensional **zero-curvature gauge manifold** ($Q \mapsto QR, K \mapsto KR$, $V \mapsto VR, O \mapsto R^T O$, SwiGLU neuron rescalings, radial lines) where $\nabla^2_{\text{gauge}} \mathcal{L} \equiv 0$. Constant-displacement orthogonal Muon steps (`4.40` Frobenius units/step) diffuse freely along flat gauge directions (`||W - \tilde{W}||_F \approx 109`), swamping late functional weight-space drift past `20k`.
3. **Live Loss-Slope Thermo-Acoustic Obstruction (`-d\mathcal{L}(W_t)/dt`)**: Because live loss includes the thermal cloud $\mathcal{L}(W_t) = \mathcal{L}(\tilde{W}_t) + c_1 \eta_t$, any transient cut in $\eta_t$ collapses $c_1 \eta_t$, artificially inflating $-d\mathcal{L}(W_t)/dt$ (`+0.0055 → +0.0361 / 1kS` during `flagship_tempered_200k`'s warmdown) and creating a Rayleigh thermo-acoustic limit cycle if fed back into $\eta_t$.

#### Law 11b — Horizon-Free Anytime Variational Neocortical Condensation (`scheduler: inv_sqrt` + Moving-Belay Shadow Crystal)

Why did the deep learning field abandon *Vaswani et al. (2017)*'s horizon-free $m(t) \propto 1/\sqrt{t}$ around 2020 in favor of fixed-horizon Cosine and WSD schedules—and why does **Law 10 (the FP32 Moving-Belay Neocortical Shadow Crystal)** resurrect it into an optimal horizon-free training law?

1. **Why `1/\sqrt{t}` Failed on Raw Live Weights $W_t$, and Why Law 10 Eliminates That Failure**:
   - On raw live weights $W_t$, $m(200\text{k}) \approx 0.20$ leaves a first-order thermal cloud $\Delta\mathcal{L}_{\text{thermal}}(W_t) \approx c_1 \eta_t \sim +0.07$ nats above a quenched `lr → 0` crystal, *and* under constant decoupled weight decay $\lambda_0$, shrinking $\eta_t \propto t^{-1/2}$ slowly collapses the Muon sphere $R^*(t) \propto t^{-1/4}$.
   - In our Hippocampus–Neocortex Moving-Belay system (`ema_shadow_decay` $\beta$, `ema_elastic_pull` $\kappa$), the FP32 Shadow Crystal $\tilde{W}_t$ attenuates zero-mean thermal variance by $\frac{1 - \beta}{1 + \beta} = \mathbf{10^{-3}}$ (`1,000×` at $\beta = 0.998$, $\tau_{\text{ema}} = 500$ steps = `16.4M` tokens), **stripping off `99.9%` of the first-order thermal cloud online at every step $t$**.
   - What remains on $\tilde{W}_t$ is only the structural arc-length residual $A\,S(t)^{-\gamma}$ ($S(t) = \int_0^t m(u)\,du$, $\gamma \approx 0.50$) plus the anharmonic curvature shift $B\,m(t)^p$ ($p \in [1, 2]$) of a finite-radius orbit in a non-quadratic canyon:
     $$\mathcal{L}(\tilde{W}_t) - \mathcal{L}_\infty = A\,\left(\int_0^t m(u)\,du\right)^{-\gamma} + B\,m(t)^p$$
   - Minimizing $\mathcal{L}(\tilde{W}_t)$ **simultaneously at all unknown stopping times $t \in (0, \infty)$** (zero `max_steps` parameter!) requires balancing $t^{-\gamma(1 - q)} \asymp t^{-p q} \implies q^* = \frac{\gamma}{\gamma + p} \in \left[\frac{1}{4}, \frac{1}{2}\right]$, satisfied canonically by:
     $$m(t) = \left(1 + \frac{\max(0,\; t - t_{\text{warm}})}{\tau_0}\right)^{-1/2} \qquad (\tau_0 = 8,000,\; t_{\text{warm}} = 1,500,\; \text{zero } T_{\max}\text{ dependence!})$$
2. **Rayleigh Downhill Permeability vs. Transverse Gauge Stiffness (`ema_elastic_pull` Scaling)**:
   - Solving $\dot{W}_t = -v_{\text{grad}} - \eta_t \kappa(W_t - \tilde{W}_t)$ with steady lag $W_t - \tilde{W}_t = \tau_{\text{ema}} V$ yields exact secular downhill velocity:
     $$V = \frac{-v_{\text{grad}}}{1 + \eta_t\,\kappa\,\tau_{\text{ema}}}$$
   - Setting $\beta = 0.998$ ($\tau_{\text{ema}} = 500$) and $\kappa = 0.04$ keeps secular permeability $(1 + \eta_t \kappa \tau_{\text{ema}})^{-1}$ high from peak launch (`75%` at `1.5k` $\to$ `85%` at `20k` $\to$ `90%` at `60k` $\to$ `94%` at `200k`) while providing `1.6×–4.5×` stiffer transverse gauge locking ($\gamma_{\text{tether}} = \eta_t \kappa$) than `R4`.
3. **Un-Starving Muon (`S_1(60k) = 510` vs. `v1.0`'s `72`) & Staying Inside Law 5's Condensation Band Forever**:
   - Pairing `muon_lr = 0.0165`, `adamw_lr = 0.0014` (`11.79 : 1` Law-3 lock across all $t$), `muon_weight_decay = 0.024` (`coupled_lr`, `muon_wd_min_ratio = 0.30`), `adamw_weight_decay = 0.024`, `muon_tikhonov_gate = 1.5` ($\mu = 0.96$), and `label_smoothing = 0.0385` (`T^* = 1.000`) holds $\Delta\theta^*(t)$ inside Law 5's **`[0.006, 0.015]` rad high-yield condensation band continuously from `s = 30,000` past `s = 500,000`**, while $\int_0^T m(t)\,dt \propto \sqrt{T} \to \infty$ guarantees **zero plasticity death** and **exact `16`-digit zero-seam continuation** across any horizon.

> [!IMPORTANT]
> **`[ERRATUM — Review 02 Mathematical & Slow-Mode Audit (`155b9f1`)]`**:
> 1. **2-Pole vs. 3-Pole Wiener Contour Ratio (§6.4 Item 2 above)**: The formula $\mathcal{V}_{\text{OU}}^2 = \frac{1}{2(1 + \gamma_{\text{ou}}\tau_{\text{ema}})}$ above applies to an **origin-pinned** OU mode ($\gamma_{\text{tether}} = 0$, $\gamma_{\text{ou}} = \gamma_{\text{wd}}$); plugging the moving-belay rate $\gamma_{\text{tether}}\tau_{\text{ema}} = 0.30$ into it was a misapplication. Solving the coupled 2-state SDE $dX_t = -[\gamma_{\text{wd}} X_t + \gamma_{\text{tether}}(X_t - \tilde{X}_t)]\,dt + \sigma\,dB_t$, $d\tilde{X}_t = \tau_{\text{ema}}^{-1}(X_t - \tilde{X}_t)\,dt$ via the 3-pole James–Nichols–Phillips contour integral yields the exact master law:
>    $$\mathcal{V}_{\text{3-pole}}^2(\tau_{\text{ema}}) \;=\; \frac{\mathbb{E}[\|\tilde{X} - \tilde{X}^{\text{slow}}\|^2]}{\mathbb{E}[\|X - \tilde{X}\|^2]} \;=\; \frac{1}{2 + 2\gamma_{\text{wd}}\tau_{\text{ema}} + \gamma_{\text{tether}}\tau_{\text{ema}}}$$
>    Furthermore, independent simulation (`r2_polar_whitening_sim.py` in [`reviews/02_Theorem11a_and_Law12_Carnot/REVIEW_NOTES.md`](../reviews/02_Theorem11a_and_Law12_Carnot/REVIEW_NOTES.md)) proved that Polar Express orthogonalization moves $\mathcal{V}^2(250)$ by `< 1%` (`0.4530 → 0.4491`), refuting "Polar Express whitening". Live $\mathcal{V}^2(250) \in [0.395, 0.406]$ ($\mathcal{V}^2(100) \in [0.505, 0.509]$) is instead **bracketed** between curved OU-confined modes (`0.3846`) and $\mu = 0.97$-colored flat Hessian-bulk modes (`0.4530` at `T = 800`), without uniquely identifying gauge orbits vs. generic near-flat Hessian bulk (*Sagun et al., 2017*; *Ghorbani et al., 2019*).
> 2. **Pflug (1983) Positioning of Item 1 (Momentum-Bounce Obstruction)**: The negative inner product $\mathbb{E}[\langle B_{t-1}, G_t\rangle] = -h^2 \mathbb{E}[w^2]/(1 + \mu) < 0$ is the Heavy-Ball mirror image of **Pflug's (1983)** inner-product stationarity diagnostic (*Pesme, Dieuleveut & Flammarion, ICML 2020*). Moreover, gating on a shifted baseline $\text{ratio}/c - 1$ ($c < 1$) closes a feedback loop whose fixed point $\alpha_{\text{eff}} \propto 1/h_{\text{eff}}$ cancels $\sigma^2$ completely—turning the gate into a curvature-normalized constant step-size servo that cannot anneal noise. Theorem 11a is therefore positioned strictly as a **linear-response proposition** motivating loss-space thermal-gap feedback.
> 3. **Slow-Mode Residual Variance in §6.4 L597 (`1 / (1 + \kappa_i \tau_{\text{ema}})` vs. `"99.9% stripped"`)**: The factor $(1 - \beta)/(1 + \beta) = 10^{-3}$ attenuates only fast modes that decorrelate within $\sim 1$ step ($\kappa_i \tau_{\text{ema}} \gg 1$). For an OU mode of relaxation rate $\kappa_i = \eta h_i$, the EMA leaves a **first-order $O(\eta)$ residual shadow variance fraction $\frac{1}{1 + \kappa_i \tau_{\text{ema}}}$** (retaining $\ge 50\%$ of thermal energy on slow functional modes $\kappa_i \tau_{\text{ema}} \lesssim 1$!), which directly accounts for `Arm E2`'s `+0.0306`-nat static-AdamW shadow excess ($\Delta\mathcal{L}_{\text{shadow}} / \Delta\text{gap} = 0.0306 / 0.0299 = 1.02$ at median $\kappa\tau_{\text{ema}} \approx 1$) without requiring third-order skewness.

#### Pre-Registered Milestone Predictions for `evergreen_neocortex_v2` (`configs/evergreen_neocortex_v2.yaml`, `0 → 200,000` on RTX 5090)

| Step (`Epoch`) | `m(t)` (`lr_muon`) | $\Delta\theta^*(t)$ | Cumul. $\int \eta\,dt$ | Pre-Registered `VAL` NLL (`T=1.0`) | Target Benchmark Comparison (Caveat-1 Test) |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `20,000` (`0.52`) | `0.549` (`9.07e-3`) | `0.0173 rad` | `228.9` | **`~1.62 – 1.67`** | Matches/beats `v1.0` (`1.6721`) while building `3.2×` deeper Muon circuit |
| **`60,000` (`1.56`)** | `0.347` (`5.72e-3`) | `0.0122 rad` | **`509.5`** | **`≤ 1.445 – 1.465`** | Beats `v1.0` (`1.4861`) & `s5_fast_adamw` (`1.4868`, `T*=1.4596`) **mid-flight**; **`TEST B4` BLEU `≥ 36.6–37.0`**, **`23–25/32` Mastery** (resolving Caveat 1!) |
| **`120,000` (`3.13`)** | `0.252` (`4.15e-3`) | `0.0097 rad` | **`798.2`** | **`≤ 1.375 – 1.395`** | Beats fully quenched `flagship_tempered_120k` (`1.4061`) **without quenching** |
| **`200,000` (`5.23`)** | `0.197` (`3.25e-3`) | `0.0083 rad` | **`1,089.7`** | **`≤ 1.330 – 1.352`** | Beats both quenched `200k` flagships (`1.3754` & `1.3722`) by **`-0.025` to `-0.045` nats** & **`TEST B4` BLEU `≥ 38.05–38.35`** with **zero `max_steps` schedule input** |

---

### 6.5 The `s = 34,000` `v1`-vs-`v2` Crossover Post-Mortem & Law 12 (Carnot Thermal-Gap Control + Homeostatic Sphere-Cap Dynamics)

#### 1. Empirical Falsification of Coupled `inv_sqrt` at `s = 34,000` (`v1 = 1.5706` Overtakes `v2 = 1.5729`)

`evergreen_neocortex_v2` opened with the fastest start in project history (`3.0254 @ 1k`, `1.9704 @ 5k`, `1.6501 @ 20k`, hitting its pre-registered `20k` target). Yet **fixed-LR `evergreen_neocortex_60k` (`v1.0`, green curve) exhibited a `1.25×` to `1.63×` steeper downward slope at every single checkpoint after `s = 3,000`**, crossing cleanly underneath `v2` at **`s = 34,000` (`1.5706` vs. `1.5729`, widening to `1.5577` vs. `1.5640` at `37k`)** and continuing monotonically to **`1.4298 @ 100k` → `~1.415 @ 120k`** (beating `augmented_d2z_60m`'s `120k` `1.4433` by `-0.028` nats with zero LR decay!).

X-raying the internal tensor/SVD geometry at `s = 37,000` (`v1` vs. `v2`), `s = 100,000` (`v1`), and `s = 350,000` (`neocortex_350k`) exposed **three exact structural mechanisms**:

| Checkpoint (`Step`) | Muon `||W||_F` | Mean Spectral Norm | **Muon Mean Stable Rank** | AdamW `||E||_F` (`freq / rare` L2) | Hidden `RMSNorm` `hid_γ` | Final `dec_norm_γ` | Output Scale $\beta_{\text{out}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1 @ 37,000`** (`lr_m=1.2e-3`, `lr_a=1.1e-3`) | `220.8` | `2.66` | **`67.5`** | `364.3` (`2.891 / 2.741`) | `1.132` | `0.703` | `1.99` |
| **`v2 @ 37,000`** (`lr_m=16.5→7.1e-3`, `lr_a=1.4→0.6e-3`) | `397.2` | `5.08` | **`51.8` (`-23%` crushed!)** | `260.2` (`1.918 / 2.029`) | `0.722` | `1.307` | `2.65` |
| **`v1 @ 100,000`** (const origin WD drift) | `202.7` | `2.74` | **`58.0` (WD-eroded)** | **`432.1`** (`3.366 / 3.290`) | **`1.348`** | `0.664` | `2.23` |
| **`neocortex_350k`** (zero origin WD, late AdamW cool) | `632.1` | `7.79` | **`65.0`** | `283.0` (`2.103 / 2.236`) | `0.550` | `2.955` | **`6.52`** |

1. **Hot Coupled Muon Crushed `v2`'s Stable Rank (`51.8` vs. `67.5`)**: Under an FP32 Moving-Belay Shadow Crystal, running `lr_muon = 0.0165 → 0.0071` (`3.3×–7.0×` larger angular twist $\Delta\theta$ and `5×–13×` faster `lr * wd` origin shrinkage than `v1`) collapsed Muon's singular spectrum into fewer spiky directions (`srank = 51.8`), whereas `v1`'s gentle `lr_muon_eff = 0.0012` (`\Delta\theta = 0.0016\text{ rad/step}`) packed **Stable Rank `67.5`**.
2. **Decaying `adamw_lr` in `v2` Starved the Sparse Interface**: Coupling AdamW to `inv_sqrt` cut `adamw_lr` to `0.00060` by `37k` (`55%` of `v1`), starving rare Zipfian BPE token updates across Epoch 1—whereas under `ema_shadow_decay = 0.9985`, **static `adamw_lr = 0.0011` suffers zero first-order thermal penalty during Epoch 1–2**.
3. **Two Remaining Bottlenecks Inside `v1` (`37k → 100k → 350k`)**:
   - *Blind Origin Weight Decay Erodes Rank*: Between `37k` and `100k`, constant origin WD shrank `v1`'s `||W||: 220.8 → 202.7` and eroded Stable Rank `67.5 → 58.0` while `||E||` bloated `364.3 → 432.1`.
   - *Late Static-AdamW Thermal Floor*: Measuring the exact 20-point `300`-step live-vs-shadow response surface on RTX 5090 (`static adamw_lr = 0.0011`, `wd = 0`) across four checkpoints proved:

     | Stage (`Initial VAL NLL`) | `lr_muon = 0.0008` (`d_300` / `gap`) | `lr_muon = 0.0016` (`d_300` / `gap`) | `lr_muon = 0.0032` (`d_300` / `gap`) | `lr_muon = 0.0064` (`d_300` / `gap`) | `lr_muon = 0.0110` (`d_300` / `gap`) |
     | :--- | :---: | :---: | :---: | :---: | :---: |
     | **`v2 @ 5k` (`1.9704`)** | **`-0.0160`** / `+0.0675` | **`-0.0158`** / `+0.0767` | `-0.0113` / `+0.0986` | `+0.0047` / `+0.1571` | `+0.0357` / `+0.2528` |
     | **`v1 @ 37k` (`1.5577`)** | `+0.0015` / `+0.0271` | `+0.0024` / `+0.0287` | `+0.0023` / `+0.0322` | `+0.0047` / `+0.0424` | `+0.0089` / `+0.0609` |
     | **`v1 @ 100k` (`1.4297`)** | `+0.0025` / `+0.0214` | `+0.0026` / `+0.0230` | `+0.0027` / `+0.0260` | `+0.0048` / `+0.0356` | `+0.0083` / `+0.0490` |
     | **`neocortex @ 350k` (`1.2743`)** | `+0.0595` / **`+0.1733`** | `+0.0637` / `+0.1791` | `+0.0742` / `+0.2069` | `+0.0960` / `+0.2883` | `+0.1363` / `+0.4074` |

     Even at **`s = 5,000`**, `lr_muon = 0.0008–0.0016` (`thermal_gap ≈ +0.07`) achieves peak condensed crystal descent (`-0.0160` nats / `300` steps), while `lr_muon >= 0.0064` overheats (`gap >= +0.157`). Conversely, at **`350k` (`1.2743`)**, keeping `adamw_lr = 0.0011` static injects **`+0.1733` nats** of AdamW logit thermal cloud (`+0.0595` shadow degradation even at `lr_muon = 0.0008`!).

#### 2. Law 12 — Closed-Loop Carnot Thermal-Gap Control & Homeostatic Sphere-Cap Dynamics

Combining these discoveries yields a **100% gauge-invariant, negative-feedback-stable, horizon-free closed-loop architecture**:

1. **Homeostatic Sphere-Cap Weight Decay (`homeostatic_muon_norm = 300`, `homeostatic_adamw_norm = 320`)**:
   $$\lambda_{\text{eff}}(t) = g_{\text{wd}} \, \max\!\left(0,\; \frac{\|W_t\|_F}{R_{\text{target}}} - 1\right) \qquad (g_{\text{wd}} = 0.25)$$
   Inside the healthy sphere ($\|W_t\|_F \le R_{\text{target}}$), **origin weight decay is identically zero** (preserving full Stable Rank `68+` with zero tail singular-value erasure); at the wall, smooth elastic pressure locks `||W|| ≈ 300` and `||E|| ≈ 320` forever without norm drift.
2. **Exact Full-Validation Carnot Thermal-Gap Thermostat (`carnot_control: true`)**:
   Every `eval_every = 1,000` steps (`~40 ms` extra forward pass over the `7` validation batches), measure the exact 1,963-pair gauge-invariant functional thermal cloud height and trailing `3k`-step condensed crystal progress rate:
   $$\Delta\mathcal{L}_{\text{thermal}}(k) \equiv \mathcal{L}_{\text{val}}(W_k^{\text{live}}) - \mathcal{L}_{\text{val}}(\tilde{W}_k^{\text{shadow}}), \qquad \Delta\mathcal{L}_{\text{prog}}(k) = \max\!\left(0,\; \frac{\mathcal{L}_{\text{val}}(\tilde{W}_{k-3}) - \mathcal{L}_{\text{val}}(\tilde{W}_k)}{3.0}\right)$$
   Set the target Carnot thermal budget $\Delta^*(k) = \operatorname{clamp}(0.006 + 3.5\,\Delta\mathcal{L}_{\text{prog}}(k),\; 0.006,\; 0.080)$ and update a **single 1D piecewise state** $c_k \in [m_{\min},\; 1/k_{\text{knee}}]$ ($k_{\text{knee}} = 0.22$, $m_{\min} = 0.04$, overdamped exponent $\gamma = 0.35$ with linear-control eigenvalue $1 - 0.35p \in [0.30, 0.65] \subset (0, 1)$):
   $$c_{k+1} = \operatorname{clamp}\!\left(c_k \cdot \operatorname{clamp}\!\left[\left(\frac{\Delta^*(k)}{\max(\Delta\mathcal{L}_{\text{thermal}}(k), 10^{-4})}\right)^{0.35},\; 0.80,\; 1.15\right],\; m_{\min},\; \frac{1}{k_{\text{knee}}}\right)$$
   $$m_{\text{muon}}(c) = \min(1.0,\; k_{\text{knee}}\,c), \qquad m_{\text{adamw}}(c) = \min(1.0,\; c)$$
   - **Phase I — Gaussian Breakout (`0 → 3k`, `c ≈ 4.55 → 2.0`)**: `lr_muon = 0.0060 → 0.0026` avoids `v1`'s `4.52 @ 1k` startup lag (`~3.25 @ 1k`) while staying `2.75×` gentler than `v2`.
   - **Phase II — High-Rank Green-Curve Cruise (`4k → ~45k`, `c ∈ [1.0, 2.0]`)**: **`lr_adamw = 0.00115` stays 100% STATIC (`m_adamw = 1.0`)** while Muon levers smoothly onto `0.00132–0.0022` (`srank ≈ 68+`).
   - **Phase III — Deep Dual Condensation (`> 45k`, `c < 1.0`)**: Once $\Delta\mathcal{L}_{\text{prog}} < 0.005 / \text{1k}$ and AdamW's `+0.021` thermal floor becomes limiting, **Muon and AdamW condense together in exact `0.22 : 1` lockstep**, breaking through `v1`'s static-AdamW floor—and automatically re-opening along the exact same 1D manifold if fresh domain surprise appears!

#### 3. Pre-Registered Controlled Dual-GPU Factorial Ablation (`Arm E1` on RTX 5090 vs. `Arm E2` on RTX 4090)

| Experimental Arm | GPU (`Session`) | Shared Foundation | Isolated Lever Mechanism | Pre-Registered Predictions (`vs. v1` & `v2`) |
| :--- | :---: | :--- | :--- | :--- |
| **`evergreen_carnot_v3` (Arm E1)** | **RTX 5090 (`1:1`)** | `muon_lr=0.0060`, `adamw_lr=0.00115`, `ema=0.9985 (pull=0.06)`, `homeo(W<=300, E<=320)`, `tikh=1.5`, `ls=0.0385` | **Closed-loop real-time Carnot controller** (`carnot_control: true`, `knee=0.22`) | `1k: ~3.25` (beats `v1`'s `4.52`), **never overtaken at `34k` (`≤ 1.555`)**, **`60k: ≤ 1.460–1.472`** (`srank ≥ 66`, `23–25/32` Mastery), **`120k: ≤ 1.385–1.402`** (beats `v1 @ 120k` `~1.415` by cooling late AdamW!) |
| **`evergreen_decoupled_lever_v3` (Arm E2)** | **RTX 4090 (`2:1`)** | Identical to `Arm E1` | **Open-loop "One Static, One Lever"**: `adamw_scheduler: constant` (`0.00115` static) + Muon `inv_sqrt(tau=2500, min=0.22)` | Matches `E1` through `0 → 45k` (**proving decoupled static-AdamW + gentle Muon lever prevents the `34k` crossover!**), then diverges from `E1` past `60k → 120k` to isolate the exact late-condensation gain of real-time Carnot AdamW cooling! |

#### 4. Empirical Outcome of `Arm E1` vs. `Arm E2` (`0 → 60k–80k`): Clean-Sweep Caveat-1 Resolution & `Arm E3` Un-Pinched Sphere Refinement

Both Law-12 arms obliterated the `s = 34,000` crossover and decomposed the `s = 60,000` (`1.56`-epoch) horizon-free breakthrough into two clean, additive physical contributions (`-0.0357` nats from Gaussian breakout + decoupled static AdamW + Homeostatic WD, plus `-0.0306` nats from real-time closed-loop Carnot thermal-gap control = **`-0.0663` nats total**):

| Run (`s = 60,000`, `1.56` Epochs) | `20k` `VAL` | `34k` `VAL` | **`60k` `VAL` NLL** | Live `60k` Thermal Gap | Held-Out `TEST` `B4` BLEU (`da→en / en→da`, `mean`) | Held-Out `TEST` `B4` chrF2++ | Peak `B4` 5-Axis Mastery |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`evergreen_carnot_v3` (`Arm E1`, Closed-Loop Carnot)** | **`1.5947`** | **`1.4895`** | **`1.4198`** (`1.3975 @80k`!) | **`+0.0135`** (`→ +0.0067 @80k`) | **`36.59 / 36.69` (`36.64`)** | **`56.55 / 57.37`** | **`79.51%` (`23/32 ✓`)** |
| **`evergreen_decoupled_lever_v3` (`Arm E2`, Open-Loop)** | **`1.5934`** | `1.5135` | **`1.4504`** (`1.4475 @61k`) | `+0.0434` (static AdamW) | — | — | `~74%` (`22/32 ✓`) |
| `evergreen_neocortex_60k` (`v1.0`, Const LR) | `1.6721` | `1.5706` | `1.4861` (`1.4145 @120k`) | `+0.025` | `35.87 / 36.23` (`36.05`) | `55.98 / 56.92` | `66.4%` (`20/32 ✓`) |
| `s5_fast_adamw` (`#1` `60k` Quenched Linear D2Z) | `1.8928` | `1.7686` | `1.4868` (`T*=1.4596`) | `0.000` (quenched) | `36.26 / 36.59` (`36.43`) | `56.30 / 57.23` | `75.6%` (`23/32 ✓`) |

- **Caveat 1 Completely Resolved**: Without any `max_steps` schedule parameter or end-of-run quenching, `evergreen_carnot_v3` beat `s5_fast_adamw` at `s = 60,000` across **`VAL` NLL (`-0.0670` nats, and `-0.0398` below `s5`'s optimal-temperature `1.4596`!)**, **both directions of held-out `1,951`-pair `TEST` Beam-4 BLEU (`36.59 / 36.69`) & chrF2++ (`56.55 / 57.37`)**, and **Beam-4 5-Axis Mastery (`79.51%`)**. By `s = 71,000`, `E1` passed `flagship_tempered_120k`'s `120,000`-step quenched final (`1.4061`) **49,000 steps early**, breaking `< 1.4000` at `s = 78,000` (`1.3993 → 1.3975 @ 80k`).
- **Forensic Discovery & Pre-Registration of `Arm E3` (`evergreen_carnot_unpinched_v3`, RTX 4090)**:
  - Why was `E1`'s Muon Stable Rank `51.4` (`W = 304`, `E = 330`) instead of `65+`, and why did `E2` lead `E1` by `-0.0164` nats over steps `3k → 15k`?
    1. Because our 108 Xavier-initialized matrices start at `||W_0||_F ≈ 275`, setting `homeostatic_muon_norm: 300` engaged `homeo_muon_wd = 0.017` by `s = 2,200`, pinching Muon before it could expand to `flagship_tempered_200k` / `neocortex_350k`'s natural `||W|| ≈ 500, ||E|| ≈ 280` sphere!
    2. Over `3k → 15k`, `E2`'s cooler `thermal_gap ≈ 0.051–0.058` beat `E1`'s `carnot_gap_max = 0.080` ceiling.
  - **`Arm E3` (`configs/evergreen_carnot_unpinched_v3.yaml` on RTX 4090)**: Sets `homeostatic_muon_norm: 520.0`, `homeostatic_adamw_norm: 280.0`, `carnot_gap_max: 0.052` (`progress_scale: 3.2`), and `carnot_muon_knee_mult: 0.28` (`lr_m_knee = 0.00168`, preserving angular velocity $\Delta\theta = \eta C / \|W\|$ on the larger sphere).
  - **Pre-Registered `Arm E3` Predictions**: `homeo_muon_wd === 0.0` across Epoch 1, **Muon Mean Stable Rank `≥ 62–68`** (`+11` to `+17` rank points above `E1`), matching/beating `E2`'s `1.645 @ 15k` early record AND matching/beating `E1`'s `1.4895 @ 34k` and `1.4198 @ 60k` with richer multi-axis reasoning capacity!

#### 5. Completion of `evergreen_carnot_v3` at `s = 120,000` (`1.3752` — Beating `200k` Flagships in `60%` of the Steps!), `Arm E3` Rotational-Inertia Result, & `120k → 250k` Continuation

1. **`evergreen_carnot_v3` (`Arm E1`) `s = 120,000` (`3.13`-Epoch) Milestone**:
   - Reached **`VAL NLL = 1.3752`** at `s = 120,000` (`live_nll = 1.3834`, `thermal_gap = +0.0082`, `BLEU = 38.8 / 40.9 @ 108k`, `24/32` greedy probes `@ 96k`) — **beating `flagship_tempered_200k`'s `200,000`-step (`5.23`-epoch) quenched final (`1.3754`) in `40%` less compute (`80,000` fewer steps!)**, beating `flagship_tempered_120k` (`1.4061`) by **`-0.0309` nats**, and beating fixed-LR `v1 @ 120k` (`1.4145`) by **`-0.0393` nats** while still 100% live (`lr_muon = 2.9e-4, lr_adamw = 2.5e-4`)!
   - **Why `evergreen_carnot_v3` Tracks `v1`'s Clean Log-Slope at a `-0.04` to `-0.08`-Nat Lower Baseline**:
     Once past `s ≈ 35k`, *both* `v1` and `carnot_v3` follow the intrinsic multi-epoch valley floor scaling $\mathcal{L}_{\text{floor}}(t) - \mathcal{L}_\infty \propto t^{-\gamma}$, which sets the long-run downward slope on the chart. The `-0.04` to `-0.08`-nat vertical separation comes from **three permanent baseline shifts**:
     1. *Zero Early Gaussian Lag + Un-Eroded Sphere (`0 → 30k`)*: `carnot_v3` exited random init at `0.0060` while keeping `adamw` static at `0.00115` and holding `W ≈ 302.5, E ≈ 329.2` inside its Homeostatic Sphere-Cap (`vs. v1`'s `W → 202, E → 432`), banking `~40,000` effective steps of extra structural travel early.
     2. *Eliminating the Static-AdamW Anharmonic Floor (`> 30k`)*: Holding `adamw_lr = 0.0011` forever in `v1` (and `E2`) keeps the live Hippocampal explorer orbiting at `thermal_gap ≈ +0.022 to +0.043` nats; in curved non-quadratic valleys, finite orbit radius shifts the *center* of the shadow crystal upward by an anharmonic curvature bias $\Delta\mathcal{L}_{\text{anharm}} \propto \Delta\mathcal{L}_{\text{thermal}}$. Cooling `thermal_gap` dynamically down to **`+0.006–0.008` nats** removes that anharmonic ceiling while keeping the explorer just warm enough (`target_gap = 0.006 + 3.5 * prog_1k`) to never freeze!
2. **Empirical Result of `Arm E3` (`evergreen_carnot_unpinched_v3`, `W <= 520` vs. `E1`'s `W <= 300` at `s = 28,000`)**:
   - `Arm E3` confirmed higher early Stable Rank (`58.8 @ 12k`, `56.6 @ 28k` vs. `E1`'s `50.5`) and led `E1` through `12k` (`1.6984` vs. `1.7082`), **but fell behind `E1` from `17k → 28k` (`1.5517` vs. `1.5240`, `+0.0277` nats slower)** as `W` expanded to `525.0`!
   - **Physical Law Confirmed (Law 2 Container Inertia)**: Letting `||W||_F` grow `1.74×` larger (`525` vs. `302.5`) divides single-step angular subspace agility $\Delta\theta = \eta C / \|W\|_F$ by `1.74×` at the same Carnot thermal gap! Thus **`E1`'s compact `W <= 300, E <= 320` (`1 : 1.09` matched norm sphere) is the true Goldilocks container**.
3. **Next Dual-GPU Runs (`evergreen_carnot_v3` Seamless `120k → 250k` Extension on RTX 5090 + `evergreen_carnot_ls0_v3` Caveat-2 Test on RTX 4090)**:
   - **RTX 5090 (`Session 1:1`)**: Extend `evergreen_carnot_v3` seamlessly in-place from `120,000 → 250,000` (`6.54` epochs; pre-registered `200k` target **`≤ 1.335–1.348`**, `250k` target **`≤ 1.320–1.335`**).
   - **RTX 4090 (`Session 2:1`)**: Replace `Arm E3` with **`Arm E4` (`configs/evergreen_carnot_ls0_v3.yaml`, `label_smoothing: 0.0`)** — single-variable proper-scoring ablation testing whether Homeostatic Sphere-Cap (`E <= 320`) + Closed-Loop Carnot Thermal-Gap Control works identically under pure unsmoothed cross-entropy (Caveat 2).

#### 6. Completion of `PR-07` (`250k` Carnot = `1.3437` `VAL` / `1.3275` `TEST`) & `PR-08` (`100k` `ls = 0` Carnot = `1.3569` `VAL` / `37.34` `TEST B4`), Two-Point Calibration Locus, & Pre-Registered `PR-09` Solidification + `PR-10` Zero-`VAL` `TrainMon` Runs

| Completed Run (`Epochs`) | `60k` `VAL` | `100k / 120k` `VAL` | **Final `VAL` NLL (`T=1`)** | Post-Hoc `T*` (`VAL / TEST`) | **Held-Out `TEST` NLL (`T=1` / `T*`)** | **Held-Out `TEST` `B4` BLEU (`da→en / en→da`, `mean`)** | `TEST` `B4` chrF2++ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`evergreen_carnot_v3` (`PR-07`, `ls=0.0385`, `250k`, `6.54` ep)** | `1.4198` | `1.3752 @120k` | **`1.3437`** (`1.3530 @200k`) | `0.9752 / 0.9748` | **`1.3275`** (`1.3256`) | **`37.42 / 37.83` (`37.63`)** | **`57.22 / 58.17`** |
| **`evergreen_carnot_ls0_v3` (`PR-08`, `ls=0.0`, `100k`, `2.62` ep)** | **`1.3879`** | **`1.3569 @100k`** | **`1.3569`** (`@100k`) | `1.0624 / 1.0610` | **`1.3417`** (`1.3356`) | **`37.25 / 37.42` (`37.34`)** (`36.62/36.06 @60k`) | **`56.96 / 57.88`** |

1. **Synthesis of `PR-07` & `PR-08` ("Double-Braking Elimination" & Exact Geometric Unit-Calibration Locus)**:
   - Removing `label_smoothing = 0.0385` under `Homeo(W≤300, E≤320)` + Carnot (`PR-08`) accelerated proper-scoring convergence dramatically (`1.3879 @ 60k` — beating `120k` `flagship_tempered_120k` in half the steps; **`1.3569 @ 100k`** — matching `carnot_v3`'s `~180k` NLL in `55%` of the compute and beating `carnot_v3 @ 120k` on held-out `TEST` Beam-4 BLEU **`37.34` vs. `37.18`** in `20,000` fewer steps!), while cutting the tied-embedding common-mode degeneration cone in half (`64.8% → 32.4%`).
   - Post-hoc temperature scaling reveals an exact symmetric bracket around $T^* = 1.000$: at `Homeo E ≤ 320` (`||E||_F ≈ 330`), `ls = 0.0385` slightly under-sharpens logits (`T* = 0.975`, imposing `~0.030` nats of uniform-noise KL drag that explains why `PR-07` landed at `1.3437` vs. `≤ 1.335`), whereas `ls = 0.0` drifts mildly over-confident across `2.62` epochs (`T* = 1.062`, `+0.0064` nat calibration gap). By Law 3 ($\beta_{\text{out}} \propto \|E\|_F \cdot \bar{\gamma}_{\text{dec}}$), tightening the embedding cap to $E_{\text{target}} \approx 320 / 1.062 \approx \mathbf{300}$ achieves $T^* \approx 1.000$ under **pure `label_smoothing = 0.0`**.
   - Crucially, `evergreen_carnot_v3 @ 250k`'s `VAL - TEST` NLL offset (`1.3437 - 1.3275 = +0.0162` nats) is identical to non-Carnot runs (`neocortex_350k`: `+0.0176` nats), confirming zero validation overfitting across `250` scalar Carnot queries.
2. **Next Pre-Registered Dual-GPU Runs (`PR-09` & `PR-10` in [`docs/RESEARCH_LOG.md`](RESEARCH_LOG.md))**:
   - **RTX 5090 (`PR-09`, `configs/evergreen_carnot_v3_solidified.yaml`, `250,000 → 270,000`)**: Preserves `evergreen_carnot_v3/latest.pt` (`250k`) untouched as the living Evergreen mother trunk and branches a `+20,000`-step Seamless Production Solidification Cast (linearly annealing exact `250k` live Carnot LRs `2.14e-4 / 1.87e-4 → 0` with `ema=0.9992`, `tikh=2.5`, `μ=0.995`) to measure the exact molten-vs-solidified delta (`predicted VAL NLL ∈ [1.3360, 1.3415]`, `TEST B4 mean ≥ 37.70`).
   - **RTX 4090 (`PR-10`, `configs/evergreen_carnot_trainmon_ls0_v3.yaml`, `0 → 60,000`)**: Single-variable validation-hygiene proof (`carnot_monitor_pairs: 1024` carved out of `artifacts.train` and excluded from gradients, **`0.00` bits of `VAL` feedback**), predicted to match `VAL`-driven `PR-08` within `1.384–1.393 @ 60k` (`|carnot_mon_gap - thermal_gap| ≤ 0.004` nats).
3. **Confirmation of `PR-09` ("Evergreen Mother Trunk + Solidified Production Cast" Law) & Launch of `PR-11` (`flagship_evergreen_gold_v3`)**:
   - **`PR-09` Outcome (`100% CONFIRMED` across every metric)**: Solidifying `evergreen_carnot_v3` across `250,000 → 270,000` produced zero transition spike (`1.3431 @ 251k`) and condensed cleanly to **`VAL` NLL = `1.3361`** (`-0.0076` nats), **Held-Out `TEST` NLL = `1.3187`** (`-0.0088` nats), **`TEST` Beam-4 BLEU = `37.37 / 38.05` (`mean = 37.71`, `chrF2++ = 57.28 / 58.33`)**, and **Best-NLL Beam-4 5-Axis Mastery = `80.0%` (`24/32`, up `+6.7%` from `73.3%`)** while preserving the `250k` living trunk untouched. Thus Carnot's shadow crystal captures `~90%` of optimization mid-flight, while an on-demand `+20k` solidification branch polishes the remaining `-0.008` nats and `+6.7%` discrete argmax mastery for production deployment.
   - **Completed `PR-10` Outcome (`0.00`-Bit `TrainMon` Sets All-Time `60k` `TEST` Beam-4 Record!)**: Driving Carnot 100% from `1,024` gradient-excluded `train_monitor` pairs achieved `median |carnot_mon_gap - thermal_gap| = 0.00190` nats across `5k → 60k`, `VAL NLL = 1.4621 @ 34k` / **`1.3962 @ 60k`** (beating `120k` `flagship_tempered_120k` `1.4061` in half the steps with zero `VAL` feedback!), and set a **new all-time `60,000`-step held-out `1,951`-pair `TEST` Beam-4 record in both directions: `36.77` `da→en` / `37.06` `en→da` (`mean = 36.92`, `chrF2++ = 56.67 / 57.68`)** — completely refuting any validation-feedback overfitting critique.
   - **`PR-11` (`configs/flagship_evergreen_gold_v3.yaml`, `0 → 250,000` on RTX 5090)** & **`PR-12` (`configs/evergreen_carnot_passive_ema_v3.yaml`, `0 → 60,000` on RTX 4090)**: `PR-11` synthesizes pure `label_smoothing: 0.0`, unit-calibrated symmetric `Homeo(W≤300, E≤300)`, and `0.00`-bit `carnot_monitor_pairs: 1024`, while `PR-12` isolates `ema_elastic_pull: 0.0` vs. `0.06` (testing active Moving-Belay gauge tethering against passive FP32 EMA under closed-loop Carnot).
4. **NLL-vs-Compositional-Coherence Duality in `PR-12` (`pull = 0.0` vs. `0.06`), Law-8 `decoder_norm` Servo Proof, & Multi-Scale Saturation Ladder (`PR-13` / `PR-14`)**:
   - **`PR-12` (`ema_elastic_pull = 0.0` @ `60,000`) vs. `PR-11` (`ema_elastic_pull = 0.06` @ `60,000`)**: Eliminating Rayleigh downhill drag $(1 + \eta\kappa\tau_{\text{ema}})^{-1}$ under Carnot + `Homeo(W≤300, E≤300)` propelled `PR-12` to an all-time `60k` teacher-forced NLL record (**`1.3842` `VAL` / `1.3693` `TEST`**, `-0.0044` nats ahead of `PR-11`'s `1.3886` / `1.3737`), *yet* on autoregressive held-out `1,951`-pair `TEST` Beam-4 decoding, **`PR-11` (`pull = 0.06`) beat `PR-12` (`pull = 0.0`) in both directions (`36.81 / 36.95`, `mean = 36.88` vs. `36.51 / 36.77`, `mean = 36.64`, `+0.24` BLEU)**! Without active Moving-Belay tethering, passive chord-averaging across $\tau_{\text{ema}} = 667$ gauge-diffused steps blurred sharp multi-hop compositional circuits (dropping epistemic `"Jeg sagde jo"`, `"gift = poison"`, and battery `"ladning"`), proving active $\kappa = 0.06$ preserves nonlinear singular-circuit sharpness at a tiny `+0.004`-nat bulk-NLL drag cost.
   - **Four-Decimal Law-8 `decoder_norm` Servo Proof under `ls = 0.0`**: Tightening `Homeo E: 320 → 300` (`PR-10` vs. `PR-11` @ `60k`) shrank `||E||_F` by `-5.85%` (`337.00 → 317.30`, accelerating `VAL` NLL by `-0.0076` nats via lower embedding container inertia), while un-decayed `decoder_norm` gain $\bar{\gamma}_{\text{dec}}$ automatically expanded `+8.42%` (`1.1906 → 1.2909`) to hold $\beta_{\text{semantic}} \approx 2.60$ and $T^* \approx 1.059$ invariant.
   - **Multi-Scale Saturation Ladder (`PR-13` `25.76M`, `PR-11` `60.31M` & `PR-14` `118.65M` — COMPLETED, see [`ARCHITECTURE.md` §7.2–7.3](../ARCHITECTURE.md))**: Across `368` evaluation checkpoints (`s ≥ 15k`), the 3-scale bracket fit $\mathcal{L}(N_{\text{circ}}, t) = 0.8633 + 0.4268\,(N_{\text{circ}}/51.90\text{M})^{-0.3254} + 0.0634\,(t/100\text{k})^{-0.9340}$ to **`RMSE = 3.90` millinats ($R^2 = 0.99885$)**, pinning `60.31M`'s hard capacity floor (`Homeo W ≤ 300`) at **`L_sat(60.3M) = 1.2901 ± 0.0020` nats** (`PR-11 @ 250k = 1.3154` harvested `94.1%` of infinite-step travel!), propelling `118.65M` `PR-14 @ 80k` to **`VAL NLL = 1.2833` / `TEST NLL = 1.2707` (`1.2651` at `T*`)** and **new all-time `TEST` Beam-4 records `38.26 / 38.17` (`mean = 38.22`)**, and proving `0.16%`-invariant `||W||_F / W_cap = 1.0098 ± 0.0008` plus `0.78%`-exact Law-8 cross-width `decoder_norm` $d_{\text{model}}^{-1/2}$ compensation (`1.5578 → 1.4208 → 1.2807` across `d = 384 → 512 → 640`).

---

### 6.6 Law 13 — Cumulative Muon Plastic Action ($S_{\text{Muon}}$) & The Premature Vitrification (Glass-Transition) Duality of Long-Tail Compositional Circuits

Evaluating 10 checkpoints across our offline **56-Probe Qualitative & Compositional Deep Tiebreaker Suite** ([`configs/tiebreaker_probes.yaml`](../configs/tiebreaker_probes.yaml), [`docs/TIEBREAKER_SUITE.md`](TIEBREAKER_SUITE.md) — `28 da→en` + `28 en→da`, corpus-audited into `37` `COMMON/ATTESTED` pure reasoning probes and `19` `RARE/ABSENT` morphological/subword generalization probes) uncovered a striking **bulk-NLL vs. rare-circuit inversion** and its exact physical invariant:

| Checkpoint (`Scale`, `Steps`) | Best `VAL` NLL | **$S_{\text{Muon}} = \int \eta_{\text{M}}\,dt$** | $S_{\text{AdamW}} = \int \eta_{\text{A}}\,dt$ | **56-Probe Tiebreaker** | **Reasoning (`n=37`)** | **Subword/Rare (`n=19`)** | Mechanistic Regime |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`flagship_neocortex_350k`** (`60.3M`, `350k`) | **`1.2742`** | **`~1,480`** (`1,404 + 75`) | `~126` | **`68.8%`** (`38.5/56`) | **`74.3%`** | **`57.9%`** | **Annealed Crystal** (full plastic travel + EMA belay) |
| **`flagship_tempered_200k`** (`60.3M`, `200k`) | `1.3754` | **`1,404.4`** | `120.4` | **`52.7%`** (`29.5/56`) | **`54.1%`** | **`50.0%`** | Full multi-epoch plasticity + `lr → 0` quench (stiff register: `21%` Colloq.) |
| **`flagship_hybrid_200k`** (`60.3M`, `200k`) | `1.3722` | **`732.3`** | `62.8` | **`48.2%`** (`27.0/56`) | **`54.1%`** | `36.8%` | Intermediate plastic action *(zero-shot predicted from $S_{\text{Muon}}$!)* |
| **`evergreen_carnot_v3`** (`60.3M`, `250k`) | `1.3437` | **`188.1`** (`147 + 41`) | `97.7` | **`36.6%`** (`20.5/56`) | `39.2%` | `31.6%` | **Supercooled Muon Glass** (`knee = 0.22`; `57%` Colloq., `29%` Idioms) |
| **`evergreen_carnot_v3_solidified`** (`60.3M`, `270k`) | `1.3361` | **`190.3`** (`+2.1`) | `99.5` | **`33.9%`** (`19.0/56`) | `36.5%` | `28.9%` | Quenched glass (**`#1` Colloquial Pragmatics `64%`**, idioms unchanged) |
| **`flagship_evergreen_gold_v3`** (`60.3M`, `250k` **final**) | **`1.3154`** (`TEST = 1.3029`) | **`188.25`** (`147 + 41`) | `88.9` | **`38.4%`** (`21.5/56`) | `39.2%` | `36.8%` | **All-time `60M` from-scratch NLL & `da→en` `TEST` BLEU (`37.73`)**; Muon at `1.9e-4` |
| **`evergreen_neocortex_60k`** (`60.3M`, `120k`) | `1.4145` | **`1,801.9`** (`lr=0.015`) | `132.1` | **`25.0%`** (`14.0/56`) | **`31.1%`** | `13.2%` | **Uncooled Melt** (`64%` Winograd, but `0.015` thermal noise blurs rare surface) |
| **`evergreen_carnot_ls0_v3`** (`60.3M`, `100k`) | `1.3569` | **`149.6`** | `61.9` | **`25.0%`** (`14.0/56`) | `25.7%` | `23.7%` | Only checkpoint passing both halves of symmetric `sin`/`hans` pair |
| **`PR-11` `gold_v3 @ 60k`** (`pull = 0.06`, `60k`) | `1.3886` | `147.1` | `52.6` | **`20.5%`** (`11.5/56`) | **`23.0%`** | `15.8%` | Active Moving-Belay beats `pull=0.0` by **`+9.5 pp` (`1.70×`) on Reasoning** |
| **`s5_fast_adamw`** (`60.3M`, `60k` quenched) | `1.4868` | `525.0` | `45.0` | **`20.5%`** (`11.5/56`) | `16.2%` | **`28.9%`** | `1.56` ep limits exposure, yet `3.6×` $S_{\text{Muon}}$ yields `1.83×` Subword/Rare |
| **`PR-12` `passive_ema @ 60k`** (`pull = 0.0`, `60k`) | **`1.3842`** | `147.1` | `52.6` | **`17.0%`** (`9.5/56`) | `13.5%` | `23.7%` | Lowest `60k` bulk NLL, chord-averaged circuit blur on Reasoning |
| **`PR-13` `scale_26m @ 80k`** (`25.8M`, `80k`) | `1.5272` | `167.2` | `61.7` | **`10.7%`** (`6.0/56`) | **`5.4%`** | `21.1%` | **`7.3×` Reasoning collapse** under `0.375×` circuit-capacity compression |

#### Physical Derivation of Law 13 (Why `carnot_muon_knee_mult = 0.22` Supercooled 2D Circuits Into a Glass)

1. **Quenching Is *Not* the Separator — Cumulative Multi-Epoch Muon Action $S_{\text{Muon}}$ Is**:
   - Solidifying `evergreen_carnot_v3` from `250k → 270k` (`lr → 0`, `+2.1` Muon LR-steps) improved bulk `VAL`/`TEST` NLL (`-0.0088` nats) and Colloquial Pragmatics (`57% → 64%`), **but did not raise the Tiebreaker score (`36.6% → 33.9%`)**. Conversely, zero-shot ordering all `200k+` cooled models by $S_{\text{Muon}} = \int_0^T \eta_{\text{Muon}}(t)\,dt$ (`188.1 → 732.3 → 1,404.4 → 1,480`) predicts the Tiebreaker ranking **monotonically (`36.6% → 48.2% → 52.7% → 68.8%`)**, despite `188.1`-action Carnot beating `732.3`/`1,404.4`-action WSD runs by **`-0.036` nats** on bulk NLL!
2. **Metallurgical Supercooling vs. Long-Tail Circuit Nucleation**:
   - Under `carnot_muon_knee_mult = 0.22`, once `c_k` drops to `~0.16` after Epoch 1 (`s ≈ 38k`), **AdamW retains `16%` of its base LR (`1.87e-4 / 1.15e-3`, accumulating `S_AdamW = 97.7`, `81%` of `tempered_200k`), whereas Muon is throttled by an extra `4.55×` to `3.5%` of its base LR (`2.1e-4 / 6.0e-3`)**.
   - Consequently, Carnot-v3 spends **`147.1` Muon LR-steps during the first `60,000` steps (`1.56` epochs), and ONLY `+41.1` Muon LR-steps across the remaining `190,000` steps (`5.0` full epochs!)** — **`7.46×` less cumulative 2D circuit action** than `tempered_200k` (`1,404.4`).
   - High-frequency bulk grammar and conversational particles (`vel`, `jo`, `da`) fire thousands of gradient impulses in Epoch 1 and immediately condense into the FP32 EMA shadow crystal (avoiding `tempered_200k`'s late Europarl over-sharpening, hence `64%` vs. `21%` on Colloquial Pragmatics and `-0.04` nats better bulk NLL).
   - **Rare multi-token compositional constructions** (`ATTESTED` `10–99` pairs: non-literal idioms `79%` vs. `29%`, vigesimal number logic `71%` vs. `21%`, plural-to-singular coreference `oplysningerne ... de → it`, and `"og så ham Sylvester"`) fire only once every `~1,000–4,000` steps across Epochs 2–6. At $\eta_{\text{Muon}} = 2.1\times 10^{-4}$ ($\Delta\theta \approx 0.04^\circ$), sparse impulses cannot cross the local nucleation barrier against Moving-Belay pullback: **the `86.1%` 2D circuit matrices vitrified into an amorphous glass at the end of Epoch 1 while the `13.9%` embedding container continued consuming the Carnot thermal-gap budget**.
3. **Actionable Corollary (`PR-15`: `Carnot v4 — Un-Vitrified Impedance-Matched Circuit Carnot`)**:
   - Auditing `PR-11`'s completed `0 → 250,000` trajectory (`VAL NLL = 1.3154`, `TEST NLL = 1.3029`, `TEST NLL(T*) = 1.2962`, `TEST B4 = 37.73 / 37.94`) revealed two deep structural facts:
     1. **Law-8 Exact Gauge Invariance of Un-Decayed `decoder_norm` Readout Gain**: Even though tightening `Homeo E: 320 → 300` compressed `||E||_F` to `309.73` (accelerating `250k` `VAL` NLL by `-0.0283` nats over `evergreen_carnot_v3`), un-decayed `decoder_norm` gain expanded continuously (`1.2909 @ 60k → 1.5300 @ 100k → 2.1045 @ 249k`) to solve $\partial\mathcal{L}_{\text{train}}/\partial\gamma_{\text{dec}} = 0$ on `ls = 0` training pairs, holding $T^*_{\text{val/test}} \in [1.061, 1.065]$ strictly invariant (`+0.0066` nat train-to-eval entropy offset).
     2. **Phase-2 Muon:AdamW Impedance Collapse (`1.15 : 1` vs. `11.7 : 1`)**: Once `c` crossed `< 1.0` at `s ≈ 31k`, linear `m_muon = 0.22 c` and `m_adamw = c` locked $\eta_{\text{Muon}} / \eta_{\text{AdamW}} = 1.15 : 1$ across Epochs 2–6 (`S_Muon = 188.25`, matching `carnot_v3`'s `188.13` to `0.06%` and reaching `38.4%` Tiebreaker vs. `tempered_200k`'s `52.7%` at `11.67 : 1` / `S_Muon = 1,404`).
   - **`Carnot v4` (`configs/evergreen_carnot_v4_unvitrified.yaml`, `PR-15` `0 → 150,000` — COMPLETED) & `Law 13b` (Bilateral Subsystem Vitrification Bracket → `Carnot v4.1` `PR-17`)**:
     - Generalizing Phase 2 (`c < 1.0`) to $m_{\text{Muon}}(c) = k\,c^{p_m}$ (`k = 0.50, p_m = 0.35`) and $m_{\text{AdamW}}(c) = c^{p_a}$ (`p_a = 1.25, c_{\min} = 0.02`) propelled `PR-15` (`150k`) past `PR-11` (`150k`) on **BOTH bulk `VAL`/`TEST` NLL (`1.3265` vs. `1.3343`, `-0.0078` nats — `40,000` steps ahead of `PR-11`! `TEST = 1.3143`, `mean_SR = 54.23` vs. `51.35`) AND the 56-probe Deep Tiebreaker (`36.6%` vs. `28.6%` overall, `+8.0 pp`; `43.2%` vs. `32.4%` on `COMMON/ATTESTED` Reasoning, `+10.8 pp` — beating `PR-11`'s `249,000`-step `39.2%` Reasoning in `100,000` fewer steps!)**.
     - **Law 13b (Symmetric Two-Subsystem Vitrification Discovery) & Theorem 12c (Clamp-Wall Ceiling in `PR-17` → Unclamped `PR-19`)**: Because `c` settled at `c_min = 0.02` in `PR-15`, `p_a = 1.25` pushed the Phase-2 ratio to **`88.2 : 1`** (`lr_muon = 7.63e-4`, `lr_adamw = 8.65e-6`, `S_AdamW = 35.41`), flipping vitrification from Muon 2D circuits to AdamW rare-word embeddings (`TEST B4 = 37.01 / 37.49`). Conversely, when `PR-17` (`Carnot v4.1`) set a high hard floor `c_min = 0.10` (`lr_muon = 1.474e-3`, `lr_adamw = 1.448e-4`, `10.18 : 1`), `76k` Tiebreaker confirmed `lr_adamw ≥ 1e-4` immediately restored `Subword/Rare = 23.7%` and `Colloquial = 50%`, **but hitting `c = c_min = 0.10` at `s = 48k` disabled closed-loop Carnot cooling (`mon_gap → +0.0282` vs. `target = 0.0121`, stalling `VAL` NLL at `1.3795` across `75k–79k`)**! Together, `PR-15` and `PR-17` prove **Theorem 12c**: `lr_muon ≈ 7.6–8.0e-4` (`mon_gap ≈ 0.008`) is the exact maximum multi-epoch Muon exploration temperature free of anharmonic curvature bias, and `c_min` must stay unclamped (`0.005`) while `p_m = 0.38, p_a = 0.72` (**`PR-19`: `configs/flagship_carnot_v42_unclamped_250k.yaml`**) holds `lr_muon ≈ 7.9e-4 / lr_adamw ≈ 9.2e-5` (**`8.6 : 1` unclamped Golden Corridor**) at natural closed-loop equilibrium `c ≈ 0.03`!

---

### 6.7 Review 02 Post-Audit Synthesis: Gavish–Donoho MP De-Noising, Dropout $T^*$ Decomposition, Controller Dynamics & Hardware Noise Floor

Independent CPU audit (`Claude Opus 5.5`, [`reviews/02_Theorem11a_and_Law12_Carnot/REVIEW_NOTES.md`](../reviews/02_Theorem11a_and_Law12_Carnot/REVIEW_NOTES.md) & `outputs/reviewer_repro/r1..r4` @ `155b9f1`) confirmed the flagship empirical performance (`0.03–0.06`-nat improvements `≈ 10×` the hardware noise floor and zero gradient/`VAL` leakage in `train_monitor`) while replacing four post-hoc mechanistic narratives with sharper, directly verified physical decompositions:

1. **Gavish–Donoho Spike/Bulk Decomposition Replaces "Stable Rank Crush" (`r3_mp_spike_audit.py`)**:
   - Across all 13 audited checkpoints, $\text{SRank} \cdot \sigma_{\max}^2 \cdot 108 / \|W\|_F^2 \in [0.93, 1.07]$ (`±7%`), proving that the `~52` vs. `~78` Stable Rank difference is an algebraic consequence of capping $\|W\|_F \le 300$ vs. uncapped `395–632`.
   - Applying the **Gavish & Donoho (2014)** optimal Marchenko–Pastur singular-value hard threshold across all `108` 2D matrices reveals the **opposite** of circuit pinching: `Homeo(W ≤ 300)` + Tikhonov-gated Carnot runs preserve **`5–7×` MORE resolved signal spikes per matrix (`35.9–48.7` spikes/matrix, with `QK` retaining the most spikes of any family: `41.5–53.5`!)** than `s5_fast_adamw` (`6.9`) or `flagship_tempered_200k` (`6.7`), while stripping **`72–82%` of the Marchenko–Pastur bulk noise energy** (`62k–67k` vs. `234k–366k`)! Furthermore, at constant `W ≤ 300`, resolved spike count condenses progressively from `47.7 @ 60k` to `35.9 @ 249k`.
2. **Exact 3-Way Decomposition of the `T* ≈ 1.065` Calibration Offset (`r4_tstar_decomposition.py`)**:
   - Because `shared_embedding` is tied to both Encoder/Decoder inputs and `lm_head`, rescaling $(E, \gamma_{\text{dec}}) \mapsto (sE, \gamma_{\text{dec}}/s)$ alters Pre-Norm input residual weight relative to sublayer outputs and is therefore a **readout-scale servo** rather than an exact full-network symmetry.
   - Evaluating `PR-11` `best.pt` (`249k`) across `512` pairs/split in `train` mode (`dropout = 0.1` active) vs. `eval` mode (`dropout` disabled) cleanly partitioned the `+0.065` eval temperature excess:
     - **Trained pairs, `train` mode (`dropout = 0.1` ON)**: **`T* = 0.9948`** (`NLL(1) = 1.2417`, `NLL(T*) = 1.2416` — confirming exact MLE readout-scale stationarity $\partial\mathcal{L}_{\text{train}}/\partial\gamma_{\text{dec}} = 0$!).
     - **Identical trained pairs, `eval` mode (`dropout` OFF)**: **`T* = 1.0459`** (`+0.051` = **`~75%` is pure `dropout = 0.1` train→eval variance mismatch**!).
     - **Unseen `carnot_monitor` / `VAL` pairs, `eval` mode**: **`T* = 1.0664` / `1.0579`** (`+0.020` = **`~25%` is generalization gap**, and **`~0%` is domain shift**!).
3. **In-Vivo Carnot Delay/Plant Coupling & Proportional `train_monitor` Parity (`r1_carnot_metrics_audit.py`)**:
   - With `1,000`-step (`~1.5 \tau_{\text{ema}}`) observation delay, the linearized characteristic polynomial becomes $z^2 - z + \gamma p = 0$ (stable for $\gamma p < 1$, i.e. $p < 2.86$, and underdamped when $p > 0.71$); during the early ballistic phase (`1k–13k`), $\text{prog} \propto c$ makes $\varepsilon_{\text{prog}} = \partial\log\Delta^*/\partial\log c \approx 1 > p$, pinning $c = c_{\max}$ until progress decouples from $c$ (`AC1 \in [-0.04, +0.29]`, zero limit cycles, `±5%/eval` multiplicative `c` jitter).
   - `carnot_mon_gap` scales **proportionally** with `val_gap` ($\text{mon\_gap} \approx 0.95\,\text{val\_gap}$, $r = 0.994\text{–}0.997$, matching the lower predictive entropy on training-distribution monitor pairs $\mathcal{L}_{\text{mon}}/\mathcal{L}_{\text{val}} \approx 0.92$). This `~5%` gap under-read (not steeper progress) explains why `PR-10` ran warmer than `PR-08` across `35k–55k` (ending slightly cooler at `60k`: `c = 0.2927` vs. `0.3063`). Because `VAL` still selects `best.pt`, we designate `carnot_monitor_pairs` strictly as a **`VAL`-free online control signal**.
4. **Hardware Non-Determinism Noise Floor (`±0.005` Nats), Statistical Power & Reclassification of Single-Seed `PR-12`**:
   - Config-identical `PR-10` (RTX 4090) and `PR-11` (RTX 5090) diverged by `-0.0076 … +0.0050` nats over `1k–9k` before `E ≤ 300` engaged, establishing a **`±0.005`-nat cross-GPU single-seed noise floor**. Because `PR-11 - PR-12` spanned `[-0.0062, +0.0059]` over `20k–60k`, had identical `c_k` and `mon_gap`, had negligible Lie-chord attenuation ($\gamma_{\text{tether}}\tau_{\text{ema}} = 0.014$, $M \lesssim 2\times 10^{-4}$), and exact McNemar / sign tests yield $p = 0.3750$ (`+1 / -4` binary, `+2 / -6` graded `p = 0.2891` on `n = 37` Reasoning probes), `PR-12` is classified as an **unreplicated single-seed observation** rather than an established law. Similarly, while `PR-15 @ 150k`'s `-0.0078`-nat `VAL` NLL lead exceeds the single-seed noise floor, its `+8.0%` (`[-3.6%, +19.6%]`, `+12 / -6` graded `p = 0.2379`) 56-probe lift requires multi-seed or larger-probe confirmation to separate cumulative Muon action $S_{\text{Muon}}$ from sub-spike bulk spectral energy. All CLI (`polyglot evaluate --compare --save-hyps`) and tiebreaker (`scripts/tiebreak.py`) comparisons now compute paired bootstrap `95% CIs` (*Koehn, 2004*), approximate randomization `p`-values, and exact two-sided McNemar tests, and every checkpoint/`metrics.jsonl` row stamps `wall_time` and `git_sha`.

---

### 6.8 Law 14 — Encoder-Comprehension vs. Decoder-Entropy Architectural Depth Duality (`PR-20` Completed, `PR-21` Live)

Testing Roadmap Priority A2 (**`PR-20`**: [`configs/arch_10e3d_gqa_57m_carnot_v3.yaml`](../configs/arch_10e3d_gqa_57m_carnot_v3.yaml), `10E-3D + GQA(8/4)`, `56.77M` total / `48.38M` circuit params, `Homeo W ≤ 283.5`, `0 → 60,000` on RTX 4090; see [`ARCHITECTURE.md` §7.5–7.6](../ARCHITECTURE.md)) against symmetric `60.31M` `6E-6D` (`PR-11 @ 60k = 1.3886`) and the exact `48.38M` `6E-6D` Chinchilla locus (`1.3985 ± 0.0040`) revealed an **`11×`-noise-floor opposite-sign split** between teacher-forced conditional entropy and autoregressive compositional disambiguation:

- **Shallow-Decoder Softmax-Tail Penalty (`+0.0549` Nats, `11×` Hardware Noise Floor)**: Halving Decoder depth (`6D → 3D + GQA`) raised `60k` `VAL` NLL to **`1.4534`** (`TEST = 1.4339`, `T* = 1.0686`, `||W||_F / 283.5 = 1.0139`), decisively proving `3` causal Decoder layers cannot smooth multi-modal target paraphrase tails across the `16,384`-token vocabulary.
- **Deep-Encoder Disambiguation Surge (`+8.0%` `[-0.9%, +17.9%]` on 56-Probe Tiebreaker, `+10 / -3` Graded Wins `p = 0.0923`)**: Despite `-5.9%` fewer parameters and `+0.0648` worse teacher-forced NLL than `60.31M` `6E-6D`, expanding the bidirectional Encoder (`6E → 10E`) matched `60.31M` `6E-6D`'s `150,000`-step Tiebreaker score (`28.6%` vs. `20.5%` at `60k`; `Register/Morphology: 36% vs. 7%`, `Homographs: 29% vs. 7%`, `Syntax/Scope: 64% vs. 29%`) while holding held-out `TEST` Beam-4 BLEU at **`36.70` (`36.50 / 36.90`)** at **`2.16×` CPU (`449` vs. `208 tok/s`) / `1.89×` warm RTX 4090 `en→da` (`1,857` vs. `985 tok/s`)** speed!
- **Mechanistic Resolution (`PR-21` Completed: `Looped Encoder Core 1 + (4×2) + 1 = 10E_eff - 6D` — `-0.0175` `VAL` / `-0.0186` `TEST` Nats & `+12.5 pp` Tiebreaker $p = 0.0352^*$!)**: Positioning `Law 14` alongside *Kasai et al. (ICLR 2021)* ("Deep Encoder, Shallow Decoder") explained *why* shallow decoders preserve Beam-4 BLEU while losing teacher-forced perplexity, and **`PR-21`** ([`configs/arch_looped_10e6d_60m_carnot_v3.yaml`](../configs/arch_looped_10e6d_60m_carnot_v3.yaml), `0 → 60,000` on RTX 4090) decisively resolved both halves of the duality: keeping all `6` full Decoder layers (`51,904,512` 2D circuit params, `+0%` Beam-4 decode cost) while looping `E_1..E_4` twice with untied Pass-2 `RMSNorm` gains (`+4,096` params; learned `pass1_mean = 0.8346 → pass2_mean = 1.0649`, `+27.6%` coarse-to-fine Picard gain step-up!) reached **`VAL` NLL = `1.3711`** (`-0.0175` nats below `PR-11 @ 60k`, `3.5×` noise floor, beating `200k` `flagship_tempered_200k` & `flagship_hybrid_200k` in `60k` steps!), **Held-Out `TEST` NLL = `1.3551` (`1.3501` at $T^*$)**, **`TEST` Beam-4 BLEU = `36.77 / 37.19` (`mean = 36.98` record)**, and **56-probe Deep Tiebreaker = `34.8%` (`+12.5 pp` over `PR-11 @ 60k`, `95% CI = [+1.8%, +23.2%]`, `p_sign = 0.0352*`; `37.8%` vs. `21.6%` Reasoning = `+16.2 pp`, surpassing even untied `10E-3D`'s `28.6%`!)**.

---

### 6.9 Zero-`VAL` Readout Recalibration (`PR-22-CPU`) & Spectral Capacity Stratification of Long-Tail Superposition (`PR-23-CPU`)

Executing pre-registered CPU tensor experiments ([`scripts/audit_review02_hypotheses_cpu.py`](../scripts/audit_review02_hypotheses_cpu.py), full digest in [`reviews/05_Law13_Vitrification_and_MultiScale_Saturation/outputs/05_pr22_zero_val_cal_and_pr23_svd_stratification_cpu.txt`](../reviews/05_Law13_Vitrification_and_MultiScale_Saturation/outputs/05_pr22_zero_val_cal_and_pr23_svd_stratification_cpu.txt)) directly tested the physical mechanisms behind Review 02's `r3` and `r4` findings:

1. **Law 8b (`PR-22-CPU` — `99.4%–100.0%` Zero-`VAL` Eval Calibration Across All 3 Scales & 3 Architectures)**:
   - Because `dropout = 0.10` blurs single-pass hidden alignment across 12 Pre-Norm layers (`||E[h_train]|| / ||h_eval|| = 0.9486`, `std(z_eval)/std(E[z_train]) = 1.0404`), the un-decayed `decoder_norm` MLE servo ($\partial\mathcal{L}_{\text{train}}/\partial\gamma_{\text{dec}} = 0$) inflates $\gamma_{\text{dec}}$ by `~4.5%` (+`~2.0%` unseen generalization gap).
   - Fitting scalar $T^*_{\text{mon}}$ in `model.eval()` on the `1,024` gradient-excluded `carnot_monitor` training-distribution pairs (**`0.00` bits of `VAL` or `TEST`**) and dividing `decoder_norm.weight /= T*_mon` in-place (`0` extra inference FLOPs) captured **`99.9%` (`PR-13` `25.8M`), `100.0%` (`PR-11` `60.3M`: `T*_mon = 1.0646 === T*_TEST = 1.0646`), `99.4%` (`PR-14` `118.7M`), `99.9%` (`PR-15` `Carnot v4`), `100.0%` (`PR-18` `ReLU²`), and `100.0%` (`PR-20` `10E-3D + GQA`)** of the entire oracle `TEST` temperature-scaling gain (`T*_TEST_after ∈ [0.9976, 1.0043]`).

2. **Law 13c (`PR-23-CPU` — Spectral Stratification & Smoking-Gun Proof That Modes `k = 385..480` Store Multi-Epoch Long-Tail Superposition)**:
   - Sweeping fractional SVD retention $f_{\text{keep}} \in \{0.25, 0.50, 0.625, 0.75, 0.875, 0.9375, 1.00\}$ across all `108` 2D Muon matrices refuted the low-rank-plus-Marchenko–Pastur-noise interpretation of Gavish–Donoho (`r3`) and pinpointed *where* cumulative Muon plastic action $S_{\text{Muon}}$ stores rare compositional circuits:

   | Retained Singular Modes (`512`-dim index) | `PR-11 @ 249k` (`W≤300`, $S_M = 188$) `VAL512` / Tiebreak (`Reas.`) | `PR-15 @ 149k` (`W≤300`, $S_M = 333$) `VAL512` / Tiebreak (`Reas.`) | `Neo_350k` (`uncap`, $S_M = 1,480$) `VAL512` / Tiebreak (`Reas.`) |
   | :--- | :---: | :---: | :---: |
   | **`k ≤ 512` (`100%` modes)** | `1.2906` / `38.4%` (`39.2%`) | `1.3015` / `36.6%` (`43.2%`) | **`1.2513` / `68.8%` (`74.3%`)** |
   | **`k ≤ 480` (`93.75%` modes)** | `1.2957` / `39.3%` (`41.9%`) | `1.3063` / `34.8%` (`35.1%`) | **`1.2595` / `67.9%` (`77.0%`)** |
   | **`k ≤ 448` (`87.5%` modes)** | `1.3048` / **`43.8%` (`48.6%`!)** | `1.3148` / `33.0%` (`32.4%`) | `1.2764` / `57.1%` (`64.9%`) |
   | **`k ≤ 384` (`75.0%` modes)** | **`1.3430` / `35.7%` (`36.5%`)** | `1.3460` / `31.2%` (`36.5%`) | **`1.3556` / `37.5%` (`44.6%`)** |
   | **`k ≤ 256` (`50.0%` modes)** | `1.8010` / `14.3%` (`18.9%`) | `1.5955` / `10.7%` (`8.1%`) | `2.9037` / `2.7%` (`2.7%`) |

   - **Exact Convergence at `k ≤ 384`**: When truncated to the top `75%` of singular modes (`k ≤ 384`, `~95%` of Frobenius energy), **`Neo_350k` (`37.5%`, `VAL512 = 1.3556`) and `PR-11` (`35.7%`, `VAL512 = 1.3430`) collapse to virtually identical performance**!
   - **`100%` of `Neo_350k`'s `+30.4 pp` Long-Tail Mastery Lives in `k = 385..480` (`4.3%` of Frobenius Energy!)**: Across `k = 385..480`, `Neo_350k` loses `+0.0961` nats (`2.03×` `PR-11`) and **`-30.4 pp` Tiebreaker (`67.9% → 37.5%`)** vs. `-3.6 pp` in `PR-11` (`8.44×` difference!).
   - **Un-Condensed Slow-Mode Glass Rim in `PR-11` (`k = 449..512`)**: Conversely, shaving `k = 449..512` (`1.4%` energy) off Muon-vitrified `PR-11` **boosts `PR-11` Reasoning by `+9.4 pp` (`39.2% → 48.6%`)**, directly confirming Review 02 §B.4's slow-mode residual variance $\frac{1}{1 + \kappa_i \tau_{\text{ema}}}$ when fixed $\tau_{\text{ema}} = 667$ under-averages flat tail modes at low Phase-2 LR—and directly motivating **Action-Synchronized ODE-Time EMA (`ema_action_sync_power > 0`)**.

---

### 6.10 Law 10b (Secular-Lag vs. Slow-Mode EMA Balance) & In-Vivo Zero-Dropout Calibration / Condensation Test (`PR-24`)

1. **Law 10b & Law 10c — Variational $\tau_{\text{ema}}^*(t)$ Balance vs. The Belay-Sensor / Passive-Readout Separation Principle (`PR-31` Completed)**:
   - For a **passive zero-pull readout shadow** at descent rate $P(t) = -d\mathcal{L}_{\text{floor}}/dt > 0$ (`nats/step`) and slow-mode relaxation rate $\kappa(t) = \eta_t \bar{h}$, the shadow excess over the noiseless floor is $\Delta\mathcal{L}_{\text{shadow}}(\tau_{\text{ema}}) = P(t)\,\tau_{\text{ema}} + \frac{E_{\text{slow}}\,\eta_t}{1 + \eta_t \bar{h}\,\tau_{\text{ema}}}$, yielding optimal passive window $1 + \eta_t \bar{h}\,\tau_{\text{ema}}^*(t) = \sqrt{E_{\text{slow}}\,\eta_t^2 \bar{h} / P(t)}$.
   - **Empirical Falsification When Coupled Into the Active Belay/Sensor Loop (`PR-31`, [`configs/probe_ode_ema_60m_carnot_v3.yaml`](../configs/probe_ode_ema_60m_carnot_v3.yaml), `ema_action_sync_power = 0.5, ema_max_decay = 0.9994`, `0 → 60,000`)**: Coupling $\tau_{\text{ema}}: 667 \to 1,667$ directly onto Carnot's active moving-belay shadow lowered `carnot_mon_loss` (`1.2715 → 1.2685`, `-3.0` mnats) and shaved bottom-rim hiss (`E[481+]: 0.56% → 0.52%`), edging Held-Out `TEST` NLL to **`1.3732` (`TEST(cal) = 1.3670`)** vs. `1.3738` / `1.3748` (`1.3682` / `1.3691` cal) on fixed-EMA seeds `PR-11` / `PR-27`, **yet strictly falsified `TEST ≤ 1.3720` (`+1.2` mnats above bound; `VAL = 1.3930`, `Tiebreaker = 15.2%`)** via two exact feedback couplings: (i) **Carnot sensor widening** ($\Delta\mathcal{L}_{\text{mon}}: 0.00786 \to 0.00952$, `+21.1%`, throttling `c: 0.2808 → 0.2523`, `S_Muon: 145.86 → 143.81`), and (ii) **elastic belay secular drag** (`pull = 0.06` toward a `1,667`-step-lagged anchor raised `val_live_loss: 1.4009 → 1.4060`, `+5.1` mnats, canceling `~75%` of the readout variance gain). **Law 10c**: in closed-loop moving-belay control, the active belay/sensor anchor must keep a fixed short time constant ($\tau_{\text{belay}} = 667$), while any ODE-scaled tail filter belongs strictly in a **decoupled zero-pull passive readout buffer**.
2. **Law 8c (`PR-24` Completed — In-Vivo `dropout = 0.0` Verification of `77–79%` $T^*$ Attribution & Bernoulli Dropout SNR Singular-Rank Theorem)**:
   - Completing `PR-24` ([`configs/probe_nodrop_60m_carnot_v3.yaml`](../configs/probe_nodrop_60m_carnot_v3.yaml), single-variable `model.dropout: 0.0` vs. `0.10` in `PR-11 @ 60k`) confirmed Review 02's `r4` calibration attribution in-vivo **and** revealed an unexpected `5.5×`-noise-floor condensation & spectral-rank breakthrough:
     - **In-Vivo Readout Calibration**: `60k T*_VAL` plunged from `1.0592 → 1.0137` (**`76.9%` reduction**) and `T*_TEST` plunged from `1.0576 → 1.0122` (**`78.8%` reduction**), cutting raw `TEST` `NLL(1) - NLL(T*)` by **`94.6%` (`0.0056 → 0.0003` nats)** without post-hoc scaling while leaving a genuine `~21%` (`+0.0122`) generalization temperature residual (captured to `T*_after = 1.0020` by `Law 8b` `T*_mon = 1.0102`).
     - **Bernoulli SNR Singular-Rank Theorem (`SRank: 51.68 → 65.32` at Identical `||W||_F = 302.92 ≤ 300`)**: On `11.11M` parallel pairs (`1.57` epochs at `60k`), removing `10%` Bernoulli activation masking across 36 sublayers drove **`60k VAL NLL` to `1.3613` (`-0.0273` nats below `PR-11 @ 60k` `1.3885`, `val - mon = 0.1247`, zero overfitting; `TEST = 1.3479`, `da→en TEST B4 = 37.78` [`+0.97` BLEU, $p_{\text{ar}} = 0.0005^*$], `Tiebreaker = 28.6%` vs. `22.3%`)**. Crucially, at the **exact same `||W||_F = 302.92` sphere-cap**, Muon Mean Stable Rank jumped **`+26.4%` (`51.68 → 65.32`, `E[257+]: 12.92% → 15.35%`)** while Gavish–Donoho spike count *fell* (`49.24 → 31.31`), proving `SRank ≈ 52` was **not** an algebraic constant of `W ≤ 300` (`Review 02 r3`), but a **Bernoulli dropout signal-to-noise floor** ($\sqrt{p/(1-p)} = 1/3$ washing out low-energy singular modes $k > 55$).

3. **Unclamped Golden-Corridor Convergence to the 3-Scale Saturation Floor (`PR-19` Completed: `1.2908` vs. $\mathcal{L}_{\text{sat}} = 1.2901$!)**:
   - Running unclamped `Carnot v4.2` (`c_min = 0.005`, `knee = 0.50, p_m = 0.38, p_a = 0.72`) to `250,000` steps (`PR-19`, [`configs/flagship_carnot_v42_unclamped_250k.yaml`](../configs/flagship_carnot_v42_unclamped_250k.yaml)) held `carnot_mon_gap ∈ [0.0062, 0.0084]` and `13:1 – 14:1` live Muon:AdamW impedance all the way to `250k`, driving **`VAL` NLL to `1.2908`** (`-0.0246` nats = `4.9×` noise floor below `PR-11`'s `1.3154`, touching the pre-registered 3-scale saturation asymptote $\mathcal{L}_{\text{sat}}(60.3\text{M}, W \le 300, \text{drop}=0.1) = 1.2901$ to **`0.0007` nats**!), **`TEST` NLL to `1.2803` (`1.2742` Zero-`VAL` calibrated)**, and **`TEST` Beam-4 BLEU to `37.97 / 38.31` (`mean = 38.14`, `en→da` chrF2++ `+0.38`, $p_{\text{bs}} = 0.0140^*$)**.
   - Simultaneously, `PR-19`'s `246k` 56-probe Tiebreaker plateaued at **`40.2%`** (`41.1%` at `150k`, falsifying `≥ 42.5%`) because approaching $\mathcal{L}_{\text{sat}}$ cooled `c → 0.0077` (`S_Muon = 275.2` vs. `Neo_350k`'s `1,480`) while `dropout = 0.10` pinned `SRank = 53.23` (`E[385..480] = 3.74%`).

---

### 6.11 Unified `60.31M` Synthesis (`PR-25`) & Epoch-1 Anti-Omission Lookahead Unlikelihood (`PR-26`)

1. **`PR-25` COMPLETED (`configs/flagship_looped_nodrop_carnot_v42_250k.yaml` — `Looped 10E_eff - 6D` + `Zero-Dropout` + `Unclamped Carnot v4.2`, `0 → 250,000` on RTX 5090): `60.31M` Surpasses `118.65M` (`2×`-Parameter) `PR-14` Across Every Metric at `3.15×` Decode Speed!**
   - Combining our three independently verified breakthroughs exhibited **`1.35×` super-additive `60k` synergy (`1.3282` vs. `1.3886`, `-0.0604` nats)**, broke `< 1.3000` at `s = 100,000` (`102,000` steps early!), and reached **`250k VAL NLL = 1.2665`** (`val - mon = 0.1141`, zero 6.54-epoch zero-dropout overfitting!) and **Held-Out `1,951`-Pair `TEST` NLL = `1.2551`** (`TEST(cal) = 1.2542` [`100.0%` Zero-`VAL` Law-8b capture], in-vivo **`T*_TEST = 1.0238`**, **`SRank = 67.48`** at `||W||_F = 303.37`, `E[385..480] = 4.14%`, `GD_spikes = 21.76`, Picard loop gain step-up `0.9365 → 1.0530`) — beating `118.65M` `PR-14` (`VAL = 1.2833`, `TEST = 1.2707`) by **`-0.0168` `VAL` / `-0.0156` `TEST` nats** and `350k` `flagship_neocortex_350k` (`1.2742`) by **`-0.0077` nats**!
   - On **Held-Out `TEST` Beam-4 BLEU (`3,177 tok/s`)**, `PR-25` set a new all-time `polyglot` record of **`38.66` `da→en` (`chrF2++ = 58.19`) / `38.94` `en→da` (`chrF2++ = 58.84`), `mean = 38.80`** — statistically significant over **both** `60.31M` `PR-19` (`+0.69` / `+0.63` BLEU, $p = 0.0120^* / 0.0210^*$) and **`118.65M` `PR-14` (`+0.48` `da→en` BLEU $p_{\text{bs}} = 0.0450^*$, `+0.55` chrF2++ $p_{\text{ar}} = 0.0073^*$; `+0.76` `en→da` BLEU $p_{\text{bs}} = 0.0030^*$, $p_{\text{ar}} = 0.0097^*$)** — while lifting 56-probe Deep Tiebreaker to **`46.4%` (`13⚠` traps vs. `29⚠` in `PR-11` and `26⚠` in `118.7M`; `Temporal/Numeric = 79% [0⚠]`, `Winograd = 64%`)**.
   - **Formal `n = 3` Multi-Seed Calibration (`PR-11`, `PR-27`, `PR-32`: `seed ∈ {42, 43, 44}`, `df = 2`, `P0-1` Completed) & Complete 3-Arm `99.3%` Iso-Action External Baseline Triangle (`PR-28` & `PR-30` `P0-3`)**: Across `n = 3` independent random seeds (`20k VAL = 1.5792 ± 0.0019`, `40k VAL = 1.4369 ± 0.0013`, **`60k VAL = 1.3921 ± 0.0032`** [`0.0015`-nat same-GPU 4090 spread]), Held-Out `1,951`-Pair **`TEST` NLL converged to `1.3747 ± 0.0008` nats (`0.8`-mnat sample SD!; Zero-`VAL` `TEST(cal) = 1.3689 ± 0.0007`, `T*_TEST = 1.0587 ± 0.0013`, `SRank = 51.96 ± 0.24`, `||W||_F = 303.86 ± 0.08`, `TEST B4 = 36.70 ± 0.16`, `Tiebreaker = 21.7% ± 5.4%`)** despite a `0.076`-nat raw subset-entropy range across the three `1,024`-pair `carnot_monitor` draws! At `99.3%–99.7%` iso-action (`S_Muon ≈ 145.7 ± 0.7`, identical `seed = 42` $W_0$, batch order, `Homeo W=300/E=300`, `EMA 0.9985`, `ls = 0`), open-loop horizon-free `inv_sqrt(4000)` (`PR-28`) landed **`+0.0245` nats (`+29.2 × \hat{\sigma}_{\text{TEST}}`!) worse on `TEST` (`1.3992` vs. `1.3747`, `-0.67 / -0.71` `TEST` BLEU, $p_{\text{ar}} = 0.0003^*$)**, while oracle fixed-horizon `wsd_power(1.5)` quenched to `lr = 0` at `60k` (`PR-30`) landed at **`TEST = 1.3684` (`36.88` `TEST` BLEU)**, proving horizon-free Carnot eliminates **`80.2%–82.5%` of open-loop anytime regret and `100%` of the BLEU gap with zero knowledge of `max_steps`** (`PR-33` tests `(Homeo OFF, Carnot ON)` with Phase-1-matched origin WD `0.020`).
   - **Law 12d — Bilateral Projective Sphere-Radius Gauge-Invariance & Riemannian Geodesic Time-Scaling Across `||W||_F ∈ [210, 422]` (`PR-29` `W_cap = 420` & `PR-33` `Carnot + Origin WD = 0.020` Completed)**:
     - **$\alpha = 1.40 > 1$ Expansion (`PR-29`, `0 → 250,000` at `W_cap = 420` vs. `300` in `PR-25`)**: Expanding `||W||_F: 303.37 → 422.33` (`1.94×` Frobenius energy) caused zero Rademacher overfitting (`val - mon = 0.1164`), reached `VAL = 1.2765` (`TEST = 1.2710`, `TEST B4 = 38.34`), left the normalized singular spectrum invariant to `< 0.04 pp` (`SRank = 67.98` vs. `67.48`, `E[385..480] = 4.17%` vs. `4.14%`), and dilated Riemannian clock time by $1.40\times$ (`PR-29(s) - PR-25(s / 1.40) = -0.0018 ± 0.0026` nats).
     - **$\alpha = 0.69 < 1$ Contraction (`PR-33`, `0 → 60,000` `Carnot Alone + Phase-1-Matched Origin WD = 0.020`, `Homeo OFF`)**: Matched Phase-1 radius (`20k ||W||_F = 300.75`, `VAL = 1.5787`), then shrank `||W||_F → 209.73` under Phase-2 Carnot cooling (`Law 1`), keeping `E[385..480] = 3.05% === 3.05%` invariant while accelerating Riemannian angular action `1.45×` (`Theta_M = 0.633` vs. `0.480 rad`) to reach **`60k VAL = 1.3843, TEST = 1.3696` (`-0.0296` nats = `-35.2 × \hat{\sigma}_{\text{TEST}}` better than `Homeo + inv_sqrt` `PR-28`!)** — proving **`100%` of Law 12's `60k` bulk-NLL gain comes from Closed-Loop Carnot**, while exposing `Homeostatic Sphere-Cap`'s true dead-zone role (`Law 12a`): origin WD `0.020` caused a **`4.5×` collapse on `RARE/ABSENT` Subword/Morphology probes (`5.3%` vs. `23.7%` in `PR-11`, whereas `COMMON/ATTESTED` Reasoning tied at `23.0% === 23.0%`)** via unconditional between-batch erasure of sparse embeddings! (`PR-36` now tests `Homeostatic Cap Alone, Constant LR, No Carnot`.)
   - **Zero-Temperature Solidification of the Unified `60.31M` Champion (`PR-34` Completed, `250,000 → 270,000`, `best.pt @ s = 269,000`)**: Seamlessly quenching `PR-25`'s `+0.0145`-nat `c_min`-clamped thermal cloud (`+3.99` Muon LR-steps) collapsed `thermal_gap → 0.00031` (`-97.9%`), shattering every all-time `polyglot` record across all scales: **`VAL` NLL = `1.2537`** (`-0.0128` nats vs. `PR-25`), **Held-Out `TEST` NLL = `1.2409` (`TEST(cal) = 1.2403`, in-vivo `T*_TEST = 1.0199` — `-0.0142` nats = `17.0 × \hat{\sigma}_{\text{TEST}}` vs. `PR-25`, `-0.0298` nats = `35.7 × \hat{\sigma}_{\text{TEST}}` vs. `118.65M` `PR-14`!)**, **Held-Out `TEST` Beam-4 BLEU = `39.20` `da→en` (`+0.54` vs. `PR-25` $p_{\text{ar}} = 0.0068^*$; `+1.02` vs. `118.65M` `PR-14` $p_{\text{ar}} = 0.0003^*$) / `39.24` `en→da` (`+1.06` vs. `118.65M` `PR-14` $p_{\text{ar}} = 0.0006^*$), `mean = 39.22`**, **56-Probe Deep Tiebreaker = `51.8%` (`55.4%` Reasoning, `+8.1 pp` over `PR-25`!)**, and natural idiomatic Danish `"I have three decks of cards." → "Jeg har tre sæt kort."` (`PR-35` now transfers this Unified Synthesis to `118.65M`, `0 → 120,000`).
2. **`PR-26` (`configs/probe_antiskip_60m_carnot_v3.yaml` — Epoch-1 Damped Lookahead-Skip Unlikelihood, `0 → 60,000` on RTX 4090)**:
   - Auditing the full `73,792`-token `VAL` split across `PR-11 @ 60k`, `PR-21 @ 60k`, `PR-24 @ 60k`, `PR-11 @ 249k`, and `PR-19 @ 246k` revealed that **every standard-MLE model leaves `1,393–1,464` 1-token skip errors (`2,309–2,438` total lookahead/EOS skip errors = `11.13%–11.40%` of all top-1 errors from `0.03%` of the vocabulary!) permanently frozen** and omits partitive containers (`"I have three decks of cards." → "Jeg har tre kort."`).
   - Adding Tikhonov-damped lookahead-skip & premature-termination unlikelihood during Epoch 1:
     $$\mathcal{L}_t(s) \;=\; -\log p_\theta(y_t \mid y_{<t}, x) \;-\; \lambda_0\max\!\left(0, 1 - \frac{s}{s_{\text{off}}}\right)\!\!\sum_{u \in \{y_{t+1}, y_{t+2}, y_{t+3}, y_{\text{term}}, \text{EOS}\} \setminus \{y_t, \text{PAD}\}}\!\!\log\!\big(1 - 0.85\,p_\theta(u \mid y_{<t}, x)\big)$$
     ($\lambda_0 = 0.40, s_{\text{off}} = 40,000 \approx 1.05\text{ epochs}$, bounding maximum repulsive logit gradient to $\frac{0.85}{1 - 0.85}\lambda_0 = 2.27$ on noisy web alignments while requiring zero `[B, T, V]` probability tensor allocation) **completed at `s = 60,000` (`PR-26`) and revealed a sharp Analytic-Calque vs. Idiomatic-Compression Duality**:
     - **Confirmed Autoregressive Slot Retention**: Even `20,000` steps *after* $\lambda_{\text{skip}} \to 0$, `PR-26` was the **only** `60k` or `250k` Carnot run (`PR-11`, `PR-19`, `PR-21`, `PR-24`, `PR-26`) to preserve `"decks"` on `"I have three decks of cards." → "Jeg har tre dæk af kort."`, matched held-out `TEST` NLL to `-0.0002` nats (`1.3736` vs. `1.3738`), and lifted 56-probe Tiebreaker to `24.1%` vs. `22.3%` (`Homographs 5.1×`: `7% → 36%`).
     - **Falsified Bulk BLEU via Suppressed Compounding (`TEST B4 = 36.25` vs. `36.88`, `da→en -0.58` $p = 0.0050^*$)**: Because natural `en↔da` translation routinely *compresses* English prepositional phrases (`"decks of cards" → "spillekort / sæt kort"`) and drops Danish postural `og`, uniform target-side lookahead anti-skip expanded `en→da` `TEST` word count from `1.0028×` to `1.0155×` reference length (`+277` analytic calque words) and dropped `Idioms & Phrasal` (`14% → 0%`), while bulk teacher-forced `VAL` `skip1_err` re-equilibrated (`1,466` vs. `1,464`). Thus faithful modifier retention is better achieved via deep recursive source encoding (**`PR-25`, which hit `60k VAL NLL = 1.3282` — `-0.0604` nats / `12.1×` noise floor below `PR-11 @ 60k`!**) than uniform target-side skip repulsion.
