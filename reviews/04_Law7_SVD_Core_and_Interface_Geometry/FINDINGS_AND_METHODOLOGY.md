# Package `04`: Singular-Subspace Plasticity (Law 7), `RMSNorm` Homeostasis (Law 8), & Hybrid Interface Geometry (Law 3 & Readout Cone)

*Prepared by Review Packager 04 for independent external peer review of [`docs/OPTIMIZER_LAWS_AND_DYNAMICS.md`](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) (§3.3, §5.4–5.6), [`ARCHITECTURE.md`](../../ARCHITECTURE.md) (§1.2, §3.2), and [`paper/NOVELTY_AND_PRIOR_ART.md`](../../paper/NOVELTY_AND_PRIOR_ART.md) (Master Matrix & Area 6).*

---

## 1. Architectural Context & Interlocking Geometry of the Four Claims

In `polyglot` (`60,309,504`-parameter Pre-Norm `6E-6D` bidirectional `da <-> en` Transformer in [`src/polyglot/model/transformer.py`](../../src/polyglot/model/transformer.py)), `HybridMuonAdamW` ([`src/polyglot/optim/muon.py`](../../src/polyglot/optim/muon.py) L988–1125) partitions trainable parameters across two geometrically distinct optimizers:

| Subsystem | Tensor Shapes (`Count`) | Parameters (`Share`) | Optimizer | Geometric Role |
| :--- | :--- | ---: | :--- | :--- |
| Attention `Q, K, V, O` (`Enc Self`, `Dec Self`, `Dec Cross`) | `512 × 512` (`72`) | `18,874,368` (`31.30%`) | **Muon** (`Polar Express(8)` + `NorMuon`) | Square orthogonal subspace routing |
| SwiGLU `w_gate`, `w_up` (`Enc` + `Dec`) | `1792 × 512` (`24`) | `22,020,096` (`36.51%`) | **Muon** (`lr_scale = √3.5 = 1.8708`) | Rectangular expansion into `1792`-D gated memory |
| SwiGLU `w_down` (`Enc` + `Dec`) | `512 × 1792` (`12`) | `11,010,048` (`18.26%`) | **Muon** (`lr_scale = 1.0`) | Rectangular projection back to `512`-D residual stream |
| Shared Byte-BPE Embedding & Tied `lm_head` | `16384 × 512` (`1`) | `8,388,608` (`13.91%`) | **AdamW** | Sparse input coordinate lookup & dense logit readout |
| Pre-Norm & Final `RMSNorm` Gain Vectors | `512` (`32`) | `16,384` (`0.03%`) | **AdamW** (`wd = 0.0`) | Per-channel sublayer gain valves & output thermostat |

The four claims packaged here describe **how singular subspaces inside the `108` Muon operators interact with the `33` surrounding AdamW boundary tensors (`shared_embedding` + `32` `RMSNorm` vectors)**:
1. **Law 7 (Tier-1)**: Inside a converged crystal (`flagship_tempered_200k/best.pt`, `s = 199,000`), how post-annealing continual plasticity distributes across the **four singular quadrants** of each Muon matrix $W_0 = U \Sigma V^\top$, why perturbing the top `k = 64` (`12.5%` rank) principal core incurs a temperature-invariant structural NLL penalty, and what happens when $U_{64}^\top W(t) V_{64} \equiv \Sigma_{64}$ is locked post-hoc (`0` gradient steps) vs. in-situ (`25,000` steps in `revival_r2_svd_corelock`).
2. **Law 8 (Linked Tier-2)**: Why unlocking (`R1`) vs. locking (`R2`) the top-64 singular core in-situ under uniform label smoothing ($\varepsilon = 0.10$) converges to the **exact same four-decimal `VAL` NLL (`1.36586` vs. `1.36575`, $T^* = 0.903$)**.
3. **Law 3 (Linked Tier-2)**: Why `decoder_norm` (`RMSNorm`) strips Muon of all direct algebraic authority over output logit temperature ($\beta_{\text{out}} = \overline{\|e_v\|}_2 \cdot \bar{\gamma}_{\text{dec}}$), while AdamW's step rate exerts **reverse cross-optimizer back-pressure** on Muon's own hidden Stable Rank (`80.1 → 85.1`) and gradient norms (`-29%`).
4. **Tied-Embedding Readout Cone & Layer-0 `RMSNorm` Leak (Linked Tier-2)**: Why `90.6%–91.9%` of multi-epoch tied-embedding energy concentrates into a single rank-1 common-mode vector $\bar{e}$ that cancels identically out of output `lm_head` `softmax` logits yet leaks across input `RMSNorm` into `E0 / D0`—and how Layer-0 `W_Q, W_K` vs. `W_V` and `RoPE` actually process that cone.

---

## 2. Tier-1 Claim — Law 7: Four-Quadrant Singular-Subspace Plasticity & Top-$k$ SVD Core-Lock

### 2.1 Exact Four-Quadrant Orthogonal Projection Algebra (Square & Rectangular Operators)

Let $W_0 \in \mathbb{R}^{m \times n}$ be any base-crystal 2D weight matrix of rank $r = \min(m, n) = 512$ (`m = n = 512` for attention; `m = 1792, n = 512` for `w_gate, w_up`; `m = 512, n = 1792` for `w_down`), with reduced SVD:
$$W_0 = U \Sigma V^\top, \qquad U \in \mathbb{R}^{m \times r}\; (U^\top U = I_r), \quad \Sigma = \operatorname{diag}(\sigma_1, \dots, \sigma_r), \quad V \in \mathbb{R}^{n \times r}\; (V^\top V = I_r).$$

For any cutoff rank $k \in \{1, \dots, r\}$, partition $U_k = U_{:, :k} \in \mathbb{R}^{m \times k}$ and $V_k = V_{:, :k} \in \mathbb{R}^{n \times k}$, and define complementary orthogonal projectors on $\mathbb{R}^m$ and $\mathbb{R}^n$:
$$P_k = U_k U_k^\top, \quad P_\perp = I_m - U_k U_k^\top, \qquad Q_k = V_k V_k^\top, \quad Q_\perp = I_n - V_k V_k^\top.$$
Because $P_k^2 = P_k = P_k^\top$, $P_k P_\perp = 0$, $Q_k^2 = Q_k = Q_k^\top$, and $Q_k Q_\perp = 0$, any post-annealing weight displacement $\Delta W = W - W_0 \in \mathbb{R}^{m \times n}$ decomposes into **four mutually Frobenius-orthogonal subspaces**:

$$\Delta W \;=\; \underbrace{P_k \Delta W Q_k}_{\text{Core}\leftrightarrow\text{Core}} \;+\; \underbrace{P_k \Delta W Q_\perp}_{\text{Core}\leftrightarrow\text{Tail}} \;+\; \underbrace{P_\perp \Delta W Q_k}_{\text{Tail}\leftrightarrow\text{Core}} \;+\; \underbrace{P_\perp \Delta W Q_\perp}_{\text{Tail}\leftrightarrow\text{Tail}}$$

Writing $A = U_k^\top \Delta W \in \mathbb{R}^{k \times n}$, $B = \Delta W V_k \in \mathbb{R}^{m \times k}$, and $C = U_k^\top \Delta W V_k \in \mathbb{R}^{k \times k}$, exact Pythagorean orthogonality yields all four quadrant energies without materializing $1792 \times 1792$ full SVD factors:
1. **Principal Core (`Core↔Core`)**: $\|P_k \Delta W Q_k\|_F^2 = \|C\|_F^2 = \underbrace{\sum_{i=1}^k C_{ii}^2}_{\text{Diagonal }\Delta\sigma\text{ inflation}} + \underbrace{\sum_{i \neq j} C_{ij}^2}_{\text{Off-diagonal internal core shear}}$.
2. **Input-Tail to Output-Core (`Core↔Tail`)**: $\|P_k \Delta W Q_\perp\|_F^2 = \|A\|_F^2 - \|C\|_F^2$.
3. **Input-Core to Output-Tail (`Tail↔Core`)**: $\|P_\perp \Delta W Q_k\|_F^2 = \|B\|_F^2 - \|C\|_F^2$.
4. **Pure Tail (`Tail↔Tail`)**: $\|P_\perp \Delta W Q_\perp\|_F^2 = \|\Delta W\|_F^2 - \|A\|_F^2 - \|B\|_F^2 + \|C\|_F^2$.

> **Important Rectangular Nullspace & DOF Accounting Clarification (Packaging Finding)**:
> In [`src/polyglot/training/trainer.py`](../../src/polyglot/training/trainer.py) (L315):
> ```python
> k_rank = max(1, min(min(m_dim, n_dim) - 1, int(round(min(m_dim, n_dim) * ratio))))
> ```
> For **both** square (`512 × 512`) and rectangular (`1792 × 512`, `512 × 1792`) matrices, $\min(m, n) = 512$, so `svd_lock_rank_ratio = 0.125` sets $k = 64$ and locks $64 \times 64 = 4{,}096$ linear invariants per matrix:
> - Inside the $512 \times 512$ active singular span $U^\top \Delta W V$, `Core↔Core` occupies $64^2 / 512^2 = \mathbf{1.5625\%}$ (`98.4375%` complement—the percentage cited in [`OPTIMIZER_LAWS_AND_DYNAMICS.md`](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) §5.4 L393).
> - Across all **`51,904,512` actual Muon parameters**, however, $108 \times 4{,}096 = \mathbf{442{,}368}$ locked degrees of freedom represent only **`0.8523%`** of total parameters (**`99.1477%` = `51,462,144` parameters remain completely free**!), because on a `1792 × 512` SwiGLU matrix $4{,}096 / 917{,}504 = 0.4464\%$, and $P_\perp$ (for `w_gate, w_up`) or $Q_\perp$ (for `w_down`) additionally contains a **`1,280`-dimensional orthogonal nullspace** (`1792 - 512 = 1280`) where **`45.86%–47.07%` of all revival squared displacement $\|\Delta W\|_F^2$ actually takes place** ([`outputs/01_svd_four_quadrant_audit_cpu.txt`](outputs/01_svd_four_quadrant_audit_cpu.txt) L13–22, L31–61)!

### 2.2 Exact Implementation of Zero-Step & In-Situ SVD Core-Lock (`trainer.py`)

Both post-hoc core restoration and in-situ locking enforce the affine manifold invariant $U_k^\top W V_k = \Sigma_k$:
1. **Pre-Clip Gradient Projection** ([`trainer.py`](../../src/polyglot/training/trainer.py) L994–1006, called at L1169 before `clip_grad_norm_` and `optimizer.step()`):
   $$G_\perp = G - U_k (U_k^\top G V_k) V_k^\top.$$
   *(Note: Even when $U_k^\top G_\perp V_k \equiv 0$, polynomial matrix-sign orthogonalization $\operatorname{polar}(B_t)$ mixes `Core↔Tail` and `Tail↔Core` cross-terms back into `Core↔Core` at third/fifth order $B_t (B_t^\top B_t)$! Therefore gradient projection alone would NOT preserve $U_k^\top W_t V_k = \Sigma_k$ under Muon.)*
2. **Exact Post-Step Affine Projection** ([`trainer.py`](../../src/polyglot/training/trainer.py) L1032–1037, called after `optimizer.step()` and elastic crystal-spring `lerp_`):
   $$W_{\text{fixed}} = W + U_k \big(\Sigma_k - U_k^\top W V_k\big) V_k^\top \quad\implies\quad U_k^\top W_{\text{fixed}} V_k \equiv \Sigma_k.$$
   Verified directly on `checkpoints/revival_r2_svd_corelock/best.pt` ([`outputs/01_svd_four_quadrant_audit_cpu.txt`](outputs/01_svd_four_quadrant_audit_cpu.txt) L81–88): total 108-matrix residual $\|U_{64}^\top W_{R2} V_{64} - \Sigma_{64}\|_F = \mathbf{3.914 \times 10^{-2}}$ out of $\|\Sigma_{64}\|_F = 288.5101$ (**`0.0136%` relative error**, per-matrix mean `3.66e-3`, max `5.41e-3` vs. unlocked `R1`'s `12.934` = `4.483%`), matching the exact `10`-bit-mantissa TensorFloat-32 (`allow_tf32=True`, $2^{-10} \approx 9.8 \times 10^{-4}$) precision floor of `torch.bmm` on RTX 5090 Tensor Cores.

### 2.3 Empirical Four-Quadrant Displacement & Zero-Step Restoration Tables

From [`outputs/01_svd_four_quadrant_audit_cpu.txt`](outputs/01_svd_four_quadrant_audit_cpu.txt) (base crystal $W_0 = \text{flagship\_tempered\_200k/best.pt}$, $\|W_0\|_F = 496.995$, `VAL = 1.3755`, `TEST = 1.3566`):

| Revival Run (`@ best.pt`) | $\|\Delta W\|_F$ (`Chord`) | `1280`-D FFN Nullspace Share | `k = 64` `Core↔Core` (`Diag / Shear`) | `k = 64` `Core↔Tail` | `k = 64` `Tail↔Core` | `k = 64` `Tail↔Tail` | `k = 64` Mean $\Delta\sigma_{1..64}/\sigma$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`R1` (`tikhonov_spring`)** | `65.84` (`7.19°`) | `45.86%` | **`3.86%`** (`2.77% / 1.09%`) | `6.92%` | `11.28%` | `77.94%` | **`+3.276%`** |
| **`R2` (`svd_corelock`, `k=64`)** | `65.08` (`7.32°`) | `47.07%` | **`0.00%`** (`0.00% / 0.00%`) | **`8.70%`** | **`11.93%`** | **`79.37%`** | **`-0.000%`** |
| **`R3` (`zpd_kl_practice`)** | `65.33` (`7.22°`) | `46.63%` | `3.06%` (`1.95% / 1.11%`) | `7.00%` | `11.56%` | `78.38%` | `+2.753%` |
| **`R4` (`neocortex_ema`)** | `99.86` (`10.75°`) | `46.47%` | `3.52%` (`2.47% / 1.05%`) | `6.84%` | `11.10%` | `78.54%` | `+4.789%` |
| `resurrect_300k` *(un-gated)* | `351.58` (`39.33°`) | `39.60%` | `2.40%` (`1.26% / 1.14%`) | `7.45%` | `10.17%` | `79.98%` | `-11.069%` |

*(Note on `||W_0||_F` & chord angle: `OPTIMIZER_LAWS_AND_DYNAMICS.md` §5.2–5.4 reported `||W||_F` summing all `109` 2D tensors including `shared_embedding.weight`, or `580.64 / 574.78` on an intermediate subset; over the exact `108` Muon-routed matrices, `||W_0||_F = 496.995`, `||W_R1||_F = 514.761`, `||W_R2||_F = 508.147`, and `||W_R1 - W_0||_F = 65.836` [`7.19°` chord]. At `k = 256`, `R1`'s `Core↔Core` is `17.81%` vs. `82.19%` complement [`15.37% + 33.09% + 33.73%`], matching `§5.4`'s `82.28%` within rounding.)*

**Zero-Step Top-$k$ Core Restoration & Optimal-Temperature $T^*$ Control (`OPTIMIZER_LAWS_AND_DYNAMICS.md` §5.4–5.8, reproducible via [`scripts/03_zero_step_svd_graft_eval.py`](scripts/03_zero_step_svd_graft_eval.py))**:
- **Base Crystal $W_0$ (`199k`)**: `VAL(T=1.0) = 1.3755`, `TEST(T=1.0) = 1.3566`, `VAL(T*=0.90) = 1.34725`.
- **Unlocked `W_R1` (`224k`, `k = 0`)**: `VAL(T=1.0) = 1.36586`, `TEST(T=1.0) = 1.34683`, `VAL(T*=0.90) = 1.33750` (`-0.00975` nats genuine $T^*$-invariant gain over $W_0$).
- **Zero-Step `W_R1` + `k = 64` Core Restoration ($U_{64}^\top W_{R1} V_{64} \leftarrow \Sigma_{64}$, `0` gradient steps)**:
  - **`VAL(T=1.0)` drops `-0.01349` nats** (`1.36586 → 1.35237`, `-0.0231` below $W_0$).
  - **`TEST(T=1.0)` drops `-0.01168` nats** (`1.34683 → 1.33515`, `-0.0214` below $W_0$).
  - **`VAL(T*=0.94)` drops `-0.00492` nats further** (`1.33750 → 1.33258`, `-0.01467` below $W_0$ at optimal temperature!), proving the gain is **not** merely logit-temperature deflation.
  - **Over-locking `k = 256` (`ratio = 0.50`, `81.64%` spectral energy)** degrades `VAL(T=1.0)` back upward from `1.3524 → 1.3597` because modes `65..256` carry `13.95%` of productive plastic adaptation.
  - **Crucial Negative Control on Moving-Belay `W_R4`**: Projecting `W_R4` (`1.3169` `VAL` / `1.2975` `TEST`) back onto $W_0$'s top-64 core *degrades* loss (`1.3169 → 1.3195` `VAL`, `1.2975 → 1.3030` `TEST`), proving Law 7's restoration gain is specific to static-anchored / un-averaged live weights whose top-64 core accumulated thermal inflation (`+3.28%`) and internal shear (`1.09%`) rather than clean secular valley translation.

---

## 3. Linked Tier-2 Claim — Law 8: Pre-Norm `RMSNorm` Homeostasis Under Label Smoothing

### 3.1 The `0.0001`-Nat `R1`-vs-`R2` Convergence Equivalence

`revival_r1_tikhonov_spring` (`svd_lock_rank_ratio: 0.0`) and `revival_r2_svd_corelock` (`svd_lock_rank_ratio: 0.125`, `k = 64`) shared 100% identical data order, seed (`42`), learning rates (`muon_lr = 1.2e-3`, `adamw_lr = 1.0e-4`), Tikhonov gate (`2.5`), elastic anchor (`0.08`), and label smoothing ($\varepsilon = 0.10$). Across the final `7,000` steps of quenching (`metrics.jsonl`), their trajectories locked onto the **exact same four-decimal asymptote**:

| Step | `218k` | `219k` | `220k` | `221k` | `222k` | `223k` | **`224k` (BF16 / Exact FP64)** | **`TEST` (`T=1.0`)** | **`VAL` (`T*=0.90`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`R1` (Free Core)** | `1.3760` | `1.3733` | `1.3714` | `1.3697` | `1.3681` | `1.3670` | **`1.3658` (`1.36586`)** | **`1.34683`** | **`1.33750`** |
| **`R2` (`k = 64` Locked)** | `1.3760` | `1.3733` | `1.3715` | `1.3696` | `1.3681` | `1.3670` | **`1.3659` (`1.36575`)** | **`1.34698`** | **`1.33752`** |

### 3.2 Mathematical Mechanism & Direct Tensor Audit of the Servo (`outputs/01_svd_four_quadrant_audit_cpu.txt` §5)

Training under uniform label smoothing $\varepsilon \in (0, 1)$ minimizes:
$$\mathcal{L}_\varepsilon(z, y) \;=\; (1 - \varepsilon)\,\big(\log\sum_{v=1}^V e^{z_v} - z_y\big) \;+\; \frac{\varepsilon}{V}\sum_{v=1}^V \big(\log\sum_{u=1}^V e^{z_u} - z_v\big).$$
Unlike pure cross-entropy ($\varepsilon = 0$, whose logit scale would grow without bound on separable tokens unless regularized), $\partial \mathcal{L}_\varepsilon / \partial \beta = 0$ enforces a **strictly finite interior logit inverse-temperature** where target posterior probability $p_y \approx 1 - \varepsilon$ leaves a systematic `~0.028`-nat under-confidence gap ($T^* \approx 0.90 < 1.00$) when evaluated on unsmoothed NLL ($\varepsilon_{\text{eval}} = 0$).

Auditing all `32` `RMSNorm` vectors, `108` Muon spectral norms, and `shared_embedding` between `W_0`, `R1`, and `R2` ([`outputs/01_svd_four_quadrant_audit_cpu.txt`](outputs/01_svd_four_quadrant_audit_cpu.txt) L95–148) reveals **two distinct findings—one confirming Law 8's homeostatic thermostat, and one sharpening its internal mechanics**:
1. **Directional `RMSNorm` & `Core↔Tail` Compensation Confirmed**: Hidden `RMSNorm` gains $\gamma_\ell$ shifted upward in **`26 / 32` layers** in `R2` relative to `R1` (`mean +0.4208%`, led by attention norms `+0.50%` to `+0.97%`, e.g., `decoder.5.cross_attn_norm: 0.72386 → 0.73311 [R1] → 0.74024 [R2]`, `+0.973%`), while `R2` simultaneously routed **`+25.7%` more fractional displacement energy into `Core↔Tail`** (`8.70%` vs. `6.92%`) and `+2.47%` larger non-core `QK` Frobenius displacement (`27.63` vs. `26.97`).
2. **Important Correction to Monograph §5.5's `γ_ℓ σ_1(W_ℓ) == const` Formula**: `OPTIMIZER_LAWS_AND_DYNAMICS.md` L410 states that $\gamma_\ell$ re-establishes *"the exact same effective block gain $\gamma_\ell \sigma_1(W_\ell)$"*. Our direct tensor audit shows `+0.42%` in $\gamma_\ell$ offsets **less than `10%`** of `R2`'s `-3.74%` to `-7.35%` smaller $\sigma_1(W_\ell)$ (`QK` $\gamma\sigma_1$: `2.942` in `R2` vs. `3.151` in `R1`, **`-6.63%`**; `FFNin` $\gamma\sigma_1$: `4.552` vs. `4.879`, **`-6.70%`**)! Instead, output logit scale is held identical to **`0.07%`** right at the AdamW readout boundary (`R1` $\beta_{\text{semantic}} = 1.5794$ vs. `R2` $\beta_{\text{semantic}} = 1.5783$; `||E||_F = 268.623` vs. `268.613`; `dec_norm_γ = 2.5172` vs. `2.5152`), while `R2`'s `+0.5%–1.0%` attention-norm bump + `Core↔Tail` co-adaptation restore the exact directional alignment $\cos(\hat{h}_{\text{dec}}, \delta\hat{e}_y)$ of the final normalized hidden state!

---

## 4. Linked Tier-2 Claim — Law 3: Hybrid Muon:AdamW Interface Impedance & Scale Sensitivity

### 4.1 Exact Algebraic Proof of Muon Readout Scale Cancellation vs. Internal Scale Sensitivity

In [`Seq2SeqTransformer.decode`](../../src/polyglot/model/transformer.py) (L199–201) and [`RMSNorm.forward`](../../src/polyglot/model/norm.py) (L33–34), final decoder residual states $x_L \in \mathbb{R}^{d}$ ($d = 512$) map to vocabulary logits $z \in \mathbb{R}^V$ via:
$$h = \operatorname{RMSNorm}_{\gamma_{\text{dec}}}(x_L) = \gamma_{\text{dec}} \odot \frac{x_L}{\sqrt{\frac{1}{d}\|x_L\|_2^2 + \epsilon}}, \qquad z_v = \langle h,\, e_v\rangle \quad (v = 1, \dots, V).$$

1. **Zero Direct Muon Authority Over Output Logit Scale**: For $\|x_L\|_2^2 / d \gg \epsilon = 10^{-6}$, $\operatorname{RMSNorm}$ is **strictly homogeneous of degree `0`** in $x_L$: multiplying $x_L \mapsto \alpha x_L$ for any $\alpha > 0$ leaves $h$ **identically unchanged**, fixing $\|h\|_2 = \sqrt{d}\,\operatorname{rms}(\gamma_{\text{dec}})$. Consequently, output logit magnitude is governed **100% by AdamW parameters** (`shared_embedding` rows $e_v$ and `decoder_norm.weight` $\gamma_{\text{dec}}$):
   $$\beta_{\text{out}} \;\triangleq\; \overline{\|e_v\|}_2 \cdot \bar{\gamma}_{\text{dec}}, \qquad \beta_{\text{semantic}} \;\triangleq\; \overline{\|e_v - \bar{e}\|}_2 \cdot \bar{\gamma}_{\text{dec}}.$$
2. **Where Pre-Norm Transformers Are *NOT* Scale-Invariant to Muon Matrix Norms $\|W_\ell\|_F$**:
   - **Un-normed Attention `QK` Logits** ([`attention.py`](../../src/polyglot/model/attention.py) L97–156): Because `polyglot` has no per-head `QK-Norm`, pre-softmax scores $s_{ij} = \langle \mathcal{R}_i W_Q \tilde{x}_i, \mathcal{R}_j W_K \tilde{x}_j\rangle / \sqrt{d_h}$ scale quadratically with $\gamma_{\text{attn}}^2 \|W_Q\|_F \|W_K\|_F / d$.
   - **Scale-Nonlinear `SwiGLU` Gates** ([`ffn.py`](../../src/polyglot/model/ffn.py) L41–43): $\operatorname{SiLU}(z) = z\,\sigma(z)$ transitions from quadratic ($\approx \frac{1}{2}z^2$ for $|z| \ll 1$) to linear ($\approx z$ for $z \gg 1$) as gate pre-activation std $\sigma_z = \gamma_{\text{ffn}}\|W_{\text{gate}}\|_F / \sqrt{d_{\text{ff}}}$ varies across `[0.50, 1.29]`.
   - **Residual-Stream Mixing Ratios** ([`layers.py`](../../src/polyglot/model/layers.py) L39–40, L78–93): In $x_{\ell+1} = x_\ell + f_\ell(\operatorname{RMSNorm}(x_\ell))$, the angular update applied to the *direction* $\hat{x}_\ell$ depends on $\|W_{O,\ell}\|_F / \|x_\ell\|_2$ and $\|W_{\text{down},\ell}\|_F / \|x_\ell\|_2$. This explains *how* post-hoc deflation of Muon's top-64 singular values in `W_R1` can shift output calibration temperature $T^*$ from `0.90 → 0.94` even though $\|h\|_2$ is fixed by `decoder_norm`: weakening late sublayer updates reduces directional concentration $\cos(\hat{h}, \delta\hat{e}_y)$!

### 4.2 Empirical Cross-Optimizer Back-Pressure Table (`outputs/02_interface_impedance_and_cone_audit_cpu.txt` §1)

| Run (`Step`) | `VAL` NLL | `adamw_lr` (`Ratio`) | Muon `\|\|W\|\|_F` (`QK / FFNin`) | Muon Spec $\sigma_1$ | **Muon Stable Rank** ($r_{\text{eff}}$) | **Mean `grad_norm`** | `\|\|E\|\|_F` (`freq / rare` L2) | `dec_norm` $\bar{\gamma}_{\text{dec}}$ | $\beta_{\text{out}}$ | $\beta_{\text{semantic}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`s6_slow_adamw` (`60k`)** | `1.5284` | `2.4e-4` (`73:1`) | `382.6` (`25.7 / 59.6`) | `3.91` | **`80.1`** (`328.1`) | **`0.37`** | `139.3` (`1.12 / 1.06`) | **`1.891`** | `2.053` | `1.419` |
| **`s0_d2z_anchor` (`60k`)** | `1.5057` | `6.0e-4` (`29:1`) | `390.1` (`28.4 / 59.5`) | `4.04` | **`81.5`** (`326.6`) | **`0.31`** | `210.4` (`1.59 / 1.64`) | `1.727` | `2.833` | `1.529` |
| **`s5_fast_adamw` (`60k`)** | **`1.4868`** | **`1.5e-3` (`11.7:1`)** | `395.3` (`30.0 / 59.6`) | `4.05` | **`85.1`** (`327.8`) | **`0.26` (`-29%`)** | **`288.3` (`2.21 / 2.23`)** | **`1.335`** | `3.002` | `1.542` |
| `flagship_tempered_200k` (`199k`) | `1.3754` | `1.5e-3` (`11.7:1`) | `497.0` (`38.1 / 73.7`) | `5.21` | `83.3` (`328.9`) | `0.28` | `265.9` (`2.00 / 2.09`) | `2.447` | `5.075` | `1.519` |
| `flagship_hybrid_200k` (`199k`) | `1.3722` | `1.5e-3` *(knee throttled)* | `431.3` (`33.7 / 63.3`) | `4.77` | `76.8` (`326.1`) | `0.36` | `224.8` (`1.67 / 1.77`) | **`3.205`** | `5.612` | `1.634` |
| `flagship_neocortex_350k` (`350k`) | **`1.2742`** | `9.0e-5` *(revival)* | `632.1` (`46.0 / 93.3`) | `7.74` | `65.7` (`319.3`) | `0.42` | `283.0` (`2.10 / 2.24`) | `2.955` | `6.522` | **`1.950`** |
| `evergreen_carnot_v3` (`190k`) | `1.3535` | `1.15e-3` *(Carnot)* | `302.0` (`20.8 / 45.5`) | `4.10` | `51.7` (`281.0`) | `0.42` | `330.2` (`2.44 / 2.59`) | `1.380` | `3.552` | **`2.106`** |

Holding **100% of Muon hyperparameters fixed** across `s6 → s0 → s5`, accelerating AdamW `6.25×` (`2.4e-4 → 1.5e-3`) raised Muon's own 108-matrix mean Stable Rank from **`80.1 → 81.5 → 85.1`**, eliminated rare-BPE norm starvation (`1.06 < 1.12` in `s6` $\to$ `2.23 ≈ 2.21` in `s5`), relaxed `dec_norm` compensation (`1.891 → 1.335`), cut `grad_norm` by **`-29.7%` (`0.37 → 0.26`)**, and improved `60k` `VAL` NLL by **`-0.0416` nats** (`+0.32 / +0.36` held-out `TEST` BLEU).

---

## 5. Linked Tier-2 Claim — Tied-Embedding Readout Cone Leak & Layer-0 RoPE Geometry

### 5.1 Algebraic Proof: Why $\bar{e}$ Cancels at `lm_head` `softmax` Yet Survives Input `RMSNorm`

Decompose each non-pad tied embedding row $e_v \in \mathbb{R}^d$ ($v = 1, \dots, V-1$) into the **vocabulary-axis common-mode vector** $\bar{e} = \frac{1}{V-1}\sum_{u=1}^{V-1} e_u$ and zero-mean semantic residual $\delta e_v = e_v - \bar{e}$ ($\sum_v \delta e_v = 0$), driven by shared negative-softmax rare-token pushback (Gao et al., 2019):

1. **Exact Shift Cancellation at Output `lm_head` `softmax`**:
   For any decoder readout state $h = \operatorname{decoder\_norm}(x_L) \in \mathbb{R}^d$, $z_v = h^\top e_v = h^\top \bar{e} + h^\top \delta e_v$. Because the scalar shift $c(h) = h^\top \bar{e}$ is independent of token index $v$:
   $$p(v \mid x_L) \;=\; \frac{\exp(h^\top \bar{e} + h^\top \delta e_v)}{\sum_{u} \exp(h^\top \bar{e} + h^\top \delta e_u)} \;=\; \frac{e^{c(h)} \exp(h^\top \delta e_v)}{e^{c(h)} \sum_u \exp(h^\top \delta e_u)} \;\equiv\; \operatorname{softmax}(h^\top \delta e)_v.$$
   Thus `90.6%–91.9%` of $\|E\|_F^2$ sitting in $\bar{e}$ (`200k–350k` runs) contributes **identically zero** to output probabilities; discriminative readout temperature depends solely on $\delta E$ ($\beta_{\text{semantic}}$).

2. **Non-Cancellation Through Input `RMSNorm` Into `E0` and `D0`**:
   In [`Seq2SeqTransformer.encode/decode`](../../src/polyglot/model/transformer.py) (L64, L152–158, L173–183) with `scale_embeddings = False` and `pos_encoding = "rope"` (`encoder_pos = decoder_pos = None`), the exact vector entering `E0.self_attn_norm` and `D0.self_attn_norm` is $x_v = e_v = \bar{e} + \delta e_v$:
   $$\tilde{x}_v \;=\; \operatorname{RMSNorm}_{\gamma_0}(\bar{e} + \delta e_v) \;=\; \sqrt{d}\,\gamma_0 \odot \frac{\bar{e} + \delta e_v}{\|\bar{e} + \delta e_v\|_2 + O(\epsilon)}.$$
   Whenever $\|\bar{e}\|_2^2 \approx 9\,\overline{\|\delta e_v\|_2^2}$ (`90%` cone energy), $\tilde{x}_v$ remains strongly dominated by the common-mode vector $\tilde{e}_{\text{cone}} = \operatorname{RMSNorm}_{\gamma_0}(\bar{e})$.

### 5.2 Three New Forensic Discoveries Inside `outputs/02_interface_impedance_and_cone_audit_cpu.txt` (§2–§3)

Running [`scripts/02_interface_impedance_and_cone_audit_cpu.py`](scripts/02_interface_impedance_and_cone_audit_cpu.py) exposed **three major surprises** that substantially sharpen—and partially correct—[`ARCHITECTURE.md`](../../ARCHITECTURE.md) §1.2 & §3.2:

| Run (`Step`) | $\sigma_1(E)^2 / \|E\|_F^2$ (`MeanCone%`) | Raw Pairwise $\overline{\cos}$ | **Post-`LayerNorm(γ=1)` $\overline{\cos}$** | **Post-`E0_RMS` $\overline{\cos}$** | $\operatorname{corr}(\gamma_{E0}^2, \bar{e}^2)$ | `E0` Cone Gain $\rho(W_Q / W_K / W_V)$ | `E0` vs `E1` Real `QK_std` (`NormEnt`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `s6_slow_adamw` (`60k`) | `51.33%` (`50.70%`) | `0.5152` | **`0.5155`** | `0.4813` | **`-0.5677`** | `1.540 / 1.946 /` **`0.396`** | `5.964 (0.066)` vs `3.260 (0.523)` |
| `s5_fast_adamw` (`60k`) | `73.21%` (`72.69%`) | `0.7301` | **`0.7303`** | `0.5502` | **`-0.4744`** | `1.975 / 2.337 /` **`0.355`** | `3.077 (0.280)` vs `3.061 (0.528)` |
| `flagship_tempered_200k` (`199k`) | `91.03%` (`90.58%`) | `0.9074` | **`0.9073`** | `0.6874` | **`-0.2911`** | `1.919 / 2.508 /` **`0.376`** | `3.622 (0.310)` vs `3.327 (0.534)` |
| `flagship_hybrid_200k` (`199k`) | `91.86%` (`91.09%`) | `0.9148` | **`0.9143`** | `0.7586` | **`-0.2594`** | `1.755 / 2.300 /` **`0.361`** | `3.678 (0.308)` vs `3.005 (0.567)` |
| `flagship_neocortex_350k` (`350k`) | `91.25%` (`90.76%`) | `0.9100` | **`0.9100`** | `0.6300` | **`-0.2832`** | `1.771 / 2.831 /` **`0.262`** | `4.253 (0.288)` vs `3.886 (0.507)` |
| `evergreen_carnot_v3` (`190k`) | `64.83%` (`64.13%`) | `0.6436` | **`0.6429`** | `0.4311` | **`-0.5385`** | `1.829 / 2.252 /` **`0.520`** | `3.056 (0.303)` vs `3.736 (0.536)` |

*(Note: `ARCHITECTURE.md` §1.2 quoted `avg cos(e_v, ē) = 0.957` on `hybrid_200k` and `0.912` on `tempered_120k`, which is the cosine of tokens **with the centroid $\bar{e}$** [$\approx \sqrt{0.9148} = 0.9565$]; exact **pairwise** token-to-token cosine $\overline{\cos}(e_u, e_v)_{u \neq v}$ is the square of the centroid cosine, `0.9148` on `hybrid_200k` and `0.9074` on `tempered_200k`.)*

1. **Discovery A — Refutation of `LayerNorm` (`dim = -1`) as a Readout-Cone Fix (`ARCHITECTURE.md` §1.2 & §3.2 Axis Fallacy)**:
   - `ARCHITECTURE.md` L43 & L102 attribute the input cone leak to `RMSNorm` omitting `LayerNorm`'s mean subtraction, proposing `x <- x - mean(x, dim=-1)` or `LayerNorm` (`Priority A1`) to strip $\bar{e}$.
   - **Algebraic & Empirical Refutation**: $\bar{e} = \frac{1}{V-1}\sum_v e_v \in \mathbb{R}^{512}$ is the **vocabulary-axis (`dim = 0`) centroid**, whose own 512 coordinates already have near-zero scalar mean ($\langle \bar{e}, \mathbf{1}_{512}\rangle \approx 0$). Standard `LayerNorm` subtracts the **feature-axis (`dim = -1`) scalar mean** along $\mathbf{1}_{512}$, leaving `RawPairCos = 0.9100 → Post-LayerNorm Cos = 0.9100` (**`0.00%` cone removal across all 7 checkpoints!**). By contrast, learned `RMSNorm` gain vectors $\gamma_{E0}, \gamma_{D0}$ develop strong negative correlation with $\bar{e}^2$ (`r = -0.26` to `-0.57` in `7/7` runs), *suppressing* high-cone channels and reducing pairwise cosine from `0.9100 → 0.6300` (`neocortex_350k`) and `0.6436 → 0.4311` (`carnot_v3`)! Stripping $\bar{e}$ requires **vocabulary-centroid subtraction** $e_v \leftarrow e_v - \bar{e}$ (or untied `lm_head`), never feature-axis `LayerNorm`.
2. **Discovery B — Asymmetric `W_Q, W_K` Cone Amplification (`1.57×–3.00×`) vs. `W_V` Cone Nulling (`0.26×–0.52×`)**:
   - Measuring the normalized cone gain $\rho(W, \hat{c}_0) = \|W\hat{c}_0\|_2 / (\|W\|_F / \sqrt{512})$ (`1.000` = random isotropic direction) proves that in **every single run**, `E0` and `D0` **`W_V` actively projects out $\hat{c}_0$** ($\rho = 0.262\text{–}0.520$, cutting common-mode energy from `91%` down to `7.3%–22.8%` so static cone bias does not pollute the residual value stream), **whereas `W_Q` and `W_K` actively *amplify* $\hat{c}_0$ by `1.57×–3.00×`** (`76%–92%` post-projection common-mode energy!).
3. **Discovery C — RoPE Relative-Position Harvesting Explains Why `E0 / D0` Amplifies $\hat{c}_0$**:
   - Without RoPE, a constant query/key offset $\bar{q} \cdot \bar{k}$ would be independent of key position $j$ and cancel out of attention `softmax`. **With RoPE** ([`attention.py`](../../src/polyglot/model/attention.py) L128–131), orthogonal block-2D rotations $\mathcal{R}_i^\top \mathcal{R}_j = \mathcal{R}_{j - i}$ convert the token-independent cone vectors $\bar{q} = W_Q \bar{\tilde{x}}$ and $\bar{k} = W_K \bar{\tilde{x}}$ into a **high-gain relative-position attention kernel**:
     $$\frac{\langle \mathcal{R}_i(\bar{q} + \delta q_i),\; \mathcal{R}_j(\bar{k} + \delta k_j)\rangle}{\sqrt{d_h}} \;=\; \underbrace{\frac{\bar{q}^\top \mathcal{R}_{j - i}\,\bar{k}}{\sqrt{d_h}}}_{\text{Pure Relative-Position Bias } K_{\text{pos}}(j - i)} \;+\; \frac{\bar{q}^\top \mathcal{R}_{j-i}\delta k_j + \delta q_i^\top \mathcal{R}_{j-i}\bar{k} + \delta q_i^\top \mathcal{R}_{j-i}\delta k_j}{\sqrt{d_h}}.$$
   - On `32` real validation sentence pairs, `E0` and `D0` realized pre-softmax `QK` logit std (`3.06–4.25`) is actually quite close to `L1..L5` (`2.08–3.89`)—showing naive isotropic `Nom QK_temp` (`2.52` vs. `0.51`) overstated the raw logit-variance gap because `L1..L5` align inputs with $W_Q, W_K$ top singular modes—**yet `E0` and `D0` exhibit `~2×` sharper post-softmax normalized attention entropies (`0.25–0.31` vs. `0.48–0.67` in `L1..L5`)** as Layer-0 heads use $K_{\text{pos}}(j - i)$ for sharp local subword N-gram assembly!

---

## 6. Positioning Against Verified Prior Art

| Prior Work | What Prior Literature Established | What Package `04` Adds / Refines |
| :--- | :--- | :--- |
| **Representation Degeneration Cone** (`Gao et al., ICLR 2019`, `arXiv:1907.12009`) | Rare-token negative softmax gradients drive tied Transformer embeddings into a narrow anisotropic cone, degrading NLG expressiveness. | Proves exact shift cancellation of $\bar{e}$ at `lm_head` `softmax` ($\beta_{\text{semantic}}$ decoupling), exposes why feature-axis `LayerNorm` (`dim=-1`) removes `0.00%` of $\bar{e}$ while `RMSNorm` gains anti-correlate (`r = -0.26..-0.57`), and discovers **asymmetric `W_Q/W_K` amplification + RoPE positional harvesting vs. `W_V` cone nulling** at `E0/D0`. |
| **Low-Rank Adaptation (`LoRA`) & Continual Plasticity** (`Hu et al., ICLR 2022`; `Kirkpatrick et al., PNAS 2017` EWC) | `LoRA` freezes `100%` of $W_0$ and adds rank-$r$ adapters; `EWC` penalizes diagonal Fisher coordinate drift. | Shows that under post-annealing Muon revival, **freezing only the top `k = 64` (`0.85%` of params / `1.56%` of active span, `33.7%` spectral energy)** while leaving the complementary `99.15%` (`Core↔Tail` + `Tail↔Core` + `Tail↔Tail` + `1280`-D FFN nullspace) free preserves full continual plasticity while eliminating principal-core thermal perturbation. |
| **Scaled Hybrid Muon + AdamW** (`Liu et al., 2025` *Moonlight*, `arXiv:2502.16982`) | Matches Muon RMS step size (`0.2√max(m, n)`) to share AdamW's LR and requires decoupled WD on Muon. | Establishes **exact Pre-Norm readout authority separation** (Muon has zero direct scale authority over $\beta_{\text{out}}$) and **reverse cross-optimizer back-pressure** (`6.25×` faster AdamW raises *Muon's* hidden Stable Rank `80.1 → 85.1` and cuts `grad_norm` `-29.7%` at identical Muon settings). |
| **Calibration & Label Smoothing** (`Guo et al., ICML 2017`; `Müller et al., NeurIPS 2019`; `Gneiting & Raftery, JASA 2007`) | Uniform label smoothing prevents logit explosion and clusters penultimate states while inducing $T^* < 1$ under-confidence under proper scoring. | Demonstrates the four-decimal `R1`–`R2` homeostatic convergence identity (`1.36586` vs. `1.36575`, $T^* = 0.903$) and shows how $\beta_{\text{semantic}}$ shifts deterministically (`~1.54 → ~1.95–2.11`) when $\varepsilon$ moves from `0.10` to `0.0385` ($T^* \to 1.00$). |

---

## 7. Six Candid Open Ambiguities & Adversarial Challenges for the Reviewer

1. **Ambiguity 1 — Law 7 Zero-Step Gain (`-0.0135` at `T=1`, `-0.0049` at $T^*$): Functional Circuit Repair vs. Post-Hoc Spectral Damping of Un-Averaged Live Jitter**:
   - Out of `W_R1_lock64`'s `-0.01349`-nat `VAL` drop (`1.36586 → 1.35237`), **`63.5%` (`-0.00857` nats)** disappears once both models are evaluated at their respective optimal temperatures ($T^* = 0.90 \to 0.94$), leaving **`-0.00492` nats (`36.5%`)** of temperature-invariant structural gain.
   - Within `k = 64` `Core↔Core` (`3.86%` of $\|\Delta W_{R1}\|_F^2$), `2.77%` is diagonal singular-value inflation (`+3.28%` mean $\Delta\sigma/\sigma$) and `1.09%` is off-diagonal internal core rotation/shear. Furthermore, unlike `R4` (which evaluates an FP32 `667`-step EMA shadow crystal and *loses* `+0.0026` nats if its `k = 64` core is reverted to $W_0$!), `W_R1` was saved as raw un-averaged live weights at the end of a linear quench.
   - *Challenge*: Separate diagonal-only restoration vs. off-diagonal zero-shear restoration on `W_R1`, and compare against averaging `R1`'s final `5` archived checkpoints (`220k..224k`). Is Law 7's `-0.0049`-nat $T^*$-adjusted gain repairing specific principal-mode damage, or acting as a single-checkpoint low-rank Wiener filter on un-averaged live weights?

2. **Ambiguity 2 — Exact Locked DOF (`0.8523%` vs. `1.5625%`) & the `46%` Rectangular SwiGLU Nullspace Share**:
   - `OPTIMIZER_LAWS_AND_DYNAMICS.md` §5.4 L393 writes `98.44% (1 - 0.125^2 = 51.09M / 51.90M)`, applying the square `512 × 512` ratio $(64/512)^2 = 1.5625\%$ to all `51.90M` Muon parameters. In reality, `Trainer` locks $64 \times 64$ entries even on `1792 × 512` FFN matrices (`0.4464%`), so only **`0.8523%` (`442,368 / 51,904,512`)** of Muon parameters were locked in `R2`, and **`45.86%–47.07%` of total $\|\Delta W\|_F^2$ occurred in the `1,280`-D rectangular SwiGLU nullspace** orthogonal to $W_0$'s entire `512`-mode active span!
   - *Challenge*: In [`scripts/03_zero_step_svd_graft_eval.py`](scripts/03_zero_step_svd_graft_eval.py), what happens at **`k = 512`** (which restores `100%` of $W_0$'s `512 × 512` active singular span across all 108 matrices while keeping `W_R1`'s `1,280`-D FFN nullspace updates and AdamW updates)? How much of `R1`'s `-0.0098`-nat $T^*$ revival gain lives inside the `512 × 512` span vs. the `1,280`-D SwiGLU nullspace?

3. **Ambiguity 3 — `R2`'s `87.41%` Peak 5-Axis Mastery vs. Exact `83.70%` `@Best-NLL` Tie With `R1` (+ Ledger Typo Audit)**:
   - In `backfill_cache.json`, `R2` achieved **`87.41%` (`28/32` Beam-4)** on an intermediate `best_bleu.pt` snapshot at `s = 204,000` (vs. `R1`'s `85.56%`, `27/32` Beam-4 at `s = 204,000`), and `R3` tied `87.41%` (`28/32` Beam-4 at `s = 201,000`). However, at the final converged `best.pt @ s = 224,000`, **`R1` and `R2` achieve the exact same `83.70%` (`27/32`) Beam-4 Mastery across all five individual axes** (`Semantic 76.8%`, `Syntactic 82.0%`, `Pragmatic 88.0%`, `Lexical 85.7%`, `Morphology 85.5%`), and tie on online greedy Mastery (`83.83% @ 219k`).
   - Also note three minor transcription slips in [`docs/RESEARCH_LOG.md`](../../docs/RESEARCH_LOG.md) L19 (`PR-01` backfill): `revival_r2_svd_core_lock` (actual dir: `revival_r2_svd_corelock`), `28/32 greedy` (actual: `beams=4`), and `VAL NLL = 1.3688` (actual: `1.3659` BF16 / `1.36575` FP64).
   - *Challenge*: Given `1`-probe discrete granularity (`~3.1%` per probe) across `25` evaluated checkpoints and the exact `224k` tie, is `R2`'s `+1.85%` peak Mastery edge at `204k` statistically meaningful evidence of circuit protection, or mid-quench discrete threshold noise?

4. **Ambiguity 4 — Law 8 Servo Attribution: `RMSNorm` $\gamma_\ell$ (`+0.42%`) Fails to Restore $\gamma_\ell \sigma_1(W_\ell)$ (`-3.8%` to `-6.7%`)**:
   - As proven in Section 3.2, hidden `RMSNorm` gains $\gamma_\ell$ moved in the predicted upward direction in `26/32` layers (`p < 0.001` sign test), **but compensated `< 10%` of `R2`'s lower $\sigma_1(W_\ell)$**, violating the literal equation $\gamma_\ell \sigma_1(W_\ell) = \text{const}$ in `OPTIMIZER_LAWS_AND_DYNAMICS.md` §5.5!
   - *Challenge*: Formulate the exact replacement law for §5.5. Specifically, verify how final `decoder_norm` scale invariance ($\beta_{\text{semantic}} = 1.5794$ vs. $1.5783$) fixes output magnitude directly while `Core↔Tail` adaptation (`+25.7%` energy share) + sublayer-to-residual mixing ratios restore final hidden-state directional concentration $\cos(\hat{h}_{\text{dec}}, \delta\hat{e}_y)$.

5. **Ambiguity 5 — Is $\beta_{\text{semantic}} \approx 1.60\text{–}1.68$ an Architectural Invariant (`ARCHITECTURE.md` §1.2) or a Label-Smoothing Thermostat Value?**:
   - `ARCHITECTURE.md` §1.2 L42 claims *"true discriminative inverse-temperature $\beta_{\text{semantic}} = \overline{\|\delta e_v\|}_2 \cdot \bar{\gamma}_{\text{dec}} \approx 1.60\text{–}1.68$ is invariant across runs"*.
   - Yet Table 4.2 shows $\beta_{\text{semantic}}$ ranges from **`1.419`** (`s6_slow_adamw`, AdamW-starved) $\to$ **`1.519–1.634`** (all converged $\varepsilon = 0.10$ runs: `s0, s5, tempered_200k, hybrid_200k, R1, R2`) $\to$ **`1.758`** (`R3`, $\varepsilon_{\text{eff}} = 0.0325$) $\to$ **`1.950`** (`neocortex_350k`, $\varepsilon = 0.0385$) $\to$ **`2.106`** (`evergreen_carnot_v3`, $\varepsilon = 0.0385$, `Homeo E ≤ 320`)!
   - *Challenge*: Verify whether $\beta_{\text{semantic}}$ is actually controlled by the **target posterior entropy of $\varepsilon$** (Law 8/9) plus model accuracy (sharper conditional distributions at lower NLL support larger $\beta_{\text{semantic}}$ at $T^* = 1$), rather than being a fixed architectural constant.

6. **Ambiguity 6 — The `LayerNorm` Axis Bug in `ARCHITECTURE.md` Priority `A1` & Whether Stripping $\bar{e}$ Helps or Hurts Layer-0 RoPE Heads**:
   - Section 5.2 proved two things: (a) feature-axis `LayerNorm` (`x - x.mean(dim=-1)`) removes **`0.00%`** of the vocabulary cone $\bar{e}$ (`0.9100 → 0.9100`), so `ARCHITECTURE.md` §1.2 & §3.2 (`Priority A1`) conflated `dim = -1` channel centering with `dim = 0` vocabulary centering; and (b) `E0` and `D0` `W_Q, W_K` actively **amplify** the surviving cone (`1.57×–3.00×`) while `W_V` nulls it (`0.26×–0.52×`), turning $\bar{q}^\top \mathcal{R}_{j-i}\bar{k}$ into a sharp RoPE relative-position kernel (`NormEnt = 0.25–0.31`).
   - *Challenge*: Inspect the `8` individual attention heads ($h = 0..7$) of `E0` and `D0` on CPU! Do all 8 heads amplify $\hat{c}_0$ equally, or does Layer 0 split cleanly into **cone-driven RoPE positional heads** vs. **cone-orthogonal lexical heads**? Based on that head-level decomposition, should `Priority A1` in `ARCHITECTURE.md` replace feature-mean centering with **untied `lm_head` / explicit vocabulary-EMA centering $e_v - \bar{e}$ + `QK-RMSNorm`**, or does untying/centering require a learnable per-head positional bias (`q_bias, k_bias`) so Layer 0 does not lose its RoPE relative-position anchor?
