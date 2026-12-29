# Package `04`: Singular-Subspace Plasticity (Law 7), `decoder_norm` Gauge & 3-Width $d^{-1/2}$ Homeostasis (Law 8), & Hybrid Interface / RoPE Cone Geometry (Law 3 & `Gao ↔ Barbero` Bridge)

*Prepared by Review Packager 04 (refreshed through `PR-14`) for independent external peer review of [`docs/OPTIMIZER_LAWS_AND_DYNAMICS.md`](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) (§3.3, §5.4–5.6, §6.5–6.6), [`ARCHITECTURE.md`](../../ARCHITECTURE.md) (§1.2, §3.2, §7.2–7.3), [`docs/RESEARCH_LOG.md`](../../docs/RESEARCH_LOG.md) (`PR-01`, `PR-07..14`), and [`paper/NOVELTY_AND_PRIOR_ART.md`](../../paper/NOVELTY_AND_PRIOR_ART.md) (Master Matrix & Area 6).*

---

## 1. Architectural Context & Interlocking Geometry of the Four Claims

In `polyglot` (`60,309,504`-parameter baseline Pre-Norm `6E-6D` bidirectional `da <-> en` Transformer in [`src/polyglot/model/transformer.py#L57-L103`](../../src/polyglot/model/transformer.py#L57-L103) and [`transformer.py#L143-L202`](../../src/polyglot/model/transformer.py#L143-L202), scaled across `25.76M` `4E-4D` `d=384` and `118.65M` `8E-8D` `d=640` in `PR-13/14`), `HybridMuonAdamW` ([`src/polyglot/optim/muon.py#L988-L1023`](../../src/polyglot/optim/muon.py#L988-L1023), [`muon.py#L1089-L1125`](../../src/polyglot/optim/muon.py#L1089-L1125)) partitions trainable parameters across two geometrically distinct optimizers:

| Subsystem (`60.31M` Baseline) | Tensor Shapes (`Count`) | Parameters (`Share`) | Optimizer & Decay Rule | Geometric Role |
| :--- | :--- | ---: | :--- | :--- |
| Attention `Q, K, V, O` (`Enc Self`, `Dec Self`, `Dec Cross`) | `512 × 512` (`72`) | `18,874,368` (`31.30%`) | **Muon** (`Polar Express(8)` + `NorMuon`) | Square orthogonal subspace routing (`bias = False`) |
| SwiGLU `w_gate`, `w_up` (`Enc` + `Dec`) | `1792 × 512` (`24`) | `22,020,096` (`36.51%`) | **Muon** (`lr_scale = √3.5 = 1.8708`) | Rectangular expansion into `1792`-D gated memory |
| SwiGLU `w_down` (`Enc` + `Dec`) | `512 × 1792` (`12`) | `11,010,048` (`18.26%`) | **Muon** (`lr_scale = 1.0`) | Rectangular projection back to `512`-D residual stream |
| Shared Byte-BPE Embedding & Tied `lm_head` | `16384 × 512` (`1`) | `8,388,608` (`13.91%`) | **AdamW** (`adamw_decay` / `Homeo E`) | Sparse input coordinate lookup & dense logit readout |
| Pre-Norm & Final `RMSNorm` Gain Vectors | `512` (`32`) | `16,384` (`0.03%`) | **AdamW** (`adamw_nodecay`, **`wd = 0.0`**) | Per-channel sublayer gain valves & output thermostat |

The four claims packaged here describe **how singular subspaces inside the `108` Muon operators interact with the `33` surrounding AdamW boundary tensors (`shared_embedding` + `32` `RMSNorm` vectors)**:
1. **Law 7 (Tier-1)**: Inside a converged crystal (`flagship_tempered_200k/best.pt`, `s = 199,000`), how post-annealing continual plasticity distributes across the **four singular quadrants** of each Muon matrix $W_0 = U \Sigma V^\top$ (plus the `1,280`-D rectangular SwiGLU nullspace), why perturbing the top `k = 64` (`12.5%` rank) principal core incurs a temperature-invariant structural NLL penalty, and what happens when $U_{64}^\top W(t) V_{64} \equiv \Sigma_{64}$ is locked post-hoc (`0` gradient steps) vs. in-situ (`25,000` steps in `revival_r2_svd_corelock`).
2. **Law 8 (Linked Tier-2, Expanded With `PR-10..14` Gauge & 3-Width Proofs)**: Why unlocking (`R1`) vs. locking (`R2`) the top-64 singular core in-situ under $\varepsilon = 0.10$ converges to the **exact same four-decimal `VAL` NLL (`1.36586` vs. `1.36575`, $T^* = 0.903$)**; why un-decayed `decoder_norm` (`wd = 0`) **gauge-cancels `||E||_F` sphere-cap compression** under `ls = 0.0` (`PR-10/11`, locking $T^* \in [1.061, 1.065]$); and how `decoder_norm` **self-scales automatically as $d_{\text{model}}^{-1/2}$** across a `5.55×` circuit-parameter span (`d = 384 → 512 → 640`, `PR-13/11/14`, `+0.78%` match at `d = 640`) without manual $\mu\text{P}$ `1/d` output multipliers!
3. **Law 3 (Linked Tier-2)**: Why `decoder_norm` (`RMSNorm`) strips Muon of all direct algebraic authority over output logit magnitude ($\beta_{\text{out}} = \overline{\|e_v\|}_2 \cdot \bar{\gamma}_{\text{dec}}$), while AdamW's step rate exerts **reverse cross-optimizer back-pressure** on Muon's own hidden Stable Rank (`80.1 → 85.1`) and gradient norms (`-29.7%`).
4. **`Gao (2019) ↔ Barbero (ICLR 2025)` Readout-Cone Bridge (Linked Tier-2)**: Why feature-axis `LayerNorm` (`dim = -1`) removes **`0.00%`** of `Gao et al. (2019)`'s tied-embedding cone $\bar{e}$ (`dim = 0`) across all widths (`d = 384, 512, 640`), and how bias-free (`bias = False`) Layer-0 attention splits asymmetrically—`W_V` projecting out $\hat{c}_0$ (`0.26×–0.79×`) while `W_Q, W_K` actively amplify $\hat{c}_0$ (`1.57×–3.64×`, per-head product `2.68×–11.81×`)—to physically supply `Barbero et al. (ICLR 2025, Theorem 5.3)`'s constant RoPE positional carrier!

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
> In [`src/polyglot/training/trainer.py#L336-L358`](../../src/polyglot/training/trainer.py#L336-L358) (`L347`):
> ```python
> k_rank = max(1, min(min(m_dim, n_dim) - 1, int(round(min(m_dim, n_dim) * ratio))))
> ```
> For **both** square (`512 × 512`) and rectangular (`1792 × 512`, `512 × 1792`) matrices, $\min(m, n) = 512$, so `svd_lock_rank_ratio = 0.125` sets $k = 64$ and locks $64 \times 64 = 4{,}096$ linear invariants per matrix:
> - Inside the $512 \times 512$ active singular span $U^\top \Delta W V$, `Core↔Core` occupies $64^2 / 512^2 = \mathbf{1.5625\%}$ (`98.4375%` complement—the percentage cited in [`OPTIMIZER_LAWS_AND_DYNAMICS.md`](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) §5.4 L393).
> - Across all **`51,904,512` actual Muon parameters**, however, $108 \times 4{,}096 = \mathbf{442{,}368}$ locked degrees of freedom represent only **`0.8523%`** of total parameters (**`99.1477%` = `51,462,144` parameters remain completely free**, already noted in [`paper/NOVELTY_AND_PRIOR_ART.md`](../../paper/NOVELTY_AND_PRIOR_ART.md) Area 5 L100!), because on a `1792 × 512` SwiGLU matrix $4{,}096 / 917{,}504 = 0.4464\%$, and $P_\perp$ (for `w_gate, w_up`) or $Q_\perp$ (for `w_down`) additionally contains a `1,280`-dimensional orthogonal nullspace (`1792 - 512 = 1280`) carrying `45.86%–47.07%` of $\|\Delta W\|_F^2$ ([`outputs/01_svd_four_quadrant_audit_cpu.txt`](outputs/01_svd_four_quadrant_audit_cpu.txt) L13–22, L31–61; note via `Review 04` §2.2 that this `~46%` share matches the isotropic dimension-count expectation `48.7%–49.1%` weighted by FFN squared updates, rather than preferential nullspace enrichment, and `R1_core512` / `R1_nullOnly` in [`outputs/R04_law7_attribution_gpu.txt`](outputs/R04_law7_attribution_gpu.txt) prove in-span and nullspace updates are co-adapted and non-separable).

### 2.2 Exact Implementation of Zero-Step & In-Situ SVD Core-Lock (`trainer.py`)

Both post-hoc core restoration and in-situ locking enforce the affine manifold invariant $U_k^\top W V_k = \Sigma_k$:
1. **Pre-Clip Gradient Projection** ([`src/polyglot/training/trainer.py#L1054-L1067`](../../src/polyglot/training/trainer.py#L1054-L1067), invoked at [`#L1229`](../../src/polyglot/training/trainer.py#L1229) before `clip_grad_norm_` and `optimizer.step()`):
   $$G_\perp = G - U_k (U_k^\top G V_k) V_k^\top.$$
   *(Note: Even when $U_k^\top G_\perp V_k \equiv 0$, polynomial matrix-sign orthogonalization $\operatorname{polar}(B_t)$ mixes `Core↔Tail` and `Tail↔Core` cross-terms back into `Core↔Core` at third/fifth order $B_t (B_t^\top B_t)$! Therefore gradient projection alone would NOT preserve $U_k^\top W_t V_k = \Sigma_k$ under Muon.)*
2. **Exact Post-Step Affine Projection** ([`src/polyglot/training/trainer.py#L1092-L1098`](../../src/polyglot/training/trainer.py#L1092-L1098), invoked at [`#L1245`](../../src/polyglot/training/trainer.py#L1245) after `optimizer.step()` and elastic crystal-spring `lerp_`):
   $$W_{\text{fixed}} = W + U_k \big(\Sigma_k - U_k^\top W V_k\big) V_k^\top \quad\implies\quad U_k^\top W_{\text{fixed}} V_k \equiv \Sigma_k.$$
   Verified directly on `checkpoints/revival_r2_svd_corelock/best.pt` ([`outputs/01_svd_four_quadrant_audit_cpu.txt`](outputs/01_svd_four_quadrant_audit_cpu.txt) L81–88; [`outputs/04_law8_gauge_and_3width_servo_cpu.txt`](outputs/04_law8_gauge_and_3width_servo_cpu.txt) L9–15): total 108-matrix residual $\|U_{64}^\top W_{R2} V_{64} - \Sigma_{64}\|_F = \mathbf{3.914 \times 10^{-2}}$ out of $\|\Sigma_{64}\|_F = 288.5101$ (**`0.0136%` relative error**, per-matrix mean `3.66e-3`, max `5.41e-3` vs. unlocked `R1`'s `12.934` = `4.483%`), matching the exact `10`-bit-mantissa TensorFloat-32 (`allow_tf32=True`, $2^{-10} \approx 9.8 \times 10^{-4}$) precision floor of `torch.bmm` on RTX 5090 Tensor Cores.

### 2.3 Empirical Four-Quadrant Displacement & Zero-Step Restoration Tables

From [`outputs/01_svd_four_quadrant_audit_cpu.txt`](outputs/01_svd_four_quadrant_audit_cpu.txt) (base crystal $W_0 = \text{flagship\_tempered\_200k/best.pt}$, $\|W_0\|_F = 496.995$, `VAL = 1.3755`, `TEST = 1.3566`):

| Revival Run (`@ best.pt`) | $\|\Delta W\|_F$ (`Chord`) | `1280`-D FFN Nullspace Share | `k = 64` `Core↔Core` (`Diag / Shear`) | `k = 64` `Core↔Tail` | `k = 64` `Tail↔Core` | `k = 64` `Tail↔Tail` | `k = 64` Mean $\Delta\sigma_{1..64}/\sigma$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`R1` (`tikhonov_spring`)** | `65.84` (`7.19°`) | `45.86%` | **`3.86%`** (`2.77% / 1.09%`) | `6.92%` | `11.28%` | `77.94%` | **`+3.276%`** |
| **`R2` (`svd_corelock`, `k=64`)** | `65.08` (`7.32°`) | `47.07%` | **`0.00%`** (`0.00% / 0.00%`) | **`8.70%`** | **`11.93%`** | **`79.37%`** | **`-0.000%`** |
| **`R3` (`zpd_kl_practice`)** | `65.33` (`7.22°`) | `46.63%` | `3.06%` (`1.95% / 1.11%`) | `7.00%` | `11.56%` | `78.38%` | `+2.753%` |
| **`R4` (`neocortex_ema`)** | `99.86` (`10.75°`) | `46.47%` | `3.52%` (`2.47% / 1.05%`) | `6.84%` | `11.10%` | `78.54%` | `+4.789%` |
| `resurrect_300k` *(un-gated)* | `351.58` (`39.33°`) | `39.60%` | `2.40%` (`1.26% / 1.14%`) | `7.45%` | `10.17%` | `79.98%` | `-11.069%` |

*(Note on `||W_0||_F` & chord angle: `OPTIMIZER_LAWS_AND_DYNAMICS.md` §5.2–5.4 reported `||W||_F` summing all `109` 2D tensors including `shared_embedding.weight`; over the exact `108` Muon-routed matrices, `||W_0||_F = 496.995`, `||W_R1||_F = 514.761`, `||W_R2||_F = 508.147`, and `||W_R1 - W_0||_F = 65.836` [`7.19°` chord]. At `k = 256`, `R1`'s `Core↔Core` is `17.81%` vs. `82.19%` complement [`15.37% + 33.09% + 33.73%`], matching `§5.4`'s `82.28%` within rounding.)*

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

## 3. Linked Tier-2 Claim — Law 8: Pre-Norm `RMSNorm` Homeostasis, Exact `decoder_norm` Gauge Invariance, & 3-Width $d_{\text{model}}^{-1/2}$ Automatic Readout Servo

### 3.1 Part I — The `0.0001`-Nat `R1`-vs-`R2` Convergence Equivalence Under $\varepsilon = 0.10$ Label Smoothing

`revival_r1_tikhonov_spring` (`svd_lock_rank_ratio: 0.0`) and `revival_r2_svd_corelock` (`svd_lock_rank_ratio: 0.125`, `k = 64`) shared 100% identical data order, seed (`42`), learning rates (`muon_lr = 1.2e-3`, `adamw_lr = 1.0e-4`), Tikhonov gate (`2.5`, [`muon.py#L503-L526`](../../src/polyglot/optim/muon.py#L503-L526)), elastic anchor (`0.08`), and label smoothing ($\varepsilon = 0.10$). Across the final `7,000` steps of quenching (`metrics.jsonl`), their trajectories locked onto the **exact same four-decimal asymptote**:

| Step | `218k` | `219k` | `220k` | `221k` | `222k` | `223k` | **`224k` (BF16 / Exact FP64)** | **`TEST` (`T=1.0`)** | **`VAL` (`T*=0.90`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`R1` (Free Core)** | `1.3760` | `1.3733` | `1.3714` | `1.3697` | `1.3681` | `1.3670` | **`1.3658` (`1.36586`)** | **`1.34683`** | **`1.33750`** |
| **`R2` (`k = 64` Locked)** | `1.3760` | `1.3733` | `1.3715` | `1.3696` | `1.3681` | `1.3670` | **`1.3659` (`1.36575`)** | **`1.34698`** | **`1.33752`** |

Auditing all `32` `RMSNorm` vectors, `108` Muon spectral norms, and `shared_embedding` between `W_0`, `R1`, and `R2` ([`outputs/01_svd_four_quadrant_audit_cpu.txt`](outputs/01_svd_four_quadrant_audit_cpu.txt) L95–148) reveals **two distinct findings—one confirming Law 8's homeostatic thermostat, and one sharpening its internal mechanics**:
1. **Directional `RMSNorm` & `Core↔Tail` Compensation Confirmed**: Hidden `RMSNorm` gains $\gamma_\ell$ shifted upward in **`26 / 32` layers** in `R2` relative to `R1` (`mean +0.4208%`, led by attention norms `+0.50%` to `+0.97%`), while `R2` simultaneously routed **`+25.7%` more fractional displacement energy into `Core↔Tail`** (`8.70%` vs. `6.92%`).
2. **Important Correction to Monograph §5.5's `γ_ℓ σ_1(W_ℓ) == const` Formula**: `OPTIMIZER_LAWS_AND_DYNAMICS.md` L410 states that $\gamma_\ell$ re-establishes *"the exact same effective block gain $\gamma_\ell \sigma_1(W_\ell)$"*. Direct tensor measurement shows `+0.42%` in $\gamma_\ell$ offsets **less than `10%`** of `R2`'s `-3.74%` to `-7.35%` smaller $\sigma_1(W_\ell)$ (`QK` $\gamma\sigma_1$: `2.942` vs. `3.151`, **`-6.63%`**; `FFNin` $\gamma\sigma_1$: `4.552` vs. `4.879`, **`-6.70%`**)! Instead, output logit scale is held identical to **`0.07%`** right at the AdamW readout boundary (`R1` $\beta_{\text{semantic}} = 1.5794$ vs. `R2` $\beta_{\text{semantic}} = 1.5783$; `dec_norm_γ = 2.5172` vs. `2.5152`), while `R2`'s attention-norm bump + `Core↔Tail` co-adaptation restore the exact directional alignment $\cos(\hat{h}_{\text{dec}}, \delta\hat{e}_y)$ of the final normalized hidden state!

### 3.2 Part II — Four-Run Empirical Resolution of `decoder_norm` Gauge Invariance & 3-Width $d_{\text{model}}^{-1/2}$ Automatic Readout Transfer (`PR-10`, `PR-11`, `PR-13`, `PR-14`)

Why did `decoder_norm` lock $\beta_{\text{semantic}}$ to `0.07%` between `R1` and `R2`—and what happens when we actively compress the embedding sphere cap (`Homeo E: 320 → 300`) or vary model width (`d_model: 384 → 512 → 640`) under **pure proper-scoring cross-entropy (`label_smoothing = 0.0`)**?

Because [`HybridMuonAdamW`](../../src/polyglot/optim/muon.py#L1089-L1125) routes 1D `RMSNorm` weights to `adamw_nodecay` (**`weight_decay = 0.0`**), `decoder_norm.weight` $\gamma_{\text{dec}} \in \mathbb{R}^{d}$ experiences **zero restoring pull toward `1.0` or `0.0`**. Writing $u = x_L / \operatorname{rms}(x_L)$ ($\|u\|_2 = \sqrt{d}$) so $z_v = \langle \gamma_{\text{dec}} \odot u,\, \delta e_v\rangle + \text{const}$, the radial stationarity condition along $\gamma_{\text{dec}} = \bar{\gamma}_{\text{dec}}\,\hat{\gamma}$ on training minibatches is:
$$\bar{\gamma}_{\text{dec}}\,\frac{\partial \mathcal{L}_{\text{train}}}{\partial \bar{\gamma}_{\text{dec}}} \;=\; \mathbb{E}_{\text{train}}\!\left[\sum_{v=1}^V \big(p_\theta(v \mid x) - q_{\varepsilon}(v \mid y)\big)\,z_v\right] \;=\; 0.$$
Under pure cross-entropy ($\varepsilon = 0$, $q_0(v \mid y) = \mathbb{1}[v = y]$), this forces $\mathbb{E}_{\text{train}}[z_y - \mathbb{E}_{p_\theta}[z_v]] = 0$—i.e., **training-set optimal temperature $T^*_{\text{train}} \equiv 1.000$** (in `model.train()` mode on the training distribution at stationarity; `NormFace`, Wang et al., 2017)! This stationarity identity provides a **post-hoc explanation** for two empirical observations in [`outputs/04_law8_gauge_and_3width_servo_cpu.txt`](outputs/04_law8_gauge_and_3width_servo_cpu.txt) (§2–§3):

1. **Post-Hoc Readout-Scale Degeneracy Across `||E||_F` Sphere Caps (`PR-10` / `PR-08` `E ≤ 320` vs. `PR-11` / `PR-12` `E ≤ 300` → `250k`)**:
   - In `PR-11` (`flagship_evergreen_gold_v3`, [`RESEARCH_LOG.md`](../../docs/RESEARCH_LOG.md) L164–176, L248–252), we pre-registered that shrinking `homeostatic_adamw_norm: 320 → 300` (`320 / 1.0624 ≈ 301`) would lower multi-epoch `VAL` $T^*$ from `PR-08`'s `1.0624` down to `1.000` — **and that pre-registered calibration sub-prediction was strictly `FALSIFIED`**.
   - **Post-Hoc Mechanistic Explanation (Readout-Scale Servo, Not Full Network Symmetry)**: Tightening `Homeo E ≤ 300` compressed `||E||_F` (`337.00 [PR-10 @ 60k] → 317.30 [PR-11 @ 60k] → 309.73 [@ 249k]`, `VAL` NLL `1.3154`, `TEST` NLL `1.3029` [`1.2962` at $T^*$]), while un-decayed `decoder_norm` expanded (`1.1906 [PR-10 @ 60k] → 1.2909 [PR-11 @ 60k] → 1.4208 [@ 80k] → 1.5300 [@ 100k] → 1.8913 [@ 187k] → 1.9544 [@ 204k] → 2.1045 [@ 249k]`), leaving `VAL` $T^*$ at `1.0613 (@ 100k) → 1.0655 (@ 249k)` (matching `PR-08`'s `1.0624` and `PR-12`'s `1.0607`). Because `E` is tied to input embeddings (changing Layer-0 residual mixing ratios), $(E, \gamma_{\text{dec}}) \mapsto (\alpha E, \alpha^{-1}\gamma_{\text{dec}})$ is a **readout-scale degeneracy / servo**, not an exact full-network symmetry.

2. **Three-Width Readout Scaling Under Width-Invariant `||E||_F ≤ 300` (Fitted Exponent `-0.38` Across `3` Snapshot Points, Consistent With the Cap-Implied $\bar{\gamma}_{\text{dec}}\sqrt{d} \approx \text{const}$ Identity; `PR-13 / PR-11 / PR-14` at `s = 80,000`)**:
   - Across `PR-13` (`25.76M`, `4E+4D`, `d = 384`), `PR-11` (`60.31M`, `6E+6D`, `d = 512`), and `PR-14` (`118.65M`, `8E+8D`, `d = 640`) (`19.47M → 51.92M → 108.16M`, [`ARCHITECTURE.md`](../../ARCHITECTURE.md) §7.2–7.3), all three runs used identical `Homeo E = 300.0` (`||E||_F ∈ [309.4, 313.5]`), `ls = 0.0`, `muon_lr = 0.0060`, `adamw_lr = 0.00115`, and dimensionless `W_cap = 1.125 × ||W_0(N)||_F`:

   | Scale Arm (`s = 80,000` Matched) | `d_model` (`Layers`, `Heads`) | Non-Embed Circuit (`Total`) | `\|\|W\|\|_F / W_cap` (`Ratio`) | `\|\|E\|\|_F` | **Observed $\bar{\gamma}_{\text{dec}}$** | **Cap-Id $d^{-1/2}$ from `d=512`** | $\bar{\gamma}_{\text{dec}}\sqrt{d_{\text{model}}}$ | `VAL` NLL (`TEST` NLL) | **`VAL` $T^*$** |
   | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
   | **`PR-13` (`scale_26m`)** | **`384`** (`4E+4D`, `H=6`) | `19.47M` (`25.76M`) | `214.98 / 212.7` (**`1.0107`**) | `309.43` | **`1.5578`** | `1.6406` (`-5.05%`) | **`30.53`** | `1.5272` (`1.5065`) | **`1.0715`** |
   | **`PR-11` (`gold_v3 @ 80k`)** | **`512`** (`6E+6D`, `H=8`) | `51.92M` (`60.31M`) | `302.91 / 300.0` (**`1.0097`**) | `313.48` | **`1.4208`** | `1.4208` *(anchor)* | **`32.15`** | `1.3686` (`1.3547`) | **`1.0634`** |
   | **`PR-14` (`scale_119m`)** | **`640`** (`8E+8D`, `H=10`) | `108.16M` (`118.65M`) | `390.63 / 387.1` (**`1.0091`**) | `313.29` | **`1.2807`** | `1.2708` (`+0.78%`) | **`32.40`** | **`1.2833` (`1.2707`)** | **`1.0591`** |

   - Fixing a width-invariant cap $\|E\|_F \approx 311$ fixes $\|e_v\|_2 \approx 2.43$ across widths while $\|h\|_2 \approx \bar{\gamma}_{\text{dec}}\sqrt{d_{\text{model}}}$, so comparable target logit sharpness dimensionally implies $\bar{\gamma}_{\text{dec}}\sqrt{d} \approx \text{const}$. Across these `3` matched-80k snapshots (where depth `4/6/8` and NLL `1.527/1.369/1.283` co-vary with width and $\bar{\gamma}_{\text{dec}}$ remains non-stationary, growing `+48.1%` to `2.1045` by `249k` at `d = 512`), the 3-point OLS log-log slope is **`-0.3804`** (`Tier 4` cap-implied observation; no cross-width LR-transfer grid was run).

---

## 4. Linked Tier-2 Claim — Law 3: Hybrid Muon:AdamW Interface Impedance & Scale Sensitivity

### 4.1 Exact Algebraic Proof of Muon Readout Scale Cancellation vs. Internal Scale Sensitivity

In [`Seq2SeqTransformer.decode`](../../src/polyglot/model/transformer.py#L162-L202) (`L199–201`) and [`RMSNorm.forward`](../../src/polyglot/model/norm.py#L17-L38) (`L33–34`), final decoder residual states $x_L \in \mathbb{R}^{d}$ map to vocabulary logits $z \in \mathbb{R}^V$ via:
$$h = \operatorname{RMSNorm}_{\gamma_{\text{dec}}}(x_L) = \gamma_{\text{dec}} \odot \frac{x_L}{\sqrt{\frac{1}{d}\|x_L\|_2^2 + \epsilon}}, \qquad z_v = \langle h,\, e_v\rangle \quad (v = 1, \dots, V).$$

1. **Zero Direct Muon Authority Over Output Logit Scale**: For $\|x_L\|_2^2 / d \gg \epsilon = 10^{-6}$, $\operatorname{RMSNorm}$ is **strictly homogeneous of degree `0`** in $x_L$: multiplying $x_L \mapsto \alpha x_L$ ($\alpha > 0$) leaves $h$ **identically unchanged**, fixing $\|h\|_2 = \sqrt{d}\,\operatorname{rms}(\gamma_{\text{dec}})$. Output logit magnitude is governed **100% by AdamW** (`shared_embedding` rows $e_v$ and `decoder_norm` $\gamma_{\text{dec}}$):
   $$\beta_{\text{out}} \;\triangleq\; \overline{\|e_v\|}_2 \cdot \bar{\gamma}_{\text{dec}}, \qquad \beta_{\text{semantic}} \;\triangleq\; \overline{\|e_v - \bar{e}\|}_2 \cdot \bar{\gamma}_{\text{dec}}.$$
2. **Where Pre-Norm Transformers Are *NOT* Scale-Invariant to Muon Matrix Norms $\|W_\ell\|_F$**:
   - **Un-normed Attention `QK` Logits** ([`src/polyglot/model/attention.py#L94-L160`](../../src/polyglot/model/attention.py#L94-L160)): With no per-head `QK-Norm`, pre-softmax scores $s_{ij} = \langle \mathcal{R}_i W_Q \tilde{x}_i, \mathcal{R}_j W_K \tilde{x}_j\rangle / \sqrt{d_h}$ scale quadratically with $\gamma_{\text{attn}}^2 \|W_Q\|_F \|W_K\|_F / d$.
   - **Scale-Nonlinear `SwiGLU` Gates** ([`src/polyglot/model/ffn.py#L21-L45`](../../src/polyglot/model/ffn.py#L21-L45)): $\operatorname{SiLU}(z) = z\,\sigma(z)$ transitions from quadratic ($\approx \frac{1}{2}z^2$ for $|z| \ll 1$) to linear ($\approx z$ for $z \gg 1$) as $\sigma_z = \gamma_{\text{ffn}}\|W_{\text{gate}}\|_F / \sqrt{d_{\text{ff}}}$ varies across `[0.50, 1.29]`.
   - **Residual-Stream Mixing Ratios** ([`src/polyglot/model/layers.py#L15-L94`](../../src/polyglot/model/layers.py#L15-L94)): In $x_{\ell+1} = x_\ell + f_\ell(\operatorname{RMSNorm}(x_\ell))$, directional updates to $\hat{x}_\ell$ scale with $\|W_{O,\ell}\|_F / \|x_\ell\|_2$ and $\|W_{\text{down},\ell}\|_F / \|x_\ell\|_2$ (and `decoder_norm` $\gamma_{\text{dec}}$ is itself strongly anisotropic, e.g. `CV ≈ 20%`, `max/mean ≈ 3.1×` on `gold_v3`, so Muon also affects $\|h\|_2$ via channel-energy allocation). In `W_R1_core64`, reverting off-diagonal core shear *increases* effective logit concentration / sharpness on an $\varepsilon = 0.10$-underconfident model, moving $T^*$ upward from `0.915 → 0.928` (`Review 04` §2.3 & §9.1; diagonal-only `R1_diag64` leaves $T^* = 0.915$ unchanged).

### 4.2 Empirical Cross-Optimizer Back-Pressure Table (`outputs/02_interface_impedance_and_cone_audit_cpu.txt` §1)

| Run (`Step`) | `VAL` NLL | `adamw_lr` (`Ratio`) | Muon `\|\|W\|\|_F` (`QK / FFNin`) | Muon Spec $\sigma_1$ | **Muon Stable Rank** ($r_{\text{eff}}$) | **Mean `grad_norm`** | `\|\|E\|\|_F` (`freq / rare` L2) | `dec_norm` $\bar{\gamma}_{\text{dec}}$ | $\beta_{\text{out}}$ | $\beta_{\text{semantic}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`s6_slow_adamw` (`60k`)** | `1.5284` | `2.4e-4` (`73:1`) | `382.6` (`25.7 / 59.6`) | `3.91` | **`80.1`** (`328.1`) | **`0.37`** | `139.3` (`1.12 / 1.06`) | **`1.891`** | `2.053` | `1.419` |
| **`s0_d2z_anchor` (`60k`)** | `1.5057` | `6.0e-4` (`29:1`) | `390.1` (`28.4 / 59.5`) | `4.04` | **`81.5`** (`326.6`) | **`0.31`** | `210.4` (`1.59 / 1.64`) | `1.727` | `2.833` | `1.529` |
| **`s5_fast_adamw` (`60k`)** | **`1.4868`** | **`1.5e-3` (`11.7:1`)** | `395.3` (`30.0 / 59.6`) | `4.05` | **`85.1`** (`327.8`) | **`0.26` (`-29.7%`)** | **`288.3` (`2.21 / 2.23`)** | **`1.335`** | `3.002` | `1.542` |
| `flagship_tempered_200k` (`199k`) | `1.3754` | `1.5e-3` (`11.7:1`) | `497.0` (`38.1 / 73.7`) | `5.21` | `83.3` (`328.9`) | `0.28` | `265.9` (`2.00 / 2.09`) | `2.447` | `5.075` | `1.519` |
| `flagship_hybrid_200k` (`199k`) | `1.3722` | `1.5e-3` *(knee throttled)* | `431.3` (`33.7 / 63.3`) | `4.77` | `76.8` (`326.1`) | `0.36` | `224.8` (`1.67 / 1.77`) | **`3.205`** | `5.612` | `1.634` |
| `flagship_neocortex_350k` (`350k`) | **`1.2742`** | `9.0e-5` (`ls=0.0385`) | `632.1` (`46.0 / 93.3`) | `7.74` | `65.7` (`319.3`) | `0.42` | `283.0` (`2.10 / 2.24`) | `2.955` | `6.522` | **`1.950`** |
| `evergreen_carnot_v3` (`190k` / `250k`*) | `1.3535` / `1.3437` | `1.15e-3` (`ls=0.0385`) | `301.8` (`20.8 / 45.5` @190k) | `4.10` (@190k) | `51.7` (`281.0` @190k) | `0.42` | `329.8` / `331.0` | `1.380` / `1.575` | `3.552` / `4.064` | **`2.106` / `2.174`** |
| `flagship_evergreen_gold_v3` (`249k`) | `1.3154` | `1.15e-3` (`ls=0.0`) | `301.5` (`---`) | `---` | `---` | `---` | `309.7` (`---`) | **`2.105`** | `5.013` | **`3.220`** |

Holding **100% of Muon hyperparameters fixed** across `s6 → s0 → s5`, accelerating AdamW `6.25×` (`2.4e-4 → 1.5e-3`) raised Muon's own 108-matrix mean Stable Rank from **`80.1 → 81.5 → 85.1`**, eliminated rare-BPE norm starvation (`1.06 < 1.12` in `s6` $\to$ `2.23 ≈ 2.21` in `s5`), relaxed `dec_norm` compensation (`1.891 → 1.335`), cut `grad_norm` by **`-29.7%` (`0.37 → 0.26`)**, and improved `60k` `VAL` NLL by **`-0.0416` nats**.

---

## 5. Linked Tier-2 Claim — The `Gao (2019) ↔ Barbero (ICLR 2025)` Causal Bridge: `LayerNorm` Cone Invariance & Opportunistic Layer-0 RoPE Cone-Harvesting

### 5.1 Algebraic Proof: Output `softmax` Cancellation vs. Input `RMSNorm` / `LayerNorm` Survival

Decompose each non-pad tied embedding row $e_v \in \mathbb{R}^d$ ($v = 1, \dots, V-1$) into `Gao et al. (2019)`'s **vocabulary-axis (`dim = 0`) common-mode vector** $\bar{e} = \frac{1}{V-1}\sum_{u=1}^{V-1} e_u$ and zero-mean semantic residual $\delta e_v = e_v - \bar{e}$ ($\sum_v \delta e_v = 0$):

1. **Exact Shift Cancellation at Output `lm_head` `softmax`**:
   For any decoder readout state $h = \operatorname{decoder\_norm}(x_L) \in \mathbb{R}^d$, $z_v = h^\top \bar{e} + h^\top \delta e_v$. Because $c(h) = h^\top \bar{e}$ is independent of $v$, $\exp(c(h))$ cancels identically out of $\operatorname{softmax}(z)_v \equiv \operatorname{softmax}(h^\top \delta e)_v$.
2. **Non-Cancellation Through Input `RMSNorm` *AND* Feature-Axis `LayerNorm` Into `E0` and `D0`**:
   In [`Seq2SeqTransformer`](../../src/polyglot/model/transformer.py#L60-L103) (`scale_embeddings = False`, `pos_encoding = "rope"` $\implies$ `encoder_pos = decoder_pos = None`, [`#L143-L185`](../../src/polyglot/model/transformer.py#L143-L185)), the exact vector entering `E0.self_attn_norm` and `D0.self_attn_norm` is $x_v = e_v = \bar{e} + \delta e_v$. Crucially:
   - `LayerNorm` subtracts the **feature-axis (`dim = -1`) scalar mean** $P_{\perp \mathbf{1}}(\bar{e} + \delta e_v) = (\bar{e} - \mu_{\text{feat}}(\bar{e})\mathbf{1}_d) + (\delta e_v - \mu_{\text{feat}}(\delta e_v)\mathbf{1}_d)$. Because $\bar{e} \in \mathbb{R}^d$ already satisfies $\mu_{\text{feat}}(\bar{e}) = \frac{1}{d}\sum_{c=1}^d \bar{e}_c \approx 0$ ($\langle \bar{e}, \mathbf{1}_d\rangle \approx 0$), **$P_{\perp \mathbf{1}}\bar{e} \approx \bar{e}$**: feature-axis `LayerNorm` is orthogonal to vocabulary-axis centering (`Mu & Viswanath, 2018`) and removes **`0.00%`** of $\bar{e}$!

### 5.2 Multi-Run & Multi-Width Empirical Proof: How Bias-Free Layer-0 `W_Q, W_K` Supply `Barbero et al. (ICLR 2025)`'s Constant RoPE Carrier

`Barbero et al. (ICLR 2025, arXiv:2410.06205, Proposition 5.2 & Theorem 5.3)` proved theoretically that NoPE cannot construct diagonal or previous-token heads, whereas RoPE constructs arbitrary-precision local relative-position heads by placing **token-independent constant vectors** ($\mathbf{q}_i = \mathbf{k}_j = \mathbf{c}$) into high-frequency 2D RoPE rotation planes. Yet in modern bias-free Pre-Norm Transformers (`Llama`, `Gemma`, `polyglot`, [`attention.py#L68-L71`](../../src/polyglot/model/attention.py#L68-L71) `bias = False`), `q_proj` and `k_proj` have **no additive bias vectors** $b_Q, b_K$! How does Layer 0 (`E0` and `D0`) physically synthesize a token-independent vector $\mathbf{c}$ from raw subword lookups?

Combining [`outputs/02_interface_impedance_and_cone_audit_cpu.txt`](outputs/02_interface_impedance_and_cone_audit_cpu.txt) (§2–§3) and [`outputs/04_law8_gauge_and_3width_servo_cpu.txt`](outputs/04_law8_gauge_and_3width_servo_cpu.txt) (§4) across **all `10` audited checkpoints and all `3` widths (`d = 384, 512, 640`)** exposes the exact three-stage mechanism:

| Run / Scale (`d_model`, `Heads`, `ls`) | `MeanCone%` | Raw Pair $\overline{\cos}$ | **Post-`LayerNorm(γ=1)` $\overline{\cos}$** | **Post-`E0_RMS` $\overline{\cos}$** | $\operatorname{corr}(\gamma_{E0}^2, \bar{e}^2)$ | **`E0` $\rho(W_Q / W_K / W_V)$** | **`D0` $\rho(W_Q / W_K / W_V)$** | Per-Head `E0` $\rho_h(Q)\rho_h(K)$ Range |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `s5_fast_adamw` (`512`, `8H`, `0.10`) | `72.69%` | `0.7301` | **`0.7303`** | `0.5502` | `-0.4744` | `1.98 / 2.34 /` **`0.36`** | `2.12 / 3.00 /` **`0.48`** | *(all `>> 1`, NormEnt `0.280`)* |
| `tempered_200k` (`512`, `8H`, `0.10`) | `90.58%` | `0.9074` | **`0.9073`** | `0.6874` | `-0.2911` | `1.92 / 2.51 /` **`0.38`** | `1.69 / 2.43 /` **`0.41`** | *(all `>> 1`, NormEnt `0.310`)* |
| `hybrid_200k` (`512`, `8H`, `0.10`) | `91.09%` | `0.9148` | **`0.9143`** | `0.7586` | `-0.2594` | `1.76 / 2.30 /` **`0.36`** | `1.57 / 2.21 /` **`0.41`** | **`3.55× – 5.32×` (`8/8` heads)** |
| `neocortex_350k` (`512`, `8H`, `0.0385`) | `90.76%` | `0.9100` | **`0.9100`** | `0.6300` | `-0.2832` | `1.77 / 2.83 /` **`0.26`** | `1.58 / 2.57 /` **`0.35`** | *(all `>> 1`, NormEnt `0.288`)* |
| **`PR-13` `scale_26m` (`384`, `6H`, `0.0`)** | `35.89%` | `0.3564` | **`0.3559`** | `0.2305` | **`-0.6496`** | **`2.64 / 3.06 /` `0.70`** | **`2.65 / 3.64 /` `0.77`** | **`4.79× – 11.39×` (`6/6` heads!)** |
| **`PR-11` `gold_v3` (`512`, `8H`, `0.0`)** | `59.18%` | `0.5969` | **`0.5973`** | `0.3622` | `-0.5365` | **`2.10 / 2.41 /` `0.69`** | **`2.16 / 2.79 /` `0.69`** | **`3.57× – 6.78×` (`8/8` heads!)** |
| **`PR-14` `scale_119m` (`640`, `10H`, `0.0`)** | `34.07%` | `0.3371` | **`0.3371`** | `0.2531` | `-0.5730` | **`2.16 / 2.33 /` `0.79`** | **`2.34 / 2.85 /` `0.67`** | **`3.82× – 6.79×` (`10/10` heads!)** |

1. **`LayerNorm (dim = -1)` Removes `0.00%` of the Cone, Refuting `ARCHITECTURE.md` §1.2 & §3.2 (`Priority A1`)**: Across every checkpoint and every width (`384, 512, 640`), `Post-LayerNorm(γ=1)` pairwise cosine equals `RawPairCos` to `±0.0005` (`0.9100 → 0.9100`, `0.3371 → 0.3371`). Meanwhile, learned `RMSNorm` gains $\gamma_{E0}$ anti-correlate strongly with $\bar{e}^2$ (`r = -0.26` to `-0.65` in `10/10` runs), attenuating dominant cone coordinates without destroying the carrier.
2. **Asymmetric `W_V` Cone Rejection vs. Universal Per-Head `W_Q, W_K` Cone Amplification**: In every checkpoint and width, `E0` and `D0` **`W_V` suppresses $\hat{c}_0$ below isotropic unity (`0.26×–0.79×`)** so static token-independent bias does not flood the residual value stream (`Cancedda, 2024` dark-signal subspace separation), whereas **`W_Q` and `W_K` amplify $\hat{c}_0$ (`1.57×–3.64×`) across `100%` of Layer-0 heads** (`6/6` at `d=384`, `8/8` at `d=512`, `10/10` at `d=640`, with per-head $\rho_h(W_Q)\rho_h(W_K) \in [2.68, 11.81]$)!
3. **Partial Carrier Compensation & Reduced Carrier Reliance Under `ls = 0.0`**: Applying RoPE $\mathcal{R}_i^\top \mathcal{R}_j = \mathcal{R}_{j-i}$ converts $\bar{q} = W_Q \bar{\tilde{x}}$ and $\bar{k} = W_K \bar{\tilde{x}}$ into a broad-band diagonal-plus-local relative-position kernel $K_{\text{pos}}(j - i) = \bar{q}^\top \mathcal{R}_{j-i}\bar{k} / \sqrt{d_h}$ (`NormEnt = 0.25–0.31` vs. `0.48–0.67` in `L1..L5`). When `ls = 0.0` (`PR-13, PR-11, PR-14`) lowers post-norm cone energy share from `0.68` (`tempered_200k`) to `0.23–0.36`, Layer-0 `W_Q, W_K` partially compensate via higher relative gain $\rho(\hat{c}_0)$ (`2.10×–3.64×`, per-head product up to `11.81×`), while absolute carrier kernel range moderates (`10.7–19.5` $\to$ `2.0–12.8` logits) and post-hoc carrier-ablation sensitivity drops from `+4.11` nats (`tempered_200k`) to `+0.14..+0.65` nats (`Review 04` §6.3–6.5).

---

## 6. Positioning Against Verified 2017–2026 Prior Art (`paper/references.bib`)

| Prior Art (`references.bib` Key) | What Prior Literature Established | What Package `04` Adds / Bridges (`Tier-1` & `Tier-2`) |
| :--- | :--- | :--- |
| **RoPE Positional Mechanics** (`barbero2024round`, ICLR 2025, `arXiv:2410.06205`) | Proves (Prop. 5.2 & Thm. 5.3) RoPE forms diagonal/previous-token heads by placing **constant token-independent `q, k` vectors** in high-frequency 2D RoPE planes. | **Physical origin in bias-free Transformers (`Tier 2`)**: Explains *where* bias-free `E0/D0` `q_proj, k_proj` obtain their constant carrier—by amplifying `Gao (2019)`'s surviving tied-embedding cone $\hat{c}_0$ (`1.57×–3.64×` across all heads) while `W_V` projects $\hat{c}_0$ out (`0.26×–0.79×`)! |
| **Embedding Degeneration Cone & Postprocessing** (`gao2019representation`, ICLR 2019; `mu2018all`, ICLR 2018) | Rare-token negative softmax pushback drives tied embeddings into a narrow vocabulary cone; `All-but-the-Top` subtracts $\bar{e}$ and top PCs post-hoc. | Proves exact shift cancellation of $\bar{e}$ at `lm_head` `softmax`, proves feature-axis `LayerNorm (dim=-1)` removes `0.00%` of $\bar{e}$ (`dim=0`), and reveals that Layer 0 *repurposes* $\bar{e}$ as a beneficial RoPE positional carrier rather than pure dead weight. |
| **Massive Activations & Dark Signals** (`sun2024massive`, COLM 2024; `cancedda2024spectral`, ACL 2024; `xiao2024efficient`, ICLR 2024) | Input-agnostic high-norm coordinate spikes / orthogonal "dark" sink subspaces act as implicit attention biases in deep LLMs. | Shows a distinct **pre-attention Layer-0 input mechanism**: `RMSNorm` gains *damp* dominant $\bar{e}^2$ coordinates (`r = -0.26..-0.65`) while `W_Q, W_K` harvest the vocabulary-centroid direction for local RoPE offsets (`NormEnt = 0.28`) rather than BOS attention sinks. |
| **Maximal Update Parameterization ($\mu$P)** (`yang2022tensor`; `everett2024scaling`; `blake2024umup`, ICLR 2025; `dey2025dont` `CompleteP`) | Preserving logit scale across width $d$ under standard/unit parameterizations requires explicit `1/d` or `1/√d` readout multipliers. | **Self-tuning `decoder_norm` readout servo (`Tier 2`, `PR-10..14`)**: Excluding `decoder_norm` from WD (`wd = 0`) while capping `||E||_F ≤ 300` turns $\partial\mathcal{L}_{\text{train}}/\partial\gamma_{\text{dec}} = 0$ into a closed-loop servo that gauge-cancels `||E||_F` caps and self-scales as $\bar{\gamma}_{\text{dec}} \propto d_{\text{model}}^{-1/2}$ (`+0.78%` match across `d = 384 → 512 → 640`). |
| **`LoRA` & Continual Subspace Locks** (`hu2022lora`, ICLR 2022; `kirkpatrick2017overcoming` EWC) | `LoRA` freezes `100%` of $W_0$ with low-rank adapters; `EWC` penalizes diagonal Fisher drift. | **Law 7 (`Tier 1`)**: Locking only the top `k = 64` (`0.8523%` of Muon params, `33.7%` energy) leaves `99.15%` (`Core↔Tail`, `Tail↔Core`, `Tail↔Tail`, + `46%`-energy `1,280`-D SwiGLU nullspace) plastic while eliminating principal-core perturbation (`-0.0135` `VAL` / `-0.0117` `TEST` / `-0.0049` at $T^*$). |
| **Scaled Hybrid Muon + AdamW** (`liu2025muon` *Moonlight*; `guo2017calibration`; `muller2019does`) | Matches Muon RMS step size (`0.2√max(m,n)`) to share AdamW's LR; label smoothing regularizes overconfidence ($T^* < 1$). | **Law 3 (`Tier 2`)**: Proves zero direct Muon scale authority over $\beta_{\text{out}}$ and **reverse cross-optimizer back-pressure** (`6.25×` faster AdamW raises *Muon's* Stable Rank `80.1 → 85.1` and cuts `grad_norm` `-29.7%`). |

---

## 7. Six Candid Open Ambiguities & Adversarial Challenges for the Reviewer

1. **Ambiguity 1 — Law 7 Zero-Step Gain (`-0.0135` at `T=1`, `-0.0049` at $T^*$): Functional Circuit Repair vs. Spectral Damping of Un-Averaged Live Jitter**:
   - Out of `W_R1_lock64`'s `-0.01349`-nat `VAL` drop (`1.36586 → 1.35237`), `63.5%` (`-0.00857` nats) vanishes at optimal temperature ($T^*: 0.90 \to 0.94$), leaving **`-0.00492` nats (`36.5%`)** of $T^*$-invariant structural gain (`2.77%` diagonal $\Delta\sigma$ inflation vs. `1.09%` off-diagonal shear). Meanwhile, EMA-averaged `W_R4` *degrades* (`1.3169 → 1.3195`) under `k = 64` restoration.
   - *Challenge*: Separate diagonal-only restoration vs. off-diagonal zero-shear restoration vs. 5-checkpoint weight-soup averaging (`220k..224k`) on `W_R1` to determine whether Law 7 repairs specific principal-mode damage or acts as a single-checkpoint low-rank Wiener filter on un-averaged live iterates.

2. **Ambiguity 2 — Exact Locked DOF (`0.8523%` vs. `1.5625%`) & the `46%` Rectangular SwiGLU Nullspace Share**:
   - `OPTIMIZER_LAWS_AND_DYNAMICS.md` §5.4 L393 quotes `98.44% (1 - 0.125^2 = 51.09M / 51.90M)`, whereas `Trainer` actually locks `442,368 / 51,904,512 = 0.8523%` (`99.15%` free), and **`45.86%–47.07%` of $\|\Delta W\|_F^2$ across `R1–R4` lives in the `1,280`-D rectangular SwiGLU nullspace** orthogonal to $W_0$'s entire `512`-mode active span!
   - *Challenge*: Using [`scripts/03_zero_step_svd_graft_eval.py`](scripts/03_zero_step_svd_graft_eval.py) at **`k = 512`** (when RTX 4090 is idle), isolate exactly how much of `R1`'s `-0.0098`-nat $T^*$ revival gain comes from the `1,280`-D SwiGLU nullspace + AdamW vs. modes `65..512` of the active `512 × 512` span!

3. **Ambiguity 3 — `R2`'s `87.41%` Peak 5-Axis Mastery (`@ 204k`) vs. Exact `83.70%` `@Best-NLL` Tie With `R1` (`@ 224k`) + Ledger Typo Audit**:
   - `R2` hit `87.41%` (`28/32` Beam-4 `@ 204k`) vs. `R1`'s `85.56%` (`27/32` `@ 204k`), yet at `best.pt @ 224k` **`R1` and `R2` tie at `83.70%` (`27/32`) on every single capability axis** (and [`docs/RESEARCH_LOG.md`](../../docs/RESEARCH_LOG.md) L19 has three minor backfill slips: `revival_r2_svd_core_lock`, `1.3688`, `greedy`).
   - *Challenge*: Given `1`-probe discrete granularity (`~3.1%`) across `25` checkpoints and the exact `224k` tie, evaluate how strongly `R2` supports in-situ `k = 64` locking as a standalone capability upgrade once Moving-Belay (`R4` / `neocortex_350k`) is available.

4. **Ambiguity 4 — Law 8 Internal Servo Formula: Why $\gamma_\ell \sigma_1(W_\ell) \neq \text{const}$ (`-3.8%` to `-6.7%` Gap) Despite `0.0001`-Nat `R1`/`R2` NLL Equivalence**:
   - Hidden `RMSNorm` gains $\gamma_\ell$ rose in `26/32` layers (`+0.421%` mean), compensating `< 10%` of `R2`'s lower $\sigma_1(W_\ell)$—violating the literal product claim $\gamma_\ell \sigma_1(W_\ell) = \text{const}$ in `OPTIMIZER_LAWS_AND_DYNAMICS.md` §5.5—while output $\beta_{\text{semantic}}$ matched to `0.07%` (`1.5794` vs. `1.5783`) and `Core↔Tail` absorbed `+25.7%` more fractional displacement.
   - *Challenge*: Formulate the exact mathematical replacement statement for `OPTIMIZER_LAWS_AND_DYNAMICS.md` §5.5 unifying `R1`/`R2` directional concentration with final `decoder_norm` scale invariance.

5. **Ambiguity 5 — Law 8 Readout-Scale Servo (`PR-10..14` + `Review 02` `r4` `75%` Dropout `T*` Resolution)**:
   - `PR-08..14` resolved our original question on $\beta_{\text{semantic}}$: it is **not** an architectural constant (`ARCHITECTURE.md` §1.2), nor can `Homeo E` caps shift `T*` when `decoder_norm` has `wd = 0` ($\beta_{\text{semantic}}$ adapts dynamically from `1.42 → 3.22` with $\varepsilon$ and conditional accuracy, while $\bar{\gamma}_{\text{dec}}$ self-scales dimensionally as $d_{\text{model}}^{-1/2}$ across `d = 384 → 512 → 640` under shared `||E||_F ≤ 300`).
   - *Post-`Review 02` Update (`r4_tstar_decomposition.py` in [`../02_Theorem11a_and_Law12_Carnot/outputs/reviewer_repro/r4_out_pr11_512.txt`](../02_Theorem11a_and_Law12_Carnot/outputs/reviewer_repro/r4_out_pr11_512.txt))*: External `Review 02` resolved the `T* ≈ 1.063 > 1.000` puzzle on CPU! Evaluating `PR-11 @ 249k` on `512` trained pairs in **`model.train()` (`dropout = 0.1` ON)** gives **`T* = 0.9948`**, whereas switching to **`model.eval()` (`dropout` OFF)** on the *identical* trained pairs jumps `T*` to **`1.0459`**, and unseen `carnot_monitor`/`VAL` gives **`1.0664` / `1.0579`** (`~75%` dropout train→eval variance mismatch, `~25%` generalization gap, `~0%` domain shift; also note `(E, γ_dec) → (sE, γ_dec/s)` is a readout-scale servo rather than an exact full-network symmetry because `E` is tied to input embeddings).
   - *Remaining Challenge for Reviewer 04 (`PR-22-CPU` & `PR-24` Addendum — Updated `2026-12-25` Per `AGENTS.md` §6.5.4)*: In [`../05_Law13_Vitrification_and_MultiScale_Saturation/outputs/05_pr22_zero_val_cal_and_pr23_svd_stratification_cpu.txt`](../05_Law13_Vitrification_and_MultiScale_Saturation/outputs/05_pr22_zero_val_cal_and_pr23_svd_stratification_cpu.txt) and [`../02_Theorem11a_and_Law12_Carnot/outputs/05_post_review_pr19_pr24_audit.txt`](../02_Theorem11a_and_Law12_Carnot/outputs/05_post_review_pr19_pr24_audit.txt), we pre-registered and verified both mechanisms: (a) **`Law 8b` (`PR-22-CPU`)**: fitting scalar $T^*_{\text{mon}}$ in `model.eval()` on the `1,024` gradient-excluded `carnot_monitor` pairs (`0.00` bits of `VAL`/`TEST`) and folding `decoder_norm.weight /= T*_mon` in-place closed **`97.9% – 100.0%`** of the oracle `TEST` calibration gap across all scales (`25.8M`, `60.3M`, `118.7M`, `T*_TEST_after ∈ [0.9976, 1.0043]`); and (b) **`Law 8c` (`PR-24`, `dropout = 0.0` in-vivo)**: lowered `60k T*_TEST` from `1.0576 → 1.0122` (`-78.8%`) while jumping Muon `SRank` from `51.68 → 65.32` (`+26.4%`) at identical `||W||_F = 302.92 ≤ 300`. Audit how input-side tied-embedding scaling under `||E||_F ≤ 300` interacts with Pre-Norm residual sublayer norms across `d = 384 → 512 → 640`, and whether the remaining `~21%` (`+0.012–0.020`) zero-dropout `T*_TEST` excess reflects finite-sample rare-token logit variance.

6. **Ambiguity 6 — Fixing `ARCHITECTURE.md` Priority `A1`: Would True Vocabulary-Cone Removal ($e_v - \bar{e}$) Break Layer-0 RoPE Positional Heads Without `q_bias, k_bias`?**:
   - Multi-width per-head analysis (`outputs/04_law8_gauge_and_3width_servo_cpu.txt` §4) proved two things: (a) `ARCHITECTURE.md` Priority `A1`'s feature-axis `x - mean(x, dim=-1)` / `LayerNorm` removes `0.00%` of $\bar{e}$; and (b) **`100%` of `E0` and `D0` heads across `d = 384, 512, 640` actively amplify $\hat{c}_0$ (`2.68×–11.81×`)**—amplifying it *harder* when `ls = 0.0` shrinks $\bar{e}$—to build `Barbero et al. (ICLR 2025)`'s constant RoPE carrier!
   - *Challenge*: If `Priority A1` is corrected to **vocabulary-centroid subtraction** $e_v \leftarrow e_v - \bar{e}$ (or untied `lm_head`) + `QK-RMSNorm`, will bias-free `E0 / D0` lose its ability to form sharp local RoPE relative-position kernels (`NormEnt = 0.28`) unless `q_proj` and `k_proj` are simultaneously given **learnable `512`-param bias vectors (`q_bias, k_bias`)**? Formulate a clean, falsifiable `2×2` ablation recommendation for `ARCHITECTURE.md`, and connect this Layer-0 cone-carrier mechanism to Wave-3 Causal LLM `layers.0.self_attn.q_proj` rank collapse under Standard `0`-homogeneous Muon (`SRank = 2.2–9.1` across `47M/110M/235M`, rescued to `40.7–91.2` when From-Scratch `EquiMuon` preserves GPT-2's `1/\sqrt{2L}` compact Layer-0 output injectors in [`OPTIMIZER_LAWS_AND_DYNAMICS.md`](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) §6.14.7).
