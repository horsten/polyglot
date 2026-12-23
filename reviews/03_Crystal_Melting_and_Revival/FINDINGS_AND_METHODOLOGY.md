# Crystal Melting & Zero-Spike Post-Annealing Revival: Mathematical Proofs, Empirical Forensics, and Open Ambiguities

*Prepared for independent adversarial peer review of Companion Paper B (Core — Part I), covering [docs/OPTIMIZER_LAWS_AND_DYNAMICS.md](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) §5.1–5.9, [docs/RESEARCH_LOG.md](../../docs/RESEARCH_LOG.md) `PR-01`–`PR-02`, and [paper/NOVELTY_AND_PRIOR_ART.md](../../paper/NOVELTY_AND_PRIOR_ART.md) Areas 1, 3, 5.*

---

## 1. The Empirical Problem: Why Annealed Muon-AdamW Checkpoints "Melt" Upon Re-Warming

In standard LLM continual pre-training and multi-stage WSD schedules (`Gupta et al., 2023`; `Ibrahim et al., 2024`; `Wen et al., 2024 [WSD-S]`), resuming a fully decayed (`lr → 0`) checkpoint onto a new learning-rate horizon produces a severe initial validation-loss spike and capability regression, widely treated as an unavoidable cost of re-entering a high-plasticity optimization regime.

On `polyglot`'s `60.31M`-parameter `6E-6D` Pre-Norm SwiGLU RoPE Transformer (`108` dense 2D hidden matrices = `51,904,512` Muon parameters; tied `16,384 × 512` BPE embedding + `32` `RMSNorm` vectors = `8,404,992` AdamW parameters; `11.11M`-pair leak-free `augmented_da_en` corpus, `38,226` steps/epoch):
1. **Parent Annealed Crystal (`flagship_tempered_200k`)**: Trained for `200,000` steps (`5.23` epochs) under `wsd_power(1.5)` + `coupled_lr(0.35)` (`muon_lr = 0.0175 → 0`, `adamw_lr = 1.5e-3 → 0`, `label_smoothing = 0.10`), condensing at `s = 199,000` to **`VAL NLL = 1.3754`** (`TEST NLL = 1.3566`, `TEST Beam-4 BLEU = 37.63 / 38.15` [`mean = 37.89`]).
2. **Naive Careful Re-Heating (`probe_tempered_resurrect_300k`)**: Branched from pre-freeze `step_190000.pt` (`VAL NLL = 1.3827`, `lr_muon = 1.99e-4`) onto an extended `300,000`-step `(1 - p)^{1.5}` horizon (`lr_muon: 3.93e-3 → 0`, with a `3,000`-step $C^0$-continuous AdamW re-warmup `1.71e-5 → 3.22e-4` to prevent rare-token second-moment spikes). Instead of continuing below `1.3754`, validation NLL spiked **`+0.1785` nats** (`+0.1858` above `best.pt`) to **`1.5612 @ 194k`**, losing `~2.0` greedy BLEU points and recovering only to **`1.4752 @ 230k`** after `40,000` steps.
3. **Composable Zero-Spike Revival (`R1`–`R4` $\to$ `flagship_neocortex_350k`)**: Diagnosing *why* `resurrect_300k` melted enabled a mechanistically grounded revival stack (`revival_r4_neocortex_ema` $\to$ `flagship_neocortex_350k`) that dropped `VAL` NLL on **Step 1** (`1.3754 → 1.3448 @ 200k → 1.3169 @ 224k` in Stage 1; `1.3169 → 1.3148 @ 225k → 1.2742 @ 350k` in Stage 2), reaching **`TEST NLL = 1.2566`** (`-0.1000` nats below `200k` parent) and **`89.01%` (`29/32`) 5-Axis Mastery** with **zero** transitional BLEU drop.

---

## 2. Step-by-Step Mathematical Proofs & Exact Code Audit

### 2.1 Exact Rectangular Block-Polar SVD Identity, Passband Normalization, & BF16 Error Bound

#### Implementation Reference
In [src/polyglot/optim/muon.py](../../src/polyglot/optim/muon.py#L503-L525) (`zeropower_via_polar_express`):
```python
if tikhonov_gate > 0.0:
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    xf = g.to(dtype=work_dtype)
    if transposed:
        xf = xf.mT
    r_rows, c_cols = xf.size(-2), xf.size(-1)
    tau = float(tikhonov_gate) / math.sqrt(max(1, r_rows))
    scale_up = math.sqrt(1.0 + tau * tau)
    frob = torch.linalg.matrix_norm(xf, ord="fro", keepdim=True)
    x_unit = xf / (frob + 1e-12)
    eye = torch.eye(r_rows, device=g.device, dtype=work_dtype)
    if xf.ndim == 3:
        eye = eye.unsqueeze(0).expand(xf.size(0), -1, -1)
    aug = torch.cat([x_unit, eye * tau], dim=-1) / (scale_up * safety_factor)
    x = aug.to(dtype=dtype)
    for a, b, c in schedule:
        gram = x @ x.mT
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    x = x[..., :, :c_cols] * scale_up
    if transposed:
        x = x.mT
    return x
```

#### Proposition 1 (Exact Rectangular Block-Polar Tikhonov Reduction)
Let $G \in \mathbb{R}^{M \times N}$ be nonzero, and assume without loss of generality $m \triangleq M \le N \triangleq n$ (if $M > N$, e.g. `1792 × 512` `w_gate`/`w_up`, `transposed = True` applies the identity to $G^\top \in \mathbb{R}^{512 \times 1792}$ and transposes back at exit). Let $X_{\text{unit}} = G / \|G\|_F \in \mathbb{R}^{m \times n}$ have thin SVD
$$X_{\text{unit}} = U \Sigma V^\top, \qquad U \in O(m), \quad \Sigma = \operatorname{diag}(\sigma_1, \dots, \sigma_m) \ge 0, \quad V \in \mathbb{R}^{n \times m},\; V^\top V = I_m, \quad \sum_{k=1}^m \sigma_k^2 = 1.$$
For any $\tau > 0$ and safety scalar $s_{\text{safe}} > 0$ (`1.01`), define the augmented $m \times (n + m)$ matrix
$$A_\tau \;\triangleq\; \frac{1}{\sqrt{1 + \tau^2}}\,\begin{bmatrix} X_{\text{unit}} & \tau I_m \end{bmatrix}, \qquad \widehat{A}_\tau \;\triangleq\; \frac{1}{s_{\text{safe}}}\,A_\tau.$$
Then:
1. **Exact Singular Spectrum & Lower-Bounded Conditioning**:
   $$A_\tau A_\tau^\top \;=\; \frac{1}{1 + \tau^2}\big(X_{\text{unit}} X_{\text{unit}}^\top + \tau^2 I_m\big) \;=\; U\,\operatorname{diag}\!\left(\frac{\sigma_1^2 + \tau^2}{1 + \tau^2}, \dots, \frac{\sigma_m^2 + \tau^2}{1 + \tau^2}\right)U^\top.$$
   Hence $A_\tau$ has full row rank $m$ with singular values $\tilde{\sigma}_k(A_\tau) = \sqrt{\frac{\sigma_k^2 + \tau^2}{1 + \tau^2}}$ strictly bounded inside
   $$\frac{\tau}{\sqrt{1 + \tau^2}} \;\le\; \tilde{\sigma}_k(A_\tau) \;\le\; 1 \qquad (\forall k = 1, \dots, m).$$
2. **Exact Polar Factor (`0`-Homogeneity & Left-Block Extraction)**:
   Define $\widetilde{\Sigma} \triangleq \operatorname{diag}\!\left(\sqrt{\sigma_k^2 + \tau^2}\right)$ and $\widetilde{V}^\top \triangleq \widetilde{\Sigma}^{-1} U^\top \begin{bmatrix} X_{\text{unit}} & \tau I_m \end{bmatrix} = \begin{bmatrix} \widetilde{\Sigma}^{-1}\Sigma V^\top & \tau\widetilde{\Sigma}^{-1} U^\top \end{bmatrix} \in \mathbb{R}^{m \times (n + m)}$. Checking row orthonormality:
   $$\widetilde{V}^\top \widetilde{V} \;=\; \widetilde{\Sigma}^{-1}\Sigma V^\top V \Sigma \widetilde{\Sigma}^{-1} + \tau^2 \widetilde{\Sigma}^{-1} U^\top U \widetilde{\Sigma}^{-1} \;=\; \widetilde{\Sigma}^{-2}(\Sigma^2 + \tau^2 I_m) \;=\; I_m.$$
   Therefore $A_\tau = U \big(\frac{1}{\sqrt{1+\tau^2}}\widetilde{\Sigma}\big) \widetilde{V}^\top$ is the exact thin SVD of $A_\tau$. Because the orthogonal polar factor $\operatorname{polar}(M) = U_M V_M^\top$ is **`0`-homogeneous** ($\operatorname{polar}(c M) = \operatorname{polar}(M)$ for every scalar $c > 0$), dividing by $\sqrt{1+\tau^2}$ and $s_{\text{safe}}$ inside `aug` keeps $\|\widehat{A}_\tau\|_2 \le s_{\text{safe}}^{-1} < 1$ without scaling $\operatorname{polar}(\widehat{A}_\tau) = U \widetilde{V}^\top$. Slicing the first $n$ columns yields:
   $$\operatorname{polar}(\widehat{A}_\tau)_{:, :n} \;=\; \operatorname{polar}\!\left(\begin{bmatrix} X_{\text{unit}} & \tau I_m \end{bmatrix}\right)_{:, :n} \;=\; U\,\operatorname{diag}\!\left(\frac{\sigma_k}{\sqrt{\sigma_k^2 + \tau^2}}\right)V^\top,$$
   and multiplying by `scale_up` $= \sqrt{1 + \tau^2}$ on [muon.py L522](../../src/polyglot/optim/muon.py#L522) yields the **unit-passband-normalized** filter:
   $$F_\tau^{\text{code}}(X_{\text{unit}}) \;=\; \sqrt{1 + \tau^2}\,\operatorname{polar}(\widehat{A}_\tau)_{:, :n} \;=\; U\,\operatorname{diag}\!\left(\frac{\sqrt{1 + \tau^2}\,\sigma_k}{\sqrt{\sigma_k^2 + \tau^2}}\right)V^\top.$$

> [!NOTE]
> **Precision Audit Catch (`1.0000` vs. $\sqrt{1 + \tau^2} = 1.0061$ Prefactor)**: [OPTIMIZER_LAWS_AND_DYNAMICS.md §5.3](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md#L356) states the unscaled identity $\operatorname{polar}([X_{\text{unit}}, \tau I])_{:,:N} = U\operatorname{diag}(\sigma_k/\sqrt{\sigma_k^2+\tau^2})V^\top$ (algebraically exact). Production [muon.py L522](../../src/polyglot/optim/muon.py#L522) multiplies the output by `scale_up = sqrt(1 + tau^2)` so a rank-1 coherent gradient ($\sigma_1 = 1$) experiences **exact unit gain** $f(1) = \frac{\sqrt{1+\tau^2}\cdot 1}{\sqrt{1+\tau^2}} \equiv 1.0000$ (`0 dB` insertion loss; at $g = 2.5, m = 512$, $\tau = 0.110485$ and $\sqrt{1+\tau^2} = 1.006085$). Meanwhile, [NOVELTY_AND_PRIOR_ART.md L68](../../paper/NOVELTY_AND_PRIOR_ART.md#L68) wrote $\sqrt{1+\tau^2}\operatorname{polar}([X_{\text{unit}}, \tau I])_{:,:n} = U\operatorname{diag}(\sigma_k/\sqrt{\sigma_k^2+\tau^2})V^\top$, omitting $\sqrt{1+\tau^2}$ on the RHS by `0.61%`. Both forms are verified to `< 9.94e-15` in `float64` by [scripts/01_verify_tikhonov_block_polar_and_pe.py](scripts/01_verify_tikhonov_block_polar_and_pe.py) ([outputs/01_verify_tikhonov_block_polar_and_pe.txt](outputs/01_verify_tikhonov_block_polar_and_pe.txt) §1) and should be written consistently in the Paper B manuscript.

#### BF16 `Polar Express(8)` Convergence Acceleration & Jensen White-Noise Suppression
1. **Elimination of Micro-Singular Gram Underflow**: On an un-gated square `512 × 512` Marchenko-Pastur matrix ($\gamma = m/n = 1$), $\sigma_{\min}$ routinely falls below $10^{-4}$ ($\ll \ell_0 = 10^{-3}$), leaving `Polar Express(8)` with `3.58e-2` residual error even in `FP64`. Setting `tikhonov_gate` $g = 2.5$ ($\tau = 2.5/\sqrt{512} = 0.110485$) lifts $\tilde{\sigma}_{\min}(\widehat{A}_\tau) \ge \frac{0.109817}{1.01} = 0.10873$ (**`108.7×` above $\ell_0 = 10^{-3}$**). Across $[0.1087, 0.9901]$, the 8-stage quintic composition $P_8(s)$ satisfies $\max_s |P_8(s) - 1| = 2.38 \times 10^{-14}$ (`FP64` matrix error `2.11e-14`; `FP32` `4.70e-6`; `BF16` `cos = 0.99913–0.99957`, [outputs/01_verify_tikhonov_block_polar_and_pe.txt](outputs/01_verify_tikhonov_block_polar_and_pe.txt) §2–3), executing inside a single `@torch.compile` BF16 Tensor-Core loop with zero matrix inverses.
2. **Jensen Concavity & `8.03×` Isotropic Noise-Energy Rejection Preserved by `NorMuon`**: Let $u_k = \sigma_k^2$ ($\sum_{k=1}^m u_k = 1$) and $\tau^2 = g^2 / m$. Because $h(u) = \frac{(1 + \tau^2)u}{u + \tau^2}$ is strictly concave on $u \ge 0$:
   - On a **rank-1 coherent mode** ($u_1 = 1, u_{>1} = 0$), $\|O_\tau\|_F^2 = h(1) = 1$ (zero attenuation of the dominant mode relative to itself; for rank $r \ll m$, per-mode gain is $\sqrt{\frac{1+\tau^2}{1 + g^2(r/m)}} \approx 1$).
   - On a **flat rank-$m$ noise spectrum** ($u_k = 1/m$), $\|O_\tau\|_F^2 = m \cdot h(1/m) = m\,\frac{1 + \tau^2}{1 + g^2}$ (vs. un-gated $\|O_0\|_F^2 = m$). At $g = 2.5, m = 512$, the uniform-spectrum bound reduces squared step energy to **`13.96%`** (`7.16×` reduction), and on an exact Marchenko-Pastur Gaussian `512 × 512` hiss matrix, concavity across the MP spread reduces squared step energy even further to **`12.45%` (`8.03×` energy suppression, `||O_τ||_F = 7.985` vs. `22.627`)**!
   - Crucially, in [muon.py L871–885](../../src/polyglot/optim/muon.py#L871-L885), `NorMuon` computes `v_norm` from the *already-gated* `ortho_3d` tensor (`v_norm = ||O_τ||_F`) and rescales neuron-wise variance back to `v_norm`—strictly preserving Tikhonov's `8.03×` noise-energy attenuation rather than re-inflating $\|O_\tau\|_F$ back to $\sqrt{512}$.

---

### 2.2 200-Digit Remez `Polar Express` & Square-Only `FP64` Negative Control (`probe_s2_pe32_fp64_60k`)

To test the competing hypothesis that late-phase crystal stalling comes from **BF16 polynomial mantissa quantization (`eps_bf16 = 7.81e-3`) or insufficient Newton-Schulz depth (`K = 8`)**:
1. [muon.py L174–308](../../src/polyglot/optim/muon.py#L174-L308) (`compute_polar_express_schedule`) solves the 4-point Chebyshev equioscillation recurrence on $[\max(\ell_k, \text{cushion}\cdot u_k), u_k]$ in `200`-decimal-digit (`~664`-bit) `Decimal` arithmetic, avoiding catastrophic $(1 - \alpha_k)^2$ cancellation past stage 9 (`max |P_32(s) - 1| = 4.22e-15` across $[10^{-3}, 1]$ and `P_32(10^{-7}) = 1.000000`).
2. Because square `512 × 512` matrices ($\gamma = 1$) exhibit Marchenko-Pastur micro-singular values down to $\sigma_{\min} \sim 2 \times 10^{-7}$ whose Gram square $\sigma_{\min}^2 \sim 4 \times 10^{-14}$ underflows `FP32`, [muon.py L535–560](../../src/polyglot/optim/muon.py#L535-L560) runs only the first `k_fp64 = 6` ill-conditioned stages on square `512 × 512` matrices in `FP64` and the remaining `26` stages (plus all `32` stages of rectangular `1792 × 512` FFN matrices) in full `24`-bit IEEE `FP32` (`allow_tf32 = False`), matching full 32-stage `FP64` to **`cos = 0.99999999948`** (`rel_err = 3.23e-5` vs. `4.28e-3` in pure `FP32`) while cutting `FP64` GEMM FLOPs by `92%`.
3. **Empirical Verdict (`probe_s2_pe32_fp64_60k` vs. `s2_quad_lr`, `20k → 60k`)**: Across `40,000` controlled steps on RTX 4090, exact `PE(32, FP64/FP32)` improved best `VAL` NLL by only **`-0.0012` nats (`1.4910` vs. `1.4922 @ 59k`)** at **`6.83×` lower median throughput (`53,446` vs. `364,866 tok/s`)**. On our synthetic `SNR = 0.20` crystal benchmark ([outputs/01_verify_tikhonov_block_polar_and_pe.txt](outputs/01_verify_tikhonov_block_polar_and_pe.txt) §2), un-gated `PE(32, FP64)` improves clean-signal alignment over un-gated `PE(8, BF16)` by **`+0.00000`** (`0.10079 → 0.10079`), whereas `PE(8, BF16, gate=2.5)` boosts clean-signal alignment by **`1.65×` (`0.10079 → 0.16642`)**. Late Muon is **SNR-bottlenecked, not precision-bottlenecked**.

---

### 2.3 Memoryless $\mathcal{L}(\eta_{\text{muon}})$ Thermal Replay (`probe_tempered_resurrect_300k`)

Both `flagship_tempered_200k` ($T_1 = 200{,}000$) and `probe_tempered_resurrect_300k` ($T_2 = 300{,}000$, branched at $s_0 = 190{,}000$) share `warmup_steps` $s_w = 2{,}500$, `muon_lr` $\eta_0 = 0.0175$, `wsd_power` $q = 1.5$, and `coupled_lr(0.35)`. Equating their instantaneous Muon learning rates $\eta_{\text{muon}}^{(2)}(s) = \eta_{\text{muon}}^{(1)}(s_{\text{orig}})$ gives the **zero-parameter affine time-warp**:
$$\left(1 - \frac{s_{\text{orig}} - s_w}{T_1 - s_w}\right)^{1.5} = \left(1 - \frac{s - s_w}{T_2 - s_w}\right)^{1.5} \implies s_{\text{orig}}(s) \;=\; 2{,}500 + \frac{197{,}500}{297{,}500}(s - 2{,}500).$$
Once AdamW's `3,000`-step warmup transient equilibrated (`s ≥ 202,000`), `probe_tempered_resurrect_300k` tracked $\mathcal{L}_{200\text{k}}(s_{\text{orig}}(s))$ across all **`29` consecutive `1,000`-step evaluations (`202k → 230k`) with `RMSE = 0.0044` nats** ([outputs/02_audit_revival_trajectories_and_geometry.txt](outputs/02_audit_revival_trajectories_and_geometry.txt) §2):

| Resurrect Step $s$ | Instantaneous $\eta_{\text{muon}}(s)$ | Matched Parent Step $s_{\text{orig}}(s)$ | Historical $\mathcal{L}_{200\text{k}}(s_{\text{orig}})$ | Observed $\mathcal{L}_{\text{res}}(s)$ | Replay Error |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `194,000` *(peak spike)* | `3.7220e-3` | `129,630.3` | `1.5460` | `1.5612` | `+0.0152` |
| `202,000` | `3.3087e-3` | `134,941.2` | `1.5371` | `1.5369` | **`-0.0002`** |
| `210,000` | `2.9119e-3` | `140,252.1` | `1.5157` | `1.5177` | **`+0.0020`** |
| `213,000` | `2.7675e-3` | `142,243.7` | `1.5101` | `1.5098` | **`-0.0003`** |
| `220,000` | `2.4403e-3` | `146,890.8` | `1.4994` | `1.4899` | `-0.0095` |
| `230,000` | `1.9974e-3` | `153,529.4` | `1.4740` *(blind pre-reg `1.4735`)* | **`1.4752`** | **`+0.0012`** |

---

### 2.4 Transverse Gauge-Shear Decomposition & `state_dict` Filter Harmonization

Why did `40,000` steps at $\eta_{\text{muon}} \in [2.0\text{e-3}, 3.9\text{e-3}]$ erase `60,000` steps (`130k → 190k`) of prior condensation? Decomposing the weight-space displacement $\Delta W_{\text{melt}} = W_{230\text{k}} - W_{199\text{k}}$ against a reference valley-descent chord $\Delta W_{\text{valley}}$ separates longitudinal progress from transverse diffusion:
$$\Delta W_{\text{melt}} = \Delta W_\parallel + \Delta W_\perp, \qquad \|\Delta W_\parallel\|_F = |\cos\phi|\,\|\Delta W_{\text{melt}}\|_F, \qquad \frac{\|\Delta W_\perp\|_F^2}{\|\Delta W_{\text{melt}}\|_F^2} = 1 - \cos^2\phi.$$

- **Against archived parent descent $\Delta W_{180\text{k}\to 199\text{k}}$** (`58.66` legacy units): $\cos\phi = +0.1018$ (`+733σ` on single `230k` ckpt $\implies$ **`98.96%` transverse squared energy**; on the 7-checkpoint `224k..230k` orbit average, $\cos\phi = +0.072 \implies$ **`99.48%` transverse squared energy**).
- **Verified locally on CPU against productive revival descent $\Delta W_{199\text{k}\to 224\text{k}}^{\text{R4}}$** (`99.86` pure-Muon units, [outputs/02_audit_revival_trajectories_and_geometry.txt](outputs/02_audit_revival_trajectories_and_geometry.txt) L70–76): $\cos\phi = +0.1137$ (`+819σ` in `51,904,512`-D) $\implies$ `39.97` units downhill vs. **`349.30` units (`98.71%` squared energy) strictly transverse**!
- **Trajectory-Soup Collapse vs. Plastic Core-Tail Rupture**:
  - Averaging `7` hot checkpoints (`224k..230k`) cancels zero-mean Langevin orbit jitter, dropping `VAL` NLL by **`-0.0491` nats (`1.4752 → 1.4261`)** — still `+0.0507` nats degraded vs. `1.3754`.
  - Linearly blending `(1 - α) W_199k + α W_res_soup` rises monotonically across a **plastic barrier** (`1.3754 → 1.3875 [α=0.20] → 1.4474 [α=0.50]`), and grafting `W_res_soup`'s orthogonal SVD tail onto `W_199k`'s top-50% (`k = 256`) singular core spikes `VAL` NLL to **`1.5558` (`+0.1804` nats)** because the tail adapted to a `39.3°`-rotated coordinate frame.
  - Concurrently, AdamW's constant `wd = 0.025` at re-warmed LR shrank `shared_embedding.weight` by **`-4.98%`** (`265.87 → 252.63`), while Muon's 108-matrix norm inflated by **`+8.76%`** (`497.00 → 540.54`).

> [!IMPORTANT]
> **Forensic Harmonization of Pure 108-Muon (`51.90M`) vs. Legacy `probe_crystal_geometry.py` (`68.68M`) Norms**:  
> During our CPU audit ([scripts/02_audit_revival_trajectories_and_geometry.py](scripts/02_audit_revival_trajectories_and_geometry.py) §4), we traced why §5.2/§5.4 reported `||W_199k||_F = 623.20` and `||ΔW_res||_F = 387.58` (`36.0°`), whereas §5.8 Table (`R3`, `R4`, `350k`) reported pure 108-Muon displacements (`65.33 / 7.22°`, `99.86 / 10.75°`, `242.76 / 20.73°`). In [transformer.py L68–70](../../src/polyglot/model/transformer.py#L68-L70), `tie_embeddings=True` binds `encoder_embedding` and `decoder_embedding` to `shared_embedding`. The early scratch script `probe_crystal_geometry.py` L134 filtered `"shared_embedding" not in k and "lm_head" not in k`, retaining the two tied `encoder_embedding.weight` and `decoder_embedding.weight` aliases ($\sqrt{497.00^2 + 2 \times 265.87^2} = \mathbf{623.20}$). Filtering `"embedding" not in k and "lm_head" not in k` isolates the **exact 108 Muon matrices (`51,904,512` params)**, where `resurrect_300k`'s rotation angle is even larger (**`39.33°`** vs. `35.44°` vector / `36.0°` chord). Both metrics are tabulated side-by-side in Table 3.1 below; Paper B should standardize exclusively on the Pure 108-Muon column.

---

### 2.5 Revival Laws 7–10: SVD Core-Lock, `RMSNorm` Thermostat, $T^* = 1$ Centering, & Moving-Belay SDE

1. **Law 7 — Principal-Core Perturbation Penalty & In-Situ SVD Core-Lock** ([trainer.py L304–325, L994–1007, L1032–1038](../../src/polyglot/training/trainer.py#L304-L325)):
   - In `R1` (`1.3658`), `82.19%` of $\|\Delta W_{\text{R1}}\|_F^2$ occurred outside the top-50% (`k = 256`) singular core (`96.14%` outside `k = 64`), while principal singular values inflated by $\overline{\Delta\sigma_1 / \sigma_1} = \mathbf{+6.92\%}$ ($\overline{\Delta\sigma_{1..64}/\sigma_{1..64}} = +3.28\%$).
   - Surgically restoring $U_{64}^\top W_{\text{R1}} V_{64} \leftarrow \Sigma_{64}$ (`k = 64`, top `12.5%` rank = `1.56%` of matrix entries, leaving `98.44%` = `51.09M` weights free) with zero gradient steps cuts `VAL` NLL (`T=1`) by **`-0.0135` nats (`1.36586 → 1.35237`)**, `TEST` NLL (`T=1`) by **`-0.0117` nats (`1.34683 → 1.33515`)**, and optimal-temperature `VAL(T*)` by **`-0.0049` nats (`1.33750 → 1.33258`)**.
2. **Law 8 — Label-Smoothing Homeostatic `RMSNorm` Compensation**:
   - Enforcing $U_{64}^\top W(t) V_{64} \equiv \Sigma_{64}$ *in-situ* on every step in `R2` (`Core64 Err = 0.0391` across all 108 matrices = `3.7e-3` BF16 rounding floor; `Δσ_1 = +0.00%`) converged to **`1.3658` / `1.3659`** (`VAL(T*=0.90) = 1.33752` vs. `R1`'s `1.33750` — four-decimal equivalence!) while setting a revival record **`87.41%` (`28/32`) 5-Axis Mastery**.
   - CPU inspection ([outputs/02_audit_revival_trajectories_and_geometry.txt](outputs/02_audit_revival_trajectories_and_geometry.txt) §5) confirms that **AdamW raised mean `RMSNorm` gains $\bar{\gamma}_\ell$ in `26 / 32` normalization layers relative to `R1`** (`HidNorm γ: 0.55928 [W_199k] → 0.56819 [R1] → 0.57058 [R2]`) to re-establish the `T* = 0.90` under-confidence cushion mandated by `label_smoothing = 0.10`.
3. **Law 9 — Proper-Scoring Calibration Duality & Two-Point $T^* = 1.000$ Centering**:
   - Lowering effective uniform smoothing in `R3` to $\varepsilon_{\text{eff}} = 0.75(0.01) + 0.25(0.10) = 0.0325$ + ZPD token surprise reweighting ([trainer.py L943–992](../../src/polyglot/training/trainer.py#L943-L992)) broke the `1.3658` wall (`VAL = 1.3560`, `TEST = 1.3358`, `41.96` `en→da` BLEU) and shifted $T^*$ past `1.000` to `1.028` (`R4` at unweighted $\varepsilon = 0.0450$ measured $T^* = 0.970$). Two-point interpolation yields:
     $$\varepsilon^*(T^* = 1.000) \;=\; 0.0325 + \frac{1.028 - 1.000}{1.028 - 0.970}(0.0450 - 0.0325) \;=\; \mathbf{0.0385}.$$
4. **Law 10 — Hippocampus–Neocortex Moving-Belay Dynamics + Valley-Secant + `0`-LR Pre-Charge** ([trainer.py L239–291, L1050–1088](../../src/polyglot/training/trainer.py#L239-L291); [scheduler.py L87–101](../../src/polyglot/optim/scheduler.py#L87-L101)):
   - **Step-0 Valley-Secant & Momentum Seed**: Extrapolates $W_0 \leftarrow W_{199\text{k}} + 0.15(W_{199\text{k}} - W_{190\text{k}})$ (`VAL NLL = 1.37529` before step 1) and seeds $B_0 \leftarrow -(W_{199\text{k}} - W_{190\text{k}})$, followed by `400` (`R4`) or `500` (`350k`) steps at `lr = 0` (`_apply_reheat` returns `0.0`) to accumulate a `13M–16M`-token low-noise residual gradient into $\mu = 0.995$.
   - **Frequency-Selective Moving-Belay Filter**: Live explorer $W_t$ and FP32 shadow crystal $\tilde{W}_t$ satisfy
     $$W_{t+1} = W_t - \eta_t U_t - \eta_t \kappa (W_t - \tilde{W}_t), \qquad \tilde{W}_{t+1} = \beta \tilde{W}_t + (1 - \beta) W_{t+1} \quad (\tau_{\text{lag}} = \tfrac{1}{1-\beta} \in \{667, 1000\}).$$
     In Fourier frequency $\omega$:
     - For **high-frequency transverse gauge & minibatch hiss** ($\omega \gg 1 - \beta$), $\tilde{W}_t$ is quasi-stationary, exerting full Hookean restoring stiffness $\kappa = 0.08$ on $W_t$ while attenuating orbit variance on $\tilde{W}_t$ by $\frac{1 - \beta}{1 + \beta} \approx \frac{1}{1333\text{–}2000}$ (`ΔL_thermal → 0` even at Step 1!).
     - For **low-frequency secular valley descent** ($\dot{W}_t \approx -v_{\text{sec}}$), quasi-steady lag is $W_t - \tilde{W}_t \approx -\frac{\tau_{\text{lag}}}{1 + \eta\kappa\tau_{\text{lag}}}\,\eta U_{\text{sec}}$, yielding **secular Rayleigh permeability** $\frac{1}{1 + \eta\kappa\tau_{\text{lag}}} \in [0.89, 0.95]$ (`~90%+` unimpeded forward travel, zero tether back to $W_{199\text{k}}^*$, traversing `99.86` pure-Muon units in `R4` and `242.76` units by `350k`).

---

## 3. Reconciled Master Telemetry & Weight-Geometry Benchmark

All values below are cross-checked directly from `checkpoints/*/metrics.jsonl`, `backfill_cache.json`, local `.pt` tensors ([outputs/02_audit_revival_trajectories_and_geometry.txt](outputs/02_audit_revival_trajectories_and_geometry.txt)), and `VAL`/`TEST` forward evaluations ([OPTIMIZER_LAWS_AND_DYNAMICS.md §5.8](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md#L462-L472)):

| Run / Checkpoint | Span | Step-1 `VAL` NLL (`Δp`) | Max Spike NLL (`Δp`) | Final/Best `VAL` (`T=1`) | `VAL` (`T*` opt) | `TEST` NLL (`T=1`) | `TEST` `B4` BLEU (`da→en / en→da`) | Peak `B4` 5-Axis Mastery | Pure 108-Muon `\|\|W\|\|_F` / `ΔF` (Angle) | Legacy `[+2×E]` `\|\|W\|\|_F` / `ΔF` (Angle) | Tied `\|\|E\|\|_F` (`Δ%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `flagship_tempered_200k` | `0→200k` | — | — | `1.3754` | `1.3473` (`0.90`) | `1.3566` | `37.63 / 38.15` (`37.89`) | `85.68%` (`27/32`) | `497.00 / 0.00` (`0.00°`) | `623.2 / 0.00` (`0.00°`) | `265.87` (`0.00%`) |
| `flagship_hybrid_200k` | `0→200k` | — | — | `1.3722` | — | — | `37.32 / 38.21` (`37.77`) | `86.79%` (`27/32`) | `431.29 / 653.00` (`89.12°`) | `535.8 / 763.70` (`82.06°`) | `224.84` (`-15.43%`) |
| `probe_resurrect_300k` | `190k→230k` | `1.5221` (`+0.1394`) | `1.5612` (`+0.1785`) | `1.4752` *(230k)* | — | — | — *(greedy `37.69/39.70`)* | `84.69%` (`26/32 @221k`) | `540.54 / 351.58` (**`39.33°`**) | `647.9 / 387.58` (**`35.44°`**) | `252.63` (**`-4.98%`**) |
| `revival_r1_spring` | `199k→224k` | `1.4106` (`+0.0352`) | `1.4200` (`+0.0446`) | `1.3658` | `1.3375` (`0.90`) | `1.3468` | `37.65 / 38.20` (`37.92`) | `85.56%` (`28/32`) | `514.76 / 65.84` (`7.19°`) | `639.8 / 69.03` (`6.08°`) | `268.63` (`+1.04%`) |
| `revival_r2_corelock64` | `199k→224k` | `1.4105` (`+0.0351`) | `1.4201` (`+0.0447`) | `1.3659` *(exact `1.3658`)* | `1.3375` (`0.90`) | `1.3470` | `37.51 / 38.26` (`37.88`) | **`87.41%` (`28/32`)** | `508.15 / 65.08` (`7.32°`, `0°` `k=64`) | `634.5 / 68.33` (`6.14°`) | `268.62` (`+1.03%`) |
| `revival_r3_zpd_kl` | `199k→224k` | `1.3945` (`+0.0191`) | `1.4064` (`+0.0310`) | `1.3560` | `1.3541` (`1.03`) | `1.3358` | `37.89 / 38.02` (`37.95`) | **`87.41%` (`28/32`)** | `512.24 / 65.33` (`7.22°`) | `638.9 / 69.08` (`6.11°`) | `269.95` (`+1.53%`) |
| **`revival_r4_neocortex`** | `199k→224k` | **`1.3448` (`-0.0306`)** | **`1.3504` (`-0.0250`)** | **`1.3169`** | **`1.3126` (`0.97`)** | **`1.2975`** | `37.89 / 38.23` (`38.06`) | `85.19%` (`28/32`) | `525.39 / 99.86` (`10.75°`) | `649.4 / 102.50` (`8.93°`) | `269.90` (`+1.52%`) |
| **`flagship_neocortex_350k`** | `224k→350k` | **`1.3148` (`-0.0021`)** | `1.3297` (`+0.0128`) | **`1.2742`** | **`1.2715` (`0.97`)** | **`1.2566`** | **`38.37 / 38.63` (`38.50`)** | **`89.01%` (`29/32`)** | `632.12 / 242.76` (`20.73°`) | `748.2 / 256.18` (`18.85°`) | `283.04` (`+6.46%`) |

---

## 4. Prior-Art Differentiation Matrix

| Prior Work | Mechanism & Setting | Where Prior Work Stops / Differs | What Is Genuinely New in `polyglot` Package `03` |
| :--- | :--- | :--- | :--- |
| **`Gupta et al. (2023)` & `Ibrahim et al. (2024, TMLR)`** (*Simple and Scalable Strategies to Continually Pre-train LLMs*) | Re-warm annealed AdamW LLMs via linear warmup + upstream data replay + cosine/linear re-decay. | Accepts a sharp initial validation-loss spike across all peak LRs (`10%–100%` $\eta_{\max}$); does not diagnose orthogonalized momentum gauge shear. | Proves re-heating under Muon replays $\mathcal{L}(\eta_{\text{muon}})$ to `0.0044` RMSE via `98.7%–99.5%` transverse gauge shear, and eliminates the re-warming spike completely (`-0.0306` nats on Step 1). |
| **`Wen et al. (2024, ICLR 2025)`** (*Understanding Warmup-Stable-Decay / `WSD-S`*) | River-valley landscape model; `WSD-S` resumes from decayed checkpoints by ramping back onto the stable LR plateau. | Re-entering the stable plateau re-melts the quenched iterate back onto the hot river-wall envelope before the next decay. | Achieves **monotonic post-annealing condensation** (`1.3754 → 1.3169 → 1.2742`) without ever jumping back onto the river-wall thermal envelope. |
| **`Zhang, Choromanska & LeCun (2015, NeurIPS)`** (*Elastic Averaging SGD — `EASGD`*) | Distributed workers $x_t^i$ coupled to center $\tilde{x}_t$ via $-\eta\rho(x_t^i - \tilde{x}_t)$. | Formulated for multi-worker asynchronous SGD; Law 10's linear SDE is algebraically isomorphic to single-worker ($p=1$) `EASGD` *(must be cited explicitly!)*. | Discovers single-worker elastic EMA's role as a **high-pass transverse gauge damper** for constant-displacement **Muon + AdamW** (`wd = 0`), paired with Valley-Secant + Tikhonov gating for zero-spike post-annealing revival. |
| **`Au & Block (June 2026, arXiv:2606.25086)`** (*Training for the Model You Return — `PACE`*) | LQG-optimal coordinate-wise pullback $\min(1, \frac{\eta c d_t}{\sqrt{\hat{v}_t}+\epsilon})(\text{ema}_{t-1} - \theta_t)$ toward power-decay EMA for AdamW LMs. | Derived exclusively for diagonal second-moment AdamW ($\hat{v}_t^{-1/2}$ metric) during from-scratch training with standard weight decay. | Operates on **non-diagonal spectral-norm Muon (`Nesterov + Polar Express + NorMuon`)** with isotropic LR-scaled pullback, zero origin WD, and post-annealing crystal revival (`R4` $\to$ `350k`). |
| **`Nguyen (Dec 2026, Zenodo)`** (*`Wiener-Muon`*) | Damps low-SNR singular modes via $(M_t M_t^\top + \tau_t^2 I)^{-1/2} M_t$ using custom Gram-space cubic iterations. | Requires a separate custom inverse-square-root iteration in Gram space with absolute threshold $\tau_t$. | Exact **rectangular Block-Polar reduction `[X_unit, τ I_m]`** running inside **unmodified BF16 `Polar Express(8)`** with provably lower-bounded conditioning $\sigma_{\min} \ge \tau/\sqrt{1+\tau^2}$ + `PE32_FP64` negative control. |

---

## 5. Six Candid Open Ambiguities & Adversarial Challenges for Peer Review

To ensure Paper B can withstand aggressive ICLR / ICML / COLM reviewing, we flag six unresolved methodological tensions and discoveries from this packaging audit:

### Ambiguity 1 — Stacked-Intervention Attribution in `R4` (Passive EMA vs. Active Elastic Pull $\kappa$ vs. Static-Tether Release vs. `ls = 0.045`)
Look closely at the jump from `R1` (`VAL[T=1] = 1.3658`, `VAL[T*=0.90] = 1.3375`) to `R4` (`VAL[T=1] = 1.3169`, `VAL[T*=0.97] = 1.3126`):
- Evaluating both checkpoints at their own optimal temperature $T^*$ cleanly strips out the `label_smoothing: 0.10 → 0.045` calibration gain (`0.0240` of the `0.0489`-nat raw `T=1` delta), leaving a massive **`-0.0249`-nat temperature-invariant structural gain** (`1.3375 → 1.3126`, `3.5×` larger than `R1`'s `-0.0098`-nat gain over `W_199k`!).
- **However**, `R4` simultaneously changed *three* dynamical elements relative to `R1`:
  1. Removed the positional tether `crystal_anchor_wd = 0.08` pulling back toward $W_{199\text{k}}^*$ (allowing `99.86` vs. `65.84` pure-Muon travel),
  2. Evaluated and saved the **FP32 EMA shadow trajectory $\tilde{W}_t$ (`β = 0.9985`, `667`-step window)** rather than the raw terminal iterate $W_t$ (note: although `R1` decayed `lr → 0` at `224k`, an EMA over the final `~2,000` steps still averages across a wider trajectory segment!), and
  3. Added active elastic coupling `ema_elastic_pull` $\kappa = 0.08$ (`-lr * 0.08 * (W_t - W̃_t)`) plus `+0.15` Valley-Secant start (`-0.00009` nats at Step 0) and `tikhonov_gate = 2.5`.
- *Challenge for Reviewer*: Without a `2×2` factorial ablation on `199k → 224k` separating **(a) Passive FP32 EMA (`β = 0.9985, κ = 0`)** vs. **(b) Active Moving-Belay (`β = 0.9985, κ = 0.08`)** vs. **(c) Un-gated Moving-Belay (`tikhonov_gate = 0, β = 0.9985, κ = 0.08`)**, can we claim active elastic pullback $\kappa > 0$ (rather than passive FP32 EMA + `wd = 0` + Tikhonov gating) is causally necessary for the `-0.0249`-nat $T^*$ leap?

### Ambiguity 2 — Same-Distribution Multi-Epoch Continuation (`Epochs 5.2 → 9.2`) vs. True Domain-Shift Continual Pretraining
`R1–R4` and `flagship_neocortex_350k` continued training on the *identical* `11.11M`-pair `augmented_da_en` distribution from which `flagship_tempered_200k` condensed (`TEST NLL: 1.3566 → 1.2566`, proving genuine generalization rather than training-set memorization).
- *Challenge for Reviewer*: In `Gupta et al. (2023)` and `Ibrahim et al. (2024)`, practitioners re-warm to large peak LRs (`25%–100%` of $\eta_{\max}$) specifically when introducing a **new data distribution** (e.g. code, math, or a new language domain) that requires rapid macro-subspace reorganization. `R4` and `neocortex_350k` operated at gentle peak Muon LRs (`1.1e-3` and `1.0e-3` = `5.7%–6.3%` of `0.0175`) under an elastic shadow pull. Would `R4`'s recipe under-adapt on a true out-of-distribution continual-learning shift, or what happens if `R4` is run at `probe_tempered_resurrect_300k`'s exact hotter LR (`3.93e-3` = `22.5%` of `0.0175`)? (Notice also the LR confound between `resurrect_300k` at `3.93e-3` and `R1–R4` at `1.1e-3–1.2e-3`!)

### Ambiguity 3 — Exact Transformer Gauge Symmetries vs. Quasi-Flat Degenerate Basin Wandering
Section 5.2 attributes the `98.7%–99.5%` transverse step energy (`351.58` pure-Muon units, `39.33°`) to "zero-curvature internal gauge symmetries (`Q/K`, `V/O`, and residual-stream rotations)."
- *Mathematical Critique*: Inspect the actual `Seq2SeqTransformer` architecture ([configs/probe_tempered_resurrect_300k.yaml](../../configs/probe_tempered_resurrect_300k.yaml)):
  1. **`Q/K` + RoPE**: Because `RotaryEmbedding` applies position-dependent planar rotations *after* `q_proj` and `k_proj`, $W_Q \mapsto R W_Q, W_K \mapsto R W_K$ is only an exact functional symmetry when $R$ commutes with RoPE across all positions—restricting $R$ per head from $O(64)$ (`2,016` DOF) to `32` planar `SO(2)` rotations (`32` DOF)!
  2. **SwiGLU Nonlinearity**: $\operatorname{SiLU}(z) = z\sigma(z)$ is scale-nonlinear, so $W_{\text{gate}} \mapsto \alpha W_{\text{gate}}, W_{\text{down}} \mapsto \alpha^{-1} W_{\text{down}}$ is *not* an exact functional symmetry (unlike linear `W_up ↔ W_down` rescaling).
  3. **Orbit-Center Excess Loss (`+0.0507` nats)**: If `W_res` differed from `W_199k` purely by an exact zero-curvature gauge transformation plus zero-mean thermal orbit noise, then the 7-checkpoint orbit soup `W_res_soup` (`224k..230k`) would recover `~1.3754` — instead, it scores **`1.4261` (`+0.0507` nats higher)**!
- *Challenge for Reviewer*: Separate how much of the `39.33°` transverse displacement lies in **true exact continuous symmetries** (`V/O` head $GL(64)$ transformations, `W_up ↔ W_down` bilinear scalings, and Pre-Norm projective row/matrix scalings) versus **low-curvature / functionally lossy representation churn** across non-invariant circuits!

### Ambiguity 4 — Scale-Invariant Relative-Spectrum Gating (`[X_unit, τ I]`) & `0`-LR Pre-Charge Decay of the Valley-Secant Momentum Seed
Two subtle code-level behaviors in `muon.py` and `trainer.py` deserve explicit scrutiny:
1. **Scale-Invariance at `||M_t||_F → 0`**: Because [muon.py L512](../../src/polyglot/optim/muon.py#L512) normalizes `x_unit = xf / (frob + 1e-12)` *prior* to appending `tau * I_m`, `[X_unit, τ I_m]` filters **spectral flatness** ($\sigma_k / \|M_t\|_F$), not absolute gradient norm $\|M_t\|_F$. Even on pure isotropic white noise of arbitrarily tiny magnitude $\|M_t\|_F = 10^{-10}$, $\|O_\tau\|_F = 7.985$ (`35.3%` of $\sqrt{512} = 22.627$)—so unlike absolute-threshold `Wiener-Muon`, step size does not vanish automatically as $\|M_t\|_F \to 0$ without LR decay or Carnot thermal-gap control.
2. **Pre-Charge Decay of Valley-Secant Momentum Seed**: In [trainer.py L285–290](../../src/polyglot/training/trainer.py#L285-L290), Valley-Secant seeds `momentum_buffer` with `-(W_199k - W_190k)` (`secant_deltas`). Then during the `400` pre-charge steps (`lr = 0`), `self.optimizer.step()` executes on every step ([trainer.py L1183](../../src/polyglot/training/trainer.py#L1183)), multiplying `momentum_buffer` by $0.995^{400} = \mathbf{0.1347}$ (decaying `86.5%` of the secant momentum seed while accumulating live gradients, AND updating `NorMuon` `second_momentum_buffer` and `AdamW` `exp_avg` / `exp_avg_sq` at stationary weights $W_0$!). Note also that `W_199k - W_190k` has Frobenius norm `~35`, which is orders of magnitude larger or differently scaled than single-step `p.grad` tensors (`||G_t||_F ~ 0.01–0.05`)! Check whether seeding `momentum_buffer` with raw `-delta = -(W_199k - W_190k)` actually dominates $B_t$ across the `400` pre-charge steps (`0.1347 × 35 ≈ 4.7` vs. `200 × 0.02 ≈ 4.0`!)—effectively turning the early update direction into a smooth blend of the `9,000`-step macroscopic valley secant and the `400`-batch local gradient!

### Ambiguity 5 — Sequential Adaptive Protocol vs. Backfilled Summary Lines in `docs/RESEARCH_LOG.md`
Cross-checking [docs/RESEARCH_LOG.md](../../docs/RESEARCH_LOG.md#L12-L32) against the immutable Git commit log (`git log e3f6c3c~1..84be0c7`) and raw `checkpoints/*/metrics.jsonl` revealed three minor documentation discrepancies in `RESEARCH_LOG.md`'s backfilled `PR-01`/`PR-02` summary block that reviewers must see transparently:
1. **Sequential Adaptive Pre-Registration (`e3f6c3c → 83392fd → 10d9898 → 0ee9639 → 44a6147`)**: `R1–R4` were *not* four static configs frozen simultaneously before `R1`; rather, `e3f6c3c` pre-registered the 4-arm program, and each subsequent arm (`R2` adapted to `k=64` in `83392fd`; `R3` adapted to `ls=0.01, kl=0.25` in `10d9898`; `R4` adapted to `ls=0.045, β=0.9985, κ=0.08` in `0ee9639`; `neocortex_350k` pre-registered in `44a6147`) was committed to Git *prior to launching that arm*, over **`199,000 → 224,000` (`+25,000` steps)** rather than `200,000 → 220,000` (`+20,000` steps; at `s = 220,000`, `R4` was at `1.3216`, condensing to `1.3169` at `s = 224,000`).
2. **`R2` Best `VAL` NLL**: `RESEARCH_LOG.md` L19 typed `1.3688` (`s = 221.5k`), whereas `revival_r2_svd_corelock/metrics.jsonl` reached **`1.3659`** (`1.36575` exact FP64 token-weighted at `s = 224,000`, matching `R1`'s `1.3658` / `1.36586`).
3. **`TEST B4` BLEU Normalization / Length-Penalty Convention**: `RESEARCH_LOG.md` L21 & L31 list `38.68 / 38.94` (`R4`) and `39.05 / 39.63` (`neocortex_350k`), whereas `OPTIMIZER_LAWS_AND_DYNAMICS.md` §5.8 Table lists `37.89 / 38.23` (`38.06`) and `38.37 / 38.63` (`38.50`) on the `1,951`-pair `TEST` split (`beams = 4, α = 0.6`). The reviewer should verify `polyglot evaluate --split test --beams 4` directly and recommend an append-only `[CLARIFICATION]` note in `RESEARCH_LOG.md`.

### Ambiguity 6 — Why Did $\varepsilon = 0.0385$ Still Leave $T^* \approx 0.97$ on `flagship_neocortex_350k`?
In §5.9, linearly interpolating between `R3` ($\varepsilon_{\text{eff}} = 0.0325 \implies T^* = 1.028$) and `R4` ($\varepsilon = 0.0450 \implies T^* = 0.970$) predicted $T^* = 1.000$ at $\varepsilon^* = 0.0385$. Yet at `s = 350,000`, `flagship_neocortex_350k` ($\varepsilon = 0.0385$, unweighted CE) still measured **`VAL(T=1.00) = 1.2742` vs. `VAL(T*=0.97) = 1.2715`** ($T^* \approx 0.97$, a `0.0027`-nat residual calibration gap).
- *Likely Root Cause*: `R3` was **not** an unweighted proper-scoring CE run—`R3` used `zpd_surprise_curriculum: true` (`6.4×` boost on `[0.35, 3.8]`-nat uncertain tokens relative to `< 0.35`-nat mastered tokens), which artificially sharpened logits (`dec_norm_γ = 2.683`, `β_out = 5.650` vs. `R4`'s `2.601 / 5.475`) and inflated `R3`'s $T^*$ to `1.028`! Interpolating an unweighted run (`R4`) against a ZPD-reweighted run (`R3`) biased $\varepsilon^*$ upward: under *unweighted* CE, `label_smoothing > 0` always induces slight under-confidence ($T^* < 1$) on non-noisy validation tokens (`PR-08` is currently testing `label_smoothing = 0.0` directly on RTX 4090!).
