# REVIEW_NOTES — Package `04` (Law 7 SVD Core-Lock, Law 8 `decoder_norm` Gauge & 3-Width Servo, Law 3 Interface Impedance, `Gao ↔ Barbero` RoPE Cone Bridge)

*Independent external reviewer (Claude Opus, different model family), conversation `24db2501-54f8-45ba-bb3d-a3746ef5db74`, reviewed at `HEAD = 7c66e6d` on 2026-12-29. All of my commands ran CPU-only (`CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1`). I read archived `.pt` files read-only from `/run/media/th/Library/scratch/polyglot/` (README §3 says this is allowed). I ran no state-changing git commands. My scratch probes live in `/home/th/.gemini/antigravity/brain/24db2501-54f8-45ba-bb3d-a3746ef5db74/scratch/` (`probe_a_law7_nulls.py`, `probe_b_cone_carrier.py`, `probe_c_llm_layer0.py`, `gpu_law7_attribution.py`, `probe_b_out.txt`).*

> **Status:** FINAL. The bundled GPU attribution run (RTX 4090, run by the Orchestrator, output in `outputs/R04_law7_attribution_gpu.txt`) has returned. Its analysis and the final Law-7 mechanism verdict are in §9, and the §0 Law-7 rows are updated to match.

---

## 0. Verdict Matrix

| Claim | Sub-claim | Verdict |
| :--- | :--- | :--- |
| **Law 7** | Four-quadrant projector algebra, DOF count `442,368 / 51,904,512 = 0.8523%` | **CONFIRMED** |
| | "`45.86–47.07%` of revival displacement takes place in the `1,280`-D SwiGLU nullspace" as a *mechanistic finding* | **REFUTED**. This is a dimension count: the isotropic null gives `48.7–49.1%`, and the observed share is `0.94–0.96×` that null (§2.2). |
| | Zero-step `k=64` restoration numbers (`-0.0135` VAL / `-0.0117` TEST at `T=1`, `-0.0049` at `T*`) | **CONFIRMED** (reproduced by the package; the sign also reproduces in my 1-batch CPU smoke test) |
| | "Principal-Core Perturbation *Penalty*": the core is optimal and perturbing it injects miscalibration | **REFRAMED (GPU §9)**. The effect is real and specific to the principal subspace, but it splits cleanly into two parts. **(i)** Diagonal top-64 σ-deflation gives a T*-invariant gain on VAL, TEST and TRAIN, and it even helps the EMA checkpoint R4. **(ii)** Reverting the off-diagonal core shear is mostly sharpening/calibration on R1 (a small residual of −1.0 to −1.7 mnat at T*) and *harmful* on R4. Restoring the core on Q,K alone *hurts*. `core64` raises the ε=0.1 training objective by `+0.0114` vs R2, which is why in-situ R2 cannot keep the gain. |
| | Tier-1 novelty | **OVERSTATED** → Tier 3: a post-hoc principal-spectrum deflation observation. It becomes a Tier-2 candidate if a pre-registered replication on ≥3 other checkpoints succeeds. Prior art: MiLoRA, PiSSA, GPM / Adam-NSCL, Shuttleworth et al. 2024, WiSE-FT / LiNeS. |
| **R2 capability** | `87.41%` (`28/32`) peak as an in-situ-lock capability upgrade | **OVERSTATED**. One-probe difference, picked as the max over 25 checkpoints, exact tie at `best.pt`. The pre-registered R2 prediction 2 is **FALSIFIED**, but the ledger scores it `PARTIAL`. |
| **Law 8 Part A** | $\gamma_\ell\sigma_1(W_\ell)=\text{const}$ | **REFUTED** (agrees with the package) |
| | "Homeostatic RMSNorm compensation" replacement mechanism | **OVERSTATED**. The `+0.42%` gains offset `<10%` of the `−6%` deficit. The `0.07%` $\beta_{\text{sem}}$ match only shows that the AdamW subsystem moved almost identically in both runs (`‖E‖_F` `268.623` vs `268.613`). It is not evidence of a servo (§4.1). |
| **Law 8 Part B** | $\partial\mathcal L_{\text{train}}/\partial\bar\gamma_{\text{dec}}=0 \Rightarrow T^*_{\text{train}}=1$ under `ls=0` | **CONFIRMED WITH REFINEMENT**: holds in train mode, on the training distribution, at stationarity. It is generic to any free logit scale (NormFace / learnable temperature). |
| | "Exact gauge symmetry / Gauge Theorem Proved" | **OVERSTATED**. This is a readout-scale degeneracy, not a symmetry, because `E` is tied to the input. It was also an unregistered post-hoc rationalisation of the `PR-11` falsification (HARKing language, §4.3). |
| | 3-width $\bar\gamma_{\text{dec}}\propto d^{-1/2}$ "servo replacing μP multipliers" | **OVERSTATED**. The least-squares exponent is `−0.38`, and $d^{-1/3}$ fits better. Only 3 points, depth co-varies with width, and $\bar\gamma$ is non-stationary (`+48%` from 80k to 249k at `d=512`). Fixing `‖E‖_F` across widths already implies $\bar\gamma\sqrt d\approx$ const. No LR-transfer test was run (§4.4). |
| **Law 3** | Degree-0 homogeneity, so Muon has no direct authority over output scale | **CONFIRMED WITH REFINEMENT**. This holds only for the isotropic part. $\gamma_{\text{dec}}$ is strongly anisotropic (CV `20%`, max/mean `3.1×`), so Muon still sets $\|h\|$ through how $x_L$ spreads energy across channels (§5). |
| | Cross-optimizer Stable-Rank back-pressure (`80.1→85.1`, `grad_norm −29.7%`) | **OVERSTATED**: N=3, one seed, one step. The RMSNorm-Jacobian / embedding-scale channel ($\|e_v\|$ `×1.97`) explains it mechanically. Not unique beyond Everett et al. 2024. |
| **Gao ↔ Barbero** | Feature-axis LayerNorm removes `0.00%` of $\bar e$ | **CONFIRMED**, but it only refutes a *feature-axis* reading of `A1` |
| | $W_Q, W_K$ "amplify ĉ" as evidence | **CONFIRMED WITH REFINEMENT**. The gain ratio is not specific: top centered PCs are also amplified `1.2–2.2×`. The specific signatures are $W_V$ rejection and the new causal ablation. |
| | Layer-0 RoPE constant carrier is *causally* required | **CONFIRMED (new decisive CPU evidence, §6.3)**. Projecting ĉ out of E0/D0 Q,K raises NLL `1.29→5.41` (tempered) and `1.24→1.89` (gold_v3). A random-direction control changes NLL by `±0.0002`. |
| | "Carrier gain cranked up under `ls=0` to keep it at full amplitude" | **REFUTED**. The carrier kernel range shrinks from `10.7–19.5` to `2.0–12.8` logits, and `ls=0` models depend on it far less (§6.5). |
| | Link to Wave-3 L0 `q_proj` rank collapse | **SUGGESTIVE ONLY**. For PR-78, `|cos(v₁, ĉ)| = 0.48` (random baseline ≈ 0.036) and ρ(ĉ) = `8.97`. This is q-only: `k_proj` ρ = `1.25`. No causal test yet (§6.8). |

---

## 1. Ground-Truth Verification & Package Hygiene

1. **The spot-check does not verify ground truth in the reviewer sandbox.** It ran in `2.8 s`, but:
   - **Section `[1]` (the Law-7 core-lock) silently disappears.** In [`04_law8_gauge_and_3width_servo_cpu.py#L249-L267`](scripts/04_law8_gauge_and_3width_servo_cpu.py#L249-L267), `use_law7_digest` filters with `if p.exists()`. That returns `False` for symlinks into the unreadable `/run/media` mount, so neither branch fires. My stdout differs from the committed `outputs/04_…txt` by the whole `[1]` table. Fix: use `p.is_symlink() or p.exists()` (or `os.path.lexists`).
   - **13 of 15 checkpoints are symlinks.** Every row in `[2]–[4]` except `evergreen_carnot_v3/best.pt` and `flagship_evergreen_gold_v3/best.pt` therefore comes from `outputs/04_checkpoint_scalars_digest.json`, not from a `.pt`.
   - **All `VAL T*` values are hard-coded string literals** ([`#L296-L302`](scripts/04_law8_gauge_and_3width_servo_cpu.py#L296-L302), [`#L350-L354`](scripts/04_law8_gauge_and_3width_servo_cpu.py#L350-L354)). So are `dec_g @ 60k/80k/100k` ([`#L331`](scripts/04_law8_gauge_and_3width_servo_cpu.py#L331)) and the whole matched-80k `d=512` anchor row (`302.91`, `1.4208`, `~311.5`, `1.0634`; [`#L364-L383`](scripts/04_law8_gauge_and_3width_servo_cpu.py#L364-L383)). The middle point of the 3-width "servo" is never computed by the script.
   - *Recommendation:* print a `LIVE / DIGEST / LITERAL` provenance tag on every row, and stop describing literals as verified.
2. **Independent reload.** I reloaded the real `.pt` files for `W_0`, `R1–R4`, `tempered`, `gold_v3`, `scale_26m` and `scale_119m`. Probe A reproduces `outputs/01` exactly (`‖ΔW_R1‖_F = 65.8355`; quadrant shares `3.860 / 6.917 / 11.280 / 77.944%`; nullspace share `45.858%`). Probe B reproduces every ρ(Q/K/V) value in `outputs/04 §4` to two decimals.
3. **Data-hygiene error in the FINDINGS §4.2 Law-3 table.** The `evergreen_carnot_v3` row mixes two checkpoints:
   - From the `250k` digest: `VAL 1.3437`, `dec_g 1.575`, `β 4.064 / 2.174`.
   - From the `190k` checkpoint in `outputs/02 §1`: `SRank 51.7` and `‖W‖_F`. At 190k the other values are `VAL 1.3535`, `dec_g 1.380`, `β 3.552 / 2.106`.
4. **Mastery percentages are not probe fractions.** `87.41% ≠ 28/32 = 87.50%` and `83.70% ≠ 27/32`. The composite is rubric-weighted ([`reporting.py#L814-L840`](../../src/polyglot/reporting.py#L814-L840)). Always print both, labelled.
5. **`RESEARCH_LOG.md` L19.** All three typos are confirmed:
   - `revival_r2_svd_core_lock` → `revival_r2_svd_corelock`
   - `VAL NLL = 1.3688` → `1.3659` (FP64 `1.36575`)
   - `greedy` → `beams=4` (see `OPTIMIZER_LAWS` §5.5 L412)
   - **Fourth, more serious issue:** the verdict `PARTIAL (R2)` breaks §6.2.2. The adapted `R2` pre-registration (§5.4 L396–398) predicted (2) "`R2` should beat `R1`'s raw `T=1.0` endpoint (`< 1.360`)". Observed `1.36575` → **FALSIFIED**. Prediction (1), thermal-lift peak `≤ 1.402`, must also be scored binary from `metrics.jsonl`. Fix with an append-only erratum, not a rewrite.

---

## 2. Law 7 — Four-Quadrant Plasticity & Top-$k$ Core-Lock

### 2.1 Algebra & DOF — CONFIRMED
- The projector identities in FINDINGS §2.1 are correct; they are standard Pythagorean decompositions under $P_k\oplus P_\perp$, $Q_k\oplus Q_\perp$.
- The counts check out: $108\times 4096 = 442{,}368$. The parameter breakdown $72\cdot 262{,}144 + 24\cdot 917{,}504 + 12\cdot 917{,}504 = 51{,}904{,}512$ is exact, giving `0.8523%`.
- The note on Muon's polar step is correct. $\operatorname{polar}(\cdot)$ is nonlinear, so $U_k^\top B V_k=0$ does not imply $U_k^\top\operatorname{polar}(B)V_k=0$. The post-step affine re-projection is therefore needed.
- The "`98.44% (51.09M/51.90M)`" in `OPTIMIZER_LAWS` §5.4 L393/L398 is wrong as a *parameter* fraction. `98.44%` is the fraction of the $512\times512$ singular span; `99.15%` is the parameter fraction.

### 2.2 Null-model audit (new; `probe_a_law7_nulls.py`, CPU, real `.pt`)
For isotropic $\Delta W$, the expected quadrant share is $(\operatorname{rank}P/m)(\operatorname{rank}Q/n)$. I weighted this by the observed per-matrix $\|\Delta W_i\|_F^2$. The "radial" component is the plain per-matrix rescale $c_i = \langle\Delta W_i,W_{0,i}\rangle/\|W_{0,i}\|_F^2$.

| Run | CC obs / null | CT obs / null | TC obs / null | TT obs / null | **1280-D nullspace obs / null** | CC-diag share | **of which explained by $c_i\sigma_j$** | radial share of $\|\Delta W\|^2$ (mean $c_i$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| R1 | `3.86 / 0.80` (**4.81×**) | `6.92 / 6.44` (1.07×) | `11.28 / 10.87` (1.04×) | `77.94 / 81.89` (0.95×) | **`45.86 / 48.67` (0.94×)** | `2.77%` | **`84%`** (residual `0.45%`) | `4.61%` (`+2.90%`) |
| R2 | `0.00 / 0.80` | `8.70 / 6.40` (**1.36×**) | `11.93 / 10.87` (1.10×) | `79.37 / 81.93` | **`47.08 / 49.09` (0.96×)** | `0` | — | `1.27%` (`+1.39%`) |
| R3 | `3.06 / 0.80` (3.83×) | 1.08× | 1.07× | 0.96× | `46.63 / 48.78` (0.96×) | `1.95%` | `81%` | `3.11%` (`+2.42%`) |
| R4 (EMA) | `3.52 / 0.80` (4.41×) | 1.07× | 1.02× | 0.96× | `46.48 / 48.95` (0.95×) | `2.47%` | `82%` | `3.98%` (`+4.20%`) |

What this shows:
1. **The `46%` nullspace share is pure dimension counting.** FFN matrices carry `~68%` of $\|\Delta W\|^2$ (`58.9% FFNin + 9.3% FFNdn`), and $1280/1792 = 71.4\%$ of an isotropic update lands in the complement. The observed share is *slightly below* that null. Every "where `46%` of the displacement actually takes place" phrasing should be removed as a mechanistic claim.
2. **Off-core quadrants are isotropic.** CT, TC and TT sit at `1.02–1.10×` the null. The one real exception is R2's CT at `1.36×`, which is the in-situ compensation the package reports (`+25.7%`).
3. **The only enriched quadrant (CC, `~4–5×`) is mostly uniform norm growth.** `81–84%` of the diagonal core energy is reproduced by $W\mapsto(1+c_i)W$; the mean $c_i$ is `+2.9%` for R1 (compare `‖W‖_F` `+3.57%` and mean $\Delta\sigma_{1..64}/\sigma = +3.28\%$). The off-diagonal "shear" (`1.09%`) is only `~1.4×` the isotropic CC null (`0.80%`).
4. **R4 has the same core signature** (`4.41×`, radial-dominated, $\Delta\sigma/\sigma = +4.8\%$), yet restoring R4's core *hurts*. The core displacement pattern therefore cannot by itself be the "damage" that restoration repairs. Whatever separates R1 from R4 lies in how the rest of the network is coordinated (EMA versus live endpoint).

### 2.3 The feasible-set contradiction (central logical objection)
`W_R1_lock64` satisfies $U_{64}^\top W V_{64} = \Sigma_{64}$ **exactly**, so it is a feasible point of the `R2` optimisation. `R2` searched that manifold for 25k steps (same data order, seed and LRs) and converged to `1.36575`, not `≤ 1.3524`. So:
- **(a)** `W_R1_lock64` is *worse on the training objective* (ε = 0.10 label-smoothed CE, dropout on), and its held-out gain is an off-objective, post-hoc effect; or
- **(b)** the in-situ optimiser failed.

The monograph's own Law-8 "thermostat" paragraph (§5.5 L409–410) implicitly picks (a). Under (a), "perturbing the core injects internal miscalibration and gauge noise" (§5.4 L393) is not a statement about the loss landscape at all.

Further, `63.5%` of the `T=1` gain disappears at $T^*$, and $T^*$ moves `0.90 → 0.94`. Restoration makes an ε = 0.1-underconfident model *sharper*, which the smoothed training objective penalises. That fully explains why in-situ locking cannot keep it.

**Sign error.** FINDINGS §4.1 bullet 3 explains the `0.90 → 0.94` shift as "weakening late sublayer updates *reduces* directional concentration". With $p=\operatorname{softmax}(z/T)$, reduced concentration would push $T^*$ *down*, not up toward 1. The sign of that explanation is inverted.

What survives is the `−0.0049` at scalar $T^*$. Two mundane explanations remain open:
- **Non-scalar calibration**: entropy-dependent miscalibration that one global temperature cannot absorb.
- **Attention-temperature correction**: there is no QK-norm, and R1 inflated the QK-family $\sigma_1$ by `+8.8%` (`5.22 → 5.68`). Attention logits scale with $\sigma(W_Q)\sigma(W_K)$, so principal attention directions run roughly `15–18%` sharper. An output $T^*$ cannot undo an internal attention temperature.

Neither of these is "principal-circuit repair". The GPU bundle (§9) was designed to separate them. **Result:** both explanations are *rejected*. Entropy-binned T* changes nothing, and core restoration on Q,K alone hurts. The residual is instead carried by diagonal σ-deflation in the non-QK matrices (§9).

**Selection.** `k = 64` was chosen on VAL from a 10-point sweep. TEST corroborates it (`−0.0117`), so the `T=1` effect is real for this checkpoint.

### 2.4 Prior art & tier
| Prior work | Relation to Law 7 |
| :--- | :--- |
| MiLoRA (Wang et al., NAACL 2025, arXiv:2406.09044) | Freezes principal singular components and adapts only minor ones to protect pretrained knowledge: the same design idea as the in-situ core-lock |
| PiSSA (Meng et al., NeurIPS 2024) | Principal-subspace adaptation, the converse design |
| GPM (Saha et al., ICLR 2021); Adam-NSCL (Wang et al., CVPR 2021); OGD (Farajtabar et al., AISTATS 2020) | Project updates away from important / feature subspaces; the projection step mirrors the gradient projection at `trainer.py#L1150` |
| Shuttleworth et al. 2024, *LoRA vs Full Fine-tuning: An Illusion of Equivalence* (arXiv:2410.21228) | Post-hoc scaling-down of specific singular directions of a fine-tuning update improves pretraining-distribution modelling: the closest analogue to zero-step restoration |
| WiSE-FT (Wortsman et al., CVPR 2022); LiNeS (Wang et al., ICLR 2025) | Post-hoc shrinkage of the update toward the anchor improves held-out loss |

**Recommendation:** Tier 3 (an empirical observation in a new Muon-revival setting). Restore Tier 2 only if restoration beats all of the following at $T^*$ *and* at entropy-binned $T^*$: random-64 blocks, the band-65–128 and band-449–512 controls, radial-only removal, and matched WiSE-FT interpolation.

---

## 3. R2 Capability Claim (Ambiguity 3) — OVERSTATED
- **Effect size:** `28/32` vs `27/32` is a single discordant probe (exact McNemar p = 1.0).
- **Selection:** the `87.41%` is the *maximum over ~25 checkpoints* of a noisy, discrete (`3.1%`) series. That statistic is biased upward by roughly 1.5–2 SD of the per-checkpoint noise.
- **Tie:** at `best.pt @ 224k` the runs tie exactly on every axis (`83.70%`, `27/32`).
- **Context:** the pre-registered NLL prediction for R2 was falsified (§1.5), and R4 / `neocortex_350k` dominate it.
- **Recommended wording:** "In-situ `k=64` locking produced no measurable NLL or capability advantage over R1; the `+1` probe peak at 204k is within discretisation noise." Remove "highest capability score recorded across all 20+ runs" as a causal attribution to the lock.

---

## 4. Law 8

### 4.1 Part A — R1 vs R2 under ε = 0.10
- **The literal γσ₁ claim is REFUTED.** `outputs/01 §5B` shows QK γσ₁ `2.942` vs `3.151` (−6.63%) and FFNin `4.552` vs `4.879` (−6.70%).
- **The proposed replacement ("RMSNorm homeostasis + `β_sem` locked to `0.07%`") is not a compensation mechanism either:**
  - (i) Hidden-gain shifts of `+0.42%` against `−3.7…−7.4%` σ₁ deficits are `<10%` compensation.
  - (ii) $\beta_{\text{sem}}$ agrees to `0.07%` because the AdamW subsystem barely differs between the runs (`‖E‖_F` `268.623` vs `268.613`, `dec_g` `2.5172` vs `2.5152`, AdamW lr `1e-4`, identical seed and data). Both runs are pinned to the same ε = 0.1 smoothed-CE sharpness equilibrium ($T^* = 0.903$ in both).
- **Proposed replacement text for `OPTIMIZER_LAWS` §5.5 L410:**
  > *"Under ε-smoothed CE the training objective fixes the equilibrium output sharpness ($T^*\approx0.90$ at ε = 0.10). Locking 0.85% of Muon parameters leaves a highly degenerate feasible set, and the network re-reaches the same smoothed-CE equilibrium through a different internal parametrisation (`+36%` Core↔Tail enrichment; hidden RMSNorm gains `+0.42%`). No per-layer gain-conservation law ($\gamma_\ell\sigma_1(W_\ell)$) holds; the products differ by `3.8–6.7%`. Post-hoc restoration on R1 departs from this equilibrium toward sharper outputs, which lowers unsmoothed held-out NLL while the smoothed training objective would undo it."*

### 4.2 Part B — stationarity & $T^*_{\text{train}} = 1$ — CONFIRMED WITH REFINEMENT
- Since $z_v=\sum_c\gamma_c u_c e_{vc}$ is linear in $\gamma$, $\sum_c\gamma_c\,\partial\mathcal L/\partial\gamma_c = \partial\mathcal L(s z)/\partial s|_{s=1}$. With `wd = 0`, stationarity of $\gamma_{\text{dec}}$ in expectation implies $T^*=1$.
- This holds **only** (i) on the training distribution, (ii) in **train mode** (dropout on, the mode in which gradients are computed), and (iii) at stationarity.
- Condition (iii) holds only approximately: $\bar\gamma$ is still drifting at `+3.3e-6/step` near 249k. The EMA lag (τ ≈ 667) biases $T^*$ by only about `+0.001`, so this is negligible.
- Review 02's train-mode `0.9948` vs eval-mode `1.0459` decomposition is the correct explanation for $T^*_{\text{val}}>1$.
- The residual `PR-24` excess ($T^*_{\text{TEST}} = 1.0122$ at dropout 0) is the ordinary held-out overconfidence gap (Guo et al. 2017; Mukhoti et al. 2020). With ~6×10⁴ test tokens, the standard error of $T^*$ is a few ×10⁻³, so `+0.012` is not sampling noise. To test the "rare-token" hypothesis, stratify $T^*$ by target-frequency bucket and by predictive entropy on TEST vs `carnot_monitor`.
- **Novelty:** the result holds for *any* free logit scale. It is the learnable-scale result for normalized softmax (NormFace, Wang et al. 2017) and CLIP's learnable temperature. Tier 3–4, not Tier 2.

### 4.3 "Exact gauge theorem" — OVERSTATED; methodology flag
- $(E,\gamma_{\text{dec}})\mapsto(\alpha E,\gamma_{\text{dec}}/\alpha)$ is **not** a network symmetry. The embedding is tied: $x_0=e_v$ scales by $\alpha$ while every pre-normed sublayer output does not, so residual mixing ratios change at every layer. Call it a *readout-scale degeneracy / servo* (as Review 02 also noted).
- The empirical evidence is a single pair of single-seed runs at 60k: `‖E‖` `−5.85%`, `γ̄` `+8.42%`, product `+2.1%`.
- **HARKing.** `PR-11` pre-registered "$T^*\approx1.000$" (RESEARCH_LOG L166), and this was **FALSIFIED**. FINDINGS §3.2 then says "*This single equation makes two sharp, non-obvious predictions, both decisively confirmed*" and "*Exact Law-8 Gauge Theorem Proved!*". Neither the gauge cancellation nor the $d^{-1/2}$ scaling was pre-registered (the `PR-13/14` pre-regs concern capacity NLL only). This breaks §6.1/§6.2.
- Relabel both as **post-hoc explanations**, then pre-register a real test. Example: `Homeo E ∈ {270, 340}` (two runs), with predicted $T^*\in[1.055,1.070]$ and $\bar\gamma_{\text{dec}}\cdot\|E\|_F$ within `±3%` of PR-11 at matched steps.

### 4.4 Three-width $d^{-1/2}$ servo — OVERSTATED
- **Fit.** Least squares on $(\ln d,\ln\bar\gamma)$ for `(384, 1.5578), (512, 1.4208), (640, 1.2807)` gives slope **`−0.38`**.
  - $d^{-1/2}$ leaves a `±3%` spread in $\ln\bar\gamma+\tfrac12\ln d$ (`−5.05%` at 384).
  - $d^{-1/3}$ leaves only `±1.5%`.
  - Anchoring at `d=512` and quoting "`+0.78%` at 640" hides the poorer fit.
  - Three points with a two-parameter law leave one residual DOF, far below the §6.2.4 gate ($N\ge5\times$DOF).
- **Confounds:**
  - depth co-varies with width (4/6/8 layers);
  - NLL differs (`1.527 / 1.369 / 1.283`);
  - $\bar\gamma$ is **non-stationary**: `1.4208 @80k → 2.1045 @249k` at `d=512` (`+48%`), which dwarfs the `±10%` width effect. "Matched 80k" is a snapshot, not an equilibrium.
- **Dimensional reading.** A width-invariant cap `‖E‖_F ≤ 300` fixes $\|e_v\|\approx2.43$ for every $d$. Logits are $\|h\|\,\|e_v\|\cos\theta$ with $\|h\|\approx\bar\gamma\sqrt d$, so a width-invariant target sharpness implies $\bar\gamma\sqrt d\approx$ const. The scaling is an identity forced by the cap's parametrisation, not an emergent servo.
- **Definition issue.** $\beta_{\text{out}} = \overline{\|e_v\|}\,\bar\gamma$ (FINDINGS §4.1) omits the $\sqrt d$ factor, so it is **not** comparable across widths.
- **μP.** μP / u-μP / CompleteP concern *hyperparameter transfer* (optimal LR / init invariance) and feature-learning limits. No LR sweep was run at any width. A learnable `wd=0` output gain absorbing readout scale is already discussed in u-μP, and Muon's spectral-norm geometry is itself width-aware (Bernstein & Newhouse 2024; Large et al. 2024; Liu et al. 2025). "Replaces manual μP multipliers" is unsupported until an LR grid (≥3 Muon × 3 AdamW LRs at `d=384` and `640`, ≥20k steps) shows a shared optimum.
- **Recommendation:** downgrade to "observation consistent with the cap-implied identity", Tier 4.

---

## 5. Law 3 — Interface Impedance

- **Algebra — CONFIRMED WITH REFINEMENT.** RMSNorm is degree-0 homogeneous for $\|x\|^2/d\gg\epsilon$. But $\|h\|=\sqrt d\,\operatorname{rms}(\gamma)$ only if $x_L$'s energy is uniform across channels. In general $\|h\|^2=\sum_c\gamma_c^2u_c^2$ with $\sum_c u_c^2=d$.
- **$\gamma_{\text{dec}}$ is strongly anisotropic:**
  - `gold_v3 @249k`: mean `2.10`, std `0.42`, min `0.17`, max `6.54`, so $\sqrt d\,[\min,\max]\gamma = [3.9, 147.9]$.
  - `evergreen_carnot_v3`: contains a negative channel.
- **Restatement:** Muon has no authority over the *isotropic* part of output scale, but retains direct algebraic authority through how $x_L$ spreads energy across $\gamma$-weighted channels, e.g. a massive-activation channel aligned with $\max\gamma$.
- **Back-pressure — OVERSTATED.**
  - Evidence base: 3 runs, one seed, one step.
  - Mechanistic alternative: faster AdamW doubled $\|e_v\|$ (`1.12 → 2.21`) and hence the residual-stream scale. The pre-norm Jacobian $\partial\,\mathrm{RMSNorm}/\partial x\propto1/\operatorname{rms}(x)$ shrinks every sublayer gradient, which fits `grad_norm −30%`.
  - Muon's step magnitude is independent of gradient norm (orthogonalised), so `grad_norm` is not a Muon-side quantity.
  - Decisive test: ≥3 seeds × {slow, fast AdamW} at **equal** `Homeo E` cap. If the SRank gap vanishes at fixed `‖E‖`, the "back-pressure" is the embedding-scale channel, already covered by Everett et al. 2024 and μP's input multiplier.

---

## 6. `Gao ↔ Barbero` Bridge (Ambiguity 6) — the strongest claim in the package, now causally supported

### 6.1 LayerNorm `0.00%` — CONFIRMED
Feature-axis centering removes only $\bar e$'s projection onto $\mathbf 1_d$, which is empirically ≈ 0. This refutes only a feature-axis implementation of `A1`. `ARCHITECTURE.md` L145's "zero-mean centering after `shared_embedding`" is ambiguous; vocabulary-axis centering *does* remove $\bar e$.

### 6.2 Amplification ratio is not specific (`probe_b`)
Trained $W_Q, W_K$ amplify high-variance input directions in general: the top-5 *centered* PCs reach ρ = `1.2–2.2`. Examples: tempered E0 $W_Q$ ρ(PC1) = `2.02` vs ρ(ĉ) = `1.92`; $W_K$ `2.21` vs `2.51`. The specific signature is **$W_V$**: ρ_V(ĉ) = `0.38–0.79`, while ρ_V(PCs) = `1.1–1.7`. That is selective rejection of the constant, consistent with Cancedda 2024.

### 6.3 Causal ablation (new, decisive; 64 directional VAL sequences, eval mode, CPU)
Projection is applied to the *inputs* of E0/D0 `q_proj, k_proj` only; V is untouched.

| Checkpoint | Baseline NLL | **−ĉ (Q,K)** | −random unit (Q,K) | −PC1 (Q,K) | E0 nEnt / mass\|Δ\|≤1: base → −ĉ | D0 nEnt / mass\|Δ\|≤1: base → −ĉ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| tempered_200k (ls=.10, d512) | `1.2926` | **`5.4072`** | `1.2928` | `1.2930` | `0.310/0.820 → 0.865/0.294` | `0.309/0.684 → 0.858/0.335` |
| gold_v3 @249k (ls=0, d512) | `1.2374` | **`1.8881`** | `1.2374` | `1.2316` | `0.295/0.724 → 0.572/0.474` | `0.295/0.697 → 0.617/0.472` |
| scale_26m (ls=0, d384) | `1.3463` | **`1.8546`** | `1.3464` | `1.3572` | `0.316/0.735 → 0.540/0.509` | `0.346/0.713 → 0.594/0.516` |
| scale_119m (ls=0, d640) | `1.1832` | **`1.3247`** | `1.1831` | `1.1908` | `0.315/0.687 → 0.474/0.566` | `0.283/0.717 → 0.474/0.568` |

This moves the bridge from correlational to causal, at least post hoc.

*Caveat:* projecting out ĉ also removes per-token fluctuation along ĉ. A purer ablation would subtract the constant $\bar x$ only; it is a cheap follow-up.

### 6.4 Carrier kernel shape
$s(\Delta)=\bar q_h^\top\mathcal R_\Delta\bar k_h/\sqrt{d_h}$ with $\bar q_h=W_{Q,h}\bar x$ and $\Delta=j-i$.
- **Peak:** in every E0 head of every checkpoint, $s(\Delta)$ peaks at $\Delta=0$. Here $s(0)-\text{median}$ is `+2…+13` logits and $s(0)-s(\pm1)$ is `~1–4` logits. The content-score std (random token pairs, carrier removed) is only `0.8–2.0`.
- **Interpretation:** the carrier dominates L0 attention logits and implements a diagonal-plus-local window. This is Barbero et al.'s diagonal-head construction (Thm 5.3), realised with one shared constant vector.
- **Decoder heads:** D0 heads lean toward $\Delta=+1$, which is masked, so the effective peak is $\Delta=0$, then $\Delta=-1$.
- **Frequency content:** amplitude is *broad-band*. Fast planes (period < 16 tokens) hold `0.13–0.72`; slow planes (period > 256) hold `0.10–0.55`. The slow-plane part contributes a near-constant offset that cancels in softmax. "High-frequency carrier" should be softened to "broad-band carrier with positional structure from the fast planes".

### 6.5 "Cranks gain higher to keep full amplitude" — REFUTED
ρ rises under `ls = 0`, but the carrier's absolute kernel range *falls*:
- E0 range: `10.7–19.5` (tempered) vs `4.4–11.9` (gold_v3), `2.6–12.8` (26m) and `2.0–9.2` (119m).
- Cone energy share of $\mathbb E\|x\|^2$: `0.68` vs `0.23–0.36`.
- Dependence on the carrier: ablation ΔNLL is `+4.11` (tempered) vs `+0.14 … +0.65` for the `ls=0` runs.

This is partial compensation plus reduced reliance. Note also that `ls` and cone share co-vary with run identity (caps, schedules), with N = 1 per cell.

### 6.6 Ambiguity 6 — would vocabulary-centroid removal break L0 without q/k bias?
- **Post-hoc: yes** (§6.3).
- **Trained from scratch: not guaranteed.**
  - Subtracting the *uniform-vocabulary* mean $\bar e$ leaves the *frequency-weighted* mean of real text non-zero (Zipf), so a constant remains available.
  - BOS, EOS and direction tokens also provide anchors.
  - Centering must therefore be a **frequency-weighted reparametrisation** enforced at every step: $e_v\leftarrow\tilde e_v-\sum_u\pi_u\tilde e_u$.
- **Proposed pre-registered 2×2** (3 seeds each, 60k steps):
  - Factors: {centering: none | frequency-weighted reparam} × {`q_bias, k_bias`: off | on}.
  - Metrics: L0 nEnt, mass \|Δ\|≤1, ĉ-ablation ΔNLL, VAL / TEST NLL, TEST Beam-4 BLEU.
  - **Predictions:**
    - (A) centered / no-bias: L0 nEnt `≥ +0.10` above control **and** VAL NLL `≥ +0.010` worse, *or* a regenerated constant direction with `|cos| > 0.5` to the frequency-weighted mean of post-norm inputs;
    - (B) centered + bias: within `0.003` nats of control;
    - (C) bias without centering: within `0.003` of control (redundant).
  - **Falsifier:** centered / no-bias within `0.003` nats and `0.02` nEnt of control with no recoverable constant direction.

### 6.7 Prior art & tier
Keep as a **Tier-2 candidate** now that causal evidence exists. Before finalising, have the analyst check:
- Bis et al. (NAACL 2021) on common embedding drift;
- Sun et al. 2024 (massive activations) and Xiao et al. 2024 (attention sinks) as implicit biases;
- Haviv et al. 2022 and Chi et al. 2023 on positional information without explicit biases.

### 6.8 Wave-3 LLM link (`probe_c`) — suggestive only

| Checkpoint | L0 `q_proj` SRank | \|cos(v₁, ĉ)\| | ρ(ĉ) | share of ‖W_Q‖² along ĉ | `k_proj` ρ(ĉ) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `PR-78` (`llm_110m_d12_unified_looped_k3_relusq_carnot_24k`), collapsed | `2.24` | `0.48` (random ≈ 0.036) | `8.97` | `10.5%` | `1.25` (no amplification) |
| `llm_110m_d12_k3_equimuon_carnot_24k`, rescued | `77.6` | `0.31` | `1.41` | `0.3%` | — |

- The collapsed direction is partly cone-aligned (≈23% of $v_1$), but the mechanism is **q-only**: a "query-constant" head, attention = relative position × key content. That is not Barbero's symmetric $q=k=c$ construction.
- ~77% of $v_1$ is unexplained; it may be a massive-activation / BOS direction.
- Run a §6.3-style ablation on LLM checkpoints before writing this link into §6.14.7.

---

## 7. Concrete Edit List

1. **`docs/OPTIMIZER_LAWS_AND_DYNAMICS.md`:**
   - §5.4 L393 and L398: replace "`98.44% (1 − 0.125² = 51.09M / 51.90M)`" with "`98.44%` of the 512×512 singular span; `99.15%` (`51,462,144 / 51,904,512`) of Muon parameters".
   - §5.4 L393: restate Law 7 using the §9.3 wording and drop "the top 12.5% principal singular circuit is already optimal". Also correct §5.4 L387 / §5.8: the R4 "negative control" is driven by off-diagonal reversion, and diag-only deflation *helps* R4.
   - Add the §2.2 null table: nullspace share = dimension count; CC diagonal ≈ `84%` radial.
   - §5.5 L410: replace with the §4.1 text.
   - §5.5 L411–412: replace the "highest capability score … protected compositional circuits" attribution with the §3 wording.
   - §3.3: add the anisotropic-γ refinement (§5).
2. **`docs/RESEARCH_LOG.md`** (append-only):
   - `[ERRATUM]` block for L19's three typos.
   - `[OUTCOME-ADDENDUM]` rescoring R2 strictly: prediction 2 **FALSIFIED** (`1.36575 > 1.360`), prediction 1 scored from `metrics.jsonl`.
   - Note that the Law-8 gauge and $d^{-1/2}$ statements are post-hoc and unregistered.
3. **`FINDINGS_AND_METHODOLOGY.md` (this package):**
   - §3.2: remove "predictions … decisively confirmed" / "Gauge Theorem Proved"; call them post-hoc.
   - Replace the $d^{-1/2}$ headline with "fitted exponent `−0.38` (3 pts), consistent with $\bar\gamma\sqrt d\approx$ const implied by the width-invariant `‖E‖_F` cap".
   - §4.1 bullet 3: fix the sign.
   - §4.2: fix the `evergreen_carnot_v3` row.
   - §5.2 bullet 3: drop "full amplitude".
   - §2.1 box: drop "where 46% actually takes place".
4. **`ARCHITECTURE.md`:**
   - §1.2 L42: "β_semantic … is invariant" is refuted (`1.42–3.22` across runs).
   - §1.2 L43: reinterpret the `4–5×` L0 QK temperature as the RoPE carrier, which is causally required for local attention, not as fighting the cone.
   - L145 `A1`: specify frequency-weighted vocabulary-axis reparametrisation and attach the §6.6 2×2. Warn that naive removal breaks L0 locality post hoc (§6.3).
5. **`paper/NOVELTY_AND_PRIOR_ART.md`:**
   - Law 7: Tier 1 → Tier 3 (reframed as post-hoc principal-spectrum deflation, §9.3; Tier-2 candidate only after a pre-registered ≥3-checkpoint replication), adding MiLoRA, PiSSA, GPM, Adam-NSCL, Shuttleworth 2024, WiSE-FT and LiNeS.
   - Law 8 gauge: Tier 3–4 (NormFace / learnable temperature).
   - Law 8 width servo: Tier 4 (cap-implied identity) unless an LR-transfer study is run.
   - Gao ↔ Barbero: Tier-2 candidate, now with causal ablation evidence.
6. **Spot-check script:** fix the `[1]` gating bug; add `LIVE / DIGEST / LITERAL` provenance tags; compute (do not hard-code) the 80k `d=512` anchor from `archive step_080000.pt` when the archive is mounted.

---

## 8. What the Package Does Well
- The pre-computed outputs are reproducible to the printed precision. The authors flagged the γσ₁ failure, the DOF discrepancy and the ledger typos themselves.
- The `R2` in-situ lock is implemented correctly: residual `0.0136%`, matching the TF32 floor.
- The cone / Layer-0 analysis was the right place to look. It turns out to be the package's most robust mechanistic result.

---

## 9. Bundled GPU Attribution Run (executed by Orchestrator `9de72506-…` on RTX 4090) — results in §9.1–9.4
Script: `/home/th/.gemini/antigravity/brain/24db2501-54f8-45ba-bb3d-a3746ef5db74/scratch/gpu_law7_attribution.py`. It reuses script 03's evaluation and $T^*$ code path and is smoke-tested on CPU with 1 batch.

- **Rows** (zero gradient steps):
  - references: `W0`, `R2`, `R1`
  - core restoration variants: `R1_core64`, `R1_core64_QKonly`, `R1_core64_noQK`, `R1_diag64`, `R1_offdiag64`, `R1_coreRadial64`
  - radial / interpolation controls: `R1_radialAll`, `R1_interp{0.97, 0.95, 0.90}`, `R1_interpAll0.95`
  - random and off-core band controls: `R1_rand64_s{0,1,2}`, `R1_band65_128`, `R1_band449_512`
  - Ambiguity 2: `R1_core512`, `R1_nullOnly`
  - EMA control: `R4`, `R4_core64`, `R4_diag64`, `R4_radialAll`
- **Splits:** VAL, TEST, TRAIN-subset.
- **Columns:** NLL(T=1), $T^*$, NLL($T^*$), NLL at entropy-binned $T^*$ (4 label-free bins), and ε = 0.10 smoothed CE.

**Decision rules (stated before seeing results):**
- **Principal-circuit repair (Law 7 retains Tier ≥ 2):** `R1_core64` beats *all* of `rand64` (mean of 3), `band65_128`, `band449_512`, `radialAll`, `coreRadial64` and the best `interp` by `≥ 0.002` nats on VAL **and** TEST, at both scalar and entropy-binned $T^*$.
- **Radial / attention-temperature effect:** `coreRadial64` or `radialAll` recovers `≥ 70%` of `core64`'s $T^*$ gain, or `QKonly` recovers `≥ 70%` of it.
- **Generic shrinkage:** some `interp` matches `core64` within `0.001` at $T^*$.
- **Feasible-set test:** if `R1_core64` has *higher* TRAIN smoothed CE than `R2` while having lower VAL NLL, the gain is an off-objective / regularisation effect, which explains why in-situ R2 cannot retain it.
- **Ambiguity 2:** `R1_core512` vs `R1` at $T^*$ measures how much of R1's revival gain lives inside W₀'s 512-D active span. `R1_nullOnly` measures what the rectangular nullspace contributes.

**CPU smoke preview (1 batch per split; NOT conclusive, shown only so the reader knows the pipeline works):**

| Row | VAL T=1 | VAL $T^*$ / NLL($T^*$) | VAL entropy-binned | TRAIN NLL($T^*$) | **TRAIN ε=0.1 CE** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| R2 | 1.36085 | 0.908 / 1.32467 | 1.32411 | 1.17155 | 2.34550 |
| R1 | 1.36110 | 0.907 / 1.32471 | 1.32422 | 1.17096 | 2.34472 |
| R1_core64 | 1.34681 | 0.919 / 1.32170 | 1.32094 | 1.16984 | **2.35748 (+0.0128 vs R1)** |
| R1_offdiag64 (shear removed, σ-inflation kept) | 1.34800 | 0.918 / 1.32126 | 1.32037 | 1.17136 | 2.35114 |
| R1_coreRadial64 | 1.35972 | 0.905 / 1.32212 | 1.32140 | 1.16756 | 2.34414 |
| R1_radialAll | 1.35930 | 0.908 / 1.32357 | 1.32274 | 1.17132 | 2.34504 |

The preview is consistent with the feasible-set explanation: `core64` *raises* the smoothed training objective. It also hints that removing off-diagonal shear, not the σ inflation, carries most of the `T=1` gain. One batch (~11k tokens) cannot carry a verdict; the full run decides.

### 9.1 Full GPU results (RTX 4090, FP32; VAL 73,792 tok, TEST 73,450 tok, TRAIN subset 559,011 tok, eval mode)
All values are Δ vs `R1` in **millinats** (negative = better). Absolute values are in `outputs/R04_law7_attribution_gpu.txt`. R1's absolute values are VAL `1.36586 / 1.33654 / 1.33557`, TEST `1.34682 / 1.31707 / 1.31602`, TRAIN NLL(T*) `1.15808`, TRAIN ε-CE `2.33286`.

| Row | VAL T=1 | VAL @T* (T*) | VAL @T* entropy-binned | TEST T=1 | TEST @T* | TEST @T* entropy-binned | TRAIN @T* | **TRAIN ε=0.1 CE** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R2 (in-situ lock) | −0.2 | −0.0 (0.916) | −0.1 | +0.1 | +0.3 | +0.3 | +0.2 | +0.4 |
| **R1_core64** | **−14.9** | **−4.7** (0.928) | −4.6 | **−12.9** | **−2.7** | −2.6 | −2.0 | **+11.8** |
| R1_core64_QKonly | +0.8 | **+0.5** | +0.4 | +2.4 | **+2.2** | +2.2 | +1.9 | +1.4 |
| R1_core64_noQK | −13.4 | −3.9 (0.927) | −3.8 | −13.0 | −3.5 | −3.3 | −2.2 | +11.3 |
| **R1_diag64** | −7.7 | **−6.9** (0.915) | **−7.0** | −6.4 | **−5.6** | **−5.6** | **−5.6** | +1.5 |
| R1_offdiag64 | −10.9 | −1.7 (0.928) | −1.8 | −10.2 | −1.0 | −0.9 | −0.2 | +5.9 |
| R1_coreRadial64 | −3.1 | **−4.2** (0.913) | −4.3 | −2.5 | **−3.6** | −3.5 | −3.0 | **−0.4** |
| R1_radialAll | −1.3 | −1.0 | −1.1 | −0.9 | −0.6 | −0.7 | +0.4 | +0.3 |
| R1_interp0.97 / 0.95 / 0.90 | −0.7 / −1.2 / −2.3 | +0.1 / +0.1 / +0.4 | +0.1 / +0.1 / +0.4 | −0.7 / −1.1 / −2.1 | +0.1 / +0.2 / +0.5 | +0.2 / +0.2 / +0.6 | ≈0 / +0.2 / +0.4 | +0.4 / +0.7 / +1.5 |
| R1_interpAll0.95 | +0.1 | +0.1 | +0.1 | +0.1 | +0.1 | +0.1 | +0.2 | −0.0 |
| R1_rand64 (mean of 3 seeds) | +0.1 | +0.3 | +0.3 | +0.1 | +0.3 | +0.4 | +0.3 | +0.2 |
| R1_band65_128 | +1.7 | +1.1 | +1.0 | +1.4 | +0.7 | +0.7 | +1.1 | +0.3 |
| R1_band449_512 | +0.1 | +0.4 | +0.4 | +0.3 | +0.6 | +0.7 | +0.5 | +0.8 |
| R1_core512 | +0.9 | **+15.8** (0.939) | +16.3 | +3.3 | +18.3 | +18.8 | +16.0 | +26.5 |
| R1_nullOnly | +5.6 | **+13.7** (0.927) | +14.2 | +4.6 | +12.7 | +13.3 | +11.8 | +16.3 |
| *W0 (for reference)* | +9.5 | +9.7 (0.916) | +9.9 | +9.7 | +10.0 | +10.3 | +12.3 | +9.1 |

EMA control, Δ vs `R4`:

| Row | VAL T=1 | VAL @T* | VAL @T* entropy-binned | TEST T=1 | TEST @T* | TRAIN @T* | TRAIN ε-CE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R4_core64 | +2.6 | **+3.7** | +3.2 | +5.4 | **+6.5** | +6.4 | +19.0 |
| **R4_diag64** | −1.7 | **−2.7** | −2.9 | +0.0 | **−1.0** | −1.3 | +6.8 |
| R4_radialAll | −1.9 | −1.9 | −2.0 | −1.5 | −1.5 | −0.1 | +3.3 |

### 9.2 Pre-stated decision rules, scored strictly
1. **Principal-circuit repair.** `core64` had to beat every control by ≥2 mnat at T* and entropy-binned T* on both VAL and TEST. **FAILED.** `coreRadial64` is within 0.5 mnat on VAL and *better* on TEST (−3.6 vs −2.7). `diag64` beats `core64` outright (VAL −6.9 vs −4.7; TEST −5.6 vs −2.7).
2. **Radial / attention-temperature effect.** Two hypotheses were bundled under this rule.
   - The radial branch is **MET**: `coreRadial64` recovers `90%` (VAL) and `133%` (TEST) of `core64`'s T* gain.
   - The attention-temperature branch is **REJECTED**: `QKonly` *hurts* (+0.5 / +2.2), and the entire gain sits in VO+FFN (`noQK`).
   - Important: global rescaling (`radialAll`, −1.0 / −0.6) recovers only ~20%. The deflation is **specific to the principal subspace**, not a matrix-wide scale effect.
3. **Generic WiSE-FT shrinkage.** **REJECTED.** No interpolation helps at T* at all (+0.1 to +0.5 mnat); the gain is not anchor-ward shrinkage.
4. **Feasible-set test.** **CONFIRMED.** `R1_core64` satisfies R2's constraint exactly. It has *higher* TRAIN ε=0.1 CE than R2 (`2.34469` vs `2.33328`, +11.4 mnat) while having lower VAL/TEST NLL. The gain is invisible to, and indeed penalised by, the training objective. That is exactly why in-situ R2 converged back to R1's NLL.
5. **Non-scalar calibration.** **REJECTED.** Entropy-binned T* changes every Δ by ≤0.5 mnat, so the T*-invariant residuals are genuine.
6. **Ambiguity 2.** Both `core512` (revert all of W₀'s 512-D span, keep the nullspace) and `nullOnly` (revert only the nullspace) are *worse than W₀* at T* (+6.1 and +4.0 mnat vs W₀). R1's in-span and nullspace displacements are **co-adapted and non-separable**; neither alone carries the revival gain. Together with §2.2's isotropic null, this retires the "`46%` of plasticity lives in the nullspace" framing completely.

### 9.3 Final Law-7 mechanism verdict
The zero-step `k=64` restoration is the sum of two mechanistically different edits:

1. **Diagonal principal-spectrum deflation** (setting the top-64 singular gains $u_j^\top W v_j$ back to $\sigma_j$, ≈ undoing the +3.3% norm growth in principal modes):
   - gives a *T*-invariant, entropy-binning-invariant* gain on VAL (−6.9), TEST (−5.6) **and the TRAIN subset (−5.6)**, so it is not a held-out regularisation artifact;
   - leaves T* unchanged (0.915);
   - barely moves the training objective (+1.5 mnat);
   - is principal-specific: random blocks, band 65–128 and band 449–512 give 0 or harm;
   - lives entirely in VO+FFN;
   - **also helps the EMA checkpoint R4** (VAL −2.7, TEST −1.0). The package's "negative control on R4" therefore does **not** show that the effect is specific to un-averaged weights.
2. **Off-diagonal core-shear reversion:**
   - is mostly *sharpening* of an ε=0.1-underconfident model: T* 0.915 → 0.928 and the bulk of the T=1 drop;
   - has only a small T*-invariant value (VAL −1.7, TEST −1.0; under a third of `diag64`'s);
   - raises the training objective (+5.9);
   - is **what hurts R4** (`R4_core64` +3.7 / +6.5 vs `R4_diag64` −2.7 / −1.0), because R4's core rotations are productive.

**Recommended restatement of Law 7** (replacing "the principal core is already optimal; perturbing it injects miscalibration and gauge noise"):
> *"After Muon continual revival without weight decay, the top-64 singular gains of VO/FFN operators inflate ≈ uniformly (+3–5%). Deflating these principal diagonal gains back to their anchor values post hoc gives a small, temperature-invariant held-out and train-subset NLL gain (≈5–7 mnat on live endpoints, ≈1–3 mnat on EMA endpoints). The gain is invisible to the dropout/ε-smoothed training objective, so in-situ core-locking cannot retain it. Reverting off-diagonal core rotations only re-calibrates (sharpens) the logits and is harmful when those rotations are consolidated (EMA)."*

**Leading hypothesis for why the training objective cannot see it:** a train/eval objective mismatch, i.e. dropout = 0.1 noise compensation inflating principal gains plus the ε-smoothing equilibrium. This links Law 7 to the Review-02 / `PR-24` dropout finding. **Cheap follow-up:** score `R1` vs `R1_diag64` on the TRAIN subset in `model.train()` (dropout on) with ε-CE. If diag64 is worse in train mode but better in eval mode, the mismatch is confirmed. Also re-score `PR-24` (`dropout = 0`): the hypothesis predicts that there the diag-deflation gain shrinks toward 0.

**Tier:** Tier 3. Upgrade to a Tier-2 candidate only via a **pre-registered replication**: diag-only top-64 deflation toward each run's own pre-revival anchor (or toward the run's own k-th-step SVD) on ≥3 independent checkpoints (e.g. R3, `neocortex_350k` vs its 224k anchor, `gold_v3` vs its 200k checkpoint), predicting a T*-invariant VAL **and** TEST gain ≥2 mnat on each. Falsifier: fewer than 2 of 3 succeed.

### 9.4 Minor reproducibility note
Script 03's code path reproduces the package's T=1 numbers to ≤1e-4 (W₀ 1.37538, R1 1.36586/1.34682, R2 1.36565/1.34687 vs 1.36575/1.34698). It does **not** reproduce the quoted temperatures:
- quoted T* values are `0.90` (W₀, R1) and `0.94` (core64); this run gives `0.916 / 0.915 / 0.928`;
- quoted NLL(T*) values are W₀ `1.34725` and R1 `1.33750`; this run gives `1.34626` and `1.33654`;
- quoted `core64` T=1 is `1.35237`; this run gives `1.35101`, probably because I used an FP64 base SVD where the package used FP32.

The Δs are consistent (core64 T* gain −4.9 quoted vs −4.7 here). The monograph's T* table (§5.4 L373–377) should be regenerated from script 03 so the published T* values match the reproduction path.
