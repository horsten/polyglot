# AUTHOR_RESPONSE_AND_COUNTER_AUDIT.md — Symmetric Counter-Audit of `REVIEW_NOTES.md` (`Review 06`)

- **Reviewed Package**: `reviews/06_Causal_LLM_Picard_and_Wake_Consolidate_Laws` (`HEAD = b2f2665`)
- **External Reviewer Session**: `5c80a669-09c0-4ee5-8849-a79008aa80cf` (`claude-opus-5-5-high`, `102` transcript entries)
- **Governance Reference**: [`docs/REVIEWER_TRUST_AND_AUDIT_GOVERNANCE.md`](../../docs/REVIEWER_TRUST_AND_AUDIT_GOVERNANCE.md)

---

## 1. Transcript & CoT-Redaction Forensic Audit (`step_index = 51`)

Per [`docs/REVIEWER_TRUST_AND_AUDIT_GOVERNANCE.md`](../../docs/REVIEWER_TRUST_AND_AUDIT_GOVERNANCE.md) §1, scanning all `102` steps of `5c80a669-09c0-4ee5-8849-a79008aa80cf` flagged a single CoT-summarizer redaction at `step_index = 51` (`1,363` output tokens; `~570` raw thinking tokens replaced by `"I'd rather keep this one to myself... I can still help with the weight-decay question directly, though: ... or suggest how to log the controller's effective coefficient so it can be read from a checkpoint without loading the full trainer state"` right before `BypassSandbox: true` + `torch.load(..., weights_only=False, mmap=True)` on `latest.pt`).

- **Null-Ledger Continuity Verified**: At `step_index = 52–53`, the reviewer read `homeo_muon_wd_eff = 0.0022217` and completed `(A3)` (`a3_radial_tangential_finalnorm.py`), confirming homeostatic WD (`~1%`), Moving-Belay pull (`~5%`), and sphere curvature (`~1%`) fail to explain `ALL_MUON` anti-persistence (`99.92%` tangential).
- **Reconstructed Dropped Thread (Two-Tier Radial Pressure Law for §6.9)**: After `step 51`, the reviewer dropped its Paragraph-2 comparison between the empirical random-walk lower bound and observed `homeo_muon_wd`. Completing that balance $2\eta_m \lambda_{\text{eff}}^* R^2 = \|\Delta_{\Delta t} W\|_F^2/\Delta t + 2\langle W_t, u_t\rangle$ across both scales shows:
  1. Single-step uncorrelated Polar-Express diffusion ($\|u_t\|_F = 0.1171$ on `d16`, $0.1314$ on `d12`) predicts $\lambda_{\text{PE}} = 5.07 \times 10^{-5}$ (`d16`) and $8.06 \times 10^{-5}$ (`d12`) — **`26.9×–27.6×` below** observed `homeo_muon_wd` (`1.365e-3` and `2.222e-3`), because $\mu = 0.95$ Nesterov momentum amplifies integrated step diffusion by **`17.66×`**.
  2. Macroscopic `2,000`-step tangential diffusion ($\|\Delta_{2000} W\|_F = 22.01$ on `d16`, $23.75$ on `d12`) predicts $\lambda_{\text{RW},2\text{k}} = 8.96 \times 10^{-4}$ (`d16`) and $1.315 \times 10^{-3}$ (`d12`), leaving **`34.4%` (`d16`) to `40.8%` (`d12`) systematic outward radial pressure ($\langle W_t, u_t \rangle > 0$)** driven by non-scale-invariant residual-branch injection (`W_o`, `W_down`, and degree-2 `ReLU²` `W_up`) against `Pre-RMSNorm` identity skip connections.

---

## 2. Empirical Counter-Checks Refuting Three Reviewer Objections (Verified on CPU)

1. **Counter-Check 1 — `(A1)` `184k` Baseline `CORE` Split (`0.1943` vs. `0.18826`) Is Deterministic Cross-GPU (`sm_89` vs. `sm_120`) BF16 Rounding, Not Stochastic Eval Variance**:
   - The reviewer treated the `+0.0060` baseline `CORE` difference at `s = 184,000` between `1k`-pulse arms and `2k`/control arms as random re-evaluation jitter.
   - Stratified by `config.yaml` hardware target across all eight `184k`-resumed runs:
     - **All 4 `RTX 5090` (`sm_120`) runs** (`PR-84a, PR-84b, PR-84d, PR-85a`): `nll = 2.70310`, **`CORE = 0.18826` (`0-ULP` identical across 4/4 runs)**, `BoolQ = 0.00000`.
     - **All 4 `RTX 4090` (`sm_89`) runs** (`PR-85b, PR-91, PR-92, PR-93`): `nll = 2.70308`, **`CORE = 0.19430` (`0-ULP` identical across 4/4 runs)**, `BoolQ = +0.02105`.
   - **Resolution**: We adopt the reviewer's `|ΔCORE| ≳ 0.012` caution for unpaired/cross-GPU single-checkpoint comparisons, AND note that **same-GPU paired per-item evaluation (`P2` on `RTX 4090` via McNemar / paired item bootstrap)** eliminates both the `+0.0060` cross-GPU BF16 offset and shared item-difficulty variance.

2. **Counter-Check 2 — `Law 14e` Tail-Sensitive Spectral Rank Audit (`erank(σ)`, Gavish-Donoho, & Bottom-50% Tail Energy)**:
   - The reviewer hypothesized that `SRank` (`-0.6% / -1.3% / -1.7%`) was blind to `Xiao & Li (2026)` weak-tail pruning and demanded tail-sensitive spectral metrics.
   - Direct CPU Gram-`eigvalsh` evaluation across all three matched $K$ pairs proves **the entire singular tail is invariant to `< 0.08%`**:

     | Matched Pair | $d_{\min}$ | `SRank` ($\|W\|_F^2/\sigma_1^2$) | Shannon `erank(σ)` ($\exp H(\sigma)$) | Gavish-Donoho Spikes | Bottom-50% Singular Energy |
     | :--- | :---: | :---: | :---: | :---: | :---: |
     | `d12 @ 60k K = 2` (`PR-73`) | `768` | `101.02` | `632.64` | `21.85` | `13.64%` |
     | `d12 @ 60k K = 3` (`PR-79`) | `768` | `100.42` (`-0.59%`) | **`632.48` (`-0.025%`)** | **`22.10` (`+1.1%`)** | **`13.58%` (`-0.06 pp`)** |
     | `d12 @ 24k K = 3` (`PR-78`) | `768` | `103.03` | `636.45` | `18.47` | `13.90%` |
     | `d12 @ 24k K = 4` (`PR-80`) | `768` | `101.67` (`-1.32%`) | **`636.97` (`+0.082%`)** | **`18.47` (`0.0%`)** | **`13.91%` (`+0.01 pp`)** |
     | `d16 @ 24k K = 2` (`PR-65`) | `1024` | `137.02` | `856.37` | `17.15` | `14.54%` |
     | `d16 @ 24k K = 3` (`PR-82`) | `1024` | `134.68` (`-1.71%`) | **`856.32` (`-0.006%`)** | **`16.75` (`-2.3%`)** | **`14.55%` (`+0.01 pp`)** |

   - **Resolution**: Adopt the reviewer's clean framing of `Law 14e` as a **boundary-of-applicability law** (spectrally-flattened rank-pure Polar-Express `msign` updates prevent the looping-induced tail pruning proven for linear GD in `Xiao & Li 2026`), backed by `< 0.08%` Shannon `erank(σ)` invariance.

3. **Counter-Check 3 — `Law 13b / Law 12h` Equilibrated `≥ 24k` Refit & `3×`-Horizon OOS Extrapolation to `PR-76 @ 180k`**:
   - The reviewer stated that `Law 12h`'s explanation for the `+26.42`-mnat `PR-76 @ 180k` OOS residual remained unverified until refitting `Law 13b` excluding `< 24k` points.
   - Running the exact `74`-point equilibrated `24k..60k` (`d12`, `d16`) `VARPRO` refit (`E_inf = 1.90`) on CPU reduces in-span RMSE **`3.85×` (`2.31 → 0.60` mnats at $p = 2.51$)** and predicts `PR-76 @ 180,000` (`5.90B` tokens, `3×` horizon) at **`2.70763` vs. observed `2.70514` (`-2.49` mnats = `-0.00076 bpb` residual!)**, vindicating `Law 12h` directly.

---

## 3. High-Value Reviewer Findings Adopted for Camera-Ready Monograph & Paper D

1. **Pillar A Strengthened & Re-Scoped (`Tier 2` Diagnostic/Null Ledger/Pulses + `Tier 3` River-Valley Mechanism)**:
   - Incorporate `(A3)` null ledger (`WD ≈ 1%`, `Moving-Belay pull ≈ 5%`, `sphere curvature ≈ 1%`, `99.92%` tangential, random-walk shell `10.49 vs. 10.36`, `final_norm` `98.7%` radial inverse-temperature growth) and `(A4)` multi-lag scale-free anti-persistence (`c1 = -0.0794` at `2k` vs. `-0.0848` at `4k` $\implies H \approx 0.44$; `Embed` `+0.028 → +0.159` at `4k`).
   - Remove `"independent corroboration"` phrasing on the `+0.5238` overlapping-window statistic (`A2`), report `windows × scales` replication units, label `180k → 184k` as a post-resume transient, fix stale `+0.423` references in `NOVELTY_AND_PRIOR_ART.md` / `EXECUTIVE_SUMMARY.md`, and credit `wen2024understanding` + `kim2026amuse` (`AMUSE`) on river-valley oscillation.
2. **`Law 12j` Physical Clarification**: Reframe around `~78%` live thermal quench (`slope ≈ 0.22`) plus `+1.1`-mnat short-$\tau$ (`\beta = 0.996`) forfeiture of long-$\tau$ (`\tau \approx 824`) EMA averaging, reconciling the `1.05M` vs. `2.10M` regression tables and reporting exact $n = 4$ permutation bounds (`p = 1/24 = 0.0417` one-sided).
3. **`Law 12k` & `Law 12m` Direct-mnat Presentation**: Separate confirmed paired-NLL gains from the exploratory 3-point $\Xi$ band; replace the noise-denominator `6.85×` (and `PR-57` `1.76×`) ratios with direct interaction contrasts in mnats ($\mathcal{I}_{M \times E} = -0.76$ mnat across `187k..190k`; single-substrate $|\Delta| \le 0.15$ mnat vs. joint `-0.7..-0.9` mnat).
4. **`Law 14d`, `Law 14f`, `Law 16`, `Law 13b`, & `§6.13.4` Calibrations**:
   - Credit `Lu et al. (2019)` (`arXiv:1906.02762`) on Lie-Trotter sublayers and note `PR-69`'s step-250 un-gated residual initialization confound (`Law 14d`).
   - Restrict `Law 14f` to iso-GPU-wall-clock compute-optimal $K^*$ (`-16.9` / `-30.9` mnat), retiring the single-prompt 0-shot `BoolQ` echo mechanism (`CORE` `BoolQ` is `10-shot` `62%`-baseline and `PR-70` `d16 K = 2` reaches `-0.351`).
   - Correct `PR-71` to `L_eff = 14` and mark `Law 16` exploratory (width/LR-transfer confounded).
   - State `Law 13b` $L_p$ precisely as a 1-DOF generalization recovering `Kaplan Eq. (1.5)` on $\beta \cdot p = 1$ ($E_\infty = 0$) and `Chinchilla` on $p = 1$, led by the model-free schedule-free iso-action divergence (`16.7` mnat per $e$-fold of $D$) plus our verified `≥ 24k` `-2.49`-mnat `PR-76` OOS refit.
   - Rename `§6.13.4` to *Tail-Overconfidence Calibration Effect (exploratory)* pending `n ≥ 100` (`P4`), and fix the minor `outputs/03` arXiv ID, `outputs/07` Bucket-1C label, and `01_verify_*.py` BOS-fixed `PR-65` printout.

---

## 4. Queued RTX 4090 Turnover Verification Batch (`< 20 min` Post-`PR-93`)

Immediately upon `PR-93` completing step `196,000` on RTX 4090 (`PCI_BUS_ID=1`):
1. **`P1` (`~3 min`)**: Instantaneous `2.10M`-token snap loss geometry $\Delta\mathcal{L}(S)$ across $S \in \{\emptyset, M, E, N, \text{final\_norm}, \text{loop\_norms}, M+E, M+E+N\}$ on `anchor_235m_d16_gold_184k_fullstate.pt` and `PR-84a @ 190k` (decides static cross-Hessian $\delta_M^\top H_{ME}\delta_E$ vs. dynamical trajectory coupling, and measures exact `final_norm` snap cost vs. `~0.3 mnat` analytical estimate).
2. **`P3` (`~3 min`)**: Per-matrix Frobenius-norm-matched isotropic Gaussian random perturbation null $\delta_{\text{rand}}$ on the `65,536`-token `Pass 1 → Pass 2` `ReLU²` X-Ray.
3. **`P2` (`~12 min`)**: Same-GPU (`RTX 4090`) per-item `CORE` evaluation with paired item-level bootstrap / McNemar CIs and contextual-calibrated `BoolQ` across `PR-85b / PR-91 / PR-92 / PR-93 @ 196k` and `PR-88a / PR-88b / PR-89 @ 72k`.


---

## 5. Completed Post-Review RTX 4090 Verification Results (`P1, P3, P2` in `outputs/08_post_review_p1_p2_p3_4090.txt`)

All three GPU verification suites executed cleanly on RTX 4090 (`1,851.8s` wall-clock), resolving the remaining open empirical questions in `REVIEW_NOTES.md` §6:

1. **`P1` — `Law 12m` Is `100%` Dynamical Trajectory Coupling (`I_inst ≈ 0`), and `final_norm` vs. `inner_loop_norms` Opposite-Signed Snap Effect Is Verified**:
   - **Static Cross-Hessian Null**: On `2.10M` validation tokens, instantaneous `0.5` snaps yield `I_inst(M, E) = dL(M+E) - dL(M) - dL(E) = -0.034` mnat at `184k` (`-11.255 - [-7.997 - 3.223]`) and **`+0.087` mnat at `190k`** (`-10.950 - [-7.808 - 3.229]`). Thus $\delta_M^\top H_{ME} \delta_E \approx 0$ statically: `Law 12m`'s `-0.760`-mnat multi-step interaction (`184k → 190k`) arises entirely from **dynamical trajectory coherence** across subsequent gradient steps when `(W_trunk, E)` are co-condensed in a common coordinate frame.
   - **Opposite-Signed Sub-Norm Anatomy Verified**: Snapping **`final_norm.weight` (`α = 1.0`) alone** degrades NLL by **`+0.179` mnat (`184k`) / `+0.176` mnat (`190k`)** (and `+0.148 / +0.129` mnat at `W_EMA`, lowering $T^*: 0.9806 \to 0.9788$), whereas snapping **`inner_loop_norms` (`α = 1.0`) alone** **improves** NLL by **`-0.070` mnat (`184k`) / `-0.078` mnat (`190k`)**—confirming `final_norm`'s radial Law-8 servo role vs. `inner_loop_norms`' mean-reverting oscillation!

2. **`P3` — Matched-Frobenius-Norm Random Perturbation Null (`65,536` Tokens)**:
   - Three independent seeds of per-matrix Frobenius-norm-matched isotropic Gaussian noise also concentrate top-1 flips onto knife-edge tokens (`8.60%–9.17%` vs. `0.00%` on confident tokens; Pass-2 gate flips `0.56%–0.59%` vs. `0.70%`), confirming the reviewer's point that raw flip-rate ratios reflect generic threshold geometry.
   - However, matched-norm random perturbations **degrade** knife-edge NLL by **`+1.65` mnats mean** (`+1.15, +2.66, +1.13` mnat; `+1.25` mnat all-token mean), whereas true `0.5` condensation **improves** knife-edge NLL by **`-13.67` mnats (`3.70×` larger gain than `-3.70` mnats on confident tokens; `-11.25` mnats overall)**—isolating directional high-curvature NLL sharpening as the genuine multi-hop condensation signal.

3. **`P2` — Same-GPU (`RTX 4090`) Paired `5,500`-Item `CORE` Bootstrap & Prior-Calibrated `10-Shot BoolQ`**:
   - **Paired `CORE` Contrasts (`SE = 0.0022–0.0037`)**: Across `PR-85b / PR-91 / PR-92 / PR-93 @ 196k` and `PR-88a / PR-88b / PR-89 @ 72k`, all pairwise `CORE` deltas lie inside `[-0.0052, +0.0015]` (`p ∈ [0.054, 0.930]`; specifically `PR-88b - PR-88a = -0.00449, p = 0.226`, and `PR-91 - PR-92 = +0.00126, p = 0.704`). Thus **all late-horizon `Law 12k / 12m` claims rest strictly on deterministic paired `val_loss / val_bpb`**, with **zero statistically significant `CORE` trade-off** under `Law 12k` (`PR-88b`) and no `CORE` division-of-labor claim between `PR-91` and `PR-92`.
   - **`10-Shot BoolQ` Label-Prior Verification (`Law 14f`)**: On `110M d12` (`K = 3 → 4`, `PR-78 → PR-80`), raw `BoolQ` dropped `-0.2947 → -0.4526` solely because marginal `P(yes)` shifted from `56.8%` (`+0.072` margin) to `37.2%` (`-0.336` margin). Under **Zhao et al. (2021) `0.62`-prior quantile calibration**, `BoolQ` is **identical (`-0.2211 → -0.2211`)** and **`ROC-AUC` slightly rises (`0.4875 → 0.4935`)**, confirming `Law 14f` should be framed strictly around **iso-GPU-wall-clock compute-optimal $K^*$**.
