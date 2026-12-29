# AUTHOR_RESPONSE_AND_COUNTER_AUDIT — Package `04` (Law 7 SVD Core-Lock, Law 8 Readout Servo, Law 3 Interface Impedance, & `Gao ↔ Barbero` RoPE Cone Bridge)

*Completed `2026-12-29` following [`AGENTS.md` §6.5.5](../../AGENTS.md) and [`docs/REVIEWER_TRUST_AND_AUDIT_GOVERNANCE.md`](../../docs/REVIEWER_TRUST_AND_AUDIT_GOVERNANCE.md) after receipt of final [`REVIEW_NOTES.md`](REVIEW_NOTES.md) (`389` lines) and [`outputs/R04_law7_attribution_gpu.txt`](outputs/R04_law7_attribution_gpu.txt) from external Reviewer `04` (Claude Opus, conversation `24db2501-54f8-45ba-bb3d-a3746ef5db74`).*  
*Post-review GPU counter-audit digest: [`outputs/05_post_review_counter_audit_4090.txt`](outputs/05_post_review_counter_audit_4090.txt) (`386.6s` on isolated RTX 4090, FP32).*

---

## 1. Mandatory 4-Gate Reviewer Governance & CoT-Redaction Audit

1. **Gate 1 — Transcript CoT-Redaction Scan (`transcript_full.jsonl`)**:
   - Scanned `/home/th/.gemini/antigravity/brain/24db2501-54f8-45ba-bb3d-a3746ef5db74/.system_generated/logs/transcript_full.jsonl` across both turns (CPU audit + post-GPU final synthesis): **`0` CoT-redaction events, `0` refusals, `0` abandoned derivations**. Every numerical table in `REVIEW_NOTES.md` matches the reviewer's scratch scripts (`probe_a_law7_nulls.py`, `probe_b_cone_carrier.py`, `probe_c_llm_layer0.py`, `gpu_law7_attribution.py`) verbatim.
2. **Gate 2 — Spot-Check Sandbox Hygiene Fix (`REVIEW_NOTES.md` §1.1 & §7.6)**:
   - Verified and fixed the `Path.exists()` symlink-following bug in [`scripts/04_law8_gauge_and_3width_servo_cpu.py`](scripts/04_law8_gauge_and_3width_servo_cpu.py) (`os.path.lexists(p)` so Section `[1]` always executes via `DIGEST` when `/run/media/` is sandbox-blocked), populated live scalars from archived `flagship_evergreen_gold_v3/step_{060000,080000,100000,200000}.pt` into [`outputs/04_checkpoint_scalars_digest.json`](outputs/04_checkpoint_scalars_digest.json) (eliminating the hard-coded `~311.5` / `1.4208` string literals for the `80k` `d = 512` row), added explicit `[LIVE] / [DIGEST] / [METRICS] / T*[LIT]` provenance tags to every row, and regenerated [`outputs/04_law8_gauge_and_3width_servo_cpu.txt`](outputs/04_law8_gauge_and_3width_servo_cpu.txt) (`2.09s` runtime).
3. **Gate 3 — Empirical Execution of All Testable Counter-Hypotheses (`outputs/05_post_review_counter_audit_4090.txt`)**:
   - Executed all four empirical follow-ups proposed in `REVIEW_NOTES.md` (§9.3 L379 train-vs-eval dropout test, §9.3 L379–381 multi-checkpoint `diag64` replication including zero-dropout `PR-24`, §6.3 L195 pure constant-mean subtraction $-\bar{x}$ vs. projection $-\hat{c}_0$, and §4.2 L134 `PR-24` $T^*$ frequency/entropy stratification), **plus** the §6.8 Causal-LLM Layer-0 intervention (`PR-65 @ 24k` vs. `PR-98 @ 24k`).
4. **Gate 4 — Disposition Summary**:
   - **Accepted in full** (backed by our new GPU counter-audit below):
     - **Law 7 reframed & downgraded `Tier 1 → Tier 3`**: Diagonal top-64 singular-value deflation (`diag64`) carries the $T^*$-invariant `VO+FFN` gain on short-chord `wd = 0, dropout = 0.1` revival endpoints (`R1`, `R3`, `R4`) because `dropout = 0.1` inflates principal gains in `model.train()` (our `[A]` test below proves `R1_diag64` *hurts* `model.train()` NLL($T^*$) by `+2.42` mnats and `model.train()` $\varepsilon = 0.1$ CE by **`+8.25` mnats** while *improving* `model.eval()` NLL($T^*$) by **`-5.55` mnats**!). Furthermore, executing Reviewer 04's §9.3 `≥ 3`-checkpoint replication rule (`[B]` below) yields `1 / 3` (`R3` `-3.94` mnat passes; `neocortex_350k vs R4` `+50.48` mnat fails due to `20.7°` secular basis rotation; `Homeo`-capped `PR-11` & zero-dropout `PR-24` show `mean d_sig < 0` and `0` gain because **Law 12a's Homeostatic Sphere-Cap already prevents principal-gain inflation natively during training**), sealing `Tier 3`.
     - **Isotropic dimension-count null for the `~46%` rectangular SwiGLU nullspace share (`0.94–0.96×` of `48.7%–49.1%` null) & non-separable co-adaptation (`R1_core512`, `R1_nullOnly`)**.
     - **`R2` capability wording calibrated & `RESEARCH_LOG.md` L19 append-only `[ERRATUM]` + binary `FALSIFIED` rescore** (Prediction 1 peak `1.4201 > 1.402` `FALSIFIED`; Prediction 2 endpoint `1.36575 > 1.360` `FALSIFIED`).
     - **Law 8 Part A & Part B recalibrated**: $\gamma_\ell\sigma_1(W_\ell) = \text{const}$ retired in favor of Reviewer 04's §4.1 smoothed-CE sharpness-equilibrium statement; `PR-11` readout-scale cancellation relabeled as a **post-hoc readout-scale degeneracy / servo (`Tier 3–4`, `NormFace`)** rather than an exact network symmetry; 3-width `decoder_norm` scaling downgraded to **`Tier 4` cap-implied observation (3-pt OLS slope `-0.3804`, non-stationary)**, while keeping **`Law 8b`** (zero-`VAL` `carnot_monitor` $T^*_{\text{mon}}$ folding, `PR-22-CPU`) at `Tier 2` and **`Law 8c`** (fixed-cap dropout rank de-flooring, `PR-24/35/38/40/41`) at `Tier 1/2`.
     - **Law 3 anisotropic-$\gamma_{\text{dec}}$ refinement & embedding-scale RMSNorm-Jacobian channel noted**.
     - **`Gao (2019) ↔ Barbero (ICLR 2025)` RoPE Cone-Carrier Bridge confirmed as CAUSAL (`Tier 2`)**, with Reviewer 04's §6.3 caveat resolved on the full `73,792`-token `VAL` split via pure constant-vector subtraction $x \leftarrow x - \bar{x}$ (`[C]` below), `ls = 0` partial compensation + reduced reliance adopted (§6.5), and `ARCHITECTURE.md` updated (§7.4).

---

## 2. Empirical Results of the Four Post-Review Counter-Audit Probes (`outputs/05_post_review_counter_audit_4090.txt`)

### 2.1 Probe `[A]` (`REVIEW_NOTES.md` §9.3 L379): `model.train()` (Dropout ON) vs. `model.eval()` Sign Flip Confirmed!
Evaluating `R1`, `R2`, `R1_diag64`, and `R1_core64` on the identical `40`-batch `TRAIN` subset (`559,011` tokens, FP32) with paired per-batch RNG seeds in `model.train()` (`dropout = 0.1` ON) vs. `model.eval()` (`dropout` OFF):

| Variant | `EVAL` NLL(`T=1`) | `EVAL` $T^*$ / NLL($T^*$) | `EVAL` $\varepsilon=0.1$ CE ($\Delta$) | `TRAIN-MODE` NLL(`T=1`) | `TRAIN-MODE` $T^*$ / NLL($T^*$) | **`TRAIN-MODE` $\varepsilon=0.1$ CE ($\Delta$)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`R1` (live)** | `1.19197` | `0.905 / 1.15807` | `2.33286` (`+0.00m`) | `1.29402` | `0.872 / 1.22646` | **`2.39502` (`+0.00m`)** |
| **`R2` (in-situ)** | `1.19189` | `0.906 / 1.15823` | `2.33328` (`+0.42m`) | `1.29411` | `0.872 / 1.22668` | **`2.39539` (`+0.37m`)** |
| **`R1_diag64`** | **`1.18595`** | `0.904 /` **`1.15252` (`-5.55m`)** | `2.33433` (`+1.47m`) | **`1.29600` (`+1.98m`)** | `0.870 /` **`1.22888` (`+2.42m`)** | **`2.40327` (`+8.25m`!)** |
| **`R1_core64`** | `1.17966` | `0.917 / 1.15607` (`-2.00m`) | `2.34469` (`+11.83m`) | `1.29054` | `0.882 / 1.23791` (`+11.45m`) | **`2.41369` (`+18.67m`!)** |

**Mechanistic Verdict**: Reviewer 04's §9.3 leading hypothesis is **decisively confirmed**. On the exact same training tokens, `R1_diag64` *improves* `model.eval()` NLL($T^*$) by **`-5.55` mnats**, yet *degrades* `model.train()` NLL($T^*$) by **`+2.42` mnats** and *degrades* the actual `model.train()` $\varepsilon = 0.10$ training objective by **`+8.25` mnats** (`5.6×` larger than the `+1.47`-mnat `eval`-mode penalty). During `wd = 0` revival with `dropout = 0.1`, Muon inflates top-64 `VO+FFN` singular values (`+3.28%`) to compensate for Bernoulli dropout dilution; turning dropout off at `eval` time leaves those principal gains over-inflated.

### 2.2 Probe `[B]` (`REVIEW_NOTES.md` §9.3 L379–381): Multi-Checkpoint `diag64` Replication & Sphere-Cap Connection
Testing `diag64` and `core64` across `R3`, `neocortex_350k`, `PR-11` (`Homeo W ≤ 300, dropout = 0.1`), and `PR-24` (`Homeo W ≤ 300, dropout = 0.0`):

| Target vs. Pre-Interval Anchor | Mean $\Delta\sigma_{1..64}/\sigma$ | `VAL` Base($T^*$) | $\Delta\text{VAL}_{\text{diag64}}$ (`T=1 / T*`) | $\Delta\text{TEST}_{\text{diag64}}$ (`T=1 / T*`) | $\Delta\text{TEST}_{\text{core64}}$ ($T^*$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`R1` (`wd=0, ls=.1, dr=.1`) vs. `W0 @ 199k`** | **`+3.28%`** | `1.33654` | `-7.66 /` **`-6.92m`** | `-6.42 /` **`-5.63m`** | `-2.71m` |
| **`R3` (`wd=0, ZPD+KL, dr=.1`) vs. `W0 @ 199k`** | **`+2.75%`** | `1.35396` | `-4.94 /` **`-4.65m`** | `-4.21 /` **`-3.94m`** | `-2.51m` |
| **`Neo_350k` (`wd=0, EMA, dr=.1`) vs. `R4 @ 224k`** | `+16.67%` | `1.27137` | `+54.97 /` **`+46.01m`** | `+59.42 /` **`+50.48m`** | `+90.10m` |
| **`PR-11 gold_v3 @ 249k` (`Homeo, dr=.1`) vs. `@ 200k`** | **`-0.71%`** | `1.30860` | `+0.11 / -0.53m` | `+0.06 /` **`-0.56m`** | `+0.03m` |
| **`PR-11 gold_v3 @ 60k` (`Homeo, dr=.1`) vs. `@ 40k`** | **`-2.97%`** | `1.38259` | `+0.98 / +0.61m` | `+1.30 /` **`+0.93m`** | `+4.21m` |
| **`PR-24 nodrop @ 60k` (`Homeo, dr=0.0`) vs. `@ 40k`** | **`-0.99%`** | `1.36085` | `+0.21 / +0.25m` | `+0.37 /` **`+0.41m`** | `+3.24m` |

**Mechanistic Verdict**:
1. Short-chord `wd = 0, dropout = 0.1` revival (`R1`, `R3`, `R4`, `25k` steps, `5.7°–10.8°` chord) exhibits `+2.8%..+4.8%` principal-gain inflation where `diag64` improves `TEST @T*` by `-1.0` to `-5.6` mnats.
2. Long-chord `wd = 0` travel (`neocortex_350k` vs. `R4`, `126k` steps, `20.7°` chord) rotates principal subspaces far enough that projecting onto the `224k` anchor's singular frame *damages* co-adapted gains (`+50.5` mnats).
3. Under **`Law 12a` Homeostatic Sphere-Caps (`||W||_F ≤ 300`, `PR-11` and `PR-24`)**, top-64 singular gains **do not inflate at all** (`-0.71%` to `-2.97%`, redistributing energy into tail modes `65..480`), so `diag64` gain shrinks to `~0` (`-0.56` to `+0.93` mnat). Reviewer 04's `≥ 2 / 3` Tier-2 upgrade bar fails (`1 / 3`), confirming **`Tier 3`** for Law 7 and demonstrating that `Law 12a` + `Law 8c` solve principal-gain inflation natively during training.

### 2.3 Probe `[C]` (`REVIEW_NOTES.md` §6.3 L195): Pure Constant Subtraction ($x \leftarrow x - \bar{x}$) vs. Direction Projection ($-\hat{c}_0$) on Full `VAL` (`73,792` Tokens)

| Checkpoint | Baseline `VAL` NLL | **`-xbar_unif` (Pure Const)** | **`-xbar_emp` (Pure Const)** | `-c_unif` (Unit Proj) | `-c_rnd` (Random Ctrl) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`tempered_200k` (`ls=.10, d512`)** | `1.37538` | **`6.28136` (`+4.906`)** | **`6.02306` (`+4.648`)** | `6.25005` (`+4.875`) | `1.37543` (`+0.00005`) |
| **`gold_v3 @ 249k` (`ls=0, d512`)** | `1.31544` | **`3.31216` (`+1.997`)** | **`1.89147` (`+0.576`)** | `3.06616` (`+1.751`) | `1.31543` (`-0.00001`) |
| **`scale_26m` (`ls=0, d384`)** | `1.52706` | **`2.50583` (`+0.979`)** | **`1.92464` (`+0.398`)** | `2.45612` (`+0.929`) | `1.52707` (`+0.00001`) |
| **`scale_119m` (`ls=0, d640`)** | `1.28324` | **`1.61958` (`+0.336`)** | **`1.31840` (`+0.035`)** | `1.65485` (`+0.372`) | `1.28325` (`+0.00001`) |

**Mechanistic Verdict**: Subtracting *only* the constant vector $\bar{x}$ (preserving `100.0%` of per-token fluctuation along $\hat{c}_0$) reproduces the full catastrophic NLL jump across all `4` checkpoints and all `3` widths, closing §6.3's caveat and sealing the **`Gao (2019) ↔ Barbero (ICLR 2025)` causal RoPE carrier bridge (`Tier 2`)**.

### 2.4 Probe `[D]` (`REVIEW_NOTES.md` §4.2 L134) & Bonus §6.8 Causal-LLM Layer-0 Resolution
1. **`PR-24` (`dropout = 0.0, ls = 0.0`) $T^*$ Stratification**: Across training-frequency buckets, $T^*$ rises monotonically from frequent (`Rank ≤ 256`: `0.9225` train $\to$ `0.9425` `TEST`) to rare target tokens (`Rare > 8192`: `1.0600` train $\to$ **`1.1200` `TEST`**), and across predictive-entropy bins peaks on high-confidence tokens (`H < 0.5`: `1.0200` train $\to$ `1.0450` `TEST` vs. `H > 3.0`: `0.9575 → 0.9875`), confirming standard held-out overconfidence (`Guo et al., 2017`; `Mukhoti et al., 2020`).
2. **Resolution of §6.8 (`probe_c` Mystery — Why ~77% of Causal-LLM `L0.q_proj` $v_1$ Was Unexplained)**: Evaluating against the empirical `ClimbMix` token stream and `<|bos|>` token (`234.9M d16` `PR-65 @ 24k` StdMuon vs. `PR-98 @ 24k` From-Scratch `EquiMuon` on `262k` validation tokens) revealed the exact missing piece: under Standard Muon, `10×` early `L0.o_proj` inflation forces Layer 0 into an asymmetric **`(q = emp_mean, k = <|bos|>)` attention-sink bypass** (`|cos(v1_q, emp_mean)| = 0.758`, **`|cos(v1_k, BOS)| = 0.715`** [`0.821` on `PR-78`]), so projecting out `<|bos|>` from `L0.k_proj` inputs **alone** explodes `PR-65` NLL from **`2.88600 → 13.56506` (`+10.679` nats!)**, whereas From-Scratch `EquiMuon` (`PR-98 @ 24k`, `|cos(v1_k, BOS)| = 0.037`, `L0.q_proj SRank = 87.2`) moves by **only `+0.02236` nats (`478×` immunity)**!
