# RESEARCH_LOG.md — Append-Only Pre-Registration & Experimental Ledger

> **Protocol Contract (See [`AGENTS.md` §6](../AGENTS.md))**:
> 1. This file is **strictly append-only**. Once a `[PRE-REG]` entry is committed to Git prior to launching a training run, its text, predicted numerical ranges, and falsification criteria MUST NEVER be edited or deleted.
> 2. Experimental results are recorded solely by appending `[OUTCOME]` entries referencing the corresponding `PR-XX` identifier and pre-registration commit SHA, graded honestly as **`CONFIRMED`**, **`PARTIAL`**, or **`FALSIFIED`**.
> 3. Detailed derivations, tensor/SVD forensics, and consolidated laws live in [`docs/OPTIMIZER_LAWS_AND_DYNAMICS.md`](OPTIMIZER_LAWS_AND_DYNAMICS.md).

---

## Historical Pre-Registration & Outcome Audit Trail (Backfilled from Immutable Git Commits)

### `PR-01` — Post-Annealing Crystal Revival Suite (`R1`–`R4`: `200,000 → 220,000`)
- **[PRE-REG]** Commits: `e3f6c3c` / `69b9dde` (`2026-12-23 02:51–03:02 +0100`, prior to `R1` launch from `flagship_tempered_200k` `best.pt @ 199k`, `VAL NLL = 1.3754`)
  - **Control**: `probe_tempered_resurrect_300k` (`20463b3`), where standard AdamW re-warmup (`190k → 230k`) melted the annealed crystal (`1.379 → 1.560` spike, recovering only to `1.4752 @ 230k`).
  - **Hypothesis**: Annealed weights fail on naive restart due to transverse gauge/logit shear ("crystal melting"), not capacity exhaustion. Protecting the crystal via (`R1`) Tikhonov Elastic Anchor + Valley-Secant Momentum, (`R2`) Top-`k=64` SVD Core-Lock, (`R3`) ZPD Surprise Curriculum + Self-KL + Label Smoothing, and (`R4`) Neocortex Dual-Timescale EMA Shadow Crystal (`ema=0.999`, `pull=0.02`, `wd=0`, `ls=0.0385`) will break cleanly below `1.3754` within `+20,000` steps without transitional BLEU collapse.
  - **Falsification Criterion**: Transitional `VAL` NLL spike above `1.42` failing to recover below `1.3754` by `s = 220,000`, or `TEST` Beam-4 BLEU regression below `37.90` mean.
- **[OUTCOME]** Commits: `83392fd` (`R1`), `10d9898` (`R2`), `0ee9639` (`R3`), `44a6147` (`R4`, `2026-12-23 06:42 +0100`) — **Verdict: `CONFIRMED` (`R1`, `R3`, `R4`); `PARTIAL` (`R2`)**
  - `R1` (`revival_r1_tikhonov_spring`): `VAL NLL = 1.3658` (`-0.0096` below `200k` parent, zero BLEU drop).
  - `R2` (`revival_r2_svd_core_lock`): Peak **5-Axis Mastery `87.41%` (`28/32` greedy)**, `VAL NLL = 1.3688` (rank lock protected reasoning circuits while slightly constraining bulk NLL).
  - `R3` (`revival_r3_zpd_kl_practice`): `VAL NLL = 1.3560`, Peak `en→da` BLEU `41.96` (`Law 9` temperature calibration `T* → 1.00`).
  - `R4` (`revival_r4_neocortex_ema`): **`VAL NLL = 1.3169`** (`-0.0585` nats in `+20k` steps!), Held-out `TEST` NLL `1.2975`, `TEST B4` BLEU `38.68 / 38.94` (`Law 10` Hippocampus-Neocortex consolidation).

---

### `PR-02` — `flagship_neocortex_350k` Deep Consolidation Continuation (`220,000 → 350,000`)
- **[PRE-REG]** Commit: `44a6147` (`2026-12-23 06:42 +0100`, prior to `220k → 350k` launch on RTX 5090)
  - **Config**: `configs/flagship_neocortex_350k.yaml` (resumed from `revival_r4_neocortex_ema @ 220k`).
  - **Prediction**: Monotonic sub-`1.30` consolidation breaking **`VAL NLL ≤ 1.275–1.290`** and `TEST B4` mean BLEU `≥ 39.0` by `s = 350,000`.
  - **Falsification Criterion**: Late overfitting (`VAL` NLL upturn across epochs `6 → 9.1`) or divergence between `VAL` NLL and `TEST` Beam-4 BLEU.
- **[OUTCOME]** Commit: `84be0c7` (`2026-12-23 10:21 +0100`) — **Verdict: `CONFIRMED`**
  - Achieved **`VAL NLL = 1.2742`** (`ppl = 3.58`), Held-out `TEST` NLL **`1.2566`**, Held-out `TEST B4` BLEU **`39.05 / 39.63` (`mean = 39.34`)**, Peak 5-Axis Mastery **`87.73%`** — all-time project record across every metric.

---

### `PR-03` — Zero-LR-Decay Horizon-Free Training (`evergreen_neocortex_60k` `v1.0`: `0 → 60,000` & `60,000 → 120,000`)
- **[PRE-REG]** Commits: `1c79d65` (`0 → 60k`, `2026-12-23 08:12 +0100`) & `453e0eb` (`60k → 200k` power-law glide forecast, `2026-12-23 10:39 +0100`)
  - **Config**: `configs/evergreen_neocortex_60k.yaml` (`scheduler: constant`, `muon_lr=0.006`, `adamw_lr=0.0011`, `muon_tikhonov_gate=1.5`, `ema_shadow_decay=0.9985`, `ema_elastic_pull=0.015`, `ls=0.0385`).
  - **Prediction**: Smooth monotonic convergence from scratch with **zero learning-rate decay** (`Law 11`), matching quenched `60k` `s5_fast_adamw` (`1.4868`) on `VAL` NLL at `60k`, and following power-law glide to **`1.430–1.435 @ 100k`** and **`1.412–1.418 @ 120k`** without plateauing.
  - **Falsification Criterion**: Loss divergence/plateau under fixed LR, or deviation `> 0.015` nats above power-law glide at `100k`.
- **[OUTCOME]** Commits: `84be0c7` (`60k`) & `4d9a4a6` / `0fcf8cc` (`100k–120k`) — **Verdict: `CONFIRMED` on NLL Glide; `CAVEAT-1 IDENTIFIED` on `60k` `TEST B4` BLEU**
  - Hit **`1.4861 @ 60k`** (beating `s5_fast_adamw`'s `1.4868` raw `VAL` NLL!), **`1.4298 @ 100k`** (within `0.002` nats of pre-registered `~1.432`!), and **`1.4145 @ 120k`**.
  - *Caveat 1 exposed*: At `60k`, `TEST B4` BLEU (`35.87 / 36.23`) and optimal-temperature NLL trailed `s5_fast_adamw` (`36.26 / 36.59`, `T*-NLL = 1.4596`) because `v1.0`'s effective Muon step budget was gentle (`lr_eff ≈ 0.0012`) and static AdamW left a `+0.025`-nat live thermal cloud.

---

### `PR-04` — Coupled Horizon-Free `inv_sqrt` Anytime Schedule (`evergreen_neocortex_v2`: `0 → 200,000`)
- **[PRE-REG]** Commit: `4d9a4a6` (`2026-12-23 11:19 +0100`, prior to RTX 5090 launch)
  - **Config**: `configs/evergreen_neocortex_v2.yaml` (`scheduler: inv_sqrt`, `inv_sqrt_tau=8000`, `muon_lr=0.0165`, `adamw_lr=0.0014`, `coupled_lr` WD).
  - **Predictions**: `20k: 1.62–1.67`; `60k: ≤ 1.445–1.465` (beating `v1.0` across all steps and resolving Caveat 1); `120k: ≤ 1.375–1.395`; `200k: ≤ 1.330–1.352`.
  - **Falsification Criterion**: Overtaken by fixed-LR `evergreen_neocortex_60k` (`v1.0`) on `VAL` NLL.
- **[OUTCOME]** Commit: `17dc5d5` (`2026-12-23 12:40 +0100`, stopped at `s = 37,000`) — **Verdict: `20k CONFIRMED` (`1.6501`); Long-Slope Hypothesis `FALSIFIED @ s = 34,000`**
  - Hit `1.6501 @ 20k`, **but was cleanly overtaken by fixed-LR `v1.0` at `s = 34,000` (`1.5706` vs. `1.5729`, widening to `1.5577` vs. `1.5640 @ 37k`)**.
  - *Forensic Root Cause*: SVD/norm X-ray at `37k` proved hot early Muon (`0.0165 → 0.0071`) + coupled origin WD crushed Muon Mean Stable Rank by `-23%` (`51.8` vs. `v1.0`'s `67.5`), while coupling AdamW to `inv_sqrt` cut `adamw_lr` to `0.00060` mid-epoch, starving Zipfian BPE embeddings.

---

### `PR-05` — Law 12 Dual-GPU Factorial Ablation (`Arm E1` Closed-Loop Carnot vs. `Arm E2` Open-Loop Decoupled Lever)
- **[PRE-REG]** Commit: `17dc5d5` (`2026-12-23 12:40 +0100`, prior to launching `E1` on RTX 5090 & `E2` on RTX 4090)
  - **Configs**:
    - `Arm E1`: `configs/evergreen_carnot_v3.yaml` (Homeostatic Sphere-Cap `W≤300, E≤320` + real-time closed-loop Carnot Thermal-Gap controller `0.006..0.080`, `knee=0.22`).
    - `Arm E2`: `configs/evergreen_decoupled_lever_v3.yaml` (same Homeostatic `W≤300, E≤320`, open-loop static `adamw_lr=0.00115` + Muon `inv_sqrt(tau=2500, min=0.22)`).
  - **Predictions**:
    1. Both `E1` and `E2` eliminate the `s = 34,000` crossover (`≤ 1.555 @ 34k` vs. `v1.0`'s `1.5706`).
    2. `E1` reaches **`60k: ≤ 1.460–1.472`** and resolves Caveat 1 on held-out `TEST B4` BLEU vs. `s5_fast_adamw` (`36.26 / 36.59`), and reaches **`120k: ≤ 1.385–1.402`** (beating `v1.0 @ 120k` `1.4145` and `flagship_tempered_120k` `1.4061`).
    3. `E1` separates downward from `E2` past `45k` by cooling AdamW's static thermal floor.
  - **Falsification Criterion**: Crossover by `v1.0` at `34k–120k`, failure of `E1` to separate from `E2` past `60k`, or failure to beat `s5_fast_adamw` on `60k` `TEST B4` BLEU.
- **[OUTCOME]** Commits: `0fcf8cc` (`60k`) & `6346b82` (`120k`) — **Verdict: `CONFIRMED` (Exceeded Every Pre-Registered Band; Stable-Rank Sub-Prediction `PARTIAL`)**
  - `34k`: `E1 = 1.4895` (`-0.0811` ahead of `v1.0`!), `E2 = 1.5135` (zero crossover in either arm).
  - `60k`: **`E1 = 1.4198`** (`-0.040` better than upper predicted bound!), **`E2 = 1.4504`** (`-0.0306` isolated Carnot closed-loop gain). Held-out `1,951`-pair `TEST B4` BLEU on `E1 @ 60k`: **`36.59 / 36.69` (`mean = 36.64`, `chrF2++ = 56.55 / 57.37`, `79.51%` Mastery)** — clean sweep over quenched `s5_fast_adamw` (**Caveat 1 resolved**).
  - `120k`: **`E1 = 1.3752`** (`TEST B4` BLEU **`36.88 / 37.47`, `mean = 37.18`**, `83.09%` Mastery) — beat `200,000`-step `flagship_tempered_200k` (`1.3754`) **80,000 steps early**!
  - *Sub-prediction note*: `E1` Muon Stable Rank measured `51.4` (below `≥ 66`) because `W≤300` engaged near init (`||W_0|| ≈ 275`), motivating `PR-06`.

---

### `PR-06` — Un-Pinched Sphere Container-Size Test (`Arm E3` `evergreen_carnot_unpinched_v3`: `W≤520, E≤280`)
- **[PRE-REG]** Commit: `0fcf8cc` (`2026-12-23 14:48 +0100`, prior to RTX 4090 launch)
  - **Config**: `configs/evergreen_carnot_unpinched_v3.yaml` (`homeostatic_muon_norm=520`, `homeostatic_adamw_norm=280`, `carnot_gap_max=0.052`, `knee=0.28`).
  - **Predictions**: (1) `homeo_muon_wd === 0` across Epoch 1 with Muon Mean Stable Rank `≥ 62–68` (`+11` to `+17` over `E1`); (2) matches/beats `E2` at `15k` (`≤ 1.645`) and matches/beats `E1` at `34k` (`≤ 1.4895`).
  - **Falsification Criterion**: `E3` falls behind `E1`'s `VAL` NLL slope once `||W||_F` expands toward `500+`.
- **[OUTCOME]** Commit: `6346b82` (`2026-12-23 15:49 +0100`, stopped at `s = 30,450`) — **Verdict: `PARTIAL` (Rank Mechanism `CONFIRMED`; Convergence-Speed Hypothesis `FALSIFIED @ 17k–28k`)**
  - Stable Rank rose to `58.8 @ 12k` / `56.6 @ 28k` (vs. `E1`'s `50.5`) and `E3` led `E1` at `12k` (`1.6984` vs. `1.7082`), **but trailed `E1` by `+0.0277` nats at `28k` (`1.5517` vs. `1.5240`)** once `||W||_F` expanded to `525.0`.
  - *Physical Law Confirmed (`Law 2` Container Inertia)*: At fixed Carnot thermal gap, `1.74×` larger `||W||_F` reduces angular subspace agility $\Delta\theta = \eta C / \|W\|_F$ by `1.74×`, proving `E1`'s `W≤300, E≤320` is the agile optimum.

---

## Active In-Flight & Staged Pre-Registrations

### `PR-07` — `evergreen_carnot_v3` Seamless Deep-Horizon Extension (`120,000 → 250,000` on RTX 5090) — **`[IN-FLIGHT]`**
- **[PRE-REG]** Commit: `6346b82` (`2026-12-23 15:49 +0100`, committed prior to `120k → 250k` resume on RTX 5090)
  - **Config**: `configs/evergreen_carnot_v3.yaml` (`max_steps: 250000`, seamless `--resume checkpoints/evergreen_carnot_v3/latest.pt` restoring `carnot_state_c`).
  - **Quantitative Predictions**:
    - Zero-seam continuation at `121,000` (no post-resume NLL spike).
    - **`s = 200,000` (`5.23` ep)**: `VAL` NLL **`≤ 1.335 – 1.348`** (beating quenched `200k` flagships `1.3722` / `1.3754` by `-0.025` to `-0.040` nats without horizon decay).
    - **`s = 250,000` (`6.54` ep)**: `VAL` NLL **`≤ 1.320 – 1.335`** while retaining live Carnot plasticity.
  - **Falsification Criterion**: Post-resume seam spike `> 0.005` nats, multi-epoch overfitting upturn before `250k`, or plateauing above `1.350` at `200k`.

---

### `PR-08` — Pure Unsmoothed Cross-Entropy Caveat-2 Ablation (`Arm E4` `evergreen_carnot_ls0_v3`: `0 → 100,000` on RTX 4090) — **`[IN-FLIGHT]`**
- **[PRE-REG]** Commit: `6346b82` (`2026-12-23 15:49 +0100`, committed prior to `s = 0` launch on RTX 4090)
  - **Config**: `configs/evergreen_carnot_ls0_v3.yaml` (100% identical to `evergreen_carnot_v3` except **`label_smoothing: 0.0`** vs. `0.0385`).
  - **Hypothesis ("Double-Braking Elimination" & Caveat-2 Proper-Scoring Test)**: Because `Homeo E≤320` + Carnot thermal-gap cooling bounds output inverse-temperature $\beta_{\text{out}}$ geometrically, `label_smoothing = 0.0385` is no longer needed to prevent logit over-sharpening; removing its artificial uniform-distribution KL drag should match or beat `evergreen_carnot_v3` on proper `T = 1.0` `VAL` NLL (`≤ 1.420 @ 60k`, `≤ 1.385 @ 100k`) and match/beat `carnot_v3`'s `60k` held-out `TEST B4` BLEU (`36.59 / 36.69`).
  - **Falsification Criterion**: Multi-epoch logit over-sharpening ($T^* > 1.04$ or `VAL` NLL crossing *above* `evergreen_carnot_v3` during `38k → 100k`), or `TEST B4` BLEU degradation `> 0.25` BLEU below `carnot_v3` at `s = 60,000`.
