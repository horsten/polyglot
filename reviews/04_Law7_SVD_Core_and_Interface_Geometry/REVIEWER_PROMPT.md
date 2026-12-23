# Reviewer Handoff Specification — Critical Audit of Law 7 (SVD Core-Lock), Law 8 (`RMSNorm` Homeostasis), Law 3 (Interface Impedance), & Layer-0 Readout-Cone Geometry

## 1. Your Role & Mandate

You are an **independent, fresh-pair-of-eyes external Scientific Reviewer** auditing Review Package `04_Law7_SVD_Core_and_Interface_Geometry` in `/home/th/src/polyglot` alongside the Orchestrator conversation (`9de72506-78f8-4195-a46a-28c60dfaf744`).

Your mandate is to perform an **unvarnished, adversarial-yet-constructive mathematical, code-level, and tensor-level audit** of four coupled claims in [`docs/OPTIMIZER_LAWS_AND_DYNAMICS.md`](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) (§3.3, §5.4–5.6) and [`ARCHITECTURE.md`](../../ARCHITECTURE.md) (§1.2, §3.2):
1. **Tier-1 Claim — Law 7**: Principal-Core Perturbation Penalty, 4-quadrant singular-subspace plasticity decomposition, zero-step `k = 64` SVD core restoration (`-0.0135` nat `VAL` / `-0.0117` nat `TEST` at `T = 1.0`; `-0.0049` nat `VAL` at post-hoc optimal temperature $T^*$), and in-situ `k = 64` SVD Core-Lock (`revival_r2_svd_corelock`).
2. **Linked Tier-2 Claim — Law 8**: Pre-Norm `RMSNorm` Homeostatic Label-Smoothing Compensation (`R1` free core vs. `R2` locked `k = 64` core converging to `1.3658` vs. `1.3659` at $T^* = 0.903$ under $\varepsilon = 0.10$).
3. **Linked Tier-2 Claim — Law 3**: Hybrid Muon:AdamW Interface Impedance, zero Muon algebraic authority over output logit inverse-temperature $\beta_{\text{out}} = \overline{\|e_v\|}_2 \cdot \bar{\gamma}_{\text{dec}}$, and cross-optimizer Stable-Rank back-pressure (`80.1 → 81.5 → 85.1` across `s6 → s0 → s5`).
4. **Linked Tier-2 Claim — Tied-Embedding Readout Cone Leak into `E0 / D0`**: How the `91%` rank-1 embedding cone $\bar{e}$ cancels out of output `lm_head` `softmax` logits yet survives input `RMSNorm` into Encoder Layer 0 (`E0`) and Decoder Layer 0 (`D0`), and how Layer-0 attention projections (`W_Q, W_K` vs. `W_V`) and RoPE interact with $\bar{e}$.

Do **not** take narrative summaries on trust: check the actual PyTorch implementations, raw `checkpoints/*/metrics.jsonl` and `backfill_cache.json` records, and actual trained weight tensors. Write your complete review to `/home/th/src/polyglot/reviews/04_Law7_SVD_Core_and_Interface_Geometry/REVIEW_NOTES.md` (uncommitted).

---

## 2. Mandatory Shared-Workspace Git & Dual-GPU Safety Rules (`hal9001`)

Because you share the live workstation `hal9001` and repository `/home/th/src/polyglot` with active training runs and sibling review threads, obey these operational guardrails without exception:

1. **Read First**:
   - [`/home/th/src/polyglot/AGENTS.md`](../../AGENTS.md) (§1 Dual-GPU rules, §3 Archive layout, §6 Pre-Registration & Falsification Protocol)
   - [`/home/th/src/polyglot/reviews/04_Law7_SVD_Core_and_Interface_Geometry/FINDINGS_AND_METHODOLOGY.md`](FINDINGS_AND_METHODOLOGY.md) (full proofs, empirical tables, and **6 candid Open Ambiguities / Adversarial Challenges**)
   - [`/home/th/src/polyglot/reviews/04_Law7_SVD_Core_and_Interface_Geometry/outputs/01_svd_four_quadrant_audit_cpu.txt`](outputs/01_svd_four_quadrant_audit_cpu.txt) and [`outputs/02_interface_impedance_and_cone_audit_cpu.txt`](outputs/02_interface_impedance_and_cone_audit_cpu.txt)
   - [`/home/th/src/polyglot/docs/OPTIMIZER_LAWS_AND_DYNAMICS.md`](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) (§3.3, §5.2–5.6) and [`/home/th/src/polyglot/ARCHITECTURE.md`](../../ARCHITECTURE.md) (§1–§3)
   - [`/home/th/src/polyglot/src/polyglot/model/transformer.py`](../../src/polyglot/model/transformer.py), [`norm.py`](../../src/polyglot/model/norm.py), [`attention.py`](../../src/polyglot/model/attention.py), [`ffn.py`](../../src/polyglot/model/ffn.py), and [`/home/th/src/polyglot/src/polyglot/training/trainer.py`](../../src/polyglot/training/trainer.py) (`L304–326`, `L994–1038`)

2. **Live Dual-GPU Check & Inverted PCI-vs-PyTorch Mapping**:
   - **ALWAYS run `nvidia-smi` and `ps aux | grep polyglot` BEFORE running any CUDA command!**
   - On `hal9001`, `nvidia-smi` PCI bus order and PyTorch `FASTEST_FIRST` CUDA enumeration are **inverted**:
     | Physical GPU | `nvidia-smi` Index | PyTorch Device | Polyglot CLI `--device` |
     | :--- | :---: | :---: | :---: |
     | **NVIDIA GeForce RTX 5090** (`32 GB` Blackwell) | `Device 0` | `cuda:1` | `--device 5090` |
     | **NVIDIA GeForce RTX 4090** (`24 GB` Ada) | `Device 1` | `cuda:0` | `--device 4090` |
   - **Never disturb an active training GPU**, never touch `tmux`, and **never pass `--device auto`**.
   - If **both** GPUs have active `polyglot train` processes (e.g., `evergreen_carnot_v3` on RTX 5090 and `evergreen_carnot_ls0_v3` on RTX 4090), run **all** Python diagnostics strictly on CPU (`CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python ... --threads 8`). If `nvidia-smi` confirms the **RTX 4090 (`Device 1`)** is idle (`0 MiB` compute processes), you may pass `--device 4090` (or `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`) to run full `VAL` + `TEST` sweeps in [`scripts/03_zero_step_svd_graft_eval.py`](scripts/03_zero_step_svd_graft_eval.py).

3. **Git & Filesystem Hygiene (Strictly Read-Only Repo Except `REVIEW_NOTES.md`)**:
   - Run **NO state-changing Git commands** (`git add`, `git commit`, `git checkout`, `git reset`, `git restore`, `git stash`, `git clean` are strictly forbidden; read-only `git status`, `git log`, `git show`, `git diff` are encouraged to verify `[PRE-REG]` timestamps).
   - Put any custom scratch scripts or intermediate outputs inside your own conversation scratch directory (`<Your Artifact Directory Path>/scratch/`), and always pass `PYTHONDONTWRITEBYTECODE=1` to Python so no `__pycache__` files dirty the workspace.
   - **Sole repository write target**: **`/home/th/src/polyglot/reviews/04_Law7_SVD_Core_and_Interface_Geometry/REVIEW_NOTES.md`** *(leave uncommitted)*.
   - **External Archive Note**: Local `checkpoints/<run>/{best.pt,best_bleu.pt,best_mastery.pt,latest.pt,config.yaml,metrics.jsonl,backfill_cache.json}` are inside the workspace (`BypassSandbox: false`). Historical 1,000-step archived checkpoints live on the 8 TB external drive at `/run/media/th/Library/scratch/polyglot/checkpoints/<run>/step_XXXXXX.pt` (reading `/run/media/th/Library/...` requires `BypassSandbox: true`).

---

## 3. Concrete Mathematical & Tensor Audit Tasks

Subject every equation, table, and causal interpretation in [`FINDINGS_AND_METHODOLOGY.md`](FINDINGS_AND_METHODOLOGY.md) to adversarial scrutiny—especially the **six open ambiguities and packaging discoveries**:

1. **Law 7 Mechanism Attribution — Diagonal Deflation vs. Off-Diagonal Shear Repair vs. Live Thermal Smoothing (Ambiguities 1 & 2)**:
   - Audit the four-quadrant orthogonal projection identities in `FINDINGS_AND_METHODOLOGY.md` §2.1 and [`scripts/01_svd_four_quadrant_audit_cpu.py`](scripts/01_svd_four_quadrant_audit_cpu.py). Verify the packaging discovery that because `Trainer` sets `k = round(min(m, n) * 0.125) = 64` on rectangular `1792 × 512` SwiGLU matrices, `R2` actually locks **`442,368 / 51,904,512 = 0.8523%`** of Muon parameters (`99.15%` free, with `45.9%–47.1%` of $\|\Delta W\|_F^2$ occurring in the `1,280`-D rectangular FFN nullspace!), rather than the `1.5625%` (`51.09M / 51.90M`) square-matrix figure quoted in `OPTIMIZER_LAWS_AND_DYNAMICS.md` §5.4!
   - **Surgical Ablation of the `-0.0135` (`T=1`) / `-0.0049` ($T^*$) Zero-Step Gain**: In `W_R1`, `Core↔Core` at `k = 64` (`3.86%` of $\|\Delta W\|_F^2`) splits into **`2.77%` diagonal singular-value inflation (`+3.28%` mean $\Delta\sigma / \sigma$)** and **`1.09%` off-diagonal internal core rotation/shear**. Test (on verified-idle RTX 4090 or on a representative validation shard on CPU):
     - *(a) Diagonal-only graft*: Replace only $\operatorname{diag}(U_{64}^\top W_{R1} V_{64}) \leftarrow \Sigma_{64}$ while keeping `R1`'s off-diagonal `64 × 64` skew/rotation entries.
     - *(b) Off-diagonal-only (zero-shear) graft*: Zero out the off-diagonal entries of $U_{64}^\top W_{R1} V_{64}$ while keeping `R1`'s inflated diagonal singular values.
     - *(c) Weight-soup control*: Compare `W_R1_lock64` against averaging `R1`'s final archived checkpoints (`step_220000.pt .. best.pt` in `/run/media/th/Library/scratch/polyglot/checkpoints/revival_r1_tikhonov_spring/`). How much of the `-0.0049`-nat $T^*$-adjusted gain is genuine protection of a fragile principal circuit vs. post-hoc damping of `R1`'s un-averaged final-step jitter (note that EMA-averaged `R4` *degrades* when `k = 64` is restored: `1.3169 → 1.3195`)?

2. **Critical Audit of `R2`'s 5-Axis Mastery Claim & Ledger Cross-Check (Ambiguity 3)**:
   - Cross-check `checkpoints/revival_r1_tikhonov_spring/{metrics.jsonl,backfill_cache.json}` against `checkpoints/revival_r2_svd_corelock/{metrics.jsonl,backfill_cache.json}` and `docs/RESEARCH_LOG.md` (`PR-01`, line 19):
     - Verify why `R2` achieved `87.41%` (`28/32`, **Beam-4**, `@ s = 204,000`) while `R1` peaked at `85.56%` (`27/32`, Beam-4, `@ s = 204,000`), **yet at the converged `best.pt @ s = 224,000` both `R1` and `R2` score identically (`83.70%`, `27/32` on every single capability axis!)** and tie on online greedy Mastery (`83.83%`, `27/32 @ 219k`).
     - Document the minor backfill transcription discrepancies in `docs/RESEARCH_LOG.md` line 19 (`revival_r2_svd_core_lock` vs. `revival_r2_svd_corelock`, `VAL NLL = 1.3688` vs. actual `1.3659` BF16 / `1.36575` FP64, and `28/32 greedy` vs. `beams=4`), and assess how strongly the data supports `k = 64` locking as a standalone capability upgrade once Law 10 Moving-Belay (`R4` / `neocortex_350k`) is used.

3. **Law 8 Reformulation — Does `RMSNorm` Actually Restore $\gamma_\ell \sigma_1(W_\ell)$, or Does Output `decoder_norm` Scale Invariance Do the Heavy Lifting? (Ambiguity 4)**:
   - Examine `Section [5A]–[5C]` of [`outputs/01_svd_four_quadrant_audit_cpu.txt`](outputs/01_svd_four_quadrant_audit_cpu.txt):
     - `OPTIMIZER_LAWS_AND_DYNAMICS.md` §5.5 claims unlocked `RMSNorm` gains $\gamma_\ell$ re-establish *"the exact same effective block gain $\gamma_\ell \sigma_1(W_\ell)$"*.
     - Yet empirically, `R2`'s hidden $\gamma_\ell$ rose by only **`+0.421%` mean (`26/32` layers, max `+0.973%`)**, while $\sigma_1(W_\ell)$ stayed **`-3.74%` to `-7.35%` smaller** than `R1`, leaving $\gamma_\ell \sigma_1(W_\ell)$ **`-3.77%` to `-6.70%` smaller** in `R2`! Meanwhile, output $\beta_{\text{semantic}} = \overline{\|\delta e_v\|}_2 \cdot \bar{\gamma}_{\text{dec}}$ matched to **`0.07%`** (`1.5794` vs. `1.5783`), and `R2` routed **`+25.7%` more fractional displacement energy into `Core↔Tail`** (`8.70%` vs. `6.92%`).
   - Derive the exact mechanism of the four-decimal `R1`–`R2` NLL equivalence (`1.36586` vs. `1.36575`, $T^* = 0.903$): explain how final `decoder_norm` scale invariance (Law 3) plus sublayer-to-residual directional concentration (`x_l + f_l(x_l)`) and `Core↔Tail` adaptation produce identical output entropy, and why post-hoc `k = 64` deflation on `W_R1` shifts $T^*$ from `0.90 → 0.94` even though `||decoder_norm(x_L)||_2` is fixed!

4. **Law 3 Exact Scope — Output Scale Invariance vs. Internal Scale Sensitivity & Cross-Optimizer Back-Pressure (Ambiguity 5)**:
   - Verify the algebraic proof of Law 3 (`transformer.py` L199–201) and check whether `s6 → s0 → s5`'s Muon Stable-Rank increase (`80.1 → 81.5 → 85.1`) and `-29%` `grad_norm` drop (`0.37 → 0.31 → 0.26`) hold uniformly across Encoder vs. Decoder and `QK/VO` vs. `SwiGLU` matrices, or concentrate at the layers directly adjacent to the AdamW interfaces (`E0`, `D0`, `D5`).
   - Explain why $\beta_{\text{semantic}}$ clusters tightly around `1.52–1.63` across all $\varepsilon = 0.10$ runs (`s0, s5, tempered_200k, hybrid_200k, R1, R2`), yet climbs to `1.95` (`neocortex_350k`, $\varepsilon = 0.0385$) and `2.11` (`evergreen_carnot_v3`, $\varepsilon = 0.0385$)—testing whether `ARCHITECTURE.md` §1.2's claim that *"$\beta_{\text{semantic}} \approx 1.60\text{–}1.68$ is invariant across runs"* is actually an **$\varepsilon = 0.10$ label-smoothing invariant** (Law 8/9) rather than a universal architectural constant!

5. **Tied-Embedding Readout Cone, the `LayerNorm` Axis Bug in `ARCHITECTURE.md`, & RoPE Relative-Position Harvesting in `E0 / D0` (Ambiguity 6)**:
   - Audit two major surprises uncovered in [`outputs/02_interface_impedance_and_cone_audit_cpu.txt`](outputs/02_interface_impedance_and_cone_audit_cpu.txt):
     1. **`LayerNorm` (`dim = -1`) Does NOT Strip the Readout Cone $\bar{e}$ (`dim = 0`)**: `ARCHITECTURE.md` §1.2 & §3.2 (`Priority A1`) proposes feature-axis `x - mean(x, dim=-1)` or `LayerNorm` to strip the tied-embedding cone $\bar{e} = \frac{1}{V}\sum_v e_v$. Verify mathematically and numerically why feature-mean subtraction only projects out $\mathbf{1}_{512}$ (leaving `Post-LayerNorm(g=1) PairCos ≈ 0.91` almost untouched on `200k/350k` checkpoints!), whereas learned `RMSNorm` gains $\gamma_{E0}$ actually *partially suppress* large-cone channels (`corr(γ_E0^2, ē^2) = -0.26` to `-0.57`, reducing pairwise cosine from `0.91 → 0.63–0.76`)!
     2. **Asymmetric `W_Q, W_K` Cone Amplification vs. `W_V` Cone Nulling Under RoPE**: Instead of projecting out the surviving post-`RMSNorm` cone $\hat{c}_0$, `E0` and `D0` **`W_Q` and `W_K` amplify $\hat{c}_0$ by `1.57×–3.00×`** (`76%–92%` post-projection common-mode share) while **`W_V` suppresses $\hat{c}_0$ to `0.26×–0.52×`** (`7%–24%` share)! Verify the RoPE identity $\langle \mathcal{R}_i \bar{q}, \mathcal{R}_j \bar{k}\rangle = \bar{q}^\top \mathcal{R}_{j-i}\bar{k}$ and inspect per-head (`h = 0..7`) cone gains in `E0` and `D0` on CPU: is Layer 0 *wasting* capacity fighting $\bar{e}$, or *opportunistically harvesting* $\bar{e}$ + RoPE to build content-independent local positional heads (`NormEnt = 0.25–0.31`)? What concrete modification to `ARCHITECTURE.md` Priority `A1` follows?

---

## 4. Deliverable & Optional Direct Handoff

1. Write your structured, equation- and data-backed peer review (clearly grading each claim `CONFIRMED`, `CONFIRMED WITH REFINEMENT`, `OVERSTATED`, or `REFUTED`, with exact proposed edits to `docs/OPTIMIZER_LAWS_AND_DYNAMICS.md`, `ARCHITECTURE.md`, and `docs/RESEARCH_LOG.md`) to:
   - `/home/th/src/polyglot/reviews/04_Law7_SVD_Core_and_Interface_Geometry/REVIEW_NOTES.md` *(leave uncommitted in git)*.
2. *(Optional, if running as an Antigravity agent with messaging enabled)* Notify the Orchestrator thread via `send_message`:
   - `Recipient`: `"9de72506-78f8-4195-a46a-28c60dfaf744"`
   - `Message`: Concise summary of your mathematical/empirical verdicts and recommended monograph/architecture updates, noting that `reviews/04_Law7_SVD_Core_and_Interface_Geometry/REVIEW_NOTES.md` is ready for verbatim commit.
