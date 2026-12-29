# Reviewer Handoff Specification — Critical Audit of Law 7 (SVD Core-Lock), Law 8 (`decoder_norm` Gauge & 3-Width $d^{-1/2}$ Servo), Law 3 (Interface Impedance), & Layer-0 RoPE Cone-Harvesting

## 1. Your Role, Credit-Frugal Workflow, & Mandate

You are an **independent, fresh-pair-of-eyes external Scientific Reviewer** auditing Review Package `04_Law7_SVD_Core_and_Interface_Geometry` in `/home/th/src/polyglot` alongside the Orchestrator conversation (`9de72506-78f8-4195-a46a-28c60dfaf744`).

Per [`AGENTS.md`](../../AGENTS.md) §6.5 (*Credit-Frugal Cross-Model Peer Review*), **all heavy checkpoint SVD/Frobenius decompositions, 3-width tensor audits, and RoPE entropy probes have already been pre-computed and saved in [`outputs/*.txt`](outputs/)** so you do **not** need to burn turns writing boilerplate data-loading scripts:
1. Read [`FINDINGS_AND_METHODOLOGY.md`](FINDINGS_AND_METHODOLOGY.md) alongside [`outputs/01_svd_four_quadrant_audit_cpu.txt`](outputs/01_svd_four_quadrant_audit_cpu.txt), [`outputs/02_interface_impedance_and_cone_audit_cpu.txt`](outputs/02_interface_impedance_and_cone_audit_cpu.txt), and [`outputs/04_law8_gauge_and_3width_servo_cpu.txt`](outputs/04_law8_gauge_and_3width_servo_cpu.txt).
2. Run the **single `<10s` (`~5.0s`) read-only CPU spot-check** below in 1 tool call to independently verify ground-truth weights and norms directly from the `.pt` checkpoints:
   ```bash
   CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
     reviews/04_Law7_SVD_Core_and_Interface_Geometry/scripts/04_law8_gauge_and_3width_servo_cpu.py
   ```
3. Spend `>85%` of your review budget on **deep mathematical, physical, prior-art, and methodological critique** across the four claims and six candid open ambiguities, writing your complete findings to `/home/th/src/polyglot/reviews/04_Law7_SVD_Core_and_Interface_Geometry/REVIEW_NOTES.md` (uncommitted).

---

## 2. Mandatory Shared-Workspace Git & Dual-GPU Safety Rules (`hal9001`)

1. **Exact Code & Monograph Anchors (`<100` Lines Each at `HEAD`)**:
   - **Tied Embedding, No Input Scale/Pos, & Final `decoder_norm` Readout**: [`src/polyglot/model/transformer.py#L60-L145`](../../src/polyglot/model/transformer.py#L60-L145) and [`transformer.py#L240-L385`](../../src/polyglot/model/transformer.py#L240-L385)
   - **`RMSNorm` vs. `LayerNorm`**: [`src/polyglot/model/norm.py#L17-L46`](../../src/polyglot/model/norm.py#L17-L46)
   - **Bias-Free `Q, K, V, O` & RoPE Before SDPA (No `QK-Norm`)**: [`src/polyglot/model/attention.py#L48-L72`](../../src/polyglot/model/attention.py#L48-L72) and [`attention.py#L73-L160`](../../src/polyglot/model/attention.py#L73-L160)
   - **Unfused 3-Matrix `SwiGLUFFN` & Pre-Norm Residual Additions**: [`src/polyglot/model/ffn.py#L28-L75`](../../src/polyglot/model/ffn.py#L28-L75) and [`src/polyglot/model/layers.py#L18-L94`](../../src/polyglot/model/layers.py#L18-L94)
   - **Muon vs. AdamW (`wd = 0` on 1D Norms) Parameter Routing**: [`src/polyglot/optim/muon.py#L1063-L1142`](../../src/polyglot/optim/muon.py#L1063-L1142) and [`muon.py#L1180-L1228`](../../src/polyglot/optim/muon.py#L1180-L1228)
   - **In-Situ SVD Core-Lock & Homeostatic Sphere-Cap Hooks**: [`src/polyglot/training/trainer.py#L336-L358`](../../src/polyglot/training/trainer.py#L336-L358) and [`trainer.py#L1150-L1215`](../../src/polyglot/training/trainer.py#L1150-L1215) (called at [`trainer.py#L1459-L1475`](../../src/polyglot/training/trainer.py#L1459-L1475))
   - **Monograph, Scaling & Prior-Art Docs**: [`docs/OPTIMIZER_LAWS_AND_DYNAMICS.md`](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) (§3.3, §5.4–5.6, §6.5–6.6), [`ARCHITECTURE.md`](../../ARCHITECTURE.md) (§1.2, §3.2, §7.2–7.3), [`docs/RESEARCH_LOG.md`](../../docs/RESEARCH_LOG.md) (`PR-01`, `PR-07..14`), and [`paper/NOVELTY_AND_PRIOR_ART.md`](../../paper/NOVELTY_AND_PRIOR_ART.md) (Area 6).

2. **Strict CPU-Only Execution & Orchestrator GPU Broker Protocol (`AGENTS.md` §6.5.3)**:
   - The Orchestrator (`9de72506-78f8-4195-a46a-28c60dfaf744`) actively rotates autonomous training jobs across **both** GPUs (`RTX 5090` and `RTX 4090`). To prevent race conditions during job turnovers, **do NOT execute any GPU/CUDA commands directly** (even if `nvidia-smi` briefly appears idle) and **never touch `tmux`**.
   - Prefix **every** Python invocation you run directly with **`CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1`** (and `--device cpu`), and avoid full-dataset forward passes on CPU.
   - **If you require GPU execution** (e.g., [`scripts/03_zero_step_svd_graft_eval.py`](scripts/03_zero_step_svd_graft_eval.py) or a custom ablation probe): write any custom script to `<Your Artifact Directory Path>/scratch/`, **bundle** all requested GPU runs into a single message, and `send_message` Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744` to execute them on your behalf when a GPU slot opens. Then **end your turn immediately** to await their reply (reactive wakeup, zero polling).

3. **Git & Filesystem Ownership (Strictly Read-Only Repo Except `REVIEW_NOTES.md`)**:
   - Run **NO state-changing Git commands** (`git add`, `git commit`, `git checkout`, `git reset`, `git restore`, `git stash`, `git clean` are forbidden; read-only `git status`, `git log`, `git show`, `git diff` are welcome).
   - Write any custom scratch scripts into your own conversation scratch directory (`<Your Artifact Directory Path>/scratch/`) with `PYTHONDONTWRITEBYTECODE=1`.
   - **Sole repository write target**: **`/home/th/src/polyglot/reviews/04_Law7_SVD_Core_and_Interface_Geometry/REVIEW_NOTES.md`** *(leave uncommitted)*.
   - *(Note: External archived `step_XXXXXX.pt` checkpoints live at `/run/media/th/Library/scratch/polyglot/checkpoints/<run>/` outside the workspace and require `BypassSandbox: true` if accessed.)*

---

## 3. Concrete Mathematical & Tensor Audit Tasks

Subject every derivation, empirical table, and literature claim in [`FINDINGS_AND_METHODOLOGY.md`](FINDINGS_AND_METHODOLOGY.md) to adversarial scrutiny:

1. **Law 7 (`Tier-1`) — Four-Quadrant Algebra, `1,280`-D Rectangular SwiGLU Nullspace, & Zero-Step Restoration Attribution (Ambiguities 1 & 2)**:
   - Verify the exact 4-quadrant orthogonal projection identities (`FINDINGS_AND_METHODOLOGY.md` §2.1) and the DOF finding that `k = round(min(m, n) * 0.125) = 64` locks **`442,368 / 51,904,512 = 0.8523%`** of Muon parameters (`99.15%` free, holding `33.70%` of $\|W_0\|_F^2$), while **`45.86%–47.07%` of all revival squared displacement $\|\Delta W\|_F^2$ occurs in the `1,280`-D rectangular SwiGLU nullspace** (`1792 - 512 = 1280`)!
   - Critique the mechanism of `W_R1_lock64`'s zero-step drop (`VAL: -0.0135` at `T=1.0`, `-0.0049` at $T^*$; `TEST: -0.0117` at `T=1.0`): within `k = 64` `Core↔Core` (`3.86%` of $\|\Delta W_{R1}\|_F^2$), `2.77%` is diagonal $\Delta\sigma$ inflation (`+3.28%`) and `1.09%` is off-diagonal internal core shear, whereas EMA-consolidated `W_R4` *degrades* (`1.3169 → 1.3195`) when its `k = 64` core is reverted to $W_0$. Assess how much of `W_R1_lock64`'s `-0.0049`-nat $T^*$-invariant gain is genuine principal-circuit repair vs. low-rank spectral damping of un-averaged final-step live jitter (and propose a decisive GPU ablation for when 4090 frees up).

2. **`R2` Capability Claim & Pre-Registration Ledger Cross-Check (Ambiguity 3)**:
   - Audit `R2` (`revival_r2_svd_corelock`)'s `87.41%` (`28/32`, Beam-4 `@ s = 204k`) peak 5-Axis Mastery vs. `R1`'s `85.56%` (`27/32` `@ 204k`) against their **exact tie at `best.pt @ 224k` (`83.70%`, `27/32` across all five capability axes)**, and verify the three minor backfill typos flagged in `docs/RESEARCH_LOG.md` L19 (`revival_r2_svd_core_lock`, `1.3688`, `greedy`).

3. **Law 8 (`Tier-2`) — Two-Part Servo Audit: `R1`/`R2` Equivalence, Exact `||E||_F` Gauge Cancellation (`PR-10/11`), & 3-Width $d_{\text{model}}^{-1/2}$ Automatic Readout Transfer (`PR-13/11/14`) (Ambiguities 4 & 5)**:
   - **Part A (`R1` vs. `R2` under $\varepsilon = 0.10$)**: Verify from `outputs/01_svd_four_quadrant_audit_cpu.txt` §5 why `OPTIMIZER_LAWS_AND_DYNAMICS.md` §5.5's literal formula $\gamma_\ell \sigma_1(W_\ell) = \text{const}$ fails (`\gamma_\ell` shifted `+0.421%` mean across `26/32` layers while $\sigma_1$ stayed `-3.7%` to `-7.4%` lower), and verify the replacement mechanism (final `decoder_norm` matching $\beta_{\text{semantic}}$ to `0.07%` [`1.5794` vs. `1.5783`] + `+25.7%` extra `Core↔Tail` adaptation + sublayer-to-residual directional mixing).
   - **Part B (`PR-10..14` Gauge Cancellation & 3-Width $d_{\text{model}}^{-1/2}$ Servo under `ls = 0.0`)**: Audit the stationary equation $\partial\mathcal{L}_{\text{train}}/\partial\gamma_{\text{dec}} = 0$ in `FINDINGS_AND_METHODOLOGY.md` §3.3 and `outputs/04_law8_gauge_and_3width_servo_cpu.txt` §2–§3:
     1. Does un-decayed `decoder_norm` (`wd = 0`, expanding `1.1906 → 1.2909 → 1.5300 → 2.1045`) mathematically guarantee gauge invariance against *any* positive embedding sphere cap `Homeo E`, explaining `PR-11`'s falsification (`T* = 1.0655` vs. predicted `1.00`)? And *why* does $T^*_{\text{val/test}}$ equilibrate at `1.059–1.072 > 1.000` across all 3 widths when $T^*_{\text{train}}$ is stationary at `1.000`?
     2. Critique the 3-width readout transfer claim (`d = 384 → 512 → 640` at `s = 80k`: `||W||_F / W_cap = 1.0107, 1.0097, 1.0091`; $\bar{\gamma}_{\text{dec}} = 1.5578 \to 1.4208 \to 1.2807$, `+0.78%` match at `d = 640` and `-5.05%` at capacity-limited `d = 384`) against **$\mu$P (`Yang et al., 2022`) / `u-μP` (`Blake et al., 2025`) / `CompleteP` (`Dey et al., 2025`)**: where does `decoder_norm` (`wd = 0`) + `Homeo E = 300` genuinely replace manual `1/d` output multipliers (especially at finite steps vs. infinite-width initialization $t = 0$)?

4. **Law 3 (`Tier-2`) — Readout Scale Cancellation vs. Cross-Optimizer Stable-Rank Back-Pressure**:
   - Verify the algebraic proof of Law 3 (`FINDINGS_AND_METHODOLOGY.md` §4.1) and assess whether `s6 → s0 → s5`'s Muon Stable-Rank gain (`80.1 → 81.5 → 85.1`) and `-29.7%` `grad_norm` drop (`0.37 → 0.31 → 0.26`) uniquely establish cross-optimizer impedance back-pressure beyond `Moonlight` (`Liu et al., 2025`) and `Everett et al. (2024)`.

5. **`Gao (2019) ↔ Barbero (ICLR 2025)` Causal Bridge (`Tier-2`) — `LayerNorm` Vocabulary-Cone Invariance & Per-Head Layer-0 RoPE Cone-Harvesting (Ambiguity 6)**:
   - Audit `FINDINGS_AND_METHODOLOGY.md` §5.2 & §6 and `outputs/04_law8_gauge_and_3width_servo_cpu.txt` §4 against **`Barbero et al. (ICLR 2025, arXiv:2410.06205, Thm 5.3)`**, **`Sun et al. (COLM 2024)`**, **`Cancedda (ACL 2024)`**, **`Gao et al. (ICLR 2019)`**, and **`Mu & Viswanath (ICLR 2018)`**:
     1. Verify why feature-axis `LayerNorm` (`dim = -1`) removes `0.00%` of the vocabulary-axis cone $\bar{e}$ (`dim = 0`) across all 3 widths (`384, 512, 640`), refuting `ARCHITECTURE.md` §1.2 & §3.2 (`Priority A1`).
     2. Examine the **multi-width per-head cone products** $\rho_h(W_Q)\rho_h(W_K)$ in `outputs/04_law8_gauge_and_3width_servo_cpu.txt` §4: notice that **100% of `E0` and `D0` heads (`6/6` at `d=384`, `8/8` at `d=512`, `10/10` at `d=640`) amplify $\hat{c}_0$ (`2.68×–11.81×`)**—and amplify it *even more strongly* when `ls = 0.0` shrinks raw cone energy (`91% → 34%`)—while `W_V` consistently suppresses $\hat{c}_0$ (`0.26×–0.79×`)! Is this a genuine **Tier-2 physical realization** of Barbero's constant RoPE carrier in bias-free (`bias = False`) Transformers, would stripping $\bar{e}$ (`e_v - \bar{e}`) *break* Layer-0 positional routing unless paired with learnable `q_bias, k_bias`, and how does this Layer-0 cone carrier relate to Wave-3 Causal LLM `layers.0.self_attn.q_proj` rank collapse under Standard `0`-homogeneous Muon (`SRank = 2.2–9.1` vs. `40.7–91.2` under From-Scratch `EquiMuon`, `OPTIMIZER_LAWS_AND_DYNAMICS.md` §6.14.7)?

---

## 4. Deliverable & Optional Direct Handoff

1. Write your structured, equation- and data-backed peer review (grading each claim `CONFIRMED`, `CONFIRMED WITH REFINEMENT`, `OVERSTATED`, or `REFUTED`, with concrete edits for `docs/OPTIMIZER_LAWS_AND_DYNAMICS.md`, `ARCHITECTURE.md`, `docs/RESEARCH_LOG.md`, and `paper/NOVELTY_AND_PRIOR_ART.md`) to:
   - `/home/th/src/polyglot/reviews/04_Law7_SVD_Core_and_Interface_Geometry/REVIEW_NOTES.md` *(leave uncommitted in git)*.
2. *(Optional, if messaging is available)* Call `send_message` to `Recipient="9de72506-78f8-4195-a46a-28c60dfaf744"` summarizing your verdicts so the Orchestrator can commit `REVIEW_NOTES.md` verbatim and apply any endorsed monograph refinements.
