# Reviewer Handoff Specification — Credit-Frugal Adversarial Audit of Law 13 / Law 13b (Bilateral Subsystem Vitrification), 3-Scale Chinchilla–Carnot Capacity Saturation, & `SwiGLU → ReLU²` Collapse (`PR-11`–`PR-18`)

## 1. Your Role, Scope & Credit-Frugal Workflow (`AGENTS.md` §6.5)

You are an **independent, cross-model External Scientific Reviewer** conducting a rigorous mathematical, statistical, physical, and prior-art audit of Review Package `05_Law13_Vitrification_and_MultiScale_Saturation` in `/home/th/src/polyglot` (`HEAD = 45cbdcd`), reporting back to Orchestrator conversation `9de72506-78f8-4195-a46a-28c60dfaf744`.

To ensure **`> 85%` of your turn and token budget goes directly to deep mathematical, statistical, and methodological critique** rather than boilerplate data-loading scripts:
1. **All heavy checkpoint norms, exact Gram-SVD Stable Ranks, action integrals, `VARPRO` Jacobian covariance/LOO matrices, and Git `[PRE-REG]` audits are pre-computed in [`outputs/01_audit_law13_vitrification_and_3scale_cpu.txt`](outputs/01_audit_law13_vitrification_and_3scale_cpu.txt)**.
2. **Independently verify ground truth in 1 command (`~5.7` seconds strictly on CPU, zero GPU usage, zero repo writes)**:
   ```bash
   CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
     reviews/05_Law13_Vitrification_and_MultiScale_Saturation/scripts/01_audit_law13_vitrification_and_3scale_cpu.py
   ```
3. Read [`FINDINGS_AND_METHODOLOGY.md`](FINDINGS_AND_METHODOLOGY.md) alongside the `< 100`-line `HEAD` anchors below, attack all **six explicit adversarial challenges**, and write your complete structured review to `/home/th/src/polyglot/reviews/05_Law13_Vitrification_and_MultiScale_Saturation/REVIEW_NOTES.md` (uncommitted).

---

## 2. Mandatory Dual-GPU & Shared-Workspace Safety Rules (`hal9001`)

If running live on `hal9001` (`/home/th/src/polyglot`), obey these rules **without exception**:

1. **STRICT CPU-ONLY EXECUTION & ORCHESTRATOR GPU BROKER PROTOCOL (`AGENTS.md` §6.5.3)**:
   - The Orchestrator (`9de72506-78f8-4195-a46a-28c60dfaf744`) actively rotates autonomous training jobs across **both** GPUs (`RTX 5090` and `RTX 4090`). To prevent race conditions during job turnovers, **do NOT execute any GPU/CUDA commands directly** (even if `nvidia-smi` briefly appears idle) and **never touch `tmux`**.
   - Prefix **every** Python command you run directly with **`CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1`** (and `--device cpu`). Never run full-dataset (`VAL`/`TEST`) forward passes on CPU. *(Note: if you wish to spot-check individual 56-probe translations on CPU, [`scripts/tiebreak.py`](../../scripts/tiebreak.py) enforces `CUDA_VISIBLE_DEVICES=""` automatically on `--device cpu` and decodes 1 checkpoint in `~5–8s` on CPU.)*
   - **If you require GPU execution for any custom verification or ablation probe**: write your script to `<Your Artifact Directory Path>/scratch/`, **bundle** all requested GPU runs into a single message, and `send_message` Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744` to execute them on your behalf when a GPU slot opens. Then **end your turn immediately** to await their reply (reactive wakeup, zero polling).

2. **STRICT GIT READ-ONLY RULE & SINGLE WRITE TARGET**:
   - Run **NO state-changing Git commands** (`git add`, `git commit`, `git checkout`, `git stash`, `git reset`, `git restore`, `git clean` are forbidden; read-only `git status`, `git log`, `git show <sha>`, `git diff` are welcome).
   - Put any custom scratch scripts in your own conversation scratch folder (`<Your Artifact Directory Path>/scratch/`) with `PYTHONDONTWRITEBYTECODE=1`.
   - **Your sole repository write target** is:
     `/home/th/src/polyglot/reviews/05_Law13_Vitrification_and_MultiScale_Saturation/REVIEW_NOTES.md` *(leave uncommitted in git)*.

---

## 3. Fast Reading Manifest (`< 100`-Line Anchors Verified at `HEAD = 45cbdcd`)

1. **Package Dossier & Pre-Computed Verification Digests (`PR-11` through `PR-42`)**:
   - [`FINDINGS_AND_METHODOLOGY.md`](FINDINGS_AND_METHODOLOGY.md) (equations, Law 13 / 13b bracket, 368-pt Baseline & 403-pt Unified `VARPRO` solutions, `PR-16`/`PR-18` `ReLU²`, **6 Adversarial Challenges**, & **§7 Completed Wave-2 Addendum `PR-17..PR-42`**)
   - [`outputs/01_audit_law13_vitrification_and_3scale_cpu.txt`](outputs/01_audit_law13_vitrification_and_3scale_cpu.txt) (`129`-line ground-truth CPU verification output) and Wave-2 pre-computed digests [`outputs/05_pr22_zero_val_cal_and_pr23_svd_stratification_cpu.txt`](outputs/05_pr22_zero_val_cal_and_pr23_svd_stratification_cpu.txt) through [`outputs/12_pr42_26m_solidified_95k_trio_completion_audit.txt`](outputs/12_pr42_26m_solidified_95k_trio_completion_audit.txt) (plus cross-linked `../02_Theorem11a_and_Law12_Carnot/outputs/05..10_*.txt`)
2. **Monograph, Architecture Scaling, Tiebreaker Docs & Pre-Registration Ledger**:
   - [`docs/OPTIMIZER_LAWS_AND_DYNAMICS.md#L710-L767`](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md#L710-L767) (§6.5.6–6.6: `PR-07..14` synthesis, Law 13 derivation, `PR-15` & Law 13b)
   - [`ARCHITECTURE.md#L152-L197`](../../ARCHITECTURE.md#L152-L197) (§7.1–7.4: Dual-Asymptote Law, 3-Scale `SwiGLU` bracket, Effort Divergence, `PR-16`/`PR-18` `ReLU²`)
   - [`docs/RESEARCH_LOG.md#L164-L244`](../../docs/RESEARCH_LOG.md#L164-L244) & [`docs/RESEARCH_LOG.md#L246-L336`](../../docs/RESEARCH_LOG.md#L246-L336) (`PR-11` through `PR-18` immutable `[PRE-REG]` & `[OUTCOME]` blocks)
   - [`docs/TIEBREAKER_SUITE.md#L1-L80`](../../docs/TIEBREAKER_SUITE.md#L1-L80) & [`docs/TIEBREAKER_SUITE.md#L81-L124`](../../docs/TIEBREAKER_SUITE.md#L81-L124) (56-probe design, `37` `COMMON/ATTESTED` vs. `19` `RARE/ABSENT` corpus audit, qualitative traps)
   - [`configs/tiebreaker_probes.yaml#L1-L76`](../../configs/tiebreaker_probes.yaml#L1-L76) (probe schema & regex grading rules)
   - [`paper/NOVELTY_AND_PRIOR_ART.md#L13-L55`](../../paper/NOVELTY_AND_PRIOR_ART.md#L13-L55) & [`paper/NOVELTY_AND_PRIOR_ART.md#L95-L143`](../../paper/NOVELTY_AND_PRIOR_ART.md#L95-L143) (4-tier matrix, Areas 5–7, Reviewer-#2 Threats to Validity)
3. **Exact Source & Config Implementations (`< 100` Lines Each)**:
   - [`src/polyglot/config.py#L625-L709`](../../src/polyglot/config.py#L625-L709) (`TrainingConfig` Homeostatic & Phase-2 power-law Carnot validation)
   - [`src/polyglot/training/trainer.py#L698-L748`](../../src/polyglot/training/trainer.py#L698-L748) (`_refresh_homeostatic_norms` & `_evaluate_split_nll_only`)
   - [`src/polyglot/training/trainer.py#L749-L799`](../../src/polyglot/training/trainer.py#L749-L799) (`_carnot_multipliers` $C^0$ power-law Phase-2 handoff & `_step_carnot_controller`)
   - [`src/polyglot/training/trainer.py#L1099-L1148`](../../src/polyglot/training/trainer.py#L1099-L1148) (`_apply_post_step_substrate_hooks` Sphere-Cap + Moving-Belay pullback + EMA)
   - [`src/polyglot/training/trainer.py#L1268-L1350`](../../src/polyglot/training/trainer.py#L1268-L1350) (`0.00`-bit `carnot_monitor` vs. passive `VAL` online eval loop)
   - [`src/polyglot/model/ffn.py#L21-L93`](../../src/polyglot/model/ffn.py#L21-L93) (`SwiGLUFFN` 3-matrix vs. `StandardFFN` `relu_sq` 2-matrix implementation)
   - [`scripts/tiebreak.py#L40-L129`](../../scripts/tiebreak.py#L40-L129) & [`scripts/tiebreak.py#L780-L855`](../../scripts/tiebreak.py#L780-L855) (CPU-only pre-import guard & batched Beam-4 regex grading)
   - [`configs/evergreen_carnot_v4_unvitrified.yaml#L87-L142`](../../configs/evergreen_carnot_v4_unvitrified.yaml#L87-L142), [`configs/flagship_carnot_v41_golden_250k.yaml#L106-L139`](../../configs/flagship_carnot_v41_golden_250k.yaml#L106-L139), [`configs/arch_relu_sq_49m_carnot_v3.yaml#L84-L137`](../../configs/arch_relu_sq_49m_carnot_v3.yaml#L84-L137), [`configs/arch_relu_sq_60m_carnot_v3.yaml#L104-L135`](../../configs/arch_relu_sq_60m_carnot_v3.yaml#L104-L135)

---

## 4. Concrete Adversarial Audit Tasks

Attack the mathematical formulations, regression diagnostics, statistical power, code fidelity, and six adversarial challenges in [`FINDINGS_AND_METHODOLOGY.md`](FINDINGS_AND_METHODOLOGY.md) (§7):

1. **Law 13 & Law 13b (`Tier-1` `P1`) — Physical Invariant, Nucleation Mechanics & Bilateral Vitrification (`Challenges 4 & 6A`)**:
   - Audit `_carnot_multipliers` ([`trainer.py#L749-L759`](../../src/polyglot/training/trainer.py#L749-L759)) and Section 2 of `outputs/01_*`: verify $C^0$ continuity at $c = 1.0$, verify the exact action integrals $(S_{\text{Muon}}, S_{\text{AdamW}}, S_\theta)$, and critique the sparse multi-epoch nucleation mechanism under Moving-Belay pullback ($\kappa = 0.06, \tau_{\text{ema}} = 667$).
   - Determine the true domain-general invariant (**Challenge 4**): raw $S_{\text{Muon}} = \int \eta_{\text{M}}\,dt$ vs. effective angular action $S_\theta = \int (\eta_{\text{M}}/\|W\|_F)\,dt$ vs. **post-Epoch-1 multi-epoch angular travel** $\Delta S_\theta(t > t_{\text{ep1}})$ paired with condensed terminal temperature ($\Delta\mathcal{L}_{\text{thermal}} \lesssim 0.015$) and fixed $N_{\text{circ}}$.
   - Audit **`PR-15` vs. `PR-11 @ 150k` (`Law 13b`, Challenge 6A)**: `PR-15` improved bulk `VAL` NLL by **`-0.0078` nats** (`1.3265` vs. `1.3343`, `TEST = 1.3143`), expanded 108-matrix Muon Mean Stable Rank by **`+2.88` (`54.23` vs. `51.35`, `FFNin +6.7`, `FFNdn +7.3`)**, and jumped **`+10.8 pp` on `COMMON/ATTESTED` Reasoning (`43.2%` vs. `32.4%`)**, while dipping **`-0.29` on `TEST` Beam-4 BLEU** (`37.25` vs. `37.54`) at `88.21 : 1` (`lr_adamw = 8.65e-6`, `S_AdamW = 35.41`, `Cone% = 29.2%` vs. `59.2%`). Evaluate whether AdamW lexical vitrification fully accounts for the `-0.29` BLEU dip (or if hotter live `lr_muon = 7.63e-4` contributes) and critically assess the pre-registered `10.18 : 1` Golden Corridor in `PR-17`.

2. **56-Probe Deep Tiebreaker Statistical Power, Post-Screening Validity & Regex Audit (`Challenge 5`)**:
   - Audit the statistical significance of `PR-15`'s `+8.0` to `+8.9 pp` overall jump (`+4.5` probes / `56`) and **`+10.8 pp` pure Reasoning jump (`+4.0` probes / `37`)** vs. the `19`-probe `Subword/Rare` sub-score (`5.26 pp`/probe). Confirm that `PR-15` (`7b44307`) was pre-registered *after* `configs/tiebreaker_probes.yaml` was frozen (`b8be73a`), and inspect probe rules for any regex false-negatives or scoring artifacts.

3. **3-Scale Chinchilla–Carnot `VARPRO` Surface (`Tier-2`) — Collinearity, Fixed-Corpus $\beta = 0.934$, & `1.2901` vs. `1.2742` Floor Reconciliation (`Challenges 1, 2 & 3`)**:
   - **Collinearity & Autocorrelation (`Challenge 1`)**: Examine the $5\times 5$ correlation matrix (`Corr(L_inf, A) = -0.9984`) and per-scale/LOO diagnostics in Section 3B–3D of `outputs/01_*`. State precisely what is rock-solid (`~1`-mnat scale-time separability across `40k..80k`, in-span interpolation, Marginal Effort Divergence crossover) vs. what requires wider scale coverage (`N > 120M`) or autocorrelation-robust block-bootstrap SEs.
   - **Physical Meaning of $\beta = 0.9340$ (`Challenge 2`)**: Audit the distinction between fixed-`11.11M`-pair multi-epoch Polyak–Ruppert + Carnot variance condensation ($t^{-0.934}$) and single-pass infinite-corpus Chinchilla data scaling ($D^{-0.28}$), plus why matched `15k..80k` gives $\beta_{60\text{M}} = 0.869 \approx \beta_{119\text{M}} = 0.862$ while full `15k..250k` `60.3M` gives $\beta = 0.957$.
   - **Reconciling `L_sat(60.3M) = 1.2901` With `neocortex_350k = 1.2742` & `PR-15` (`Challenge 3`)**: Decompose why `neocortex_350k` (`||W|| = 632.1`, `S_Muon = 1,480`) sits `-0.0159` nats *below* `1.2901` (and `PR-15` already runs `-0.0078` nats ahead of `PR-11` at `150k` inside `W ≤ 300`!), separating Law-13 kinetic vitrification from Law-12a sphere-cap radius (`W ≤ 300` vs. `632`) and $T^*$ calibration (`1.065` vs. `0.970`). Propose exact wording fixes for `ARCHITECTURE.md` §7.3.

4. **`SwiGLU → ReLU²` Direct Collapse (`PR-16`, `Tier-2`) & Prior-Art Positioning (`Challenge 6B`)**:
   - Audit `PR-16` (`49.30M` total / `40.91M` circuit, `96` Muon 2D matrices—noting the minor `84`-matrix comment typo in `arch_relu_sq_49m_carnot_v3.yaml#L8` & `RESEARCH_LOG.md#L294`): verify degree-2 homogeneity stability (`||W||/250.7 = 1.0137`), `+16.8%–18.0%` throughput speedup, and the dual iso-parameter comparison (`+0.0059` nats vs. `PR-11`-anchored `1.4229`, `-0.0004` nats at $T^*$; `+0.0021` nats vs. un-anchored `1.4267` surface).
   - Critique our prior-art boundaries against `Baity-Jesi et al. (2018)`, `Chang et al. (2024)`, `Tissue et al. (2024)`, `Polyak & Juditsky (1992)`, `Hoffmann et al. (2022)`, `Besiroglu et al. (2024)`, `Muennighoff et al. (2023)`, `Gadre et al. (2024)`, `Shazeer (2020)`, and `So et al. (2021)`, flagging any missing citations or camera-ready caveats.

5. **Wave-2 Resolution Audit (`PR-19`–`PR-42` in `FINDINGS_AND_METHODOLOGY.md` §7 & `outputs/05..12_*.txt`)**:
   - **Law 13c (`outputs/05_*`) & Law 8c (`outputs/09..12_*`)**: Critically evaluate whether causal SVD truncation (`k = 385..480` holding `100%` of `Neo_350k`'s `+30.4 pp` Tiebreaker edge, reconciling *LASER* `sharma2024truth` with *LLM-KICK* `jaiswal2024compressing`) and zero-dropout spectral de-blurring (`+22.6%–31.7%` `SRank` across `d ∈ {384, 512, 640}` + 5-regime inverse `GD_spikes` law `53.5 → 21.3` with zero `6.54`-epoch overfitting under `Homeo`) withstand adversarial scrutiny.
   - **Law 12d (`outputs/06_*`) & Law 14 / 14b (`outputs/08_*`)**: Verify projective singular-tail invariance (`< 0.04 pp` across `||W||_F ∈ [210, 422]`) alongside `K = 1, 2, 3` geometric Picard NLL contraction ($\rho = 0.255$), spontaneous Pass-3 `RMSNorm` damping (`0.871 → 1.015 → 0.960`), and `K* = 2` modal-BLEU/Tiebreaker Pareto optimality.
   - **Unified Synthesis `n = 3` Paired Super-Additivity ($t_2 = -46.33, p = 0.00047^*$), `+36.1%` $\alpha$ Steepening (`0.3245 → 0.4415`), & Solidified 3-Scale Trio (`outputs/07, 10, 11, 12_*`)**: Test how sensitive the `403`-point Unified `VARPRO` exponent shift ($\alpha: 0.3245 \to 0.4415$, `RMSE = 2.66` mnats) is to 3-bracket $(\mathcal{L}_\infty, \alpha)$ collinearity (e.g., evaluate fixed-$\mathcal{L}_\infty$ constrained fits!), and verify `PR-42` (`25.8M` `VAL = 1.4446 < 1.4504`), `PR-34` (`60.3M` defeating `118.7M` `PR-14` by `-35.7σ` & `+1.04` BLEU), and `PR-39` (`118.7M` `TEST(cal) = 1.1996`, `B4 = 39.42`).

---

## 5. Deliverable & Handoff Protocol

1. Write your structured, equation- and data-backed peer review—grading each claim (`CONFIRMED`, `CONFIRMED WITH REFINEMENT`, `OVERSTATED`, or `REFUTED`), resolving Challenges 1–6, and specifying exact camera-ready edits for `docs/OPTIMIZER_LAWS_AND_DYNAMICS.md`, `ARCHITECTURE.md`, `docs/RESEARCH_LOG.md`, and `paper/NOVELTY_AND_PRIOR_ART.md`—to:
   - `/home/th/src/polyglot/reviews/05_Law13_Vitrification_and_MultiScale_Saturation/REVIEW_NOTES.md` *(leave uncommitted in git)*.
2. **If running inside Antigravity**, notify the Orchestrator conversation via `send_message` (`Recipient: "9de72506-78f8-4195-a46a-28c60dfaf744"`) summarizing your key verdicts and recommended monograph refinements so `REVIEW_NOTES.md` can be committed verbatim.
