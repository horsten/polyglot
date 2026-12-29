# Reviewer Handoff Specification — Credit-Frugal Adversarial Cross-Model Audit of Causal LLM Wake-Consolidate Laws (`§6.14`, `Laws 12i–12k`), Lie-Trotter Picard Recursion (`Laws 14d–14f`, `Law 16`), & Container/Epistemic Dynamics (`PR-50`–`PR-88b`)

## 1. Your Role, Scope & Credit-Frugal Workflow (`AGENTS.md` §6.5)

You are an **independent, cross-model External Scientific Reviewer** conducting an adversarial mathematical, statistical, physical, systems, and prior-art audit of Review Package `06_Causal_LLM_Picard_and_Wake_Consolidate_Laws` in `/home/th/src/polyglot` (`HEAD = d3cab4f`, preparing Wave-3 flagship manuscript **Paper D**), reporting back to Orchestrator conversation `9de72506-78f8-4195-a46a-28c60dfaf744`.

To ensure **`> 85%` of your turn and token quota goes directly to deep mathematical, statistical, and methodological critique** rather than boilerplate checkpoint-loading scripts:
1. **All heavy checkpoint SVD audits, archived `4 GB` / `2 GB` full-state disjoint-window cosines + `10,000`-resample matrix-block bootstraps, `65,536`-token `Pass 1 → Pass 2` `ReLU²` X-Rays, CPU logit-lens prompt-echo traces, `VARPRO` / LORO sensitivity matrices, exact Wilcoxon/Binomial counterfactual tests, and `53 / 53` Git `[PRE-REG]` cross-checks are pre-computed in [`outputs/01_*.txt`](outputs/01_disjoint_window_ou_null_and_substrate_bifurcation.txt) through [`outputs/07_*.txt`](outputs/07_epistemic_self_exoneration_and_muon_counterfactual_calibration.txt)**.
2. **Verify live repository ground truth in 1 command (`~5–7` seconds strictly on CPU, zero GPU usage, zero `scipy`, zero repo writes; requires read access to `/run/media/th/Library/scratch` for symlinked `best.pt` archives [`AGENTS.md` §3])**:
   ```bash
   CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
     reviews/06_Causal_LLM_Picard_and_Wake_Consolidate_Laws/scripts/01_verify_causal_llm_picard_and_wake_consolidate_cpu.py
   ```
3. Read [`FINDINGS_AND_METHODOLOGY.md`](FINDINGS_AND_METHODOLOGY.md) alongside the `< 100`-line `HEAD` anchors below, attack all **seven explicit adversarial challenges**, and write your complete structured peer review to `/home/th/src/polyglot/reviews/06_Causal_LLM_Picard_and_Wake_Consolidate_Laws/REVIEW_NOTES.md` (uncommitted).

---

## 2. Mandatory Dual-GPU & Shared-Workspace Safety Rules (`hal9001`, `AGENTS.md` §6.5.3)

Obey these operational invariants **without exception**:

1. **STRICT CPU-ONLY EXECUTION & ORCHESTRATOR GPU BROKER PROTOCOL**:
   - The Orchestrator (`9de72506-78f8-4195-a46a-28c60dfaf744`) actively rotates autonomous training runs across **both** GPUs (`RTX 5090` running `PR-86` `196k → 360k` `11.8B`-token Gold marathon; `RTX 4090` running `PR-93` `184k → 196k` `235M d16` `M=1.0, E=1.0, N=0.0` `α ∈ {0, 0.5, 1.0}` dose-response test). To eliminate any risk of VRAM/compute interference or job-turnover race conditions, **NEVER execute any GPU/CUDA command directly** (even if a GPU briefly looks idle) and **NEVER touch `tmux`**.
   - Prefix **every** shell/Python command you execute directly with **`CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1`**. Never run full-shard (`VAL`) forward passes on CPU, and note that `.venv` uses pure `numpy` + `torch` (`scipy` is not installed).
   - **If you need ANY custom GPU probe, larger counterfactual token sweep, or forward evaluation not already in `outputs/01..07_*.txt`**: write your probe script to `<Your Artifact Directory Path>/scratch/`, **bundle all GPU tasks into a single message**, call `send_message` to Orchestrator **`9de72506-78f8-4195-a46a-28c60dfaf744`** requesting execution when a GPU slot opens, and **end your turn immediately** to await the Orchestrator's reply (reactive wakeup, zero polling).

2. **STRICT GIT READ-ONLY RULE & SINGLE WRITE TARGET**:
   - Run **NO state-changing Git commands** (`git add`, `git commit`, `git checkout`, `git switch`, `git stash`, `git reset`, `git restore`, `git clean` are strictly forbidden; read-only `git status`, `git log`, `git show <sha>`, `git diff` are welcome).
   - Never touch untracked `.pdf` files or modify any tracked repository source/doc file.
   - Put any temporary CPU helper scripts in `<Your Artifact Directory Path>/scratch/` with `PYTHONDONTWRITEBYTECODE=1`.
   - **Your sole repository write target** is:
     `/home/th/src/polyglot/reviews/06_Causal_LLM_Picard_and_Wake_Consolidate_Laws/REVIEW_NOTES.md` *(leave uncommitted in git)*.

---

## 3. Fast Reading Manifest (`< 100`-Line Anchors Verified at `HEAD = d3cab4f`)

1. **Package Synthesis & Pre-Computed CPU Audit Digests**:
   - [`README.md`](README.md) & [`FINDINGS_AND_METHODOLOGY.md`](FINDINGS_AND_METHODOLOGY.md) (derivations, code anchors, `PR-50..88b` pre-registration & falsification ledger, 4-tier prior-art boundaries, and **7 Adversarial Challenges**)
   - [`outputs/01_disjoint_window_ou_null_and_substrate_bifurcation.txt`](outputs/01_disjoint_window_ou_null_and_substrate_bifurcation.txt) through [`outputs/07_epistemic_self_exoneration_and_muon_counterfactual_calibration.txt`](outputs/07_epistemic_self_exoneration_and_muon_counterfactual_calibration.txt)
2. **Monograph, Architecture Docs, Pre-Registration Ledger & Novelty Triage**:
   - [`docs/OPTIMIZER_LAWS_AND_DYNAMICS.md#L880-L920`](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md#L880-L920) (§6.12: `Laws 12e–12i`, `Law 14c/14d`, `Law 16`, `Laws 13a/13b`)
   - [`docs/OPTIMIZER_LAWS_AND_DYNAMICS.md#L924-L966`](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md#L924-L966) (§6.13 Epistemic Self-Auditing & Counterfactual Influence + `PR-78..82` `Laws 14e/14f` & `PR-76` `5.90B` Gold)
   - [`docs/OPTIMIZER_LAWS_AND_DYNAMICS.md#L970-L1024`](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md#L970-L1024) (§6.14 Wake-Consolidate Condensation, Disjoint-Window Substrate Bifurcation, `PR-84..88b`, `Laws 12j/12k`)
   - [`ARCHITECTURE.md#L200-L284`](../../ARCHITECTURE.md#L200-L284) (§7.5–§8.3 Causal LLM Scaling, Looped Picard Geometry, & `Law 16` Aspect Saddle)
   - [`paper/NOVELTY_AND_PRIOR_ART.md#L180-L268`](../../paper/NOVELTY_AND_PRIOR_ART.md#L180-L268) & [`paper/NOVELTY_AND_PRIOR_ART.md#L271-L295`](../../paper/NOVELTY_AND_PRIOR_ART.md#L271-L295) (Paper D arc, `reviews/06` scope, Master Wave-3 4-Tier Matrix, Deep-Dives 1–3, & Threats-to-Validity Table)
   - [`docs/RESEARCH_LOG.md#L1128-L1215`](../../docs/RESEARCH_LOG.md#L1128-L1215), [`#L1498-L1596`](../../docs/RESEARCH_LOG.md#L1498-L1596), [`#L1716-L1808`](../../docs/RESEARCH_LOG.md#L1716-L1808), [`#L1827-L1904`](../../docs/RESEARCH_LOG.md#L1827-L1904), [`#L1908-L1979`](../../docs/RESEARCH_LOG.md#L1908-L1979)
3. **Exact Source Code & Test Implementations (`< 100` Lines Each)**:
   - [`src/polyglot/model/causal.py#L65-L111`](../../src/polyglot/model/causal.py#L65-L111), [`#L113-L202`](../../src/polyglot/model/causal.py#L113-L202), [`#L238-L299`](../../src/polyglot/model/causal.py#L238-L299), [`#L665-L759`](../../src/polyglot/model/causal.py#L665-L759) (`CausalLayer.forward_ffn_only`, untied `loop_norms`/`ffn_loop_norms`, per-pass KV cache slots, `loop_gain_profile`)
   - [`src/polyglot/llm/trainer.py#L278-L336`](../../src/polyglot/llm/trainer.py#L278-L336), [`#L405-L454`](../../src/polyglot/llm/trainer.py#L405-L454), [`#L529-L581`](../../src/polyglot/llm/trainer.py#L529-L581), [`#L1018-L1098`](../../src/polyglot/llm/trainer.py#L1018-L1098), [`#L1099-L1195`](../../src/polyglot/llm/trainer.py#L1099-L1195), [`#L1197-L1261`](../../src/polyglot/llm/trainer.py#L1197-L1261), [`#L2145-L2208`](../../src/polyglot/llm/trainer.py#L2145-L2208) (`0-ULP` resume, `Law 12e` caps, 4-list EMA substrate routing, Carnot controller, Moving-Belay + `ema_action_sync_power`, post-Carnot `_apply_punctuated_belay_condensation`)
   - [`src/polyglot/llm/config.py#L33-L100`](../../src/polyglot/llm/config.py#L33-L100) & [`#L335-L430`](../../src/polyglot/llm/config.py#L335-L430) (distractor-guarded Canary v2 & `LLMTrainingConfig` validation)
   - [`src/polyglot/llm/eval.py#L138-L219`](../../src/polyglot/llm/eval.py#L138-L219) & [`#L464-L499`](../../src/polyglot/llm/eval.py#L464-L499) (golden-section `T*` fit & RoPE-`0` `<|bos|>` left-crop sink preservation)
   - [`src/polyglot/llm/epistemic.py#L53-L148`](../../src/polyglot/llm/epistemic.py#L53-L148) & [`#L163-L258`](../../src/polyglot/llm/epistemic.py#L163-L258) (`EpistemicScoreboard` `2^{23}`-slot direct-mapped GPU table)
   - [`src/polyglot/llm/data.py#L195-L285`](../../src/polyglot/llm/data.py#L195-L285) & [`#L650-L692`](../../src/polyglot/llm/data.py#L650-L692) (`_BestFitDocBuffer` state bytes & 4-slot `cuda.Event` pinned H2D staging ring)
   - [`src/polyglot/optim/muon.py#L473-L526`](../../src/polyglot/optim/muon.py#L473-L526) (`zeropower_via_polar_express` `[X_unit, τI]` Tikhonov rank damping)
   - [`tests/test_llm_bit_exact_resume.py#L99-L143`](../../tests/test_llm_bit_exact_resume.py#L99-L143) (`0-ULP` `torch.equal` checkpoint parity test)

---

## 4. Concrete Adversarial Audit Tasks

Critically evaluate every equation, statistical test, code path, and novelty claim across Pillars A, B, and C (see §6 of [`FINDINGS_AND_METHODOLOGY.md`](FINDINGS_AND_METHODOLOGY.md) for full details):

1. **Pillar A (`Tier 1` + Linked `Tier 2` `Laws 12i, 12j, 12k`) — Stochastic Overlap Calculus, Law-8 Sub-Norm Anatomy, Multi-Hop `ReLU²` Bifurcation, & Cross-Scale `PR-87b` Mid-Ramp `CORE` Trough (`Challenges 1, 2, & 3`)**:
   - **Stochastic Calculus & Monograph `#L981` Audit (`Challenge 1`)**: Check our derivation in [`outputs/01_*`](outputs/01_disjoint_window_ou_null_and_substrate_bifurcation.txt) showing that `OPTIMIZER_LAWS_AND_DYNAMICS.md#L981`'s `+0.423` expression omitted the pre-$t_1$ stationary lag-covariance cross-term $+\frac{1}{2}e^{-u}(1-e^{-u})$, and that the exact stationary zero-drift Brownian expectation at $u = 2.428$ is **`+0.5236` (discrete `+0.5238`)**—which `embed` matches (`+0.517`) while `ALL_MUON` (`+0.486` on `d16`, `+0.456` on `d12`) falls *below* `+0.5238`! Verify the `10,000`-resample matrix-block bootstraps (`96/96 < 0` on `d16`, `72/72 < 0` on `d12`) and recommend the exact camera-ready equation update for `#L981`.
   - **Sub-Norm Anatomical Split (`final_norm.weight` `+0.996/+0.997` vs. `inner_loop_norms` `-0.130/-0.122`, `Challenge 1B`)**: Critique Section 5 of `outputs/01_*`, which reveals that **`final_norm.weight` (Law 8's non-scale-invariant output inverse-temperature servo) carries `81.0%–87.2%` of squared 1D norm displacement at $\cos = +0.996..+0.998$**, whereas internal scale-invariant `inner_loop_norms` actually mean-revert (`-0.122..-0.130`)! Does this imply `belay_snap_norm_alpha = 0.0` works specifically by protecting `final_norm.weight` (and Coda norms), and should Paper D distinguish readout norms from internal scale-invariant `loop_norms`?
   - **Selective Multi-Hop `ReLU²` Bifurcation, `Law 12m` `2 × 2` `(Muon × Embed)` ANOVA (`PR-84b/91/92/85b`), & Concurrent 2026 Prior Art (`Challenge 2`)**: Audit `outputs/02_*` across the complete `2 × 2` `(α_M ∈ {0, 0.5}) × (α_E ∈ {0, 0.5})` factorial at `α_N = 0.0` (`ΔS_M ∈ [2.381, 2.395]`): at `190k`, `Δ_Muon = -0.010` mnat (`PR-91`), `Δ_Embed = -0.120` mnat (`PR-92`), and **`I_{M×E} = -0.760` mnats (`85.4%` of `-0.890`-mnat total = `6.85×` sum-of-parts!)**, while at `196k` `Muon` drives `CORE` (`PR-91 = 0.1875 > GPT-2 355M` vs. `PR-92 = 0.1838` [`0/4` evals `> 0.1849`]) and `Embed` quenches `32,768`-vocab tail perplexity (`PR-92 = 0.82083` vs. `PR-91 = 0.82103`) so `(0.5, 0.5, 0.0)` wins `#1` on both (`0.82069 bpb`, `0.1888 CORE`; live `PR-93` tests `M=1.0, E=1.0, N=0.0`). Verify positioning against `Hare & Tortoise` (`lee2024slow`), `PACE` (`au2026training`), `AMUSE` (`kim2026amuse`), and `SF-NorMuon` (`apte2026anytime`).
   - **Cross-Scale `110.15M d12 K* = 3` 3-Arm Triangle (`PR-87a/88a` vs. `PR-89` vs. `PR-87b/88b`) & `Law 12j` 4-Point DOF (`Challenge 3`)**: Across `60k → 72k`, `PR-87b → PR-88b` (`gap_min = 0.0075` + `1k` pulses) beat Control `PR-87a → PR-88a` (`gap_min = 0.015, snap = 0`) on `val_loss` at every step (`0.87537 vs 0.87640 bpb`, `-3.42` / `-3.38` mnats at `1.91×` action efficiency), yet falsified `72k` `CORE` (`0.1457 < 0.1528`, `{66k..72k}` mean `0.14450 vs 0.14698`). Single-variable deconfounder **`PR-89`** (`gap_min = 0.015` un-throttled, `ΔS_M = 4.704` vs. `4.751` + `2k` `M=0.5/E=0.5/N=0`) beat Control on `val_loss` (`0.87619 bpb`, `-0.73` mnat `1.05M` / `-0.71` mnat `2.10M`), replicated `5/5` post-pulse sawtooth accelerations, AND **recovered `99%` of `{66k..72k}` mean `CORE` (`0.14450 → 0.14695`, beating Control at `3/4` checkpoints `66k, 68k, 70k`!) and `BoolQ` (`-0.2421 → -0.1895`)** (`6/10 CONFIRMED, 4/10 FALSIFIED`). Evaluate our unified dimensionless scoping of `Law 12k` ($\Xi = \Delta\mathcal{L}_{\min}/P_{1\text{k}} \in [16, 22]$: un-clamping $\Xi > 30$ boosts both `val_bpb` and `CORE` as on `d16 @ 184k..231k`, whereas supercooling $\Xi < 10$ trades `-25` mean `CORE` pts for `-3.4` mnats sharper perplexity), and assess `Law 12j`'s $n = 4$ regression (`r = +0.9705, p = 0.0295`).

2. **Pillar B (`Tier 1` `Laws 14d, 14e` + Linked `Tier 2` `Laws 14f, 16`) — Lie-Trotter Subspace Transport, Nonlinear Polar-Express Rank Invariance vs. `Xiao & Li (2026)`, & `BoolQ` Prompt-Echo Isolation (`Challenges 4 & 5`)**:
   - **`Law 14d` & `Law 14e` (`Challenge 4`)**: Audit `causal.py#L65-L111` & `#L238-L299` and `outputs/03_*`. Is "Lie-Trotter operator splitting" mathematically precise when `(Attn_1, FFN_1, ..., Attn_m, FFN_m)` is a spatial composition of distinct non-autonomous blocks repeated $K$ times (rather than $e^{t(A+B)}$ of two constant operators), or is **interleaved contextual frame transport / gauge alignment between shared-weight FFN evaluations** a sharper mathematical formulation? On `Law 14e`, rigorously evaluate *why* `Xiao & Li (2026)`'s linear shared-Gram rank-pruning theorem fails on `PR-75 / PR-73 / PR-79` (`SRank = 100.75 / 101.02 / 100.42` of `768`): untied per-pass `RMSNorm` + RoPE attention transport + degree-2 `ReLU²` nonlinearity + rank-pure (`tikhonov_gate = 0`) Polar-Express `msign` orthogonalization!
   - **`Law 14f` `BoolQ` Isolation vs. General Capability (`Challenge 5`)**: Inspect `outputs/04_*`. On `235M d16`, `PR-82` (`K=3, 44L_eff`) **improved** `val_bpb` (`-16.8` mnats) AND **improved 21-task-ex-`BoolQ` `CORE` (`0.1517 → 0.1628`)** while `BoolQ` alone collapsed (`-0.084 → -0.347`) via post-Coda prompt-entity echo (`51.3% → 68.9%`). Ensure `OPTIMIZER_LAWS_AND_DYNAMICS.md` and Paper D frame `Law 14f` cleanly around **(a) 0-shot binary label-word prompt-echo vulnerability** and **(b) strict iso-GPU wall-clock sub-optimality**, without overclaiming general reasoning degradation at $L_{\text{eff}} > 36$.

3. **Pillar C (`Tier 2` Linked Laws) — `Law 12g`, `Law 13b` `Kaplan Eq. 1.5` & `3`-Scale DOF Hygiene, & `§6.13.4` Counterfactual Sample Size (`Challenges 6 & 7`)**:
   - **`Law 12g` & `ReLU² > SwiGLU`**: Verify `muon.py#L473-L526` and `outputs/05_*` (`||O||_F` & `SRank(O)` collapse as a function of singular decay exponent $\gamma$, reconciling NMT revival protection vs. from-scratch open-domain LLM starvation).
   - **`Law 13b` (`Challenge 6`)**: Audit `outputs/06_*` — verify the exact algebraic equivalence to `Kaplan et al. (2020)` Eq. (1.5) at $E_\infty = 0$, the `E_inf ∈ {0, 1.75, 1.90, 2.05}` + LORO/LOSO variation ($p \in [1.70, 2.56]$ across `3` width brackets), and the `+25`-mnat `PR-76` (`180k`) `Law 12h` extrapolation offset. Confirm that `PR-73` vs. `PR-70` iso-LR/iso-action `+45.6%` NLL divergence stands as the primary model-free `Tier-2` result.
   - **`§6.13` Epistemic Self-Exoneration & `n = 16` Counterfactual Power (`Challenge 7`)**: Audit `epistemic.py` and `outputs/07_*`. Verify that in `Bucket 1A` (`n = 16`), mean `NorMuon` influence is significantly negative (`-0.1357`, $p_{\text{bs}} = 0.0145^*$, exact Wilcoxon $p = 0.0507$) while binary sign count (`11/16`, exact binomial $p = 0.2101$) is underpowered at $n = 16$ and `Bucket 1C` (`5/12` helping, $p_{\text{bs}} = 0.4915$, exact Wilcoxon $p = 0.6221$) is noisy—specifying what sample size ($n \ge 100$ via Orchestrator GPU broker) or scope calibration is needed before naming a formal theorem in Paper D.

---

## 5. Deliverable & Handoff Protocol

1. Write your complete, equation- and data-backed adversarial peer review—grading each `Tier-1` and `Tier-2` claim (`CONFIRMED`, `CONFIRMED WITH REFINEMENT`, `OVERSTATED`, or `REFUTED`), resolving Challenges 1–7, and specifying exact camera-ready edits for `docs/OPTIMIZER_LAWS_AND_DYNAMICS.md`, `ARCHITECTURE.md`, `paper/NOVELTY_AND_PRIOR_ART.md`, and Paper D—to:
   - `/home/th/src/polyglot/reviews/06_Causal_LLM_Picard_and_Wake_Consolidate_Laws/REVIEW_NOTES.md` *(leave uncommitted in git)*.
2. Notify Orchestrator conversation **`9de72506-78f8-4195-a46a-28c60dfaf744`** via `send_message` (`Recipient: "9de72506-78f8-4195-a46a-28c60dfaf744"`) summarizing your verdicts, mathematical refinements, and any prioritized follow-up probes so `REVIEW_NOTES.md` can be integrated cleanly.
