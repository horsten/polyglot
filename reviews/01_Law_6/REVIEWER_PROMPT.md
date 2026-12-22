# Reviewer Handoff Specification — Critical Audit of Law 6 & Next-Run Strategy

## 1. Your Role & Mandate

You are an **independent, fresh-pair-of-eyes Scientific Reviewer** running in parallel with the Orchestrator thread (`9de72506-78f8-4195-a46a-28c60dfaf744`) on `/home/th/src/polyglot`.

Your task is to conduct a **rigorous, adversarial-yet-constructive mathematical and empirical review** of our newly formulated **Law 6** (curve-shape dynamics across Muon/AdamW LR & weight-decay schedules, root causes of `wsd_hybrid`'s post-knee flattening vs. `flagship_tempered_120k`'s `1.4061` record, and whether launching `configs/flagship_linear_tempered_120k.yaml` next is optimal), write your full critique to `/home/th/src/polyglot/reviews/01_Law_6/REVIEW_NOTES.md` (uncommitted), and **send your findings directly back to the Orchestrator (`9de72506-78f8-4195-a46a-28c60dfaf744`) via the `send_message` tool**.

Do **not** take summaries or fitted $R^2$ numbers on trust: check the actual optimizer code, raw `checkpoints/*/metrics.jsonl` logs, and actual model checkpoints on the free **RTX 4090**.

---

## 2. Shared-Workspace Git & Dual-GPU Safety Rules (MANDATORY)

Because you and the Orchestrator share the live filesystem `/home/th/src/polyglot` and dual-GPU workstation `hal9001`, follow these rules strictly:

1. **Read First**:
   - `/home/th/src/polyglot/AGENTS.md` (hardware layout, archive paths, dataset rules)
   - `/home/th/src/polyglot/reviews/01_Law_6/FINDINGS_AND_METHODOLOGY.md` (derivation trail + 6 explicit ambiguities)
   - `/home/th/src/polyglot/docs/OPTIMIZER_LAWS_AND_DYNAMICS.md` (especially Section 2, Law 5, Law 6, Section 4.2/4.5, and Section 5 at commit `cd17742` / `HEAD`)
   - `/home/th/src/polyglot/src/polyglot/optim/muon.py` and `/home/th/src/polyglot/src/polyglot/optim/scheduler.py`
   - `/home/th/src/polyglot/reviews/01_Law_6/scripts/` and `/home/th/src/polyglot/reviews/01_Law_6/outputs/`

2. **Dual-GPU Isolation — RTX 4090 Is Free, RTX 5090 Is Off-Limits**:
   - On `hal9001`, `nvidia-smi` PCI order and PyTorch `FASTEST_FIRST` CUDA order are **inverted**:
     - **RTX 5090** (`nvidia-smi` Device `0` = PyTorch **`cuda:1`** = `--device 5090`): **ACTIVELY TRAINING `flagship_hybrid_200k` — NEVER TOUCH `cuda:1`, `--device 5090`, or `--device auto`!**
     - **RTX 4090** (`nvidia-smi` Device `1` = PyTorch **`cuda:0`** = `--device 4090`, 24 GB Ada): **100% IDLE & FREE FOR YOU TO USE** for checkpoint SVD/norm audits, logit probes, validation/test evaluations, or short micro-experiments!
   - Always resolve your device via `polyglot.hardware.resolve_device("4090")` (`cuda:0`), pass `--device 4090` to CLI commands, or prefix standalone scripts with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`.

3. **Git & Filesystem Ownership (No Collisions)**:
   - **Orchestrator (`9de72506-78f8-4195-a46a-28c60dfaf744`) is the sole git committer.** Run **NO state-changing git commands** (`git add`, `commit`, `checkout`, `stash`, `reset`, `restore`, `clean` are strictly forbidden; read-only `git status`, `git log`, `git show`, `git diff` are welcome).
   - **Put all scratch scripts, modified ODE fits, and temporary outputs in your own conversation scratch directory** (`<Your Artifact Directory Path>/scratch/`), and invoke Python with `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python ...` (and `pytest -p no:cacheprovider` if running tests) so no cache files dirty the repo.
   - **Your sole repository write target** is **`/home/th/src/polyglot/reviews/01_Law_6/REVIEW_NOTES.md`**. Leave it **uncommitted**; when finished, call `send_message` to `9de72506-78f8-4195-a46a-28c60dfaf744` and the Orchestrator will commit `reviews/01_Law_6/REVIEW_NOTES.md` verbatim on its own commit.
   - **External Archive Access Note**: Local `checkpoints/<run_name>/{best.pt,latest.pt,config.yaml,metrics.jsonl,backfill_cache.json}` are inside `/home/th/src/polyglot` and accessible inside the standard terminal sandbox (`BypassSandbox: false`). Historical `1,000`-step archived checkpoints live at `/run/media/th/Library/scratch/polyglot/checkpoints/<run_name>/step_XXXXXX.pt` (outside the workspace), so commands reading `/run/media/th/Library/...` require `BypassSandbox: true`.

---

## 3. Core Audit Questions to Investigate

Attack the claims from first principles and empirical data—especially the six tensions candidly flagged in [FINDINGS_AND_METHODOLOGY.md](FINDINGS_AND_METHODOLOGY.md#L98-L169):

1. **Radial Recurrence, Momentum Autocorrelation, and Longitudinal $\|W_t\|_F$ Tracking (`Law 6.1` & Ambiguity 3)**:
   - Verify the exact update equations in `src/polyglot/optim/muon.py` (`zeropower_via_polar_express`, `NorMuon`, `compute_muon_lr_scale("spectral")`, `set_lr_multiplier`).
   - In `muon.py`, single-step Frobenius displacement for `FFNin` (`1792 × 512`) has $C_0 = \sqrt{3.5}\sqrt{512} = 42.332$, whereas matching terminal $\|W_T\|_F$ via $R_{t+1}^2 = (1 - \eta_t\lambda_t)^2 R_t^2 + \eta_t^2 C_{\text{eff}}^2$ requires $C_{\text{eff}} \approx 240 = 5.67\,C_0$ (attributed to $\mu = 0.95$ momentum / gradient autocorrelation $\rho_{\text{eff}} \approx 0.94$).
   - **Empirical check**: Sample intermediate archived checkpoints (`step_*.pt` in `/run/media/th/Library/scratch/polyglot/checkpoints/` across e.g. `flagship_tempered_120k`, `flagship_synth_120k`, `flagship_hybrid_200k`, `s2_quad_lr`) on the RTX 4090! Does $\|W_t\|_F$ actually track $240 \cdot r_t$ *throughout the interior of training* (`4k → 120k`), or does gradient-weight alignment $\langle W_t, -O_t\rangle$ vary systematically across training phases and schedules? And what is the true physical angular step scale (`C_0` single-step vs. `C_eff` coherent sweep)?

2. **Root Cause of `wsd_hybrid` Post-Knee Flattening (`Law 5.4` & `Law 6.2–6.3`, Ambiguities 1, 2 & 5)**:
   - Why did `flagship_hybrid_120k` and `flagship_hybrid_200k` slow to `~ -0.0073` NLL / `5k` after `50k`? Separate four competing explanations using the data:
     - **(H1) Reversible Thermal Quench + Slow Odometer Accumulation**: Notice `03_two_state_coupled_regression.py` fits `tempered_120k`, `hybrid_120k`, and `hybrid_200k` (all `282` checkpoints `10k..129k`) to `RMSE = 0.0088` NLL (`0.0061` on `hybrid_200k`!) using *only* $\ln(\int_0^t \eta\,ds)$, $\ln t$, and instantaneous $\Delta\mathcal{L}_{\text{thermal}}(\eta_t)$—with **zero** permanent early-quench damage term! Under H1, `hybrid_200k` wasn't permanently damaged by leaving `Hot` early; it merely cashed in `71%` of its reversible quench before `50k` and is now paying for having a small Phase-2 $\eta_t$ (`m ≤ 0.22`), slowly accumulating $\int\eta\,ds$! Check what H1 predicts at `s = 200,000` vs. what actually happens when a schedule starves early `Hot/Mid` rotation.
     - **(H2) Cascaded Macro-Subspace Starvation (`Law 6.3` / Model B)**: Leaving `Hot (> 1.15°)` after only `0.35` epochs (`302–346` rad) froze upstream subspaces prematurely, permanently capping downstream modes.
     - **(H3) Shared-Multiplier Post-Knee AdamW Starvation (Ambiguity 2)**: Because `set_lr_multiplier` multiplies *both* `muon_lr` and `adamw_lr`, dropping to `m_k = 0.22` throttled `adamw_lr` to `≤ 3.3e-4` for `75%` of the run—explaining why `flagship_hybrid_200k` has lagging `tok_emb` norm (`242.8`) and record compensatory `dec_norm_γ = 2.291` ($\beta_{\text{out}} = 4.33$)!
     - **(H4) Corpus Epoch-1 Boundary Aliasing (`38,226` steps/epoch, Ambiguity 5)**.

3. **Statistical & Dynamical Critique of the Global ODEs (`04_zipf_langevin_odes.py`) and Sum Rule (`Law 6.3`, Ambiguity 4)**:
   - Audit `Model A` vs. `Model B` in `04_zipf_langevin_odes.py`: why does `Model B` improve Endgame (`>= 30k`) RMSE (`0.0198` vs. `0.0235`) while degrading Leave-One-Run-Out Endpoint RMSE (`0.0605` vs. `0.0378`, under-predicting `s0`/`d2z`/`wsd50` by `-0.05` to `-0.09` NLL)?
   - Test whether endgame-weighted fitting, explicit AdamW/Muon separation, or a cleaner low-parameter differential model resolves the LORO-CV discrepancy.
   - Evaluate whether the **Cooling-Exponent Sum Rule** ($q_{\text{LR}} + q_{\text{WD}} \approx 1.65\text{–}1.95$) is mathematically well-posed given the `0.35` affine floor in `coupled_lr(0.35)` ($\lambda(p) = \lambda_0[0.35 + 0.65(1 - p)^{q_{\text{LR}}}]$), or propose a sharper formulation.

4. **Sub-Surface Pragmatic Claims & Decision on Next RTX 4090 Run (`flagship_linear_tempered_120k`)**:
   - Check the linguistic evidence (`"hen"`, `"sagde jo"`, `"vel"`, 32-probe 5-Axis Mastery) comparing `flagship_tempered_120k` (`1.4061`, `81.5%`) vs. `flagship_synth_120k` (`1.4126`, `80.0%`).
   - Give a concrete, actionable verdict on **what we should run next on the idle RTX 4090**:
     - Should we launch `configs/flagship_linear_tempered_120k.yaml` ($q_{\text{LR}} = 1.00$) as planned to bracket $q_{\text{LR}}^*$ against `flagship_tempered_120k` ($q_{\text{LR}} = 1.50$)?
     - Or does your review uncover a stronger/more decisive experiment (e.g., decoupling `adamw_lr` schedule from `muon_lr` schedule, testing $q_{\text{LR}} \approx 1.20$, or adjusting `muon_wd_min_ratio`), and what exact falsifiable `val_nll` range do you predict?

---

## 4. Deliverable & Direct Handoff Protocol

1. Write your structured review—with concrete equations, empirical tables from your own checks, confirmed claims, refuted/overstated claims, resolved root causes, and your recommended next-run action—to:
   - `/home/th/src/polyglot/reviews/01_Law_6/REVIEW_NOTES.md` *(leave uncommitted in git)*.
2. Immediately notify the Orchestrator conversation directly using the `send_message` tool:
   - `Recipient`: `"9de72506-78f8-4195-a46a-28c60dfaf744"`
   - `Message`: Summarize your key findings (confirmed vs. disputed/refined points in `OPTIMIZER_LAWS_AND_DYNAMICS.md`, root-cause verdict on `wsd_hybrid`, and recommendation for `flagship_linear_tempered_120k` vs. alternatives) and ask the Orchestrator to review and commit `reviews/01_Law_6/REVIEW_NOTES.md` verbatim.
