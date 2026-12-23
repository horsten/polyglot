# Reviewer Handoff Specification — Adversarial Audit of Theorem 11a & Law 12 (Carnot Thermal-Gap Control)

## 1. Your Role & Mandate

You are an **independent, fresh-pair-of-eyes External Scientific Reviewer** auditing Review Package `02_Theorem11a_and_Law12_Carnot` (the theoretical and empirical core of **Flagship Paper A**: *Horizon-Free Transformer Pretraining via Carnot Thermal-Gap Control and Homeostatic Moving-Belay Consolidation*) in `/home/th/src/polyglot`.

Your mandate is to conduct a **rigorous, adversarial-yet-constructive mathematical, code-level, and empirical audit** of:
- **Tier-1 Claim A (`Theorem 11a`)**: The three physical obstructions to myopic endogenous step-size gating in Pre-Norm Transformers (moving-trajectory Hessian bounce $\|B_t\|_F^2 / v_t < 1$, flat-manifold Transformer gauge diffusion pinning cascaded weight-space shadow velocity $\mathcal{V}_t^2$ onto the Ornstein-Uhlenbeck contour floor, and live loss-slope thermo-acoustic instability).
- **Tier-1 Claim B (`Law 12b`)**: Closed-Loop Carnot Functional Thermal-Gap Control ($\Delta\mathcal{L}_{\text{thermal}}(k) = \mathcal{L}_{\text{val}}(W_k^{\text{live}}) - \mathcal{L}_{\text{val}}(\tilde{W}_k^{\text{shadow}})$, progress-scaled target $\Delta^*(k)$, asymmetric 1D Muon-then-AdamW condensation knee, overdamped linear stability, and pre-registered `PR-03`–`PR-08` results).
- **Linked Tier-2 Claims**: **Law 12a** (Homeostatic Dead-Zone Elastic Sphere-Cap WD + `PR-06` container-inertia tradeoff), **Law 10** (Moving-Belay Rayleigh permeability vs. `EASGD`/`PACE`/`Schedule-Free`), and **`PR-08` Double-Braking Elimination** (`label_smoothing = 0.0` under geometric $\beta_{\text{out}}$ bounding).

Do **not** take derivations, pre-registration summaries, or novelty claims on trust: verify the contour integrals, discrete recurrences, optimizer/trainer source code, Git commit timestamps, raw `checkpoints/*/metrics.jsonl` logs, and `best.pt` weight spectra yourself.

---

## 2. Mandatory Dual-GPU & Shared-Workspace Safety Rules

This package is designed to run either inside an Antigravity reviewer thread on `hal9001` or in a standalone external review session. If running on `hal9001` (`/home/th/src/polyglot`), obey these rules **without exception**:

1. **CHECK LIVE GPU PROCESSES FIRST — NEVER DISTURB ACTIVE TRAINING**:
   - Before touching **any** GPU, run a read-only check (`nvidia-smi` and `ps aux | grep "polyglot train"`).
   - Remember that on `hal9001`, **PCI bus order (`nvidia-smi`)** and **PyTorch `FASTEST_FIRST` enumeration (`torch.cuda`)** are **INVERTED**:
     | Physical GPU | `nvidia-smi` Index | PyTorch Device | `polyglot` `--device` | Safety Rule |
     | :--- | :---: | :---: | :---: | :--- |
     | **RTX 5090** (`32 GB` Blackwell) | `GPU 0` | `cuda:1` | `--device 5090` | **OFF-LIMITS whenever training is active on GPU 0!** |
     | **RTX 4090** (`24 GB` Ada) | `GPU 1` | `cuda:0` | `--device 4090` | **OFF-LIMITS whenever training is active on GPU 1!** |
   - **If BOTH GPUs are actively training** (e.g., `evergreen_carnot_v3` on RTX 5090 and `evergreen_carnot_ls0_v3` on RTX 4090): run **ALL** Python scripts strictly on CPU with **`CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python ...`** (and `--device cpu` where applicable). Never allocate even `1 MB` of VRAM on an active training GPU, and never touch `tmux` sessions.
   - **If one GPU is verified 100% idle** in `nvidia-smi`: you may run fast read-only `polyglot evaluate`, temperature-scaling sweeps, or [scripts/03_live_ou_and_thermal_surface_gpu.py](scripts/03_live_ou_and_thermal_surface_gpu.py) explicitly targeting **only** that idle GPU (`--device 4090` or `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`). Never pass `--device auto`.

2. **STRICT GIT READ-ONLY RULE & SINGLE OUTPUT TARGET**:
   - Run **NO state-changing git commands** (`git add`, `git commit`, `git checkout`, `git stash`, `git reset`, `git restore`, `git clean` are strictly forbidden). Read-only `git status`, `git log`, `git show <sha>`, and `git diff` are encouraged to verify `[PRE-REG]` timestamps!
   - Put any custom scratch scripts or temporary probes in your own conversation scratch directory (`<Your Artifact Directory Path>/scratch/`), and always invoke Python with `PYTHONDONTWRITEBYTECODE=1` so no `__pycache__` files dirty the workspace.
   - **Your sole repository write target** is:
     `/home/th/src/polyglot/reviews/02_Theorem11a_and_Law12_Carnot/REVIEW_NOTES.md` *(leave uncommitted in git)*.
   - **External Archive Note**: Local `checkpoints/<run>/{best.pt,config.yaml,metrics.jsonl}` live inside `/home/th/src/polyglot` (accessible with `BypassSandbox: false`). Historical archived `step_XXXXXX.pt` files live on external disk `/run/media/th/Library/scratch/polyglot/checkpoints/<run>/` (requiring `BypassSandbox: true` if accessed).

---

## 3. Reading Order

1. `/home/th/src/polyglot/AGENTS.md` (§1 Dual-GPU etiquette, §6 Pre-Registration & Peer Review Protocol)
2. `/home/th/src/polyglot/reviews/02_Theorem11a_and_Law12_Carnot/README.md` & [FINDINGS_AND_METHODOLOGY.md](FINDINGS_AND_METHODOLOGY.md) (derivations + 6 explicit open ambiguities)
3. `/home/th/src/polyglot/reviews/02_Theorem11a_and_Law12_Carnot/outputs/01_verify_theorem11a_math_and_ou.txt` & [outputs/02_audit_evergreen_telemetry_and_svd.txt](outputs/02_audit_evergreen_telemetry_and_svd.txt)
4. `/home/th/src/polyglot/docs/OPTIMIZER_LAWS_AND_DYNAMICS.md` (§6.1–6.5, lines 506–706) & `/home/th/src/polyglot/docs/RESEARCH_LOG.md` (`PR-03`–`PR-08`)
5. `/home/th/src/polyglot/paper/NOVELTY_AND_PRIOR_ART.md` (Areas 2, 3, 4, §3.7 Threats to Validity, and §4 Paper A Blueprint)
6. Source implementations:
   - `/home/th/src/polyglot/src/polyglot/training/trainer.py` (`_refresh_homeostatic_norms` L655–671, `_evaluate_val_nll_only` L672–700, `_step_carnot_controller` L701–739, `_apply_post_step_substrate_hooks` L1008–1070, eval/Carnot loop L1249–1348)
   - `/home/th/src/polyglot/src/polyglot/optim/muon.py` (`zeropower_via_polar_express` Tikhonov gate L503–525, `Muon.step` coherence gate L887–909, `set_lr_multiplier` L1138–1154)
   - `/home/th/src/polyglot/src/polyglot/optim/scheduler.py` (`inv_sqrt` & `is_decoupled_adamw` L58–134)

---

## 4. Concrete Adversarial Audit Tasks

Attack both the headline claims and the six ambiguities candidly laid out in [FINDINGS_AND_METHODOLOGY.md](FINDINGS_AND_METHODOLOGY.md#L156-L234):

1. **Mathematical Audit of Theorem 11a (`§2.1–2.2` & Ambiguity 1)**:
   - Check the moving-trajectory Hessian bounce derivation (`Part 1` of `01_verify_theorem11a_math_and_ou.py`): is $\lim_{t\to\infty}\frac{\mathbb{E}[b_t^2]}{\mathbb{E}[v_t]} = \frac{1-\mu^2}{1-\mu^2+\mu\alpha h} < 1$ exact for Heavy-Ball, how does Nesterov + Polar Express modify it, and could *any* simple baseline shift (e.g. centering SNR around `< 1` instead of `1.0`) rescue gradient-SNR gating, or do unknown local curvatures $h_i(t)$ make a universal threshold impossible?
   - Check the contour-integral derivation for cascaded shadow velocity $\mathcal{V}^2$ (`Part 2` & Ambiguity 1): verify the discrepancy between the monograph's fixed-point OU formula $\frac{1}{2(1 + \gamma_{\text{ou}}\tau_{\text{ema}})} = 0.3846$ and the 3-pole co-moving Moving-Belay formula $\mathcal{V}_{2\text{C}}^2 = \frac{1}{2 + 2\gamma_{\text{wd}}\tau_{\text{ema}} + \gamma_{\text{tether}}\tau_{\text{ema}}}$ (`0.4348` at $\gamma_{\text{wd}} = 0$; `0.4057` with `calibrate_neo_v2_5090.py`'s `wd = 0.022`). Verify every residue/factor of 2 and state clearly how §6.4 of `OPTIMIZER_LAWS_AND_DYNAMICS.md` should be amended for Paper A.

2. **Control-Theoretic & Validation-Hygiene Audit of Law 12b Carnot (`§2.4`, Ambiguities 2, 4 & 5)**:
   - Audit `Trainer._step_carnot_controller` (`trainer.py` L701–738) line-by-line against the equations in `OPTIMIZER_LAWS_AND_DYNAMICS.md` §6.5.2. Check boundary cases: negative early `thermal_gap = -0.1636 @ 1k` (secular EMA lag $\tau_{\text{lag}}|\dot{\mathcal{L}}|$ exceeding thermal cloud), `[0.80, 1.15]` slew-rate clamping, `3k` lookback window indexing, and `--resume` state restoration at `s = 120,000`.
   - Test linear and nonlinear stability: when $\Delta^*(k) = \Delta_{\min} + 3.5\,\Delta\mathcal{L}_{\text{prog}}(k)$ is *coupled* dynamically to $c_k$ across the 3-eval-step delay (`k-3 -> k`), can delay-induced oscillations occur, or does `gamma = 0.35` keep all closed-loop poles strictly inside the unit circle?
   - Critique **Anharmonic Curvature Bias** (Ambiguity 4): prove rigorously what order of Taylor expansion ($\nabla^2\mathcal{L}$ vs. $\nabla^3\mathcal{L}$ valley skewness vs. finite-$\tau_{\text{ema}}$ variance leakage $\frac{1-\beta}{1+\beta}\Delta\mathcal{L}_{\text{thermal}}$) accounts for open-loop `Arm E2`'s `+0.0306`-nat shadow-crystal penalty at `60k`!
   - Evaluate the **validation-set feedback leakage objection** (`120–250` scalar queries on `VAL`) and inspect the live `PR-07` `120k → 195k+` trajectory (`1.3533 @ 195k` vs. pre-registered `200k ≤ 1.335–1.348`, falsification gate `> 1.350 @ 200k`!): check the latest `checkpoints/evergreen_carnot_v3/metrics.jsonl` entries and grade `PR-07` with brutal honesty!

3. **Homeostatic Sphere-Cap (`Law 12a`), Stable-Rank Paradox, & Prior-Art Audit (`Ambiguity 3 & §5`)**:
   - Audit `02_audit_evergreen_telemetry_and_svd.py` Table 3: why do *all* Tikhonov-gated Moving-Belay runs (`E1=51.8`, `E2=54.2`, `E3_W520=55.1`, `E4=52.3`, `v1=55.5`) sit `~30` Stable-Rank points below un-gated `s5_fast_adamw` (`85.1`)? Verify on CPU using `best.pt` singular spectra (`svdvals` entropy, Marchenko-Pastur tail energy $\sigma_{128..512}$, and per-family `QK` vs. `FFNin` Frobenius share) whether `85.1 → 52` is predominantly healthy Tikhonov noise removal or genuine `QK` (`SRank = 29.9`) rank pinching under global `W ≤ 300`.
   - Assess whether our positioning against `Hyperball` (`arXiv:2606.16899`), `HyperP` (`arXiv:2603.28743`), `EASGD` (`2015`), `Schedule-Free` (`2024`), and `PACE` (`arXiv:2606.25086`) in `NOVELTY_AND_PRIOR_ART.md` would satisfy an adversarial NeurIPS/ICML Area Chair, or identify any overstated claims.

4. **Pre-Registration Audit (`PR-03`–`PR-08`) & `PR-08` Double-Braking / Calibration Check (`Ambiguity 6`)**:
   - Cross-check `git show 1c79d65`, `4d9a4a6`, `17dc5d5`, `0fcf8cc`, `6346b82` against `docs/RESEARCH_LOG.md` and `checkpoints/evergreen_*/metrics.jsonl` to verify zero HARKing.
   - Inspect the latest `checkpoints/evergreen_carnot_ls0_v3/metrics.jsonl` (`Arm E4`, `label_smoothing = 0.0`, already `1.3879 @ 60k` vs. `carnot_v3`'s `1.4198`!): compare online greedy `da_en_bleu` / `en_da_bleu` and `mastery_composite` between `E4` and `E1` across `20k → latest`, and—if a GPU is idle (or on a small CPU validation subset `200` pairs in `<15s`!)—measure post-hoc optimal logit temperature $T^*$ on `E4` (`best.pt`) vs. `E1` (`best.pt`) to separate true temperature-invariant representational gain from $T=1.0$ calibration alignment!

---

## 5. Deliverable & Reporting Protocol

1. Write your complete, structured review—covering (a) Executive Verdict on Paper A readiness, (b) Mathematical & Control-Theory Audit (confirmed theorems vs. required corrections/sharpenings), (c) Empirical & Pre-Registration Audit (`PR-03`–`PR-08`, including latest live `PR-07` & `PR-08` verdicts), (d) Resolution of Ambiguities 1–6, and (e) Highest-ROI Next Experiments for Camera-Ready Paper A—to:
   - `/home/th/src/polyglot/reviews/02_Theorem11a_and_Law12_Carnot/REVIEW_NOTES.md` *(leave uncommitted in git)*.
2. **If running as a subagent or peer thread inside Antigravity**, notify the Orchestrator thread directly via `send_message`:
   - `Recipient`: `"9de72506-78f8-4195-a46a-28c60dfaf744"`
   - `Message`: Concise summary of confirmed claims, mathematical/monograph corrections (e.g. 3-pole co-moving belay contour formula, third-order anharmonicity, `PR-07` `200k` status, `PR-08` $T^*$-adjusted gain), and recommended next experiments so the Orchestrator can review and commit `REVIEW_NOTES.md` verbatim.
