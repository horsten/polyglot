# Reviewer Handoff Specification — Credit-Frugal Adversarial Audit of Theorem 11a & Law 12 (Carnot Control, `PR-03`–`PR-12`)

## 1. Your Role, Scope & Credit-Frugal Workflow (`AGENTS.md` §6.5)

You are an **independent, cross-model External Scientific Reviewer** conducting an adversarial mathematical, control-theoretic, and empirical audit of Review Package `02_Theorem11a_and_Law12_Carnot` (the core of **Flagship Paper A** in `/home/th/src/polyglot` at `HEAD = e25fdb6`).

To ensure **`> 85%` of your turn/token budget goes to deep mathematical, physical, and methodological critique** rather than boilerplate data-loading toil:
1. **All heavy audits are pre-computed and committed/staged in `outputs/*.txt`**:
   - [outputs/01_verify_theorem11a_math_and_ou.txt](outputs/01_verify_theorem11a_math_and_ou.txt) — AR(2) Hessian-bounce theorem, 2-pole (`0.3846`) vs. 3-pole (`0.40568`) James–Nichols–Phillips contour integrals, 6-state $T=800$ discrete Lyapunov matrix, `32D curved + 96D flat-gauge` SDE simulation, and empirical Carnot eigenvalues.
   - [outputs/02_audit_evergreen_telemetry_and_svd.txt](outputs/02_audit_evergreen_telemetry_and_svd.txt) — Git `[PRE-REG]` SHA timestamps (`PR-03..PR-12`), milestone `VAL` NLL trajectories & integrated plastic action ($S_{\text{Muon}}, S_{\text{AdamW}}$), `0.00`-bit `train_monitor` (`1,024`-pair) paired-gap invariance, cached Beam-4 32-Probe Mastery, post-hoc $T^*$ + `1,951`-pair `TEST` Beam-4 + 56-Probe Tiebreaker ledger, and 13-checkpoint FP32 `best.pt` SVD / `Cone%` / `decoder_norm` geometry.
2. **Verify ground truth in 1 command (`< 4` seconds on CPU, zero GPU usage)**:
   ```bash
   CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 bash -c '
     .venv/bin/python reviews/02_Theorem11a_and_Law12_Carnot/scripts/01_verify_theorem11a_math_and_ou.py &
     .venv/bin/python reviews/02_Theorem11a_and_Law12_Carnot/scripts/02_audit_evergreen_telemetry_and_svd.py --device cpu &
     wait
   '
   ```

---

## 2. Mandatory Dual-GPU & Shared-Workspace Safety Rules

If running live on `hal9001` (`/home/th/src/polyglot`), obey these rules **without exception**:

1. **LIVE GPU SAFETY CHECK — ASSUME BOTH GPUs ARE BUSY UNLESS VERIFIED IDLE**:
   - Before touching **any** GPU, inspect `nvidia-smi` and `ps aux | grep "polyglot train"`.
   - On `hal9001`, **PCI bus order (`nvidia-smi`)** and **PyTorch `FASTEST_FIRST` order (`torch.cuda`)** are **INVERTED**:
     | Physical GPU | `nvidia-smi` Index | PyTorch Device | `polyglot` `--device` | Safety Rule |
     | :--- | :---: | :---: | :---: | :--- |
     | **RTX 5090** (`32 GB` Blackwell) | `GPU 0` | `cuda:1` | `--device 5090` | **OFF-LIMITS whenever training is active on GPU 0!** |
     | **RTX 4090** (`24 GB` Ada) | `GPU 1` | `cuda:0` | `--device 4090` | **OFF-LIMITS whenever training is active on GPU 1!** |
   - **Whenever both GPUs are actively training** (e.g., `PR-15` on RTX 5090 and `PR-16` on RTX 4090): prefix **every** Python invocation with **`CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1`** (and `--device cpu`). Never allocate even `1 MB` of VRAM on an active training GPU, never run full-split `TEST` forward passes on CPU, and never touch `tmux`.
   - Only if `nvidia-smi` shows a GPU 100% idle (`0` compute processes) may you run optional GPU probes explicitly targeting that idle device (`--device 4090`); never pass `--device auto`.

2. **STRICT GIT READ-ONLY RULE & SINGLE WRITE TARGET**:
   - Run **NO state-changing git commands** (`git add`, `git commit`, `git checkout`, `git stash`, `git reset`, `git restore`, `git clean` are forbidden; read-only `git status`, `git log`, `git show <sha>`, `git diff` are welcome).
   - Put any custom scratch scripts in your own conversation scratch folder (`<Your Artifact Directory Path>/scratch/`) with `PYTHONDONTWRITEBYTECODE=1`.
   - **Your sole repository write target** is:
     `/home/th/src/polyglot/reviews/02_Theorem11a_and_Law12_Carnot/REVIEW_NOTES.md` *(leave uncommitted in git)*.

---

## 3. Fast Reading Manifest (`< 100`-Line Anchors at `HEAD = e25fdb6`)

1. **Package Dossier & Pre-Computed Digests**:
   - [reviews/02_Theorem11a_and_Law12_Carnot/FINDINGS_AND_METHODOLOGY.md](FINDINGS_AND_METHODOLOGY.md) (derivations, `PR-03..PR-12` table, 6 Theoretical Challenges)
   - [outputs/01_verify_theorem11a_math_and_ou.txt](outputs/01_verify_theorem11a_math_and_ou.txt) & [outputs/02_audit_evergreen_telemetry_and_svd.txt](outputs/02_audit_evergreen_telemetry_and_svd.txt)
2. **Monograph, Pre-Registration Ledger & Prior Art**:
   - [docs/OPTIMIZER_LAWS_AND_DYNAMICS.md#L509-L590](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md#L509-L590) (`Law 11` post-mortem & `Theorem 11a`), [#L650-L731](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md#L650-L731) (`Law 12` & `PR-05..12` synthesis), & [#L733-L765](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md#L733-L765) (`Law 13` boundary)
   - [docs/RESEARCH_LOG.md#L88-L162](../../docs/RESEARCH_LOG.md#L88-L162), [#L164-L212](../../docs/RESEARCH_LOG.md#L164-L212), & [#L246-L262](../../docs/RESEARCH_LOG.md#L246-L262) (`PR-07` through `PR-12` immutable `[PRE-REG]` and `[OUTCOME]` blocks)
   - [paper/NOVELTY_AND_PRIOR_ART.md#L37-L94](../../paper/NOVELTY_AND_PRIOR_ART.md#L37-L94) & [#L132-L154](../../paper/NOVELTY_AND_PRIOR_ART.md#L132-L154) (Areas 2–4, Threats to Validity, Paper A Blueprint)
3. **Exact Source Implementations (`< 100` lines each)**:
   - [src/polyglot/config.py#L625-L709](../../src/polyglot/config.py#L625-L709) (`TrainingConfig` Homeostatic, Carnot, & `carnot_monitor_pairs` validation)
   - [src/polyglot/data/collator.py#L227-L290](../../src/polyglot/data/collator.py#L227-L290) (`LengthBucketBatchSampler` `allowed_indices` masking)
   - [src/polyglot/training/trainer.py#L175-L268](../../src/polyglot/training/trainer.py#L175-L268) (`seed + 7919` disjoint `train_monitor` split & `--resume` Carnot restoration)
   - [src/polyglot/training/trainer.py#L698-L748](../../src/polyglot/training/trainer.py#L698-L748) & [#L749-L799](../../src/polyglot/training/trainer.py#L749-L799) (`_refresh_homeostatic_norms`, `_evaluate_split_nll_only`, `_carnot_multipliers`, `_step_carnot_controller`)
   - [src/polyglot/training/trainer.py#L1099-L1148](../../src/polyglot/training/trainer.py#L1099-L1148) (`_apply_post_step_substrate_hooks` & `_shadow_weights_context`)
   - [src/polyglot/training/trainer.py#L1268-L1350](../../src/polyglot/training/trainer.py#L1268-L1350) (sync-amortized norm logging & `0.00`-bit `carnot_monitor` vs. `VAL` eval loop)
   - [src/polyglot/optim/muon.py#L503-L525](../../src/polyglot/optim/muon.py#L503-L525) & [#L887-L909](../../src/polyglot/optim/muon.py#L887-L909) (Tikhonov block-polar gate & Law 11 SNR gate)

---

## 4. Concrete Adversarial Audit Tasks

Attack the mathematical proofs, code fidelity, pre-registration integrity, and the six theoretical challenges in [FINDINGS_AND_METHODOLOGY.md#L121-L158](FINDINGS_AND_METHODOLOGY.md#L121-L158):

1. **Mathematical Audit of Theorem 11a (`§2.1–2.2` & Challenge 1)**:
   - Verify the AR(2) Yule–Walker derivation of $\lim_{t\to\infty}\frac{\mathbb{E}[b_t^2]}{\mathbb{E}[v_t]} = \frac{1-\mu^2}{1-\mu^2+\mu\alpha h} < 1$ and $\mathbb{E}[b_{t-1}g_t] = -\frac{h^2\mathbb{E}[w^2]}{1+\mu} < 0$. Could *any* universal scalar baseline shift `< 1` rescue gradient-SNR gating, or do heterogeneous unknown Hessian eigenvalues $h_i(t)$ make a fixed baseline ill-posed?
   - Verify every residue and constant in the **Unified 3-Pole Master Contour Law** $\mathcal{V}_{2\text{C}}^2 = \frac{1}{2 + 2\gamma_{\text{wd}}\tau_{\text{ema}} + \gamma_{\text{tether}}\tau_{\text{ema}}}$ (`0.40568` vs. live `350k` `0.4058`, and `0.4348` for zero-WD Homeostatic Moving-Belay) vs. the monograph's §6.4 2-pole Point-OU formula (`0.3846`). Confirm the exact physical origin of the factor-of-2 asymmetry (center-of-mass gauge diffusion) and explain how `Polar Express(8)` + `NorMuon` whitens $\mu = 0.97$ temporal correlation (`0.4509 → 0.4058`).

2. **Control-Theoretic & `0.00`-Bit `train_monitor` Audit of Law 12b (`§2.3, §3` & Challenges 2 & 4)**:
   - Audit `trainer.py` (`L175–197`, `L618–644`, `L749–799`, `L1309–1350`) and `collator.py` (`L227–290`): verify that `carnot_monitor_pairs: 1024` leaks **strictly zero gradient steps and zero `VAL` bits** into `c_k`. Explain why paired differences cancel `-0.117` to `-0.122` nats of domain offset down to **`0.00089`–`0.00190` nats median error** (`Section 3A` of `outputs/02_*`), and explain why `PR-10` sat `+0.0083` nats warmer than `VAL`-driven `PR-08` at `60k` while *winning* `TEST` Beam-4 BLEU by `+0.58` (`36.92` vs. `36.34`).
   - Test closed-loop stability when $\Delta^*(k) = 0.006 + 3.5\,\Delta\mathcal{L}_{\text{prog}}(k)$ is dynamically coupled to $c_k$ across the 3-eval-step lookback (`k-3 -> k`), and evaluate whether explicit secular-lag compensation ($\Delta\mathcal{L}_{\text{measured}} + \frac{\tau_{\text{ema}}}{1000}\Delta\mathcal{L}_{\text{prog}}$) is algebraically absorbed into `carnot_progress_scale` (`3.5 → 2.83`).
   - Rigorously derive what order of loss-landscape nonlinearity ($\nabla^3\mathcal{L}$ valley skewness vs. softmax Jensen convexity vs. $\frac{1-\beta}{1+\beta}\Delta\mathcal{L}_{\text{thermal}}$ residual variance) generates open-loop `Arm E2`'s `+0.0306`-nat shadow-crystal penalty at `60k`, and assess the boundary between `Law 12b` (`PR-07/09/11` winning bulk NLL `1.3154` & `+6.7%` 5-Axis Mastery on solidification) and `Law 13` ($S_{\text{Muon}} = 188.2$ Phase-2 2D circuit vitrification under linear `knee = 0.22`).

3. **Theoretical Audit of the `PR-12` vs. `PR-11` Moving-Belay Duality & `Law 12a` Stable Rank (`Challenges 3 & 5`)**:
   - Analyze the opposite-sign split in `PR-12` (`pull = 0.0`) vs. `PR-11` (`pull = 0.06`) at `60k`: `pull = 0.0` wins teacher-forced `VAL`/`TEST` NLL by **`-0.0044` nats** (`1.3842` vs. `1.3886`), while `pull = 0.06` wins `TEST` Beam-4 BLEU in both directions (**`+0.24` mean BLEU**) and wins attested 56-probe Reasoning by **`+9.5 pp` (`23.0%` vs. `13.5%`)**. Test the Lie-group / orthogonal gauge chord-averaging hypothesis ($\mathbb{E}[Q_0 e^{\Omega_t}]\mathbb{E}[e^{-\Omega_t} K_0^\top] = Q_0(I - \operatorname{Var}(\Omega) + \dots)K_0^\top$) mathematically: can un-tethered gauge diffusion shrink sharp multi-hop attention circuits while leaving bulk unigram/bigram entropy slightly lower via `5%` extra secular travel?
   - Audit `Section 4` of `outputs/02_*` on Muon Stable Rank (`51.5–55.7` across all Tikhonov-gated Moving-Belay runs, including `W ≤ 520` `PR-06 = 55.29`, vs. `85.8` on un-gated `s5_fast_adamw`): confirm whether `~30` rank points are Marchenko-Pastur noise removal and whether `QK` (`SRank = 29–30`) is mildly pinched by `FFNin`'s share of global `W ≤ 300`.

4. **Law-8 `decoder_norm` MLE Gauge Cancellation (`PR-11` $T^*$ Falsification), Prior Art, & Paper A Camera-Ready Bar (`Challenge 6`)**:
   - Audit `PR-11`'s preserved falsification (`Homeo E: 320 → 300` left $T^* = 1.0655$ invariant as un-decayed `decoder_norm` expanded `1.191 → 1.291 → 2.104`): prove exact readout gauge cancellation under `wd = 0` on `decoder_norm.weight`, and explain mathematically why $T^*_{\text{train}} = 1.000$ under `ls = 0.0` maps to $T^*_{\text{val/test}} \approx 1.063$ (`+0.0066` nat calibration gap).
   - Critique our prior-art positioning against `PACE` (`arXiv:2606.25086`), `Hyperball` (`arXiv:2606.16899`), `HyperP` (`arXiv:2603.28743`), `Schedule-Free`, `BEMA`, `Anytime Pretraining`, `Yaida`, `SASA`, and `Git Re-Basin`, flagging any remaining blind spots or mandatory baselines (`seed = 43` replicates, external `60k` baselines, `124M` causal LM transfer) for an unassailable NeurIPS/ICML Paper A submission.

---

## 5. Deliverable & Handoff Protocol

1. Write your structured peer review—covering (a) Executive Area-Chair Verdict on Paper A, (b) Mathematical & Control-Theory Audit (Theorem 11a 3-pole contour law, AR(2) bounce, Carnot stability, anharmonicity order), (c) Audit of `PR-03`–`PR-12` & Resolution of Challenges 1–6 (especially `PR-10` `0-VAL` invariance, `PR-11` `decoder_norm` gauge servo, and `PR-12` chord-averaging duality), and (d) Prioritized Camera-Ready Action Items—to:
   - `/home/th/src/polyglot/reviews/02_Theorem11a_and_Law12_Carnot/REVIEW_NOTES.md` *(leave uncommitted in git)*.
2. **If running inside Antigravity**, notify the Orchestrator thread via `send_message` (`Recipient: "9de72506-78f8-4195-a46a-28c60dfaf744"`) summarizing your key findings and monograph edits so `REVIEW_NOTES.md` can be committed verbatim.
