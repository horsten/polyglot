# Reviewer Handoff Specification — Critical Audit of Package `03_Crystal_Melting_and_Revival` (Companion Paper B Core — Part I)

## 1. Your Role & Mandate

You are an **independent, fresh-pair-of-eyes External Scientific Reviewer** auditing `/home/th/src/polyglot/reviews/03_Crystal_Melting_and_Revival/` alongside the active Orchestrator thread (`9de72506-78f8-4195-a46a-28c60dfaf744`).

Your mission is to conduct an **unvarnished, adversarial-yet-constructive mathematical, code-level, and empirical audit** of **Companion Paper B (Part I)**—covering Transverse Gauge-Shear ("Crystal Melting") forensics, memoryless $\mathcal{L}(\eta_{\text{muon}})$ thermal replay, the rectangular Tikhonov Block-Polar singular-value noise gate, the 200-digit `PE(32, FP64)` negative control, Laws 7–10 (`k = 64` SVD Core-Lock, `RMSNorm` homeostasis, $T^* = 1$ calibration, and Moving-Belay zero-spike revival `R1`–`R4` $\to$ `flagship_neocortex_350k`), and the **6 Open Ambiguities** flagged in [FINDINGS_AND_METHODOLOGY.md](FINDINGS_AND_METHODOLOGY.md#L152-L216).

Do **not** take summary tables or prose claims on trust: verify the algebraic proofs line-by-line against `src/polyglot/optim/muon.py` and `src/polyglot/training/trainer.py`, inspect the raw `checkpoints/*/metrics.jsonl` logs and `.pt` tensors, and record your complete findings in `/home/th/src/polyglot/reviews/03_Crystal_Melting_and_Revival/REVIEW_NOTES.md` (left **uncommitted**).

---

## 2. Mandatory Live-GPU, Shared-Workspace & Git Safety Rules

Because you share the live workstation `hal9001` and repository `/home/th/src/polyglot` with active training sessions, you **MUST** obey the following operational guardrails without exception:

1. **CHECK LIVE GPU UTILIZATION FIRST (`nvidia-smi` & `ps aux`)**:
   - Before running *any* Python or CLI command that might touch CUDA, run `nvidia-smi` and `ps aux | grep "polyglot"` to check which GPUs are actively training.
   - **If BOTH GPUs are busy training** (e.g., `evergreen_carnot_v3` on RTX 5090 and `evergreen_carnot_ls0_v3` on RTX 4090): you **MUST run all Python scripts strictly on CPU** by prefixing every command with `CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python ...`. **Never allocate a single megabyte of VRAM on an active training GPU and never interact with `tmux` sessions.**
   - **If one GPU is verified 100% idle (`0 MiB` training process in `nvidia-smi`)**, remember that `hal9001`'s **PCI bus order (`nvidia-smi`) and PyTorch `FASTEST_FIRST` CUDA order (`torch.cuda`) are INVERTED** ([AGENTS.md §1](../../AGENTS.md)):
     - **RTX 5090** (32 GB Blackwell) = `nvidia-smi` **Device `0`** = PyTorch **`cuda:1`** = `--device 5090` (`--device auto` resolves here — **NEVER pass `--device auto`!**).
     - **RTX 4090** (24 GB Ada) = `nvidia-smi` **Device `1`** = PyTorch **`cuda:0`** = `--device 4090` (or `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`).

2. **Git Read-Only & Filesystem Isolation**:
   - **Orchestrator (`9de72506-78f8-4195-a46a-28c60dfaf744`) is the sole git committer.** Run **NO state-mutating git commands** (`git add`, `git commit`, `git checkout`, `git stash`, `git reset`, `git restore`, `git clean` are strictly forbidden; read-only `git status`, `git log`, `git show`, `git diff` are encouraged).
   - Write temporary scripts or scratch calculations **only** inside your own conversation scratch directory (`<Your Artifact Directory Path>/scratch/`) and always pass `PYTHONDONTWRITEBYTECODE=1` so no `__pycache__` files dirty the working tree.
   - **Your sole repository write target** is **`/home/th/src/polyglot/reviews/03_Crystal_Melting_and_Revival/REVIEW_NOTES.md`** (leave it uncommitted).
   - **External Archive Note**: Local checkpoints (`checkpoints/<run>/{best.pt,latest.pt,config.yaml,metrics.jsonl,backfill_cache.json}`) live inside `/home/th/src/polyglot` (`BypassSandbox: false`). Historical `1,000`-step archived checkpoints live on the external 8 TB disk `/run/media/th/Library/scratch/polyglot/checkpoints/<run>/step_XXXXXX.pt` (`BypassSandbox: true` required for read-only inspection).

3. **Files to Read First**:
   - [AGENTS.md](../../AGENTS.md) (§1 Dual-GPU etiquette & §6 Pre-Registration / Review Protocol)
   - [reviews/03_Crystal_Melting_and_Revival/README.md](README.md) & [FINDINGS_AND_METHODOLOGY.md](FINDINGS_AND_METHODOLOGY.md)
   - [reviews/03_Crystal_Melting_and_Revival/outputs/01_verify_tikhonov_block_polar_and_pe.txt](outputs/01_verify_tikhonov_block_polar_and_pe.txt) & [outputs/02_audit_revival_trajectories_and_geometry.txt](outputs/02_audit_revival_trajectories_and_geometry.txt)
   - [docs/OPTIMIZER_LAWS_AND_DYNAMICS.md](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) (§5.1–5.9) & [docs/RESEARCH_LOG.md](../../docs/RESEARCH_LOG.md) (`PR-01`, `PR-02`)
   - [paper/NOVELTY_AND_PRIOR_ART.md](../../paper/NOVELTY_AND_PRIOR_ART.md) (Areas 1, 3, 5 & Paper B Blueprint)
   - [src/polyglot/optim/muon.py](../../src/polyglot/optim/muon.py), [src/polyglot/optim/scheduler.py](../../src/polyglot/optim/scheduler.py), and [src/polyglot/training/trainer.py](../../src/polyglot/training/trainer.py)

---

## 3. Concrete Audit Tasks (Mathematical, Code, & Empirical)

### Task 1 — Audit the Tikhonov Block-Polar Reduction & `PE(32, FP64)` Negative Control (`muon.py`)
1. Verify Proposition 1 in [FINDINGS_AND_METHODOLOGY.md](FINDINGS_AND_METHODOLOGY.md#L39-L97) against [src/polyglot/optim/muon.py](../../src/polyglot/optim/muon.py#L503-L525):
   - Confirm whether `polar([X_unit, tau * I_m])[:, :n]` equals $U\operatorname{diag}(\sigma_k/\sqrt{\sigma_k^2+\tau^2})V^\top$ (unscaled) while `muon.py` L522's `* scale_up` multiplies by $\sqrt{1+\tau^2}$ (`1.006085` at $g=2.5, m=512$) to normalize $f(\sigma=1) \equiv 1$, and check how `safety_factor = 1.01`, `transposed = M > N`, and `NorMuon` (`L867–885`) interact with `tikhonov_gate`.
   - Critique **Ambiguity 4 (Part 1)**: Because `x_unit = xf / (frob + 1e-12)` normalizes *before* gating, `[X_unit, τ I_m]` gates relative spectral concentration ($\|O_\tau\|_F \approx 7.99$ on pure Gaussian white noise regardless of whether $\|M_t\|_F = 10^0$ or $10^{-12}$). Compare the pros and cons of scale-invariant relative-spectrum gating vs. absolute-variance Wiener gating (`Wiener-Muon`, `Nguyen Dec 2026`).
2. Audit `compute_polar_express_schedule(..., prec=200)` and `probe_s2_pe32_fp64_60k` (`1.4910` vs. `1.4922`): does a `20k → 60k` `(1 - p)^2` precision test at `s2_quad_lr` (`lr → 0`) fully rule out BF16 roundoff during *post-200k* crystal revival, or are there any caveats?

### Task 2 — Audit Memoryless $\mathcal{L}(\eta_{\text{muon}})$ Replay & Transverse Gauge-Shear Forensics
1. Check `probe_tempered_resurrect_300k` vs. `flagship_tempered_200k`:
   - Is the `RMSE = 0.0044`-nat match to $\mathcal{L}_{200\text{k}}(s_{\text{orig}}(s))$ across `202k → 230k` genuinely a memoryless function of instantaneous $\eta_{\text{muon}}$, or could `coupled_lr(0.35)` weight-decay norm expansion (`||W||_F: 497.00 → 540.54`, `+8.76%`) + AdamW embedding shrinkage (`||E||_F: 265.87 → 252.63`, `-4.98%`) account for part of the loss elevation?
2. Attack **Ambiguity 3 (Exact Gauge Symmetry vs. Lossy Flat-Basin Drift)** & the **108-Muon vs. Legacy Filter Harmonization**:
   - Confirm the `state_dict` tied-alias explanation (`497.00 / 351.58 / 39.33°` pure 108-Muon vs. `623.20 / 387.58 / 35.44°–36.0°` with `encoder_embedding` + `decoder_embedding` included).
   - Test layer-by-layer on CPU (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `w_gate`, `w_up`, `w_down` across `W_199k` vs. `W_res230k` vs. `W_R4`): *which* specific matrix families rotated by `35°–45°`? Given RoPE non-commutativity on `Q/K` and `SiLU` scale-nonlinearity on `w_gate`, how much of `resurrect_300k`'s `39.33°` shift is true functional gauge symmetry vs. lossy representation drift (explaining why `W_res_soup` still sits at `1.4261`, `+0.0507` nats above `1.3754`)?

### Task 3 — Audit Laws 7–10, Code Mechanics in `trainer.py`, & Causal Attribution in `R4`
1. **Valley-Secant + `0`-LR Pre-Charge Mechanics (Ambiguity 4, Part 2)**:
   - Inspect [trainer.py L239–291](../../src/polyglot/training/trainer.py#L239-L291) and [L1183](../../src/polyglot/training/trainer.py#L1183) alongside [scheduler.py L87–101](../../src/polyglot/optim/scheduler.py#L87-L101). Verify what actually happens to `momentum_buffer` (seeded with `-(W_199k - W_190k)`), `second_momentum_buffer` (`NorMuon`), and `AdamW` `exp_avg`/`exp_avg_sq` during the `400` (`R4`) or `500` (`350k`) steps where `lr = 0.0`! Is there any unintended side effect or hidden benefit from `0.995^400 = 0.1347` retaining `13.5%` of the macroscopic `-(W_199k - W_190k)` vector?
2. **Laws 7, 8, & 9 (`R1`, `R2`, `R3`, `R4`, `350k`)**:
   - Verify `R2`'s in-situ `k = 64` SVD lock (`_project_svd_locked_grads` + `_apply_post_step_substrate_hooks`) and Law 8's `26/32` `RMSNorm` gain compensation.
   - Check **Ambiguity 6** (why ZPD-reweighted `R3` biased the two-point $\varepsilon^*(T^*=1) = 0.0385$ interpolation, leaving $T^* \approx 0.97$ on `flagship_neocortex_350k`), and run [scripts/03_full_crystal_soup_and_tstar_audit.py](scripts/03_full_crystal_soup_and_tstar_audit.py) (on CPU `--max-batches` if GPUs are busy, or `--device 4090` + `BypassSandbox: true` if RTX 4090 is verified idle) to cross-check $T^*$ and the `k`-sweep directly.
3. **Stacked-Confounds & Experimental Design for Camera-Ready Paper B (Ambiguities 1, 2, & 5)**:
   - Audit the Git commit chain `e3f6c3c..84be0c7` against `docs/RESEARCH_LOG.md` (`PR-01`, `PR-02`) and specify the exact append-only `[CLARIFICATION]` block needed in `RESEARCH_LOG.md` (`199k→224k`, `R2 = 1.3658/1.3659`, `TEST B4 BLEU` conventions).
   - Rank the **minimum, highest-ROI controlled ablations** needed to make Paper B unassailable against `Ibrahim et al. (2024)` / `EASGD` / `PACE` / `Wiener-Muon` reviewers (e.g., isolating passive EMA $\kappa = 0$ vs. active Moving-Belay $\kappa = 0.08$, matching `resurrect_300k` LR vs. `R4` LR, and domain-shift continual pretraining).

---

## 4. Deliverable & Optional Direct Handoff

1. Write your complete, candid review—including verified equations, layer-level CPU diagnostics, confirmed vs. overstated/refined claims, resolution of Ambiguities 1–6, and concrete Paper B ablation recommendations—to:
   - `/home/th/src/polyglot/reviews/03_Crystal_Melting_and_Revival/REVIEW_NOTES.md` *(leave uncommitted in git)*.
2. *(Optional if running as an agent with `send_message`)* Notify the Orchestrator thread directly:
   - `Recipient`: `"9de72506-78f8-4195-a46a-28c60dfaf744"`
   - `Message`: Summarize your verdict on Package `03_Crystal_Melting_and_Revival`, key mathematical/forensic refinements, and top recommended Paper B experiments so the Orchestrator can review and commit `REVIEW_NOTES.md` verbatim.
