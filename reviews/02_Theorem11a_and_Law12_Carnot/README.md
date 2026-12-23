# Review Package `02_Theorem11a_and_Law12_Carnot` — Obstructions to Myopic Step-Size Gating & Closed-Loop Carnot Thermal-Gap Control

This directory contains the complete, self-contained external peer-review dossier, step-by-step mathematical derivations, reproducible CPU & GPU verification scripts, captured baseline outputs, pre-registration audit trail (`PR-03` through `PR-08`), prior-art comparisons, and **6 candid methodological ambiguities** for the core claims of **Flagship Paper A** in [docs/OPTIMIZER_LAWS_AND_DYNAMICS.md](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) (§6.1–6.5), [docs/RESEARCH_LOG.md](../../docs/RESEARCH_LOG.md), and [paper/NOVELTY_AND_PRIOR_ART.md](../../paper/NOVELTY_AND_PRIOR_ART.md) (`HEAD = 1e2ec38`).

---

## Claims Matrix Covered in This Package

| Tier | Claim / Law | Monograph & Code Anchor | Summary of Claim & Pre-Registered Empirical Evidence |
| :---: | :--- | :--- | :--- |
| **Tier 1 (Claim A)** | **Theorem 11a** — *Three Physical Obstructions to Myopic Endogenous Step-Size Gating* | [OPTIMIZER_LAWS_AND_DYNAMICS.md](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md#L509-L590), [muon.py](../../src/polyglot/optim/muon.py#L887-L909) | **(1)** Moving-trajectory Hessian bounce induces negative step-to-step gradient autocorrelation, clamping $\|B_t\|_F^2 / v_t \in [0.695, 0.916] < 1$ (self-falsification of `Law 11 v1.0`). **(2)** Zero-curvature Pre-Norm Transformer gauge diffusion pins cascaded weight-space shadow velocity $\mathcal{V}_t^2 = \|\tilde{W}_t - \tilde{W}_t^{\text{slow}}\|_F^2 / \|W_t - \tilde{W}_t\|_F^2$ onto the Ornstein-Uhlenbeck contour floor (`0.3846` point-OU / `0.4057` unified 3-pole belay vs. `0.3955 @ 60k → 0.4058 @ 350k`). **(3)** Live loss-slope $-d\mathcal{L}(W_t)/dt$ feedback excites thermo-acoustic limit cycles because reversible thermal cloud height satisfies $\partial\mathcal{L}_{\text{thermal}}/\partial\eta > 0$. |
| **Tier 1 (Claim B)** | **Law 12b** — *Closed-Loop Carnot Functional Thermal-Gap Controller* | [OPTIMIZER_LAWS_AND_DYNAMICS.md](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md#L620-L706), [trainer.py](../../src/polyglot/training/trainer.py#L672-L739) | Drives a single 1D state $c_k$ from the gauge-invariant functional free-energy gap $\Delta\mathcal{L}_{\text{thermal}}(k) = \mathcal{L}_{\text{val}}(W_k^{\text{live}}) - \mathcal{L}_{\text{val}}(\tilde{W}_k^{\text{shadow}})$ toward progress-scaled $\Delta^*(k) = \operatorname{clamp}(0.006 + 3.5\,\Delta\mathcal{L}_{\text{prog}}(k), 0.006, 0.080)$ with overdamped exponent $\gamma = 0.35$ ($\lambda_{\text{ctrl}} = 1 - 0.35p \in (0, 1)$) along the asymmetric 1D knee $m_{\text{muon}}(c) = \min(1, 0.22c)$, $m_{\text{adamw}}(c) = \min(1, c)$. Eliminates `v2`'s `s = 34,000` crossover (`PR-04`), delivers **`-0.0306` nats isolated closed-loop gain** at `60k` (`Arm E1` `1.4198` vs. open-loop `Arm E2` `1.4504`, `PR-05`), sweeps `s5_fast_adamw` on `60k` held-out `TEST` Beam-4 BLEU (`36.59 / 36.69`), and beats `200k` quenched flagships at `120k` (`1.3752`, `40%` less compute). |
| **Linked Tier 2** | **Law 12a** — *Homeostatic Dead-Zone Elastic Sphere-Cap WD* | [trainer.py](../../src/polyglot/training/trainer.py#L655-L671), [trainer.py](../../src/polyglot/training/trainer.py#L1039-L1049) | $\lambda_{\text{eff}}(t) = g_{\text{wd}}\max(0, \|W_t\|_F/R_{\text{target}} - 1)$ enforces **identically zero origin WD** inside the target ball (`W ≤ 300`, `E ≤ 320`) vs. hard-projection `Hyperball` / `HyperP` (`2026`), paired with `PR-06` (`Arm E3`, `W ≤ 520`) establishing the Stable-Rank (`+3.4` to `+7` pts) vs. rotational-inertia (`1.74×` slower $\Delta\theta$, `+0.0277` nats slower at `28k`) tradeoff. |
| **Linked Tier 2** | **Law 10** — *Hippocampus–Neocortex Moving-Belay Permeability* | [OPTIMIZER_LAWS_AND_DYNAMICS.md](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md#L473-L484), [trainer.py](../../src/polyglot/training/trainer.py#L1050-L1070) | Coupled LR-scaled pullback $-\eta_t\kappa(W_t - \tilde{W}_t)$ toward an FP32 EMA shadow crystal ($\beta = 0.9985$) acts as a high-pass transverse gauge filter with Rayleigh secular downhill permeability $(1 + \eta_t\kappa\tau_{\text{ema}})^{-1} \in [80.6\%, 98.9\%]$, preserving Nesterov + Polar Express + NorMuon geometry while furnishing the condensed reference state for Law 12b (contrasted against `EASGD` `2015`, `Schedule-Free` `2024`, and `PACE` `June 2026`). |
| **Linked Tier 2** | **`PR-08` Double-Braking Elimination** (+ `Law 3` $\beta_{\text{out}}$ Bound) | [RESEARCH_LOG.md](../../docs/RESEARCH_LOG.md#L99-L103), [evergreen_carnot_ls0_v3.yaml](../../configs/evergreen_carnot_ls0_v3.yaml) | Removing uniform label smoothing (`label_smoothing: 0.0` vs. `0.0385` in `Arm E1`) under `Homeo E ≤ 320` + Carnot cooling widens its proper `T = 1.0` `VAL` NLL lead monotonically (`-0.0123 @ 5k → -0.0295 @ 46k → -0.0319 @ 60k`, hitting **`1.3879 @ 60k`** vs. `carnot_v3`'s `1.4198`), halves tied-embedding common-mode cone energy (`64.8% → 32.4%`), and bounds raw $\beta_{\text{out}} = 3.25 < 3.60$ geometrically while sharpening cone-subtracted $\beta_{\text{semantic}}$ (`2.11 → 2.67`). |

---

## Directory Layout

| Path | Role |
| :--- | :--- |
| [FINDINGS_AND_METHODOLOGY.md](FINDINGS_AND_METHODOLOGY.md) | Complete mathematical derivations (checking every contour integral, finite-$T$ discrete recurrence, and stability eigenvalue), exact source-code line anchors, `PR-03..PR-08` pre-registration vs. outcome audit table, prior-art delta analysis, and **6 candid Open Ambiguities / Adversarial Challenges**. |
| [REVIEWER_PROMPT.md](REVIEWER_PROMPT.md) | Self-contained external reviewer handoff prompt, live dual-GPU safety protocol (`nvidia-smi` check, `hal9001` inverted PCI vs. PyTorch `FASTEST_FIRST` order, `--device cpu` fallback), read-only git rules, and sharp mathematical + code + telemetry audit tasks. |
| `REVIEW_NOTES.md` *(created by Reviewer, uncommitted)* | Sole repository write target for the independent Reviewer session. |
| [scripts/01_verify_theorem11a_math_and_ou.py](scripts/01_verify_theorem11a_math_and_ou.py) | Pure-CPU (`<4s`) mathematical & SDE verification: finite-$t$ unbiasedness and closed-form quadratic Hessian-bounce ratio $\frac{1-\mu^2}{1-\mu^2+\mu\alpha h} < 1$; numerical frequency quadrature vs. exact 2-pole (`0.3846`) and 3-pole (`0.4057`) Ornstein-Uhlenbeck / Moving-Belay contour integrals + 6-state discrete $T=800$ Lyapunov covariance matrix; `32D curved + 96D flat-gauge` SDE simulation; empirical Carnot stability eigenvalues $\lambda_{\text{ctrl}} = 1 - 0.35p$. |
| [scripts/02_audit_evergreen_telemetry_and_svd.py](scripts/02_audit_evergreen_telemetry_and_svd.py) | Pure-CPU by default (`--device cpu`, `~7s` total across 9 `best.pt` checkpoints via batched 8-dim block-QR subspace SVD; `--exact-svd` for full `torch.linalg.svdvals`): audits `metrics.jsonl` trajectories across `PR-03..PR-08`, verifies `Trainer._step_carnot_controller` manifold & knee invariants, audits Homeostatic WD engagement, and measures 108-matrix Frobenius norms, Spectral Norms, per-family Stable Ranks, tied-embedding `Cone%`, `RMSNorm` gains, $\beta_{\text{out}}$, and $\beta_{\text{semantic}}$. |
| [scripts/03_live_ou_and_thermal_surface_gpu.py](scripts/03_live_ou_and_thermal_surface_gpu.py) | Parameterized `--device {4090,5090}` live GPU reproduction of the `800`-step Cascaded Shadow Velocity $\mathcal{V}^2$ calibration across 5 checkpoints (`--mode ou`) and the `20`-point `300`-step live-vs-shadow functional thermal-gap surface (`--mode thermal`). **Run ONLY when the target GPU is verified idle.** |
| [outputs/01_verify_theorem11a_math_and_ou.txt](outputs/01_verify_theorem11a_math_and_ou.txt) | Captured CPU stdout of `scripts/01_verify_theorem11a_math_and_ou.py`. |
| [outputs/02_audit_evergreen_telemetry_and_svd.txt](outputs/02_audit_evergreen_telemetry_and_svd.txt) | Captured CPU stdout of `scripts/02_audit_evergreen_telemetry_and_svd.py --device cpu`. |

---

## Reproducing All Verifications Read-Only

### 1. Instant Pure-CPU Verification (`~10s` Total — Safe Anytime, Even While Both GPUs Are Training)

```bash
# Always pass CUDA_VISIBLE_DEVICES="" so zero CUDA context / VRAM is allocated on busy GPUs:
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  reviews/02_Theorem11a_and_Law12_Carnot/scripts/01_verify_theorem11a_math_and_ou.py

CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  reviews/02_Theorem11a_and_Law12_Carnot/scripts/02_audit_evergreen_telemetry_and_svd.py --device cpu
```

### 2. Optional Live GPU Probes (Run **ONLY** After Verifying Target GPU Is Idle!)

Before running any GPU command on `hal9001`, **always** check `nvidia-smi` and `ps aux | grep "polyglot train"` (remembering that `nvidia-smi` GPU `0` = RTX 5090 = PyTorch `cuda:1` = `--device 5090`, whereas `nvidia-smi` GPU `1` = RTX 4090 = PyTorch `cuda:0` = `--device 4090`):

```bash
# ONLY when RTX 4090 (nvidia-smi Device 1 / PyTorch cuda:0) has NO active training process:
# Note: accessing archived step_XXXXXX.pt files in /run/media/th/Library/scratch/... requires BypassSandbox=true
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  reviews/02_Theorem11a_and_Law12_Carnot/scripts/03_live_ou_and_thermal_surface_gpu.py \
  --device 4090 --mode both
```
