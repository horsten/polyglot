# Review Package `03_Crystal_Melting_and_Revival` — Transverse Gauge-Shear Forensics & Zero-Spike Post-Annealing Revival

This directory contains the complete, self-contained external peer-review dossier, mathematical derivations, production code cross-references, reproducible diagnostic scripts, captured CPU verification outputs, candid methodological ambiguities, and reviewer handoff specification for **Companion Paper B (Core — Part I)**: *Transverse Gauge Shear ("Crystal Melting") and Zero-Spike Post-Annealing Revival in Hybrid Muon-AdamW Transformers* ([docs/OPTIMIZER_LAWS_AND_DYNAMICS.md](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) §5.1–5.9; [docs/RESEARCH_LOG.md](../../docs/RESEARCH_LOG.md) `PR-01`, `PR-02`; [paper/NOVELTY_AND_PRIOR_ART.md](../../paper/NOVELTY_AND_PRIOR_ART.md) Areas 1, 3, 5 & Paper B Blueprint).

---

## 1. Claims Matrix Covered by Package `03`

| Claim Tier & ID | Core Claim | Anchoring Runs & Code | Primary Verification Script & Captured Output |
| :--- | :--- | :--- | :--- |
| **Tier-1 (Claim 1A)** | **Memoryless $\mathcal{L}(\eta_{\text{muon}})$ Thermal Replay**: Naive re-warming of an annealed (`lr → 0`) Hybrid Muon-AdamW checkpoint forgets prior condensation and jumps directly back onto the parent run's historical $\mathcal{L}(\eta_{\text{muon}})$ envelope (`202k–230k` `RMSE = 0.0044` nats; `213k: 1.5098` vs. `1.5101`; `220k: 1.4899` vs. `1.4994`; `230k: 1.4752` vs. blind pre-registered `1.4735` / exact interp `1.4740`). | `flagship_tempered_200k`, `probe_tempered_resurrect_300k` ([scheduler.py](../../src/polyglot/optim/scheduler.py#L87-L101)) | [scripts/02_audit_revival_trajectories_and_geometry.py](scripts/02_audit_revival_trajectories_and_geometry.py) → [outputs/02_audit_revival_trajectories_and_geometry.txt](outputs/02_audit_revival_trajectories_and_geometry.txt) (§2) |
| **Tier-1 (Claim 1B)** | **`98.7%–99.5%` (`39.3°` Pure-Muon / `36.0°` Legacy) Transverse Gauge-Shear Proof**: Un-gated `Polar Express` amplifies zero-mean minibatch hiss into a `351.6`-unit pure-Muon (`387.6`-unit legacy) step whose `98.71%–99.48%` squared energy diffuses orthogonally to valley descent (`cos = +0.1018` single, `+0.072` soup vs. `180k→199k`; `+0.1137` vs. `199k→224k`), creating a `+0.1804`-nat plastic SVD core-tail barrier while deflating tied embeddings `||E||_F` by `-4.98%`. | `probe_tempered_resurrect_300k` vs. `flagship_tempered_200k` | [scripts/02_audit_revival_trajectories_and_geometry.py](scripts/02_audit_revival_trajectories_and_geometry.py) (§4–5) & [scripts/03_full_crystal_soup_and_tstar_audit.py](scripts/03_full_crystal_soup_and_tstar_audit.py) (Part 3) |
| **Tier-1 (Claim 1C)** | **Zero-Spike Composable Post-Annealing Condensation (`PR-01`, `PR-02`)**: Combining Valley-Secant extrapolation (`+0.15`), `400/500`-step `0`-LR gradient pre-charging, Tikhonov Block-Polar noise gating, proper-scoring calibration, and FP32 Moving-Belay consolidation lowers `VAL` NLL on **Step 1** (`1.3754 → 1.3448 @ 200k → 1.3169 @ 224k → 1.3148 @ 225k → 1.2742 @ 350k`, `TEST NLL = 1.2566`, `TEST B4 BLEU = 38.37 / 38.63` [`39.05 / 39.63` ledger note audited], `89.01%` 5-Axis Mastery, zero transitional BLEU drop). | `revival_r1..r4`, `flagship_neocortex_350k` ([trainer.py](../../src/polyglot/training/trainer.py#L238-L359)) | [scripts/02_audit_revival_trajectories_and_geometry.py](scripts/02_audit_revival_trajectories_and_geometry.py) (§1, §4, §5) |
| **Tier-2 (Claim 2A)** | **Tikhonov Block-Polar Singular-Value Noise Gate**: Exact rectangular reduction $\operatorname{polar}([X_{\text{unit}}, \tau I_m])_{:,:n} = U\operatorname{diag}(\sigma_k/\sqrt{\sigma_k^2+\tau^2})V^\top$ (and `muon.py` L522 $\sqrt{1+\tau^2}$ unit-passband normalization) with lower-bounded condition spectrum $\sigma_{\min}(A_\tau) \ge \tau/\sqrt{1+\tau^2}$, cutting Marchenko-Pastur white-noise step energy by `8.03×` (`g = 2.5`) inside unmodified BF16 `Polar Express(8)`. | [src/polyglot/optim/muon.py](../../src/polyglot/optim/muon.py#L503-L525) | [scripts/01_verify_tikhonov_block_polar_and_pe.py](scripts/01_verify_tikhonov_block_polar_and_pe.py) → [outputs/01_verify_tikhonov_block_polar_and_pe.txt](outputs/01_verify_tikhonov_block_polar_and_pe.txt) (§1–2) |
| **Tier-2 (Claim 2B)** | **200-Digit Arbitrary-Depth Remez `Polar Express` & Square-Only `FP64` Negative Control**: 32-stage `POLAR_EXPRESS_32` (`k = 6` square-Gram `FP64` + `26` IEEE-`FP32`, `cos = 0.9999999995` vs. full `FP64`) yields only `-0.0012` nats (`1.4910` vs. `1.4922`) at `6.83×` throughput cost (`53.4k` vs. `364.9k tok/s`), falsifying BF16 polar roundoff in favor of SNR / Tikhonov noise gating. | `probe_s2_pe32_fp64_60k` vs. `s2_quad_lr` ([muon.py](../../src/polyglot/optim/muon.py#L174-L308)) | [scripts/01_verify_tikhonov_block_polar_and_pe.py](scripts/01_verify_tikhonov_block_polar_and_pe.py) (§3) & [scripts/02_audit_revival_trajectories_and_geometry.py](scripts/02_audit_revival_trajectories_and_geometry.py) (§3) |
| **Tier-2 (Claim 2C)** | **Laws 7–10 Revival & Proper-Scoring Calibration Mechanics**: Principal-Core Perturbation Penalty (`k = 64` SVD Core-Lock), `RMSNorm` Homeostatic Thermostat (`R1 = 1.3658` vs. `R2 = 1.3658/1.3659` via `26/32` `RMSNorm` gain rise), Two-Point $T^* = 1$ Calibration ($\varepsilon^* = 0.0385$), and Moving-Belay frequency-selective damping vs. `EASGD` / `PACE`. | `revival_r1..r4`, `flagship_neocortex_350k` ([trainer.py](../../src/polyglot/training/trainer.py#L994-L1088)) | [scripts/02_audit_revival_trajectories_and_geometry.py](scripts/02_audit_revival_trajectories_and_geometry.py) (§5) & [scripts/03_full_crystal_soup_and_tstar_audit.py](scripts/03_full_crystal_soup_and_tstar_audit.py) (Parts 1–2) |

---

## 2. Directory Manifest

| Path | Role |
| :--- | :--- |
| [README.md](README.md) | Package overview, claims matrix, file manifest, and safe read-only reproduction commands. |
| [FINDINGS_AND_METHODOLOGY.md](FINDINGS_AND_METHODOLOGY.md) | Complete mathematical proofs, exact code references, reconciled empirical tables, prior-art differentiation (`Ibrahim 2024`, `WSD-S`, `EASGD`, `PACE`, `Wiener-Muon`), and **6 candid Open Ambiguities / Adversarial Challenges**. |
| [REVIEWER_PROMPT.md](REVIEWER_PROMPT.md) | Self-contained handoff specification for an external scientific reviewer (live GPU check rule, inverted `hal9001` PCI vs. PyTorch CUDA order, git read-only policy, and audit tasks). |
| `REVIEW_NOTES.md` *(created by Reviewer, left uncommitted)* | Sole repository write target for the independent reviewer thread. |
| [scripts/01_verify_tikhonov_block_polar_and_pe.py](scripts/01_verify_tikhonov_block_polar_and_pe.py) | Pure-CPU verification of the rectangular Block-Polar SVD identity, condition-spectrum lower bound, BF16/FP32/FP64 `Polar Express(8)` SNR signal recovery, 200-digit Remez equioscillation, and square-only `FP64` split. |
| [scripts/02_audit_revival_trajectories_and_geometry.py](scripts/02_audit_revival_trajectories_and_geometry.py) | Pure-CPU audit of `metrics.jsonl` + `backfill_cache.json` trajectories, blind memoryless $\mathcal{L}(\eta_{\text{muon}})$ replay, `PE32_FP64` negative control, local `best.pt`/`latest.pt` chord angles (pure 108-Muon & legacy filter), Law 7 SVD core-perturbation energy, and Law 8 `RMSNorm` compensation. |
| [scripts/03_full_crystal_soup_and_tstar_audit.py](scripts/03_full_crystal_soup_and_tstar_audit.py) | Parameterized `--device {cpu,4090,5090}` forward-pass forensic suite reproducing exact `VAL`/`TEST` post-hoc softmax temperature $T^*$ curves, Law 7 top-$k$ post-hoc SVD core-lock sweeps (`R1`, `R3`, `R4`), and archived trajectory-soup / Valley-Secant / spectral-graft experiments. |
| [outputs/01_verify_tikhonov_block_polar_and_pe.txt](outputs/01_verify_tikhonov_block_polar_and_pe.txt) | Captured CPU baseline stdout of `scripts/01_verify_tikhonov_block_polar_and_pe.py` (`47.9s`, `0` GPU memory). |
| [outputs/02_audit_revival_trajectories_and_geometry.txt](outputs/02_audit_revival_trajectories_and_geometry.txt) | Captured CPU baseline stdout of `scripts/02_audit_revival_trajectories_and_geometry.py` (`~22s`, `0` GPU memory). |

---

## 3. Safe Read-Only Reproduction Commands

> [!CAUTION]
> **Check Live GPU Activity Before Using Any CUDA Device**: Both GPUs on `hal9001` (`RTX 5090` = `nvidia-smi` GPU 0 = PyTorch `cuda:1` = `--device 5090`; `RTX 4090` = `nvidia-smi` GPU 1 = PyTorch `cuda:0` = `--device 4090`) may be running active training jobs. Always run `nvidia-smi` first! Scripts `01` and `02` force `CUDA_VISIBLE_DEVICES=""` internally and require **zero GPU memory**. Only pass `--device 4090` to Script `03` after verifying via `nvidia-smi` that the RTX 4090 (`nvidia-smi` GPU 1) has `0 MiB` training allocation.

```bash
# 1. Pure-CPU algebraic & numerical verification of Tikhonov Block-Polar & 200-digit Polar Express (~48s, 0 VRAM):
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  reviews/03_Crystal_Melting_and_Revival/scripts/01_verify_tikhonov_block_polar_and_pe.py

# 2. Pure-CPU trajectory, thermal-replay, weight-chord & SVD core-lock audit (~22s, 0 VRAM):
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  reviews/03_Crystal_Melting_and_Revival/scripts/02_audit_revival_trajectories_and_geometry.py

# 3a. Forward-pass T*, Law 7 SVD k-sweep, & Archive Soup audit on CPU (quick 4-batch check while GPUs are busy):
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  reviews/03_Crystal_Melting_and_Revival/scripts/03_full_crystal_soup_and_tstar_audit.py --device cpu --max-batches 4

# 3b. Full VAL + TEST + External Archive Soup audit on RTX 4090 (ONLY when `nvidia-smi` confirms GPU 1 / 4090 is idle;
#     run outside workspace sandbox if accessing `/run/media/th/Library/scratch/polyglot/checkpoints/`):
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  reviews/03_Crystal_Melting_and_Revival/scripts/03_full_crystal_soup_and_tstar_audit.py --device 4090
```
