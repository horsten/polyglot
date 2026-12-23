# Review Package `04_Law7_SVD_Core_and_Interface_Geometry` — Singular-Subspace Plasticity, `RMSNorm` Homeostasis, & Hybrid Interface Geometry

This directory contains the complete, self-contained external peer-review dossier, mathematical derivations, 100% CPU-reproducible tensor/SVD audit scripts, captured baseline outputs, candid adversarial ambiguities, and reviewer handoff specification covering **Law 7**, **Law 8**, **Law 3**, and **Tied-Embedding Readout Cone / Layer-0 `RMSNorm` Geometry** in [`docs/OPTIMIZER_LAWS_AND_DYNAMICS.md`](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) (§3.1–3.4, §5.4–5.6), [`ARCHITECTURE.md`](../../ARCHITECTURE.md) (§1.1–1.2, §3.1–3.2), and [`paper/NOVELTY_AND_PRIOR_ART.md`](../../paper/NOVELTY_AND_PRIOR_ART.md) (Master Matrix & Area 6).

---

## 1. Claims Covered in This Review Package

| Claim ID & Classification | Canonical Source | Core Mathematical / Empirical Claim Under Audit | Primary Verification Script & Output |
| :--- | :--- | :--- | :--- |
| **Law 7 (Tier-1 Novelty)**: Principal-Core Perturbation Penalty & Top-$k$ SVD Core-Lock (`k = 64`) | [`OPTIMIZER_LAWS_AND_DYNAMICS.md`](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) §5.4–5.5; [`trainer.py`](../../src/polyglot/training/trainer.py) L305–325, L994–1038 | (1) Four-quadrant singular-subspace decomposition of $\Delta W = W_{\text{revived}} - W_0$ into `Core↔Core`, `Core↔Tail`, `Tail↔Core`, `Tail↔Tail`; (2) Zero-step restoration $U_{64}^\top W_{R1} V_{64} \leftarrow \Sigma_{64}$ drops `VAL` NLL by **`-0.0135` nats** (`1.3658 → 1.3524`) and held-out `TEST` NLL by **`-0.0117` nats** (`1.3468 → 1.3352`), retaining **`-0.0049` nats at optimal temperature $T^*$** (`1.3375 → 1.3326`); (3) In-situ `k = 64` lock (`revival_r2_svd_corelock`) reaches `87.41%` (`28/32` Beam-4) peak 5-Axis Mastery. | [`scripts/01_svd_four_quadrant_audit_cpu.py`](scripts/01_svd_four_quadrant_audit_cpu.py) → [`outputs/01_svd_four_quadrant_audit_cpu.txt`](outputs/01_svd_four_quadrant_audit_cpu.txt); [`scripts/03_zero_step_svd_graft_eval.py`](scripts/03_zero_step_svd_graft_eval.py) |
| **Law 8 (Linked Tier-2)**: Pre-Norm `RMSNorm` Homeostatic Label-Smoothing Compensation | [`OPTIMIZER_LAWS_AND_DYNAMICS.md`](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) §5.5 | Under uniform label smoothing $\varepsilon = 0.10$, free-core `R1` and locked-core `R2` (`k = 64`) converge to identical four-decimal terminal `VAL` NLL (`1.3658` vs. `1.3659`; FP64 `1.36586` vs. `1.36575`, $T^* = 0.90$) via homeostatic `RMSNorm` gain adjustments, off-diagonal `Core↔Tail` adaptation, and output `decoder_norm` scale invariance ($\beta_{\text{semantic}} = 1.5794$ vs. $1.5783$). | [`scripts/01_svd_four_quadrant_audit_cpu.py`](scripts/01_svd_four_quadrant_audit_cpu.py) (`§[5A]–[5C]`) |
| **Law 3 (Linked Tier-2)**: Hybrid Muon:AdamW Interface Impedance & Output Inverse-Temperature Authority | [`OPTIMIZER_LAWS_AND_DYNAMICS.md`](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) §3.3 (`Law 3`); [`transformer.py`](../../src/polyglot/model/transformer.py) L199–201 | Pre-Norm `decoder_norm` (`RMSNorm`) normalizes final hidden states to $\sqrt{d_{\text{model}}}\,\operatorname{rms}(\gamma_{\text{dec}})$, giving Muon **zero algebraic authority over output logit scale** ($\beta_{\text{out}} = \overline{\|e_v\|}_2 \cdot \bar{\gamma}_{\text{dec}}$); `2.5×` faster AdamW (`s6 → s0 → s5`) raises *Muon's* hidden Stable Rank **`80.1 → 81.5 → 85.1`** and cuts `grad_norm` **`-29%` (`0.37 → 0.26`)**. | [`scripts/02_interface_impedance_and_cone_audit_cpu.py`](scripts/02_interface_impedance_and_cone_audit_cpu.py) → [`outputs/02_interface_impedance_and_cone_audit_cpu.txt`](outputs/02_interface_impedance_and_cone_audit_cpu.txt) |
| **Tied-Embedding Readout Cone & Layer-0 `RMSNorm` Leak (Linked Tier-2)** | [`ARCHITECTURE.md`](../../ARCHITECTURE.md) §1.2, §3.2 | `90.6%–91.9%` of multi-epoch tied-embedding Frobenius energy sits in a single rank-1 common-mode cone $\bar{e}$ (`raw pairwise cos = 0.907–0.915`); $h \cdot \bar{e}$ cancels algebraically out of output `softmax` logits (leaving $\beta_{\text{semantic}}$ controlled by $\|\delta E\|_F$), while input `RMSNorm` passes the cone into `E0 / D0`, where `W_V` projects out $\hat{c}_0$ (`0.26–0.52×`) whereas `W_Q, W_K` *amplify* $\hat{c}_0$ (`1.57–3.00×`) into a sharp RoPE relative-position kernel (`NormEnt = 0.25–0.31`). | [`scripts/02_interface_impedance_and_cone_audit_cpu.py`](scripts/02_interface_impedance_and_cone_audit_cpu.py) (`§[2]–[3]`) |

---

## 2. Directory Manifest

| Path | Role |
| :--- | :--- |
| [`README.md`](README.md) | Package overview, Tier-1 / Linked Tier-2 claims matrix, file manifest, and read-only reproduction commands. |
| [`FINDINGS_AND_METHODOLOGY.md`](FINDINGS_AND_METHODOLOGY.md) | Complete mathematical proofs, exact code & tensor cross-references, empirical verification tables from `outputs/*.txt`, literature positioning (`Gao et al. 2019`, `LoRA`, `EWC`, `Moonlight`, `Guo et al. 2017`), and **6 candid Open Ambiguities / Adversarial Challenges** (including new forensic discoveries uncovered while packaging). |
| [`REVIEWER_PROMPT.md`](REVIEWER_PROMPT.md) | Self-contained handoff specification for an independent Reviewer agent (live GPU safety check, inverted `hal9001` PCI-vs-PyTorch GPU mapping, read-only Git protocol, concrete mathematical & tensor audit tasks). |
| `REVIEW_NOTES.md` *(created by Reviewer, left uncommitted)* | Sole repository write target for the independent Reviewer agent. |
| [`scripts/01_svd_four_quadrant_audit_cpu.py`](scripts/01_svd_four_quadrant_audit_cpu.py) | 100% CPU-only 4-quadrant SVD displacement audit (`k ∈ {16, 32, 64, 128, 256}` across `W_0`, `R1`, `R2`, `R3`, `R4`, `resurrect_300k`), `R2` machine-precision core-lock verification, and `32`-layer `RMSNorm` Law-8 forensic test. |
| [`scripts/02_interface_impedance_and_cone_audit_cpu.py`](scripts/02_interface_impedance_and_cone_audit_cpu.py) | 100% CPU-only Law-3 cross-optimizer impedance audit (`s6, s0, s5, tempered_200k, hybrid_200k, neocortex_350k, evergreen_carnot_v3`), tied-embedding cone vs. `LayerNorm`/`RMSNorm` survival check, `W_Q/W_K/W_V` cone-alignment test, and 32-sentence RoPE attention entropy probe. |
| [`scripts/03_zero_step_svd_graft_eval.py`](scripts/03_zero_step_svd_graft_eval.py) | Parameterized `--device {cpu,4090,5090}` zero-step $U_k^\top W_{R1} V_k \leftarrow \Sigma_k$ sweep across $k \in \{0, 32, 64, 128, 256, 512\}$ evaluating exact FP64 token-weighted `T = 1.0` NLL and post-hoc optimal-temperature $T^*$ NLL on `VAL` (`1,963` pairs) and `TEST` (`1,951` pairs). |
| [`outputs/01_svd_four_quadrant_audit_cpu.txt`](outputs/01_svd_four_quadrant_audit_cpu.txt) | Captured baseline CPU stdout of `scripts/01_svd_four_quadrant_audit_cpu.py`. |
| [`outputs/02_interface_impedance_and_cone_audit_cpu.txt`](outputs/02_interface_impedance_and_cone_audit_cpu.txt) | Captured baseline CPU stdout of `scripts/02_interface_impedance_and_cone_audit_cpu.py`. |

---

## 3. Read-Only Reproduction Commands

> **GPU Etiquette Note (`hal9001`)**: Always run `nvidia-smi` and `ps aux | grep polyglot` before passing `--device 4090` or `--device 5090`. While both GPUs are actively training, execute strictly on CPU (`CUDA_VISIBLE_DEVICES=""`).

```bash
# 1. Pure CPU Four-Quadrant SVD & Law 8 RMSNorm Audit (~15s on CPU, zero VRAM):
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  reviews/04_Law7_SVD_Core_and_Interface_Geometry/scripts/01_svd_four_quadrant_audit_cpu.py

# 2. Pure CPU Law 3 Interface Impedance, Readout Cone & RoPE Layer-0 Attention Audit (~25s on CPU, zero VRAM):
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  reviews/04_Law7_SVD_Core_and_Interface_Geometry/scripts/02_interface_impedance_and_cone_audit_cpu.py

# 3. Zero-Step Top-k SVD Core Restoration & Optimal-Temperature T* Sweep (VAL + TEST):
#    - On verified-idle RTX 4090 (`nvidia-smi` Device 1 == PyTorch `cuda:0`, ~25s):
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  reviews/04_Law7_SVD_Core_and_Interface_Geometry/scripts/03_zero_step_svd_graft_eval.py --device 4090

#    - Fast 1-batch CPU smoke verification (~15s, zero VRAM):
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  reviews/04_Law7_SVD_Core_and_Interface_Geometry/scripts/03_zero_step_svd_graft_eval.py \
  --device cpu --splits val --ranks 0 64 256 --max-batches 1 --t-steps 13
```
