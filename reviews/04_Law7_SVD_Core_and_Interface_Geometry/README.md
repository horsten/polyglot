# Review Package `04_Law7_SVD_Core_and_Interface_Geometry` — Singular-Subspace Plasticity, `RMSNorm` Gauge/Width Homeostasis, & Hybrid Interface / RoPE Cone Geometry

This directory contains the complete, self-contained external peer-review dossier, mathematical derivations, 100% CPU-reproducible tensor/SVD audit scripts, pre-computed plaintext outputs, candid adversarial ambiguities, and reviewer handoff specification covering **Law 7**, **Law 8 (including `PR-10..14` Gauge Invariance & 3-Width $d_{\text{model}}^{-1/2}$ Readout Servo)**, **Law 3**, and **`LayerNorm` Vocabulary-Cone Invariance + Opportunistic Layer-0 RoPE Cone-Harvesting (`Gao 2019` $\leftrightarrow$ `Barbero ICLR 2025`)** across [`docs/OPTIMIZER_LAWS_AND_DYNAMICS.md`](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) (§3.3, §5.4–5.6, §6.5–6.6), [`ARCHITECTURE.md`](../../ARCHITECTURE.md) (§1.1–1.2, §3.1–3.2, §7.2–7.3), [`docs/RESEARCH_LOG.md`](../../docs/RESEARCH_LOG.md) (`PR-01`, `PR-07..14`), and [`paper/NOVELTY_AND_PRIOR_ART.md`](../../paper/NOVELTY_AND_PRIOR_ART.md) (Master Matrix & Area 6).

---

## 1. `<10s` One-Command Read-Only CPU Spot-Check (`AGENTS.md` §6.5.2)

Verify all four pillars of Package `04` (Law 7 `k = 64` core-lock precision, Law 8 `decoder_norm` gauge cancellation across `PR-07..12`, 3-width $d_{\text{model}}^{-1/2}$ automatic `decoder_norm` scaling across `25.8M / 60.3M / 118.7M`, and multi-width per-head `Gao ↔ Barbero` RoPE cone-harvesting) in **`~5.0` seconds strictly on CPU** with zero VRAM allocation and zero repository side effects:

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  reviews/04_Law7_SVD_Core_and_Interface_Geometry/scripts/04_law8_gauge_and_3width_servo_cpu.py
```

---

## 2. Claims Matrix & Exact `<100`-Line Code Anchors (`HEAD`)

| Claim ID & Novelty Tier | Canonical Source & Exact Code Anchors | Core Mathematical / Empirical Claim Under Audit | Pre-Computed Output & Script |
| :--- | :--- | :--- | :--- |
| **Law 7 (Tier-1)**: Principal-Core Perturbation Penalty & Top-$k$ SVD Core-Lock (`k = 64`) | [`OPTIMIZER_LAWS_AND_DYNAMICS.md`](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) §5.4–5.5; [`trainer.py#L336-L358`](../../src/polyglot/training/trainer.py#L336-L358), [`trainer.py#L1150-L1215`](../../src/polyglot/training/trainer.py#L1150-L1215) | (1) Four-quadrant singular-subspace decomposition of $\Delta W = W_{\text{revived}} - W_0$ (`Core↔Core`, `Core↔Tail`, `Tail↔Core`, `Tail↔Tail` + `46%`-energy `1,280`-D SwiGLU nullspace); (2) Zero-step restoration $U_{64}^\top W_{R1} V_{64} \leftarrow \Sigma_{64}$ drops `VAL` NLL by **`-0.0135` nats** (`1.3658 → 1.3524`) and held-out `TEST` NLL by **`-0.0117` nats** (`1.3468 → 1.3352`), retaining **`-0.0049` nats at optimal $T^*$** (`1.3375 → 1.3326`); (3) In-situ `k = 64` lock (`revival_r2_svd_corelock`, `0.8523%` of Muon params) hits `87.41%` (`28/32` Beam-4 `@204k`) peak Mastery. | [`outputs/01_svd_four_quadrant_audit_cpu.txt`](outputs/01_svd_four_quadrant_audit_cpu.txt); [`scripts/01_svd_four_quadrant_audit_cpu.py`](scripts/01_svd_four_quadrant_audit_cpu.py); [`scripts/03_zero_step_svd_graft_eval.py`](scripts/03_zero_step_svd_graft_eval.py) |
| **Law 8 (Linked Tier-2)**: `RMSNorm` / `decoder_norm` Gauge Invariance & 3-Width $d_{\text{model}}^{-1/2}$ Servo (`PR-01`, `PR-10..14`) | [`OPTIMIZER_LAWS_AND_DYNAMICS.md`](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) §5.5, §6.5–6.6; [`ARCHITECTURE.md`](../../ARCHITECTURE.md) §7.2–7.3; [`norm.py#L17-L46`](../../src/polyglot/model/norm.py#L17-L46), [`muon.py#L1180-L1228`](../../src/polyglot/optim/muon.py#L1180-L1228) | (1) `R1` and `R2` converge to `1.36586` vs. `1.36575` (`T* = 0.903`, $\beta_{\text{semantic}} = 1.5794$ vs. $1.5783$) under $\varepsilon = 0.10$; (2) Under `ls = 0.0`, un-decayed `decoder_norm` (`wd = 0`) expands (`1.1906 → 1.2909 → 1.5300 → 2.1045`) to solve $\partial\mathcal{L}_{\text{train}}/\partial\gamma_{\text{dec}} = 0$, gauge-cancelling `Homeo E: 320 → 300` (`PR-10/11`, locking $T^* \in [1.061, 1.065]$); (3) Across `d = 384 → 512 → 640` (`PR-13/11/14` `@80k`), `||W||_F/W_cap = 1.0107, 1.0097, 1.0091` (`0.16%` spread) while $\bar{\gamma}_{\text{dec}} = 1.5578 \to 1.4208 \to 1.2807 \propto d_{\text{model}}^{-1/2}$ (`+0.78%` match at `d=640`, $T^* \in [1.059, 1.072]$) without manual $\mu$P `1/d` multipliers! | [`outputs/04_law8_gauge_and_3width_servo_cpu.txt`](outputs/04_law8_gauge_and_3width_servo_cpu.txt); [`outputs/01_svd_four_quadrant_audit_cpu.txt`](outputs/01_svd_four_quadrant_audit_cpu.txt) |
| **Law 3 (Linked Tier-2)**: Hybrid Muon:AdamW Interface Impedance & Readout Authority | [`OPTIMIZER_LAWS_AND_DYNAMICS.md`](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) §3.3; [`transformer.py#L240-L385`](../../src/polyglot/model/transformer.py#L240-L385), [`muon.py#L1063-L1142`](../../src/polyglot/optim/muon.py#L1063-L1142) | `decoder_norm` (`RMSNorm`) normalizes final hidden states to $\sqrt{d_{\text{model}}}\,\operatorname{rms}(\gamma_{\text{dec}})$, giving Muon **zero direct algebraic authority over output logit scale** ($\beta_{\text{out}} = \overline{\|e_v\|}_2 \cdot \bar{\gamma}_{\text{dec}}$); `6.25×` faster AdamW (`s6 → s0 → s5`) raises *Muon's* hidden Stable Rank **`80.1 → 81.5 → 85.1`** and cuts `grad_norm` **`-29.7%` (`0.37 → 0.26`)**. | [`outputs/02_interface_impedance_and_cone_audit_cpu.txt`](outputs/02_interface_impedance_and_cone_audit_cpu.txt) |
| **`Gao ↔ Barbero` Bridge (Linked Tier-2)**: `LayerNorm` Cone Invariance & Layer-0 RoPE Cone-Harvesting | [`ARCHITECTURE.md`](../../ARCHITECTURE.md) §1.2, §3.2; [`NOVELTY_AND_PRIOR_ART.md`](../../paper/NOVELTY_AND_PRIOR_ART.md) Area 6; [`transformer.py#L60-L103`](../../src/polyglot/model/transformer.py#L60-L103), [`attention.py#L48-L72`](../../src/polyglot/model/attention.py#L48-L72), [`attention.py#L94-L160`](../../src/polyglot/model/attention.py#L94-L160) | Feature-axis `LayerNorm` (`dim = -1`) removes **`0.00%`** of `Gao et al. (2019)`'s vocabulary-axis readout cone $\bar{e}$ (`dim = 0`) across all widths (`d = 384, 512, 640`), whereas learned `RMSNorm` gains partially damp high-$\bar{e}^2$ channels (`r = -0.26..-0.65`); `E0/D0` `W_V` projects out $\hat{c}_0$ (`0.26×–0.79×`) while bias-free `W_Q, W_K` actively amplify $\hat{c}_0$ (`1.57×–3.64×`, per-head product `2.68×–11.81×`) to physically synthesize `Barbero et al. (ICLR 2025, Thm 5.3)`'s constant RoPE positional carrier (`NormEnt = 0.25–0.31`). | [`outputs/02_interface_impedance_and_cone_audit_cpu.txt`](outputs/02_interface_impedance_and_cone_audit_cpu.txt); [`outputs/04_law8_gauge_and_3width_servo_cpu.txt`](outputs/04_law8_gauge_and_3width_servo_cpu.txt) |

---

## 3. Directory Manifest

| Path | Role |
| :--- | :--- |
| [`README.md`](README.md) | Package overview, `<10s` one-command CPU spot-check, claims & `<100`-line `file:line` matrix, and reproduction commands. |
| [`FINDINGS_AND_METHODOLOGY.md`](FINDINGS_AND_METHODOLOGY.md) | Full derivations, `HEAD`-verified code anchors, empirical tables (`PR-01` through `PR-14`), expanded prior-art comparison (`Barbero 2025`, `Sun 2024`, `Cancedda 2024`, `Gao 2019`, `Mu & Viswanath 2018`, `Yang 2022` $\mu$P, `LoRA`, `EWC`, `Moonlight`), and **6 candid Open Ambiguities / Adversarial Challenges**. |
| [`REVIEWER_PROMPT.md`](REVIEWER_PROMPT.md) | Self-contained handoff specification for the independent Reviewer agent (live GPU safety check, inverted `hal9001` PCI-vs-PyTorch GPU mapping, read-only Git rule, concrete audit tasks). |
| `REVIEW_NOTES.md` *(created by Reviewer, left uncommitted)* | Sole repository write target for the independent Reviewer agent. |
| [`scripts/01_svd_four_quadrant_audit_cpu.py`](scripts/01_svd_four_quadrant_audit_cpu.py) | CPU 4-quadrant SVD displacement audit (`k ∈ {16, 32, 64, 128, 256}` across `W_0, R1, R2, R3, R4, resurrect_300k`), `R2` TF32 core-lock check, and `32`-layer `RMSNorm` comparison. |
| [`scripts/02_interface_impedance_and_cone_audit_cpu.py`](scripts/02_interface_impedance_and_cone_audit_cpu.py) | CPU Law-3 impedance audit (`s6, s0, s5, tempered_200k, hybrid_200k, neocortex_350k, evergreen_carnot_v3`), `LayerNorm` vs. `RMSNorm` cone test, and 32-sentence RoPE attention entropy probe. |
| [`scripts/03_zero_step_svd_graft_eval.py`](scripts/03_zero_step_svd_graft_eval.py) | Parameterized `--device {cpu,4090,5090}` zero-step $U_k^\top W_{R1} V_k \leftarrow \Sigma_k$ sweep (`k ∈ {0, 32, 64, 128, 256, 512}`) evaluating FP64 `T=1.0` & optimal-temperature $T^*$ NLL on `VAL` and `TEST`. |
| [`scripts/04_law8_gauge_and_3width_servo_cpu.py`](scripts/04_law8_gauge_and_3width_servo_cpu.py) | **`<10s` (`~5.0s`) CPU Spot-Check**: Law-7 core-lock verification, Law-8 `decoder_norm` gauge cancellation (`PR-07..12`), 3-width $d_{\text{model}}^{-1/2}$ readout servo (`PR-13/11/14`), and multi-width per-head RoPE cone specialization. |
| [`outputs/01_svd_four_quadrant_audit_cpu.txt`](outputs/01_svd_four_quadrant_audit_cpu.txt) | Pre-computed baseline CPU stdout of `scripts/01_svd_four_quadrant_audit_cpu.py`. |
| [`outputs/02_interface_impedance_and_cone_audit_cpu.txt`](outputs/02_interface_impedance_and_cone_audit_cpu.txt) | Pre-computed baseline CPU stdout of `scripts/02_interface_impedance_and_cone_audit_cpu.py`. |
| [`outputs/04_law8_gauge_and_3width_servo_cpu.txt`](outputs/04_law8_gauge_and_3width_servo_cpu.txt) | Pre-computed baseline CPU stdout of `scripts/04_law8_gauge_and_3width_servo_cpu.py`. |

---

## 4. Full Read-Only Reproduction Suite

> **Dual-GPU Safety (`hal9001`)**: Always inspect `nvidia-smi` and `ps aux | grep polyglot` before passing `--device 4090` (`cuda:0`) or `--device 5090` (`cuda:1`). While GPUs are actively training, execute strictly on CPU (`CUDA_VISIBLE_DEVICES=""`).

```bash
# Fast <10s (~5.0s) all-in-one CPU spot-check (zero VRAM, zero forward passes):
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  reviews/04_Law7_SVD_Core_and_Interface_Geometry/scripts/04_law8_gauge_and_3width_servo_cpu.py

# Complete 108-matrix 4-quadrant SVD & 32-layer RMSNorm audit on CPU (~15s, zero VRAM):
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  reviews/04_Law7_SVD_Core_and_Interface_Geometry/scripts/01_svd_four_quadrant_audit_cpu.py

# Complete 7-run Law-3 Stable-Rank & 32-sentence RoPE attention entropy audit on CPU (~26s, zero VRAM):
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  reviews/04_Law7_SVD_Core_and_Interface_Geometry/scripts/02_interface_impedance_and_cone_audit_cpu.py

# Optional full VAL + TEST zero-step SVD graft & T* sweep (ONLY when RTX 4090 is verified idle via nvidia-smi, ~25s):
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  reviews/04_Law7_SVD_Core_and_Interface_Geometry/scripts/03_zero_step_svd_graft_eval.py --device 4090
```
