# Review Package `01_Law_6` — Multi-Scale Curve-Shape Dynamics & Cooling-Exponent Sum Rule

This directory contains the complete analytical dossier, reproducible test scripts, captured baseline outputs, candid methodological ambiguities, and reviewer handoff protocol for the **Law 6** deep-dive committed to [docs/OPTIMIZER_LAWS_AND_DYNAMICS.md](../../docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) (`cd17742`).

## Directory Layout

| Path | Role |
| :--- | :--- |
| [FINDINGS_AND_METHODOLOGY.md](FINDINGS_AND_METHODOLOGY.md) | Step-by-step derivation trail, how each finding was reached, empirical claims, and **6 explicit open ambiguities / alternative root-cause hypotheses** for critical audit. |
| [REVIEWER_PROMPT.md](REVIEWER_PROMPT.md) | Full handoff prompt, shared-workspace git & dual-GPU safety rules, audit checklist, and `send_message` reporting protocol back to orchestrator conversation `9de72506-78f8-4195-a46a-28c60dfaf744`. |
| `REVIEW_NOTES.md` *(created by Reviewer, uncommitted until handoff)* | Sole repository file written by the parallel Reviewer thread. |
| [scripts/01_audit_4090_geometry.py](scripts/01_audit_4090_geometry.py) | RTX 4090 (`--device 4090` / PyTorch `cuda:0`) SVD, Frobenius norm, Stable Rank, `tok_emb` frequent/rare row L2, `RMSNorm` gains, $\beta_{\text{out}}$, and `"hen"` logit/beam audit across all 13 `best.pt` checkpoints. |
| [scripts/02_radial_and_band_spectrum.py](scripts/02_radial_and_band_spectrum.py) | Zero-parameter discrete radial recurrence $R_{t+1}^2 = (1 - \eta_t\lambda_t)^2 R_t^2 + \eta_t^2 C^2$, Green-Kubo momentum-coherence decomposition ($C_0$ vs. $C_{\text{eff}}$), weight-decay survival horizon $S_{\text{surv}}$, and 4-band angular spectrum (`Hot`, `Mid`, `Fine`, `Quench`). |
| [scripts/03_two_state_coupled_regression.py](scripts/03_two_state_coupled_regression.py) | Within-family two-state basin-odometer + reversible thermal jitter OLS fit (`R² = 0.9966`, `RMSE = 0.0088` NLL across 282 post-10k checkpoints) and out-of-family stress test demonstrating why naive unweighted $\int \eta\,dt$ fails. |
| [scripts/04_zipf_langevin_odes.py](scripts/04_zipf_langevin_odes.py) | Side-by-side comparison of **Model A** (Pure Independent-Mode Zipf-Langevin ODE) and **Model B** (Cascaded Hierarchical Zipf-Langevin ODE) across all `1,063` post-3k checkpoints of all 13 augmented runs, including Endgame (`>= 30k`) RMSE and **Leave-One-Run-Out Cross-Validation (`LORO-CV`)**. |
| `outputs/*.txt` | Captured baseline stdout of `scripts/01..04` for zero-cost cross-checking before running new experiments. |

## Reproducing All Scripts Read-Only

```bash
# CPU scripts (<15s total, zero repo side effects):
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python reviews/01_Law_6/scripts/02_radial_and_band_spectrum.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python reviews/01_Law_6/scripts/03_two_state_coupled_regression.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python reviews/01_Law_6/scripts/04_zipf_langevin_odes.py

# GPU tensor/logit audit on the dedicated free RTX 4090 (~20s; NEVER pass `--device 5090`):
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python reviews/01_Law_6/scripts/01_audit_4090_geometry.py --device 4090
```
