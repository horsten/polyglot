# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-28 11:00 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing `PR-89` `[OUTCOME]` (`6/10 CONFIRMED, 4/10 FALSIFIED`), sealing `Review 06` at `50/50` runs, & `PR-90` `[PRE-REG]` (on top of `7df7da6`)
- **Disk Headroom**: Local NVMe `/` = **`57 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.7 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Run**: **`PR-86`** (`configs/llm_235m_d16_unified_gold_cool_condense_360k.yaml`, `196,000 -> 360,000` `11.80B`-Token Gold Marathon running `Law 12k`)
  - **Progress**: Passed **`s = 231,700 / 360,000` (`7.59B` unique tokens, `val_bpb = 0.81744`, `val_nll = 2.68386`, `ppl = 14.64`, `35/35` monotonic evals, `5/5` consecutive `CORE > GPT-2 Medium 355M`: `[0.1856, 0.1903, 0.1865, 0.1900, 0.1860]`, `50.0k tok/s`, `67.9%` MFU)**
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Run**: Launching **`PR-90`** (`configs/llm_110m_d12_k3_fromscratch_condense_2k_24k.yaml`, `110.15M` `d12 K* = 3` `0 -> 24,000` From-Scratch Step-0 Wake-Consolidate Universality vs. Phase-1 Forward-Lag Drag Test against `PR-78`), ETA `~14:55 +0100`
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded `[OUTCOME]`s (`docs/RESEARCH_LOG.md`)
1. **`PR-89` (`110.15M` `d12 K* = 3` `60k -> 72k` Un-Throttled `2k` Fractional Condensation Deconfounder, Pre-Reg `7df7da6`)**: `6/10 CONFIRMED, 4/10 FALSIFIED` — Preserved `99.0%` action (`ΔS_M = 4.704` vs `4.751`), beat Control on `1.05M` (`0.87619` vs `0.87640 bpb`, `-0.73` mnat) & `2.10M` (`0.88357` vs `0.88378`, `-0.71` mnat), and **recovered `99%` of `{66k..72k}` 4-eval mean `CORE` (`0.14450 -> 0.14695` vs `0.14698`, winning `3/4` checkpoints & `+52.6` `BoolQ` pts!)**, confirming `Law 12k`'s dimensionless $\Xi = \Delta\mathcal{L}_{\min}/P_{1\text{k}} \in [16, 22]$ operating band.
2. **`PR-88a / PR-88b` (`110.15M` `d12 K* = 3` `66k -> 72k` Full `12k` Continuation, Pre-Reg `d3cab4f`)**: `4/7 CONFIRMED, 3/7 FALSIFIED` — `< 125M` perplexity record **`0.87537 bpb` (`-3.42` mnats, `1.91x` action efficiency)** vs. `-37.4%` supercooled `CORE` (`0.1457 < 0.1528`).
3. **`PR-87a / PR-87b` (`110.15M` `d12 K* = 3` `60k -> 66k` Cross-Scale `Law 12k` A/B, Pre-Reg `80df5a2`)**: `5/7 CONFIRMED, 2/7 FALSIFIED` — `1.86x` `val_loss` acceleration & **`CORE = 0.1530 @ 62k`** (`#1 < 125M`).

## Queued Next
- Evaluate `PR-90` (`0 -> 24k` Step-0 Wake-Consolidate universality + full-state `(W_live, W_EMA)` `4k..24k` early-to-mid autocorrelation phase-transition audit) and monitor `PR-86`'s `s = 240,000` (`7.86B`-token) milestone (`[0.8115, 0.8180 bpb]` pre-registered!).
