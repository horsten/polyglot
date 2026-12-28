# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-29 00:57 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: `1dbdc7f` (`PR-93` `[OUTCOME]` `5/7` + **`PR-94` Angular Equipartition Muon `[PRE-REG]`**, on top of `f66e113` `EquiMuon` + plaintext `ckpt['metrics']` scalars)
- **Disk Headroom**: Local NVMe `/` = **`56 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.6 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Run**: **`PR-86`** (`configs/llm_235m_d16_unified_gold_cool_condense_360k.yaml`, `196,000 -> 360,000` `11.80B`-Token Gold Marathon running `Law 12k`)
  - **Progress**: Passed **`s = 303,000+ / 360,000` (`s = 300k` `9.83B`-token iso-`GPT-2` milestone `3/3 CONFIRMED`: `0.81474 bpb`, `ppl = 14.512`, `CORE = 0.1877`, `SRank = 126.64`; ETA `~06:40 +0100` for `360k`)**
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Run**: Running `Review 06` follow-up verification batch (`scratch/run_review06_p1_p2_p3_4090.py`: `P1` cross-Hessian/norm snap, `P3` `ReLU^2` matched-norm random null, `P2` same-4090 paired per-item `CORE` bootstrap + calibrated `BoolQ`, `~16m`) chained directly into **`PR-94`** (`configs/llm_235m_d16_condense_j_equimuon_cool_1k_196k.yaml`, `184,000 -> 196,000` **Angular Equipartition Muon** `optim.muon_equipartition: true` vs. `PR-85b`, ETA `~04:15 +0100`)
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded `[OUTCOME]`s (`docs/RESEARCH_LOG.md`)
1. **`PR-93` (`234.94M` `d16` `184k -> 196k` Full `2D` Reset With Protected Norms `M=1.00, E=1.00, N=0.00`, Pre-Reg `b2f2665`)**: `5/7 CONFIRMED, 2/7 FALSIFIED` — Explicit falsification gate PASSED (`PR-85b` `0.82069 bpb / 2.10M 0.82837 / CORE 0.1888` retained slight edge over `PR-93` `0.82072 / 0.82842 / 0.1848` [`{192k..196k}` mean `0.1870 vs 0.1861`]), proving `< 1k`-step stiff-mode thermal re-equilibration (`ΔS_M = 2.383 vs 2.395`) and confirming `N = 1.0` readout-norm rewinding drove `PR-84d`'s `-2.09`-mnat penalty.
2. **`PR-86 @ 300,000` (`9.83B`-Token Iso-`GPT-2` Milestone, Pre-Reg `80df5a2`)**: `3/3` intermediate `300k` thresholds `CONFIRMED` (`0.81474 bpb`, `ppl = 14.512`, `CORE = 0.1877`, `SRank = 126.64`).
3. **`PR-92` (`234.94M` `d16` `184k -> 196k` Pure `Embed`-Only `M=0.00, E=0.50, N=0.00`, Pre-Reg `d897d2b`)**: `6/8 CONFIRMED, 2/8 FALSIFIED` (`190k` interaction `I_{M x E} = -0.760` mnats; `196k = 0.82083 bpb, CORE = 0.1838`).

## Queued Next
- Collect `Review 06` `P1 / P3 / P2` results (`~01:15 +0100`), verify `PR-94` (`Angular Equipartition Muon`) launch on RTX 4090, and fold `P1/P2/P3` + `Review 05/06` camera-ready refinements into `ARCHITECTURE.md`, `paper/NOVELTY_AND_PRIOR_ART.md`, and `docs/EXECUTIVE_SUMMARY.md`.
