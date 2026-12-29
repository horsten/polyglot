# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-29 08:10 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing `PR-95` `[OUTCOME]` (`5/9 CONFIRMED, 4/9 FALSIFIED` — `H_Implicit_Tikhonov_RollOff`), `training.homeostatic_per_matrix`, & `PR-96a/b/c` `2x2` Factorial `[PRE-REG]` (on top of `f49bc64`)
- **Disk Headroom**: Local NVMe `/` = **`56 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.5 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Run**: **`PR-86`** (`configs/llm_235m_d16_unified_gold_cool_condense_360k.yaml`, `196,000 -> 360,000` `11.80B`-Token Gold Marathon running `Law 12k`)
  - **Progress**: Passed **`s = 341,200 / 360,000` (`94.8%`, `11.18B` unique tokens — `val_bpb = 0.81339`, `ppl = 14.448`, `340k CORE = 0.1898`; ETA `~11:25 +0100` for `360k`)**
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Run**: Launching **`PR-96a / PR-96b / PR-96c`** (`47.21M d8 K = 3`, `0 -> 6,000` steps × 3 arms = `~72 min` total) — From-Scratch `2x2` Radial Geometry & Cold-Start Factorial (`{Global Cap, Per-Matrix Shape Caps} x {Standard Muon, EquiMuon}`) vs. Control `PR-66` (`1.03332 bpb`)
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded Milestones & Verifications
1. **`PR-95` (`Deep-Tail PolarExpress-12, l0 = "1e-6"`, Pre-Reg `f49bc64`)**: `5/9 CONFIRMED, 4/9 FALSIFIED` (`1.05M` `0.82069` vs. `PR-85b` `0.82069 bpb`; `2.10M` `0.82835` vs. `0.82837 bpb`; `CORE = 0.19227`; `W_live` `L0.o_proj` shell doubled `1.48% -> 3.09%` yet averaged out by `W_EMA` to `10.615` / `SRank = 15.21`), falsifying `H_L0_Spectral_Rescue` in favor of **`H_Implicit_Tikhonov_RollOff`** (`PE-8 l0 = 1e-3` sits right above raw-embedding Marchenko-Pastur batch noise).
2. **`PR-94` (`Angular Equipartition Muon`, Pre-Reg `1dbdc7f`)**: `6/9 CONFIRMED, 3/9 FALSIFIED` (`1.05M` `0.82066 bpb`, `2.10M` `0.82834 bpb`, `CORE = 0.19135`, `92/96` trunk shell `Max/Min = 1.170x, CoV = 0.0450`), proving **Endogenous Trunk Equipartition** under shared global homeostatic WD.
3. **Camera-Ready `Review 05` (Pass 2) & `Review 06` (`P1–P3`) Docs Integrated (`c1afce8`)**: Synchronized `ARCHITECTURE.md`, `OPTIMIZER_LAWS_AND_DYNAMICS.md`, `NOVELTY_AND_PRIOR_ART.md`, `references.bib`, and `EXECUTIVE_SUMMARY.md`.

## Queued Next
- Check **`PR-96a/b/c`** `2x2` factorial completion (`~09:25 +0100`, `> 1.8h` before `PR-86` finishes), followed by **`PR-86` `s = 360,000` (`11.80B`-token) Gold Marathon completion & full `2.10M` audit (`~11:25 +0100`)**.
