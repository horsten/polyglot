# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-29 04:42 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing `PR-94` `[OUTCOME]` (`6/9 CONFIRMED, 3/9 FALSIFIED`), `optim.muon_pe_l0`, & `PR-95` (`PolarExpress-12, l0="1e-6"`) `[PRE-REG]` (on top of `c1afce8`)
- **Disk Headroom**: Local NVMe `/` = **`56 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.5 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Run**: **`PR-86`** (`configs/llm_235m_d16_unified_gold_cool_condense_360k.yaml`, `196,000 -> 360,000` `11.80B`-Token Gold Marathon running `Law 12k`)
  - **Progress**: Passed **`s = 323,500 / 360,000` (`10.60B` unique tokens — broke sub-`0.8140` at `val_bpb = 0.81396`, `ppl = 14.475`, `320k CORE = 0.19001`; ETA `~11:30 +0100` for `360k`)**
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Run**: Launching **`PR-95`** (`configs/llm_235m_d16_condense_k_pe12_l0_1e6_cool_1k_196k.yaml`, `234.94M` `d16 K* = 2` `184,000 -> 196,000` **Deep-Tail `PolarExpress-12 (l0="1e-6")`** rescuing `Layer 0 Self-Attention` `SRank 6.75 / 14.97` vs. `PR-85b`) immediately after pre-registration commit
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded Milestones & Verifications
1. **`PR-94` (`Angular Equipartition Muon`, Pre-Reg `1dbdc7f`)**: `6/9 CONFIRMED, 3/9 FALSIFIED` (`1.05M` **`0.82066 bpb`** vs. `PR-85b` `0.82069`; `2.10M` **`0.82834 bpb`** vs. `0.82837`; `CORE = 0.19135`; `92/96` trunk shell `Max/Min = 1.170x, CoV = 0.0450`), proving **Endogenous Trunk Equipartition** under global homeostatic WD and uncovering **`Layer 0 Self-Attention` Spectral Starvation** (`SRank = 6.75 / 14.97` under `l0 = 1e-3`).
2. **Camera-Ready `Review 05` (Pass 2) & `Review 06` (`P1–P3`) Docs Integrated (`c1afce8`)**: Synchronized `ARCHITECTURE.md`, `OPTIMIZER_LAWS_AND_DYNAMICS.md`, `NOVELTY_AND_PRIOR_ART.md`, `references.bib`, and `EXECUTIVE_SUMMARY.md`.
3. **`Review 06` RTX 4090 `P1 / P3 / P2` Suite (`5f4d64f`)**: Proved `Law 12m` is `100%` dynamical (`I_inst ≈ 0`), separated `-13.67`-mnat knife-edge NLL gain from `+1.65`-mnat random damage, and confirmed `Law 12k` `CORE` noise parity + calibrated `BoolQ` invariance.

## Queued Next
- Midpoint check on **`PR-95` (`s = 190,000`)** & **`PR-86` (`s ~ 331,000`)**, followed by `PR-95` `196,000` scoring and `PR-86` `360,000` (`11.80B`-token) marathon completion.
