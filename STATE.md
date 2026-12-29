# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-29 01:32 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing `Review 06` `P1/P2/P3` GPU verification results (`outputs/08_*`) & live `PR-94` launch snapshot (on top of `50f2bda`)
- **Disk Headroom**: Local NVMe `/` = **`56 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.6 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Run**: **`PR-86`** (`configs/llm_235m_d16_unified_gold_cool_condense_360k.yaml`, `196,000 -> 360,000` `11.80B`-Token Gold Marathon running `Law 12k`)
  - **Progress**: Passed **`s = 307,700 / 360,000` (`10.08B` unique tokens — crossed `10B` tokens! `s = 300k` milestone `3/3 CONFIRMED`: `0.81474 bpb`, `ppl = 14.512`, `CORE = 0.1877`, `SRank = 126.64`; `50.3k tok/s`, ETA `~05:25 +0100` for `360k`)**
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Run**: **`PR-94`** (`configs/llm_235m_d16_condense_j_equimuon_cool_1k_196k.yaml`, `234.94M` `d16 K* = 2` `184,000 -> 196,000` **Angular Equipartition Muon** `optim.muon_equipartition: true` vs. `PR-85b`)
  - **Progress**: Launched cleanly (`0-ULP` bit-exact `184,000` baseline `val_bpb = 0.82330, CORE = 0.1943`), ETA `~04:20 +0100`
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded Milestones & Verifications
1. **`Review 06` RTX 4090 `P1 / P3 / P2` Suite (`outputs/08_post_review_p1_p2_p3_4090.txt`)**: `P1` proved `Law 12m` is `100%` dynamical (`I_inst = -0.034 / +0.087` mnat $\approx 0$) and verified `final_norm` (`+0.18` mnat cost) vs. `inner_loop_norms` (`-0.08` mnat gain); `P3` separated `-13.67`-mnat knife-edge NLL gain from `+1.65`-mnat matched-norm random damage; `P2` proved `PR-88b` (`p = 0.23`) and `PR-91 vs 92` (`p = 0.70`) `CORE` diffs are noise and `d12 K=3->4` `BoolQ` shift vanishes under `0.62`-prior calibration (`-0.2211 -> -0.2211`, `AUC 0.4875 -> 0.4935`).
2. **`PR-93` (`M=1.00, E=1.00, N=0.00`, Pre-Reg `b2f2665`)**: `5/7 CONFIRMED, 2/7 FALSIFIED` (`0.82072 bpb`, `2.10M = 0.82842`, `< 1k`-step stiff-mode thermal re-equilibration, `-2.09` mnats ahead of `N=1.0` `PR-84d`).
3. **`PR-86 @ 300,000` (`9.83B`-Token Iso-`GPT-2` Milestone, Pre-Reg `80df5a2`)**: `3/3 CONFIRMED` (`0.81474 bpb`, `ppl = 14.512`, `CORE = 0.1877`, `SRank = 126.64`).

## Queued Next
- Midpoint check on **`PR-94` (`s = 190,000`)** & **`PR-86` (`s ~ 318,000`)** (`~03:00 +0100`), followed by `PR-94` `196,000` scoring (`~04:20 +0100`) and `PR-86` `360,000` (`11.80B`-token) marathon completion (`~05:25 +0100`).
