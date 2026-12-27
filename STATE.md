# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-27 20:11 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: `a70c04d` (+ process-ratchet turnover commit)
- **Disk Headroom**: Local NVMe `/` = **`57 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`3.0 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Run**: `PR-84b` (`configs/llm_235m_d16_condense_b_cool_carnot_190k.yaml`, Arm B: Continuous Intermediate Carnot Cooling `carnot_gap_min: 0.015 -> 0.0075`, zero pulses)
  - **Progress**: Launching `184,000 -> 190,000` (`~49.7k tok/s`, `67.5%` MFU, `13.1G` VRAM, deterministic=True), ETA `~21:20 +0100`
  - **Completed Control (`PR-84a`)**: `190k val_bpb = 0.82264` (`val_loss = 2.70090`, `-2.20` mnats), `CORE: 0.1883 (184k) -> 0.1804 (186k) -> 0.1802 (188k) -> 0.1801 (190k)` (`mean = 0.18023`, `2/2` pre-reg control predictions **`CONFIRMED`**!)
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Run**: `PR-82` (`configs/llm_235m_d16_unified_looped_k3_relusq_carnot_24k.yaml`, `234.97M` `d16 K=3` `16L×3 -> 44L_eff`)
  - **Progress**: `step ~15,200 / 24,000` (`27.95k tok/s`, `69.0%` MFU, `11.0G` VRAM; crossed `PR-64` `0.9205` at `s ~ 11,590` = `2.07x` multiplier; broke `< 0.900 bpb` at `15k val_bpb = 0.89999`), ETA `~23:35 +0100`
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded `[OUTCOME]`s (`docs/RESEARCH_LOG.md`)
1. **`PR-76` (`234.94M` `Polyglot Unified d16 Gold @ 180k`, `5.90B` tok, Pre-Reg `36966cf`)**: `11/12 CONFIRMED, 1/12 FALSIFIED` — `180k val_bpb = 0.82393` (`ppl = 14.96 < 15.0`), `2.10M`-tok `0.83161`, `T*_val = 0.9793`, `CORE = 0.1806` peak (`4/4` task realization jumps confirmed); stretch `CORE >= 0.1850` at `5.90B` tok not reached at `180k` (crossed at `184k` `CORE = 0.1883` after one Wake-Consolidate stroke).
2. **`PR-81` (`110.15M` `d12 K*=3` `60k -> 62k` Solidification, Pre-Reg `3491011`)**: `2.10M`-tok `val_bpb = 0.88643 <= 0.8865` (`CONFIRMED`), `1.05M`-tok `0.87912`, `gap = +0.00038` (`97.8%` collapse), `CORE = 0.1466` (`Law 12i` `99.5%+` online self-solidification).
3. **`PR-80` (`110.17M` `d12 K=4` `42L_eff @ 24k`, Pre-Reg `3fd1e08`)**: `7/8 CONFIRMED, 1/8 FALSIFIED` — `24k val_bpb = 0.90194` (`-9.07` mnats below `K=3`, geometric contraction `q = 0.533`), `CORE = 0.1122 < 0.1290` (`FALSIFIED`, uncovering `Law 14f` Pass-4 shared-operator attractor resonance -> `K* = 3` optimum).

## Queued Next Runs & Turnovers
1. **RTX 5090 (`%1`) — Remaining Arms of 4-Way Wake-Consolidate Study (`PR-84a..d`, Pre-Reg `a70c04d`)**:
   - *(Done)* `PR-84a` Control (`190k: 0.82264 bpb`, `CORE = 0.1801`)
   - *(Active)* `PR-84b` (`carnot_gap_min = 0.0075` continuous intermediate cooling)
   - *(Next)* `PR-84c` (`Condense 2k: M=0.50, E=0.50, N=0.00` substrate-aware fractional condensation)
   - *(Next)* `PR-84d` (`Condense 2k: Full 1.00` all-param Wake-Consolidate snap)
   - Matched `190k -> 191k` `T -> 0` solidification gate + `2.10M`-tok `T*_val` + `SRank` + `CORE` audit before committing RTX 5090 to the `360k` Gold marathon.
2. **RTX 4090 (`%3`)**: Audit `PR-82` at `s = 24,000` (`audit_pr52_pr53_llm.py --device 4090`).
