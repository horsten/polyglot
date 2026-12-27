# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-27 23:20 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: updating with `PR-82` `[OUTCOME]` + `PR-84{a,b,c}_solid_191k` configs
- **Disk Headroom**: Local NVMe `/` = **`~55 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.9 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Run**: `PR-84d` (`configs/llm_235m_d16_condense_d_full_snap_190k.yaml`, Arm D: Cyclic `2k`-Step Full All-Param Condensation `M=1.00, E=1.00, N=1.00` at `carnot_gap_min=0.015`)
  - **Progress**: `step ~186,400 / 190,000` (`48.4k tok/s`, `65.7%` MFU, `13.1G` VRAM), ETA `~23:58 +0100`
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Run**: Parallel Matched `+1,000`-Step (`190,000 -> 191,000`) Zero-Temperature Solidification + `2.10M`-Tok `T*_val` / `SRank` / `5,500`-Item `CORE` Gate Chain (`PR-84a_solid_191k -> PR-84b_solid_191k -> PR-84c_solid_191k`), ETA `~00:05 +0100`
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded `[OUTCOME]`s (`docs/RESEARCH_LOG.md`)
1. **`PR-82` (`234.97M` `d16 K=3` `44L_eff @ 24k`, Pre-Reg `f0292a4`)**: `5/7 CONFIRMED, 2/7 FALSIFIED` — `24k val_bpb = 0.87296` (`-16.8` mnats below `K=2` `PR-65`), `2.10M`-tok `0.88049`, `T*_val = 0.9877`, `ffn_by_pass = [0.8720, 0.9520, 1.0233]`; `CORE = 0.1396 < 0.1410` (`BoolQ = -0.347` `44L_eff` resonance) & `s = 11,592 > 11,400` (`2.07x` multiplier), resolving `Law 14f` in favor of **`H2: L_eff* ~ 30-32`** (`K* = 2` = `30L_eff` optimal at `d16`).
2. **`PR-76` (`234.94M` `Polyglot Unified d16 Gold @ 180k`, `5.90B` tok, Pre-Reg `36966cf`)**: `11/12 CONFIRMED, 1/12 FALSIFIED` — `180k val_bpb = 0.82393` (`ppl = 14.96 < 15.0`), `CORE = 0.1806` peak (`4/4` task jumps).
3. **`PR-81` (`110.15M` `d12 K*=3` `60k -> 62k` Solidification, Pre-Reg `3491011`)**: `2.10M`-tok `val_bpb = 0.88643 <= 0.8865` (`CONFIRMED`), `gap = +0.00038`, `CORE = 0.1466` (`Law 12i`).

## Completed `PR-84` Online Arms (`184k -> 190k` Before `191k` Solidification)
- `PR-84a` (Control, `gap=0.015`): `0.82264 bpb` (`2.70090` nats), `CORE = 0.1801`, `Canary = 56.2%`
- `PR-84b` (Cool Carnot, `gap=0.0075`): **`0.82197 bpb` (`2.69872` nats, `-2.18` mnats vs Control!)**, `CORE = 0.1855`, `Canary = 56.2%`
- `PR-84c` (Condense 2k `M=0.5/E=0.5/N=0`): `0.82232 bpb` (`2.69987` nats, `-1.03` mnats vs Control), **`CORE = 0.1862` (`+61` pts vs Control!)**, **`Canary = 62.5%`**

## Queued Next
- Complete `PR-84d` (`~23:58`) & `PR-84d_solid_191k` (`~00:10`), compare all 4 online + solidified arms (`val_bpb`, `T*_val`, `SRank`, `CORE`), and probe hybrid/interval physics or launch the optimal `360k` Gold flagship on RTX 5090.
