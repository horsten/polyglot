# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-29 11:42 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing `PR-86` `360k` `[OUTCOME]` (`0.81296 bpb`, `9/11 CONFIRMED`, `0/2` falsification gates triggered), `PR-97` `6k/12k` `-13.53/-9.26`-mnat interim confirmation, & `PR-98` (`234.94M d16 K=2` `0->60k` From-Scratch `EquiMuon`) `[PRE-REG]` (on top of `bece972`)
- **Disk Headroom**: Local NVMe `/` = **`67 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.4 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Run**: Launching **`PR-98`** (`configs/llm_235m_d16_k2_equimuon_carnot_60k.yaml`, `234.94M d16 K* = 2`, `0 -> 60,000` steps = `1.966B` tokens) — 3rd-Scale (`6.62x` `47M` circuit) Verification & Next-Gen Foundation Build of **From-Scratch `EquiMuon` + Global Sphere Cap** vs. `PR-65/70` (`0.87807 / 0.84800 bpb`)
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Run**: **`PR-97`** (`configs/llm_110m_d12_k3_equimuon_carnot_24k.yaml`, `110.15M d12 K = 3`, `0 -> 24,000` steps = `786.43M` tokens)
  - **Progress**: Passed **`s = 12,000 / 24,000` (`50.0%` — `6k`: `-13.53` mnats ahead [`1.00355` vs `1.00766 bpb`, `CORE 0.0867` vs `0.0779`]; `12k`: `-9.26` mnats ahead [`0.94253` vs `0.94536 bpb`, `CORE 0.1084` vs `0.1003`]; ETA `~13:30 +0100` for `24k`)**
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded Milestones & Verifications
1. **`PR-86` (`234.94M d16 Gold` `11.80B`-Token Marathon Completed, Pre-Reg `80df5a2`)**: `9/11 CONFIRMED, 2/11 FALSIFIED` (`0/2` falsification gates triggered), setting all-time records **`1.05M val_bpb = 0.81296` (`ppl = 14.428`)**, **`2.10M val_bpb = 0.82075` (`T*_val = 0.9780`)**, `SRank = 126.20`, `330k` peak **`CORE = 0.19210`**, and `240k..360k` `25`-eval mean **`CORE = 0.18700 > GPT-2 Medium 355M`**.
2. **`PR-97` (`110.15M d12 K=3` From-Scratch `EquiMuon`, Pre-Reg `bece972`)**: `2/2` early/midpoint milestones `CONFIRMED` by `> 2.3x` (`-13.53` mnats @ `6k`, `-9.26` mnats @ `12k`, `+0.81..+0.88 pp CORE`).
3. **`PR-96a/b/c` (`47.21M d8 K=3` `2x2` Factorial, Pre-Reg `291c420`)**: Uncovered the **Bilinear Compact-Injector Gauge Law** (`PR-96b` `-9.98` mnats on `1.05M`, `-9.92` mnats on `2.10M` at `T*_val = 0.9933`).

## Queued Next
- **`PR-97` `s = 24,000` Completion & Full `2.10M` Audit on RTX 4090 (`~13:30 +0100`)** + simultaneous **`PR-98` `s = 6,000..9,000` 3rd-Scale Milestone Readout on RTX 5090**.
