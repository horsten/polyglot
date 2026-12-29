# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-29 14:06 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing `PR-97` `24k` `[OUTCOME]` (`7/8 CONFIRMED, 1/8 FALSIFIED`, `-5.82` mnat `1.05M` / `-5.67` mnat `2.10M`), `PR-98` `6k/12k` `-10.97/-8.99`-mnat 3rd-scale confirmation (`12k CORE = 0.1252 > GPT-2 124M`), & `PR-99a..g` (`n = 3` paired seeds + `3-Matrix SwiGLU` vs. `2-Matrix ReLU²` Compact-Injector Gauge suite) `[PRE-REG]` (on top of `f46652f`)
- **Disk Headroom**: Local NVMe `/` = **`57 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.4 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Run**: **`PR-98`** (`configs/llm_235m_d16_k2_equimuon_carnot_60k.yaml`, `234.94M d16 K* = 2`, `0 -> 60,000` steps = `1.966B` tokens)
  - **Progress**: Passed **`s = 12,000 / 60,000` (`20.0%` — `6k`: `-10.97` mnats ahead [`0.98298` vs `0.98632 bpb`, `CORE = 0.1019`]; `12k`: `-8.99` mnats ahead [`0.92029` vs `0.92302 bpb`, `CORE = 0.12522 > OpenAI GPT-2 124M` `0.1139`!]; `~50.2k tok/s`, ETA `~16:15 +0100` for `24k`, `~21:55 +0100` for `60k`)**
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Run**: Launching **`PR-99a .. PR-99g`** (`7 x 6,000`-step `47.21M d8 K = 3` runs = `~2.75h` total: `1`-line-diff `n = 3` `df = 2` paired seeds `seed in {42, 43, 44}` on `ReLU²` + iso-param `3-Matrix SwiGLU` `d_ff = 1792` `{StdMuon, EquiMuon}` mechanism test, auto-archiving each completed arm via `ionice -c 3`)
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded Milestones & Verifications
1. **`PR-97` (`110.15M d12 K=3` From-Scratch `EquiMuon` `0 -> 24,000`, Pre-Reg `bece972`)**: `7/8 CONFIRMED, 1/8 FALSIFIED` (`0/1` falsification gates triggered, passing by `2.91x`): `-5.82` mnats @ `24k` on `1.05M` (`0.90293` vs `0.90471 bpb`) & `-5.67` mnats on `2.10M` (`0.91020` vs `0.91192 bpb`) at `-4.0%` lower action (`o_proj + w_out` sq share `22.02% -> 0.63%`, `w_in: 51.70% -> 63.63%`, `w_in SRank +21.7%`, `72`-mat `SRank: 103.04 -> 106.87`, `0.62`-prior cal `BoolQ +6.32 pp` & `ROC-AUC: 0.4875 -> 0.5321`).
2. **`PR-98` (`234.94M d16 K*=2` From-Scratch `EquiMuon`, Pre-Reg `0dad6fd`)**: `2/2` early/quarter-horizon milestones `CONFIRMED` (`-10.97` mnats @ `6k`, `-8.99` mnats @ `12k`, `12k CORE = 0.12522 > GPT-2 124M`).
3. **`PR-86` (`234.94M d16 Gold` `11.80B`-Token Marathon Completed, Pre-Reg `80df5a2`)**: `9/11 CONFIRMED, 2/11 FALSIFIED` (`0/2` falsification gates triggered), setting all-time records `1.05M val_bpb = 0.81296` (`ppl = 14.428`), `2.10M val_bpb = 0.82075`, `330k` peak `CORE = 0.19210`, and `25`-eval mean `CORE = 0.18700 > GPT-2 Medium 355M`.

## Queued Next
- **`PR-99a..g` Completion & `df = 2` Paired-$t$ + `SwiGLU` vs. `ReLU²` `2.10M` Audit on RTX 4090 (`~16:50 +0100`)** + **`PR-98` `s = 24,000` Halfway Milestone Readout on RTX 5090 (`~16:15 +0100`)**, followed by packaging `reviews/07_EquiMuon_Bilinear_Gauge_and_Implicit_Tikhonov/` once `PR-98` reaches `60,000`.
