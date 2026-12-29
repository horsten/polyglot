# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-29 09:38 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing `PR-96a/b/c` `[OUTCOME]` (**`-9.98`-mnat From-Scratch `EquiMuon` Bilinear Gauge Breakthrough!**) & `PR-97` (`110.15M d12 K=3` `0->24k` Scale-Up) `[PRE-REG]` (on top of `291c420`)
- **Disk Headroom**: Local NVMe `/` = **`56 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.4 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Run**: **`PR-86`** (`configs/llm_235m_d16_unified_gold_cool_condense_360k.yaml`, `196,000 -> 360,000` `11.80B`-Token Gold Marathon running `Law 12k`)
  - **Progress**: Passed **`s = 349,100 / 360,000` (`97.0%`, `11.44B` unique tokens — `val_bpb = 0.81321`, `val_loss = 2.66994`, `ppl = 14.439`; ETA `~11:25 +0100` for `360k`!)**
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Run**: Launching **`PR-97`** (`configs/llm_110m_d12_k3_equimuon_carnot_24k.yaml`, `110.15M d12 K = 3`, `0 -> 24,000` steps = `786.43M` tokens) — Scale-Up (`2.80x` 2D circuit) & `4x`-Horizon Verification of **From-Scratch `EquiMuon` + Global Sphere Cap** vs. on-4090 Control `PR-78` (`0.90471 bpb`)
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded Milestones & Verifications
1. **`PR-96a/b/c` From-Scratch `2x2` Factorial (`3/6 CONFIRMED, 3/6 FALSIFIED`, Pre-Reg `291c420`) — Bilinear Compact-Injector Gauge Law Discovered!**: From-scratch **`EquiMuon` + Global Sphere Cap (`PR-96b`)** beat Control `PR-66` by **`-9.98` millinats on `1.05M` (`1.03332 -> 1.03028 bpb`)** and **`-9.92` mnats on `2.10M` (`1.04032 -> 1.03729 bpb`, `T*_val = 0.9933`)**, lifting `48`-mat `SRank` (`78.16 -> 81.68`), `L0.o_proj SRank` (`18.20 -> 51.75`), and `Pass3 - Pass1` (`+0.0532 -> +0.1195`) by keeping `1/\sqrt{2L}` output projectors radially compact (`mean_o = 5.58`) and reallocating `64.76%` of squared Frobenius cap into `ReLU²` `FFN_in` (`~2/3` Lagrange optimum); Per-Matrix Caps hurt both (`PR-96a` `+6.23` mnat, `PR-96c` `+12.64` mnat vs `96b`).
2. **`PR-95` (`Deep-Tail PolarExpress-12, l0 = "1e-6"`, Pre-Reg `f49bc64`)**: `5/9 CONFIRMED, 4/9 FALSIFIED` — proved `PolarExpress-8` (`l0 = 1e-3`) already acts as a free implicit Tikhonov noise gate on `Layer 0 Self-Attention`.
3. **`PR-94` (`Late-Resume EquiMuon 184k->196k`, Pre-Reg `1dbdc7f`)**: `6/9 CONFIRMED, 3/9 FALSIFIED` (`0.82066 bpb`, `CORE = 0.19135`) — proved Endogenous Trunk Equipartition once radii were already inflated by Standard Muon.

## Queued Next
- **`PR-86` `s = 360,000` (`11.80B`-Token) Gold Marathon Completion & Full `2.10M` Audit on RTX 5090 (`~11:25 +0100`)** + simultaneous **`PR-97` `s ~ 12,000` Midpoint Readout on RTX 4090**.
