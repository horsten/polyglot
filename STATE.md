# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-30 04:23 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing **`PR-106`** (`0/2 CONFIRMED, 2/2 FALSIFIED` — cleanly sealing the `2 × 2` Subspace-Torch factorial: omitting `1-c` Carnot gating caused `+24.36` mnat `1k` drag, `48-SRank: 81.68 -> 69.59`, `w_in_sq = 51.20%`, `+4.86` mnat worse than `PR-105b`) `[OUTCOME]` + **`PR-107`** (**`234.94M d16 K* = 2` Chef's Torch Flagship**, `0 -> 60,000` steps) `[PRE-REG]`
- **Disk Headroom**: Local NVMe `/` = **`66 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.0 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Launching**: **`PR-107` — `234.94M d16 K* = 2` Chef's Torch Flagship** (`configs/llm_235m_d16_k2_equimuon_chefs_torch_60k.yaml`, `0 -> 60,000` steps = `1.966B` tokens; `EquiMuon` + `carnot_monitor_carveout: true` + `(1 - c)` Carnot-Coupled Trace-Normalized `β = 0.997, α = 0.55` Iso-Energy Convex Torch; `6k` milestone `~05:30 +0100`, `12k` `~06:40 +0100`, `60k` finish `~15:35 +0100`)
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Running**: **`PR-104`** (`configs/equimuon_subspace_torch_isonorm_seed43_60k.yaml`, `60.31M` Seq2Seq `EquiMuon` + Un-Gated Iso-Energy Subspace-Torch, `~34k / 60k`, finishes `~05:20 +0100`)
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded Milestones & Verifications
1. **`PR-106` (`47.21M` Un-Gated Trace-Norm `β=0.997, α=0.65`, Pre-Reg `989040d`)**: **`0/2 CONFIRMED, 2/2 FALSIFIED`**: Sealed the `2 × 2` factorial (`{PR-101b, 105a, 105b, 106}`), proving `(1 - c)` Carnot gating is causally essential (`+24.36` mnat `1k` drag, `48-SRank = 69.59` vs. `78.52`, `w_in_sq = 51.20%` vs. `60.82%`, `+4.86` mnats worse than `1-c`-gated `PR-105b` on `2.10M`) and deterministically triggering promotion of `(1 - c)` Trace-Normalized Convex Torch into **`PR-107` (`235M` Flagship)**.
2. **`PR-105a..b` (`47.21M` `1 - c` Carnot-Coupled Torch Gate, Pre-Reg `6dfc0eb`)**: **`1/4 CONFIRMED, 3/4 FALSIFIED`**: `1 - c` eliminated `100%` of early drag (`+0.15 / -0.19` mnat @ `1.5k`) and lifted `21-ex-BoolQ` `CORE` to **`0.1050` (`105a`) / `0.0973` (`105b`)** (both surpassing `PR-101a` `0.0947`, `PR-101b` `0.0828`, and `PR-96b` `0.0728`), while Trace-Norm `β = 0.997` (`105b`) beat `105a` by `-0.84` mnat (`1.05M`) at cooler thermal gap & higher Carnot LR.
3. **`PR-102` (`234.94M d16` `48k -> 60k` `carnot_monitor_carveout: true`, Pre-Reg `6c857a8`)**: **`2/4 CONFIRMED, 2/4 FALSIFIED`**: `100%` cured Stroke 1 & Stroke 2 (`gap ∈ [+0.0168, +0.0181]`), providing our clean uncorrupted `60k` laminar `EquiMuon` control (`0.84833 bpb` `1.05M`, `0.85584 bpb` `2.10M`, `CORE = 0.15968`).

## Queued Next
- **`~05:25 +0100`**: Score **`PR-104` (`60k`)** on RTX 4090 (freeing RTX 4090 for any Seq2Seq `1-c` Trace-Norm Torch or `seed=45` `df=3` paired-$t$ test!) and check **`PR-107` `s = 6,000`** milestone (`CORE` + hot-baking zero-penalty gate) on RTX 5090!
