# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-30 03:58 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing **`PR-105a..b`** (`1/4 CONFIRMED, 3/4 FALSIFIED`: `1-c` Carnot gating eliminated `100%` of early drag & lifted `CORE` to `0.0821 / 0.0785`, Trace-Norm `β=0.997` beat Raw `β=0.99` by `-0.80` mnat `1.05M` at cooler thermal gap) `[OUTCOME]` + **`PR-106`** (`18`-min 4th corner of `2x2`: Un-Gated `(1 - 0.997^m)` Trace-Norm `β=0.997, α=0.65`) `[PRE-REG]`
- **Disk Headroom**: Local NVMe `/` = **`63 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.1 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Launching**: **`PR-106`** (`configs/llm_47m_k3_equimuon_subspace_torch_tracenorm_6k.yaml`, `~18m`, `~03:58 -> 04:17 +0100`) — closing the `2 × 2` `(Raw-0.99 vs TraceNorm-0.997) × (Un-Gated vs 1-c Gated)` factorial, immediately followed at `~04:18 +0100` by launching the **`235M d16 K* = 2` Chef's Torch Flagship** (`0 -> 60,000` steps)!
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Running**: **`PR-104`** (`configs/equimuon_subspace_torch_isonorm_seed43_60k.yaml`, `60.31M` Seq2Seq `EquiMuon` + Iso-Energy Spatial Subspace-Torch, `~22k / 60k`, finishes `~05:15 +0100`)
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded Milestones & Verifications
1. **`PR-105a..b` (`47.21M` Carnot-Coupled Chef's Torch Gate, Pre-Reg `6dfc0eb`)**: **`1/4 CONFIRMED, 3/4 FALSIFIED`**: `1 - c` Carnot gating eliminated `100%` of `PR-101b`'s `+5.81`-mnat early drag (`+0.15 / -0.19` mnat @ `1.5k`), restored `w_in_sq` (`63.34% / 60.82%` vs. `55.84%`), and lifted `5,500`-item `CORE` to **`0.08208` (`105a`) / `0.07849` (`105b`)** (`+1.12 / +0.76 pp` over `PR-101b`), while Trace-Norm `β = 0.997` (`105b`) beat `105a` by `-0.80` mnat (`1.05M`) at a cooler thermal gap (`0.0523` vs `0.0543`) and higher Carnot LR (`3.43e-3` vs `3.08e-3`).
2. **`PR-102` (`234.94M d16 K*=2` `48k -> 60k` `carnot_monitor_carveout: true`, Pre-Reg `6c857a8`)**: **`2/4 CONFIRMED, 2/4 FALSIFIED`**: `100%` cured both Stroke 1 & Stroke 2 (`gap ∈ [+0.0168, +0.0181]`, `-1.39` mnat @ `53k`).
3. **`PR-103` (`60.31M` Asymmetric `SwiGLU-Enc + Wide ReLU²-Dec × EquiMuon`, Pre-Reg `6d75fbc`)**: **`1/3 CONFIRMED, 2/3 FALSIFIED`**: `VAL = 1.32330` (`-1.00` mnat vs. `PR-100a`), `TEST = 1.30970` (`-5.90` mnat vs. `PR-38`), `TEST` B4 `38.12 / 37.90`.

## Queued Next
- **`~04:18 +0100`**: Score **`PR-106`** (completing the `2 × 2` factorial) and immediately pre-register & launch the **`235M d16 K* = 2` Chef's Torch Flagship (`0 -> 60,000` steps)** on RTX 5090!
- **`~05:15 +0100`**: Score **`PR-104`** (`Seq2Seq Iso-Energy Subspace-Torch`) on RTX 4090.
