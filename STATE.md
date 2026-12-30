# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-30 03:12 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: cherry-picked `1e33ef7` (`muon_torch_carnot_coupled`, `muon_torch_trace_norm`, `muon_torch_alpha`); committing **`PR-102`** (`2/4 CONFIRMED, 2/4 FALSIFIED`) & **`PR-103`** `[OUTCOME]`s + **`PR-105a .. PR-105b`** (`47M` Carnot-Coupled & Trace-Normalized Convex Subspace-Torch Gate) `[PRE-REG]`
- **Disk Headroom**: Local NVMe `/` = **`67 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.1 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Launching**: **`PR-105a`** (`llm_47m_k3_equimuon_subspace_torch_carnot_6k`, `~18m`) $\longrightarrow$ **`PR-105b`** (`llm_47m_k3_equimuon_subspace_torch_tracenorm_carnot_6k`, `beta = 0.997, alpha = 0.65`, `~18m`), immediately gating the **`235M d16 K* = 2` Chef's Torch Flagship** (`~03:50 +0100`)
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Running**: **`PR-104`** (`configs/equimuon_subspace_torch_isonorm_seed43_60k.yaml`, `60.31M` Seq2Seq `EquiMuon` + Iso-Energy Spatial Subspace-Torch, `0 -> 60,000`, `~03:02 -> 05:15 +0100`)
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded Milestones & Verifications
1. **`PR-102` (`234.94M d16 K*=2` `48k -> 60k` Counterfactual `carnot_monitor_carveout: true` Replay, Pre-Reg `6c857a8`)**: **`2/4 CONFIRMED, 2/4 FALSIFIED`**: `100%` eliminated both Stroke 1 (`gap ∈ [+0.0168, +0.0181]`, `lr_muon ≤ 4.90e-4`) and Stroke 2 (`10/10` windows `prog_1k > 0.0005`, leading `PR-98` by `-1.39` mnats at `53k`), while proving `PR-98`/`PR-70`'s lower `60k` endpoints (`2.78333`/`2.78414` vs. laminar `4.323e-4` `PR-102`'s `2.78527`, `2.10M = 0.85584 bpb, CORE = 0.15968, 96-SRank = 136.18`) stemmed from accidental post-collision Stroke-2 LR quenches (`lr_muon -> 3.6e-4`) and that laminar scalar `lr_muon` alone still jostles `54k CORE` (`0.15419`).
2. **`PR-103` (`60.31M` Exact Iso-Param Asymmetric `SwiGLU-Enc + Wide ReLU²-Dec × EquiMuon`, Pre-Reg `6d75fbc`)**: Beat `PR-100a` on `VAL` (`1.32330` vs. `1.32430`, `-1.00` mnat) and `StdMuon` `PR-38` by `-5.90` mnats on Held-Out `TEST` (`1.30970`, `T* = 1.0125`, `inj_sq = 1.19%`, `ffn_in_sq = 68.46%`), tying `PR-100a` statistically on `TEST` Beam-4 BLEU (`38.12 / 37.90`, `p = 0.58..0.99`) while trailing `PR-100a` by `+1.96` mnats on `TEST` NLL.
3. **`PR-101a..c` (`47.21M d8 K=3` Chef's Torch & `Muon-Focus` Tournament, Pre-Reg `6c857a8`)**: **`2/4 CONFIRMED, 2/4 FALSIFIED`**: `PR-101b` (`normalize_rms: true`) won by `-2.99` mnats (`1.05M`) / `-2.21` mnats (`2.10M`); saved `torch_drift_buf` + OU-Stiefel null audit uncovered the Three-Population Subspace Taxonomy (SVD-Free Hessian-Ravine Bounce Damping) and Trace-Normalized `beta = 0.997` Convex Torch (`7:1` `Drift/Cryst` contrast, `9%` valley variance).

## Queued Next
- **`~03:50 +0100`**: Audit & score **`PR-105a` & `PR-105b`** on RTX 5090, then either run one quick `47M` refinement if needed or immediately pre-register & launch the **`235M d16 K* = 2` Chef's Torch Flagship** (`0 -> 60k -> 180k -> 360k`)!
- **`~05:15 +0100`**: Score **`PR-104`** (`Seq2Seq Iso-Energy Subspace-Torch`) on RTX 4090.
