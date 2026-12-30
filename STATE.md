# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-30 05:33 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing **`PR-104`** (`1/2 CONFIRMED, 1/2 FALSIFIED` — cross-architecture double-lock on "Bake First, Torch Later": un-gated `t=0` Torch across Seq2Seq's `7.5k`-step `Phase-1` plateau collapsed `108-SRank` `65.83 -> 57.43` and hurt `TEST` NLL `+8.07` mnats) `[OUTCOME]` + **`PR-108` & `PR-109a..b`** (Seq2Seq `1-c` Trace-Norm Convex Torch & `seed=45` `n=4, df=3` `EquiMuon` statistical closure) `[PRE-REG]`
- **Disk Headroom**: Local NVMe `/` = **`58 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.0 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Running**: **`PR-107` — `234.94M d16 K* = 2` Chef's Torch Flagship** (`configs/llm_235m_d16_k2_equimuon_chefs_torch_60k.yaml`, `core_every = save_every = 4,000`; passed `s = 4,000` at **`1.02026 bpb, CORE = 0.08049`** [`+1.92 pp` over `PR-65`'s `0.06134`, `-0.82` mnat ahead of `PR-98`] and `s = 5,000` at **`1.00028 bpb`** [`-9.28` mnat ahead of `PR-65`]; finishes `60k` `~15:40 +0100`)
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Launching**: **`PR-108`** (`equimuon_subspace_torch_tracenorm_carnot_seed43_60k`, `~2.2h`) $\longrightarrow$ **`PR-109a`** (`stdmuon_seed45`, `~2.2h`) $\longrightarrow$ **`PR-109b`** (`equimuon_seed45`, `~2.2h` — `n = 4, df = 3` statistical closure)
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded Milestones & Verifications
1. **`PR-107` (`234.94M d16` Chef's Torch Flagship @ `s = 4k..5k`, Live on RTX 5090)**: Zero early hot-baking drag (`-0.82` mnat @ `4k`, `-0.37` mnat @ `5k` ahead of `EquiMuon` `PR-98`; `-9.28` mnats ahead of `StdMuon` `PR-65 @ 5k`) and **`s = 4,000` `5,500`-item `CORE = 0.08049` (`+1.92 pp` / `+31%` over `PR-65 @ 4k`'s `0.06134`)** as Carnot begins cooling (`c: 1.0 -> 0.826`).
2. **`PR-104` (`60.31M` Seq2Seq Un-Gated Iso-Energy Subspace-Torch, Pre-Reg `6d75fbc`)**: **`1/2 CONFIRMED, 1/2 FALSIFIED`**: `TEST_NLL = 1.31581` (`+8.07` mnats vs. `PR-100a`, `T* = 1.0125`), `108-SRank = 57.43` (`-8.40` modes/mat collapse), triggering Falsification Criterion 2 and launching `1-c` Carnot-Coupled Trace-Norm `PR-108`.
3. **`PR-106` (`47.21M` Un-Gated Trace-Norm `β=0.997, α=0.65`, Pre-Reg `989040d`)**: **`0/2 CONFIRMED, 2/2 FALSIFIED`**: Sealed the `2 × 2` Causal LLM Subspace-Torch factorial (`48-SRank = 69.59` vs. `78.52`, `+4.86` mnat worse than `1-c`-gated `PR-105b`).

## Queued Next
- **`~07:48 +0100`**: Score **`PR-108` (`60k`)** on RTX 4090 (as `PR-109a` starts) and check **`PR-107` (`12k` & `16k` `CORE` + cooling acceleration)** on RTX 5090!
- **`~12:15 +0100`**: Score **`PR-109a` & `PR-109b` (`n = 4, df = 3` Seq2Seq `EquiMuon` statistical closure)** on RTX 4090 and check **`PR-107` (`~40k` `CORE` & `val_bpb`)** on RTX 5090!
