# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-30 07:59 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing **`PR-108`** (`0/2 CONFIRMED, 2/2 FALSIFIED` — sharp regime boundary: Subspace-Torch belongs to un-gated `tikhonov_gate = 0` streaming Causal LLM [`PR-107` `-4.22` mnats ahead of `PR-98` @ `17k`!], whereas stacking it onto `tikhonov_gate = 1.5`, tight-cap `1.125 ||W_0||` Seq2Seq double-compresses `SRank` `65.83 -> 58.82`) `[OUTCOME]`
- **Disk Headroom**: Local NVMe `/` = **`53 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.0 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Running**: **`PR-107` — `234.94M d16 K* = 2` Chef's Torch Flagship** (`configs/llm_235m_d16_k2_equimuon_chefs_torch_60k.yaml`; at **`s = 17,000`**: **`0.89425 bpb` / `2.93601` nats — `-4.22` mnats ahead of `EquiMuon` `PR-98` and `-9.17` mnats ahead of `StdMuon` `PR-65`**, Clean `20`-Task `CORE` `0.1392 @ 12k -> 0.1464 @ 16k`, `Canary = 43.75%`; crosses `s = 24,000` milestone `~09:45 +0100`, finishes `60k` `~15:40 +0100`)
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Running**: **`PR-109a`** (`stdmuon_seed45_looped_nodrop_carnot_v42_60k`, `~07:53 -> 10:05 +0100`) $\longrightarrow$ automatically chaining into **`PR-109b`** (`equimuon_seed45_looped_nodrop_carnot_v42_60k`, `~10:05 -> 12:20 +0100` — `n = 4, df = 3` Seq2Seq `EquiMuon` statistical closure)
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded Milestones & Verifications
1. **`PR-107` (`234.94M d16` Chef's Torch Flagship @ `s = 17,000`, Live on RTX 5090)**: Accelerated from `+0.12` mnat @ `12k` to **`-4.22` mnats ahead of `EquiMuon` `PR-98` (`-9.17` mnats ahead of `PR-65`) at `s = 17,000`** (`0.89425 bpb`), with Clean `20`-Task `CORE` (`ex-CSQA, ex-BoolQ`) climbing monotonically `0.13924 @ 12k -> 0.14637 @ 16k`.
2. **`PR-108` (`60.31M` Seq2Seq `1-c` Trace-Norm Convex Torch, Pre-Reg `a8fcd34`)**: **`0/2 CONFIRMED, 2/2 FALSIFIED`**: `TEST_NLL = 1.31978` (`+12.04` mnats vs. `PR-100a`), `108-SRank = 58.82`, establishing that stacking Subspace-Torch onto `tikhonov_gate = 1.5` + tight `1.125 ||W_0||` Seq2Seq double-compresses `SRank`, isolating Subspace-Torch's domain to un-gated (`tikhonov_gate = 0`) streaming pretraining.
3. **`PR-106` (`47.21M` Un-Gated Trace-Norm `β=0.997, α=0.65`, Pre-Reg `989040d`)**: **`0/2 CONFIRMED, 2/2 FALSIFIED`**: Sealed the `2 × 2` Causal LLM Subspace-Torch factorial.

## Queued Next
- **Momentarily**: Cherry-pick per-run `CORE` step selector dashboard commit from `aeec7378` and regenerate `reports/llm_comparison.html`.
- **`~10:08 +0100`**: Check **`PR-107` `s = 24,000` pre-registered milestone** (`20k & 24k CORE` + `val_bpb` vs. `PR-98` & `PR-65`) on RTX 5090, and verify **`PR-109a -> PR-109b` turnover** on RTX 4090!
