# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-30 14:07 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: Committing `PR-111a/b` (`47M` `n = 3` Chef's Torch multi-seed proof on RTX 4090) past `80f6d1c`
- **Disk Headroom**: Local NVMe `/` = **`58 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`1.8 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Running**: **`PR-107` — `234.94M d16 K* = 2` Chef's Torch Flagship** (`configs/llm_235m_d16_k2_equimuon_chefs_torch_60k.yaml`):
    - **`s = 48,000` (`Epoch-1` End — Pre-Reg `d942102` Item 2b CRUSHED by `7.1×`!)**: **`0.84900 bpb` (`2.78746` nats — `-14.22` mnats ahead of `EquiMuon` `PR-98` and `-17.30` mnats ahead of `StdMuon` `PR-70`!)**, `22`-task `CORE = 0.16707`, `Clean-20 = 0.18218`. Crosses `s = 48,800` `Epoch-2` wrap cleanly; finishes `s = 60,000` `~16:15 +0100`.
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Launching (post-commit)**: **`PR-111a` (`seed = 43`) $\to$ `PR-111b` (`seed = 44`)** (`scripts/run_pr111_torch_multiseed_4090.sh`, `~48 min` total, sealing `n = 3` `df = 2` multi-seed statistical significance of `(1 - c)` Trace-Normalized Convex Subspace-Torch + unified same-GPU `5,500`-item `CORE` across `{42, 43, 44}`).
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded Milestones & Verifications
1. **Native ATen CPU `INT4` Fused SIMD Fast Path (`commit 80f6d1c`)**: Wired `torch.ops.aten._weight_int4pack_mm_for_cpu` (`bfloat16`) into `WeightOnlyInt4Linear`, cutting `edge_26m_int4.pt` (`14 MB`) one-shot CLI Beam-4 latency **`23×` (`2,821.8 ms → 122.4 ms`, `155.3 tok/s`)** and warm decode **`35.9×` (`78.5 ms`, `242.1 tok/s`)**!
2. **`PR-107` (`234.94M d16` Chef's Torch Flagship @ `s = 48,000`, Live on RTX 5090)**: Passed `Epoch-1` completion at **`0.84900 bpb` (`-14.22` mnats vs. `PR-98`, `-17.30` mnats vs. `PR-70`, `CORE = 0.1671`, `Clean-20 = 0.1822`)**!
3. **`PR-110` (`INT8`/`INT4` Seq2Seq Quantization & Physical Gracemont `N100`-Class Edge-CPU Study, `d088691`)**: Tied `W8A32` `+0.27..+0.70` mnats; `1`-E-core `2.03×–2.42×` `AVX-VNNI` Beam-4 speedup (`45.07` vs. `45.16` `64`-sent BLEU on `60.3M` under `--quantize int8`); `EquiMuon` `n = 4` `-20.88` mnats `W8A8` ($p = 0.0193^*$) & `-10.74` mnats `W4g64` ($p = 0.0243^*$).

## Queued Next
- **`~14:58 +0100`**: Score **`PR-111a` & `PR-111b` (`47M` `n = 3` Chef's Torch multi-seed proof)** on RTX 4090 and verify **`PR-107` `50k..52k` `Epoch-2` laminar carveout (`0` monitor collision!)** on RTX 5090!
- **`~16:15 +0100`**: Score **`PR-107` `s = 60,000` completion** on RTX 5090 & launch **`60k -> 180k` `0`-ULP continuation** head-to-head against `PR-76`!
