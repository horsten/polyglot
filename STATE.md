# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-30 14:01 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: Updating past `d088691` (native ATen `_weight_int4pack_mm_for_cpu` `35.9×` CPU `INT4` speedup + `PR-107 @ 48,000` milestone verified)
- **Disk Headroom**: Local NVMe `/` = **`53 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`1.8 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Running**: **`PR-107` — `234.94M d16 K* = 2` Chef's Torch Flagship** (`configs/llm_235m_d16_k2_equimuon_chefs_torch_60k.yaml`):
    - **`s = 48,000` (`Epoch-1` End — Pre-Reg `d942102` Item 2b CRUSHED by `7.1×`!)**: **`0.84900 bpb` (`2.78746` nats — `-14.22` mnats ahead of `EquiMuon` `PR-98 @ 48k` [`2.80168`] and `-17.30` mnats ahead of `StdMuon` `PR-70 @ 48k` [`2.80476`]!)**, **`22`-task `CORE = 0.16707` (`≥ 0.1600`)**, **`Clean-20 CORE = 0.18218`**, `carnot_thermal_gap = +0.01786`. Enters `49k..60k` laminar `Epoch-2` wrap (`carnot_monitor_carveout: true`), finishing `s = 60,000` `~16:10 +0100`!
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **IDLE** — ready for `4`-bit `W4g64` `QAT-Solidification` (`PR-111`) if requested!
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded Milestones & Verifications
1. **`PR-107` (`234.94M d16` Chef's Torch Flagship @ `s = 48,000`, Live on RTX 5090)**: Passed `Epoch-1` completion (`1.57B` tok) at **`0.84900 bpb` (`-14.22` mnats vs. `PR-98`, `-17.30` mnats vs. `PR-70`, `CORE = 0.1671`, `Clean-20 = 0.1822`)** — within `0.0010 bpb` of `PR-70`'s `60,000`-step endpoint `12,000` steps early!
2. **Native ATen CPU `INT4` Fused SIMD Fast Path (`WeightOnlyInt4Linear`)**: Wired `torch.ops.aten._weight_int4pack_mm_for_cpu` (`bfloat16`) into `WeightOnlyInt4Linear`, cutting `edge_26m_int4.pt` (`14 MB`) CPU Beam-4 latency **`35.9×` (`2,821.8 ms → ~78–95 ms`, `6.7 → ~210–242 tok/s`)** with zero export-format change!
3. **`PR-110` (`INT8`/`INT4` Seq2Seq Quantization & Physical Gracemont `N100`-Class Edge-CPU Study, `d088691`)**: Tied `W8A32` `+0.27..+0.70` mnats; `1`-E-core `2.03×–2.42×` `AVX-VNNI` Beam-4 speedup (`45.07` vs. `45.16` `64`-sent BLEU on `60.3M` under `--quantize int8`); `EquiMuon` `n = 4` `-20.88` mnats `W8A8` ($p = 0.0193^*$) & `-10.74` mnats `W4g64` ($p = 0.0243^*$).

## Queued Next
- **`~16:10 +0100`**: Score **`PR-107` `s = 60,000` completion** on RTX 5090 & launch **`60k -> 180k` `0`-ULP continuation** head-to-head against `PR-76`!
