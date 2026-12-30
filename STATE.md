# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-30 13:35 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: Committing `PR-110` `[OUTCOME]` + `polyglot quantize` / `--quantize` Edge-CPU CLI integration (`271 passed` CPU tests)
- **Disk Headroom**: Local NVMe `/` = **`53 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`1.8 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Running**: **`PR-107` — `234.94M d16 K* = 2` Chef's Torch Flagship** (`configs/llm_235m_d16_k2_equimuon_chefs_torch_60k.yaml`):
    - **`s = 44,000` (`1.44B` tok)**: **`0.85163 bpb` (`2.79609` nats — `-14.01` mnats ahead of `EquiMuon` `PR-98` and `-17.37` mnats ahead of `StdMuon` `PR-70`!)**, `22`-task `CORE = 0.15670` (`Clean-20 = 0.17458`; `40k` hit `Clean-20 = 0.18453`). Currently at `s ≈ 46,000 / 60,000` (`48k` milestone `~13:58 +0100`, `60k` finish `~16:15 +0100`).
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **IDLE** (`PR-110` GPU + Gracemont E-core benchmark completed at `13:30:49 +0100`) — ready for `PR-111` (`4`-Bit `W4g64` Quantization-Aware Solidification `QAT-Solidification` or `47M/110M` multi-seed/scale bridge)!
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded Milestones & Verifications
1. **`PR-110` (`INT8`/`INT4` Seq2Seq Quantization & Physical Gracemont `N100`-Class Edge-CPU Study, Pre-Reg `6d21a2e`)**: **`2/5 CONFIRMED, 3/5 FALSIFIED`**: Tied `W8A32` (`24.71 / 47.23 / 57.77 / 113.56 MiB`) is within **`+0.27..+0.70` mnats** of lossless (`+0.09 / +0.08` BLEU on `60.3M / 118.7M`); physical Gracemont `AVX-VNNI` `INT8` hit **`2.03×–2.42×` `1`-core Beam-4 speedup** (`236.1 tok/s` Greedy / `149.0 tok/s` Beam-4 on `4` `N100`-class E-cores at `25.8M`); pinpointed `SwiGLUFFN.w_down` as `94.7%` of global `W8A8` loss (`+125.48 -> +7.27` mnats via C++ per-token `w_down` wrapper in `--quantize int8`); and proved `EquiMuon` (`n = 4`) expands its `TEST` NLL lead `2.48×` under `W8A8` (`-20.88` mnats, $p = 0.0193^*$) and widens under `4`-bit `W4g64` (`-10.74` mnats, $p = 0.0243^*$).
2. **`PR-109a .. PR-109b` (`n = 4, df = 3` Seq2Seq `EquiMuon` Closure, Pre-Reg `a8fcd34`)**: **`4 / 4` seed wins**: `ΔTEST_NLL = -8.415 ± 2.064` mnats ($p = 0.02665^*$), `ΔBLEU = +0.1225 ± 0.0349` ($p = 0.03923^*$), `ΔSRank = +2.003 ± 0.135` ($p = 0.000659^{***}$).
3. **`PR-107` (`234.94M d16` Chef's Torch Flagship @ `s = 44,000`, Live on RTX 5090)**: Reached **`0.85163 bpb` (`-14.01` mnats vs. `PR-98`, `-17.37` mnats vs. `PR-70`)**!

## Queued Next
- **`~13:58 +0100`**: Score **`PR-107` `s = 48,000` (`Epoch-1` completion)** pre-registered milestone on RTX 5090!
- **RTX 4090 Option (`PR-111`)**: `4`-Bit `W4g64` (`13.1 / 25.1 / 30.6 MiB`) Straight-Through-Estimator Quantization-Aware Solidification (`QAT-Solidification`) on RTX 4090 (`~25–30` min)!
