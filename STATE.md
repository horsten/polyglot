# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-30 12:41 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: Updating past `27cab08` (`PR-109a..b` `n = 4` Seq2Seq `EquiMuon` statistical closure + `PR-110` Seq2Seq `INT8`/`INT4` & Gracemont `N100`-Class Edge-CPU pre-registration)
- **Disk Headroom**: Local NVMe `/` = **`58 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`1.9 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Running**: **`PR-107` — `234.94M d16 K* = 2` Chef's Torch Flagship** (`configs/llm_235m_d16_k2_equimuon_chefs_torch_60k.yaml`):
    - **`s = 40,000` (`1.31B` tok)**: **`0.85478 bpb` (`2.80645` nats — `-13.46` mnats ahead of `EquiMuon` `PR-98` and `-15.02` mnats ahead of `StdMuon` `PR-70`!)**, `22`-task `CORE = 0.16991 @ 36k / 0.16789 @ 40k` (already beating `PR-98 @ 60k` `0.16123` & `PR-76 @ 60k` `0.16314`), **Clean `20`-Task `CORE = 0.18453` (`≈ OpenAI GPT-2 Medium 355M` `0.1849`)**! Crosses `s = 48,000` `~13:55 +0100`, finishes `s = 60,000` `~16:15 +0100`.
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`) + Gracemont E-Cores (`CPUs 28–31`)**:
  - **Launching (post-commit)**: **`PR-110` — Cross-Scale (`25.8M..118.7M`), Cross-Activation (`SwiGLU` vs. `ReLU²`), & `EquiMuon` (`n = 4`) Seq2Seq Quantization (`W8A32`, `W8A8`, `ReLU²`-Safe Hybrid `W8A8`, `W4g64`) + `1`-Core / `4`-Core Gracemont `N100`-Class Edge-CPU Benchmark** + isolated branch subagent adding first-class `polyglot quantize` & `--quantize` CLI support.
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded Milestones & Verifications
1. **`PR-109a .. PR-109b` (`n = 4, df = 3` Seq2Seq `EquiMuon` Closure, Pre-Reg `a8fcd34`)**: **`1/2 CONFIRMED, 1/2 FALSIFIED`** (`0/1` falsification criterion triggered): `seed = 45` won by **`-5.49` mnats Held-Out `TEST` NLL (`1.30823` vs. `1.31372`)** and **`+0.100` `TEST` Beam-4 BLEU**, sealing **`4 / 4` seed wins on every metric**: `ΔTEST_NLL = -8.415 ± 2.064` mnats (**two-sided $p = 0.02665^* < 0.050$**), `ΔBLEU = +0.1225 ± 0.0349` (**$p = 0.03923^*$**), `ΔSRank = +2.003 ± 0.135` (**$p = 0.000659^{***}$**)!
2. **`PR-107` (`234.94M d16` Chef's Torch Flagship @ `s = 40,000`, Live on RTX 5090)**: Widened lead to **`-13.46` mnats vs. `PR-98` (`-15.02` mnats vs. `PR-70`)** with **`Clean-20 CORE = 0.18453`** (`ARC-Easy = 0.4347`, `ARC-Challenge = +0.1253`, `OpenBookQA = 0.1893`, `SQuAD = 0.2040`).
3. **`PR-108` (`60.31M` Seq2Seq `1-c` Trace-Norm Torch, Pre-Reg `a8fcd34`)**: **`0/2 CONFIRMED, 2/2 FALSIFIED`**: Isolated Subspace-Torch's regime boundary to un-gated (`tikhonov_gate = 0`) streaming web pretraining.

## Queued Next
- **`~13:05 +0100`**: Score **`PR-110` (`INT8`/`INT4` Seq2Seq Quantization & `N100`-Class Edge-CPU Benchmark)**, review isolated branch subagent `polyglot quantize` CLI package, and evaluate whether `QAT-Solidification` (`PR-111`) is warranted on RTX 4090!
- **`~13:55 +0100` / `~16:15 +0100`**: Score **`PR-107` `s = 48,000`** & **`s = 60,000`** on RTX 5090 and continue `60k -> 180k`!
