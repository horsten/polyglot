# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-30 15:11 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: Scoring `PR-111a/b` (`47M` `n = 3` Subspace-Torch residence audit) + integrating SFT/Chat (`3b039f3`), SFT dashboard telemetry, & 13-Subphase GPU Profiler (`8bcf9fc`) onto `main`
- **Disk Headroom**: Local NVMe `/` = **`55 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`1.8 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Running**: **`PR-107` — `234.94M d16 K* = 2` Chef's Torch Flagship** (`configs/llm_235m_d16_k2_equimuon_chefs_torch_60k.yaml`):
    - **`s = 48,000 -> 54,000`**: Reached **`0.8464 bpb` (`2.7788` nats) at `s = 53,000`** (`12,000` steps ahead of `PR-76 @ 65k`!), laminar `Epoch-2` wrap (`0` monitor collision); finishes `s = 60,000` `~16:15 +0100`.
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **IDLE -> Running Live Multi-Scale GPU Training Pipeline & Optimizer Profiler Sweep** (`scripts/run_gpu_training_profile.sh`: `47M PR-105b`, `110M PR-97`, `235M PR-107` + `--ablate` + `loss_chunk_tokens=8192`).
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded Milestones & Verifications
1. **`PR-111a .. PR-111b` (`47M` `n = 3` Subspace-Torch Multi-Seed Audit, `0 / 2 CONFIRMED, 2 / 2 FALSIFIED`)**: `3 / 3` seeds improved `2.10M` `VAL` NLL (`[-1.64, -0.54, -0.96]` mnats, `mean = -1.045 ± 0.320` mnats, $t_2 = -3.270$, two-sided $p = 0.0822 \ge 0.050$, `Clean-20 ΔCORE = +0.0022 ± 0.0054`) because `47M @ 6k` accumulates only `1,962` effective `(1 - c)` steps (`5.9 × τ_333`) vs. `43,723` effective `(1 - c)` steps (`131.2 × τ_333` + `l0 = 1e-4`) in `235M` `PR-107`.
2. **SFT/Chat (`3b039f3`) & 13-Subphase GPU Profiler (`8bcf9fc`) Completed & CPU-Verified (`282 passed`)**: Decoupled `--base` + `--config` YAML SFT presets (`sft_chat_quick.yaml`, `sft_full_nanochat_mix.yaml`), `ChatCORE`, CLI/SSE Web Chat with AST-safe Python calculator, SFT dashboard integration, and `polyglot-llm profile`.
3. **`PR-110` & Native ATen `INT4` CPU Fast Path (`commits d088691, 80f6d1c`)**: `23×` faster cold CLI `INT4` CPU translation (`122.4 ms`, `155.3 tok/s`), `2.03×–2.42×` `1`-E-core `AVX-VNNI` `INT8` Beam-4 speedup, and `n = 4` `EquiMuon` `-20.88` mnats `W8A8` ($p = 0.0193^*$) & `-10.74` mnats `W4g64` ($p = 0.0243^*$).

## Queued Next
- **`~15:15 +0100`**: Run **`scripts/run_gpu_training_profile.sh`** on RTX 4090 across `47M / 110M / 235M` and design data-backed deterministic fused optimizer/post-step kernels (with mandatory `0`-ULP CUDA stop/resume parity & matched-seed A/B gates).
- **`~16:15 +0100`**: Score **`PR-107` `s = 60,000` completion** on RTX 5090 & launch **SFT + interactive chat validation on `PR-107 @ 60k`** (*before* extending `60k -> 180k`)!
