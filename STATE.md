# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-30 16:28 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: Scoring **`PR-107` @ `60,000`** (`0.84345 bpb / 2.76922`, `CORE = 0.1801 @ 56k / 0.1729 @ 60k` — `41.7%` more token-efficient than `PR-76`!) & launching **SFT Stage 1 (`sft_chat_quick.yaml`) $\to$ Stage 2 (`sft_full_nanochat_mix.yaml`)** on RTX 5090 (`scripts/run_sft_pr107_5090.sh`)
- **Disk Headroom**: Local NVMe `/` = **`57 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`1.8 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Launching**: **`scripts/run_sft_pr107_5090.sh`** on `PR-107` (`checkpoints_llm/llm_235m_d16_k2_equimuon_chefs_torch_60k/best.pt`):
    1. **Stage 1 (`configs/sft_chat_quick.yaml`, `500` steps, `~5–6 min`)**: Fast `SmolTalk + Identity` chat checkpoint `checkpoints_llm/sft_llm_235m_d16_k2_equimuon_chefs_torch_60k_chat_quick/best.pt` for immediate interactive chat on RTX 4090!
    2. **Stage 2 (`configs/sft_full_nanochat_mix.yaml`, `1` full epoch, `~45 min`)**: Full `1:1` `nanochat`-parity `SmolTalk + Identity×2 + MMLU×3 + GSM8K×4 + SimpleSpelling + SpellingBee` + Python calculator + `ChatCORE`.
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **IDLE / Reserved for Interactive Chat (`polyglot-llm chat --device 4090`) & Live CUDA Verification of Fused 3D `EquiMuon / Subspace-Torch / EMA` Subagent (`39366672`)**.
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded Milestones & Verifications
1. **`PR-107` (`234.94M d16 K* = 2` Chef's Torch Flagship @ `s = 60,000`, `3 / 5 CONFIRMED, 2 / 5 FALSIFIED`, `0 / 3` Falsification Criteria Triggered)**: **`1.05M = 0.84345 bpb / 2.76922` (`-16.05` mnats vs. `PR-102`, `-14.92` mnats vs. `PR-70`, matching `PR-76 @ 85,000` `25,000` steps / `819M` tokens early!)**, **`2.10M = 0.85102 bpb / 2.79217` (`T* = 0.985`)**, **`CORE = 0.18014 @ 56k / 0.17291 @ 60k`**, **`Clean-20 = 0.18846 @ 56k / 0.18424 @ 60k` (`> GPT-2 Medium 355M`!)**, `96-SRank = 135.26`, `L0.q SRank = 102.13`.
2. **3-Scale Empirical RTX 4090 GPU Profile (`commit d9d815f`)**: `235M` `MFU = 65.35%`; isolated `Muon + Post-Step` (`124.3 ms/step` = `14.4%`, `788` launches/step) as the primary deterministic fusion target (`Subspace-Torch` `22.54 ms` on TF32 + FP32 stack/unbind -> BF16 Tensor Cores + persistent 3D state).
3. **`PR-111a .. PR-111b` (`47M @ 6k` `n = 3` Residence Audit, `commit 9de13d3`)**: `3 / 3` seeds improved `2.10M` `VAL` NLL (`-1.05 ± 0.32` mnats, $t_2 = -3.270, p = 0.0822$, `5.9 × τ_333` active residence vs. `149 × τ_333` in `PR-107`).

## Queued Next
- **`~16:34 +0100`**: Verify **`sft_chat_quick` (`Stage 1`) completion** so user can chat interactively immediately (`polyglot-llm chat -k checkpoints_llm/sft_llm_235m_d16_k2_equimuon_chefs_torch_60k_chat_quick/best.pt [--web]`), AND run live RTX 4090 CUDA `0`-ULP stop/resume & A/B throughput gates when subagent `39366672` finishes!
- **Post-SFT**: Replay **`step_056000.pt → 60,000`** on RTX 5090 under the verified fused optimizer kernels to confirm `val_bpb` / `CORE` trajectory parity + live speedup, then extend **`PR-107` `60k → 180k`**!
