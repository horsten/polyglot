# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-30 16:59 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: Pre-registering **`PR-112a .. PR-112b`** (`WSD` Reheated SFT vs. Seamless Horizon-Free Continuous Carnot + Chef's Torch SFT) & launching **`PR-112a` (`Arm B1`: `sft_chat_quick_seamless.yaml`, `500` steps + `22`-task Base `CORE` Alignment-Tax audit)** on RTX 4090 alongside user's live `--web` chat UI!
- **Disk Headroom**: Local NVMe `/` = **`63 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`1.8 TB` free**

## Active GPU Jobs (`tmux` & Background)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Running (`Arm A2` — `WSD` Full Multi-Task SFT)**: `configs/sft_full_nanochat_mix.yaml` on `PR-107/best.pt` (`step ~750 / 14,285`, `step 400 ChatCORE = 0.1516`, `SpellingBee = 87.5%` calculator tool-use!).
- **RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Live `--web` Chat UI** (`1.6 GiB` VRAM, `131.4 tok/s`) + **Launching `PR-112a` (`Arm B1`: `sft_chat_quick_seamless.yaml`, `4×1024×8`, `~12.5 GiB` VRAM, `~12 min` incl. `5,500`-item Base `CORE` Alignment-Tax audit)**.
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded Milestones & Verifications
1. **Live RTX 4090 Verification of Fused 3D `EquiMuon / BF16-Subspace-Torch / EMA` Kernels (`commit 884d836` in verified branch)**: **Gate 1 PASS** (`230/230` tensors `0` ULP CUDA stop/resume parity, `0` Dynamo recompiles); **Gate 2 PASS** (`235M`: `-37.93 ms/step`, `Muon 1.40×` faster / non-PE `4.19×` faster, `Post-Step 2.00×` faster, `+0.00 GiB` VRAM, `W_EMA cos = 1.00000000` — ready to merge at clean `tmux` turnover & validate on `step_056000.pt → 60,000` replay!).
2. **`PR-107` (`234.94M d16 K* = 2` Chef's Torch Flagship @ `s = 60,000`, `commit 9512a89`) + Central `docs/LEADERBOARD.md` (`commit 5a9d36c`)**: **`0.84345 bpb / 2.76922` (`-16.05` mnats vs. `PR-102`, `41.7%` faster than `PR-76 @ 85k`)**, **`CORE = 0.1801 @ 56k / 0.1729 @ 60k`** (`Clean-20 = 0.1885 > GPT-2 Med 355M`).
3. **Stage-1 `WSD` SFT (`Arm A1`, `500` steps) Completed & Stage-2 (`Arm A2`) Hit `87.5%` `SpellingBee` Calculator Mastery by `step 400`**.

## Queued Next
- **`~17:12 +0100`**: Score **`PR-112a` (`Arm A1 WSD` vs. `Arm B1 Seamless Horizon-Free` @ `step = 500`)** on `22`-task Base `CORE` Alignment Tax, `SmolTalk` `val_bpb`, and live probes (`Newton's first law` & `52 → 53 birthday puzzle`), then launch **`PR-112b` (`Arm B2`: `sft_full_nanochat_mix_seamless.yaml`, `2,400` steps)**!
- **Post-SFT**: Merge verified Fused 3D `EquiMuon / Subspace-Torch / EMA` (`884d836`), replay **`step_056000.pt → 60,000`** on RTX 5090, and extend **`PR-107` `60k → 180k`**!
