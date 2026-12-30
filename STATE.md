# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-30 17:28 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: Recording **`PR-112a` `[OUTCOME]`** (Seamless Horizon-Free SFT **`Base CORE_22 = 0.18790` [`+2.11 pp` vs. `WSD`, `+1.65 pp` vs. Pretrain!]**, **`Clean-20 = 0.19078` [`+2.67 pp` vs. `WSD`]**, **`WinoGrande` `+0.1040` vs. `-0.0320` [`+13.60 pp` rescue!]**, plus discovery of negative ballistic domain-shift thermal gap $\Delta\mathcal{L}_{\text{thermal}} < 0$!).
- **Disk Headroom**: Local NVMe `/` = **`59 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`1.8 TB` free**

## Active GPU Jobs & Subagents
- **RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Running (`PR-112b` / `Arm B2` — Seamless Multi-Task + Calculator SFT, `2,400` steps)**: `configs/sft_full_nanochat_mix_seamless.yaml` (`task-11780`, streaming to `reports/pr112_seamless_sft/pr112b_5090.log`, currently at `step ~800 / 2,400`; note all subsequent GPU jobs launch in `tmux %1` / `tmux %3` per codified `AGENTS.md` §1!).
- **RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **`PR-112a` Completed!** User's live `--web` Chat UI (`1.6 GiB` VRAM) active; GPU otherwise free (`22.5 GiB` free).
- **Isolated CPU-Only Branch Subagents (`Workspace: "branch"`, `CUDA_VISIBLE_DEVICES=""`)**:
  - **Ready to Merge at Post-SFT Turnover**: `39366672` (`commit 884d836` — Fused 3D `EquiMuon / BF16-Subspace-Torch / EMA` kernels, `-37.93 ms/step`, `230/230` `0`-ULP resume parity).
  - **Running**: `e998bfc4` (`Unified Static-KV Inference & Batched ChatCORE Engine Architect` — pre-allocated in-place `KVCache` + prefix-aligned `B = 32` `LLMChatEngine.generate_prompts` + active-row compaction to cut `ChatCORE` from `~320s → ~20s`).

## Last 3 Recorded `[OUTCOME]`s
1. **`PR-112a` (`500`-Step `WSD` vs. Seamless Horizon-Free SFT Alignment-Tax Audit)**: `0/2 CONFIRMED, 2/2 FALSIFIED` (`0/2` falsification criteria triggered — Seamless `Arm B1` crushed `WSD` `Arm A1` on `22`-task Base `CORE` **`0.18790` vs. `0.16684` [`+2.11 pp`]** and `Clean-20` **`0.19078` vs. `0.16407` [`+2.67 pp`]**, rescuing `WinoGrande` `+0.1040` vs. `-0.0320`, while revealing negative ballistic domain-shift `gap ∈ [-0.1341, -0.0557]` at `2 × τ_EMA`).
2. **`PR-107` (`234.94M d16 K* = 2` Chef's Torch Flagship @ `60,000`, `commit 9512a89`)**: `3/5 CONFIRMED, 2/5 FALSIFIED` — **`0.84345 bpb / 2.76922`** (`-16.05` mnats vs. `PR-102`), **`CORE = 0.1801 @ 56k / 0.1729 @ 60k`**.
3. **`PR-111a..b` (`47M` `n = 3` Multi-Seed Subspace-Torch, `commit 9de13d3`)**: `0/2 CONFIRMED, 2/2 FALSIFIED` (`3/3` seeds won `[-1.64, -0.54, -0.96]` mnats, `mean = -1.05 ± 0.32` mnats).

## Queued Next (At Clean `PR-112b` Turnover)
1. Score **`PR-112b` (`Arm B2` @ `step = 2,400`)** on `ChatCORE` & `22`-task Base `CORE` Alignment Tax + birthday/calculator probes; update `docs/LEADERBOARD.md`.
2. Cherry-pick both verified isolated branches (`884d836` Fused 3D `EquiMuon/EMA` + `e998bfc4` Unified Static-KV Batched Inference), replay **`PR-107` `step_056000.pt → 60,000`** in **`tmux %1`** on RTX 5090, and launch **`PR-107` `60k → 180k`** in **`tmux %1`**!
