# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-30 19:52 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: Unified Pretrain + SFT `LLMTrainer` (`-1,915` lines in `sft_trainer.py`), repo-root `config.yaml-template` / `storage.py` (`0` hardcoded paths in `src/polyglot/`), Fused 3D `EquiMuon / Subspace-Torch / EMA` (`476/476` `0`-ULP verified on `235M` `PR-107`), `3×` faster `24.3s` Shared-Prefix + `KVCache` + Compiled `COREv2`/`COREnc` eval, and pre-registered **`PR-113` (`PR-107` `60k → 180k` Chef's Torch `5.90B`-token flagship continuation)**.
- **Disk Headroom**: Local NVMe `/` = **`~46–50 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`1.8 TB` free**

## Active GPU Jobs (`tmux` Helm Protocol)
- **RTX 5090 (`PCI_BUS_ID=0`, `32 GB`, `tmux %1`)**:
  - **Running (`PR-113` — `234.94M d16 K* = 2` Chef's Torch Flagship Continuation, `60,000 → 180,000` steps = `1.97B → 5.90B` unique `ClimbMix-400B` tokens)**: `configs/llm_235m_d16_k2_equimuon_chefs_torch_gold_180k.yaml` (`scripts/run_pr113_chefs_torch_180k_5090.sh`, inline `5,500`-item dual `COREv2` + `COREnc` every **`core_every: 2000`** steps!).
- **RTX 4090 (`PCI_BUS_ID=1`, `24 GB`, `tmux %3`)**:
  - **Running (Two-Stage Historical `COREv2` + `COREnc` Backfill)**: `scripts/run_core_v2_backfill_4090.sh` (`Stage 1`: all saved `best.pt`/`latest.pt` across pretrain & SFT runs at `~25–28s`/ckpt reusable compiled speed $\to$ `reports/llm_comparison.{html,md}`; `Stage 2`: incremental archived `step_XXXXXX.pt` sweep).

## Last 3 Recorded `[OUTCOME]`s
1. **`PR-112b` (`2,400`-Step Seamless Horizon-Free Full Multi-Task + Calculator SFT `Arm B2`, `commit a15ade4`)**: `1/1 CONFIRMED` (`val_bpb = 0.4509`, `ChatCORE = 0.2048`, `SpellingBee = 96.88%` [`62/64`], smooth domain-shift belay re-equilibration `gap: -0.1276 → +0.0090`, and `+1.32 pp` higher Base `COREv2` retention vs. `WSD Arm A2`).
2. **`PR-112a` (`500`-Step `WSD` vs. Seamless Horizon-Free SFT Alignment-Tax Audit, `commit 543d42e`)**: `0/2 CONFIRMED, 2/2 FALSIFIED` (`0/2` falsification criteria triggered — Seamless `Arm B1` beat `WSD Arm A1` by `+2.11 pp` Base `COREnc` [`0.1879` vs `0.1668`] & rescued `WinoGrande` `+0.1040` vs `-0.0320`).
3. **`PR-107` (`234.94M d16 K* = 2` Chef's Torch Flagship @ `60,000`, `commit 9512a89`)**: `3/5 CONFIRMED, 2/5 FALSIFIED` — **`0.84345 bpb / 2.76922`**, **`COREnc = 0.1801 @ 56k / 0.1729 @ 60k`**, **`COREv2 = 0.1688 @ 56k / 0.1641 @ 60k`**.

## Queued Next
1. Monitor `tmux %3` Stage-1 `best.pt` `COREv2` backfill completion (`~25–30 min`) & update `docs/LEADERBOARD.md` with newly backfilled `COREv2` cells (`PR-50, PR-60, PR-75, PR-64, PR-98, PR-107@56k, PR-76`).
2. Track `PR-113` milestones (`90k / 120k / 150k / 180k`) in `tmux %1` on RTX 5090 (`core_every: 2000`), refreshing `reports/llm_comparison.{html,md}` at milestones, followed by Seamless SFT v2 (with `10×` identity weight + richer `5.9B`-token arithmetic substrate) on the `180k` base champion.
