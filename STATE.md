# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-31 04:08 +0100`
- **Helm Status**: **ACTIVE OVERNIGHT** (`"You have the helm!"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`, 120s niced CPU auto-refresh daemon active on `reports/llm_comparison.html`)
- **Git `HEAD`**: Pre-registered & launching **`PR-116a .. PR-116c`** (`128k` superbatch + Wiener-toned `batch_ema_scale_power = 1.00` + SVD-free **Apochromatic Polar Notch Lens** `κ = 0.45` paired overlap fork off `PR-113 @ step_092000.pt` vs. recorded `PR-113 @ 92k..102k`), while **`PR-115c`** (`1,500 → 10,000` steps = `1.311B` tok) runs cleanly on RTX 4090.
- **Disk Headroom**: Local NVMe `/` = **`48 GB` free** (`> 35 GB` circuit-breaker floor); `/tmp` (`tmpfs`) = **`30 GB` free (`4%` used)**; Archive `/run/media/th/Library` = **`1.6 TB` free**

## Active GPU Jobs (`tmux` Helm Protocol)
- **RTX 5090 (`PCI_BUS_ID=0`, `32 GB`, `tmux %1`)**:
  - **Launching (`PR-116a → PR-116b → PR-116c` — Paired `128k` Superbatch Conversion + Apochromatic Polar Notch `κ = 0.45` Fork off `PR-113 @ step_092000.pt`)**: `bash scripts/run_pr116_polar_notch_megabatch_5090.sh` (`92,000 → 94,500` = `3,014.66M → 3,342.34M` tok overlap vs. recorded **`PR-113 @ 102,000`: `0.83349 bpb / 2.73651, COREv2 = 0.1782, COREnc = 0.1890`** [`PR-113` cleanly paused at `step 102,102` with `latest.pt` untouched for zero-loss fallback]; Stage-1 gate at `~05:35` auto-promotes winner `94,500 → 114,000` [`5.898B` tok] or resumes `PR-113`).
- **RTX 4090 (`PCI_BUS_ID=1`, `24 GB`, `tmux %5`)**:
  - **Running (`PR-115c` — Promoted Stage-1 Winner $p = 0.50$, `128k` superbatch + `PE-12 l0 = 1e-4`, `1,500 → 10,000` steps = `196.61M → 1,310.72M` tok)**: `configs/llm_235m_d16_k2_chefs_torch_sb128k_p50_1311m.yaml` (`~50,700 tok/s`, `87.3%` BF16 MFU, `vram = 20.6G`, `0.00 GiB` eval drift; ETA `~08:35`).

## Last 3 Recorded `[OUTCOME]`s
1. **`PR-115` Stage 1 (`PR-115a` $p = 0.50$ vs. `PR-115b` $p = 0.65$ @ `196.61M` Tok, `commit 7fb6c1a`)**: `3/5 CONFIRMED, 2/5 FALSIFIED` — **`50,686 tok/s` (`87.25%` MFU)** on RTX 4090; **`PR-115a` ($p = 0.50$) won `val_bpb = 0.98835`** (`COREnc = 0.0822, Canary = 31.25%`, raw `W_live` `-19.5` mnat ahead of `PR-107` @ `163.8M` tok) over `PR-115b` (`0.98894 bpb`, `COREv2 = 0.0833 / COREnc = 0.0964`) and auto-promoted to `PR-115c`; early `s = 250` EMA lag (`-0.258` nats) motivated `batch_ema_scale_power = 1.00` in `PR-116`.
2. **`PR-114` (`110.15M d12 K* = 3` `512k` Superbatch Probe, `commit 7c6e031`)**: `1/2 CONFIRMED` (`63,671 tok/s`, `69.8%` MFU @ `s=10`; lifted to `72,728 tok/s` / `79.8%` MFU via `bf16_weights`), `1/2 ABORTED AT s=10` (superseded by `PR-115`).
3. **`PR-112b` (`2,400`-Step Seamless Horizon-Free Full Multi-Task + Calculator SFT `Arm B2`, `commit a15ade4`)**: `1/1 CONFIRMED` (`val_bpb = 0.4509`, `ChatCORE = 0.2048`, `SpellingBee = 96.88%` [`62/64`], `+1.32 pp` higher Base `COREv2` retention vs. `WSD Arm A2`).

## Overnight Autonomous Queue
1. **`~05:35` (`PR-116` Stage-1 Gate on RTX 5090 `tmux %1`)**: Verify `PR-116a` vs. `PR-116b` vs. `PR-113 @ 102,000` (`reports/pr116_stage1_selection.json`), append Stage-1 `[OUTCOME]`, verify NVMe `> 35 GB` free, and confirm `PR-116c` (`94,500 → 114,000` = `5.898B` tok) or `PR-113` fallback is running smoothly.
2. **`~08:35` (`PR-115c` `10,000`-Step Completion on RTX 4090 `tmux %5`)**: Score `PR-115c` `[OUTCOME]` vs. `PR-107 @ 40,000` (`1.311B` tok), retire inactive `.pt` weights to `Library`, and queue the next follow-up experiment on RTX 4090.
