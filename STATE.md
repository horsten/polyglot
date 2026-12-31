# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-31 10:35 +0100`
- **Helm Status**: **ACTIVE** (`"You have the helm!"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`, 120s niced CPU auto-refresh daemon active on `reports/llm_comparison.html`)
- **Git `HEAD`**: Landed **`commit fdfdaba`** (**Interactive Horizon-Free Chat `⚡ Train!`, 1-Click `↩ Undo`, `💾 Save .pt`, Inline Turn `Edit`/`Delete` & Session JSON Copy/Paste/Save/Load** in `polyglot-llm chat --web`), recorded **`PR-115c` `[OUTCOME]`** (`0.85038 bpb @ 1.311B` tok on RTX 4090, beating `32k` `PR-107 @ 40k` by **`-14.40` mnats**!), and pre-registered **`PR-117`** (`10,000 → 15,000` = `1.966B` tok full-horizon `PR-107` parity on RTX 4090).
- **Disk & GPU VRAM Headroom**: Local NVMe `/` = **`49 GB` free** (`> 35 GB` floor); `/tmp` (`tmpfs`) = **`30 GB` free (`4%` used)**; `Library` = **`1.4 TB` free**; RTX 5090 `5.74 GiB` free VRAM; RTX 4090 `~8.5 GiB` free VRAM (ready for concurrent `--device 4090 --web` chat & `⚡ Train!`!).

## Active GPU Jobs (`tmux` Helm Protocol)
- **RTX 5090 (`PCI_BUS_ID=0`, `32 GB`, `tmux %1`)**:
  - **Running (`PR-116c` — `234.94M d16 K* = 2` `128k` Superbatch Flagship Continuation, `94,500 → 114,000` steps = `3.34B → 5.90B` unique `ClimbMix-400B` tokens)**: `configs/llm_235m_d16_k2_chefs_torch_sb128k_fork92k_ctrl_114k.yaml` (@ `step ~99,550/114,000` = `4.00B` tok, `~64.2k tok/s`, **`87.2%` BF16 MFU**; **new all-time project records `val_bpb = 0.82135 / 2.69669 @ 99.25k` [beat `PR-76 @ 180k` `2.16B` tok early & cleared `step 114k` `≤ 0.8215` target `1.93B` tok early!], `COREv2 = 0.1861 @ 97.5k`, `COREnc = 0.1940 @ 97.5k` [beat `PR-86 @ 360k` `11.8B`-tok record in `3.16×` fewer tokens!]**; ETA `~16:45` → auto-queued for Seamless Horizon-Free SFT!).
- **RTX 4090 (`PCI_BUS_ID=1`, `24 GB`, `tmux %5`)**:
  - **Launching (`PR-117` — Full-Horizon `10,000 → 15,000` Steps = `1.311B → 1.966B` Tok `PR-107 @ 60k` Parity w/ `batch_ema_scale_power = 1.00`, `8 × 1024 × 16`, `15.9 GiB` VRAM)**: `configs/llm_235m_d16_k2_chefs_torch_sb128k_p50_pema1_1966m.yaml` (`~51,010 tok/s`, **`87.8%` MFU**, leaving `~8.5 GiB` free VRAM on RTX 4090; ETA `~14:15`).

## Last 3 Recorded `[OUTCOME]`s
1. **`PR-115c` (`234.94M d16 K* = 2` From-Scratch `128k` Superbatch @ `10,000` = `1.311B` Tok on RTX 4090, `commit 7fb6c1a`)**: `5/6 CONFIRMED, 1/6 FALSIFIED` — **`val_bpb = 0.85038` (`2.79205`)**, **beating RTX-5090 `32k` `PR-107 @ 40,000` (`0.85478`) by `-0.00440 bpb` / `-14.40` mnats** at **`87.8%` MFU**, `peak COREnc = 0.1601` (`COREv2 = 0.1497` vs. `0.1500`).
2. **`PR-116` Stage 1 (`PR-116a` `κ = 0.0` vs. `PR-116b` `PolarNotch κ = 0.45` @ `3.34B` Tok vs. `PR-113 @ 102k`, `commit bebe9d0`)**: `2/4 CONFIRMED, 2/4 FALSIFIED` — **`0.82837 bpb`** (`-16.78` mnats vs. `PR-113 @ 102k`), `mean_COREv2 = 0.17693`, promoted `PR-116a → PR-116c`.
3. **`PR-115` Stage 1 (`PR-115a` $p = 0.50$ vs. `PR-115b` $p = 0.65$ @ `196.61M` Tok, `commit 7fb6c1a`)**: `3/5 CONFIRMED, 2/5 FALSIFIED` — `PR-115a` won `val_bpb = 0.98835`.

## Autonomous Queue
1. **`~14:15` (`PR-117` `15,000`-Step / `1.966B`-Tok Completion on RTX 4090 `tmux %5`)**: Score `PR-117` vs. `PR-107 @ 60,000` (`0.84345 bpb`), archive weights to `Library`, and update `LEADERBOARD.md`.
2. **`~16:45` (`PR-116c` `114,000`-Step / `5.898B`-Tok Completion on RTX 5090 `tmux %1`)**: Score `PR-116c` terminal `[OUTCOME]`, update `LEADERBOARD.md`, and immediately pre-register & launch **Seamless Horizon-Free SFT** (`PR-112b` recipe w/ boosted Identity repeat) + `ChatCORE` evaluation!
