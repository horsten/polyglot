# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-31 07:34 +0100`
- **Helm Status**: **ACTIVE OVERNIGHT** (`"You have the helm!"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`, 120s niced CPU auto-refresh daemon active on `reports/llm_comparison.html`)
- **Git `HEAD`**: Recorded **`PR-116` Stage-1 `[OUTCOME]`** (`PR-116a` crushed `PR-113 @ 102,000` at `3.34B` tok by **`-0.00512 bpb` / `-16.78` mnats** [`0.82837` vs. `0.83349`], hit new all-time project high **`COREv2 = 0.1813 @ 93k`** and **`COREnc = 0.1902 @ 94.5k`**, and auto-promoted into **`PR-116c` `94,500 → 114,000` [`5.898B` tok]** on RTX 5090 `tmux %1`!).
- **Disk & GPU VRAM Headroom**: Local NVMe `/` = **`49 GB` free** (`> 35 GB` floor); `/tmp` (`tmpfs`) = **`30 GB` free (`4%` used)**; `Library` = **`1.5 TB` free**; RTX 5090 `> 5.5 GiB` free VRAM; RTX 4090 `~7.5–8.5 GiB` free VRAM.

## Active GPU Jobs (`tmux` Helm Protocol)
- **RTX 5090 (`PCI_BUS_ID=0`, `32 GB`, `tmux %1`)**:
  - **Running (`PR-116c` — Auto-Promoted Stage-1 Winner `PR-116a`, `128k` superbatch + `PE-12 l0 = 1e-4` + Wiener-toned `batch_ema_scale_power = 1.00`, `94,500 → 114,000` steps = `3.34B → 5.90B` unique `ClimbMix-400B` tokens)**: `configs/llm_235m_d16_k2_chefs_torch_sb128k_fork92k_ctrl_114k.yaml` (`~64.0k–65.5k tok/s`, **`87%–89%` BF16 MFU**, starting from **`0.82837 bpb / COREv2 = 0.1805 / COREnc = 0.1902`**; `PR-113` `latest.pt @ 102,121` remains untouched; ETA `~18:25`).
- **RTX 4090 (`PCI_BUS_ID=1`, `24 GB`, `tmux %5`)**:
  - **Running (`PR-115c` — Promoted Stage-1 Winner $p = 0.50$, `128k` superbatch `8 × 1024 × 16` + `PE-12 l0 = 1e-4`, `1,500 → 10,000` steps = `196.6M → 1,310.7M` tok)**: `configs/llm_235m_d16_k2_chefs_torch_sb128k_p50_1311m.yaml` (@ `step ~6,050/10,000` = `793M` tok, **`51,048 tok/s`, `87.9%` BF16 MFU**, `free_vram = 7.5G → 7.5G`; beat `PR-107 @ 16k` at `s = 4,000` [`0.89809` vs. `0.89814 bpb`, `COREnc = 0.1300` vs. `0.1141`] and hit `0.8727 bpb / COREnc = 0.1485 @ 6,000`; ETA `~09:45`).

## Last 3 Recorded `[OUTCOME]`s
1. **`PR-116` Stage 1 (`PR-116a` `κ = 0.0` vs. `PR-116b` `PolarNotch κ = 0.45` @ `3.34B` Tok vs. `PR-113 @ 102k`, `commit bebe9d0`)**: `2/4 CONFIRMED, 2/4 FALSIFIED` — mid-flight `32k → 128k` conversion accelerated convergence by **`-0.00512 bpb` (`-16.78` mnats)** (`0.82837` vs. `0.83349`, beating `PR-76 @ 150k` `1.57B` tok early!) and lifted `5`-eval `mean_COREv2` to **`0.17693`** (`peak 0.18127 @ 93k`, `COREnc = 0.19023 @ 94.5k`) at `~87–89%` MFU; static `κ = 0.45` Polar Notch cut `COREv2` variance `-26%` (`0.17617` vs. `0.17224 @ 93.5k`) but averaged `0.17636`, promoting `PR-116a → PR-116c`.
2. **`PR-115` Stage 1 (`PR-115a` $p = 0.50$ vs. `PR-115b` $p = 0.65$ @ `196.61M` Tok, `commit 7fb6c1a`)**: `3/5 CONFIRMED, 2/5 FALSIFIED` — **`50,686 tok/s` (`87.25%` MFU)** on RTX 4090; **`PR-115a` won `val_bpb = 0.98835`** and promoted to `PR-115c`.
3. **`PR-114` (`110.15M d12 K* = 3` `512k` Superbatch Probe, `commit 7c6e031`)**: `1/2 CONFIRMED` (`63,671 tok/s`, `69.8%` MFU @ `s=10`), `1/2 ABORTED AT s=10`.

## Overnight / Morning Autonomous Queue
1. **`~09:45` (`PR-115c` `10,000`-Step Completion on RTX 4090 `tmux %5`)**: Score `PR-115c` Stage-2 `[OUTCOME]` vs. `PR-107 @ 40,000` (`1.311B` tok), archive inactive `.pt` weights to `Library`, and design/pre-register the **Innovation-Only Subspace-Orthogonal Polar Notch** (`p_ema = 1.00`) probe on RTX 4090!
2. **Monitor `PR-116c` (`94,500 → 114,000` = `5.898B` tok) on RTX 5090 (`tmux %1`)**: Watchdog RTX 5090 VRAM (`> 5 GiB` free), NVMe (`> 35 GB` free), and milestone records (`102,000` = `4.33B` tok, `114,000` = `5.90B` tok).
