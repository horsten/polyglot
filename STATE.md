# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-31 01:36 +0100`
- **Helm Status**: **ACTIVE OVERNIGHT** (`"You have the helm!"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`, 60s CPU auto-refresh daemon active on `reports/llm_comparison.html`)
- **Git `HEAD`**: Full Action-Horizon Superbatch Similitude (`warmup_tokens`, `batch_momentum_scale_power`, token-normalized EMA spin-up $s_{\text{ramp}} = r_B s$), `bf16_weights: true` + `compile_mode: "max-autotune"` (`91.2%` peak BF16 MFU), Deep-Tail `PE-12 (l0=1e-4)` superbatch orthogonalizer, and pre-registered **`PR-115a .. PR-115c`**.
- **Disk Headroom**: Local NVMe `/` = **`62 GB` free** (`> 35 GB` circuit-breaker floor; `_test1` `.pt` weights retired to Library w/ symlinks); `/tmp` = **`17 GB` free** (`5.2 GB` `torchinductor_th`); Archive `/run/media/th/Library` = **`1.7 TB` free**

## Active GPU Jobs (`tmux` Helm Protocol)
- **RTX 5090 (`PCI_BUS_ID=0`, `32 GB`, `tmux %1`)**:
  - **Running (`PR-113` — `234.94M d16 K* = 2` Chef's Torch Flagship Continuation, `60,000 → 180,000` steps = `1.97B → 5.90B` unique `ClimbMix-400B` tokens)**: `configs/llm_235m_d16_k2_equimuon_chefs_torch_gold_180k.yaml` (@ `step ~88,000/180,000`, `49.3k tok/s`; best `val_bpb = 0.8376 @ 86k`, `COREv2 = 0.1734 / COREnc = 0.1818 @ 84k`; ETA `~16.5h`).
- **RTX 4090 (`PCI_BUS_ID=1`, `24 GB`, `tmux %5`)**:
  - **Launching (`PR-115a .. PR-115c` — `234.94M d16 K* = 2` High-MFU `128k`-Superbatch Action-Horizon Similitude + Deep-Tail `PE-12 l0=1e-4` Calibration & Self-Promoted `1.311B`-Token Continuation)**: `bash scripts/run_pr115_superbatch_calibration_4090.sh` (`PR-115a` $p=0.50$ `0→1,500` [`~65m`] $\to$ `PR-115b` $p=0.65$ `0→1,500` [`~65m`] $\to$ auto-resume Stage-1 `val_bpb(1,500)` winner `1,500→10,000` = `1.311B` tokens [`PR-115c`, `~4.9h`]).

## Last 3 Recorded `[OUTCOME]`s
1. **`PR-114` (`110.15M d12 K* = 3` `512k` Superbatch Probe, `commit 7c6e031`)**: `1/2 CONFIRMED` (`63,671 tok/s`, `69.8%` MFU @ `s=10`; subsequently lifted to `72,728 tok/s` / `79.8%` MFU via `bf16_weights`), `1/2 ABORTED AT s=10` (superseded by `235M d16 K* = 2` `PR-115`).
2. **`PR-112b` (`2,400`-Step Seamless Horizon-Free Full Multi-Task + Calculator SFT `Arm B2`, `commit a15ade4`)**: `1/1 CONFIRMED` (`val_bpb = 0.4509`, `ChatCORE = 0.2048`, `SpellingBee = 96.88%` [`62/64`], `+1.32 pp` higher Base `COREv2` retention vs. `WSD Arm A2`).
3. **`PR-107` (`234.94M d16 K* = 2` Chef's Torch Flagship @ `60,000`, `commit 9512a89`)**: `3/5 CONFIRMED, 2/5 FALSIFIED` — **`0.84345 bpb / 2.76922`**, **`COREnc = 0.1801 @ 56k`**, **`COREv2 = 0.1688 @ 56k`**.

## Overnight Autonomous Queue
1. Score `PR-115a` (`p=0.50`) and `PR-115b` (`p=0.65`) at `step = 1,500` (`196.61M` tok) against `PR-107 @ 6,000` (`0.98359 bpb`), verify `PR-115c` seamless `1,500 → 10,000` (`1.311B`-tok) promotion on `tmux %5` (and extend `10,000 → 15,000` = `1.966B` tok if tracking/beating `PR-107`), while keeping NVMe `> 35 GB` free and `/tmp` clean.
2. Monitor `PR-113` (`tmux %1`, RTX 5090) across `90k / 120k / 150k / 180k`; on `180k` completion, apply high-MFU `bf16_weights` + `max-autotune` + validated `PR-115` superbatch/PE-12 settings on the 5090.
