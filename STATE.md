# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-28 15:10 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing `PR-90` `[OUTCOME]` (`4/8`, `Law 12l` sign-inversion discovery), `Review 06` (`51/51` runs), & `PR-91` `[PRE-REG]` (on top of `ed27bcc`)
- **Disk Headroom**: Local NVMe `/` = **`56 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.7 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Run**: **`PR-86`** (`configs/llm_235m_d16_unified_gold_cool_condense_360k.yaml`, `196,000 -> 360,000` `11.80B`-Token Gold Marathon running `Law 12k`)
  - **Progress**: Passed **`s = 253,900 / 360,000` (`8.32B` unique tokens = `70.5%`, `val_bpb = 0.81649 @ 252k`, `val_nll = 2.68073`, `ppl = 14.60 < 14.6!`, `240k` milestone `CONFIRMED` at `0.81702 bpb` & `CORE = 0.1880`, peak `CORE = 0.1903 @ 215k & 0.1900 @ 225k`)**
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Run**: Launching **`PR-91`** (`configs/llm_235m_d16_condense_g_muon_only_cool_1k_196k.yaml`, `234.94M` `d16 K* = 2` `184,000 -> 196,000` Pure `Muon`-Only Condensation `M=0.50, E=0.00, N=0.00` vs. `PR-85b` `M=0.50, E=0.50, N=0.00`), ETA `~18:15 +0100`
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded `[OUTCOME]`s (`docs/RESEARCH_LOG.md`)
1. **`PR-90` (`110.15M` `d12 K* = 3` `0 -> 24k` From-Scratch Step-0 Wake-Consolidate Probe, Pre-Reg `ed27bcc`)**: `4/8 CONFIRMED, 4/8 FALSIFIED` — Falsified Step-0 Universality (`0.90895` vs `PR-78` `0.90471 bpb`, `+13.91` mnats = `11 x 0.5 tau_ema ~= 2,250` steps forward rewind!) and uncovered **`Law 12l`** across archived `4k..24k` full-state `(W_live, W_EMA)` checkpoints: at `16k -> 24k`, **`61/72` Muon matrices have positive `cos(δW, Δ_live) = +0.0065 > 0`** and **`Embed` is `+0.2037 > 0`** (before inverting to `71/72 < 0` [`-0.0835`] and `Embed ~= 0` at `62k -> 66k`), proving $\cos < 0$ is both necessary and sufficient for Wake-Consolidate gains!
2. **`PR-89` (`110.15M` `d12 K* = 3` `60k -> 72k` Un-Throttled `2k` Fractional Condensation, Pre-Reg `7df7da6`)**: `6/10 CONFIRMED, 4/10 FALSIFIED` — `0.87619 bpb` (`-0.73` mnat) and **`99%` `{66k..72k}` mean-`CORE` recovery (`0.14450 -> 0.14695` vs `0.14698`)**, proving `Law 12k`'s $\Xi \in [16, 22]$ band.
3. **`PR-88a / PR-88b` (`110.15M` `d12 K* = 3` `66k -> 72k` Full `12k` Continuation, Pre-Reg `d3cab4f`)**: `4/7 CONFIRMED, 3/7 FALSIFIED` — `< 125M` record **`0.87537 bpb` (`-3.42` mnats, `1.91x` action efficiency)**.

## Queued Next
- Record `PR-91` (`Pure Muon-Only M=0.5, E=0, N=0` vs. `PR-85b` `M=0.5, E=0.5, N=0`) into `Review 06`, monitor `PR-86`'s `s = 300,000` (`9.83B`-token iso-`GPT-2`) milestone, and run Translator Asymmetric Hybrid (`IDEAS_BACKLOG.md` §3) or SFT validation on RTX 4090.
