# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-28 08:38 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing `PR-88a/b` `[OUTCOME]` (`4/7 CONFIRMED, 3/7 FALSIFIED`), `Review 06` (`49/49` runs) update, & `PR-89` `[PRE-REG]` (on top of `0e04de9`)
- **Disk Headroom**: Local NVMe `/` = **`61 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.7 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Run**: **`PR-86`** (`configs/llm_235m_d16_unified_gold_cool_condense_360k.yaml`, `196,000 -> 360,000` `11.80B`-Token Gold Marathon running `Law 12k`)
  - **Progress**: Passed **`s = 220,100 / 360,000` (`7.21B` unique tokens, `val_bpb = 0.81815`, `val_nll = 2.68615`, `ppl = 14.68`, `CORE = 0.19026 @ 215k` [new all-time `polyglot-llm` record `> 0.1900`!] / `0.18653 @ 220k`, `50.1k tok/s`, `68.0%` MFU)**
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Run**: Launching **`PR-89`** (`configs/llm_110m_d12_k3_condense_c_unthrottled_2k_72k.yaml`, `110.15M` `d12 K* = 3` `60,000 -> 72,000` single-variable deconfounding probe: un-throttled `carnot_gap_min = 0.015` [$\Xi \approx 18.8$] + `2k` `M=0.50, E=0.50, N=0.00` pulses), ETA `~10:45 +0100`
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded `[OUTCOME]`s (`docs/RESEARCH_LOG.md`)
1. **`PR-88a / PR-88b` (`110.15M` `d12 K* = 3` `66k -> 72k` Full `12k` Continuation, Pre-Reg `d3cab4f`)**: `4/7 CONFIRMED, 3/7 FALSIFIED` — `PR-88b` set a new all-time `< 125M` perplexity record **`0.87537 bpb` (`-3.42` / `-3.38` mnats ahead at `1.91x` higher action efficiency)**, while `72k CORE = 0.1457 < 0.1528` exposed `-37.4%` premature action supercooling ($\Xi = \Delta\mathcal{L}_{\min}/P_{1\text{k}} = 9.4 < 18$) vs. `32L_eff` `BoolQ` sensitivity (`-0.242` vs. `-0.168`), directly deconfounded by `PR-89`.
2. **`PR-87a / PR-87b` (`110.15M` `d12 K* = 3` `60k -> 66k` Cross-Scale `Law 12k` A/B, Pre-Reg `80df5a2`)**: `5/7 CONFIRMED, 2/7 FALSIFIED` — `1.86x` `val_loss` acceleration (`0.87679 bpb`, `-3.65` mnats) and **`CORE = 0.1530 @ 62k`** (`#1 < 125M`).
3. **`PR-85a / PR-85b` (`234.94M` `d16` `184k -> 196k` Hybrid Synthesis & `1k/2k` Sweep, Pre-Reg `6571fa4`)**: `8/9 CONFIRMED, 1/9 FALSIFIED` — `0.82069 / 0.82075 bpb`, `CORE = 0.1888 / 0.1886 > GPT-2 Medium 355M`, establishing `Law 12k`.

## Queued Next
- Fold `PR-89`'s deconfounded `60k -> 72k` outcome into `reviews/06_Causal_LLM_Picard_and_Wake_Consolidate_Laws/`, monitor `PR-86` (`240k -> 300k -> 360k`), and run SFT validation or `SwiGLU-Enc + ReLU²-Dec` (`IDEAS_BACKLOG.md` §3) on RTX 4090.
