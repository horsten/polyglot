# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-28 18:25 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing `PR-91` `[OUTCOME]` (`6/9`, falsifying `H_Muon_Pure`), `Review 06` (`52/52` runs), & `PR-92` `[PRE-REG]` (on top of `af27648`)
- **Disk Headroom**: Local NVMe `/` = **`60 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.6 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Run**: **`PR-86`** (`configs/llm_235m_d16_unified_gold_cool_condense_360k.yaml`, `196,000 -> 360,000` `11.80B`-Token Gold Marathon running `Law 12k`)
  - **Progress**: Passed **`s = 270,400 / 360,000` (`75.1%` complete = `8.86B` unique tokens, `val_bpb = 0.81580`, `val_nll = 2.67846`, `ppl = 14.56`, `260k CORE = 0.1882`, `270k CORE = 0.1848`, peak `CORE = 0.1903 @ 215k`, `50.1k tok/s`, `68.0%` MFU)**
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Run**: Launching **`PR-92`** (`configs/llm_235m_d16_condense_h_embed_only_cool_1k_196k.yaml`, `234.94M` `d16 K* = 2` `184,000 -> 196,000` Pure `Embed`-Only Condensation `M=0.00, E=0.50, N=0.00` completing the full `2 x 2` `(Muon x Embed)` ANOVA matrix alongside `PR-84b`, `PR-91`, and `PR-85b`), ETA `~21:30 +0100`
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded `[OUTCOME]`s (`docs/RESEARCH_LOG.md`)
1. **`PR-91` (`234.94M` `d16` `184k -> 196k` Pure `Muon`-Only Condensation `M=0.50, E=0.00, N=0.00`, Pre-Reg `af27648`)**: `6/9 CONFIRMED, 3/9 FALSIFIED` — Retained `CORE = 0.1875 > GPT-2 Medium 355M` (`{192k..196k}` mean `0.1856`) at `99.4%` matched action (`ΔS_M = 2.381`), yet **wiped out `98.9%` of `PR-85b`'s `190k` `val_loss` pulse boost over un-pulsed `PR-84b` (`0.82197` vs `0.82197 bpb`) and trailed `PR-85b` (`M=0.5, E=0.5, N=0`) by `+1.13` mnats (`1.05M`: `0.82103` vs `0.82069`) / `+1.11` mnats (`2.10M`: `0.82870` vs `0.82837`)**, directly prompting `PR-92` `(M=0.0, E=0.5, N=0.0)`.
2. **`PR-90` (`110.15M` `d12 K* = 3` `0 -> 24k` From-Scratch Step-0 Wake-Consolidate Probe, Pre-Reg `ed27bcc`)**: `4/8 CONFIRMED, 4/8 FALSIFIED` — `+13.91`-mnat drag uncovered **`Law 12l`** (`61/72 > 0` Muon & `+0.204` Embed at `16k->24k` $\to$ `71/72 < 0` at `62k->66k`).
3. **`PR-89` (`110.15M` `d12 K* = 3` `60k -> 72k` Un-Throttled `2k` Fractional Condensation, Pre-Reg `7df7da6`)**: `6/10 CONFIRMED, 4/10 FALSIFIED` — `0.87619 bpb` & `99%` mean-`CORE` recovery (`0.14695 vs 0.14698`).

## Queued Next
- Complete the `2 x 2` `(Muon x Embed)` ANOVA interaction law ($\mathcal{I}_{M \times E}$) with `PR-92`, fold into `Review 06`, and check `PR-86`'s **`s = 300,000` (`9.83B`-token iso-`GPT-2`)** pre-registered milestone (`[0.8065, 0.8150 bpb]`)!
