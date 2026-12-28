# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-28 21:44 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing `PR-92` `[OUTCOME]` (`6/8`, `Law 12m` `6.85x` `2x2` ANOVA synergy), `Review 06` (`53/53` runs), & `PR-93` `[PRE-REG]` (on top of `d897d2b`)
- **Disk Headroom**: Local NVMe `/` = **`56 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.6 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Run**: **`PR-86`** (`configs/llm_235m_d16_unified_gold_cool_condense_360k.yaml`, `196,000 -> 360,000` `11.80B`-Token Gold Marathon running `Law 12k`)
  - **Progress**: Passed **`s = 287,200 / 360,000` (`79.8%` complete = `9.41B` unique tokens, `val_bpb = 0.81512`, `val_nll = 2.67620`, `ppl = 14.53`, cleared `360k <= 0.8155` falsification bar `76k` steps early!, `280k CORE = 0.1875`, `285k CORE = 0.1858`, peak `0.1903 @ 215k`; `~2h 15m` to `s = 300,000` `9.83B`-token iso-`GPT-2` milestone!)**
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Run**: Launching **`PR-93`** (`configs/llm_235m_d16_condense_i_full2d_nonorm_cool_1k_196k.yaml`, `234.94M` `d16 K* = 2` `184,000 -> 196,000` Full `2D` Reset With Protected Norms `M=1.00, E=1.00, N=0.00` vs. `PR-85b` `M=0.50, E=0.50, N=0.00`, deconfounding `alpha in {0.0, 0.5, 1.0}` at fixed `N=0.0`), ETA `~00:50 +0100`
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded `[OUTCOME]`s (`docs/RESEARCH_LOG.md`)
1. **`PR-92` (`234.94M` `d16` `184k -> 196k` Pure `Embed`-Only Condensation `M=0.00, E=0.50, N=0.00`, Pre-Reg `d897d2b`)**: `6/8 CONFIRMED, 2/8 FALSIFIED` — Closed the `2 x 2` `(Muon x Embed)` ANOVA (**`Law 12m`**): `190k` interaction **`I_{M x E} = -0.760` mnats (`85.4%` of `-0.890`-mnat gain = `6.85x` sum-of-parts!)**, while omitting `Muon` condensation prevented `CORE` from reaching `GPT-2 Medium 355M` at `0 / 4` evals (`196k CORE = 0.1838` vs `PR-91` `0.1875` & `PR-85b` `0.1888`) and reached `0.82083 bpb` (`2.10M = 0.82848`).
2. **`PR-91` (`234.94M` `d16` `184k -> 196k` Pure `Muon`-Only Condensation `M=0.50, E=0.00, N=0.00`, Pre-Reg `af27648`)**: `6/9 CONFIRMED, 3/9 FALSIFIED` — `0.82103 bpb` (`+1.13` mnats vs `PR-85b`) & `CORE = 0.1875 > GPT-2 Medium 355M`.
3. **`PR-90` (`110.15M` `d12 K* = 3` `0 -> 24k` From-Scratch Step-0 Wake-Consolidate Probe, Pre-Reg `ed27bcc`)**: `4/8 CONFIRMED, 4/8 FALSIFIED` — `+13.91`-mnat drag uncovered **`Law 12l`** sign-inversion transition (`61/72 > 0` $\to$ `71/72 < 0`).

## Queued Next
- Check **`PR-86` `s = 300,000` (`9.83B`-token = iso-OpenAI `GPT-2`!)** pre-registered milestone (`[0.8065, 0.8150 bpb]`) in `~2h 18m` and fold `PR-93` (`alpha in {0.0, 0.5, 1.0}` at fixed `N=0.0`) into `Review 06` (`54/54` runs).
