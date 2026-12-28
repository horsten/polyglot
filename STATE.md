# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-28 03:56 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing `PR-85a/b` `[OUTCOME]` (`0.82069 bpb`, `CORE = 0.1888`) + `PR-86` & `PR-87a/b` `[PRE-REG]`
- **Disk Headroom**: Local NVMe `/` = **`~65 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.8 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Run**: **`PR-86`** (`configs/llm_235m_d16_unified_gold_cool_condense_360k.yaml`, Seamless `196,000 -> 360,000` = `11.80B`-Token `240`-Shard `Polyglot Unified d16 Gold` Flagship Marathon running `Law 12k`: `carnot_gap_min = 0.0050` + `belay_snap_every = 1000` `M=0.50, E=0.50, N=0.00`, `deterministic: true`, `50k tok/s` / `68.1%` MFU)
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Run**: **`PR-87a -> PR-87b`** (`110.15M` `d12 K* = 3` `32L_eff` Cross-Scale `Law 12k` Matched A/B Pair `60,000 -> 66,000` off `PR-79/latest.pt`: `PR-87a` Control `gap=0.015, snap=0` followed automatically by `PR-87b` `Law 12k` `gap=0.0075, snap=1k M=0.5/E=0.5/N=0` + `2.10M`-tok audits), ETA `~05:50 +0100`
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded `[OUTCOME]`s (`docs/RESEARCH_LOG.md`)
1. **`PR-85a / PR-85b` (`234.94M` `d16` `184k -> 196k` Dual-GPU Hybrid Synthesis & `1k`-vs-`2k` Sweep, Pre-Reg `6571fa4`)**: Falsification Gate `(a)` PASSED (`8/9 CONFIRMED, 1/9 FALSIFIED`) — **New all-time `polyglot-llm` records: `val_bpb = 0.82069` (`PR-85b` `1k`) / `0.82075` (`PR-85a` `2k`), `2.10M`-tok `0.82837 / 0.82840`, and `5,500`-item `CORE = 0.1888 / 0.1886` (`+39` pts > OpenAI `GPT-2 Medium 355M` `0.1849`, `ARC-Easy = 0.515 > 50%`!)** with `0` `SRank` drift (`127.92`), establishing **`Law 12k`**.
2. **`PR-84a..d` (`234.94M` `d16` `184k -> 190k` + `191k` 4-Way Study, Pre-Reg `a70c04d`)**: Both Gates `(a)` & `(b)` PASSED (`6/9 CONFIRMED, 3/9 FALSIFIED`) — Cool Carnot (`0.82197 bpb`), Fractional `2k` (`CORE = 0.1862 / 0.1860`), `Pass 1 -> Pass 2` ambiguity bifurcation, & `Law 12j`.
3. **`PR-82` (`234.97M` `d16 K=3` `44L_eff @ 24k`, Pre-Reg `f0292a4`)**: `5/7 CONFIRMED, 2/7 FALSIFIED` — resolved `Law 14f` **`H2: L_eff* ~ 30-32`** (`K* = 2` optimal at `d16`).

## Queued Next (`~05:50 +0100` Wakeup)
- Score `PR-87a` vs `PR-87b` (`110M d12 K* = 3` cross-scale `Law 12k` A/B test on RTX 4090) and check `PR-86`'s `s = 200k..202k` trajectory on RTX 5090.
