# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-28 06:19 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing `PR-87a/b` `[OUTCOME]` + `PR-88a/b` `[PRE-REG]` (on top of Wave-3 Prior Art `aa75380` & X-Axis fix `55a8ee6`)
- **Disk Headroom**: Local NVMe `/` = **`57 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.8 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Run**: **`PR-86`** (`configs/llm_235m_d16_unified_gold_cool_condense_360k.yaml`, `196,000 -> 360,000` `11.80B`-Token Gold Marathon running `Law 12k`)
  - **Progress**: Passed **`s = 207,800 / 360,000` (`val_bpb = 0.81904`, `val_nll = 2.68911`, `ppl = 14.72`, `gap = +0.00554 == target 0.0055`, `CORE: 0.1811 @ 200k -> 0.1842 @ 205k` rebounding cleanly post-ramp!, `50.1k tok/s`, `68.0%` MFU)**
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Run**: **`PR-88a -> PR-88b`** (`110.15M` `d12 K* = 3` `32L_eff` Seamless Bit-Exact `66,000 -> 72,000` Continuation to Matched `12,000`-Step `60k -> 72k` Horizon, testing Post-Ramp Isothermal `CORE` Equilibration), ETA `~08:15 +0100`
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded `[OUTCOME]`s (`docs/RESEARCH_LOG.md`)
1. **`PR-87a / PR-87b` (`110.15M` `d12 K* = 3` `60k -> 66k` Cross-Scale `Law 12k` A/B, Pre-Reg `80df5a2`)**: `5/7 CONFIRMED, 2/7 FALSIFIED` — `PR-87b` accelerated `val_loss` **`1.86x` (`0.87679` vs `0.87787 bpb`, `-3.65` mnats on `2.10M` tok, new `<125M` record!)** and hit **`CORE = 0.1530 @ 62k` (all-time `<125M` record!)**; terminal `66k CORE = 0.1447 < 0.1465` hit mid-cooling-ramp trough (`gap = +0.0096 > 0.0080`), directly tested by `PR-88a/b` (`66k -> 72k`).
2. **`PR-85a / PR-85b` (`234.94M` `d16` `184k -> 196k` Hybrid Synthesis & `1k/2k` Sweep, Pre-Reg `6571fa4`)**: `8/9 CONFIRMED, 1/9 FALSIFIED` — **`0.82069 / 0.82075 bpb`**, **`CORE = 0.1888 / 0.1886 > GPT-2 Medium 355M`**, establishing `Law 12k`.
3. **`PR-84a..d` (`234.94M` `d16` `184k -> 190k` + `191k` 4-Way Study, Pre-Reg `a70c04d`)**: `6/9 CONFIRMED, 3/9 FALSIFIED` — Cool Carnot, Fractional `2k` pulses, `Pass 1 -> Pass 2` ambiguity bifurcation, & `Law 12j`.

## Queued Next
- Package `reviews/06_Causal_LLM_Picard_and_Wake_Consolidate_Laws/` via isolated CPU `branch` subagent (`AGENTS.md` §6.5) while `PR-88a/b` runs on RTX 4090 and `PR-86` cruises toward `240k` on RTX 5090.
