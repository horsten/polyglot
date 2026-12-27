# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-28 00:40 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing `PR-84a..d` `[OUTCOME]` + `PR-85a / PR-85b` `[PRE-REG]`
- **Disk Headroom**: Local NVMe `/` = **`~65 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.9 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Run**: **`PR-85a`** (`configs/llm_235m_d16_condense_e_hybrid_cool_2k_196k.yaml`, Unified Hybrid Cool-Carnot `gap_min=0.0075` + `2,000`-Step Fractional Condensation `M=0.50, E=0.50, N=0.00`, `184,000 -> 196,000` = `12k` steps / `393.2M` unique tokens off `anchor_235m_d16_gold_184k_fullstate.pt`), ETA `~03:05 +0100`
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Run**: **`PR-85b`** (`configs/llm_235m_d16_condense_f_hybrid_cool_1k_196k.yaml`, Single-Variable `1,000`-Step Sawtooth Coherence-Window Sweep `belay_snap_every: 2000 -> 1000` at `gap_min=0.0075`, `M=0.50, E=0.50, N=0.00`, `184,000 -> 196,000` = `12k` steps), ETA `~03:40 +0100`
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded `[OUTCOME]`s (`docs/RESEARCH_LOG.md`)
1. **`PR-84a..d` (`234.94M` `d16` `184k -> 190k` Online + `191k` Solidified 4-Way Study, Pre-Reg `a70c04d`)**: Both Falsification Gates `(a)` & `(b)` PASSED (`6/9 CONFIRMED, 3/9 FALSIFIED`) — `PR-84b` (`gap_min=0.0075`) doubled `val_loss` descent speed (`-4.38` vs `-2.20` mnats, `0.82197 bpb`, `-3.83` mnats solidified, `CORE = 0.1855`) with `22%` less action; `PR-84c` (`2k` `M=0.5,E=0.5,N=0`) won both `190k` online `CORE = 0.1862` (`+61` pts > Control) and `191k` solidified `CORE = 0.1860` (`+13..+40` pts > Full-Snap `PR-84d`, `62.5%` Canary), uncovering the `0..1k` sawtooth coherence window, `Pass 1 -> Pass 2` selective multi-hop ambiguity bifurcation, and `Law 12j`.
2. **`PR-82` (`234.97M` `d16 K=3` `44L_eff @ 24k`, Pre-Reg `f0292a4`)**: `5/7 CONFIRMED, 2/7 FALSIFIED` — `24k val_bpb = 0.87296` (`-16.8` mnats below `K=2` `PR-65`); `CORE = 0.1396 < 0.1410` (`BoolQ = -0.347` `44L_eff` resonance), confirming `Law 14f` **`H2: L_eff* ~ 30-32`** (`K* = 2` optimal at `d16`).
3. **`PR-76` (`234.94M` `Polyglot Unified d16 Gold @ 180k`, `5.90B` tok, Pre-Reg `36966cf`)**: `11/12 CONFIRMED, 1/12 FALSIFIED` — `180k val_bpb = 0.82393` (`ppl = 14.96 < 15.0`), `CORE = 0.1806` peak (`4/4` task jumps).

## Queued Next
- Evaluate `PR-85a` (`2k` hybrid) vs. `PR-85b` (`1k` hybrid) at `s = 190k` (`2x2` factorial completion) and `s = 196k` (`12k`-step multi-cycle horizon), then launch the `360,000`-step (`11.80B`-token) Gold flagship marathon on RTX 5090 with the proven optimal `(gap_min*, K*_snap)` configuration.
