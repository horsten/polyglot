# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-29 00:08 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing `PR-86 @ 300k` `[OUTCOME-MILESTONE]` + `Review 05` `PR-15` `[OUTCOME-ERRATUM]` (on top of `2c17b27`)
- **Disk Headroom**: Local NVMe `/` = **`52 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.6 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Run**: **`PR-86`** (`configs/llm_235m_d16_unified_gold_cool_condense_360k.yaml`, `196,000 -> 360,000` `11.80B`-Token Gold Marathon running `Law 12k`)
  - **Progress**: **CONFIRMED `s = 300,000` (`9.830B` unique tokens = iso-OpenAI `GPT-2`!) milestone (`3/3` thresholds: `val_bpb = 0.81474` in `[0.8065, 0.8150]`, `ppl = 14.512`, `CORE = 0.18769 > GPT-2 Medium 355M`, `lr_muon = 1.011e-4`, `SRank = 126.64`, peak `CORE = 0.1903 @ 215k`; ETA `~06:40 +0100` for `360k`)**
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Run**: **`PR-93`** (`configs/llm_235m_d16_condense_i_full2d_nonorm_cool_1k_196k.yaml`, `234.94M` `d16 K* = 2` `184,000 -> 196,000` Full `2D` Reset With Protected Norms `M=1.00, E=1.00, N=0.00` vs. `PR-85b` `M=0.50, E=0.50, N=0.00`)
  - **Progress**: Passed **`s = 193,500 / 196,000` (`192k = 0.82130 bpb, CORE = 0.18753`; `193k = 0.82114 bpb`; ETA `~00:44 +0100`)**
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded `[OUTCOME]`s & Reviews (`docs/RESEARCH_LOG.md`)
1. **`PR-86 @ 300,000` (`9.83B`-Token Iso-`GPT-2` Milestone, Pre-Reg `80df5a2`)**: `3/3` intermediate `300k` thresholds `CONFIRMED` (`0.81474 bpb`, `ppl = 14.512`, `CORE = 0.1877`, `SRank = 126.64`).
2. **`Review 06` (`f2bb5de`) & `Review 05` Pass 1+2 (`2c17b27`)**: Both external reviews + symmetric counter-audits + CoT-redaction governance (`docs/REVIEWER_TRUST_AND_AUDIT_GOVERNANCE.md`, `0/167` redactions on `Review 05`) + CPU `Law 13c` band-stop dissociation proof (`Neo -25.9 pp p=0.001` vs. `PR-11 -0.9 pp p=1.00`) completed and committed.
3. **`PR-92` (`234.94M` `d16` `184k -> 196k` Pure `Embed`-Only `M=0.00, E=0.50, N=0.00`, Pre-Reg `d897d2b`)**: `6/8 CONFIRMED, 2/8 FALSIFIED` (`190k` interaction `I_{M x E} = -0.760` mnats; `196k = 0.82083 bpb, CORE = 0.1838`).

## Queued Next (At `PR-93` `196k` RTX 4090 Turnover, `~00:44 +0100`)
1. Score `PR-93` (`196k`), execute `scratch/run_review06_p1_p2_p3_4090.py` (`P1` cross-Hessian/norm snap, `P3` `ReLU^2` matched-norm random null, `P2` same-4090 paired per-item `CORE` bootstrap + calibrated `BoolQ`), cherry-pick verified `muon_equipartition` branch from subagent `dd044992`, and pre-register + launch **`PR-94` (Angular Equipartition Muon)** on RTX 4090!
