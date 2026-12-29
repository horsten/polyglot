# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-29 17:42 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing `Review 04` (`REVIEW_NOTES.md` + `R04_law7_attribution_gpu.txt` + `05_post_review_counter_audit_4090.txt` + `AUTHOR_RESPONSE_AND_COUNTER_AUDIT.md`), `PR-99a..g` `[OUTCOME]` (`7/8 CONFIRMED, 1/8 FALSIFIED`, `n = 3` `ReLU²` `-10.56 ± 0.20` mnats $t_2 = -53.18, p = 0.000353^*$ + `SwiGLU` `-11.99` mnats), `PR-98` `24k..29k` + `478×` causal `L0.k_proj` `<|bos|>` sink immunity & `12k` same-GPU paired `CORE` (`+0.0198, p = 0.0282*`), and **`PR-100a..c`** (`n = 3` Seq2Seq Encoder-Decoder `EquiMuon` `60k` suite) `[PRE-REG]` (on top of `7c66e6d`)
- **Disk Headroom**: Local NVMe `/` = **`56 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.3 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Run**: **`PR-98`** (`configs/llm_235m_d16_k2_equimuon_carnot_60k.yaml`, `234.94M d16 K* = 2`, `0 -> 60,000` steps = `1.966B` tokens)
  - **Progress**: Passed **`s = 29,500 / 60,000` (`49.2%` — `29k val_bpb = 0.86978` [`-2.35` mnats ahead of `PR-70`]; `~48.9k tok/s`, ETA `~23:15 +0100` for `60k`)**
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Run**: Launching **`PR-100a .. PR-100c`** (`3 x 60,000`-step `60.31M` Unified `Looped 10E_eff - 6D` Seq2Seq `da <-> en` From-Scratch `EquiMuon` `1`-line-diff paired seeds `seed in {43, 44, 42}` vs. `PR-38 / PR-40 / PR-25@60k`, `~2.2h/seed`, auto-evaluating `TEST` Beam-4 BLEU & auto-archiving via `ionice -c 3`)
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded Milestones & Verifications
1. **`PR-99a..g` (`47.21M d8 K=3` `n = 3` Paired Seeds + Iso-Param `3-Matrix SwiGLU` vs. `2-Matrix ReLU²`, Pre-Reg `f9ffd8a`)**: **`7/8 CONFIRMED, 1/8 FALSIFIED`** (`0/2` falsification gates triggered): `n = 3` `ReLU²` `2.10M` `ΔNLL = -10.56 ± 0.20` mnats ($t_2 = -53.18, p = 0.000353^*$, `ΔSRank = +5.01 ± 0.64`), and `SwiGLU EquiMuon` `PR-99g` beat `PR-99f` by **`-12.58` mnat (`1.05M`) / `-11.99` mnat (`2.10M`)** (`w_gate²+w_up² = 74.77% ≈ 3/4`).
2. **External `Review 04` + RTX 4090 Symmetric Counter-Audit (`0` CoT Redactions — CLOSED)**: `Gao <-> Barbero` RoPE carrier upgraded to causally verified `Tier 2` (full-`VAL` pure constant subtraction `-xbar` spikes NLL `+0.34..+4.91` nats); `Law 7` calibrated to `Tier 3` (`R1_diag64` `-5.6` mnat `TEST @T*` vs. `+8.25` mnat `model.train()` dropout-ON $\varepsilon$-CE penalty; `Homeo W <= 300` prevents principal inflation natively).
3. **`PR-98` (`234.94M d16 K*=2`) `478x` Causal `Layer-0` `<|bos|>` Sink Proof & Same-GPU Paired `CORE`**: Projecting `<|bos|>` out of `L0.k_proj` explodes `StdMuon` `PR-65 @ 24k` NLL `+10.679` nats (`2.886 -> 13.565`) vs. `+0.022` nats (`478x` immunity) on `EquiMuon` `PR-98 @ 24k`; `12k` same-GPU paired `CORE` `+0.0198 ± 0.0089` ($p = 0.0282^*$).

## Queued Next
- **`PR-100a` (`seed = 43`, `~20:05 +0100`), `PR-100b` (`seed = 44`, `~22:20 +0100`), & `PR-100c` (`seed = 42`) Readouts on RTX 4090** + **`PR-98` `s = 60,000` Completion on RTX 5090 (`~23:15 +0100`)**.
- **Next RTX 4090 Pre-Registered Probes (Being Prepared & Unit-Tested on CPU in Isolated `branch` Workspace Per `AGENTS.md` §1)**:
  1. **`Probe A` (`PR-101` — `IDEAS_BACKLOG.md` §6)**: Decoupled `"Muon-Focus / AdamW-Calibrate"` Knife-Edge Token Sampling (`1`-flag diff vs. `PR-100a` on `60.31M` Unified + `EquiMuon`, zero-$T^*$-drift split-readout backward hook).
  2. **`Probe B` (`PR-102` — `IDEAS_BACKLOG.md` §3)**: Iso-Parameter `60.31M` Asymmetric `SwiGLU-Encoder (1792) + Wide ReLU²-Decoder (2688)` + From-Scratch `EquiMuon`.
  3. **`reviews/07_EquiMuon_Bilinear_Gauge_and_Implicit_Tikhonov/`** packaging + `Law 12k` solidification/condensation off `PR-98 @ 60k`.
