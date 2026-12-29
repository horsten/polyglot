# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-29 23:33 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing `PR-98` (`60k`) `[OUTCOME]` (`7/11 CONFIRMED, 4/11 FALSIFIED`: `0.84774 bpb`, `CORE = 0.16123`, `w_in_sq = 66.41% ≈ 2/3`, `96-SRank = 136.11`), integrated `Probes A/B/D` + `carnot_monitor_carveout` + PR-grouped LLM dashboard (`33982a3..b69033d`), and `[PRE-REG]` for **`PR-101a..c`** (`47M d8 K=3` Chef's Torch Free-Gain / Iso-Energy + Muon-Focus) & **`PR-102`** (`235M d16` `48k -> 60k` `carnot_monitor_carveout: true` counterfactual replay)
- **Disk Headroom**: Local NVMe `/` = **`66 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.2 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Launching**: **`PR-101a .. PR-101c`** (`3 x 6,000`-step `47.21M d8 K=3` screening of SVD-Free Subspace-Torch Muon `Free-Gain` / `Iso-Energy` & Split-Readout `Muon-Focus`, `~28` min total) $\longrightarrow$ automatically chaining into **`PR-102`** (`235M d16 K*=2` `48k -> 60k` `carnot_monitor_carveout: true` counterfactual replay off archived `PR-98/step_048000.pt`)
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Run**: **`PR-100c`** (`configs/equimuon_seed42_looped_nodrop_carnot_v42_60k.yaml`, final `seed = 42` arm of `n = 3` Seq2Seq `EquiMuon` suite, passed `s = 26,450 / 60,000`, ETA `~00:40 +0100`; **`PR-100a` [`-7.86` mnat `TEST`] & `PR-100b` [`-14.41` mnat `TEST`] completed!**)
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded Milestones & Verifications
1. **`PR-98` (`234.94M d16 K*=2` From-Scratch `EquiMuon`, `0 -> 60,000` Steps, Pre-Reg `0dad6fd`)**: **`7/11 CONFIRMED, 4/11 FALSIFIED`**: finished at `1.05M val_bpb = 0.84774` (`-0.81` mnat vs. `PR-70` `0.84800`), `2.10M = 0.85524` (`-0.99` mnat, `T* = 0.9860`), **`CORE = 0.16123`**, **`w_in_sq = 66.41% ≈ 2/3`**, **`96-SRank = 136.11` (`+5.51`)**, **`L0.q_SRank = 86.46` (`12.7x`)**; forensic audit proved `Epoch-2` `shard_00000` monitor collision at `50k..59k` inflicted a Two-Stroke Heat-Shock + `7,000`-Step `prog_1k = 0` Quench Ratchet compressing `48k`'s `-3.08`-mnat lead (tested directly by `PR-102`).
2. **`PR-100a` (`seed = 43`) & `PR-100b` (`seed = 44`) (`60.31M` Seq2Seq NMT `EquiMuon` @ `60,000`)**: `PR-100a` hit `VAL = 1.32430` (`-6.10` mnat), **`TEST = 1.30774` (`-7.86` mnat, `T* = 1.0125`)**, `TEST B4 = 38.09` (`+0.21`), `ffn_in_sq = 73.37%`; `PR-100b` hit `VAL = 1.32030` (`-13.90` mnat), **`TEST = 1.30609` (`-14.41` mnat, `T* = 1.0125`)**, `TEST B4 = 37.92` (`+0.15`), `ffn_in_sq = 73.31%`.
3. **Engineering & UX Integration (`33982a3..b69033d`, `233+` CPU Tests Passed)**: Integrated PR-grouped LLM run selector + `🏆 Best Flagship` lineage presets, `Probe A` (`muon_focus_sampling`), `Probe B` (Asymmetric `SwiGLU-Enc / ReLU²-Dec`), `Probe D` (`muon_subspace_torch`), and `carnot_monitor_carveout`.

## Queued Next
- **`~00:05 +0100`**: Audit **`PR-101a..c`** (`47M d8 K=3` Chef's Torch `D1/D2` & `Muon-Focus` `A`) on RTX 5090 as **`PR-102`** (`235M d16` `48k -> 60k` `carnot_monitor_carveout`) starts automatically.
- **`~00:40 +0100`**: Score **`PR-100a..c`** (`n = 3, df = 2` Seq2Seq `EquiMuon`) on RTX 4090, refresh `polyglot report`, and pre-register/launch **`PR-103` (Seq2Seq Probe A `muon_focus_sampling`)** & **`PR-104` (Seq2Seq Probe B Asymmetric `SwiGLU-Enc + Wide ReLU²-Dec × EquiMuon`)** on RTX 4090!
