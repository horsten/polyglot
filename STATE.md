# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-30 00:48 +0100`
- **Helm Status**: **ACTIVE** (`"you have the helm"` — Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: committing `PR-100a..c` (`n = 3` Seq2Seq `EquiMuon` `-9.39 ± 2.57` mnat `TEST`, `3/5 CONFIRMED, 2/5 FALSIFIED`) & `PR-101a..c` (`47M` Iso-Energy Chef's Torch `PR-101b` `-2.99` mnat `1.05M` / `-2.21` mnat `2.10M` win + `PR-101a` `CORE = 0.08990` + `PR-101c` `T* = 0.9978` / `+266` mnat diagnostic falsification, `2/4 CONFIRMED, 2/4 FALSIFIED`) `[OUTCOME]`s, plus `[PRE-REG]` for **`PR-103`** (Asymmetric `SwiGLU-Enc + Wide ReLU²-Dec × EquiMuon`) & **`PR-104`** (Seq2Seq Iso-Energy Subspace-Torch)
- **Disk Headroom**: Local NVMe `/` = **`67 GB` free** (`> 35 GB` circuit-breaker floor); Archive `/run/media/th/Library` = **`2.1 TB` free**

## Active GPU Jobs (`tmux`)
- **`tmux %1` — RTX 5090 (`PCI_BUS_ID=0`, `32 GB`)**:
  - **Run**: **`PR-102`** (`configs/llm_235m_d16_k2_equimuon_carveout_48k_60k.yaml`, `234.94M d16 K* = 2` `48,000 -> 60,000` counterfactual `carnot_monitor_carveout: true` replay off archived `PR-98/step_048000.pt`; `50k..54k` collision-elimination & `54k CORE` milestone due `~01:55 +0100`, `60k` finish `~03:00 +0100`)
- **`tmux %3` — RTX 4090 (`PCI_BUS_ID=1`, `24 GB`)**:
  - **Launching**: **`PR-103`** (`asym_swiglu_enc_relusq_dec_equimuon_seed43_60k`, `0 -> 60,000`, `~2.2h`) $\longrightarrow$ automatically chaining into **`PR-104`** (`equimuon_subspace_torch_isonorm_seed43_60k`, `0 -> 60,000`, `~2.2h`)
- **`tmux %0`**: Antigravity host session (**never touch**)

## Last 3 Recorded Milestones & Verifications
1. **`PR-101a..c` (`47.21M d8 K=3` Chef's Torch & `Muon-Focus` Tournament, Pre-Reg `6c857a8`)**: **`2/4 CONFIRMED, 2/4 FALSIFIED`**: Iso-Energy Spatial Chef's Torch **`PR-101b`** (`normalize_rms = true`) accelerated `-8.80` mnats across Carnot cooling (`c: 0.99 -> 0.15`) to **beat From-Scratch `EquiMuon` `PR-96b` by `-2.99` mnats on `1.05M` (`1.02937` vs. `1.03028 bpb`) and `-2.21` mnats on `2.10M` (`1.03661` vs. `1.03729 bpb`)** while lifting `5,500`-item `CORE` (`0.0675 -> 0.0709`); Free-Gain `PR-101a` hit **`CORE = 0.08990`** (`> 110M PR-97 @ 6k` `0.08670`) and preserved `"size of the suitcase was too small"`; raw top-2 margin `Muon-Focus` (`PR-101c`) proved `Law 8` `T* = 0.9978` readout invariance & `SRank = 87.96` (`+6.28`) while falsifying raw-margin focus (`+266` mnats via aleatoric coin-flip amplification).
2. **`PR-100a..c` (`n = 3` `60.31M` Seq2Seq Encoder-Decoder `EquiMuon` @ `60,000`, Pre-Reg `eafb9a9`)**: **`3/5 CONFIRMED, 2/5 FALSIFIED`**: `3 / 3` seeds won on Held-Out `1,951`-pair `TEST` NLL by **`-7.86, -14.41, -5.90` mnats (`mean = -9.39 ± 2.57` mnats)** and `3 / 3` seeds won on `TEST` Beam-4 BLEU (`38.01` vs. `37.88`), with `inj_sq = 0.83%`, `ffn_in_sq = 73.53% ≈ 3/4`, and `ΔSRank = +1.89 ± 0.10` ($p = 0.0026^{**}$); two-sided $df = 2$ seed-$t$ `p = 0.0676` missed `< 0.050` solely from `seed = 44`'s huge `-14.41`-mnat win spread.
3. **`PR-98` (`234.94M d16 K*=2` From-Scratch `EquiMuon`, `0 -> 60,000` Steps, Pre-Reg `0dad6fd`)**: **`7/11 CONFIRMED, 4/11 FALSIFIED`**: `0.84774 bpb`, `CORE = 0.16123`, `w_in_sq = 66.41% ≈ 2/3`, `96-SRank = 136.11`.

## Queued Next
- **`~01:55 +0100`**: Midpoint check on **`PR-102`** (`50k..54k` monitor-carveout thermal-gap stability & `54k CORE` on RTX 5090) and **`PR-103`** (`~35k / 60k` Asymmetric `SwiGLU-Enc + Wide ReLU²-Dec` on RTX 4090).
- **`~03:00 +0100`**: Score **`PR-102` (`60k`)** & **`PR-103` (`60k`)**, launch Carnot-Gated (`1 - c`) Iso-Energy Subspace-Torch + `carnot_monitor_carveout` on RTX 5090 while **`PR-104`** runs on RTX 4090!
