# STATE.md — Live Operational Snapshot (`polyglot`)

- **Updated**: `2026-12-31 19:45 +0100`
- **Helm Status**: **ALL CAMPAIGNS COMPLETE & BOTH GPUs IDLE / READY FOR USER** (Orchestrator `9de72506-78f8-4195-a46a-28c60dfaf744`)
- **Git `HEAD`**: Completed **`PR-116c` (`5.90B` Flagship `0.80908 bpb`, `COREv2 = 0.1920`, `COREnc = 0.1963`)**, **`PR-118A..E` (`Laws 15a–15f` Online Consensus & Zero-Teacher `Auto-Fan-Out` Self-Distillation)**, **`PR-119` (`5.90B` Flagship Seamless SFT + Consensus Suite `F0..F3`)**, and wired automatic **Law-8 Readout Impedance (`lr_adamw ≤ 0.10 · lr_muon`)** into `ChatOnlineTrainer` (`polyglot-llm chat --web`).
- **Disk & GPU VRAM Headroom**: Local NVMe `/` = **`> 42 GB` free** (`> 35 GB` floor; `Library` = **`1.3 TB` free**); **RTX 5090 (`GPU 0`, `tmux %1`) = IDLE (`29.5 GiB` free)**; **RTX 4090 (`GPU 1`, `tmux %5`) = IDLE (`24.1 GiB` free)**.

## Ready-to-Chat `5.90B` Flagship Checkpoints (`polyglot-llm chat --web`)
- **Ultra-Concise `12.6`-Token Persona (`PR-119 F3`: `2.5%` runaway, `10%` bluff, `100%` raw base `COREv2 = 0.1888`, auto-paired with `F1` `19/40` deliberative baseline in Dual-Stream Compare + `F2` `COREnc = 0.1997` in `🔥 Load Hot`)**:
  ```bash
  uv run polyglot-llm chat \
    -k checkpoints_llm/sft_pr116c_5b9_delim_calc_100_interactive/flagship_concise_calc_consensus.pt \
    --device 4090 --web --port 8001
  ```
- **Raw `5.90B` Pretrained Champions (`PR-116c`)**:
  - `checkpoints_llm/llm_235m_d16_k2_chefs_torch_sb128k_fork92k_ctrl_94k5/best.pt` (`s = 114,000`: **`0.80908 bpb`**, `COREv2 = 0.1887`, `COREnc = 0.1956`)
  - `checkpoints_llm/llm_235m_d16_k2_chefs_torch_sb128k_fork92k_ctrl_94k5/best_core.pt` (`s = 113,000`: `0.80961 bpb`, **`COREv2 = 0.1920`**, **`COREnc = 0.1963`**)

## Last 3 Recorded `[OUTCOME]`s
1. **`PR-119` (`5.90B` `PR-116c @ 114k` Delimiter+Calc Seamless SFT & Consensus `F0..F3`)**: `1/6 CONFIRMED, 5/6 FALSIFIED` — `F0` hit `0.83270 bpb` (`-19.9` mnats vs. `W_100`) & `COREv2 = 0.1850`; `F1` hit **`19/40 (47.5%)` strict / `24/40 (60%)` legacy** blind 5-axis reasoning; zero-teacher `F2` hit **all-time post-SFT `COREnc = 0.19965` (`COREv2 = 0.18852`)**; `F3` delivered a **`35×` `Auto-Fan-Out` ignition jump (`35/48`)**, `2.5%` runaway, and **`100%` raw `5.90B` `COREv2 = 0.18876`** (`Law 15g`).
2. **`PR-116c` (`234.94M d16 K* = 2` `128k`-Superbatch `94.5k → 114k` = `5.898B` Tok on RTX 5090)**: **`3/3 CONFIRMED`** — **`val_bpb = 0.80908` (`2.65641`)** (`-48.75` mnats vs. `5.90B` `PR-76` & `-12.74` mnats vs. `11.80B` `PR-86` in `0.5×` tokens at `86.3%` MFU), **peak `COREv2 = 0.19202`**, **peak `COREnc = 0.19626`** (`> GPT-2 Medium 355M` on both scales).
3. **`PR-118E` (`Law 15f` `max_bpb_drift = 0.0065` Zero-Teacher `Auto-Fan-Out` on `W_100`)**: **`3/4 CONFIRMED, 1/4 FALSIFIED`** — `9.0×` zero-teacher self-ignition (`2 → 2 → 5 → 18` + `12/12` Picard), `5.0%` runaway, `COREv2 = 0.18282`, and **`14/40 > 13/40` beating human-supervised `W_125`** with symmetric polarity (`2/4, 3/4`) and `3.1×` lower `ClimbMix` drift.

## Next Queued Frontier Ideas (`docs/IDEAS_BACKLOG.md`)
1. **Scale `128k`-Superbatch (`87%+` MFU) `EquiMuon + PE-12 + (1 - c) Chef's Torch` to `d20` (`~450M` params)**.
2. **`≥ 20%`-Tool-Bootstrapped Executable Python / Math `Auto-Fan-Out` Self-Play** (crossing `Law 15d`'s greedy `<|python_start|>` token-#1 threshold).
3. **Balanced `35–65`-Token Two-Sentence Consensus Persona (`Law 15g`)** combining `F1`'s `19/40` multi-clause deliberation with `F3`'s `2.5%` clean halting.
