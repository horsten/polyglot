# Polyglot — Horizon-Free Looped Transformers (`polyglot-llm` & `da <-> en` NMT)

A modular, from-scratch PyTorch research & engineering codebase exploring **recursive Picard-looped Transformer architectures** (`Prelude + Core × K + Coda`), **thermodynamic optimizer physics** (`HybridMuonAdamW` with `Polar Express`, `NorMuon`, `EquiMuon`, `(1 - c)` Trace-Normalized Convex Subspace-Torch *"Chef's Torch"*, `Law-12` Homeostatic Sphere-Cap Weight Decay, `Neocortex` FP32 EMA Moving-Belay, and Closed-Loop `Carnot` Thermal-Gap Control), **Seamless Horizon-Free Continuous SFT**, and **Edge-CPU `INT8`/`INT4` Deployment** on a dual-GPU workstation (`RTX 5090` + `RTX 4090`).

Central documentation & scoreboards:
- **[docs/LEADERBOARD.md](docs/LEADERBOARD.md)** — Central flagship scoreboard comparing `polyglot-llm` (`val_bpb`, **`COREv2`**, **`COREnc`**, `ChatCORE`) and `da <-> en` Seq2Seq NMT (`TEST` NLL/BLEU, Edge-CPU `INT8`/`INT4`) against Karpathy `nanochat` and OpenAI `GPT-2` (`124M`–`1.5B`).
- **[docs/EXECUTIVE_SUMMARY.md](docs/EXECUTIVE_SUMMARY.md)** — Headline quantitative milestones, canonical production recipes, and qualitative breakthroughs.
- **[docs/OPTIMIZER_LAWS_AND_DYNAMICS.md](docs/OPTIMIZER_LAWS_AND_DYNAMICS.md)** — Theoretical monograph & derived dynamical laws (`Laws 1–13`, multilinear `EquiMuon` equipartition, and `Subspace-Torch` Riemannian conductance).
- **[docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md)** — Strictly append-only pre-registered (`[PRE-REG]` → `[OUTCOME]`) experimental ledger (`PR-01` through `PR-112+`).

---

## Two Unified Research & Production Lanes

### Lane A: Open-Domain Causal Decoder-Only LLM (`polyglot-llm`)
- **Pretraining (`ClimbMix-400B`)**: `47.2M` (`d8`), `110.2M` (`d12`), and `234.9M` (`d16`, `16L × K=2 → 30L_eff` `ReLU²`) causal Transformers with **`0`-ULP bit-for-bit deterministic stop/resume continuation parity** (`training.deterministic: true`).
- **Flagship Efficiency (`PR-107`)**: In `< 12 hours` on a **single RTX 5090** (`60,000` steps = `1.97B` tokens), the `234.9M` Chef's Torch model reaches `1.05M val_bpb = 0.84345` (`2.76922` nats) and surpasses `110M–355M` baselines trained on `3.4×–5×` more tokens (see [docs/LEADERBOARD.md](docs/LEADERBOARD.md)).
- **Seamless Horizon-Free SFT & Interactive Chat (`polyglot-llm sft` / `chat --web`)**: Continuous fine-tuning inheriting `W_live`, `W_EMA` (`β = 0.996`), `EquiMuon` momentum, warm `torch_drift_buf` (`0.30×` protective simmer on settled pretraining valleys), and `Carnot` thermal-gap control (`PR-112`), eliminating the SFT Alignment Tax while adding multi-turn conversation and `<|python_start|>...<|output_end|>` AST Python calculator tool use.

```bash
# Train / resume a causal LLM preset on RTX 5090
uv run polyglot-llm train --config configs/llm_235m_d16_k2_equimuon_chefs_torch_60k.yaml --device 5090

# Seamless Horizon-Free Continuous SFT on any base checkpoint
uv run polyglot-llm sft \
  --base checkpoints_llm/llm_235m_d16_k2_equimuon_chefs_torch_60k/best.pt \
  --config configs/sft_full_nanochat_mix_seamless.yaml

# Launch interactive terminal or browser chat UI (with live Python calculator tool-use)
uv run polyglot-llm chat --checkpoint checkpoints_llm/sft_llm_235m_d16_k2_equimuon_chefs_torch_60k_full_nanochat_mix_seamless/best.pt --web --port 8000

# Refresh standalone HTML & Markdown comparison dashboards (with optional historical CORE backfill)
CUDA_VISIBLE_DEVICES="" uv run polyglot-llm report
```

### Lane B: Bidirectional `da <-> en` Encoder-Decoder NMT & Edge-CPU `INT8`/`INT4` (`polyglot`)
- **`25.8M` Edge → `118.7M` Flagship Looped `Prelude-Core-Coda` Seq2Seq Transformers**: Trained on leak-free `OPUS-100` + `11.11M`-pair multi-domain Danish-English corpora (`39.41` FP32 / **`39.48` `INT8`** Held-Out `TEST` Beam-4 SacreBLEU at `118.7M`).
- **Zero-Dependency `INT8` (`W8A32` / `W8A8`) & Packed `4`-Bit (`W4g64`) Edge-CPU Quantization (`polyglot quantize`)**: Runs Beam-4 bidirectional translation in `83–125 ms` (`149–236 tok/s`) on `4` Intel Gracemont Efficiency Cores (`Intel N100` mini-PC class) from a `13.1 MiB` (`INT4`) / `24.7 MiB` (`INT8`) single-file checkpoint (`PR-110`).

---

## Benchmark Integrity & Fair Comparison: `COREnc` vs. `COREv2`

During `PR-107` evaluation, a forensic audit of all `22` tasks in the upstream DCLM / `nanochat` `eval_bundle` (`core.yaml` + `eval_meta_data.csv` + `eval_data/*.jsonl`) uncovered an **upstream preprocessing defect affecting all three single-letter `['A', 'B', 'C', 'D']` multiple-choice tasks** (`19 / 22` tasks in the upstream bundle have exact random baselines and direct semantic completions, while all `3 / 22` letter-label tasks were truncated from `5` or `11` choices down to `4` choices without updating `eval_meta_data.csv` or extracting the embedded option texts):

| Upstream DCLM / `nanochat` Task | Rows (`100%` `4`-Choice `A..D`) | Upstream `COREnc` Defect in `eval_bundle` | Pathology Induced Under `COREnc` | **`COREv2` Fix (Verified Across `11,451 / 11,451` Rows)** |
| :--- | :---: | :--- | :--- | :--- |
| **`commonsense_qa`** | `1,221` (`10`-shot) | Truncated `5 → 4` choices (`A..D`), folded removed `E`-gold items into `'C'` (**`44.0%` `'C'` in `[:250]`**), left stale **`20.0%` (`1/5`)** baseline, and scored single-letter `['A'..'D']`. | A trivial `"always output C"` guesser scores **`+0.3000`** (`9×` `GPT-2 XL 1.5B`'s `+0.0338`); early checkpoints spike to `+0.29` by copying `'C'` while mature models without letter-binding drop to `+0.03` (`PR-70 @ 60k`: `+0.0300` `COREnc` vs. **`+0.2107` `COREv2`**). | Extracts the `4` embedded semantic answer strings (`\nAnswer: <choice_text>`, matching `arc_easy` / `piqa`) and centers at true **`25.0%` (`1/4`)** baseline. |
| **`bigbench_language_identification`** | `10,000` (`10`-shot) | Truncated `11 → 4` choices (`A..D`), left stale **`9.10%` (`1/11`!)** baseline, and scored single-letter `['A'..'D']`. | A pure `25.0%` uniform coin-flip receives **`(0.25 - 0.091) / 0.909 = +0.1749` free phantom centered accuracy** (`+0.80 pp` free boost on the `22`-task mean — OpenAI `GPT-2 XL 1.5B`'s published `+0.174917` is literally `25.00%` random chance!). | Extracts the `4` embedded language names (`["Nepali", ...]`, `\nAnswer: <lang>`) and centers at true **`25.0%` (`1/4`)** baseline (`E[random] = 0.0000`). |
| **`agi_eval_lsat_ar`** | `230` (`3`-shot) | Truncated `5 → 4` choices (`A..D`, `30.0%` `'D'`), left stale **`20.0%` (`1/5`)** baseline, and scored single-letter `['A'..'D']`. | Uniform `25.0%` coin-flipping receives **`+0.0625`** free centered accuracy (`GPT-2 124M` `+0.0326` & `355M` `+0.0380` are `< 23.1%` raw, below `25%` 4-choice chance). | Extracts the `4` embedded schedule options (`\nAnswer: <option>`) and centers at true **`25.0%` (`1/4`)** baseline (`E[random] = 0.0000`). |

### Our Dual-Reporting Policy (`COREv2` + `COREnc`)
To guarantee **100% transparency and prevent apples-to-oranges comparisons**, `polyglot-llm` computes, logs, and reports **both** metrics side-by-side in `metrics.jsonl`, CLI output, [reports/llm_comparison.html](reports/llm_comparison.html), and [docs/LEADERBOARD.md](docs/LEADERBOARD.md):
1. **`COREnc` (*`nanochat` / upstream DCLM 22-task parity*)**: Unmodified upstream `eval_bundle` scoring — use **`COREnc`** whenever comparing directly against published external `nanochat` runs or historical DCLM CSVs.
2. **`COREv2` (*Polyglot Corrected Semantic 22-Task `CORE`*)**: Replaces the 3 defective single-letter `A..D` wrappers above with their extracted `4`-choice semantic completions centered at the true **`25.0%` (`1/4`)** baseline (leaving the other `19 / 22` clean tasks untouched so `E[uniform random] = 0.0000` across all `22` tasks). For fair head-to-head comparison under `COREv2`, [scripts/eval_gpt2_core_v2_references.py](scripts/eval_gpt2_core_v2_references.py) evaluates official OpenAI `GPT-2` (`124M`, `355M`, `774M`, `1.5B`) weights under **both** `COREnc` (verifying exact match to `openai-community-gpt2*.csv`) and `COREv2`.

---

## Seq2Seq Architectural Highlights & Design Rationale (`da <-> en`)

### 1. Why an Encoder-Decoder Transformer at ~60M Parameters?
For dedicated Machine Translation at the ~60M scale, a modernized **Pre-Norm Encoder-Decoder** significantly outperforms a decoder-only model of equal parameter count:
- The **Encoder** attends bidirectionally over the entire source sentence once.
- The **Decoder** generates target subwords autoregressively, caching static encoder Cross-Attention `K/V` projections on step 0 alongside incremental causal Self-Attention `K/V` states.
- **Bidirectional in one model (`da -> en` and `en -> da`)**: A shared 16,384-token Byte-Level BPE vocabulary (tied across encoder input, decoder input, and LM readout head) uses a single target-language control prefix on the source (`<2en>` or `<2da>`), allowing both directions to share cross-lingual representations.

Every matrix dimension in the baseline `60M` configuration ([configs/default_60m.yaml](configs/default_60m.yaml)) is a clean multiple of **64 / 256** (`d_model=512`, `head_dim=64`, `d_ff=1792`, `vocab_size=16384`) for peak `bfloat16` Tensor Core utilization on Blackwell (`sm_120`):

| Component | Shape / Structure | Parameters | Share | Optimizer |
| :--- | :--- | ---: | ---: | :--- |
| Shared BPE Embedding & Tied LM Head | `16,384 × 512` | 8,388,608 | 13.91% | **AdamW** (`wd=0.01`) |
| 6× Encoder Self-Attention (`Q, K, V, O`) | `6 × 4 × (512 × 512)` | 6,291,456 | 10.43% | **Muon** |
| 6× Encoder SwiGLU FFN (`gate, up, down`) | `6 × 3 × (512 × 1,792)` | 16,515,072 | 27.38% | **Muon** |
| 6× Decoder Causal Self-Attention | `6 × 4 × (512 × 512)` | 6,291,456 | 10.43% | **Muon** |
| 6× Decoder Cross-Attention | `6 × 4 × (512 × 512)` | 6,291,456 | 10.43% | **Muon** |
| 6× Decoder SwiGLU FFN (`gate, up, down`) | `6 × 3 × (512 × 1,792)` | 16,515,072 | 27.38% | **Muon** |
| 32× Pre-Norm `RMSNorm` Scale Vectors | `32 × 512` | 16,384 | 0.03% | **AdamW** (`wd=0.0`) |
| **Total** | **6 + 6 Layers** | **60,309,504** | **100.0%** | **86.1% Muon / 13.9% AdamW** |

### 2. Hybrid Muon + AdamW Optimization ([src/polyglot/optim/muon.py](src/polyglot/optim/muon.py))
- **Muon for all internal 2D weight matrices (`85.7%–86.1%` of params)**:
  - Supports quintic **Newton-Schulz** (`newton_schulz`, 5 steps) and **Polar Express** (`polar_express`, 8–16 steps, cushioned `l0 = 1e-4`) minimax orthogonalization in `bfloat16`, per-neuron **NorMuon** variance normalization, multilinear **EquiMuon** spectral equipartition (`2`-way `ReLU²` / `3`-way `SwiGLU`), SVD-free **`(1 - c)` Trace-Normalized Convex Subspace-Torch** (*"Chef's Torch"*), and persistent 3D `@torch.compile` Tensor Core GEMMs with *zero* SVD calls.
  - Attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and FFN (`w_gate`, `w_up`, `w_down` / `w_in`, `w_out`) projections are kept as **separate `nn.Linear` matrices** so Muon orthogonalizes each linear subspace's singular spectrum independently.
- **AdamW for embeddings & 1D norms (`13.9%–14.3%` of params)**, governed jointly with Muon under **`Law-12` Homeostatic Sphere-Cap Weight Decay** and **Closed-Loop `Carnot` Thermal-Gap Control** ([docs/OPTIMIZER_LAWS_AND_DYNAMICS.md](docs/OPTIMIZER_LAWS_AND_DYNAMICS.md)).

### 3. RoPE in Encoder-Decoder Cross-Attention ([src/polyglot/model/positional.py](src/polyglot/model/positional.py))
By default (`rope_in_cross_attention=false`), Polyglot applies RoPE strictly inside encoder and decoder **self-attention**, injecting rich relative-position structure into hidden representations without imposing a cross-lingual index-alignment penalty across Danish V2 inversion vs. English SVO.

---

## Seq2Seq Quickstart (`da <-> en`)

```bash
# 1. Install dependencies
uv sync --extra dev

# 2. Inspect hardware, architecture & Muon/AdamW routing
uv run polyglot inspect --config configs/default_60m.yaml

# 3. Prepare Danish-English corpus & Byte-Level BPE tokenizer
uv run polyglot prepare --config configs/default_60m.yaml

# 4. Train, evaluate, quantize to INT8/INT4, & translate
uv run polyglot train --config configs/default_60m.yaml
uv run polyglot evaluate --checkpoint checkpoints/default_60m/best.pt --split test --beams 4
uv run polyglot quantize checkpoints/edge_26m/best.pt -o edge_26m_int8.pt --mode int8
uv run polyglot translate -k edge_26m_int8.pt --device cpu "Rødgrød med fløde er en klassisk dansk sommerdessert."

# 5. Run the test suite
uv run pytest -q
```
