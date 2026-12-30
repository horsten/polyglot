# Polyglot — Horizon-Free Looped Transformers (`polyglot-llm` & `da <-> en` NMT)

## Introduction & Research Philosophy

**Polyglot** started as an experimental laboratory to research architectural and optimizer improvements for compact Transformers — initially focusing on a small, high-efficiency bidirectional **Danish ↔ English (`da <-> en`) Seq2Seq machine translation** model, and later evolving into a full **open-domain causal LLM (`polyglot-llm`)** and **Seamless Horizon-Free SFT** stack as the discoveries made during experimentation proved universal across Transformer paradigms.

Inspired in spirit by Andrej Karpathy's [`nanochat`](https://github.com/karpathy/nanochat) — its from-scratch clarity, self-contained training harness, and rigorous benchmarking — this project deliberately took a different starting point: rather than forking an existing recipe of accumulated heuristics, we began from a **clean baseline** and worked from **first principles** to uncover the underlying mathematical and thermodynamic laws governing how Transformers form, preserve, and sharpen internal circuits. From day one, the research has been conducted as a tight **human–AI partnership between the project author and Gemini Carbon**, combining complementary strengths — human physical intuition, visual anomaly detection across live telemetry phase transitions, and out-of-the-box architectural framing paired with first-principles mathematical derivation, internal SVD/logit forensic x-rays, Zero-HARKing pre-registered experimentation, and custom GPU kernel engineering.

### Why Begin With Compact Bilingual Seq2Seq (`26M–119M`)?
At `26M–60M` parameters on a richly inflected language pair featuring V2 syntactic inversion, lexical polysemy, and non-compositional cultural idioms, full training runs complete in a couple of hours on a single GPU, held-out test cross-entropy (`NLL`) resolves differences below a single millinat across paired seeds, and internal training pathologies — singular-spectrum collapse, rare-subword embedding erosion, logit inverse-temperature drift, or bulk syntactic habits overwriting low-frequency relational circuits — surface immediately in concrete translations.

### From Empirical Anomalies to Transferable Dynamical Laws
Under a strict Zero-HARKing pre-registration discipline (`[PRE-REG]` committed to Git before every experiment in [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md)), `110+` controlled runs on the Seq2Seq testbed uncovered a cohesive set of architectural and thermodynamic training mechanisms:
1. **Zero-Parameter Recursive Picard Looping (`Prelude + Core × K + Coda`)**: Reusing L2-resident core Transformer blocks across $K$ passes with untied per-pass `RMSNorm` gains, yielding a **`> 2×` effective circuit-capacity multiplier** at `68%–74%` BF16 Tensor Core MFU with zero extra matrix memory and zero extra encoder cost during autoregressive decoding.
2. **Horizon-Free Thermodynamic Control (`Carnot` + `Neocortex` Elastic Belay + `Law-12` Homeostatic Sphere-Caps)**: Replacing fixed-horizon `max_steps` schedules (`WSD` / cosine) and manual per-depth weight-decay sweeps with a closed-loop controller driven strictly by the live thermal loss gap ($\mathcal{L}_{\text{live}} - \mathcal{L}_{\text{EMA}}$) on a tiny carved-out training monitor (`0` validation bits), paired with dead-zone Frobenius sphere caps that stabilize multi-epoch matrix gauges without decaying rare BPE token embeddings toward zero.
3. **Multilinear Spectral Equipartition & Selective Subspace Protection (`EquiMuon` + *"Chef's Torch"*)**: Matching per-step angular velocity across `2`-way (`ReLU²`) and `3`-way (`SwiGLU`) matrix products from initialization (`EquiMuon`, boosting both `FP32` generalization and `INT8`/`INT4` activation outlier resilience), and applying an SVD-free `(1 - c)` Trace-Normalized Convex Subspace-Torch (*"Chef's Torch"*) that damps high-frequency Hessian ravine bounce while keeping actively drifting low-frequency reasoning subspaces warm so fragile compositional circuits are not prematurely vitrified or overwritten.

### Evolution to Open-Domain Causal LLMs & The Single-Consumer-GPU Efficiency Thesis
When we tested these laws on **open-domain causal LLM pretraining (`polyglot-llm` on `ClimbMix-400B`, `47M`–`235M` parameters)** and **Seamless Horizon-Free Continuous SFT**, they transferred directly (`Laws 8b–15`):
- Where datacenter speedruns (such as upstream `karpathy/nanochat` on `8×H100` `640 GB` nodes) optimize wall-clock hours to a target `CORE` score by trading large parameter and memory footprints (`~503M–1.16B` total parameters with untied heads and alternating value-embedding tables) for cluster throughput, **Polyglot pursues the single-GPU efficiency frontier**: optimizing the architecture, optimizer physics, and fused training/evaluation kernels so that **comparable or superior reasoning (`COREv2` / `COREnc` / `ChatCORE`) can be trained from scratch on a single consumer GPU (`1× RTX 5090` / `RTX 4090`) at single-session timescales (`~21 min` to `< 12h`, `~14 GiB` VRAM, `< 6 kWh`) with `2.1×–3.7×` fewer parameters** — and quantized down to `13–25 MiB` `INT4`/`INT8` artifacts running at `150–236 tok/s` on low-power edge CPUs.

### Central Documentation & Scoreboards
- **[docs/LEADERBOARD.md](docs/LEADERBOARD.md)** — Central flagship scoreboard comparing `polyglot-llm` (`val_bpb`, **`COREv2`**, **`COREnc`**, `ChatCORE`) and `da <-> en` Seq2Seq NMT (`TEST` NLL/BLEU, Edge-CPU `INT8`/`INT4`) against upstream Karpathy `nanochat` and OpenAI `GPT-2` (`124M`–`1.5B`).
- **[docs/EXECUTIVE_SUMMARY.md](docs/EXECUTIVE_SUMMARY.md)** — Headline quantitative milestones, canonical production recipes, and verbatim qualitative breakthroughs across both lanes.
- **[docs/OPTIMIZER_LAWS_AND_DYNAMICS.md](docs/OPTIMIZER_LAWS_AND_DYNAMICS.md)** — Theoretical monograph & derived dynamical laws (`Laws 1–16`, multilinear `EquiMuon` equipartition, and `Subspace-Torch` Riemannian conductance).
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
uv run polyglot quantize -k checkpoints/edge_26m/best.pt -o edge_26m_int8.pt --bits 8
uv run polyglot translate -k edge_26m_int8.pt --device cpu "Rødgrød med fløde er en klassisk dansk sommerdessert."

# 5. Run the test suite
uv run pytest -q
```
