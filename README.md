# Polyglot (`da <-> en`)

A clean, modular, self-documenting **~60.3M parameter Encoder-Decoder Transformer** for bidirectional **Danish ↔ English** machine translation, written from scratch in pure PyTorch, optimized with a hybrid **Muon + AdamW** setup, and tuned for single-GPU training on an **NVIDIA RTX 5090**.

---

## Architectural Highlights & Design Rationale

### 1. Why an Encoder-Decoder Transformer at ~60M Parameters?
For dedicated Machine Translation at the ~60M scale, a modernized **Pre-Norm Encoder-Decoder** significantly outperforms a decoder-only model of equal parameter count:
- The **Encoder** attends bidirectionally over the entire source sentence once.
- The **Decoder** generates target subwords autoregressively, caching static encoder Cross-Attention `K/V` projections on step 0 alongside incremental causal Self-Attention `K/V` states.
- **Bidirectional in one model (`da -> en` and `en -> da`)**: A shared 16,384-token Byte-Level BPE vocabulary (tied across encoder input, decoder input, and LM readout head) uses a single target-language control prefix on the source (`<2en>` or `<2da>`), allowing both directions to share cross-lingual representations.

Every matrix dimension in the default flagship configuration ([configs/default_60m.yaml](configs/default_60m.yaml)) is a clean multiple of **64 / 256** (`d_model=512`, `head_dim=64`, `d_ff=1792`, `vocab_size=16384`) for peak `bfloat16` Tensor Core utilization on Blackwell (`sm_120`):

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

---

### 2. Hybrid Muon + AdamW Optimization ([src/polyglot/optim/muon.py](src/polyglot/optim/muon.py))
- **Muon for all 108 internal 2D weight matrices (`51.90M` params, `86.1%`)**:
  - Supports both quintic **Newton-Schulz** (`newton_schulz`, 5 steps) and **Polar Express** (`polar_express`, 8–16 steps) polynomial orthogonalization in `bfloat16`, optional per-neuron **NorMuon** variance normalization, decoupled or **Iso-Radius (`coupled_lr`)** weight decay, and batched 3D `@torch.compile` Tensor Core GEMMs with *zero* SVD calls.
  - Attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and SwiGLU (`w_gate`, `w_up`, `w_down`) projections are intentionally kept as **separate `nn.Linear` matrices** rather than fused concatenated tensors so Muon orthogonalizes each linear subspace's singular spectrum independently.
  - You can toggle between Polyglot's readable, self-documenting pure-PyTorch `Muon` (`optim.muon_backend=custom`) and PyTorch's native C++/CUDA `torch.optim.Muon` (`optim.muon_backend=torch`).
- **AdamW for the remaining `8.40M` params (`13.9%`)**:
  - **Embeddings & LM readout**: Even though an `nn.Embedding(V, d)` table is stored as a 2D tensor, it is a *sparse row-lookup dictionary*, not a dense linear operator; orthogonalizing across all 16,384 rows would corrupt unvisited token vectors on every step.
  - **1D `RMSNorm` / `LayerNorm` & biases**: Vector parameters have no 2D singular spectrum and are routed to AdamW with zero weight decay, acting as per-channel sublayer valves and output inverse-temperature thermostats.
- **Empirical Laws & Sub-Surface Dynamics ([docs/OPTIMIZER_LAWS_AND_DYNAMICS.md](docs/OPTIMIZER_LAWS_AND_DYNAMICS.md))**:
  - Documents our controlled 12-run experimental program (`50k`–`120k` steps across OPUS-100 and an `11.11M`-pair multi-domain corpus), deriving and verifying the quantitative laws governing container radius ($R^* \propto \sqrt{\eta/\lambda}$), angular packing violence ($\Delta\theta^* = \sqrt{2\eta\lambda}$), quadratic/power-law Decay-to-Zero scheduling, Muon:AdamW interface impedance matching (`~11.7:1` LR ratio & $\beta_{\text{out}} \propto \|e_v\|_2 \cdot \bar{\gamma}_{\text{dec}}$), and sub-surface logit dynamics on idiomatic Danish directional particles (`"hen"`).

---

### 3. RoPE in Encoder-Decoder Cross-Attention ([src/polyglot/model/positional.py](src/polyglot/model/positional.py))
In self-attention, queries and keys belong to the same sequence, so Rotary Position Embeddings (RoPE) make attention scores a clean function of relative token distance $(n - m)$. In **cross-attention**, queries come from the target language while keys come from the source language—whose word order frequently differs (e.g. Danish V2 inversion vs. English SVO). By default (`rope_in_cross_attention=false`), Polyglot applies RoPE strictly inside encoder and decoder **self-attention**, injecting rich positional structure into hidden representations without imposing an artificial cross-lingual index-alignment penalty.

---

### 4. Dataset Pipeline & RTX 5090 Throughput Optimizations
- **Public Parallel Corpora ([src/polyglot/data/datasets.py](src/polyglot/data/datasets.py))**:
  - Default: **`Helsinki-NLP/opus-100` (`da-en`)** — ~1M diverse parallel Danish-English sentence pairs (subtitles, news, web, documentation, parliament) with official held-out validation (2,000) and test (2,000) splits, hosted natively as Parquet on Hugging Face.
  - Built-in presets also support **`europarl`** (`Helsinki-NLP/europarl`, ~2M formal pairs), **`opus-100+europarl`** (~3M combined pairs with leak-free held-out splits), or any local `.tsv` / `.jsonl` corpus.
  - Includes whitespace normalization, length & length-ratio filtering, untranslated-artifact removal, deduplication, and validation/test leak stripping.
- **Lossless Nordic Byte-Level BPE ([src/polyglot/tokenizer.py](src/polyglot/tokenizer.py))**:
  - Unicode NFC normalization + 256-byte base alphabet ensures Danish `æ, ø, å, Æ, Ø, Å` never degrade into `<unk>`.
  - The trained tokenizer JSON is embedded **directly inside every `.pt` checkpoint**, making checkpoints 100% single-file portable.
- **Flat CSR Tensor Cache & Length-Bucketed Batching ([src/polyglot/data/collator.py](src/polyglot/data/collator.py))**:
  - Pre-tokenized corpora are stored as flat Compressed Sparse Row (`offsets: int64`, `tokens: int32`) tensors (<180 MB RAM for 1M pairs, ~50 ms load time).
  - `LengthBucketBatchSampler` uses vectorized tensor sorting (`torch.randperm` + `torch.argsort`) and worker-side CSR pre-batching (`PreBatchedSeq2SeqDataset`) to pack similar-length sentences up to `max_tokens_per_batch=32768` (`grad_accum_steps=1`) while streaming asynchronously onto the GPU via a dedicated CUDA prefetch stream.
  - `torch.compile(..., dynamic=True)` is warmed up upfront with asymmetric `(src_len != tgt_len)` dummy shapes so Dynamo never specializes `src_len == tgt_len` or stalls mid-training, while `Muon.step()` stacks equal-shape matrices into 3 batched 3D `@torch.compile` Tensor-Core GEMM groups and the training loop avoids all per-step `.item()` CPU–GPU synchronization barriers.
  - `resolve_device("auto")` automatically ranks multi-GPU systems by `(compute_capability, total_memory)` and calls `torch.cuda.set_device` so training exclusively targets your **RTX 5090** (`sm_120`, 32 GB) without creating stray CUDA contexts on secondary GPUs.

---

## Quickstart

### 1. Environment Setup
```bash
uv sync --extra dev
```

### 2. Inspect Hardware, Architecture & Muon/AdamW Routing
```bash
uv run polyglot inspect --config configs/default_60m.yaml
```

### 3. Download & Prepare the Danish-English Dataset + BPE Tokenizer
```bash
# Default: Helsinki-NLP/opus-100 (da-en, ~1M parallel pairs)
uv run polyglot prepare --config configs/default_60m.yaml

# Optional: combine OPUS-100 + Europarl (~3M parallel pairs)
uv run polyglot prepare --config configs/default_60m.yaml --set data.dataset_name=opus-100+europarl
```

### 4. Train on RTX 5090 (`bfloat16` + `torch.compile` + Muon & AdamW)
```bash
uv run polyglot train --config configs/default_60m.yaml

# Resume smoothly from any saved checkpoint:
uv run polyglot train --config configs/default_60m.yaml --resume checkpoints/default_60m/latest.pt
```

### 5. Translate & Chat Interactively
```bash
# Single sentence (automatically detects Danish -> English or English -> Danish!)
uv run polyglot translate "Rødgrød med fløde er en klassisk dansk sommerdessert."

# Explicit target direction & beam search width
uv run polyglot translate "We are training a neural translator on an RTX 5090." --to da --beams 4

# Batch file or shell pipeline
uv run polyglot translate --input input_da.txt --output output_en.txt --to en
echo "Hvordan går det i København i dag?" | uv run polyglot translate --raw

# Interactive GPU-resident REPL (/to auto|en|da, /beams N, /sample, /quit)
uv run polyglot chat --checkpoint checkpoints/default_60m/best.pt
```

### 6. Evaluate SacreBLEU & chrF2++
```bash
uv run polyglot evaluate --checkpoint checkpoints/default_60m/best.pt --split test --beams 4
```

---

## Modular Experimentation via `--set` Overrides

Every architectural and optimizer choice is modular and swappable without editing code:

```bash
# Swap SwiGLU -> GELU, RMSNorm -> LayerNorm, RoPE -> Sinusoidal positional encodings:
uv run polyglot train -c configs/small_15m.yaml \
  --set model.ffn_type=gelu \
  --set model.norm_type=layernorm \
  --set model.pos_encoding=sinusoidal

# Enable Grouped-Query Attention (8 query heads, 2 KV heads) & PyTorch's built-in C++ Muon:
uv run polyglot train -c configs/default_60m.yaml \
  --set model.n_kv_heads=2 \
  --set optim.muon_backend=torch \
  --set optim.scheduler=cosine
```

---

## Repository Map

```text
polyglot/
├── configs/
│   ├── default_60m.yaml          # Baseline OPUS-100 (890k pairs) 60.31M Da<->En preset
│   ├── augmented_d2z_60m.yaml    # Multi-domain (11.11M pairs) 120k Decay-to-Zero flagship preset
│   ├── sweep_60k_base.yaml       # Controlled 60k factorial sweep anchor (S0..S6)
│   ├── small_15m.yaml            # Fast ~15M ablation & iteration preset
│   └── tiny_debug.yaml           # <1M CPU/GPU smoke-test preset
├── docs/
│   └── OPTIMIZER_LAWS_AND_DYNAMICS.md  # Empirical laws, SVD geometry & sub-surface linguistic dynamics
├── scripts/
│   ├── overnight_5090.sh         # RTX 5090 4-arm factorial sweep runner
│   └── overnight_4090.sh         # RTX 4090 3-arm factorial sweep runner
├── src/polyglot/
│   ├── config.py                 # Typed dataclasses, YAML serialization, dot-path CLI overrides
│   ├── hardware.py               # Multi-GPU ranking (auto-selects RTX 5090), TF32 & BF16 AMP
│   ├── tokenizer.py              # Shared Da+En Byte-Level BPE tokenizer wrapper
│   ├── checkpoint.py             # Atomic single-file checkpoints (weights + config + tokenizer)
│   ├── coverage.py               # Corpus lexical & BPE subword coverage auditor
│   ├── reporting.py              # Interactive standalone HTML & GFM canary comparison reports
│   ├── data/
│   │   ├── datasets.py           # Multi-domain HF/Parquet/local loaders, leak-free cleaner, CSR cache
│   │   └── collator.py           # Bidirectional dataset, length-bucket sampler, multiple-of-16 padding
│   ├── model/
│   │   ├── norm.py               # RMSNorm & LayerNorm
│   │   ├── positional.py         # RoPE, Sinusoidal, and Learned positional encodings
│   │   ├── ffn.py                # SwiGLU & Standard (GELU/ReLU) feed-forward blocks
│   │   ├── attention.py          # Multi-Head / GQA Self- & Cross-Attention with SDPA & KV cache
│   │   ├── layers.py             # Pre-Norm EncoderLayer & DecoderLayer
│   │   └── transformer.py        # Seq2SeqTransformer, scaled residual init, parameter audit
│   ├── optim/
│   │   ├── muon.py               # Newton-Schulz / Polar Express / NorMuon + HybridMuonAdamW router
│   │   └── scheduler.py          # WSD (cosine, linear, sqrt, quad), Cosine, and Constant schedules
│   ├── training/
│   │   ├── metrics.py            # Corpus SacreBLEU, chrF2++, and perplexity
│   │   └── trainer.py            # BF16 AMP + torch.compile training loop + zero-stall archive retirement
│   ├── inference/
│   │   └── generator.py          # KV-cached greedy, top-p sampling, and vectorized beam search
│   └── cli.py                    # Rich + Typer CLI (inspect, prepare, train, translate, chat, evaluate, report, coverage)
└── tests/                        # Unit & integration tests (architecture, Muon parity, data, CLI)
```

### Running the Test Suite
```bash
uv run pytest -v
```
