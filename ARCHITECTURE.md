# ARCHITECTURE.md — Architectural Deliberations, Spectral Diagnostics & Scaling Roadmap

*Architectural companion to [docs/OPTIMIZER_LAWS_AND_DYNAMICS.md](docs/OPTIMIZER_LAWS_AND_DYNAMICS.md) for `polyglot` (`da <-> en` Neural Machine Translation under Hybrid Muon + AdamW).*

---

## 1. Baseline `60.31M` Anatomy & Empirical Diagnostics from Trained Weights

Before asking how to change `polyglot`'s architecture, we audited the learned weight tensors of our `200,000`-step (`5.20`-epoch, `6.55B`-token) checkpoint **`flagship_hybrid_200k/best.pt`** (`val_nll = 1.3722`, held-out `TEST` BLEU `37.34 / 38.16`, 32-Probe 5-Axis Mastery `86.0%`) and `120,000`-step **`flagship_tempered_120k/best.pt`** (`val_nll = 1.4061`) across every sublayer in [src/polyglot/model/](src/polyglot/model/).

### 1.1 Current Parameter & Optimizer Allocation (`6E-6D`, `d_model = 512`, `d_ff = 1,792`)

| Component | Shape (`Count`) | Parameters | Share | Optimizer | Execution Multiplicity per Pair (`L_src`, `L_tgt`, `Beams = B`) |
| :--- | :--- | ---: | ---: | :--- | :--- |
| Shared Byte-BPE Embedding & Tied `lm_head` | `16,384 × 512` (`1`) | `8,388,608` | `13.91%` | **AdamW** | Lookup on `L_src + L_tgt`; dense readout on `B · L_tgt` |
| Encoder Self-Attention (`Q, K, V, O`) | `512 × 512` (`6 × 4`) | `6,291,456` | `10.43%` | **Muon** | **Once in parallel** over `L_src` (`1×` prefill) |
| Encoder SwiGLU FFN (`w_gate, w_up, w_down`) | `1792 × 512` (`6 × 3`) | `16,515,072` | `27.38%` | **Muon** | **Once in parallel** over `L_src` (`1×` prefill) |
| Decoder Causal Self-Attention (`Q, K, V, O`) | `512 × 512` (`6 × 4`) | `6,291,456` | `10.43%` | **Muon** | **Autoregressive**: `L_tgt` sequential steps across `B` beams |
| Decoder Cross-Attention (`Q, K, V, O`) | `512 × 512` (`6 × 4`) | `6,291,456` | `10.43%` | **Muon** | `K, V` cached **once** on `L_src`; `Q, O` run `L_tgt` steps × `B` |
| Decoder SwiGLU FFN (`w_gate, w_up, w_down`) | `1792 × 512` (`6 × 3`) | `16,515,072` | `27.38%` | **Muon** | **Autoregressive**: `L_tgt` sequential steps across `B` beams |
| Pre-Norm & Final `RMSNorm` Gains | `512` (`32`) | `16,384` | `0.03%` | **AdamW** (`wd=0`) | Per sublayer |
| **Total** | **`141` tensors** | **`60,309,504`** | **`100.00%`** | **`86.06%` Muon / `13.94%` AdamW** | — |

### 1.2 Three Structural Discoveries Inside the Trained Weight Spectra

Computing exact singular-value spectra, Shannon Effective Rank ($r_{\text{eff}} = \exp(-\sum_i p_i \ln p_i)$ with $p_i = \sigma_i^2 / \sum_j \sigma_j^2$, out of `512`), `95%`-energy rank ($r_{95}$), attention logit scale, and SwiGLU gate pre-activation standard deviation $\sigma_z$ across layers `0..5` exposed three critical facts:

| Layer | Enc `attn_γ` | Enc `QK` Temp | Enc `Q` $r_{\text{eff}}$ ($r_{95}$) | Enc `FFN` $\sigma_z$ | Enc `Gate` $r_{\text{eff}}$ ($r_{95}$) | Dec Self `QK` Temp | Dec Cross `QK` Temp | Dec `Cross Q` $r_{\text{eff}}$ | Dec `FFN` $\sigma_z$ | Dec `Gate` $r_{\text{eff}}$ ($r_{95}$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L0`** | **`0.914`** | **`2.52`** | `284` (`298`) | **`0.501`** | `419` (`423`) | **`2.59`** | `0.71` | `288` | **`0.519`** | `398` (`416`) |
| **`L1`** | `0.474` | `0.51` | `275` (`296`) | `0.719` | `404` (`420`) | `0.46` | `0.86` | `282` | `0.743` | `395` (`416`) |
| **`L2`** | `0.543` | `0.65` | `277` (`297`) | `1.000` | `412` (`421`) | `0.61` | `1.04` | `269` | `0.932` | `406` (`418`) |
| **`L3`** | `0.579` | `0.65` | `271` (`292`) | `1.135` | `417` (`423`) | `0.69` | `0.98` | `264` | `1.052` | `408` (`419`) |
| **`L4`** | `0.609` | `0.69` | `265` (`289`) | `1.288` | `414` (`422`) | `0.94` | `0.96` | `246` | `1.150` | `391` (`417`) |
| **`L5`** | `0.590` | `0.61` | `266` (`289`) | **`1.216`** | `414` (`422`) | `1.03` | `1.05` | `220` | **`1.205`** | `365` (`414`) |

1. **Muon Saturates `>81%` of the `512`-D Singular Bottleneck in Every FFN Block (`r_95 = 414–423 / 512`)**:
   - Unlike AdamW-trained MLPs (which routinely collapse to `25–40%` effective rank), Polar Express + NorMuon packs variance across **`395–437` effective dimensions out of `512`** in `w_gate`, `w_up`, and `w_down` across all 12 layers. The `512`-dim residual width is **genuinely full**, not bloated.
   - By contrast, Attention `Q, K` projections settle at **`r_eff ≈ 220–288 / 512` (`r_95 ≈ 263–298`)**—confirming that attention routing needs roughly half the subspace rank of FFN memory banks and motivating **Grouped-Query Attention (`GQA`)**.
2. **Tied-Embedding Anisotropy Cone & Why Layer 0 (`E0`, `D0`) Runs `4–5×` Hotter**:
   - SVD of `shared_embedding.weight` (`16,384 × 512`) reveals that **`91.9%` of raw Frobenius energy** (`σ_1 = 215.5` out of `||E||_F = 224.8`; `avg cos(e_v, ē) = 0.957` on `hybrid_200k`, `0.912` on `tempered_120k`) sits in **one global mean vector $\bar{e}$** driven by rare-token negative softmax gradients ($e_v = \bar{e} + \delta e_v$).
   - At the output `lm_head`, $h \cdot \bar{e}$ shifts all logits equally and cancels out of `softmax`, leaving the centered semantic spread $\|\delta E\|_F$ (`67.1` on `hybrid_200k`, `107.3` on `tempered_120k`, `r_95 ≈ 410 / 512`) where **true discriminative inverse-temperature $\beta_{\text{semantic}} = \overline{\|\delta e_v\|}_2 \cdot \bar{\gamma}_{\text{dec}} \approx 1.60\text{–}1.68$ is invariant** across runs (explaining why `dec_norm_γ` rose to `3.205` when $\|\delta E\|_F$ shrank to `67.1`).
   - **At the input**, however, `RMSNorm` does *not* subtract the mean! Every token entering `E0` and `D0` is `91–96%` collinear with $\bar{e}$, forcing `E0` and `D0` to crank `QK` temperature `4–5×` higher (`2.52` and `2.59` vs. `0.51–1.05` in `L1..L5`) just to separate token differences $\delta e_v$ out of the common cone.
3. **Self-Organized Depth Gradient in `SwiGLU` Gate Scale ($\sigma_z: 0.50 \to 1.29$)**:
   - Across both Encoder and Decoder, AdamW's `ffn_norm` gain ($\gamma_{\text{ffn}}: 0.36 \to 0.86$) and Muon's `||W_gate||_F` jointly park gate pre-activation std $\sigma_z = \gamma_{\text{ffn}} \|W_{\text{gate}}\|_F / \sqrt{1792}$ inside **`[0.50, 1.29]`**—transitioning smoothly from dense soft-bilinear feature synthesis at `L0` ($\sigma_z \approx 0.50$) to sharp non-monotonic dictionary selection at `L4–L5` ($\sigma_z \approx 1.25$).

---

## 2. Model Scale: Are We Right-Sized, Can We Shrink, or Should We Scale Up?

### 2.1 Data-to-Parameter Regime on `augmented_da_en`
From `data/augmented_da_en/v16384_len256/manifest.json`:
- **Unique parallel pairs**: `11,108,785` (`262.3M` Danish + `254.9M` English = `517.2M` unique subword tokens; **`1.034B` bidirectional source+target tokens per epoch**, `38,226` steps/epoch at `32,768` tok/step).
- **Cumulative tokens at `200,000` steps (`5.20` epochs)**: **`~6.55B` tokens**, corresponding to **`108.6` tokens per parameter** (`126.2` tokens per non-embedding Muon parameter)—**`>5×` beyond the `~20 tok/param` single-epoch Chinchilla ratio**.
- **Empirical scaling verdict**: Even at `s = 200,000`, validation NLL showed zero plateauing (`-0.0150` NLL / `10k` steps straight through `1.3722`), while rare attested idioms (`36` pairs / `3 ppm` `"slå to fluer med ét smæk"`) and multi-entity world-knowledge coreference (`"doctor ... Thomas ... listen to his heart"`) remain capacity-limited. **`60.3M` is slightly under-parameterized—not over-parameterized—for `11.1M` multi-domain pairs on an RTX 5090.**

### 2.2 What Happens If We Reduce Parameter Count (`15M–30M`)?
- **Where shrinking hurts**:
  1. **Vocabulary tax inflation**: With a `16,384`-token bilingual BPE vocabulary, embeddings consume `13.9%` at `60M` (`d = 512`), `25.2%` at `25M` (`d = 384`), and `30.6%` at `15M` (`d = 320, V = 12,288`), starving Muon's operator share from `86.1% → 74.8%`.
  2. **Direct spectral truncation**: Because `w_gate/w_up/w_down` actively use `r_95 ≈ 420` orthogonal modes at `d = 512`, narrowing `d_model` to `320–384` directly amputates learned bilingual lexical and idiomatic directions (expect `+0.10` to `+0.22` worse Val NLL and `-1.5` to `-3.0` BLEU).
- **If a compact/CPU-edge model *is* desired**: Never shrink symmetrically (`4E-4D` MHA). Instead use **`compact_25m` (`6E-3D`, `d_model = 384`, `d_ff = 1,344`, `GQA` `n_heads = 6 / n_kv_heads = 2`)** (`24.9M` params), which preserves a 6-layer Encoder while cutting Beam-4 per-step weight traffic by `2.6×` (`26.0 MB` vs. `68.7 MB`) and KV-cache by `8×` (`384 KB` vs. `3,072 KB`).

### 2.3 Scaling Up: Vertical (`n_layers`) vs. Horizontal (`d_model`, `d_ff`) vs. Encoder-Decoder Asymmetry

In Encoder-Decoder NMT, **Encoder layers and Decoder layers have completely asymmetric runtime economics** (Kasai et al., 2021 — *Deep Encoder, Shallow Decoder*):
- Every **Encoder layer** (`3.80M` params at `d = 512`) runs **once in parallel** (`prefill`) across `L_src` tokens.
- Every **Decoder layer** (`4.85M` params at `d = 512`) runs **`L_tgt` sequential autoregressive steps across `B = 4` beams**, streaming its entire weight matrix from VRAM on every generated token (`>88%` of Beam-4 wall-clock inference latency!).

| Architecture Variant | Shape (`Enc / Dec`, `d_model`, `GQA`) | Total Params (`Muon %`) | Train Fwd `GFLOPs/pair` (`L=32`) | Beam-4 Step Weight Traffic (`BF16`) | Beam-4 KV Cache (`L=32`) | Primary Gain & Tradeoff |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `compact_25m` | `6E-3D`, `d=384, ff=1344`, `GQA 6/2` | `24.94M` (`74.8%`) | `1.62` | `26.0 MB` | `384 KB` | Fast CPU/edge student; loses tail idiom capacity |
| **`polyglot_60m` (Current)** | **`6E-6D`, `d=512, ff=1792`, `MHA 8/8`** | **`60.31M` (`86.1%`)** | **`3.90`** | **`68.7 MB`** | **`3,072 KB`** | **Proven `38.16` BLEU baseline (`348k tok/s` on 5090)** |
| **`asym_57m` (Iso-Param)** | **`10E-3D`, `d=512, ff=1792`, `GQA 8/4`** | **`56.75M` (`85.2%`)** | **`3.67`** | **`41.2 MB` (`-40%`)** | **`768 KB` (`4×` smaller)** | **`1.67×` deeper source reasoning + `~1.7×` faster Beam-4 at `-6%` FLOPs** |
| `looped_60m` (Iso-Param) | `1+(4×2)+1 E` (`10E_eff`), `6D`, `d=512` | `60.31M` (`86.1%`) | `4.88` (`+25%`) | `68.7 MB` (`+0%`) | `3,072 KB` | `10`-hop encoder disambiguation at zero memory or decode cost |
| `dec_only_62m` (Causal/Prefix) | `0E-14D` (Decoder-Only), `d=512, ff=1792` | `61.60M` (`86.4%`) | **`7.47` (`1.92×`!)** | **`123.2 MB` (`1.79×`)** | **`7,168 KB` (`2.33×`)** | **Pays `112M` Enc-Dec training FLOPs & `1.8×` decode cost for `61.6M` capacity** |
| `vertical_112m` | `12E-12D`, `d=512, ff=1792`, `MHA 8/8` | `112.20M` (`92.5%`) | `7.26` | `120.6 MB` | `6,144 KB` | Deep syntax/coreference, but `d=512` FFN bottleneck stays saturated & `2×` slower decode |
| `horiz_112m` | `6E-6D`, `d=768, ff=2560`, `GQA 12/4` | `111.67M` (`88.7%`) | `7.20` | `129.0 MB` | `1,536 KB` | Unlocks `768`-D lexical/FFN rank & embeddings, but keeps 6-layer encoder depth |
| **`flagship_123m` (Pareto Next)** | **`10E-4D`, `d=768, ff=2560`, `GQA 12/4`** | **`123.47M` (`89.8%`)** | **`7.96`** | **`94.4 MB`** | **`1,024 KB` (`3×` smaller)** | **Unlocks *both* `768`-D FFN/embed spectrum & `10`-layer source depth; `~53 tok/param` @ `200k`** |

**Key Scaling Takeaway (Vertical + Horizontal + Asymmetric Synergy)**:
- **Pure vertical scaling (`12E-12D` at `d = 512`)** keeps Polar Express `512 × 512` orthogonalization trivial, *but* leaves the `512`-D residual/embedding bottleneck saturated (`r_95 = 423 / 512`) and doubles sequential Beam-4 latency.
- **Pure horizontal scaling (`6E-6D` at `d = 768`)** relieves the `512 → 768` FFN & embedding rank ceiling (`768 = 3 × 256` stays Tensor-Core-aligned on Blackwell; Polar Express ortho FLOPs scale by $(768/512)^3 = 3.38\times$, still `<9%` of step time), *but* does not add multi-hop compositional depth.
- **Combined Asymmetric Scaling (`10E-4D` at `d = 768, d_ff = 2560, GQA 12/4`, `123.5M` params)** hits the Pareto frontier: it widens FFN & embedding capacity by `50%`, deepens parallel bidirectional source comprehension to `10` layers, cuts Beam-4 KV-cache `3×` via `GQA`, and costs almost the exact same training FLOPs (`7.96` vs. `7.47` GFLOPs/pair) as a **`61.6M`** Decoder-Only model!

---

## 3. Activation Functions & Micro-Normalization Under Muon (`SwiGLU` vs. Alternatives)

### 3.1 Is `SwiGLU` the Right Activation Function for Muon?
**Yes—with two crucial Muon-specific caveats that explain why our implementation worked so well:**
1. **Unfused 3-Matrix Parameterization (`w_gate`, `w_up`, `w_down`) Is Essential for Muon**:
   In [src/polyglot/model/ffn.py](src/polyglot/model/ffn.py#L21-L44), keeping `w_gate` and `w_up` as **separate** `1792 × 512` tensors lets Polar Express orthogonalize the *gating selector subspace* (`w_gate`) independently of the *linear value subspace* (`w_up`). Fusing them into a `3584 × 512` matrix couples their Gram matrix $X^\top X$, degrading singular-value equalization.
2. **Comparison Against `ReLU²`, `GeGLU`, and Standard `GELU`**:
   - **Standard `GELU` / `ReLU` (`2` matrices, `d_ff = 2,688` at iso-param)**: Loses multiplicative bilinear interaction `(gate ⊙ up)`, consistently trailing `SwiGLU`/`GeGLU` by `~0.03–0.05` NLL at equal FLOPs (Shazeer, 2020).
   - **`GeGLU` (`GELU(x W_gate) ⊙ (x W_up)`)**: Virtually tied with `SwiGLU` in NLL (`±0.002`), slightly costlier `erf`/`tanh` kernel vs. `SiLU`'s fused `z · σ(z)`.
   - **`ReLU²` (`relu(x W_in)² W_out`, So et al., 2021 *Primer* / `modded-nanogpt`)**: Uses 2 matrices instead of 3 and creates `~80%` activation sparsity, **but interacts dangerously with Muon's container-radius dynamics**: because $\operatorname{ReLU}(c\,z)^2 = c^2 \operatorname{ReLU}(z)^2$ is **homogeneous of degree 2**, a `1.8×` change in Muon weight norm (`FFNin = 81.3` under `coupled_lr(0.35)` vs. `45.3` under constant WD) causes a **`3.22×` (`1.8²`) quadratic output amplitude swing**, requiring aggressive `RMSNorm` compensation or post-FFN norming. By contrast, `SwiGLU` operates smoothly at $\sigma_z \in [0.50, 1.29]$ across a `3.5×` range of Muon Frobenius norms (`39.4` to `136.4`) without instability.

### 3.2 Two High-Leverage Micro-Upgrades Exposed by Our Diagnostics
1. **`QK-RMSNorm` (Per-Head Query/Key Normalization Before `SDPA`)**:
   As established in [reviews/01_Law_6/REVIEW_NOTES.md](reviews/01_Law_6/REVIEW_NOTES.md#L38-L45), Pre-Norm `RMSNorm` precedes `q_proj`/`k_proj`, so attention logits currently scale with $\|W_Q\|_F \|W_K\|_F \gamma_{\text{attn}}^2$—coupling attention entropy to Muon's weight-decay hoop radius! Applying lightweight `RMSNorm(head_dim=64)` to `q` and `k` inside `MultiHeadAttention` (`+1,536` params total, `<0.003%`!) decouples attention sharpness completely from Muon weight decay while preventing high-LR attention logit spikes.
2. **Post-Embedding Mean-Centering (or Untied `lm_head`)**:
   Applying zero-parameter feature mean-centering $x \leftarrow x - \operatorname{mean}(x, \text{dim}=-1)$ (or switching input `embed_norm` to `LayerNorm`) immediately after `shared_embedding` strips the `avg cos = 0.957` softmax readout cone $\bar{e}$ before `E0` and `D0`, freeing Layer 0 from wasting dynamic range on common-mode rejection.

---

## 4. Could Looping (Weight-Tied Recursive Blocks) Do Something Good?

Weight-tied looping (`Universal Transformer`, Dehghani et al., 2019; `Relaxed Recursive Transformers`, Bae et al., 2024; `Looped Transformers`, Saunshi et al., 2025) must be split into two opposite regimes—one harmful for MT, one genuinely promising:

### 4.1 Regime A — Parameter-Cutting Looping (`2` Unique Layers × `3` Loops → `28M` Params): **Avoid**
- In NMT, FFN matrices (`54.8%` of `polyglot`) serve as the **bilingual lexical, collocation, and idiom associative memory**. Our SVD overlap audit across `flagship_hybrid_200k` confirmed that `77%–88%` of adjacent layers' top-32 FFN singular subspaces are **distinct** (`||V_l^T V_{l+1}||_F^2 / 32 = 0.12–0.23`). Collapsing `6` unique FFN banks into `2` looped banks cuts bilingual memory capacity by `3×` while keeping FLOPs and latency unchanged.

### 4.2 Regime B — Compute-Amplifying Encoder Looping at Fixed `60M` Memory ("Prelude + Looped Core + Coda"): **High-Potential Reasoning Upgrade**
Consider keeping **all `6` unique Encoder layers (`60.31M` params)**, treating `E0` as the subword-assembly **Prelude**, looping the middle core `[E1, E2, E3, E4]` **`K = 2` times** (`8` core hops) with **untied per-loop `RMSNorm` gain vectors $\gamma_l^{(k)}$** (and optional step embedding $e_k$, adding `< 8,192` parameters!), and finishing with `E5` as the cross-attention export **Coda** (`1 + 4×2 + 1 = 10` effective Encoder layers):

1. **Zero Autoregressive Decoding Tax**: Because only the **Encoder** loops, `encoder_out` is still computed **once** in parallel before beam search starts. Beam-4 per-token memory bandwidth (`68.7 MB/step`) and KV-cache (`3,072 KB`) remain **100% identical** to baseline `60.31M` (`+25%` training FLOPs only).
2. **Targets Our Exact Remaining Failure Modes on the 32-Probe Suite**: Our remaining misses at `86.0%` Mastery are **multi-hop contextual disambiguation** problems—world-knowledge anti-reflexive binding (`"doctor ... Thomas ... listen to his heart"` → `"hans hjerte"` rather than syntactic subject `"sit hjerte"`) and 3-way clause-wide polysemy (`"ticket was fine ... gave her a fine ... phone had no charge"`). A second pass through `[E1..E4]` lets early lexical hypotheses revise themselves against already-parsed right-hand clause semantics!
3. **Unique Mathematical Synergy With Polar Express Muon**: Standard AdamW-trained looped networks often suffer from singular-value amplification across iterations ($\|W\|_2^K$ exploding or collapsing). Because Polar Express + weight decay bounds every Muon operator's spectral norm tightly (`σ_max ≈ 4.77`, `Stable Rank ≈ 80`) and untied $\gamma_l^{(k)}$ lets Pass 1 vs. Pass 2 select independent SwiGLU gate scales $\sigma_z^{(1)} \neq \sigma_z^{(2)}$, recursive residual iteration is naturally well-conditioned.

---

## 5. What Would Using a Decoder-Only Architecture Do?

Replacing `Seq2SeqTransformer` (`6E-6D`, `60.31M`) with a parameter-matched **`14`-layer Decoder-Only Transformer** (`61.60M` params, `d_model = 512, d_ff = 1,792`) formatted as `[<2da> src_tokens <sep> tgt_tokens <eos>]` (computing cross-entropy loss only on `tgt_tokens`) produces **five concrete structural and hardware consequences**:

1. **`1.92×` Training Compute Tax (`7.47` vs. `3.90` Fwd GFLOPs/pair)**:
   - In `6E-6D` Encoder-Decoder, `L_src` passes through `6` Encoder layers and `L_tgt` passes through `6` Decoder layers. In a `14`-layer Decoder-Only model, **every single token (`L_src + L_tgt`) must pass through all `14` layers**!
   - **Opportunity-cost verdict**: For the **exact same RTX 5090 training wall-clock time** as a `61.6M` Decoder-Only model (`7.47` GFLOPs/pair), we can train a **`123.5M`-parameter (`2.0×` larger!) `10E-4D` `d=768` Encoder-Decoder (`7.96` GFLOPs/pair)**!
2. **`1.8×` Slower Beam-4 Decoding & `2.33×` Larger KV Cache**:
   - On every autoregressive target step, a `14`-layer Decoder-Only model streams **`123.2 MB`** of BF16 weights from VRAM (`14` full layers + `lm_head`) vs. **`68.7 MB`** on `6E-6D` (or **`41.2 MB`** on `10E-3D`!), and caches `K, V` over `L_src + L_tgt` across all `14` layers (`7,168 KB` vs. `3,072 KB`, or `768 KB` with `10E-3D GQA`).
3. **Unidirectional Source Blindness in Strict Causal LM (vs. Prefix-LM Kernel Friction)**:
   - Under a strict causal mask (`is_causal=True`), source token $x_i$ **cannot attend to rightward source tokens $x_{j > i}$**. On probes like `"manden kun havde været gift i få uger, før han blev myrdet med gift"`, `"ticket was fine ... gave her a fine"`, or Danish V2/BIFF clauses, early source `K, V` states are frozen *before* the disambiguating rightward context arrives, forcing target tokens to reconstruct source syntax retroactively during generation (Fu et al., 2023; Raffel et al., 2020).
   - Switching to a **Prefix-LM** mask (bidirectional on `src`, causal on `tgt`) restores bidirectional source encoding, *but* forfeits PyTorch SDPA's fastest unmasked `is_causal=True` FlashAttention path ([src/polyglot/model/attention.py](src/polyglot/model/attention.py#L9-L15)) while still paying the `1.92×` FLOP and `1.8×` decode tax.
4. **Already-Shared Bilingual Weights vs. Specialized Comprehension/Generation Subspaces**:
   - One argument for Decoder-Only in general NLP is weight sharing across tasks. However, because `polyglot` trains `da → en` and `en → da` jointly in every batch, **both our Encoder and Decoder are already 100% bilingual**. Keeping them separate specializes **parallel bidirectional disambiguation (`Encoder`)** from **causal autoregressive fluency (`Decoder`)**, and shields `encoder_out` from the tied `lm_head` readout cone (`σ_1 = 215.5`).
5. **When Decoder-Only *Would* Win**:
   - If `polyglot` expands in the future to **multi-turn document/chat translation** (sliding multi-sentence context windows where cached dialogue history is reused across turns), **in-context few-shot terminology/glossary prompting**, or **continued pretraining from a pretrained monolingual Danish/English causal LM**. For dedicated sentence/paragraph NMT trained from scratch, **asymmetric Encoder-Decoder (`10E-3D` / `10E-4D`) strictly dominates Decoder-Only on every Pareto axis (FLOPs, BLEU/NLL per GPU-hour, VRAM, and Beam-4 latency)**.

---

## 6. Prioritized Architectural Roadmap (Testable Incrementally on `hal9001`)

| Priority | Architectural Experiment | Config / Code Delta | Parameter & Compute Cost | Expected Hypothesis & Payoff |
| :---: | :--- | :--- | :---: | :--- |
| **A1** | **`QK-RMSNorm` + Post-Embedding Mean-Centering** (`60.3M`) | Optional `qk_norm: bool` in `MultiHeadAttention` + zero-mean centering after `shared_embedding` | `+1.5K` params (`+0.00%`), `~0%` FLOPs | Eliminates `E0/D0` `avg cos = 0.957` input anisotropy cone & decouples attention temperature from Muon hoop radius (`60k` 4090 test) |
| **A2** | **Iso-Parameter Asymmetric `10E-3D` + `GQA(8/4)`** (`56.8M`) | `n_encoder_layers=10, n_decoder_layers=3, n_kv_heads=4` *(zero code changes—already supported!)* | `-5.9%` params, `-6%` train FLOPs, **`-40%` Beam-4 bandwidth, `4×` smaller KV** | Tests whether `10`-layer source depth matches or beats `6E-6D` NLL/Mastery while nearly doubling Beam-4 speed (`60k/120k` 4090 test) |
| **A3** | **Looped Encoder Core `1 + (4×2) + 1` (`10E_eff - 6D`)** (`60.3M`) | Optional `encoder_loops: int = 2` over inner layers with per-loop `RMSNorm` gains $\gamma^{(k)}$ | `+4K` params (`+0.01%`), `+25%` train FLOPs, **`+0%` Beam-4 decode cost** | Tests whether iterative recursive source refinement cracks world-knowledge coreference (`sin/hans`) and triple polysemy at `60M` |
| **A4** | **Next-Scale Asymmetric Flagship `10E-4D`, `d=768, GQA(12/4)`** (`123.5M`) | `d_model=768, n_heads=12, n_kv_heads=4, d_ff=2560, Le=10, Ld=4` *(zero code changes—already supported!)* | `2.05×` params (`89.8%` Muon), `2.04×` train FLOPs (`~53 tok/param` @ `200k`), `+37%` Beam-4 bandwidth | Unlocks saturated `512 → 768` FFN/embedding singular spectrum + `10`-layer source depth on RTX 5090 once `60M` schedule laws are locked |

---

## 7. Multi-Scale Capacity Saturation & Effort-Divergence Ladder (`PR-13`, `PR-11`, `PR-14`)

### 7.1 Dual-Asymptote Law & Hyperbolic Effort Divergence
Even under an asymptotically optimal horizon-free optimizer (`Law 12` Closed-Loop `0-VAL` Carnot + Homeostatic Sphere-Cap + Moving-Belay), validation cross-entropy at parameter scale $N_{\text{circ}} = N_{\text{total}} - V d_{\text{model}}$ and step $t$ obeys the joint Chinchilla–optimization decomposition:
$$\mathcal{L}(N_{\text{circ}},\, t) \;=\; \underbrace{\mathcal{L}_\infty}_{\substack{\text{irreducible }da\leftrightarrow en\\\text{human phrasing entropy}}} \;+\; \underbrace{A\,N_{\text{circ}}^{-\alpha}}_{\substack{\text{finite-container capacity}\\\text{penalty }\Delta\mathcal{L}_{\text{cap}}(N)}} \;+\; \underbrace{B(N_{\text{circ}})\,t^{-\beta}}_{\substack{\text{remaining optimization}\\\text{travel}}} \;\equiv\; \mathcal{L}_{\text{sat}}(N_{\text{circ}}) + B(N_{\text{circ}})\,t^{-\beta}$$

Inverting for the step budget $t(\mathcal{L};\, N_{\text{circ}})$ required to reach target NLL $\mathcal{L} > \mathcal{L}_{\text{sat}}(N_{\text{circ}})$ yields the **Marginal Effort Divergence Law**:
$$t(\mathcal{L};\, N_{\text{circ}}) \;=\; \left(\frac{B(N_{\text{circ}})}{\mathcal{L} - \mathcal{L}_{\text{sat}}(N_{\text{circ}})}\right)^{1/\beta}, \qquad \frac{dt}{d(-\mathcal{L})} \;\propto\; \big(\mathcal{L} - \mathcal{L}_{\text{sat}}(N_{\text{circ}})\big)^{-(1 + 1/\beta)} \;\xrightarrow{\mathcal{L} \to \mathcal{L}_{\text{sat}}^+}\; \infty.$$

### 7.2 Aspect-Ratio-Locked 3-Scale Carnot Bracket (`5.55×` Circuit Span, Identical BPE Cache `v16384_len256`)
To break the single-scale collinearity between $\mathcal{L}_\infty$, $\Delta\mathcal{L}_{\text{cap}}(60.3\text{M}) = A(51.9\text{M})^{-\alpha}$, and $B\,t^{-\beta}$, we hold `vocab_size = 16384`, `max_seq_len = 256`, `head_dim = 64`, SwiGLU expansion `d_ff / d_model = 3.50`, and the entire `0-VAL` Carnot + Moving-Belay (`pull = 0.06`, `ls = 0.0`) optimizer invariant while scaling `homeostatic_muon_norm = 1.125 × ||W_0(N)||_F` and keeping width-invariant `homeostatic_adamw_norm = 300.0` (`||E_0||_F = \sqrt{V} = 128.0`):

| Scale Arm | Config (`Layers`, `d_model`, `n_heads`, `d_ff`) | Total / Non-Embed Circuit Params | Init `||W_0||_F` → `Homeo W` | Observed `VAL` NLL (`60k` / `80k` / `250k`) & Held-Out `TEST` |
| :--- | :--- | :---: | :---: | :--- |
| **`PR-13` (`0.375×` Small)** | `configs/scale_26m_carnot_v3.yaml` (`4E+4D`, `384`, `6`, `1344`) | **`25.76M`** / `19.47M` | `189.05` → **`212.7`** (`||W||=214.98`) | **`60k = 1.5465`** · **`80k = 1.5272`** (`TEST = 1.5065`, `B4 = 35.06 / 35.25`, `5.4%` Tiebreak Reas.) |
| **`PR-11` (`1.000×` Anchor)** | `configs/flagship_evergreen_gold_v3.yaml` (`6E+6D`, `512`, `8`, `1792`) | **`60.31M`** / `51.90M` | `266.73` → **`300.0`** (`||W||=302.91`) | **`60k = 1.3886`** · **`80k = 1.3686`** · **`250k = 1.3154`** (`TEST = 1.3029`, `B4 = 37.73 / 37.94`, `21.6% → 39.2%` Reas.) |
| **`PR-14` (`2.084×` Large)** | `configs/scale_119m_carnot_v3.yaml` (`8E+8D`, `640`, `10`, `2240`) | **`118.65M`** / `108.16M` | `344.12` → **`387.1`** (`||W||=390.63`) | **`60k = 1.3038`** · **`80k = 1.2833`** (`TEST = 1.2707`, **`B4 = 38.26 / 38.17` all-time record**, **`47.3%` Reas. @ 80k!**) |

### 7.3 Empirical Solution of the 3-Scale Chinchilla–Carnot Surface (`368` Checkpoints, `RMSE = 3.90` Millinats, $R^2 = 0.99885$)

1. **Exact Scale-Time Separability**: Across `s = 40,000 → 80,000`, the pairwise NLL offsets remain time-invariant to `< 0.001` nats ($\mathcal{L}_{25.8\text{M}} - \mathcal{L}_{60.3\text{M}} = +0.1586 \pm 0.0010$, $\mathcal{L}_{118.7\text{M}} - \mathcal{L}_{60.3\text{M}} = -0.0856 \pm 0.0008$), proving empirically that under Dimensionless Homeostatic Sphere-Cap (`||W||_F / W_cap = 1.0098 ± 0.0008` across all 3 widths!) and `0-VAL` Carnot, optimization travel $B_0 t^{-\beta}$ is **strictly scale-invariant**:
   $$\mathcal{L}(N_{\text{circ}},\, t) \;=\; \underbrace{0.8633 \pm 0.0160}_{\mathcal{L}_\infty\;(da\leftrightarrow en\text{ floor})} \;+\; \underbrace{0.4268 \pm 0.0156}_{\Delta\mathcal{L}_{\text{cap}}(60.3\text{M})} \left(\frac{N_{\text{circ}}}{51.90\text{M}}\right)^{-\mathbf{0.3254 \pm 0.0110}} \;+\; \underbrace{0.0634 \pm 0.0010}_{\Delta\mathcal{L}_{\text{opt}}(100\text{k})} \left(\frac{t}{100\text{k}}\right)^{-\mathbf{0.9340 \pm 0.0079}}$$
   - **Chinchilla Capacity Exponent $\alpha = 0.3254 \pm 0.0110$**: Matches Hoffmann et al. (2022)'s canonical `0.34` parameter scaling exponent within `1.3` SE on bilingual `da ↔ en` Seq2Seq translation.
   - **Near-$1/t$ Carnot Optimization Exponent $\beta = 0.9340 \pm 0.0079$**: Approaches the information-theoretic $O(t^{-1})$ Polyak–Ruppert minimax convergence rate.
   - **Three-Width Law-8 `decoder_norm` $\sqrt{d_{\text{model}}}$ Servo Proof (`s = 80,000`)**: Un-decayed `decoder_norm` gain scaled as $\bar{\gamma}_{\text{dec}} = 1.5578 \to 1.4208 \to 1.2807$ across $d_{\text{model}} = 384 \to 512 \to 640$ (`0.78%` match to $\sqrt{512/640} \times 1.4208 = 1.2708$!), holding $\bar{\gamma}_{\text{dec}}\sqrt{d_{\text{model}}} \in [30.5, 32.4]$ and $T^* \in [1.059, 1.072]$ invariant across a `5.55×` circuit span without hyperparameter tuning.

2. **Hard Infinite-Compute Capacity Ceilings $\mathcal{L}_{\text{sat}}(N)$ & Hyperbolic Step-Effort Divergence**:
   - **`25.76M` (`19.47M` circuit)**: $\mathcal{L}_{\text{sat}} = \mathbf{1.4504}$ nats (`80k = 1.5272`).
   - **`60.31M` (`51.90M` circuit, `Homeo W ≤ 300`)**: $\mathcal{L}_{\text{sat}} = \mathbf{1.2901 \pm 0.0020}$ nats (`VAL` `T=1.0`; `~1.277` `TEST` `T=1.0`). At `250,000` steps (`1.3154`), `PR-11` has already harvested **`94.1%`** of all optimization travel from `15k → ∞`, leaving only `0.0253` nats before hitting `60.31M`'s hard container wall!
   - **`118.65M` (`108.16M` circuit, `Homeo W ≤ 387.1`)**: $\mathcal{L}_{\text{sat}} = \mathbf{1.1994}$ nats (`80k = 1.2833`, `TEST = 1.2707`, `TEST(T*) = 1.2651`).

| Target `VAL` NLL (`T=1.0`) | `60.31M` Required Steps (`PR-11` Trajectory) | `118.65M` Required Steps (`PR-14` Trajectory) | Compute Ratio (`118.7M` = `2.0×` FLOPs/step) |
| :---: | :---: | :---: | :---: |
| `1.400` | `55.5k` | `29.2k` | `1.05×` FLOP parity |
| `1.350` | `106.3k` | `39.6k` | **`1.34×` less FLOPs on `118.7M`** |
| `1.330` | `164.2k` | `46.2k` | **`1.78×` less FLOPs on `118.7M`** |
| `1.315` | `272.0k` (`249k` actual `1.3154`) | `52.6k` | **`2.59×` less FLOPs on `118.7M`** |
| `1.300` | **`729.1k` (`19.1` epochs!)** | **`61.0k` (`61k` actual `1.3023`)** | **`5.98×` less FLOPs on `118.7M`!** |
| `≤ 1.290` | **IMPOSSIBLE (`< L_sat = 1.2901`)** | **`68.3k` (`80k` actual `1.2833`)** | **`∞` (unreachable at `60.3M`)** |

### 7.4 `SwiGLU → ReLU²` Direct Collapse (`PR-16` Completed) & Iso-Parameter `60.31M` Slot Expansion (`PR-18`)
With the `SwiGLU` capacity curve $\mathcal{L}_{\text{SwiGLU}}(N_{\text{circ}}, 60\text{k})$ pinned to `3.90` millinats:
- **`PR-16` (`configs/arch_relu_sq_49m_carnot_v3.yaml`, Variant 1A Direct Collapse `d_ff = 1792` → `49.30M` total / `40.91M` circuit params, `Homeo W ≤ 250.7`, `0 → 60,000`) — COMPLETED**:
  - Reached **`VAL` NLL = `1.4288`** (`TEST = 1.4090`, `NLL(T*) = 1.4225` / `1.4032`, `||W||_F / 250.7 = 1.0137`, **`TEST B4 = 36.51 / 36.57`**) at **`297,426 tok/s` on RTX 4090 (`+18%` faster than `60.31M` `SwiGLU`!)** — landing **dead-center inside pre-registered `[1.415, 1.431]` (`+0.0058` nats from the `1.4230` iso-parameter `SwiGLU` Chinchilla locus, and `+0.000` nats at `T*`: `1.4225` vs. `1.4230`!)**.
  - **Conclusion**: Under Polar Express Muon + Dimensionless Homeostatic Sphere-Cap, 2-matrix degree-2 homogeneous `ReLU²` ($\max(0, x W_{\text{in}})^2 W_{\text{out}}$) delivers **`99.6%` identical representational bits-per-parameter to 3-matrix `SwiGLU`** (`85.6%` of the `+0.0402`-nat gap vs. `60.31M` `SwiGLU`'s `1.3886` is pure Chinchilla parameter count `51.90M → 40.91M`, with at most `~0.005` nats bilinear gating advantage).
- **`PR-18` (`configs/arch_relu_sq_60m_carnot_v3.yaml`, Variant 1B Iso-Parameter & Iso-FLOP `60.31M` `ReLU²`, `d_ff = 2688`, `Homeo W ≤ 276.9`, `0 → 60,000` on RTX 4090) — COMPLETED**:
  - Reached **`VAL` NLL = `1.3974`** (`CONFIRMED` inside `[1.386, 1.399]`, `+0.0088` nats vs. `60.31M` `SwiGLU` `1.3886`; **Held-Out `TEST` NLL = `1.3792`**, `NLL(T*) = 1.3737`, `||W||_F / 276.9 = 1.0127`, `TEST B4 = 36.53 / 36.38`, `chrF2++ = 56.45 / 57.49`) at `257k tok/s` on RTX 4090, and tied `60.31M` `SwiGLU` **bit-for-bit on the 56-probe Deep Tiebreaker (`20.5%` = `11.5/56` each, with `ReLU²` leading `COMMON/ATTESTED` Reasoning `27.0%` vs. `23.0%`!)**.
  - **Final `SwiGLU` vs. `ReLU²` Verdict**: Expanding `ReLU²` `1792 → 2688` gained `-0.0314` nats (`1.4288 → 1.3974`, matching Chinchilla's `-0.0344` to `3.0` mnats!). At exact `60.31M` parity, `SwiGLU` retains a consistent `-0.0088`-nat NLL / `+0.42` BLEU bilinear routing edge, while `49.30M` `ReLU²` (`d_ff = 1792`) offers `+18%` higher wall-clock throughput (`297k tok/s`) at `36.54` mean `TEST` BLEU.

### 7.5 Priority A2 Asymmetric `10E-3D + GQA(8/4)` (`PR-20` Completed) — Discovery of **Law 14 (Encoder-Comprehension vs. Decoder-Entropy Duality)**
With `SwiGLU` confirmed as our canonical FFN, **`PR-20`** (`configs/arch_10e3d_gqa_57m_carnot_v3.yaml`, `n_encoder_layers = 10, n_decoder_layers = 3, n_kv_heads = 4` = `56.77M` total / `48.38M` circuit params, `Homeo W ≤ 283.5`, `0 → 60,000` on RTX 4090) tested Roadmap Priority A2 directly against both `60.31M` `6E-6D` (`1.3886 @ 60k`) and the symmetric `6E-6D` Chinchilla locus at $N_{\text{circ}} = 48.38\text{M}$ (**`1.3985 ± 0.0040 @ 60k`**):

| Architectural Arm (`s = 60,000`, `0-VAL` Carnot v3) | Total / Circuit Params | `VAL` / `TEST` NLL (`T=1.0`) | Held-Out `TEST` Beam-4 BLEU (`da→en / en→da`, `mean`) | 56-Probe Deep Tiebreaker (`Total` / `Reasoning` / `Subword`) | Beam-4 Decode Speed (`CPU` / `4090 en→da`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`PR-11` (`6E-6D`, `MHA 8/8`)** | `60.31M` / `51.90M` | **`1.3886` / `1.3737`** | **`36.81 / 36.95` (`36.88`)** | `20.5%` (`11.5/56`) / `23.0%` / `15.8%` | `208 tok/s` / `985 tok/s` |
| **`6E-6D` Iso-Param Chinchilla Locus** | `56.77M` / `48.38M` | `1.3985 ± 0.004` | `~36.75` (interp.) | `~18.5%` (interp.) | `~218 tok/s` |
| **`PR-20` (`10E-3D + GQA 8/4`)** | `56.77M` / `48.38M` | `1.4534` / `1.4339` (`+0.0549` vs. locus) | **`36.50 / 36.90` (`36.70`)** | **`28.6%` (`16.0/56`, `+8.1 pp`!)** / **`31.1%` (`+8.1 pp`)** / **`23.7%` (`+7.9 pp`)** | **`449 tok/s` (`2.16×`)** / **`1,857 tok/s` (`1.89×`)** |

- **Opposite-Sign Divergence (`Law 14` — Encoder-Comprehension vs. Decoder-Entropy Duality)**:
  1. **Shallow-Decoder Softmax-Tail Entropy Penalty (`+0.0549` Nats on Teacher-Forced NLL)**: Halving Decoder depth (`6D → 3D + GQA`) raised `VAL` NLL to `1.4534` (`TEST = 1.4339`, `||W||_F / 283.5 = 1.0139`, `T* = 1.0686`), falsifying NLL parity (`> 1.410`). A `3`-layer causal Decoder lacks sufficient sequential self-attention + SwiGLU composition steps to calibrate low-probability paraphrase tails across the `16,384`-token vocabulary.
  2. **Deep-Encoder Disambiguation Surge (`+8.1 pp` Tiebreaker Jump — Matching `6E-6D @ 150,000` in `60,000` Steps!)**: Despite `+0.0648` higher NLL and `-5.9%` fewer parameters than `60.31M` `6E-6D`, deepening the bidirectional Encoder (`6E → 10E`) vaulted 56-probe disambiguation from **`20.5% → 28.6%` (`+8.1 pp`, `1.40×`)** — multiplying `Register/Morphology` **`5.1×` (`7% → 36%`)**, `Homographs` **`4.1×` (`7% → 29%`)**, and `Syntax/Scope/Negation` **`2.2×` (`29% → 64%`)** while holding held-out `TEST` Beam-4 BLEU at **`36.70`** (`36.90` `en→da`) at **`2.16×` CPU / `1.89×` warm GPU `en→da` Beam-4 speed**! Beam-4 `argmax` tracks the modal translation determined by `10`-layer source disambiguation rather than the `3`-layer Decoder's unsmoothed tail entropy.

### 7.6 Priority A3 Looped Encoder Core `1 + (4×2) + 1 = 10E_eff - 6D` (`PR-21` Completed) — **Decisive Resolution of Law 14 (`-0.0175` `VAL` / `-0.0186` `TEST` Nats & `+12.5 pp` Tiebreaker $p = 0.0352^*$ at `+0.007%` Params!)**
`Law 14` pointed directly to an architecture capturing **both** `10`-layer bidirectional source disambiguation **and** `6`-layer target conditional entropy calibration without adding 2D parameters or slowing down Beam-4 decoding:

| Architectural Arm (`s = 60,000`, `0-VAL` Carnot v3) | Total / 2D Circuit Params | `VAL` / `TEST` NLL (`T=1.0`, `TEST T*`) | Held-Out `TEST` Beam-4 BLEU (`da→en / en→da`, `mean`) | 56-Probe Deep Tiebreaker (`Total` / `Reasoning` / `Sign p`) | RTX 4090 Train / Beam-4 Speed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`PR-11` (`6E-6D` Unlooped)** | `60.31M` / `51.90M` | `1.3886` / `1.3737` (`1.3679`) | `36.81 / 36.95` (`36.88`) | `22.3%` (`12.5/56`) / `21.6%` (anchor) | `~252k tok/s` / `3,480 tok/s` |
| **`PR-20` (`10E-3D + GQA 8/4`)** | `56.77M` / `48.38M` | `1.4534` / `1.4339` (`1.4262`) | `36.50 / 36.90` (`36.70`) | `28.6%` (`16.0/56`) / `31.1%` (`p = 0.1796`) | `276k tok/s` / **`5,674 tok/s`** |
| **`PR-21` (`Looped 10E_eff - 6D`)** | **`60.31M` (`+4,096`) / `51.90M`** | **`1.3711` / `1.3551` (`1.3501`)** | **`36.77 / 37.19` (`36.98` record!)** | **`34.8%` (`19.5/56`, `+12.5 pp`!) / `37.8%` (`+16.2 pp`, $p = 0.0352^* < 0.05$!)** | `215k tok/s` / **`3,504 tok/s` (`+0%` cost!)** |

- **Three Major Findings From `PR-21` (`configs/arch_looped_10e6d_60m_carnot_v3.yaml`, `0 → 60,000`)**:
  1. **Beats Unlooped `60.31M` `6E-6D` by `-0.0175` `VAL` / `-0.0186` `TEST` Nats (`3.5×` Hardware Noise Floor) & Beats `200,000`-Step Flagships in `60,000` Steps**: Keeping all `6` full Decoder layers eliminated `PR-20`'s `+0.0549`-nat shallow-decoder NLL penalty and propelled `PR-21` to **`1.3711` `VAL` / `1.3551` `TEST` (`1.3501` at $T^*$, `||W||_F / 300 = 1.0132`, `T*_mon = 1.0535` vs. `T*_TEST = 1.0550`)**—beating `flagship_tempered_200k` (`1.3754`) and `flagship_hybrid_200k` (`1.3722`) in **`30%` of the steps** with **zero extra 2D matrix parameters**!
  2. **Statistically Significant `+12.5 pp` (`p = 0.0352*`) Disambiguation Jump — Surpassing Even Untied `10E-3D` (`34.8%` vs. `28.6%`)**: Weight-tied recursive passes (`E_0 → [E_1..E_4]^{(1)} → [E_1..E_4]^{(2)} → E_5`) did not suffer spectral interference; instead, forcing `E_1..E_4` to serve as a reusable iterative operator vaulted 56-probe performance to **`34.8%`** (`95% CI = [+1.8%, +23.2%]`, `+12 / -3` graded wins `p = 0.0352*`; `COMMON/ATTESTED` Reasoning **`37.8%` vs. `21.6%`, `+16.2 pp`, `95% CI = [+1.4%, +32.4%]`**; `Homographs 5.1×` [`36% vs. 7%`], `Register 4.1×` [`29% vs. 7%`], `Syntax/Negation 3.0×` [`64% vs. 21%`]) and set a new `60k` `60.3M` `TEST` Beam-4 BLEU record (**`36.98`**, `en→da = 37.19` / `chrF2++ = 57.84`).
  3. **Emergent 2-Stage Damped Picard / ODE Gain Schedule Across Untied Loop `RMSNorm`s**: Across `E_1..E_4`, Pass-1 `RMSNorm` gains averaged **`0.8346`** while untied Pass-2 `RMSNorm` gains averaged **`1.0649` (`+27.6%` gain step-up, `cos = 0.9729`)**, implementing a coarse-to-fine two-pass iterative refinement operator at `+0.0068%` parameter cost and `+0.0%` autoregressive decode latency.

### 7.7 Zero-Dropout Spectral De-Blurring (`PR-24` Completed) & Unified `60.31M` Synthesis Flagship (`PR-25`)
- **`PR-24` (`configs/probe_nodrop_60m_carnot_v3.yaml`, Single-Variable `dropout: 0.0` on `6E-6D` `60.31M`, `0 → 60,000`)**:
  - On our `11.11M`-pair (`728M`-token, Chinchilla-abundant `~12 tok/param`) corpus under `Homeo W ≤ 300, E ≤ 300`, `dropout = 0.10` was imposing a **Bernoulli SNR singular-value floor** (`SRank = 51.68`) and **`77–79%` of the eval $T^*$ miscalibration** rather than useful regularization!
  - Setting `dropout: 0.0` drove `60k VAL NLL` to **`1.3613` (`-0.0273` nats = `5.5×` noise floor below `PR-11 @ 60k` `1.3885`, zero overfitting `val - mon = 0.1247`)**, `TEST NLL` to **`1.3479` (`T*_TEST = 1.0122` in-vivo!)**, `TEST` Beam-4 BLEU to **`37.78 / 37.04` (`mean = 37.41`, `da→en +0.97` BLEU $p = 0.0005^*$, beating `PR-11 @ 249k`'s `37.73` in `60k` steps!)**, 56-probe Tiebreaker to **`28.6%` (`33.8%` Reasoning, `+12.2 pp`)**, and **Muon Mean Stable Rank from `51.68 → 65.32` (`+26.4%`) at identical `||W||_F = 302.92`**.
- **`PR-25` (`0 → 250,000`) & `PR-34` (`250,000 → 270,000` Solidified Cast) COMPLETED — `60.31M` Defeats `118.65M` (`2×` Parameters) by `-0.0298` `TEST` Nats and `+1.04` `TEST` BLEU ($p \le 0.0006^*$) at `3.15×` Higher Decode Speed!**:
  - Un-quenched `PR-25` (`configs/flagship_looped_nodrop_carnot_v42_250k.yaml`) reached `VAL = 1.2665`, `TEST = 1.2551` (`1.2542` cal, `T*_TEST = 1.0238`), `TEST B4 = 38.66 / 38.94` (`38.80`), `Tiebreaker = 46.4%`, and `SRank = 67.48` (`||W||_F = 303.37`, Picard loop `RMSNorm` gain step-up `0.9365 → 1.0530`).
  - Relaxing `Homeo W_cap: 300 → 420` (`PR-29`, `0 → 250,000`) reached `VAL = 1.2765` (`TEST = 1.2710`, `TEST B4 = 38.34`), leaving `SRank = 67.98` and `E[385..480] = 4.17%` projectively invariant (`< 0.04 pp`) while obeying exact `420/300 = 1.40×` Riemannian geodesic time-dilation (`Law 12d`), confirming `W_cap = 300` (`1.125 × ||W_0||_F`) is preferred at fixed Euclidean LR.
  - Seamlessly quenching `PR-25`'s `+0.0145`-nat clamped thermal cloud (`250k → 270k`, **`PR-34`**: `configs/flagship_looped_nodrop_carnot_v42_solidified_270k.yaml`, `best.pt @ s = 269,000`) collapsed `thermal_gap → 0.00031`, driving **`VAL` NLL to `1.2537`**, **Held-Out `TEST` NLL to `1.2409` (`1.2403` cal)**, **Held-Out `TEST` Beam-4 BLEU to `39.20` `da→en` ($p_{\text{ar}} = 0.0003^*$ vs. `118.7M`) / `39.24` `en→da` ($p_{\text{ar}} = 0.0006^*$ vs. `118.7M`), `mean = 39.22`**, and **56-probe Deep Tiebreaker to `51.8%` (`55.4%` Reasoning, `"I have three decks of cards." → "Jeg har tre sæt kort."`)**.
- **Three-Point Recursive Picard Loop Scaling Curve (`K = 1, 2, 3 @ 60k`, `PR-37` Completed — `Law 14b` Pinned `K* = 2` as Pareto-Optimal)**:
  - Testing `K = 3` recursive passes (`1 + (4×3) + 1 = 14E_eff - 6D`, `configs/probe_loop3_14e6d_nodrop_60m_60k.yaml`, identical `51.90M` 2D circuit params, `+0.0%` Beam-4 decode cost) against `K = 2` (`PR-25 @ 60k`) and `K = 1` (`PR-24 @ 60k`) confirmed **geometric Picard NLL contraction ($\rho_{\text{TEST}} = 0.255$)** — **`VAL` NLL: `1.3613 → 1.3282 (-33.1 mnats) → 1.3222 (-6.0 mnats)`**; **Held-Out `TEST` NLL: `1.3479 → 1.3173 (-30.6 mnats) → 1.3095 (-7.8 mnats, -9.3σ)`** (`S_Muon = 98.31`, `val - mon = 0.1190`, `GD_spikes: 32.91 → 30.69`, `Winograd: 14% → 50% → 57%`) — while **modal `TEST` Beam-4 BLEU (`37.41 → 37.99 → 37.64`) and 56-probe Tiebreaker (`28.6% → 38.4% → 33.0%`) peaked strictly at `K* = 2`**.
  - **Mechanism (`Law 14b`)**: Whereas `K = 2` learns a monotonic coarse-to-fine untied `RMSNorm` gain step-up (`0.9307 → 1.0111`), `K = 3` **spontaneously damps Pass 3 back down (`0.8710 → 1.0154 → 0.9598`, `-5.5%`)** to stabilize the 3-fold iterated map while multiplexing 3 operator roles across `4` shared blocks slightly trades Pass-1 surface phrasing (`-0.51` `da→en` BLEU) for full-distribution tail calibration (`-7.8` mnats `TEST` NLL). Thus **`K* = 2`** captures `80%` (`30.6/38.4` mnats) of the `K = 1 → 3` `TEST` NLL reduction, maximizes modal BLEU & Tiebreaker, and trains `+16%` faster per step.
- **Cross-Scale `118.65M` Unified Synthesis Transfer (`PR-35` Completed — `TEST = 1.2085`, `-0.0622` Nats Below `PR-14`!) & Multi-Seed Replication (`PR-38` Completed)**:
  - Transferring `K* = 2` (`1 + (6×2) + 1 = 14E_eff - 8D`) + `dropout = 0.0` + `Carnot v4.2` to `118.65M` (**`PR-35`**, `0 → 120,000`, `best.pt @ 115k`) drove **`VAL` NLL to `1.2189`** (`-0.0644` nats below `118.65M` `PR-14` `1.2833`) and **Held-Out `TEST` NLL to `1.2085` (`1.2080` cal, `T*_TEST = 1.0187`)**, and seamlessly solidifying `PR-35/latest.pt` (`120k → 140k`, **`PR-39`**: `configs/flagship_119m_looped_nodrop_carnot_v42_solidified_140k.yaml`) collapsed `thermal_gap → 0.00000`, shattering every all-time `polyglot` record: **`VAL` NLL = `1.2116`**, **Held-Out `TEST` NLL = `1.2007` (`1.1996` Zero-`VAL` calibrated — first sub-`1.200` `TEST` NLL in `polyglot`, `-0.0700` nats [`-83.3σ`] below `PR-14`!)**, **Held-Out `TEST` Beam-4 BLEU = `39.54` `da→en` (`chrF2++ = 58.79`) / `39.30` `en→da` (`chrF2++ = 59.38`), `mean = 39.42`**, **`SRank = 75.00 / 640` (`GD_spikes = 40.71`, Picard gains `0.9178 → 1.0359`)**, and **56-Probe Deep Tiebreaker = `53.6%` (`62.2%` Reasoning [`Syntax = 86%`, `Winograd = 79%`], `+17.0 pp` over `PR-14` at $p = 0.0118^*$)**! Next (**`PR-41`**, `configs/flagship_26m_looped_nodrop_carnot_v42_80k.yaml`) applies the Unified Synthesis (`Looped 6E_eff - 4D + dropout = 0.0 + Carnot v4.2`) to our `25.77M` small scale bracket (`0 → 80,000`) to complete the `3-Scale × 2-Regime` scaling law matrix.
  - On RTX 4090, **`PR-38`** (`seed = 43`) and **`PR-40`** (`seed = 44`) completed our formal **`n = 3` (`df = 2`, `seed ∈ {42, 43, 44}`) paired multi-seed calibration** of the `60.31M` Unified Synthesis: **`VAL` = `1.3309 ± 0.0030`**, **Held-Out `TEST` NLL = `1.3178 ± 0.0025` (`paired Δ = -0.0569 ± 0.0021` nats vs. `n = 3` Baseline `1.3747 ± 0.0008`, $t_2 = -46.33, p = 0.00047^*$!)**, `T*_TEST = 1.0122 ± 0.0005`, `SRank = 63.69 ± 0.28` (`+22.6%`), Picard `step_up = +0.0796 ± 0.0007`, `TEST` BLEU = `37.88 ± 0.11`, and Tiebreaker = `35.4% ± 3.7%` (`39.2% ± 4.1%` Reasoning).
  - **Complete `3-Scale × 2-Regime` (`25.8M / 60.3M / 118.7M`) `VARPRO` Capacity Scaling Law (`PR-41` Completed) & Solidified 3-Scale Production Trio (`PR-42` Completed)**: Running the `25.77M` (`19.46M`-circuit) Unified Flagship (`Looped 6E_eff - 4D + dropout = 0.0 + Carnot v4.2`, `0 → 80,000`) reached `VAL = 1.4563`, `TEST = 1.4337`, `SRank = 52.10 / 384`, and `3.0×` higher Reasoning (`5.4% → 16.2%`), sealing the `403`-point Unified `VARPRO` surface $\mathcal{L}_{\text{unif}}(N_{\text{circ}}, t) = 0.9860 + 0.2572\,(N_{\text{circ}}/N_0)^{-0.4415} + 0.0561\,(t/100\text{k})^{-0.8730}$ (**`RMSE = 2.66` mnats, $R^2 = 0.999230$, `+36.1%` steeper $\alpha: 0.3245 \to 0.4415$**). Seamlessly solidifying `PR-41/latest.pt` (`80k → 95k`, **`PR-42`**) drove **`VAL` NLL to `1.4446`** (**`-5.8` mnats = `4.5 × SE` strictly below `PR-13`'s `t → ∞` Baseline saturation wall `1.4504 ± 0.0013`!**), **Held-Out `TEST` NLL to `1.4225` (`-100.1σ` vs. `PR-13`, beating `56.77M` `PR-20` by `-11.4` mnats at `45%` parameters!)**, and **Held-Out `TEST` Beam-4 BLEU to `36.31 / 36.80` (`mean = 36.56`, `+1.26 / +1.52` BLEU over `PR-13` at $p_{\text{ar}} \le 0.0003^*$, beating `60.31M` `s2_quad_lr`/`s5_fast_adamw` and `49.30M` `PR-16` at `4,144 tok/s`!)**.
  - **Heavy-Tailed Dropout Kurtosis Resolution & Direct-Collapse `49.30M` `ReLU²` Defeat of `60.31M` `250k` `SwiGLU` (`PR-43` & `PR-44` Completed)**:
    - **Iso-Param `60.31M` `ReLU²` (`PR-43`, `d_ff = 2688`, `0 → 60k`)**: Eliminating `self.dropout(F.relu(z).square())` (`dropout = 0.0`) drove `VAL` to `1.3341` and **Held-Out `TEST` NLL to `1.3192` (`1.3189` cal, `SRank = 59.80` [`+26.4%` vs. `PR-18`])**, landing **inside** the `n = 3` `SwiGLU` Unified range `[1.3156, 1.3206]` (`+0.56 × SD` from `1.3178 ± 0.0025`) and matching `SwiGLU` statistically on `TEST` Beam-4 BLEU (`37.78 / 37.61`, $p_{\text{ar}} = 0.18 / 0.53$) at **`+14.2%` higher decode speed (`3,716` vs. `3,255 tok/s`)**.
    - **Direct-Collapse `49.30M` (`-18.3%` Params, `-33.3%` FFN FLOPs) `ReLU²` Unified (`PR-44`, `100% CONFIRMED`!) & Solidified Production Cast (`PR-46` Completed: Sub-`1.300` `VAL` NLL, `38.38` `TEST` BLEU, `51.4%` Reasoning!)**: `PR-44` tracked the out-of-sample `403`-point 3-matrix `SwiGLU` `VARPRO` law at $N_{\text{circ}} = 40.894\text{M}$ to **`2.75`-mnat RMSE** (`150k VAL = 1.3099`, `TEST = 1.2998`, `TEST B4 = 38.10`, `Tiebreaker = 39.3%`), and seamlessly solidifying `150k → 170k` (**`PR-46`**) collapsed `thermal_gap → -0.00010`, driving **`VAL` NLL to `1.2998`**, **Held-Out `TEST` NLL to `1.2909` (`1.2905` cal, `-12.0` mnats / `-14.3σ` below `60.31M` `250k` `SwiGLU` `PR-11`!)**, **Held-Out `TEST` Beam-4 BLEU to `38.14 / 38.61` (`mean = 38.38`, `en→da +0.67` BLEU over `60.31M` `PR-11` at $p_{\text{ar}} = 0.0330^*$, beating `60.31M` `PR-19` `38.14` & `2.41×`-larger `118.65M` `PR-14` `38.18` at `2.64×` faster decode!)**, and **`COMMON/ATTESTED` Reasoning to `51.4%` (`Winograd = 50% [0⚠]`, `Cultural = 64% [1⚠]`, beating `118.65M` `PR-14` `45.9%`!)**.
    - **New `#1` `25.77M` Small-Bracket Solidified Champion via `Carnot v4.3` (`PR-47` Completed — `7/7` `100% CONFIRMED`!), `Law 13d` Shared-Sensor Boundary (`PR-48` Completed), & Proof of `Law 14c` Causal Decoder Recursive Picard Contraction (`PR-49` Completed: `60k TEST NLL = 1.3039`!)**: Quenching `PR-45` (`p_a = 0.20`, `S_AdamW = 52.85`) over `80k → 95k` (**`PR-47`**) drove **`VAL` = `1.4400`**, **`TEST` = `1.4232`**, **new `25.77M` record `TEST` BLEU = `36.70` ($p_{\text{ar}} = 0.0315^*$)**, and **`2.00×` Tiebreaker = `21.4%`**, whereas `PR-48` (`60.31M` `p_a = 0.20` @ `60k`: `VAL = 1.3378`, `TEST = 1.3229`, `S_Muon: 97.45 → 88.88`) pinpointed **`Law 13d`** (`Carnot v4.3` optimal when AdamW embeddings $\ge 20\%$ of params, `Carnot v4.2` when 2D Muon circuits $\ge 83\%$). On RTX 5090, **`PR-49`** (`configs/arch_bilooped_10e10d_nodrop_60m_carnot_v42_60k.yaml`: Symmetric Bi-Recursive `Looped 10E_eff - Looped 10D_eff`, `decoder_loops = 2`, bit-identical `51.90M` 2D circuit params, exact per-pass KV caches) proved **`Law 14c`**: causal autoregressive recursive looping learned a massive **`+0.2505` untied `RMSNorm` Picard step-up (`0.8728 → 1.1234`: `self_attn +0.1542`, `cross_attn +0.3229`, `ffn +0.2745`)**, drove **`60k VAL NLL = 1.3194` (`-3.83 × SD` vs. `n = 3`)** and **Held-Out `TEST` NLL = `1.3039` (`1.3037` cal, `-13.9` mnats = `-5.56 × SD` below `n = 3` `10E_eff - 6D` and `-5.6` mnats below `K_enc = 3` `PR-37`, matching `250,000`-step `PR-11` in `4.17×` fewer steps!)**, lifted `en→da chrF2++` `+0.40` ($p_{\text{boot}} = 0.0250^*$), and surged **`COMMON/ATTESTED` Reasoning `+8.1 pp` to `47.3%` (`Syntax/Scope/Negation: 36% → 71%`, `20⚠` traps)** — directly validating `Prelude + Looped Causal Core (K* = 2) + Coda` for our new **Decoder-Only `CausalTransformer` LLM** lane!


---

## 8. Unified Decoder-Only Causal LLM Transfer Lane (`CausalTransformer`, `ClimbMix-400B`, `32,768` BPE)

### 8.1 Architectural Mapping From `Seq2SeqTransformer` to Native `CausalTransformer`
To test whether our spherical optimizer, Homeostatic Dead-Zone Sphere-Cap (`Law 12`), Horizon-Free Carnot (`Law 12b` / `Law 13b` / `Law 13d`), Zero-Dropout `SwiGLU` vs. `ReLU²` (`Law 8c`), and Causal Recursive Picard Looping (`Law 14c`, proven in `PR-49`) generalize beyond `da ↔ en` translation to open-domain causal language modeling, `polyglot` implements [`CausalTransformer`](src/polyglot/model/causal.py) using the **exact same `polyglot` primitives**:
- **Parameterized Pre-Norm `RMSNorm`** (`build_norm`), **`MultiHeadAttention(is_causal=True)`** with GQA + `RotaryEmbedding` + `KVCache`, **`SwiGLU` / `ReLU²` FFNs** (`build_ffn`, `dropout = 0.0`), **`1/sqrt(d_model)` + `1/sqrt(2 * 2 * effective_layers)` depth-scaled weight init**, **tied or untied `lm_head`**, and **`Prelude + Looped Causal Core + Coda` (`n_loops ≥ 1`, `Law 14c`)** with untied per-loop `[attn_norm, ffn_norm]` gains and distinct per-effective-pass KV cache slots `0 .. effective_layers - 1`.
- **Dataset & Evaluation Pipeline (`polyglot.llm`)**: Streams `ClimbMix-400B` parquet shards (`32,768`-vocab `tiktoken` BPE with upstream `2ce972a` raw-byte `token_bytes`; `4.7328` bytes/tok = `3.2805` nats per `1.000 bpb` on pinned validation shard `shard_06542.parquet`) via 100%-utilization BOS-aligned Best-Fit packing (`T = 1,024`, `B = 32` $\implies$ `32,768` tok/step), evaluated on unsmoothed `T = 1.0` `val_bpb` + `val_loss` + Law-8b `T*`, the 22-task DCLM `CORE` ICL benchmark, and a 16-prompt raw completion canary suite (`reports/llm_comparison.{html,md}`).

### 8.2 Structural Subsystem Shift in `< 100M` `32k`-Vocab Causal LLMs
In our initial underscaled **`47.19M`** testbed (`d_model = 512, n_heads = 8, n_layers = 8, d_ff = 1792, SwiGLU, tie_embeddings = True`):
- **2D Muon Circuit**: `30,408,704` params across `56` matrices (`64.4%` of total, $\|W_0\|_F \approx 203.80 \implies W_{\text{cap}} = 1.125\,\|W_0\|_F \approx 229.28$).
- **Tied `32,768 × 512` BPE Embedding/Readout + `RMSNorm`s**: `16,785,920` params (**`35.6%` of total**, $\|E_0\|_F = \sqrt{32,768} = 181.02$).
- Two theoretical predictions follow immediately from our Translator laws:
  1. **Vocabulary-Invariant Embedding Sphere-Cap (`Law 12e`)**: Preserving the Translator's optimal per-token RMS norm $e_{\text{rms}}^* = 300 / \sqrt{16,384} = 2.34375$ (`Law 8` $\beta_{\text{out}} \propto \|e_v\|_2 \cdot \bar{\gamma}$) across vocabulary size $V$ requires $E_{\text{cap}}(V) = e_{\text{rms}}^* \sqrt{V} = 2.34375\,\|E_0\|_F \approx \mathbf{424.26}$ (`homeostatic_adamw_norm: -2.34375`).
  2. **Embedding-Heavy Regime Selection (`Law 13d`)**: Because `35.6% ≥ 20%` of parameters reside in AdamW embeddings (exceeding even `25.8M` Translator's `24.5%`), **`Carnot v4.3` (`carnot_adamw_phase2_power = 0.20`)** is predicted pre-hoc to prevent `32,768`-token rare-subword vitrification while `Homeo E ≤ 424.3` prevents logit temperature blowup (`PR-51` vs. `PR-50`).


### 8.3 First Completed `< 100M` (`47.19M`) Baseline Calibration (`PR-50` & `PR-51`) & `Law 14c` Causal Looping Test (`PR-52`)
- **`PR-50` (`configs/llm_47m_wsd_baseline_6k.yaml`, `100% CONFIRMED` at `59.1%` BF16 MFU / `292.6k tok/s` on RTX 4090)**: Reached **`6k val_bpb = 1.0740`** (`val_nll = 3.5265`, `2.10M`-tok `val_bpb = 1.08119`, `T*_val = 0.9826`), **`SRank = 97.25 / 512` (`18.99%` — `1.44×` higher matrix rank utilization than translation!)**, `GD_spikes = 5.80`, and `5,500`-item 22-task DCLM **`CORE = 0.0730`** (`bigbench_cs_algorithms = 0.396, piqa = 0.192, lambada = 0.176, arc_easy = 0.157`).
- **`PR-52` (`configs/llm_47m_looped_k2_wsd_6k.yaml`, RTX 5090)** now isolates **`Law 14c` (`n_loops = 2`, `1 + (6×2) + 1 = 14L_eff` Causal Recursive Picard Looping)** at bit-identical `30,408,704` 2D Muon circuit parameters (`+6,144` 1D untied Pass-2 `RMSNorm` gains = `+0.013%`), while **`PR-53` (`configs/llm_47m_bilateral_carnot_6k.yaml`, RTX 4090)** tests **`Law 12f`** (Bilateral Horizon-Free Carnot `knee = 1.0, muon_lr = 0.012, W_cap = -2.15, ema = 0.995, progress_scale = 0.20`).
