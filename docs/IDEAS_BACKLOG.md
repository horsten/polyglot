# IDEAS_BACKLOG.md — Unclassified & Exploratory Ideas (Spare-GPU Queue)

Living scratchpad of exploratory architectural, optimizer, and mechanistic ideas to pre-register (`AGENTS.md` §6.1) and run whenever an RTX 4090 or RTX 5090 slot opens up without an urgent flagship leg queued.

---

## Unclassified Random Ideas

### 1. Collapse `SwiGLU` into `ReLU²` (`relu_sq`: $\max(0, x W_{\text{up}})^2 W_{\text{down}}$)
- **Origin**: User intuition (`2026-12-23`) — collapse the 3-matrix `SwiGLU` FFN (`w_gate`, `w_up`, `w_down`) into a 2-matrix **Squared ReLU (`ReLU²`)** FFN (`F.relu(w_up(x)).square() -> w_down`).
- **Why This Is Especially Interesting Under Hybrid Muon + Homeostatic Sphere-Cap**:
  1. **Self-Gating Without a Third Matrix**: `ReLU²` ($z \mapsto \max(0, z)^2$) provides smooth $C^1$ quadratic self-gating and ~90–95% activation sparsity (So et al., *Primer*, 2021) without spending `33%` of the FFN parameter budget on a separate `w_gate` matrix—and is notably the native activation used in Keller Jordan's `modded-nanogpt` Muon benchmarks.
  2. **Exact Degree-2 Scale Homogeneity**: Unlike `SwiGLU` ($z \cdot \sigma(z) \cdot u$, where $\sigma(z)$ changes functional shape as $\|W_{\text{gate}}\|_F$ varies), `ReLU²` satisfies $(\alpha z)_+^2 = \alpha^2 z_+^2$, making its functional geometry pure power-homogeneous under `RMSNorm` and Homeostatic Sphere-Cap (`W ≤ 300`).
  3. **Two Clean Single-Variable Variants to A/B Test Under `0-VAL` Carnot (`60k` on RTX 4090)**:
     - **Variant 1A — Direct Collapse (`d_ff = 1792`, 2 matrices → `49.30M` params, `-18.3%` total params, `-33%` FFN FLOPs & Beam-4 FFN bandwidth)**: Tests whether `w_gate` is genuine associative capacity or redundant bilinear overhead; also gives `+25%` higher training/inference throughput.
     - **Variant 1B — Iso-Parameter / Iso-FLOP Slot Expansion (`d_ff = 2688 = 1.5 × 1792`, 2 matrices → `60.31M` params, `72` larger Muon matrices instead of `108`)**: Exact same parameter count and FLOPs as `60.31M` `SwiGLU`, trading gating parameterization for **+50% more bilingual FFN memory slots (`2,688` vs. `1,792` neurons/layer)**.
- **Implementation Note**: `ModelConfig.ffn_type` (`src/polyglot/config.py` / `src/polyglot/model/ffn.py`) supports `"relu_sq"` (`F.relu(self.w_in(x)).square()`). **Status (`2026-12-24 09:46 +0100`) — BOTH VARIANTS COMPLETED**:
  - **Variant 1A (`PR-16`, `49.30M`, `d_ff = 1792`)**: `60k VAL NLL = 1.4288` (`NLL(T*) = 1.4225` vs. `1.4230` iso-parameter `SwiGLU` locus), **`297.4k tok/s` (`+18%` faster)**, `TEST B4 = 36.51 / 36.57` (`mean = 36.54`).
  - **Variant 1B (`PR-18`, `60.31M`, `d_ff = 2688`, `dropout = 0.10`)**: `60k VAL NLL = 1.3974` (`CONFIRMED` inside `[1.386, 1.399]`, `+0.0088` nats vs. `60.31M` `SwiGLU` `1.3886`), `TEST = 1.3792` (`NLL(T*) = 1.3737`), `TEST B4 = 36.53 / 36.38`, **56-probe Tiebreaker = `20.5%` (exact tie with `SwiGLU`, `+4.0 pp` higher on `COMMON/ATTESTED` Reasoning `27.0%` vs. `23.0%`!)**.
  - **Unified Zero-Dropout Upgrade (`2026-12-25` — `PR-43` & `PR-44` COMPLETED, Resolving Heavy-Tailed Dropout Kurtosis!)**:
    - Removing `self.dropout(F.relu(z).square())` (`dropout = 0.0`) + `K* = 2` looping eliminated the `PR-18` kurtosis penalty on **`PR-43` (`60.31M`, `d_ff = 2688` @ `60k`)**: **`TEST` NLL = `1.3192` (`1.3189` cal)** landed *inside* the `n = 3` `SwiGLU` Unified range `[1.3156, 1.3206]` at **`+14.2%` faster Beam-4 decode (`3,716` vs. `3,255 tok/s`)**!
    - Direct-Collapse **`PR-44` (`49.30M`, `-18.3%` params, `-33.3%` FFN FLOPs, `d_ff = 1792`, `0 → 150,000` — `100% CONFIRMED`!)** tracked the out-of-sample `SwiGLU` `VARPRO` law to **`2.75`-mnat RMSE** (`VAL = 1.3099`, `TEST = 1.2998`, `TEST B4 = 38.10`, `Tiebreaker = 39.3%`), and its `150k → 170k` solidified cast (**`PR-46` COMPLETED**) reached **`VAL = 1.2998`, `TEST = 1.2909` (`-14.3σ` vs. `60.31M` `PR-11`), `TEST B4 = 38.14 / 38.61` (`mean = 38.38`, beating `60.31M` `PR-11/19` & `2.41×`-larger `118.65M` `PR-14`!), and `51.4%` `COMMON/ATTESTED` Reasoning**!


---

### 2. Epoch-1 Anti-Omission / Anti-Skip Lookahead Unlikelihood ("Build the Slot First, Fill the Exact Word Later")
- **Origin**: User intuition (`2026-12-24`) — penalize omitting/skipping tokens slightly more than wrong-word guessing early in training (e.g., Epoch 1) so the network allocates syntactic/cross-attention slots for every source modifier/particle early rather than forming permanent skip shortcuts.
- **Empirical Corroboration on `PR-11` (`val.pt`, `4,525` tokens across `128` bidirectional pairs)**:
  - Even though the 3-token skip set $\mathcal{S}_{\text{skip}}(t) = \{y_{t+1},\, y_{t+2},\, \text{EOS}\} \setminus \{y_t\}$ represents only **`0.018%`** (`3 / 16,384`) of the vocabulary, it accounts for **`11.8%` (`160 / 1,359`) of ALL top-1 teacher-forced errors at `s = 10,000` (Epoch `0.26`)** and **`12.3%` (`135 / 1,101`) of ALL top-1 errors at `s = 249,000` (Epoch `6.5`)**!
  - Most strikingly, while non-skip errors fell `-19.4%` (`1,199 → 966`) between `10k` and `249k`, **immediate 1-token skip errors ($\hat{y}_t = y_{t+1} \neq y_t$) remained completely frozen (`85` at `10k` $\to$ `86` at `249k`)**, confirming that Epoch-1 cross-attention skip shortcuts over optional adverbs/particles (`jo`, `vel`, `rigtig`) persist permanently under standard cross-entropy.
- **Zero-Overhead Teacher-Forced Formulation (`< 0.3%` FLOPs, Preserves FlashAttention & Proper Scoring at Convergence)**:
  - Add an annealed Epoch-1 lookahead-skip unlikelihood term (*Welleck et al., ICLR 2020* adapted from anti-repetition to anti-omission) directly on the existing logits across the extended skip-and-premature-termination set $\mathcal{S}_{\text{skip}}(t) = \{y_{t+1},\, y_{t+2},\, \text{\texttt{'.'}},\, \text{\texttt{'?'}},\, \text{\texttt{'!'}},\, \text{EOS}\} \setminus \{y_t\}$:
    $$\mathcal{L}_t \;=\; -\log p_\theta(y_t \mid y_{<t}, x) \;-\; \lambda_{\text{skip}}(s)\!\!\sum_{u \in \mathcal{S}_{\text{skip}}(t)}\!\! \log\!\big(1 - p_\theta(u \mid y_{<t}, x)\big)$$
    with $\lambda_{\text{skip}}(s) = \lambda_0 \max(0, 1 - s / s_{\text{off}})$ ($\lambda_0 \in [0.15, 0.30]$, $s_{\text{off}} \approx 40,000 \approx 1\text{ epoch}$).
  - **Two-Site Logit X-Ray of User's Motivating Probe (`"I have three decks of cards." → "Jeg har tre kort."`)**:
    - Corpus audit (`494` pairs containing `decks`) shows `decks` is dominated by nautical `"under dæk"` (`200+` pairs), leaving the partitive container `"decks of cards"` rare and tempting low-rank cross-attention to jump straight from `"three"` to `"kort"` ($p(\text{\texttt{kort}} \mid \text{\texttt{Jeg har tre}}) = 0.735$ on `ls0_100k`) AND immediately close the sentence at `.` ($\log p(\text{\texttt{.}} \mid \text{\texttt{Jeg har tre kort}}) = -0.48$).
    - High-action `flagship_neocortex_350k` (`S_Muon = 1,480`) defeats this omission (`"Jeg har tre dæk kort."`, beam score `-1.39` vs. `-1.81`) specifically by firing an **untranslated-source alarm on premature `.`** ($\log p(\text{\texttt{.}} \mid \text{\texttt{Jeg har tre kort}}) = -1.18$), confirming why including terminal punctuation `{'.', '?', '!'}` alongside `{y_{t+1}, y_{t+2}, EOS}` in $\mathcal{S}_{\text{skip}}(t)$ targets both failure sites of multi-word container omission (`"decks of"`).
  - **Why Annealing $\lambda_{\text{skip}}(s) \to 0$ After Epoch 1 Is Essential**: Keeps early repulsive pressure `1.3×–1.8×` stronger against skipping (`y_{t+1}`, `y_{t+2}`, premature `.`/`?`/`!`/`<eos>`) than against synonym guessing—forcing cross-attention to build every representational slot—while restoring a **100% proper scoring rule ($\lambda_{\text{skip}} = 0$)** in Phase 2 so final NLL calibration and legitimate idiomatic compressions (`"sad og spillede" → "sitting ... playing"`, where dropping `"and"` is *more* natural!) are never distorted.
  - **Status (`2026-12-24 19:05 +0100`) — COMPLETED (`PR-26`, `configs/probe_antiskip_60m_carnot_v3.yaml`, `0 → 60,000`)**:
    - **Slot-retention intuition confirmed on motivating probe**: Even `20,000` steps after $\lambda_{\text{skip}} \to 0$, `PR-26` preserved `"decks"` (`"I have three decks of cards." → "Jeg har tre dæk af kort."` vs. `"Jeg har tre kort."` on all five pure-MLE runs `PR-11/19/21/24`), matched `TEST` NLL (`1.3736` vs. `1.3738`), and lifted 56-probe Tiebreaker to `24.1%` vs. `22.3%` (`Homographs: 7% → 36%`).
    - **Analytic-calque trade-off falsified bulk BLEU (`36.25` vs. `36.88`, `da→en -0.58` $p = 0.0050^*$)**: Uniform target-side anti-skip expanded `en→da` `TEST` word count (`1.0028× → 1.0155×` ref, `+277` calque tokens like `"dæk af kort"` instead of `"spillekort / sæt kort"`) and lowered `Idioms` (`14% → 0%`), showing any future anti-omission penalty should be **source-coverage-conditioned** rather than uniform target lookahead unlikelihood.


---

### 3. Asymmetric Hybrid `SwiGLU-Encoder + ReLU²-Decoder` Seq2Seq Architecture
- **Origin**: User hypothesis (`2026-12-26`) — cross-pollinating our Causal LLM discovery (`PR-54`: iso-parameter 2-matrix `ReLU²` strictly beats 3-matrix `SwiGLU` by `-14.0` mnats on a causal decoder) back into the Encoder-Decoder translator by using **`SwiGLU` in the bidirectional Encoder layers** and **`ReLU²` in the autoregressive Decoder layers**.
- **Why This Directly Explains the `PR-43` (Seq2Seq Tie) vs. `PR-54` (Causal LLM Win) Puzzle**:
  1. **Empirical Sign Cancellation in Symmetric `PR-43`**:
     - On Decoder-Only Causal LLMs (`PR-54` vs. `PR-52`, iso-parameter `d_ff = 2688` `ReLU²` vs. `d_ff = 1792` `SwiGLU`), `ReLU²` **strictly won by `-14.0` millinats** (`1.0528` vs. `1.0570 bpb`) at `+6.7%` higher throughput.
     - Yet when we applied iso-parameter `ReLU² (d_ff = 2688)` symmetrically to *both* Encoder and Decoder in `PR-43` (`60.31M` Seq2Seq), `TEST` NLL (`1.3192`) **merely tied** symmetric `SwiGLU` (`[1.3156, 1.3206]`, mean `1.3178`).
     - That discrepancy strongly suggests **opposite-signed effects in the Encoder vs. Decoder** that cancelled out in symmetric `PR-43`!
  2. **Mechanistic Division of Labor (Bilinear Conditioning vs. Sparse Associative Memory)**:
     - **Bidirectional Encoder (`SwiGLU` Advantage)**: Sees the entire source sentence simultaneously; its FFN performs **continuous contextual feature mixing and polysemous disambiguation** (e.g., multiplicatively gating `"gift"` between `[+POISON]` and `[+MARRIED]` via bilinear `(x W_gate) ⊙ (x W_up)`). Replacing `SwiGLU` with sparse `ReLU²` in the Encoder sacrifices soft multiplicative gating where no autoregressive vocabulary lookup occurs.
     - **Autoregressive Causal Decoder (`ReLU²` Advantage)**: Acts as a causal **Key-Value Associative Lexical/Idiomatic Memory Bank** (*Geva et al., 2021*) predicting target subwords sequentially. Exact-zero threshold sparsity (`~90%` true zeros in `max(0, z)²` vs. `SiLU`'s `-0.278` negative tail) suppresses lexical superposition cross-talk while `+50%` wider `d_ff_dec = 2688` (iso-param) adds `+896` associative key-value slots per decoder layer (or `d_ff_dec = 1792` saves `-33%` decoder FFN params/FLOPs).
  3. **Inference Bandwidth Win-Win**:
     - During Beam-4 translation, the **Encoder executes only once (`1×` parallel prefill)**, whereas the **Looped Decoder (`K* = 2 → 10L_eff`) executes sequentially at every Beam-4 step (`4 × L_tgt` autoregressive steps, `>85%` of total decode wall-time)**.
     - Keeping `SwiGLU` in the Encoder + `ReLU²` in the Decoder preserves nearly **`100%` of `ReLU²`'s Beam-4 autoregressive decoding speedup** while retaining full bilinear gating on source conditioning!
- **Minimal Clean Implementation & Two Controlled `60k` Ablations (For Next Translator Slot)**:
  - Add optional `encoder_ffn_type: FFNType | None = None` / `decoder_ffn_type: FFNType | None = None` (plus optional `decoder_d_ff: int | None = None`) overrides to `ModelConfig` (`src/polyglot/config.py`, defaulting to `ffn_type` / `d_ff` for 100% backward compatibility).
  - **Arm 3A (Iso-Parameter `60.31M` Hybrid)**: `Encoder = SwiGLU (d_ff = 1792)` + `Decoder = ReLU² (d_ff = 2688)`, `K_enc = 1, K_dec = 2` (`10E/2D` or `6E/6D×2`) vs. symmetric `SwiGLU` (`PR-33`) and symmetric `ReLU²` (`PR-43`) at `60,000` steps (`TEST` NLL + Beam-4 BLEU + 56-probe Tiebreaker).
  - **Arm 3B (Compact Fast-Decode `~54.8M` Hybrid)**: `Encoder = SwiGLU (d_ff = 1792)` + `Decoder = Direct-Collapse ReLU² (d_ff = 1792)` — cutting `-33%` of autoregressive decoder FFN memory bandwidth while keeping full `SwiGLU` source encoding.


---

### 4. Late-Horizon Epistemic Outlier Shield & `Pass-1 vs. Pass-2` Picard Self-Auditing of Flawed Web Tokens
- **Origin**: User intuition (`2026-12-26`) — observing smooth monotonic `val_bpb` descent (`0.8480 → 0.8458`) paired with `CORE` fluctuations (`0.1631 → 0.1710 → 0.1636`) on `PR-76`, hypothesizing that erroneous continuations in web pretraining text (e.g., human 1-hop errors like `"If yesterday was Friday, then tomorrow is Saturday"`) actively pull a mature model *away* from valid reasoning circuits, and proposing per-sample perplexity self-classification across training time (`ΔL_i > 0` $\implies$ downweight "truthiness"; `ΔL_i < 0` $\implies$ validate).
- **Mathematical Audit — Where the Intuition Is Spot-On vs. Three Traps to Avoid**:
  1. **Why Unweighted Late-Horizon Cross-Entropy Amplifies Corpus Errors (`||g|| = 1 - p(y_doc)`)**:
     - Under standard MLE ($\partial \mathcal{L} / \partial z_y = p_\theta(y \mid x) - \mathbf{1}[y = y_{\text{doc}}]$), once the model has deduced a true rule ($p_\theta(\text{\texttt{Sunday}}) = 0.90$, $p_\theta(\text{\texttt{Saturday}}) = 0.02$), a clean document (`Sunday`) produces a gentle `0.10` gradient, whereas a single flawed forum post (`Saturday`) fires a **`0.98` (`9.8×` larger!) gradient** straight back against the reasoning circuit!
     - Moreover, as global representations sharpen between $t_1$ and $t_2$, probability on *corrupted* tokens genuinely drops ($\Delta\mathcal{L}_i = \mathcal{L}(x_i; \theta_{t_2}) - \mathcal{L}(x_i; \theta_{t_1}) > 0$, matching *Pleiss et al., NeurIPS 2020 [AUM]* & *Mindermann et al., ICML 2022 [RHO-Loss]*).
  2. **Three Mathematical Traps of a Multi-Epoch Replay Scoreboard**:
     - **Trap A (Single-Epoch Scale & Rare-Fact Forgetting)**: In `6.4B`-token single-epoch LLM pretraining, documents are seen once; re-showing samples costs fresh-token throughput, and benign *rare tail facts* (an obscure but true biography) also exhibit slight $\Delta\mathcal{L}_i > 0$ over `10k` steps simply from non-repetition.
     - **Trap B (Confirmation-Bias / Echo-Chamber Fixed Point)**: Upweighting $\Delta\mathcal{L}_i < 0$ and downweighting $\Delta\mathcal{L}_i > 0$ globally has a degenerate fixed point — trivial web boilerplate (`"All rights reserved"`) has low/falling loss, while *genuinely hard, uncracked multi-step theorems* stay high-loss until the circuit forms.
     - **Trap C (Aleatoric Entropy vs. Epistemic Error)**: High loss on `"My favorite color is teal"` (`3.5` nats) reflects valid high-entropy choice, not corpus error; suppressing high-entropy valid tokens distorts calibration ($T^* \neq 1$).
- **Two Single-Pass, Zero-Scoreboard Formulations That Solve All Three Traps**:
  1. **Formulation 4A — Low-Entropy / High-Surprise Quadrant Damping ("Confident-Disagreement Huber Shield")**:
     - Distinguish *uncertainty* from *contradiction* using predictive entropy $H(p_\theta(\cdot \mid x_t))$:
       - **High $H(p_\theta)$ + High $\text{NLL}_t$** = genuine uncertainty / aleatoric choice / unlearned rare fact $\implies$ **keep `100%` MLE gradient (`w_t = 1`)**.
       - **Very Low $H(p_\theta) < H_0$ (`~0.35` nats, model holds a sharp >85% deduction) + Very High $\text{NLL}_t > \tau$ (`~5.0` nats, corpus token strongly contradicts that deduction)** = candidate corrupted/erroneous token $\implies$ soft-cap gradient influence $w_t = \max\!\big(w_{\min},\, \sigma\!\big(\frac{\tau - \text{NLL}_t + \kappa H(p_\theta)}{s}\big)\big)$ (activated only in late pretraining after `val_bpb < 0.90`, with $w_{\min} \approx 0.25$ so truly novel counterexamples can still eventually override a false prior if attested repeatedly, while isolated typos/1-hop forum mistakes cannot!).
  2. **Formulation 4B — Zero-Replay `Pass-1` (Shallow) vs. `Pass-2` (Deep Picard) Depth-Disagreement Filter (Unique to Our `Looped K* = 2` Architecture!)**:
     - Instead of waiting `10,000` steps to re-evaluate a document, our `Looped K* = 2` `CausalTransformer` (`16L → 30L_eff`) **computes both a shallow 1-hop representation $h^{(1)}$ (end of Pass 1) and a deep 2-hop representation $h^{(2)}$ (end of Pass 2) in the exact same forward pass**!
     - Projecting detached $h^{(1)}$ through `coda + final_norm + lm_head` on candidate high-surprise tokens gives an instantaneous **depth-refinement score** $\Delta\mathcal{L}_{\text{depth}}(y_t) = \mathcal{L}^{(2)}(y_t) - \mathcal{L}^{(1)}(y_t)$:
       - If **thinking deeper (`Pass 1 → Pass 2`) makes the corpus token LESS plausible** ($\Delta\mathcal{L}_{\text{depth}}(y_t) > +\delta$ while $H(p^{(2)}) < H_0$, e.g. Pass 1 guessed `"Saturday"` and Pass 2 deduced `"Sunday"`, yet the web author wrote `"Saturday"`!), downweight that token's gradient!
       - If **thinking deeper (`Pass 1 → Pass 2`) makes the corpus token MORE plausible** ($\Delta\mathcal{L}_{\text{depth}}(y_t) < 0$), keep `100%` weight!
     - Zero scoreboard table, zero replay, zero confirmation bias against unlearned rare facts, and testable in a clean `10,000`-step RTX 4090 branch probe off `PR-70/latest.pt` (`60k → 70k` vs. `PR-76`'s `60k → 70k` control!).
