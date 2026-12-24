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
  - **Variant 1B (`PR-18`, `60.31M`, `d_ff = 2688`)**: `60k VAL NLL = 1.3974` (`CONFIRMED` inside `[1.386, 1.399]`, `+0.0088` nats vs. `60.31M` `SwiGLU` `1.3886`), `TEST = 1.3792` (`NLL(T*) = 1.3737`), `TEST B4 = 36.53 / 36.38`, **56-probe Tiebreaker = `20.5%` (exact tie with `SwiGLU`, `+4.0 pp` higher on `COMMON/ATTESTED` Reasoning `27.0%` vs. `23.0%`!)**.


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
