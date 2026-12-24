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
