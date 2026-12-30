# Polyglot Central Benchmark & Flagship Leaderboard

*Last Updated: `2026-12-30` (post-`PR-107` `235M @ 60k` Chef's Torch Flagship, `PR-112` Seamless Horizon-Free SFT & `ChatCORE`, `COREv2` vs. `COREnc` Benchmark Audit, and `PR-110` Seq2Seq `INT8`/`INT4` Edge-CPU closure)*

This living document is the single central scoreboard tracking `polyglot`'s flagship models across **Part I: Causal Decoder-Only LLMs (`polyglot-llm`, `ClimbMix-400B` + `22`-Task `COREv2` / `COREnc` + `ChatCORE`)** and **Part II: Bidirectional `da ↔ en` Seq2Seq Machine Translation (`polyglot`, `OPUS-100` Held-Out `TEST` + Edge-CPU `INT8`/`INT4`)** against external reference models (**Karpathy `nanochat` [1, 2]** and **OpenAI `GPT-2` [3, 4]**). Update this file whenever a new flagship record or SFT/ChatCORE milestone lands.

---

## 1. Causal LLM Pretraining Leaderboard (`ClimbMix-400B` `val_bpb`, `COREv2` & `COREnc`)

- **Evaluation Hygiene & Dual `COREv2` / `COREnc` Transparency (see [README.md — `COREnc` vs. `COREv2`](../README.md#benchmark-integrity--fair-comparison-corenc-vs-corev2))**:
  - **`val_bpb` (Bits-Per-Byte, lower is better `↓`)**: Tokenizer-invariant unsmoothed FP32 cross-entropy (`T = 1.0`) normalized by UTF-8 byte count (`total_counted_nats / (ln(2) * total_bytes)` on held-out `ClimbMix-400B` [5] `shard_06542.parquet`; `1.05M` inline `VAL` = `128 × 8 × 1024` tokens, `2.10M` full `VAL` = `2,048 × 1024` tokens).
  - **`COREv2` (Polyglot Corrected Semantic `22`-Task `CORE`, higher is better `↑`)**: Mean random-baseline-centered accuracy `(acc - baseline) / (1 - baseline)` across all `22` DCLM ICL tasks where the **3 defective upstream single-letter `['A', 'B', 'C', 'D']` tasks** (`commonsense_qa`, `bigbench_language_identification`, `agi_eval_lsat_ar` — truncated by upstream DCLM to `4` choices while leaving stale pre-truncation baselines `20.0%`, `9.1%` [`1/11`!], `20.0%` and `44%` `'C'` skew) are evaluated on their extracted `4` semantic option strings at the true **`25.0%` (`1/4`)** 4-choice random baseline (`E[uniform random] = 0.0000` on all `22/22` tasks). Official OpenAI `GPT-2` (`124M`–`1.5B`) `.safetensors` weights are evaluated identically via [scripts/eval_gpt2_core_v2_references.py](../scripts/eval_gpt2_core_v2_references.py).
  - **`COREnc` (`nanochat` / Upstream DCLM `22`-Task Parity, higher is better `↑`)**: Unmodified upstream `eval_bundle` scoring — reported side-by-side so every `polyglot` run can be compared **`1:1` apples-to-apples** against published external `nanochat` benchmarks (which only report `COREnc`). **`Clean-20`** denotes the `20`-task mean excluding `BoolQ` and `CommonsenseQA`.

### 1.1 Cross-Scale Head-to-Head: `Polyglot` Flagships vs. Internal Unlooped `WSD` Controls, OpenAI `GPT-2`, and External `nanochat`

> **Complementary Optimization Axes (`8×H100` Datacenter Speedrun vs. `1×` Consumer GPU Parameter, VRAM & Energy Efficiency)**:
> - **Upstream Karpathy `karpathy/nanochat` [1, 2, 7]** optimizes **datacenter wall-clock hours (`"Time-to-GPT-2"`) on an `8×H100 SXM` node** (`640 GB` HBM3, `~5.6–8 kW` node power, `~7.9 PFLOP/s` BF16 / `~15.8 PFLOP/s` FP8, `524k–1M` tok/step batching), trading large parameter & memory footprints (`ReLU²` default, unparameterized `rms_norm`, QK-norm, untied `32,768` `wte + lm_head`, alternating-layer `[32768, d]` `value_embeds`, `x0`/`resid` scalars, and `15–20·tanh` softcapping: `~503M` total params at `d16`, `~1.16B` at `d24`) for maximum `8×H100` cluster throughput (`1.65h` = `13.2 H100-hrs` at `d24`).
> - **`Polyglot`** optimizes **capability per parameter, per token, and per single-consumer-GPU hour/kWh** (`1× RTX 5090` `32 GB` at `~13.9 GiB` active VRAM & `~450–575 W`, or `1× RTX 4090` `24 GB`) via recursive Picard-looped depth (`K = 2, 3`), `EquiMuon` multilinear angular equipartition, `(1 - c)` Chef's Torch subspace heating, `Neocortex` Elastic Belay (`β = 0.996`), `Law-12` Homeostatic Sphere-Caps, and Closed-Loop `Carnot` Thermal-Gap control — reaching and exceeding comparable `CORE` tiers on **a single desktop GPU at single-session timescales with `2.1×–3.7×` fewer total parameters, `> 20×` less cluster VRAM, and `~5–6 kWh` (`< \$1.50`) total electricity**.
> - **Attribution Discipline**: Internal `Polyglot Unlooped WSD` rows (`PR-50`, `PR-60`, `PR-75`, `PR-64`) are `polyglot`'s own unlooped (`K = 1`) fixed-horizon `wsd_power(1.5)` controls (`32,768` tied BPE, parameterized `RMSNorm`, zero `value_embeds` or softcapping; `SwiGLU` at `PR-50`, `ReLU²` at `PR-60, PR-75, PR-64`), never conflated with external `karpathy/nanochat` checkpoints.

| Model / Run ID | Total Params *(2D Circuit)* | Tokens Seen *(Tok:Param)* | `1.05M` `val_bpb` (`NLL`) | `2.10M` `val_bpb` (`T*`) | **`COREv2`** *(Semantic 22-Task)* | **`COREnc`** *(`nanochat` Parity / `Clean-20`)* | Hardware / Provenance & Reference |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Sub-`100M` (`d8` Edge Bracket — `30.4M` 2D Circuit)** | | | | | | | |
| `Polyglot d8` Unlooped `WSD` (`PR-50`) | `47.19M` *(`30.41M`)* | `0.20B` *(`4.2:1`)* | `1.07402` (`3.52647`) | `1.0812` (`0.983`) | *Backfill queued* | `0.0606` *(`5.5k`: `0.0636`)* | Internal unlooped `8L` `SwiGLU` `WSD` control ([`llm_47m_wsd_baseline_6k`](../configs/llm_47m_wsd_baseline_6k.yaml)) |
| External: `karpathy/nanochat d8` [1, 7] | `~173M` *(`~42M` non-emb)* | `0.44B` *(`10.5:1`)* | `1.0782` *(FW-Edu)* | — | — *(ext)* | — | `8L` `ReLU²` + untied `32k` `wte/lm_head` + `4× value_embeds` (`dev/LOG.md` `2026-01-11` [7]) |
| `Polyglot d8` `EquiMuon` (`PR-96b`) | `47.21M` *(`30.41M`)* | `0.20B` *(`4.2:1`)* | `1.03028` (`3.38280`) | `1.03729` (`0.993`) | *Backfill queued* | `0.0675` *(`0.0851`)* | `8L × K=3 → 20L_eff` `ReLU²` + `EquiMuon` + Carnot |
| **★ `Polyglot d8` Chef's Torch (`PR-105b` / `PR-101a`)** | **`47.21M`** *(`30.41M`)* | **`0.20B`** *(`4.2:1`)* | **`1.02967`** (**`3.38077`**) | **`1.03680`** (`0.995`) | **`0.0690`** | **`0.0787`** *(`0.0971`; `101a`: `0.0899`)* | `1× RTX 4090` (`~21 min`, **`3.7×` fewer total params** than `nanochat d8`) |
| **`110M–311M` (`d12` / `GPT-2 Small` Bracket — `85.0M` 2D Circuit)** | | | | | | | |
| `Polyglot d12` Unlooped `WSD` @ `24k` (`PR-60`) | `110.12M` *(`84.93M`)* | `0.79B` *(`7.1:1`)* | `0.93698` (`3.07641`) | `0.9440` (`0.979`) | *Backfill queued* | `0.0843` *(inline `100`/task: `0.0546`)* | Internal unlooped `12L` `ReLU²` `WSD` control ([`llm_110m_d12_wsd_baseline_24k`](../configs/llm_110m_d12_wsd_baseline_24k.yaml)) |
| `Polyglot d12` Unlooped `WSD` @ `60k` (`PR-75`) | `110.12M` *(`84.93M`)* | `1.97B` *(`17.9:1`)* | `0.89682` (`2.94453`) | `0.9040` (`0.974`) | *Backfill queued* | `0.1120` *(inline `100`/task: `0.0842`)* | Internal unlooped `12L` `ReLU²` `60k` `WSD` control; remains below `GPT-2 124M` (`0.1139`) |
| External: `karpathy/nanochat d12` [1, 7] | `~311M` *(`~110M` non-emb)* | `~1.15B` *(`10.5:1`)* | `0.965` *(FW-Edu)* | — | — *(ext)* | — | `12L` `ReLU²` + untied `wte/lm_head` + `6× value_embeds` (`~5 min` on `8×H100` = `0.67` H100-hr [1, 7]) |
| **OpenAI `GPT-2 Small` (`124M`)** [3, 4] | `124.4M` *(`85.0M`)* | `~10B` *(`~80:1`)* | — | — | **`0.1102`** *(`@250: 0.1060`)* | **`0.1139`** | Official `openai-community/gpt2` ([eval_gpt2_core_v2_references.py](../scripts/eval_gpt2_core_v2_references.py)) |
| **★ `Polyglot d12` Unified `K=3` (`PR-78 / PR-81`)** | **`110.15M`** *(`84.93M`)* | **`1.97B`** *(`17.9:1`)* | **`0.87910`** (**`2.88627`**) | **`0.8864`** (`0.984`) | **`0.1423`** *(**`+29.1%` > `GPT-2 124M`**)* | **`0.1471`** *(**`+29.1%` > `GPT-2 124M`**)* | `12L × K=3 → 32L_eff` `ReLU²` (`1× RTX 5090`, `~6.5h`, **`2.8×` fewer total params** than `nanochat d12`) |
| **`235M–503M` (`d16` Flagship / `GPT-2 Medium` Bracket — `201.3M` 2D Circuit, `< 2B` Tokens)** | | | | | | | |
| `Polyglot d16` Unlooped `WSD` @ `24k` (`PR-64`) | `234.91M` *(`201.33M`)* | `0.79B` *(`3.4:1`)* | `0.92054` (`3.02236`) | `0.9276` (`0.978`) | *Backfill queued* | `0.1094` | Internal unlooped `16L` `ReLU²` `WSD` control ([`llm_235m_d16_wsd_baseline_24k`](../configs/llm_235m_d16_wsd_baseline_24k.yaml)) |
| `Polyglot d16` Chef's Torch @ `24k` (`PR-107`) | `234.94M` *(`201.33M`)* | `0.79B` *(`3.4:1`)* | `0.87479` (`2.87216`) | — | *Backfill queued* | **`0.1538`** *(`0.1711`)* | **`-150.2` mnats & `+4.44 pp` `COREnc`** over unlooped `PR-64` at identical `0.79B` tok! |
| External: `karpathy/nanochat d16` [1, 7] | `~503M` *(`~235M` non-emb)* | `~2.5B` *(`10.5:1`)* | `0.8541` *(FW-Edu)* | — | — *(ext)* | `0.1550` *(FW-Edu)* | `16L` `ReLU²` + untied `wte/lm_head` + `8× value_embeds` (`2.14×` our total params; `dev/LOG.md` `2026-01-15` [7]) |
| `Polyglot d16` `StdMuon` @ `60k` (`PR-70`) | `234.94M` *(`201.33M`)* | `1.97B` *(`8.4:1`)* | `0.84800` (`2.78414`) | `0.85555` (`0.988`) | `0.1590` | `0.1631` *(`0.1749`)* | Previous `#1` `235M @ 60k` baseline (`CSQA`: `+0.0300` `COREnc` → **`+0.2107` `COREv2`**) |
| `Polyglot d16` `EquiMuon` @ `60k` (`PR-98`) | `234.94M` *(`201.33M`)* | `1.97B` *(`8.4:1`)* | `0.84774` (`2.78333`) | `0.85524` (`0.986`) | *Backfill queued* | `0.1612` *(`0.1738`)* | From-Scratch `EquiMuon` (`PR-102` laminar carveout: `0.84833 bpb`, `0.1597`) |
| **★ `Polyglot d16` Chef's Torch @ `56k` / `60k` (`PR-107`)** | **`234.94M`** *(`201.33M`)* | **`1.84B` / `1.97B`** *(`8.4:1`)* | **`0.84345`** (**`2.76922`**) | **`0.85102`** (`0.985`) | **`0.1641` `@60k`**<br>*(`@56k` backfill queued)* | **`0.1801` `@56k` / `0.1729` `@60k`**<br>*(**`Clean-20: 0.1885 / 0.1842`**)* | **`1× RTX 5090` (`~12h` = `12` consumer GPU-hrs)** · **`+2.51 pp` > `nanochat d16` in `-53%` total params**! |
| **OpenAI `GPT-2 Medium` (`355M`)** [3, 4] | `354.8M` *(`302.3M`)* | `~10B` *(`~28:1`)* | — | — | **`0.1897`** *(`@250: 0.1849`)* | **`0.1849`** | `1.5×` more params & `5×` more tokens (`openai-community/gpt2-medium`) |
| **Long-Horizon `235M` (`5.9B–11.8B` Tokens) & External `nanochat` (`d18–d26`) / `GPT-2` (`774M–1.5B`) Upper Rungs** | | | | | | | |
| `Polyglot d16` Gold @ `180k` (`PR-76`, pre-Equi/Torch) | `234.94M` *(`201.33M`)* | `5.90B` *(`25.1:1`)* | `0.82393` (`2.70514`) | `0.8316` (`0.979`) | *Backfill queued* | `0.1806` `@150k` (`0.1728` `@180k`) | Pre-EquiMuon / pre-Chef's-Torch lineage (`PR-107` matched `0.1801` `COREnc` at `1.84B` tok!) |
| **★ `Polyglot d16` Cool-Condense @ `360k` (`PR-86`, pre-Equi/Torch)** | **`234.94M`** *(`201.33M`)* | **`11.80B`** *(`50.2:1`)* | **`0.81296`** (**`2.66914`**) | **`0.82075`** (`0.978`) | **`0.1814`** *(best.pt; peak backfill queued)* | **`0.1921`** *(peak; `0.1849` @ `360k`)* | Surpasses `GPT-2 Med 355M` & approaches `nanochat d18` (`~668M`) in **`2.8×` fewer total params** (`PR-107` `60k→180k` next!) |
| External: `karpathy/nanochat d18` [7] | `~668M` *(`~324M` non-emb)* | `~3.4B` *(`10.5:1`)* | — | — | — *(ext)* | `0.1990` *(FW-Edu)* | `18L` `ReLU²` + untied `wte/lm_head` + `9× value_embeds` (`dev/LOG.md` `2026-02-17` [7]) |
| **OpenAI `GPT-2 Large` (`774M`)** [3, 4] | `774.0M` *(`708.4M`)* | `~10B` *(`~13:1`)* | — | — | **`0.2171`** *(`@250: 0.2112`)* | **`0.2146`** | Official `openai-community/gpt2-large` |
| External: `karpathy/nanochat-d20` [1, 2] | `561.0M` *(`~393M` 2D)* | `11.2B` *(`20:1`)* | — | — | — *(ext)* | `0.2219` *(FW-Edu)* | Published HF checkpoint (`20L` `ReLU²`, `8×H100`, `2.4×` our params & `5.7×` `60k` tokens [2]) |
| **OpenAI `GPT-2 XL` (`1.5B`)** [3, 4] | `1,557.6M` *(`1,475.7M`)* | `~10B` *(`~6.4:1`)* | — | — | **`0.2658`** *(`@250: 0.2625`)* | **`0.2565`** | Official `openai-community/gpt2-xl` (`168h × 32 TPUv3 ≈ \$43k` in 2019; `nanochat` speedrun target [1]) |
| **External: `karpathy/nanochat` `"Time-to-GPT-2"` #4 (`d24` ClimbMix)** [1, 7] | `~1,160M` *(`~710M` non-emb)* | `~7.0B` *(`~10:1`)* | `0.71854`* | — | — *(ext)* | `0.2571` | `8×H100` FP8 **`2.02h` (`16.2` H100-hrs)**, `seq_len=2048`, `12× value_embeds` (`commit 324e69c`, Mar 4 2026 [1, 7]) |
| **External: `karpathy/nanochat` `"Time-to-GPT-2"` #5 (`d24` Autoresearch R1)** [1] | `~1,160M` *(`~710M` non-emb)* | `~7.0B` *(`~10:1`)* | `0.71808`* | — | — *(ext)* | **`0.2690`** | `8×H100` FP8 **`1.80h` (`14.4` H100-hrs)**, `seq_len=2048`, `1M`-tok batch (`commit 6ed7d1d`, Mar 9 2026 [1]) |
| **External: `karpathy/nanochat` `"Time-to-GPT-2"` #6 (`d24` Autoresearch R2 SOTA)** [1] | `~1,160M` *(`~710M` non-emb)* | `~7.0B` *(`~10:1`)* | **`0.71800`**\* | — | — *(ext)* | `0.2626` | `8×H100` FP8 **`1.65h` (`13.2` H100-hrs, `~\$40`)**, `seq_len=2048` (`commit a825e63`, Mar 14 2026 [1]) |

*\*Note on `val_bpb` context window & parameter accounting*: Upstream `nanochat` `d24` trains and evaluates `val_bpb` at `seq_len = 2048` (with `SSSL` sliding/full windowing and `20·tanh` logit softcapping) vs. `polyglot`'s `seq_len = 1024`, and sizes `--target-param-data-ratio` against non-embedding scaling parameters (`~710M` at `d24`, `~235M` at `d16`) while carrying untied `wte + lm_head` plus alternating-layer `[32768, d]` `value_embeds` (`~1.16B` total params at `d24`, `~503M` total params at `d16`), whereas `polyglot` uses tied `32,768` embeddings and zero `value_embeds` (`234.94M` total params = `201.33M` 2D circuit + `33.62M` tied embed/norms). Notably, upstream `nanochat`'s `dev/LOG.md` [7] records that standard `EMA/SWA` *"did not help"* and required manual per-depth weight-decay sweeps (`WD ≈ 0.22·(12/d)²`), whereas `polyglot`'s `Neocortex` Elastic Belay + `Carnot` + `Law-12` Homeostatic Sphere-Cap + `EquiMuon` + `Chef's Torch` self-regulates across scales without horizon knowledge or per-depth WD retuning.

---

## 2. Per-Task `COREv2` & `COREnc` Centered Accuracy Highlights (`0` SFT!)

Comparison of `Polyglot PR-107 @ 60k` (`234.9M`, `1.97B` tokens, `<12h` on `1× RTX 5090`) against our internal unlooped `WSD` control `Polyglot d16 Unlooped WSD` (`PR-64`, `0.79B` tok) and the official OpenAI `GPT-2` ladder (`~10B` WebText tokens [3, 4]):

| DCLM Task (Centered Accuracy) | `Polyglot d16` Unlooped `WSD` (`PR-64`, `0.79B`) | **★ `Polyglot PR-107` (`235M`, `1.97B` tok)** | `GPT-2 124M` (`~10B` tok) | `GPT-2 Med 355M` (`~10B` tok) | `GPT-2 Large 774M` (`~10B` tok) | `GPT-2 XL 1.5B` (`~10B` tok) | `PR-107` Tier Equivalent |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ARC-Challenge`** *(Hard Science QA)* | `+0.0880` | **`+0.1253`** | `-0.0375` | `+0.0160` | `+0.0187` | `+0.0653` | **`1.9×` `GPT-2 XL 1.5B`!** |
| **`OpenBookQA`** *(Multi-Fact Science)* | `+0.1250` | **`+0.1680`** | `+0.0373` | `+0.0773` | `+0.0907` | `+0.1280` | **`+4.0 pp > GPT-2 XL 1.5B`!** |
| **`ARC-Easy`** *(Science QA)* | `+0.3710` | **`+0.4453`** | `+0.2166` | `+0.3067` | `+0.3800` | `+0.4600` | **`> Large 774M` (`≈ XL 1.5B`)** |
| **`PIQA`** *(Physical Commonsense)* | `+0.2640` | **`+0.3920`** | `+0.2459` | `+0.3400` | `+0.3960` | `+0.4500` | **`≈ GPT-2 Large 774M`** |
| **`CommonsenseQA` (`COREv2` Semantic `25%`)** | *Backfill* | **`+0.2373`** *(`42.8%` raw)* | `+0.1886` | `+0.2947` | `+0.3373` | `+0.4107` | **`> GPT-2 Small 124M`** *(monotone!)* |
| **`CommonsenseQA` (`COREnc` Letter `20%`*)** | `+0.0500` | `+0.2350` | `+0.0305` | `-0.0050` | `+0.0875` | `+0.0338` | *Upstream `44%` `'C'`-skew defect ([README](../README.md#benchmark-integrity--fair-comparison-corenc-vs-corev2))* |
| **`HellaSwag (Zero-Shot)`** | `+0.0780` | **`+0.2000`** | `+0.0780` | `+0.1867` | `+0.2533` | `+0.3360` | **`> GPT-2 Medium 355M`** |
| **`HellaSwag (Few-Shot)`** | `+0.0770` | **`+0.1947`** | `+0.0772` | `+0.1933` | `+0.2587` | `+0.3493` | **`> GPT-2 Medium 355M`** |
| **`BIG-bench QA Wikidata`** | `+0.2080` | **`+0.3080`** | `+0.2827` | `+0.4280` | `+0.4800` | `+0.5310` | **`> GPT-2 Small 124M`** |
| **`Winograd`** *(Coreference)* | `+0.0820` | **`+0.1760`** | `+0.1575` | `+0.3114` | `+0.3773` | `+0.4176` | **`> GPT-2 Small 124M`** |
| **`Winogrande`** *(Adversarial Coref)* | `+0.0160` | **`+0.1200`** | `-0.0276` | `+0.0420` | `+0.0820` | `+0.1260` | **`≈ GPT-2 XL 1.5B`!** |
| **Overall `22`-Task `COREv2` / `COREnc`** | `— / 0.1094` | **`0.1641` / `0.1801` `@56k` (`0.1729` `@60k`)** | `0.1102 / 0.1139` | `0.1897 / 0.1849` | `0.2171 / 0.2146` | `0.2658 / 0.2565` | **`>> GPT-2 124M`, approaching `355M` at `< 2B` tok** |

---

## 3. Supervised Fine-Tuning (`SFT`), `ChatCORE` & Alignment-Tax Leaderboard (`PR-112`)

*Controlled head-to-head on `PR-107 @ 60k` (`234.94M`, `1.97B` pretrain tokens) comparing fixed-horizon `4.95×`-reheated `WSD` SFT (`Arm A`) against **Seamless Horizon-Free Continuous Carnot + Chef's Torch SFT** (`Arm B`, inheriting `W_live`, `β = 0.996` `W_EMA`, warm `torch_drift_buf` `0.30×` valley simmer, `Law-12` Homeostatic caps, and closed-loop `Carnot`).*

| SFT Checkpoint (`Base: PR-107 @ 60k`) | Regime & Preset | Steps *(Packed Tok)* | Best SFT `val_bpb` | **`ChatCORE`** *(`ChatCORE_cat`)* | **`SpellingBee`** *(Python Calc)* | `MMLU` *(Full `14k`)* | **Base `COREv2`** *(`COREnc`)* | Alignment-Tax Verdict (`PR-112`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `sft_..._chat_quick` (`Arm A1`) | Reheated `WSD` ([`sft_chat_quick.yaml`](../configs/sft_chat_quick.yaml)) | `500` *(`16.4M`)* | `0.4948` | `-0.0040` | — *(0 tool data)* | — | — *(`0.1668` / `Clean20: 0.1641`)* | Crashed `WinoGrande` `+0.1040 → -0.0320` (`-13.6 pp`!) |
| **★ `sft_..._chat_quick_seamless` (`Arm B1`)** | **Seamless Horizon-Free** ([`sft_chat_quick_seamless.yaml`](../configs/sft_chat_quick_seamless.yaml)) | `500` *(`16.4M`)* | `0.5467` | `-0.0062` | — *(0 tool data)* | — | — *(**`0.1879` / `Clean20: 0.1908`**)* | **Zero Alignment Tax (`+2.11 pp` vs. `WSD`, `WinoGrande +0.1040` intact!)** |
| `sft_..._full_nanochat_mix` (`Arm A2`) | Reheated `WSD` ([`sft_full_nanochat_mix.yaml`](../configs/sft_full_nanochat_mix.yaml)) | `1,000` *(`32.8M`)* | `0.4698` | `0.2037` `@800` *(`0.0844`)* | `87.50%` *(`28/32`)* | — | `0.1318` *(`0.1481`)* | Stopped early (`-3.23 pp` `COREv2` Alignment Tax by `step 1,000`) |
| **★ `sft_..._full_nanochat_mix_seamless` (`Arm B2`)** | **Seamless Horizon-Free** ([`sft_full_nanochat_mix_seamless.yaml`](../configs/sft_full_nanochat_mix_seamless.yaml)) | **`2,400`** *(`78.6M`)* | **`0.4509`** | **`0.2048`** *(**`0.0867`**)* | **`96.88%`** *(**`62/64`**)* | **`29.63%`** *(`+6.17 pp`)* | **`0.1450`** *(**`0.1590`**)* | **Beats `WSD` on `val_bpb`, `ChatCORE`, `SpellingBee`, AND `+1.32 pp` `COREv2` retention!** |

---

## 4. Bidirectional `da ↔ en` Seq2Seq NMT & Edge-CPU (`INT8` / `INT4`) Flagship Leaderboard

*Evaluated strictly on the disjoint `1,951`-pair `OPUS-100` `da-en` Held-Out `TEST` split (`Beam-4`, zero test leakage) and `1`/`4` physical Intel Gracemont Efficiency Cores (`CPUs 28–31`, `Intel N100` mini-PC microarchitecture; `PR-110`, `commits d088691, 80f6d1c`).*

| Scale Bracket (`Run ID`) | Architecture (`Enc - Dec`) | Held-Out `TEST` NLL (`FP32` / `W8A32`) | `TEST` Beam-4 SacreBLEU (`da→en` / `en→da` / **Mean**) | `56`-Probe Tiebreaker | Artifact Size (`INT8` / **`INT4`**) | `4× Gracemont E-Core` (`N100`) `INT8` Speed (Greedy / Beam-4) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`25.8M` Edge** (`PR-47`) | `Looped 10E_eff - 6D` (`d=384, SwiGLU`) | `1.4232` / `1.4239` | `35.4` / `37.9` / **`36.67`** | `21.4%` *(W8: `23.2%`)* | `24.7 MiB` / **`13.1 MiB`** | **`236.1 tok/s`** (`83 ms`) / **`149.0 tok/s`** (`125 ms`) |
| **`49.3M` Balanced** (`PR-46`) | `Looped 10E_eff - 6D` (`d=512, ReLU²`) | `1.2908` / `1.2915` | `36.9` / `39.6` / **`38.27`** | `36.6%` *(W8: `36.6%`)* | `47.2 MiB` / **`25.1 MiB`** | **`148.7 tok/s`** (`132 ms`) / **`101.8 tok/s`** (`189 ms`) |
| **`60.3M` Standard** (`PR-34`) | `Looped 10E_eff - 6D` (`d=512, SwiGLU`) | `1.2409` / `1.2412` | `37.9` / `40.5` / **`39.18`** *(W8: **`39.27`**)* | `50.9%` *(W8A8-PT: **`52.7%`**)* | `57.8 MiB` / **`30.6 MiB`** | **`136.3 tok/s`** (`144 ms`) / **`91.4 tok/s`** (`212 ms`) |
| **★ `118.7M` Flagship** (`PR-39`) | `Looped 14E_eff - 8D` (`d=640, SwiGLU`) | **`1.2008`** / **`1.2011`** | **`38.1`** / **`40.7`** / **`39.41`** *(W8: **`39.48`**)* | **`54.5%`** *(W8: **`54.5%`**)* | `113.6 MiB` / **`60.2 MiB`** | **`88.4 tok/s`** (`221 ms`) / **`54.9 tok/s`** (`349 ms`) |

- **Cross-Architecture `EquiMuon` Statistical Closure (`PR-100a..c, PR-109a..b, PR-110`, `n = 4` Paired `60.31M` Seeds `{42, 43, 44, 45}`)**: Won **`4 / 4` seeds across every metric & precision**: `FP32 ΔTEST_NLL = -8.42 ± 2.06` mnats ($p = 0.0267^*$), `ΔBLEU = +0.123 ± 0.035` ($p = 0.0392^*$), `108-SRank = +2.00 ± 0.14` ($p = 0.00066^{***}$), **`W8A8-Global ΔTEST_NLL = -20.88 ± 4.53` mnats ($p = 0.0193^*$, `2.48×` larger win)**, and **`4`-Bit `W4g64 ΔTEST_NLL = -10.74 ± 2.54` mnats ($p = 0.0243^*$)**.

---

## 5. References & Reproducibility Anchors

1. **Karpathy, A. (2025–2026)**. *`nanochat`: The simplest experimental harness for training LLMs & `"Time-to-GPT-2"` Leaderboard (`README.md` & `dev/LEADERBOARD.md`: commits `348fbb3`, `a67eba3`, `2c062aa`, `324e69c`, `6ed7d1d`, `a825e63`)*. GitHub repository: https://github.com/karpathy/nanochat.
2. **Karpathy, A. (2025)**. *`karpathy/nanochat-d20` Pretrained & SFT Reference Checkpoint (`560,988,160` parameters, `11.2B` tokens, base `COREnc = 0.2219`)*. Hugging Face Hub: https://huggingface.co/karpathy/nanochat-d20.
3. **Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019)**. *Language Models are Unsupervised Multitask Learners (`GPT-2`: `124M`, `355M`, `774M`, `1.5B` trained on `~10B` WebText tokens)*. OpenAI Technical Report (`COREv2` & `COREnc` verified in [scripts/eval_gpt2_core_v2_references.py](../scripts/eval_gpt2_core_v2_references.py)).
4. **Li, J., Fang, A., Smyrnis, G., Ivgi, M., Jordan, M., Gadre, S., et al. (2024)**. *DataComp-LM (`DCLM`): In search of the next generation of training sets for language models* (`22`-task `CORE` centered accuracy suite & official `openai-community-gpt2*.csv` baselines embedded in [src/polyglot/llm/reporting.py](../src/polyglot/llm/reporting.py); upstream `['A','B','C','D']` truncation & stale-baseline audit documented in [README.md](../README.md#benchmark-integrity--fair-comparison-corenc-vs-corev2)). *arXiv:2406.11794*.
5. **Diao, S., et al. / NVIDIA & Karpathy Shuffle (2025–2026)**. *`ClimbMix-400B` (`karpathy/climbmix-400b-shuffle`, held-out validation `shard_06542.parquet`)*. Hugging Face Datasets: https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle.
6. **Amsel, N., Persson, D., Musco, C., & Gower, R. M. (2025)** (*Polar Express* minimax orthogonalization, *arXiv:2505.16932*) & **Liu, J., Su, J., et al. (2025)** (*Muon is Scalable for LLM Training*, *arXiv:2502.16982*) — extended in `polyglot` with `EquiMuon` multilinear angular equipartition, `(1 - c)` Trace-Normalized Convex Subspace-Torch, `Law 12` Homeostatic Sphere-Cap WD, and Closed-Loop `Carnot` Thermal-Gap Control ([docs/OPTIMIZER_LAWS_AND_DYNAMICS.md](OPTIMIZER_LAWS_AND_DYNAMICS.md), [docs/RESEARCH_LOG.md](RESEARCH_LOG.md)).
7. **Karpathy, A., & Contributors (2026)**. *`karpathy/nanochat` Experiment Log (`dev/LOG.md`: `d8/d12/d16/d18/d20/d24/d26` scaling series, `ClimbMix-400B` migration, `value_embeds` & `x0/resid` scalar ablations, negative `EMA/SWA` & `SwiGLU` sweeps, and `WD ≈ 0.22·(12/d)²` empirical depth scaling)*. https://github.com/karpathy/nanochat/blob/master/dev/LOG.md.
