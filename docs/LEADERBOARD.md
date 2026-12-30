# Polyglot Central Benchmark & Flagship Leaderboard

*Last Updated: `2026-12-30` (`commit 9512a89` — post-`PR-107` `235M @ 60k` Chef's Torch Flagship & `PR-110` Seq2Seq `INT8`/`INT4` Edge-CPU closure)*

This living document is the single central scoreboard tracking `polyglot`'s flagship models across **Part I: Causal Decoder-Only LLMs (`polyglot-llm`, `ClimbMix-400B` + `22`-Task DCLM `CORE` + `ChatCORE`)** and **Part II: Bidirectional `da ↔ en` Seq2Seq Machine Translation (`polyglot`, `OPUS-100` Held-Out `TEST` + Edge-CPU `INT8`/`INT4`)** against external reference models (**Karpathy `nanochat` [1, 2]** and **OpenAI `GPT-2` [3, 4]**). Update this file whenever a new flagship record or SFT/ChatCORE milestone lands.

---

## 1. Causal LLM Pretraining Leaderboard (`ClimbMix-400B` `val_bpb` & DCLM `22`-Task `CORE`)

- **Evaluation Hygiene**:
  - **`val_bpb` (Bits-Per-Byte, lower is better `↓`)**: Tokenizer-invariant unsmoothed FP32 cross-entropy (`T = 1.0`) normalized by UTF-8 byte count (`total_counted_nats / (ln(2) * total_bytes)` on held-out `ClimbMix-400B` [5] `shard_06542.parquet`; `1.05M` inline `VAL` = `128 × 8 × 1024` tokens, `2.10M` full `VAL` = `2,048 × 1024` tokens).
  - **DCLM `22`-Task `CORE` (Centered Accuracy, higher is better `↑`)**: Mean random-baseline-centered accuracy `(acc - baseline) / (1 - baseline)` across the official `22`-task DCLM In-Context Learning suite [4] (`0.0000` = random guessing, `1.0000` = perfect). **`Clean-20`** excludes `BoolQ` (chance-AUC `62%-Yes` threshold artifact below `~1B` scale) and `CommonsenseQA` (`44%` `'C'` gold skew + stale `20%` `1/5` baseline in upstream DCLM `eval_bundle`; see [OPTIMIZER_LAWS_AND_DYNAMICS.md](OPTIMIZER_LAWS_AND_DYNAMICS.md)).

### 1.1 Cross-Scale Head-to-Head vs. `nanochat` (`WSD` & Upstream `speedrun.sh`) and OpenAI `GPT-2`

| Model / Run ID | Total Params *(2D Circuit)* | Tokens Seen *(Tok:Param)* | `1.05M` `val_bpb` (`NLL`) | `2.10M` `val_bpb` (`T*`) | **22-Task `CORE`** *(`Clean-20`)* | Hardware / Provenance & Reference |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Sub-`100M` (`d8` Edge Bracket)** | | | | | | |
| `nanochat d8` `WSD` (`PR-53`) | `47.21M` *(`30.41M`)* | `0.20B` *(`4.2:1`)* | `1.07402` (`3.52647`) | — | `0.0606` | Unlooped `8L` `SwiGLU` `WSD` baseline ([`llm_47m_wsd_baseline_6k`](../configs/llm_47m_wsd_baseline_6k.yaml)) |
| `Polyglot d8` `EquiMuon` (`PR-96b`) | `47.21M` *(`30.41M`)* | `0.20B` *(`4.2:1`)* | `1.03028` (`3.38280`) | `1.03729` (`0.993`) | `0.0675` *(`0.0851`)* | `8L × K=3 → 20L_eff` `ReLU²` + `EquiMuon` + Carnot |
| **★ `Polyglot d8` Chef's Torch (`PR-105b` / `PR-101a`)** | **`47.21M`** *(`30.41M`)* | **`0.20B`** *(`4.2:1`)* | **`1.02967`** (**`3.38077`**) | **`1.03680`** (`0.995`) | **`0.0787`** *(`0.0971`)*<br>*(`PR-101a`: **`0.0899`**)* | `1× RTX 4090` (`~21 min`); `n=3` `PR-111` `-1.05 ± 0.32` mnat vs. `EquiMuon` |
| **`110M–190M` (`d12` / `GPT-2 Small` Bracket)** | | | | | | |
| `nanochat d12` `WSD` @ `24k` (`PR-56`) | `110.15M` *(`84.93M`)* | `0.79B` *(`7.1:1`)* | `0.93698` (`3.07641`) | — | `0.0546` *(peak `0.0665`)* | Apples-to-apples unlooped `12L` `WSD` on `ClimbMix-400B` |
| `nanochat d12` `WSD` @ `60k` (`PR-58`) | `110.15M` *(`84.93M`)* | `1.97B` *(`17.9:1`)* | `0.89682` (`2.94453`) | — | `0.0842` *(peak `0.1029`)* | Full Chinchilla horizon; remains below `GPT-2 124M` (`0.1139`) |
| **OpenAI `GPT-2 Small` (`124M`)** [3, 4] | `124.4M` *(`85.0M`)* | `~10B` *(`~80:1`)* | — | — | **`0.1139`** | Official DCLM reference (`openai-community-gpt2.csv` [4]) |
| Upstream `nanochat d12` *(65k untied, `20:1`)* [1] | `~189M` *(`85.0M`)* | `~3.8B` *(`20:1`)* | — | — | `~0.12–0.13` | `65,536` untied vocab (`+101M` embed params), `2×` `60k` tokens [1] |
| **★ `Polyglot d12` Unified `K=3` (`PR-61 / PR-73`)** | **`110.15M`** *(`84.93M`)* | **`1.97B`** *(`17.9:1`)* | **`0.87910`** (**`2.88627`**) | — | **`0.1471`** *(**`+29.1%` > `GPT-2 124M`**)* | `12L × K=3 → 32L_eff` `ReLU²` (`1× RTX 5090`, `~6.5h`); beats `GPT-2 124M` by `step 15k` (`0.49B` tok) |
| **`235M–355M` (`d16` Flagship / `GPT-2 Medium` Bracket — `< 2B` Tokens)** | | | | | | |
| `nanochat d16` `WSD` @ `24k` (`PR-64`) | `234.94M` *(`201.33M`)* | `0.79B` *(`3.4:1`)* | `0.92054` (`3.02236`) | — | `0.1094` | Apples-to-apples unlooped `16L` `WSD` on `ClimbMix-400B` |
| `Polyglot d16` Chef's Torch @ `24k` (`PR-107`) | `234.94M` *(`201.33M`)* | `0.79B` *(`3.4:1`)* | `0.87479` (`2.87216`) | — | **`0.1538`** *(`0.1711`)* | **`-150.2` mnats & `+4.44 pp` `CORE`** over `nanochat d16 WSD` at `0.79B` tok! |
| `Polyglot d16` `StdMuon` @ `60k` (`PR-70`) | `234.94M` *(`201.33M`)* | `1.97B` *(`8.4:1`)* | `0.84800` (`2.78414`) | `0.85555` (`0.988`) | `0.1631` *(`0.1749`)* | Previous `#1` `235M @ 60k` baseline (before `EquiMuon` & Chef's Torch) |
| `Polyglot d16` `EquiMuon` @ `60k` (`PR-98`) | `234.94M` *(`201.33M`)* | `1.97B` *(`8.4:1`)* | `0.84774` (`2.78333`) | `0.85524` (`0.986`) | `0.1612` *(`0.1738`)* | From-Scratch `EquiMuon` (`PR-102` laminar carveout: `0.84833 bpb`, `0.1597`) |
| Upstream `nanochat d16` *(65k untied, `20:1`)* [1] | `~336M` *(`201.3M`)* | **`~6.7B`** *(`20:1`)* | — | — | `~0.17–0.18` *(at `6.7B` tok)* | Needs **`3.4×` more tokens** (`~0.11–0.13` at `<2B` pre-warmdown plateau) [1] |
| **★ `Polyglot d16` Chef's Torch @ `56k` / `60k` (`PR-107`)** | **`234.94M`** *(`201.33M`)* | **`1.84B` / `1.97B`** *(`8.4:1`)* | **`0.84345`** (**`2.76922`**) | **`0.85102`** (`0.985`) | **`0.1801` `@56k` / `0.1729` `@60k`**<br>*(**`Clean-20: 0.1885 / 0.1842`**)* | **`1× RTX 5090` (`~12h`)** · **`-16.05` mnats vs. `PR-102`** · Matches `PR-76 @ 85,000` (`2.79B` tok) **`41.7%` faster**! |
| **OpenAI `GPT-2 Medium` (`355M`)** [3, 4] | `354.8M` *(`302.3M`)* | `~10B` *(`~28:1`)* | — | — | **`0.1849`** | `1.5×` more params & `5×` more tokens (`openai-community-gpt2-medium.csv` [4]) |
| **Long-Horizon `235M` (`5.9B–11.8B` Tokens) & Larger External Reference Tier (`561M–1.5B`)** | | | | | | |
| `Polyglot d16` Gold @ `180k` (`PR-76`, pre-Equi/Torch) | `234.94M` *(`201.33M`)* | `5.90B` *(`25.1:1`)* | `0.82393` (`2.70514`) | — | `0.1806` `@150k` (`0.1728` `@180k`) | Pre-EquiMuon / pre-Chef's-Torch lineage (`PR-107` matched `0.1801` at `1.84B` tok!) |
| **★ `Polyglot d16` Cool-Condense @ `360k` (`PR-86`, pre-Equi/Torch)** | **`234.94M`** *(`201.33M`)* | **`11.80B`** *(`50.2:1`)* | **`0.81296`** (**`2.66914`**) | — | **`0.1921`** *(`> GPT-2 Med 355M`!)* | Pre-EquiMuon / pre-Chef's-Torch `360k` record (`PR-107` `60k→180k` queued next!) |
| **OpenAI `GPT-2 Large` (`774M`)** [3, 4] | `774.0M` *(`708.4M`)* | `~10B` *(`~13:1`)* | — | — | **`0.2146`** | Official DCLM reference (`openai-community-gpt2-large.csv` [4]) |
| **Upstream `nanochat d20` (`speedrun.sh`)** [1, 2] | **`561.0M`** *(`~393M`)* | **`11.2B`** *(`20:1`)* | — | — | **`0.2219`** | Canonical `\$100` `8×H100` `speedrun.sh` model (`2.4×` our params & `5.7×` `60k` tokens) [1, 2] |
| **OpenAI `GPT-2 XL` (`1.5B`)** [3, 4] | `1,557.6M` *(`1,475.7M`)* | `~10B` *(`~6.4:1`)* | — | — | **`0.2565`** | Official DCLM reference (`openai-community-gpt2-xl.csv` [4]; `nanochat d26` speedrun target [1]) |

---

## 2. Per-Task DCLM `CORE` Centered Accuracy Highlights (`0` SFT!)

Comparison of `Polyglot PR-107 @ 60k` (`234.9M`, `1.97B` tokens, `<12h` on `1× RTX 5090`) against `nanochat d16 WSD` (`PR-64`, `0.79B` tok) and the official OpenAI `GPT-2` ladder (`~10B` WebText tokens [3, 4]):

| DCLM `CORE` Task (Centered Accuracy) | `nanochat d16 WSD` (`PR-64`, `0.79B`) | **★ `Polyglot PR-107` (`235M`, `1.97B` tok)** | `GPT-2 124M` (`~10B` tok) | `GPT-2 Med 355M` (`~10B` tok) | `GPT-2 Large 774M` (`~10B` tok) | `GPT-2 XL 1.5B` (`~10B` tok) | `PR-107` Tier Equivalent |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ARC-Challenge`** *(Hard Science QA)* | `+0.0880` | **`+0.1253`** | `-0.0375` | `+0.0160` | `+0.0187` | `+0.0653` | **`1.9×` `GPT-2 XL 1.5B`!** |
| **`OpenBookQA`** *(Multi-Fact Science)* | `+0.1250` | **`+0.1680`** | `+0.0373` | `+0.0773` | `+0.0907` | `+0.1280` | **`+4.0 pp > GPT-2 XL 1.5B`!** |
| **`CommonsenseQA`** *(World Commonsense)* | `+0.0500` | **`+0.2350`** | `+0.0305` | `-0.0050` | `+0.0875` | `+0.0338` | **`> GPT-2 XL 1.5B`** *(note `'C'`-skew)* |
| **`ARC-Easy`** *(Science QA)* | `+0.3710` | **`+0.4453`** | `+0.2166` | `+0.3067` | `+0.3800` | `+0.4600` | **`> Large 774M` (`≈ XL 1.5B`)** |
| **`PIQA`** *(Physical Commonsense)* | `+0.2640` | **`+0.3920`** | `+0.2459` | `+0.3400` | `+0.3960` | `+0.4500` | **`≈ GPT-2 Large 774M`** |
| **`HellaSwag (Zero-Shot)`** | `+0.0780` | **`+0.2000`** | `+0.0780` | `+0.1867` | `+0.2533` | `+0.3360` | **`> GPT-2 Medium 355M`** |
| **`HellaSwag (Few-Shot)`** | `+0.0770` | **`+0.1947`** | `+0.0772` | `+0.1933` | `+0.2587` | `+0.3493` | **`> GPT-2 Medium 355M`** |
| **`BIG-bench QA Wikidata`** | `+0.2080` | **`+0.3080`** | `+0.2827` | `+0.4280` | `+0.4800` | `+0.5310` | **`> GPT-2 Small 124M`** |
| **`Winograd`** *(Coreference)* | `+0.0820` | **`+0.1760`** | `+0.1575` | `+0.3114` | `+0.3773` | `+0.4176` | **`> GPT-2 Small 124M`** |
| **`Winogrande`** *(Adversarial Coref)* | `+0.0160` | **`+0.1200`** | `-0.0276` | `+0.0420` | `+0.0820` | `+0.1260` | **`≈ GPT-2 XL 1.5B`!** |
| **Overall `22`-Task `CORE` Mean** | `0.1094` | **`0.1801` `@56k` / `0.1729` `@60k`** | `0.1139` | `0.1849` | `0.2146` | `0.2565` | **`≈ GPT-2 Medium 355M` at `< 2B` tok** |

---

## 3. Supervised Fine-Tuning (`SFT`) & `ChatCORE` Leaderboard (`polyglot-llm sft` / `chat-eval`)

*Tracks conversational & Python-calculator tool-use fine-tuning on `6`-task `ChatCORE` (`ARC-Easy`, `ARC-Challenge`, `MMLU` [categorical]; `GSM8K`, `SpellingBee`, `HumanEval` [generative with `<|python_start|>...<|output_end|>` AST calculator]).*

| SFT Checkpoint / Base Model | Mixture Preset | Steps | Best SFT `val_bpb` (`val_loss`) | **`ChatCORE`** *(`ChatCORE_cat`)* | `MMLU` | `GSM8K` *(w/ calc)* | `SpellingBee` | Status / Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `sft_llm_235m_..._chat_quick` *(Base: `PR-107 @ 60k`)* | [`sft_chat_quick.yaml`](../configs/sft_chat_quick.yaml) (`64k SmolTalk + 1k Identity`) | `500` | *Running (`0.5253 @ 200`)* | *Running* | — | — | — | Fast `~6 min` conversational validation (`tmux %1`) |
| `sft_llm_235m_..._full_nanochat_mix` *(Base: `PR-107 @ 60k`)* | [`sft_full_nanochat_mix.yaml`](../configs/sft_full_nanochat_mix.yaml) (`SmolTalk + MMLU×3 + GSM8K×4 + Spelling`) | `1 epoch` | *Queued next* | *Queued next* | — | — | — | Full `1:1` `nanochat`-parity multi-task + calculator SFT |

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

1. **Karpathy, A. (2025–2026)**. *`nanochat`: The best ChatGPT that \$100 can buy*. GitHub repository: https://github.com/karpathy/nanochat (`runs/speedrun.sh`, `d12 / d16 / d20 / d26` depth-dial scaling at Chinchilla `20:1` tokens:parameters, `val_bpb`, DCLM `CORE`, and `ChatCORE` evaluation harness).
2. **Karpathy, A. (2025)**. *`karpathy/nanochat-d20` Pretrained & SFT Reference Checkpoint (`560,988,160` parameters, `11.2B` tokens, base `CORE = 0.2219`)*. Hugging Face Hub: https://huggingface.co/karpathy/nanochat-d20.
3. **Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019)**. *Language Models are Unsupervised Multitask Learners (`GPT-2`: `124M`, `355M`, `774M`, `1.5B` trained on `~10B` WebText tokens)*. OpenAI Technical Report.
4. **Li, J., Fang, A., Smyrnis, G., Ivgi, M., Jordan, M., Gadre, S., et al. (2024)**. *DataComp-LM (`DCLM`): In search of the next generation of training sets for language models* (`22`-task `CORE` centered accuracy suite & official `openai-community-gpt2*.csv` baselines embedded in [src/polyglot/llm/reporting.py](../src/polyglot/llm/reporting.py#L32-L165)). *arXiv:2406.11794*.
5. **Diao, S., et al. / NVIDIA & Karpathy Shuffle (2025)**. *`ClimbMix-400B` (`karpathy/climbmix-400b-shuffle`, held-out validation `shard_06542.parquet`)*. Hugging Face Datasets: https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle.
6. **Amsel, N., Persson, D., Musco, C., & Gower, R. M. (2025)** (*Polar Express* minimax orthogonalization, *arXiv:2505.16932*) & **Liu, J., Su, J., et al. (2025)** (*Muon is Scalable for LLM Training*, *arXiv:2502.16982*) — extended in `polyglot` with `EquiMuon` multilinear angular equipartition, `(1 - c)` Trace-Normalized Convex Subspace-Torch, `Law 12` Homeostatic Sphere-Cap WD, and Closed-Loop `Carnot` Thermal-Gap Control ([docs/OPTIMIZER_LAWS_AND_DYNAMICS.md](OPTIMIZER_LAWS_AND_DYNAMICS.md), [docs/RESEARCH_LOG.md](RESEARCH_LOG.md)).
