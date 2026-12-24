# Qualitative & Compositional Deep Tiebreaker Suite (`da <-> en`)

## 1. Purpose & Operational Philosophy

When strong ~60M Polyglot checkpoints converge within `0.01–0.04` validation NLL or `0.2` SacreBLEU — or when unsmoothed `val_loss` and the 32-probe online 5-Axis Canary Suite disagree — aggregate token cross-entropy can mask sharp trade-offs between **compositional syntactic/pragmatic reasoning**, **lexical polysemy disambiguation**, and **surface translationese**.

To resolve close comparisons without slowing down online `1,000`-step training evaluations (`configs/canary_prompts.yaml` remains untouched at 32 fast online probes), Polyglot provides an **on-demand, offline 56-probe Qualitative & Compositional Tiebreaker Suite**:

- **Probe Specification**: `configs/tiebreaker_probes.yaml` (`56` empirically screened probes: `28 da->en` + `28 en->da`, `7` per category across `8` balanced categories, zero overlap with `configs/canary_prompts.yaml`).
- **Standalone Evaluator**: `scripts/tiebreak.py` (batched beam-search decoding + automated `✓ good` / `~ info` / `⚠ warn` regex grading, Rich per-category scoreboards, divergent-probe panels, and Markdown/JSON export).
- **GPU-Safe by Default**: `scripts/tiebreak.py` defaults strictly to `--device cpu` and sets `CUDA_VISIBLE_DEVICES=""` before importing PyTorch whenever `--device cpu` is active, guaranteeing **zero VRAM allocation** while training runs occupy the RTX 5090 and RTX 4090. Evaluating all 56 probes takes `~5.5–8.5s` per 60M checkpoint on CPU (`~200–255 tok/s` at `--beams 4`).

---

## 2. Suite Architecture & Corpus-Coverage Fairness Audit

We empirically screened **156 candidate probes** across 6 diverse 60M checkpoints on CPU and discarded trivial consensus sentences, retaining **56 high-discriminative probes** (`7` per category, symmetric `28 da->en` and `28 en->da`):

| # | Category Key | Probes (`da->en` / `en->da`) | Target Linguistic & Reasoning Mechanisms |
| :-: | :--- | :---: | :--- |
| 1 | `homograph_polysemy` | `7` (`4 / 3`) | Syntactic/semantic homographs (`og så ham Sylvester`, `fyr / fyret / tændstik`, dual `slag`, 3-way `kort`, `needed a lift`, dual `bound`, `duck / low beam / wild duck`). |
| 2 | `colloquial_pragmatics` | `7` (`4 / 3`) | Pre-proprial demonstratives (`ham/hende + Name`), modal particles (`vel`, `skam nok`, `ellers`), litotes (`ikke helt tosset`, `ikke ligefrem`), and tag-question anglicisms (`*, var det,`). |
| 3 | `idioms_phrasal` | `7` (`3 / 4`) | Non-isomorphic idioms & false friends (`bjørnetjeneste`, `kæp i hjulet`, `tog munden for fuld` vs. `*drunk`, `barely made the train, let alone`, `argument` -> `skænderi`, `four hours straight`, `met its quota`). |
| 4 | `winograd_coreference` | `7` (`3 / 4`) | Cross-linguistic number-shift coreference (`oplysningerne ... de -> it`, `pengene ... dem -> it`, `saksen ... den -> they`), minimal-pair reflexive binding (`sin` vs. `hans/hendes`), and physical Winograd pronoun-gender flips (`koppen [den]` vs. `stenbordet [det]`). |
| 5 | `syntax_scope_negation` | `7` (`4 / 3`) | Fronted negative V2 -> English auxiliary inversion (`Ikke alene`, `Sjældent har`), `Jo længere ..., desto mindre`, embedded BIFF order (`hverken havde`), and `Hardly had we` / `Not until after midnight`. |
| 6 | `temporal_numeric_logic` | `7` (`3 / 4`) | Danish half-hour clock offset (`halv tre = 2:30`), clock quarters (`kvart i syv`, `a quarter past three` vs. `*fjerdedel/*kvartal`), base-20 vigesimals (`halvtreds`, `halvfjerds`, `halvfems`, `fireoghalvfems`), and `halvt så meget`. |
| 7 | `cultural_regional` | `7` (`4 / 3`) | Corpus-audited Danish institutions & geography (`andelsbolig` vs. `ejerlejlighed`, `sønderjysk kaffebord`, `store bededag`, `kolonihavehus / pølsevogn`, `Midsummer Eve -> sankthansaften`, `Statsministeren` vs. `*Premierministeren`, `Sønderjylland` vs. `*Sydjylland`). |
| 8 | `register_morphology` | `7` (`3 / 4`) | ALL-CAPS contrastive stress (`HAN/HUN`, `COULD/WOULD`), 4-noun premodifier stack restructuring, statutory/legal register (`Forbrugerombudsmanden`, `§ 14 ... fremleje`), and zero-shot compound decomposition. |

### Corpus Attestation Breakdown (`augmented_da_en`, `11,108,785` training pairs)

Every probe's key lexical/phrasal anchors were audited with `CorpusCoverageIndex` (`AGENTS.md` §4) and recorded in `coverage_tier` / `coverage_detail`:

- **`COMMON` (`100+` pairs) — `16` probes (`28.6%`)** & **`ATTESTED` (`10–99` pairs) — `21` probes (`37.5%`)**:
  - **`37 / 56` probes (`66.1%`)** have full lexical attestation in training data; failures on these probes reflect **pure syntactic, coreferential, or pragmatic reasoning limits**, never OOV vocabulary.
- **`RARE` (`1–9` pairs) — `15` probes (`26.8%`)** & **`ABSENT` (`0` pairs) — `4` probes (`7.1%`)**:
  - **`19 / 56` probes (`33.9%`)** test **compositional subword/morphological generalization** at the memorization boundary (e.g., `en:'made the train' = 0`, `da:'Jernbaneoverskæringens' = 0`, `en:'quarter past three' = 0`, `da:'fireoghalvfems' = 3`, `en:'half past two' = 2`).
  - `scripts/tiebreak.py` reports **separate sub-scores** for `Reasoning (COMMON/ATTESTED)` vs. `Subword/Rare (RARE/ABSENT)` directly on the leaderboard.

---

## 3. Usage Examples

### A. Automated Head-to-Head Scoring (`scripts/tiebreak.py`)

```bash
# Compare two or more checkpoints safely on CPU (default --device cpu, zero GPU disturbance):
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/tiebreak.py \
  checkpoints/flagship_neocortex_350k/best.pt \
  checkpoints/flagship_evergreen_gold_v3/best.pt \
  --device cpu --beams 4 --only-divergent

# Filter to specific diagnostic categories and export a full Markdown report:
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/tiebreak.py \
  checkpoints/flagship_tempered_200k/best.pt \
  checkpoints/flagship_neocortex_350k/best.pt \
  checkpoints/evergreen_carnot_v3_solidified/best.pt \
  --category homograph_polysemy,winograd_coreference \
  --device cpu --beams 4 \
  --markdown reports/tiebreaker_comparison.md
```

### B. Interactive Multi-Checkpoint Probing (`polyglot chat` on CPU)

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/polyglot chat --device cpu --max-loaded 6 --beams 4 \
  -k checkpoints/flagship_tempered_200k/best.pt \
  -k checkpoints/flagship_neocortex_350k/best.pt \
  -k checkpoints/evergreen_carnot_v3_solidified/best.pt \
  -k checkpoints/flagship_evergreen_gold_v3/best.pt << 'EOF'
/to en
Chuck Norris, Van Damme, og så ham Sylvester — de fik allesammen tæsk, for jeg er sønderjysk mester!
/to da
She barely made the train, let alone had time to buy a cup of coffee at the station.
/quit
EOF
```

---

## 4. Empirical 6-Checkpoint CPU Baseline Leaderboard (`beams=4`)

Evaluated strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) across 6 diverse ~60M checkpoints:

| Rank | Checkpoint | Step | Best Val NLL | Tiebreak Score | `da->en` | `en->da` | `✓` / `~` / `⚠` | Reasoning (`n=37`) | Subword/Rare (`n=19`) |
| :-: | :--- | --: | --: | --: | --: | --: | :-: | --: | --: |
| 1 | **`flagship_neocortex_350k`** | `350,000` | `1.2742` | **`68.8%`** (`38.5/56`) | `71.4%` | `66.1%` | `32✓ / 13~ / 11⚠` | **`74.3%`** | **`57.9%`** |
| 2 | **`flagship_tempered_200k`** | `199,000` | `1.3754` | **`52.7%`** (`29.5/56`) | `55.4%` | `50.0%` | `23✓ / 13~ / 20⚠` | `54.1%` | `50.0%` |
| 3 | **`evergreen_carnot_v3_solidified`** | `270,000` | `1.3361` | **`33.9%`** (`19.0/56`) | `32.1%` | `35.7%` | `15✓ / 8~ / 33⚠` | `36.5%` | `28.9%` |
| 4 | **`flagship_evergreen_gold_v3`** *(live)* | `148,000` | `1.3355` | **`27.7%`** (`15.5/56`) | `33.9%` | `21.4%` | `13✓ / 5~ / 38⚠` | `29.7%` | `23.7%` |
| 5 | **`evergreen_carnot_ls0_v3`** | `100,000` | `1.3569` | **`25.0%`** (`14.0/56`) | `19.6%` | `30.4%` | `12✓ / 4~ / 40⚠` | `25.7%` | `23.7%` |
| 6 | **`evergreen_carnot_passive_ema_v3`** | `60,000` | `1.3842` | **`17.0%`** (`9.5/56`) | `16.1%` | `17.9%` | `7✓ / 5~ / 44⚠` | `13.5%` | `23.7%` |

### Per-Category Breakdown (`% Credit` / `⚠ Traps`)

| Category (`7` probes each) | `tempered_200k` | `neocortex_350k` | `carnot_solid_270k` | `carnot_ls0_100k` | `carnot_pema_60k` | `gold_v3 (148k)` |
| :--- | --: | --: | --: | --: | --: | --: |
| **1. Homographs & Polysemy** | `36%` (`4⚠`) | **`79%`** (`1⚠`) | `7%` (`6⚠`) | `14%` (`6⚠`) | `14%` (`6⚠`) | `0%` (`7⚠`) |
| **2. Colloquial & Pragmatics** | `21%` (`5⚠`) | `36%` (`4⚠`) | **`64%`** (`2⚠`) | `21%` (`5⚠`) | `14%` (`6⚠`) | `21%` (`5⚠`) |
| **3. Idioms & Phrasal** | **`79%`** (`0⚠`) | `71%` (`1⚠`) | `29%` (`4⚠`) | `0%` (`7⚠`) | `0%` (`7⚠`) | `21%` (`5⚠`) |
| **4. Winograd & Coreference** | **`79%`** (`1⚠`) | `64%` (`2⚠`) | `29%` (`5⚠`) | `57%` (`3⚠`) | `36%` (`4⚠`) | `36%` (`4⚠`) |
| **5. Syntax, Scope & Negation** | **`86%`** (`1⚠`) | `79%` (`1⚠`) | `57%` (`3⚠`) | `21%` (`5⚠`) | `7%` (`6⚠`) | `57%` (`3⚠`) |
| **6. Temporal & Numeric Logic** | **`71%`** (`1⚠`) | **`71%`** (`1⚠`) | `21%` (`5⚠`) | `7%` (`6⚠`) | `14%` (`6⚠`) | `21%` (`5⚠`) |
| **7. Cultural & Regional** | `14%` (`5⚠`) | **`79%`** (`0⚠`) | `50%` (`3⚠`) | `43%` (`4⚠`) | `29%` (`5⚠`) | `43%` (`4⚠`) |
| **8. Register & Morphology** | `36%` (`3⚠`) | **`71%`** (`1⚠`) | `14%` (`5⚠`) | `36%` (`4⚠`) | `21%` (`4⚠`) | `21%` (`4⚠`) |

---

## 5. Most Revealing Mechanistic & Linguistic Findings

1. **NLL Inversion vs. LR Quenching (`tempered_200k` vs. Unquenched/Semi-Quenched Carnot)**:
   - Despite having a `+0.040` worse validation NLL (`1.3754`) than `evergreen_carnot_v3_solidified` (`1.3361`) and mid-run `flagship_evergreen_gold_v3` (`1.3355`), fully quenched `flagship_tempered_200k` (`lr -> 0`) outperforms both by **+18.8 to +25.0 percentage points** on the tiebreaker suite (`52.7%` vs. `33.9%` / `27.7%`), dominating on multi-token idioms (`79%`), Winograd number-shift coreference (`79%`), and vigesimal/temporal logic (`71%`).
   - **Conversely**, `evergreen_carnot_v3_solidified` **beats both `tempered_200k` and `neocortex_350k` on Colloquial Pragmatics (`64%` vs. `21%` / `36%`)**: full LR quenching in `tempered_200k` over-sharpens toward formal Europarl modes (`*De ... betænkningen`, anglicism tag `*, var det,`, omitting Danish modal particle `vel` in `Du forventer vel ikke`, and silently deleting rare regional `sønderjysk` in `sønderjysk kaffebord`).
2. **`tb_homo_01_sylvester` (`"og så ham Sylvester ... sønderjysk mester!"`)**:
   - Every word is corpus-attested (`så`: `~594k`, `ham`: `~123k`, `Sylvester`: `210`, `tæsk`: `230`, `sønderjysk`: `19`). Yet **5 of 6 checkpoints** misparse additive `"og så"` + pre-proprial `"ham Sylvester"` as past-tense perception verb **`"...and saw him Sylvester..."`**. **Only `flagship_neocortex_350k`** resolves the construction: *"Chuck Norris, Van Damme, **and then that Sylvester** — they all got beat up, because I am the South Jutland champion!"*
3. **`tb_idiom_04_made_train_let_alone` (`"She barely made the train, let alone had time to buy a cup of coffee..."`)**:
   - Corpus audit reveals why this probe splits checkpoints into 6 distinct outputs: exact `"made the train"` occurs **`0` times (`ABSENT`)** in 11.11M pairs (`let alone`: `467`, `endsige`: `211`). `neocortex_350k` (*"Hun nåede knap nok toget, endsige havde tid..."*) and `tempered_200k` generalize verb-frame `"made [transport] -> nåede"`, whereas all 4 Carnot/Gold checkpoints fall into literal **`*lavet/lavede toget`** (*manufactured the train!*) or drop the clause (`carnot_pema_60k`).
4. **Symmetric `sin` vs. `hans/hendes` Reflexive Bias (`tb_wino_04` + `tb_wino_05`) & Number-Shift Coreference (`tb_wino_01/02`)**:
   - Pairing subject-bound `tb_wino_04` (*"Sofie promised Marie that she would apologize for her rude remark"* -> **`sin`**) with non-subject-bound `tb_wino_05` (*"...the prosecutor would easily disprove his alibi"* -> **`hans`**) uncovers opposing biases: `tempered_200k` and `neocortex_350k` default to non-reflexive `*hendes` on `tb_wino_04` (making Sofie apologize for *Marie's* remark!), whereas `carnot_solid_270k` over-applies reflexive `*sit alibi` on `tb_wino_05` (making the prosecutor disprove *the prosecutor's own* alibi!). **Only `evergreen_carnot_ls0_v3` solves both halves of the reflexive pair.**
   - Conversely, on cross-linguistic plural-to-singular coreference (`oplysningerne ... de -> the information ... it` and `pengene ... dem -> the money ... it`), `tempered_200k` and `neocortex_350k` pass `2/2` while all 4 Carnot/Gold runs output ungrammatical `*the information ... because they` and `*the money ... find them`.
5. **The Danish Half-Hour Frontier (`tb_temp_01_klokken_halv_tre`)**:
   - Corpus audit explains why `"klokken halv tre"` (**2:30 / half past two**) remains an unsolved 60M frontier (`0/6`): while `da:'halv tre'` appears `23` times in training data, `en:'half past two'` appears only **`2` times (`RARE`)**. `tempered_200k` and `neocortex_350k` drop `halv` (`*at three o'clock`), while all 4 Carnot/Gold checkpoints output calque `*at half three` (which in British English means **3:30** — off by a full hour!) plus `*five minutes in half four`.
6. **ALL-CAPS Tokenizer Bifurcation (`tb_reg_01_caps_han_hun`)**:
   - On `"Jeg sagde, at HAN skulle aflevere nøglen ... ikke at HUN skulle gøre det"`, Byte-Level BPE assigns distinct token IDs to uppercase `HAN`/`HUN`: all 4 Carnot/Gold checkpoints preserve uppercase by leaking untranslated Danish **`*HAN ... *HUN`** into English, while `tempered_200k` and `neocortex_350k` translate the pronouns (`him ... she`) at the cost of dropping uppercase contrastive stress.
