# AGENTS.md — Operational Guide for Coding Agents in `polyglot`

This document defines the hardware conventions, checkpoint archiving workflow, report generation procedure, and dataset diagnostics for agents working on `polyglot` (`/home/th/src/polyglot`).

---

## 1. Dual-GPU Workstation Layout & Etiquette

This machine (`hal9001`) has two NVIDIA GPUs whose **PCI bus order** (`nvidia-smi` / `nvtop`) and **PyTorch CUDA enumeration order** (`FASTEST_FIRST`) are inverted:

| Physical GPU | `nvidia-smi` / `nvtop` | PyTorch (`torch.cuda`) | Friendly CLI `--device` | Role |
| :--- | :---: | :---: | :---: | :--- |
| **NVIDIA GeForce RTX 5090** (Blackwell `sm_120`, 32 GB) | `Device 0` | `cuda:1` | `--device 5090` (`auto`) | Primary training GPU (`~335k–368k tok/s` BF16) |
| **NVIDIA GeForce RTX 4090** (Ada `sm_89`, 24 GB) | `Device 1` | `cuda:0` | `--device 4090` | Evaluation, report backfilling, canary probes & tests |

- **Never disturb an active training run on the RTX 5090 (or RTX 4090)**:
  - For CLI inference, evaluation, or report generation while the 5090 is training, always pass `--device 4090` (or `--device cpu` / `CUDA_VISIBLE_DEVICES=""` when both GPUs are busy).
  - For `pytest` runs that include CUDA tests while the 5090 is active, restrict visibility to the 4090 in PCI bus order:
    ```bash
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 .venv/bin/pytest -q
    ```
- **Dedicated `tmux` Panes for All GPU Training Jobs (Helm Protocol)**:
  - Always launch GPU training runs inside their dedicated `tmux` panes so live `rich` telemetry is directly observable in the terminal: **`tmux %1`** (`session 1`) for **RTX 5090** jobs and **`tmux %3`** (`session 2`) for **RTX 4090** jobs (never touch `tmux %0`, which hosts Antigravity). Pair `tmux send-keys` launches with `schedule` timers for zero-polling reactive wakeups, and check `tmux capture-pane` before sending commands so duplicate commands are never queued.
- **Subagent Isolation Default During Live Runs**:
  - Whenever either GPU is actively training, default code-editing subagents to `Workspace: "branch"` with strict `CUDA_VISIBLE_DEVICES=""` CPU-only execution so the live workspace and GPUs stay untouched; cherry-pick/apply verified subagent commits only at clean run turnovers.

---

## 2. Generating & Updating Side-by-Side Canary Reports

Every training run appends per-step training telemetry (`"type": "train"`) and validation evaluations + canary translations (`"type": "eval"`) to `checkpoints/<run_name>/metrics.jsonl`.

### Refreshing Workspace Reports (`reports/canary_comparison.{html,md}`)

Run `polyglot report` at any point during or after training:

```bash
uv run polyglot report --device 4090 --beams 4
```

Or specify explicit run folders in custom column order:

```bash
uv run polyglot report \
  checkpoints/default_60m \
  checkpoints/polar_express_60m \
  checkpoints/augmented_60m \
  --device 4090 \
  --beams 4 \
  --html reports/canary_comparison.html \
  --markdown reports/canary_comparison.md
```

What `polyglot report` does automatically:
1. Parses `config.yaml` and `metrics.jsonl` across all selected runs (deduplicating any resumed step numbers).
2. Unifies all validation samples (`sample_da_en`, `sample_en_da`) and `training.canary_prompts` into a canonical prompt list.
3. Decodes all prompts on each run's saved `best.pt` (and `latest.pt` if at a newer step) using beam search (`--beams 4`) on the selected `--device` (results are cached by file `mtime` in `checkpoints/<run_name>/backfill_cache.json` so unchanged runs skip GPU reloads).
4. **Opt-In Historical Backfilling (`--backfill`, off by default) & Verbose Audit (`--verbose` / `-v`)**: By default (`--no-backfill`), `polyglot report` reads `metrics.jsonl` plus any already-cached `backfill_cache.json` without scanning archived `step_XXXXXX.pt` files. Pass `--verbose` (`-v`) to stream live cache-hit/decode progress and display a per-run **Data Sources, Cache & Backfill Audit** table showing online `metrics.jsonl` coverage, `backfill_cache.json` hits, and how many local/archived `step_XXXXXX.pt` files need `--backfill`. When newly added canary prompts need to be backfilled across historical checkpoints in `/run/media/th/Library/scratch/polyglot/checkpoints/<run_name>/`, pass `--backfill` (e.g. `uv run polyglot report --device 5090 --beams 4 --backfill --verbose`).
5. Writes:
   - `reports/canary_comparison.html` — zero-dependency interactive standalone HTML dashboard (SVG validation NLL & BLEU charts, beam-search head-to-head table, per-prompt evolution timelines, step slider snapshots, search box, and linguistic milestone badges).
   - `reports/canary_comparison.md` — GitHub-Flavored Markdown report.

### Updating an Antigravity Side-Pane HTML Artifact (If Running in Antigravity)

When asked to refresh the inline/side-pane `canary_comparison.html` artifact inside an Antigravity conversation:
1. Run `uv run polyglot report --device 4090 --beams 4` to update `reports/canary_comparison.html` and `reports/canary_comparison.md`.
2. Serialize the fresh bundle JSON via `polyglot.reporting._bundle_to_json_dict(build_comparison_bundle(...))` and update `<Artifact Directory Path>/canary_comparison.html` using `edit_file` or `write_file` (with `ArtifactMetadata: {UserFacing: true, RequestFeedback: false}` and the allowlisted `https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js` + semantic CSS theme variables).

### Causal Decoder-Only LLM Lane (`polyglot-llm`, `checkpoints_llm/`, `reports/llm_comparison.{html,md}`)

The unified repository also hosts the open-domain causal LLM pretraining & evaluation lane (`ClimbMix-400B` + 22-task DCLM `CORE` + 16-probe Canary v2):
- **Train / Resume / Report**:
  ```bash
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 uv run polyglot-llm train --config configs/<preset>.yaml --device 5090
  CUDA_VISIBLE_DEVICES="" uv run polyglot-llm report   # zero-GPU refresh of reports/llm_comparison.{html,md}
  ```
- **Bit-for-Bit Continuation Parity Invariant (`training.deterministic: true`)**: Every post-`35892de` checkpoint serializes full `model_state_dict` ($W_{\text{EMA}}$), `live_model_state_dict` ($W_{\text{live}}$), `ema_shadow_fp32`, `optimizer_state_dict`, `trainer_state`, and buffered `BOSBestFitStream` cursor state so any stop/resume continuation is bit-for-bit indistinguishable (`torch.equal`, `0` ULP) from an uninterrupted run (`tests/test_llm_bit_exact_resume.py`).
- **Distractor-Guarded Canary Scoring**: Base-model completion canaries (`configs/llm_canaries.yaml`) score on scoped `first_sentence` / `first_line` clauses with `forbidden_before` distractor guards so self-contradictory enumerations (e.g., `"Saturday... Sunday"`) never register false passes.

---

## 3. Retired Checkpoint Archiving (`/run/media/th/Library/scratch`)

Internal NVMe SSD free space is limited (~90 GB), whereas an **8 TB external USB magnetic disk** is mounted at `/run/media/th/Library` (`>6 TB` free).

- **Archive Root**: `/run/media/th/Library/scratch/polyglot/checkpoints/<run_name>/`
- **Automatic Zero-Stall Retirement During Training**:
  - Set `training.archive_dir: /run/media/th/Library/scratch/polyglot/checkpoints` and `training.save_every: 1000` (matching `eval_every: 1000`) in YAML presets.
  - Every `save_every` (`1,000`) steps, `Trainer` atomically renames the outgoing `latest.pt` on the local NVMe SSD (`<0.1 ms`) and moves it to `/run/media/th/Library/scratch/polyglot/checkpoints/<run_name>/step_XXXXXX.pt` on a background thread (`ThreadPoolExecutor(max_workers=1)`).
  - Local NVMe usage stays capped at `best.pt` + `latest.pt` (`~1.2 GB` per active run), GPU training never stalls on USB magnetic disk I/O, and every 1,000-step eval checkpoint remains available for future canary backfilling or retrospective evaluation.
- **Manual Retirement of Completed Runs & Pre-Launch NVMe Circuit Breaker (`> 35 GB` Floor)**:
  - Once a run finishes, `latest.pt` (and inactive `.pt` weights once archived) can be moved to `/run/media/th/Library/scratch/polyglot/{checkpoints,checkpoints_llm}/<run_name>/` (leaving symlinks if convenient for CLI lookups) while keeping `config.yaml` and `metrics.jsonl` locally.
  - **Pre-Launch NVMe Circuit Breaker**: Check `df -h . /run/media/th/Library` on every autonomous wakeup and before every `train` launch. Whenever local NVMe `/` drops below **`35 GB` free**, proactively retire inactive completed `.pt` files to `/run/media/th/Library/scratch/polyglot/` (`ionice -c 3`) before starting the next run.
  - Note for sandboxed agents: `/run/media/th/Library` is outside the workspace directory, so commands reading or writing `/run/media/th/Library/scratch` require `BypassSandbox: true`.

---

## 4. Dataset Augmentation & Separating OOV Guessing from Reasoning

To determine whether a translation quirk comes from **zero corpus exposure (forced subword guessing)** vs. **compositional reasoning**:

```bash
# Run the built-in 14-term Danish cultural/geographic/idiomatic coverage audit
# comparing baseline OPUS-100 against the augmented multi-domain dataset:
uv run polyglot coverage \
  --config configs/default_60m.yaml \
  --compare configs/augmented_60m.yaml

# Or audit every word + BPE subword segmentation of a specific sentence:
uv run polyglot coverage \
  "Det kan da slet ikke passe, at du aldrig har smagt rødgrød med fløde!" \
  --config configs/default_60m.yaml \
  --compare configs/augmented_60m.yaml
```

- `ABSENT (0 pairs)` → Model never saw the word; output is pure phonetic/subword interpolation.
- `RARE (<10 pairs)` → Memorization boundary.
- `ATTESTED (10–99 pairs)` → Learnable lexical item across multiple contexts.
- `COMMON (100+ pairs)` → Well-attested vocabulary; successes or failures reflect syntactic, pragmatic, or contextual reasoning.

All augmented dataset configs (`configs/augmented_60m.yaml`) MUST keep `Helsinki-NLP/opus-100` (`da-en`) as primary source `#0` so its official `1,963` validation and `1,951` test pairs are locked into `forbidden_hashes` before cleaning `extra_datasets`, guaranteeing **zero test-set leakage** and fair head-to-head `polyglot evaluate --compare` scores across all runs.

---

## 5. Living Research Monograph, Executive Summary, Append-Only Ledger & Architecture Docs

- **`STATE.md`**: Concise (`< 80`-line) live operational snapshot at repo root updated at run turnovers (helm status, active `tmux %1` / `%3` jobs, `HEAD` SHA, NVMe/archive free space, last 3 `[OUTCOME]`s, and queued runs) for 1-read post-compaction rehydration and quick PI status checks.
- **`docs/LEADERBOARD.md`**: Central living flagship scoreboard (with full literature & commit references) comparing `polyglot`'s Causal LLM (`val_bpb`, `22`-task DCLM `CORE`, `ChatCORE`) and Seq2Seq NMT (`TEST` NLL/BLEU, Edge-CPU `INT8`/`INT4`) leaders against Karpathy `nanochat` and OpenAI `GPT-2` ladders. Update whenever a new flagship record or SFT milestone lands.
- **`docs/EXECUTIVE_SUMMARY.md`**: High-level executive summary of `polyglot`'s headline quantitative leaderboard, core theoretical & architectural laws, canonical production flagship recipes across all scale brackets, and verbatim side-by-side qualitative translation breakthroughs. Keep this document updated whenever significant new milestones, laws, or flagship records are achieved.
- **`docs/OPTIMIZER_LAWS_AND_DYNAMICS.md`**: Canonical theoretical monograph containing all empirical findings, derived dynamical laws ($R^* \propto \sqrt{\eta/\lambda}$, $\Delta\theta^* = \sqrt{2\eta\lambda}$, power-law Decay-to-Zero angular cooling, Muon:AdamW interface impedance matching / output inverse-temperature $\beta_{\text{out}} \propto \|e_v\|_2 \cdot \bar{\gamma}_{\text{dec}}$, Neocortex EMA Moving-Belay dynamics, and Law 12 Homeostatic Sphere-Cap WD + Closed-Loop Carnot Thermal-Gap Control), internal SVD/Frobenius audits, and sub-surface qualitative logit analyses. Update this document whenever new controlled ablations or theoretical refinements are completed.
- **`docs/RESEARCH_LOG.md`**: Strictly **append-only** ledger of immutable pre-registered experimental predictions, falsification criteria, Git commit hashes, and observed outcomes.
- **`ARCHITECTURE.md`**: Architectural scaling analysis, parameter budget audits, activation/depth trade-offs, and encoder-decoder vs. decoder-only deliberations.
- **`docs/IDEAS_BACKLOG.md`**: Scratchpad of unclassified/exploratory architectural and optimizer ideas (e.g., collapsing `SwiGLU` into `ReLU²`) queued for spare GPU slots.
- **`docs/REVIEWER_TRUST_AND_AUDIT_GOVERNANCE.md`**: Forensic record of external reviewer CoT-redaction events, empirically verified collaborator trust boundaries (`Claude Opus`), and the mandatory 4-gate symmetric counter-audit protocol.
- **`paper/`**: Literature surveys, novelty classifications, prior-art bibliographies, and manuscript drafts.

---

## 6. Scientific Methodology, Immutable Pre-Registration & Peer Review Protocol

All coding, research, and reviewer agents working in `polyglot` MUST follow this experimental integrity protocol without exception:

### 6.1 Pre-Register & Commit *Before* Launching Any Run (Zero HARKing)
Before starting any controlled ablation, probe, horizon extension, or flagship run (`polyglot train`), the experimenter agent MUST:
1. **Formulate Mechanism & Math**: Document the physical/mathematical hypothesis in the appropriate section of `docs/OPTIMIZER_LAWS_AND_DYNAMICS.md` (or `ARCHITECTURE.md` for architecture ablations).
2. **Append a `[PRE-REG]` Block to `docs/RESEARCH_LOG.md`** specifying:
   - **Run ID, Config & Control**: Exact YAML path, hardware target (`5090` or `4090`), and the single isolated variable(s) changed relative to the control run.
   - **Quantitative Milestone Predictions**: Concrete numerical ranges at specific step/epoch checkpoints (e.g., unsmoothed `T = 1.0` `VAL` NLL at `20k / 60k / 120k`, held-out `TEST` Beam-4 BLEU, Muon Stable Rank, Frobenius norms, or thermal gap $\Delta\mathcal{L}_{\text{thermal}}$).
   - **Explicit Falsification Criterion**: The exact quantitative condition that disproves the hypothesis (e.g., crossover by baseline, Stable Rank collapse, calibration drift $T^* \neq 1$, or failure to beat control on held-out `TEST`).
3. **Immutable Git Timestamp Gate**: `git commit` the YAML config, monograph section, and `docs/RESEARCH_LOG.md` entry **before** invoking `polyglot train`. The pre-registration commit SHA serves as the verifiable timestamp for reviewers.

### 6.2 Append-Only Outcome Recording & Falsification Discipline
1. **Never Rewrite Past Predictions**: Committed `[PRE-REG]` entries in `docs/RESEARCH_LOG.md` and pre-registered prediction tables in `docs/OPTIMIZER_LAWS_AND_DYNAMICS.md` are **immutable**. Never retroactively adjust predicted bands, delete failed probes, or reframe post-hoc observations as prior predictions.
2. **Append Strict Binary `[OUTCOME]` Verdicts**: When milestones arrive or a run finishes/aborts, append an `[OUTCOME]` block referencing the `[PRE-REG]` ID and scoring **every individual numeric prediction strictly `CONFIRMED` or `FALSIFIED`** with exact observed numbers (do not soften a missed numeric threshold as `PARTIAL`; if summarizing a multi-criterion bundle where some passed and some failed, report exact counts e.g. `7/8 CONFIRMED, 1/8 FALSIFIED`).
3. **Treat Falsifications as First-Class Discoveries**: When a prediction fails (e.g., `evergreen_neocortex_v2`'s `s = 34,000` crossover or `Arm E3`'s container-inertia slowdown), perform an internal tensor/SVD/logit forensic audit to uncover the violated assumption before designing the next experiment.
4. **Null-Model & Sample-Size Gates Before Naming a Law**: Before elevating an empirical metric correlation or multi-parameter curve fit to a named Law, test against the appropriate stochastic/algebraic null baseline (e.g., zero-drift Brownian/OU window-overlap expectation for EMA inner products) and require Leave-One-Run-Out stability with $N_{\text{runs}} \ge 5 \times \text{DOF}$ across distinct runs for multi-parameter scaling fits.

### 6.3 Evaluation Hygiene & Proper-Scoring Comparisons
1. **Compare Proper Unsmoothed `VAL` NLL (`val_loss`)**: Always evaluate and rank runs on unsmoothed `T = 1.0` cross-entropy (`val_loss`), never label-smoothed training/eval loss (`val_smoothed_loss`). When comparing schedules or regularizers with different logit norms, check post-hoc temperature scaling ($T^*$) to separate genuine conditional-distribution improvement from logit miscalibration.
2. **Held-Out `TEST` & Multi-Axis Reasoning Verification**: Confirm major milestones on the strictly disjoint `1,951`-pair `TEST` split (`uv run polyglot evaluate checkpoints/<run>/best.pt --split test --beams 4 --device 4090`) alongside the 32-probe 5-Axis Contrastive Linguistic Mastery suite (`Semantic`, `Syntactic`, `Pragmatic`, `Lexical`, `Morphological`).

### 6.4 Continuous Prior-Art & Novelty Triage (`paper/NOVELTY_AND_PRIOR_ART.md`)
Whenever a significant new law, mechanistic surprise, or architectural/optimizer finding emerges:
1. Delegate an adversarial literature & novelty pass to a **Prior Art & Novelty Analyst** subagent to search 2012–present literature, verify citations into `paper/references.bib`, and classify the finding on the 4-tier rubric (`Tier 1` first-in-literature through `Tier 4` craft) in `paper/NOVELTY_AND_PRIOR_ART.md`.
2. For any newly elevated **`Tier-1` (`P1`)** claim (plus its linked `Tier-2` claims), either create a new review directory under `reviews/<NN>_<Topic>/` or update the relevant queued (not-yet-reviewed) review package.

### 6.5 Credit-Frugal Cross-Model Peer Review (`reviews/<NN>_<Topic>/`)
External peer reviews are run on a **different model family** (e.g., Claude Opus) to break same-model reasoning blind spots, under tight external quota budgets that replenish gradually. Every `reviews/<NN>_<Topic>/` package MUST minimize manual toil and token/turn burn for the reviewer:
1. **Pre-Compute & Commit All Heavy Audits (`outputs/*.txt`)**: Pre-run all checkpoint SVD/Frobenius audits, post-hoc $T^*$ calibration checks, `TEST` Beam-4 evaluations, ODE/contour verifications, and `git log` `[PRE-REG]` vs. `metrics.jsonl` cross-checks, saving complete plaintext digests in `outputs/*.txt` so the reviewer never burns turns writing boilerplate data-loading scripts.
2. **Tight `file:line` Anchors & `<10s` One-Command CPU Spot-Check**: Give exact `file#Lstart-Lend` pointers (`<100` lines per code region) and a single `<10s` read-only CPU command (`CUDA_VISIBLE_DEVICES=""`) in `README.md` / `REVIEWER_PROMPT.md` so the reviewer can verify ground truth in 1–2 tool calls and spend `>85%` of its quota on deep mathematical, physical, and methodological critique.
3. **Strict Reviewer CPU-Only Execution & Orchestrator GPU Broker Protocol**: External reviewers MUST run all commands strictly on CPU (`CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1`) and NEVER touch GPUs or `tmux` directly (eliminating race conditions with autonomous training turnovers). If a reviewer requires any GPU probe not already pre-computed in `outputs/*.txt`, they bundle all GPU tasks into one request, `send_message` the Orchestrator conversation (`9de72506-78f8-4195-a46a-28c60dfaf744`) to execute on their behalf when a GPU slot opens, and end their turn to await the Orchestrator's reply (reactive wakeup, zero polling).
4. **Keep Queued Review Packs Current**: As long as a review pack has not yet been dispatched (`REVIEW_NOTES.md` absent), update its `FINDINGS_AND_METHODOLOGY.md` and `outputs/*.txt` whenever new decisive runs (`PR-XX`) refine or resolve its claims.
5. **Symmetric Counter-Audit, Plaintext Scalar Exports & CoT-Redaction Governance (`docs/REVIEWER_TRUST_AND_AUDIT_GOVERNANCE.md`)**: Never treat external proprietary model reviews as infallible or unconflicted. Pre-export all `trainer_state` scalars (`homeo_muon_wd`, `homeo_adamw_wd`, `carnot_c`, `ema_beta_eff`) into plaintext `outputs/*.txt` (and `ckpt["metrics"]`) so reviewers need not unpickle out-of-sandbox `.pt` files; after every completed external review, scan `<appDataDir>/brain/<reviewer-id>/.system_generated/logs/transcript_full.jsonl` for CoT redactions or abandoned derivations, empirically execute every testable reviewer counter-hypothesis before accepting any claim downgrade, and record the counter-audit in `reviews/<NN>_<Topic>/AUTHOR_RESPONSE_AND_COUNTER_AUDIT.md`.
