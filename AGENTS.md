# AGENTS.md — Operational Guide for Coding Agents in `polyglot`

This document defines the hardware conventions, checkpoint archiving workflow, report generation procedure, and dataset diagnostics for agents working on `polyglot` (`/home/th/src/polyglot`).

---

## 1. Dual-GPU Workstation Layout & Etiquette

This machine (`hal9001`) has two NVIDIA GPUs whose **PCI bus order** (`nvidia-smi` / `nvtop`) and **PyTorch CUDA enumeration order** (`FASTEST_FIRST`) are inverted:

| Physical GPU | `nvidia-smi` / `nvtop` | PyTorch (`torch.cuda`) | Friendly CLI `--device` | Role |
| :--- | :---: | :---: | :---: | :--- |
| **NVIDIA GeForce RTX 5090** (Blackwell `sm_120`, 32 GB) | `Device 0` | `cuda:1` | `--device 5090` (`auto`) | Primary training GPU (`~335k–368k tok/s` BF16) |
| **NVIDIA GeForce RTX 4090** (Ada `sm_89`, 24 GB) | `Device 1` | `cuda:0` | `--device 4090` | Evaluation, report backfilling, canary probes & tests |

- **Never disturb an active training run on the RTX 5090**:
  - For CLI inference, evaluation, or report generation while the 5090 is training, always pass `--device 4090` (or `--device cpu`).
  - For `pytest` runs that include CUDA tests while the 5090 is active, restrict visibility to the 4090 in PCI bus order:
    ```bash
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 .venv/bin/pytest -q
    ```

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

---

## 3. Retired Checkpoint Archiving (`/run/media/th/Library/scratch`)

Internal NVMe SSD free space is limited (~90 GB), whereas an **8 TB external USB magnetic disk** is mounted at `/run/media/th/Library` (`>6 TB` free).

- **Archive Root**: `/run/media/th/Library/scratch/polyglot/checkpoints/<run_name>/`
- **Automatic Zero-Stall Retirement During Training**:
  - Set `training.archive_dir: /run/media/th/Library/scratch/polyglot/checkpoints` and `training.save_every: 1000` (matching `eval_every: 1000`) in YAML presets.
  - Every `save_every` (`1,000`) steps, `Trainer` atomically renames the outgoing `latest.pt` on the local NVMe SSD (`<0.1 ms`) and moves it to `/run/media/th/Library/scratch/polyglot/checkpoints/<run_name>/step_XXXXXX.pt` on a background thread (`ThreadPoolExecutor(max_workers=1)`).
  - Local NVMe usage stays capped at `best.pt` + `latest.pt` (`~1.2 GB` per active run), GPU training never stalls on USB magnetic disk I/O, and every 1,000-step eval checkpoint remains available for future canary backfilling or retrospective evaluation.
- **Manual Retirement of Completed Runs**:
  - Once a run finishes, `latest.pt` can be moved to `/run/media/th/Library/scratch/polyglot/checkpoints/<run_name>/step_050000.pt` while keeping `best.pt`, `config.yaml`, and `metrics.jsonl` in `checkpoints/<run_name>/`.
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

## 5. Living Research Monograph & Optimizer Laws (`docs/OPTIMIZER_LAWS_AND_DYNAMICS.md`)

All empirical findings, derived dynamical laws ($R^* \propto \sqrt{\eta/\lambda}$, $\Delta\theta^* = \sqrt{2\eta\lambda}$, power-law Decay-to-Zero angular cooling, and Muon:AdamW interface impedance matching / output inverse-temperature $\beta_{\text{out}} \propto \|e_v\|_2 \cdot \bar{\gamma}_{\text{dec}}$), internal SVD/Frobenius audits, and sub-surface qualitative logit analyses (such as the Danish directional particle `"hen"` probe) are maintained in `docs/OPTIMIZER_LAWS_AND_DYNAMICS.md`. Update this document whenever new controlled ablations or theoretical refinements are completed.
