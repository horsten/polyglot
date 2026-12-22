"""Integration tests exercising the `polyglot` Typer CLI commands end-to-end."""

import json
from pathlib import Path

from typer.testing import CliRunner

from polyglot.cli import app

runner = CliRunner()


def test_cli_inspect_default_60m_and_overrides() -> None:
    res = runner.invoke(app, ["inspect", "--config", "configs/default_60m.yaml"])
    assert res.exit_code == 0, res.stdout
    assert "60,309,504" in res.stdout
    assert "Muon" in res.stdout
    assert "AdamW" in res.stdout

    res_pe = runner.invoke(app, ["inspect", "--config", "configs/polar_express_60m.yaml"])
    assert res_pe.exit_code == 0, res_pe.stdout
    assert "polar_express(16)" in res_pe.stdout
    assert "normuon" in res_pe.stdout

    res_override = runner.invoke(
        app,
        ["inspect", "--set", "model.ffn_type=gelu", "--set", "model.norm_type=layernorm"],
    )
    assert res_override.exit_code == 0, res_override.stdout
    assert "gelu/layernorm/rope" in res_override.stdout


def test_cli_prepare_train_translate_and_evaluate_pipeline(tmp_path: Path) -> None:
    corpus_file = tmp_path / "corpus.jsonl"
    pairs = [
        ("Hej København, hvordan går det?", "Hello Copenhagen, how are things?"),
        ("Rødgrød med fløde er lækkert.", "Red berry pudding with cream is delicious."),
        ("Vi træner med Muon og AdamW.", "We train with Muon and AdamW."),
        ("Dansk og engelsk oversættelse.", "Danish and English translation."),
    ]
    with corpus_file.open("w", encoding="utf-8") as handle:
        for i in range(30):
            da, en = pairs[i % len(pairs)]
            handle.write(json.dumps({"da": da, "en": en}, ensure_ascii=False) + "\n")

    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "ckpts"
    archive_dir = tmp_path / "archive"
    overrides = [
        "--set", f"data.dataset_name={corpus_file}",
        "--set", f"data.data_dir={data_dir}",
        "--set", "data.deduplicate=false",
        "--set", "data.min_token_frequency=1",
        "--set", "data.num_workers=0",
        "--set", "model.vocab_size=320",
        "--set", "model.d_model=64",
        "--set", "model.n_heads=4",
        "--set", "model.n_encoder_layers=1",
        "--set", "model.n_decoder_layers=1",
        "--set", "model.d_ff=128",
        "--set", "model.max_seq_len=48",
        "--set", f"training.output_dir={ckpt_dir}",
        "--set", f"training.archive_dir={archive_dir}",
        "--set", "training.max_tokens_per_batch=512",
        "--set", "training.grad_accum_steps=1",
        "--set", "training.eval_every=2",
        "--set", "training.save_every=2",
        "--set", "training.eval_bleu_samples=2",
        "--set", "optim.warmup_steps=2",
    ]

    # 1. Prepare
    res_prep = runner.invoke(app, ["prepare", *overrides])
    assert res_prep.exit_code == 0, res_prep.stdout
    assert "320" in res_prep.stdout

    # 2. Train
    res_train = runner.invoke(
        app,
        ["train", "--device", "cpu", "--max-steps", "4", "--no-compile", *overrides],
    )
    assert res_train.exit_code == 0, res_train.stdout
    best_pt = ckpt_dir / "best.pt"
    assert best_pt.exists()
    # Verify save_every=2 retired step_000002.pt and archived final step_000004.pt externally
    archived_run_dir = archive_dir / ckpt_dir.name
    assert (archived_run_dir / "step_000002.pt").exists()
    assert (archived_run_dir / "step_000004.pt").exists()

    # 3. Inspect saved checkpoint
    res_inspect_ckpt = runner.invoke(app, ["inspect", "--checkpoint", str(best_pt)])
    assert res_inspect_ckpt.exit_code == 0, res_inspect_ckpt.stdout
    assert "Checkpoint info" in res_inspect_ckpt.stdout

    # 4. Translate single sentence (--raw) and batch file
    res_tr = runner.invoke(
        app,
        [
            "translate",
            "Hej København, hvordan går det?",
            "--checkpoint", str(best_pt),
            "--device", "cpu",
            "--beams", "2",
            "--max-new-tokens", "12",
            "--raw",
        ],
    )
    assert res_tr.exit_code == 0, res_tr.stdout

    batch_in = tmp_path / "in.txt"
    batch_out = tmp_path / "out.txt"
    batch_in.write_text("Hello Copenhagen!\nWe train with Muon.\n", encoding="utf-8")
    res_batch = runner.invoke(
        app,
        [
            "translate",
            "--checkpoint", str(best_pt),
            "--input", str(batch_in),
            "--output", str(batch_out),
            "--to", "da",
            "--device", "cpu",
            "--beams", "1",
            "--max-new-tokens", "12",
        ],
    )
    assert res_batch.exit_code == 0, res_batch.stdout
    assert batch_out.exists()
    assert len(batch_out.read_text(encoding="utf-8").splitlines()) == 2

    # 5. Evaluate SacreBLEU & chrF2++
    res_eval = runner.invoke(
        app,
        [
            "evaluate",
            "--checkpoint", str(best_pt),
            "--split", "test",
            "--beams", "1",
            "--device", "cpu",
        ],
    )
    assert res_eval.exit_code == 0, res_eval.stdout
    assert "SacreBLEU" in res_eval.stdout
    assert "chrF2++" in res_eval.stdout

    # 6. Head-to-head `--compare` evaluation against latest.pt
    res_cmp = runner.invoke(
        app,
        [
            "evaluate",
            "--checkpoint", str(best_pt),
            "--compare", str(ckpt_dir / "latest.pt"),
            "--split", "test",
            "--beams", "1",
            "--device", "cpu",
        ],
    )
    assert res_cmp.exit_code == 0, res_cmp.stdout
    assert "Delta (B - A)" in res_cmp.stdout

    # 7. Export side-by-side HTML & Markdown canary comparison report (default --no-backfill)
    # Simulate a historical step-2 eval logged before new canary prompts were added:
    metrics_path = ckpt_dir / "metrics.jsonl"
    patched_lines = []
    for raw_line in metrics_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(raw_line)
        if row.get("type") == "eval" and row.get("step") == 2:
            row.pop("canaries", None)
        patched_lines.append(json.dumps(row))
    metrics_path.write_text("\n".join(patched_lines) + "\n", encoding="utf-8")

    html_report = tmp_path / "report.html"
    md_report = tmp_path / "report.md"
    res_rep = runner.invoke(
        app,
        [
            "report",
            str(ckpt_dir),
            "--html", str(html_report),
            "--markdown", str(md_report),
            "--archive-dir", str(archive_dir),
            "--beams", "1",
            "--device", "cpu",
        ],
    )
    assert res_rep.exit_code == 0, res_rep.stdout
    assert html_report.exists()
    assert md_report.exists()
    md_text = md_report.read_text(encoding="utf-8")
    assert "Side-by-Side Canary" in md_text
    assert "5-Axis Linguistic & Reasoning Capability Profile" in md_text
    assert md_text.count("## 1b. 5-Axis Linguistic & Reasoning Capability Profile") == 1
    assert "Epochs (Steps/Ep)" in md_text
    assert "Saved Checkpoints Head-to-Head" in md_text
    html_text = html_report.read_text(encoding="utf-8")
    assert "Validation NLL Loss vs. Step" in html_text
    assert 'id="reasoning-chart"' in html_text
    assert 'id="cap-axis-group"' in html_text
    assert 'data-capaxis="anchor_5axes"' in html_text
    assert 'data-cat="semantic"' in html_text
    assert 'data-cat="lexical"' in html_text
    assert 'data-xaxis="epoch"' in html_text
    assert 'data-xaxis="log_epoch"' in html_text
    assert 'id="run-toggle-bar"' in html_text
    assert 'id="module-tabs"' in html_text
    assert 'data-mod="matrix"' in html_text
    assert 'data-yzoom="endgame"' in html_text
    assert 'id="xwin-group"' in html_text
    assert 'id="reset-zoom-btn"' in html_text
    assert 'data-lmode="delta"' in html_text
    assert "polyglot_report_ui_state_v1" in html_text
    assert ckpt_dir.name in html_text
    cache_file = ckpt_dir / "backfill_cache.json"
    assert cache_file.exists()
    # Default (--no-backfill) caches saved_beams for best.pt, without scanning step_*.pt into greedy_steps
    cache_default = json.loads(cache_file.read_text(encoding="utf-8"))
    assert cache_default.get("greedy_steps") == {}

    # Passing --backfill explicitly populates historical greedy_steps from archived step_*.pt
    res_rep_bf = runner.invoke(
        app,
        [
            "report",
            str(ckpt_dir),
            "--html", str(html_report),
            "--markdown", str(md_report),
            "--archive-dir", str(archive_dir),
            "--beams", "1",
            "--device", "cpu",
            "--backfill",
        ],
    )
    assert res_rep_bf.exit_code == 0, res_rep_bf.stdout
    cache_bf = json.loads(cache_file.read_text(encoding="utf-8"))
    assert "2" in cache_bf.get("greedy_steps", {})
    assert len(cache_bf["greedy_steps"]["2"]) >= 14

    # 8. Audit corpus coverage (OOV vs. reasoning diagnostic)
    res_cov = runner.invoke(
        app,
        [
            "coverage",
            "Rødgrød med fløde",
            "--set", f"data.data_dir={data_dir}",
            "--set", "model.vocab_size=320",
            "--set", "model.max_seq_len=48",
        ],
    )
    assert res_cov.exit_code == 0, res_cov.stdout
    assert "Rødgrød" in res_cov.stdout
    assert "Red berry pudding" in res_cov.stdout
