"""Unit tests for Polyglot's configuration system and CLI overrides."""

from pathlib import Path

import pytest

from polyglot.config import ModelConfig, PolyglotConfig, load_config


def test_default_config_is_valid() -> None:
    cfg = PolyglotConfig()
    assert cfg.model.vocab_size == 16_384
    assert cfg.model.d_model == 512
    assert cfg.model.head_dim == 64
    assert cfg.model.effective_kv_heads == 8
    assert cfg.optim.adamw_betas == (0.9, 0.95)


def test_yaml_presets_load_cleanly() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for name in ("default_60m.yaml", "small_15m.yaml", "tiny_debug.yaml"):
        cfg = load_config(repo_root / "configs" / name)
        assert cfg.model.d_model % cfg.model.n_heads == 0


def test_yaml_round_trip(tmp_path: Path) -> None:
    cfg = PolyglotConfig()
    yaml_file = tmp_path / "roundtrip.yaml"
    cfg.save_yaml(yaml_file)
    reloaded = PolyglotConfig.from_yaml(yaml_file)
    assert reloaded == cfg
    assert isinstance(reloaded.optim.adamw_betas, tuple)


def test_cli_overrides_types_and_validation() -> None:
    cfg = load_config(
        overrides=[
            "model.d_model=768",
            "model.n_heads=12",
            "model.n_kv_heads=4",
            "training.compile=false",
            "optim.muon_lr=0.015",
            "data.max_train_pairs=10000",
        ]
    )
    assert cfg.model.d_model == 768
    assert cfg.model.n_heads == 12
    assert cfg.model.effective_kv_heads == 4
    assert cfg.training.compile is False
    assert cfg.optim.muon_lr == pytest.approx(0.015)
    assert cfg.data.max_train_pairs == 10_000


def test_invalid_head_divisibility_raises() -> None:
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(d_model=512, n_heads=6)


def test_invalid_override_key_raises() -> None:
    cfg = PolyglotConfig()
    with pytest.raises(KeyError):
        cfg.apply_overrides(["model.nonexistent_field=123"])


def test_benchmark_canary_suite_and_five_axis_scoring() -> None:
    from polyglot.config import default_canary_prompts
    from polyglot.reporting import (
        BENCHMARK_PROMPT_SPECS,
        CAPABILITY_AXES,
        _SUPERSEDED_PROMPT_SRCS,
        _classify_prompt,
        compute_axis_scores,
        evaluate_prompt_hypothesis,
    )

    cfg = PolyglotConfig()
    assert cfg.training.save_every == 1_000
    canaries = default_canary_prompts()
    assert len(canaries) == 30
    assert sum(1 for c in canaries if c["to"] == "da") == 15
    assert sum(1 for c in canaries if c["to"] == "en") == 15

    assert len(BENCHMARK_PROMPT_SPECS) == 32
    for spec in BENCHMARK_PROMPT_SPECS:
        assert set(spec["axes"].keys()) == set(CAPABILITY_AXES)
        assert all(0 <= spec["axes"][ax] <= 5 for ax in CAPABILITY_AXES)
        assert spec["reference"]

    # Check flagship preset configs all archive every 1,000 steps with 30 curated canaries
    repo_root = Path(__file__).resolve().parents[1]
    for preset in (
        "flagship_hybrid_120k.yaml",
        "flagship_hybrid_200k.yaml",
        "flagship_linear_tempered_120k.yaml",
        "flagship_synth_200k.yaml",
        "flagship_tempered_120k.yaml",
        "flagship_tempered_200k.yaml",
        "flagship_tempered_decoupled_120k.yaml",
    ):
        fcfg = load_config(repo_root / "configs" / preset)
        assert fcfg.training.save_every == 1_000
        assert len(fcfg.training.canary_prompts) == 30

    # Verify multi-tier credit (1.0 good vs. 0.0 false-friend / coreference trap)
    src_doc = "The doctor asked Thomas to take off his shirt so he could listen to his heart."
    c_good, b_good = evaluate_prompt_hypothesis(
        "en->da",
        src_doc,
        "Lægen bad Thomas om at tage skjorten af, så han kunne lytte til hans hjerte.",
    )
    assert c_good == 1.0
    assert any(b["kind"] == "good" for b in b_good)

    c_trap, b_trap = evaluate_prompt_hypothesis(
        "en->da",
        src_doc,
        "Lægen bad Thomas om at tage hans skjorte af, så han kunne lytte til sit hjerte.",
    )
    assert c_trap == 0.0
    assert any(b["kind"] == "warn" for b in b_trap)

    src_grin = (
        "Alle ved bordet grinede så højt af hendes historie, "
        "at hun måtte vente et øjeblik med at fortsætte."
    )
    c_grin_ok, _ = evaluate_prompt_hypothesis(
        "da->en",
        src_grin,
        "Everyone at the table laughed so loudly at her story that she had to wait a moment before continuing.",
    )
    c_grin_trap, b_grin_trap = evaluate_prompt_hypothesis(
        "da->en",
        src_grin,
        "Everyone at the table grinned so loudly of her story that she had to wait a moment with continuing.",
    )
    assert c_grin_ok == 1.0
    assert c_grin_trap == 0.0
    assert any(b["kind"] == "warn" for b in b_grin_trap)

    # Verify 5-axis capability aggregation over reference translations
    prompts = [
        _classify_prompt(s["direction"], s["src"], i)
        for i, s in enumerate(BENCHMARK_PROMPT_SPECS)
    ]
    ref_trans = {f"{s['direction']}::{s['src']}": s["reference"] for s in BENCHMARK_PROMPT_SPECS}
    scores, credits, _ = compute_axis_scores(prompts, ref_trans)
    assert scores["evaluated"] == 32.0
    assert scores["composite"] == pytest.approx(100.0)
    for ax in CAPABILITY_AXES:
        assert scores[ax] == pytest.approx(100.0)
    assert all(v == 1.0 for v in credits.values())

    # Verify the 3 corpus-fair replacement probes grade ✓ vs ⚠ traps accurately
    assert len(_SUPERSEDED_PROMPT_SRCS) == 3
    c_fluer_ok, _ = evaluate_prompt_hypothesis(
        "da->en",
        "Hvis vi henter pakken på vej hjem fra arbejde, kan vi slå to fluer med ét smæk.",
        "If we pick up the package on the way home from work, we can kill two birds with one stone.",
    )
    c_fluer_trap, b_fluer_trap = evaluate_prompt_hypothesis(
        "da->en",
        "Hvis vi henter pakken på vej hjem fra arbejde, kan vi slå to fluer med ét smæk.",
        "If we pick up the package on the way home from work, we can hit two flies with one blow.",
    )
    assert c_fluer_ok == 1.0
    assert c_fluer_trap == 0.0
    assert any(b["kind"] == "warn" for b in b_fluer_trap)


def test_trainer_mid_epoch_resume_fast_forwards_batches_and_updates_canaries(tmp_path: Path) -> None:
    import json
    import torch
    from polyglot.training.trainer import Trainer

    corpus_file = tmp_path / "corpus.jsonl"
    with corpus_file.open("w", encoding="utf-8") as handle:
        for i in range(24):
            handle.write(
                json.dumps({"da": f"Dansk sætning nummer {i}.", "en": f"English sentence number {i}."})
                + "\n"
            )

    def _make_cfg(max_steps: int, canaries: list[dict[str, str]]) -> PolyglotConfig:
        cfg = load_config(
            overrides=[
                f"data.dataset_name={corpus_file}",
                f"data.data_dir={tmp_path / 'data'}",
                "data.deduplicate=false",
                "data.min_token_frequency=1",
                "data.num_workers=0",
                "model.vocab_size=320",
                "model.d_model=64",
                "model.n_heads=4",
                "model.n_encoder_layers=1",
                "model.n_decoder_layers=1",
                "model.d_ff=128",
                "model.max_seq_len=32",
                "training.device=cpu",
                "training.compile=false",
                f"training.output_dir={tmp_path / 'ckpt_split'}",
                "training.batch_size=4",
                f"training.max_steps={max_steps}",
                "training.eval_every=2",
                "training.save_every=2",
                "training.eval_bleu_samples=2",
                "optim.warmup_steps=1",
            ]
        )
        cfg.training.canary_prompts = canaries
        return cfg

    # Reference uninterrupted 4-step batch sequence
    ref_cfg = _make_cfg(4, [{"to": "da", "text": "Hello world"}])
    ref_cfg.training.output_dir = str(tmp_path / "ckpt_uninterrupted")
    t_full = Trainer(ref_cfg)
    it_full = t_full._infinite_train_batches()
    full_batches = [next(it_full).src_ids.clone() for _ in range(5)]

    # Leg 1: Train 2 steps (mid-epoch, since 20 train pairs * 2 dirs / batch_size 4 = 10 batches/ep)
    cfg1 = _make_cfg(2, [{"to": "da", "text": "Hello world"}])
    t1 = Trainer(cfg1)
    t1.train()
    latest_pt = tmp_path / "ckpt_split" / "latest.pt"
    assert latest_pt.exists()

    # Leg 2: Resume from step 2 -> 4 with EXPANDED canary_prompts
    cfg2 = _make_cfg(
        4,
        [
            {"to": "da", "text": "Hello world"},
            {"to": "en", "text": "Dansk sætning nummer 1."},
        ],
    )
    t2 = Trainer(cfg2, resume_from=latest_pt)
    assert t2.start_step == 2
    it_resumed = t2._infinite_train_batches()
    resumed_batches = [next(it_resumed).src_ids.clone() for _ in range(3)]
    for b_expected, b_actual in zip(full_batches[2:5], resumed_batches, strict=True):
        assert torch.equal(b_expected, b_actual)

    res_metrics = t2.train()
    assert len(res_metrics["canaries"]) == 2


def test_report_verbose_data_audit_and_backfill_readiness(tmp_path: Path) -> None:
    import shutil
    from typer.testing import CliRunner
    from polyglot.cli import app
    from polyglot.training.trainer import Trainer

    corpus_file = tmp_path / "corpus.jsonl"
    corpus_file.write_text(
        "\n".join(
            f'{{"da": "Dansk tekst {i}.", "en": "English text {i}."}}' for i in range(16)
        )
        + "\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "runs" / "demo_run"
    arch_root = tmp_path / "archive"
    cfg = load_config(
        overrides=[
            f"data.dataset_name={corpus_file}",
            f"data.data_dir={tmp_path / 'data'}",
            "data.deduplicate=false",
            "data.min_token_frequency=1",
            "data.num_workers=0",
            "model.vocab_size=320",
            "model.d_model=64",
            "model.n_heads=4",
            "model.n_encoder_layers=1",
            "model.n_decoder_layers=1",
            "model.d_ff=128",
            "model.max_seq_len=32",
            "training.device=cpu",
            "training.compile=false",
            f"training.output_dir={run_dir}",
            "training.batch_size=4",
            "training.max_steps=2",
            "training.eval_every=2",
            "training.save_every=2",
            "training.eval_bleu_samples=2",
            "optim.warmup_steps=1",
        ]
    )
    cfg.training.canary_prompts = [{"to": "da", "text": "Hello world"}]
    Trainer(cfg).train()

    # Copy best.pt into archive as step_000002.pt so it's missing the 29 other canonical prompts
    (arch_root / "demo_run").mkdir(parents=True)
    shutil.copy2(run_dir / "best.pt", arch_root / "demo_run" / "step_000002.pt")

    runner = CliRunner()
    html_out = tmp_path / "out.html"
    md_out = tmp_path / "out.md"

    # 1. Default `--no-backfill --verbose`: decodes best.pt once & flags pending archive backfill
    r1 = runner.invoke(
        app,
        [
            "report",
            str(run_dir),
            "--html",
            str(html_out),
            "--markdown",
            str(md_out),
            "--archive-dir",
            str(arch_root),
            "--device",
            "cpu",
            "--beams",
            "1",
            "--verbose",
        ],
    )
    assert r1.exit_code == 0, r1.output
    norm1 = " ".join(r1.output.split())
    assert "Data Sources, Cache & Backfill Audit" in norm1
    assert "Needs" in norm1 and "--backfill: 1" in norm1
    assert "Backfill available: 1 checkpoint(s)" in norm1

    # 2. Second run with `--backfill --verbose`: best.pt is now cached & step_000002.pt backfills
    r2 = runner.invoke(
        app,
        [
            "report",
            str(run_dir),
            "--html",
            str(html_out),
            "--markdown",
            str(md_out),
            "--archive-dir",
            str(arch_root),
            "--device",
            "cpu",
            "--beams",
            "1",
            "--backfill",
            "--verbose",
        ],
    )
    assert r2.exit_code == 0, r2.output
    norm2 = " ".join(r2.output.split())
    assert "cached" in norm2
    assert "Backfilled" in norm2
    assert "Complete" in norm2
    html_text = html_out.read_text(encoding="utf-8")
    assert "--run-star: #ffe600;" in html_text
    assert "STAR_COLOR_RGB = [255, 230, 0]" in html_text
    assert "baseStrokeW = (0.78 + 0.87 * zT) * strokeScale" in html_text


def test_atomic_latest_save_hardlinked_best_and_sigint_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import signal
    import torch
    from polyglot.checkpoint import load_checkpoint, save_checkpoint
    from polyglot.training.trainer import Trainer

    corpus_file = tmp_path / "corpus.jsonl"
    corpus_file.write_text(
        "\n".join(
            f'{{"da": "Dansk sætning {i}.", "en": "English sentence {i}."}}' for i in range(20)
        )
        + "\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "ckpt_atomic"
    arch_dir = tmp_path / "arch_atomic"

    cfg = load_config(
        overrides=[
            f"data.dataset_name={corpus_file}",
            f"data.data_dir={tmp_path / 'data'}",
            "data.deduplicate=false",
            "data.min_token_frequency=1",
            "data.num_workers=0",
            "model.vocab_size=320",
            "model.d_model=64",
            "model.n_heads=4",
            "model.n_encoder_layers=1",
            "model.n_decoder_layers=1",
            "model.d_ff=128",
            "model.max_seq_len=32",
            "training.device=cpu",
            "training.compile=false",
            f"training.output_dir={run_dir}",
            f"training.archive_dir={arch_dir}",
            "training.batch_size=4",
            "training.max_steps=4",
            "training.eval_every=1",
            "training.save_every=1",
            "training.eval_bleu_samples=2",
            "optim.warmup_steps=1",
        ]
    )
    cfg.training.canary_prompts = []

    # 1. Verify SIGINT arriving mid-save finishes step 1's latest.pt & hardlinked best.pt cleanly
    trainer = Trainer(cfg)
    real_torch_save = torch.save
    sent_sigint = False

    def _save_with_sigint(obj: object, f: object, *args: object, **kwargs: object) -> None:
        nonlocal sent_sigint
        real_torch_save(obj, f, *args, **kwargs)
        if not sent_sigint:
            sent_sigint = True
            os.kill(os.getpid(), signal.SIGINT)

    monkeypatch.setattr(torch, "save", _save_with_sigint)
    trainer.train()
    monkeypatch.setattr(torch, "save", real_torch_save)

    latest_pt = run_dir / "latest.pt"
    best_pt = run_dir / "best.pt"
    assert latest_pt.exists() and best_pt.exists()
    assert not list(run_dir.glob("*.tmp.pt"))
    # best.pt must be hardlinked to the exact same inode as latest.pt (zero duplicate NVMe write!)
    assert best_pt.stat().st_ino == latest_pt.stat().st_ino
    _, _, _, meta1 = load_checkpoint(latest_pt, device="cpu")
    assert meta1["step"] == 1

    # 2. Verify a failed write to `latest.tmp.pt` NEVER unlinks or corrupts existing `latest.pt`
    def _failing_torch_save(obj: object, f: object, *args: object, **kwargs: object) -> None:
        Path(str(f)).write_bytes(b"partial")
        raise RuntimeError("simulated interrupted disk write")

    monkeypatch.setattr(torch, "save", _failing_torch_save)
    with pytest.raises(RuntimeError, match="simulated interrupted"):
        save_checkpoint(
            latest_pt,
            model=trainer.raw_model,
            tokenizer=trainer.tokenizer,
            cfg=cfg,
            step=2,
        )
    monkeypatch.setattr(torch, "save", real_torch_save)

    assert latest_pt.exists()
    assert not list(run_dir.glob("*.tmp.pt"))
    _, _, _, meta_still_1 = load_checkpoint(latest_pt, device="cpu")
    assert meta_still_1["step"] == 1

    # 3. Verify subsequent non-best `latest.pt` save rotates onto a new inode without mutating `best.pt`
    best_ino_step1 = best_pt.stat().st_ino
    trainer2 = Trainer(cfg, resume_from=latest_pt)
    trainer2.best_val_loss = -1.0  # guarantee step 2 is NOT a new best
    cfg.training.max_steps = 2
    trainer2.train()

    assert best_pt.stat().st_ino == best_ino_step1
    assert latest_pt.stat().st_ino != best_ino_step1
    assert (arch_dir / "ckpt_atomic" / "step_000001.pt").exists()
    _, _, _, meta_best = load_checkpoint(best_pt, device="cpu")
    _, _, _, meta_latest = load_checkpoint(latest_pt, device="cpu")
    assert meta_best["step"] == 1
    assert meta_latest["step"] == 2


def test_load_checkpoint_releases_all_untyped_storages_without_leak(tmp_path: Path) -> None:
    import gc
    import torch
    from polyglot.checkpoint import load_checkpoint, save_checkpoint
    from polyglot.model import Seq2SeqTransformer
    from polyglot.optim import HybridMuonAdamW
    from polyglot.tokenizer import PolyglotTokenizer

    cfg = load_config(
        overrides=[
            "model.vocab_size=320",
            "model.d_model=64",
            "model.n_heads=4",
            "model.n_encoder_layers=1",
            "model.n_decoder_layers=1",
            "model.d_ff=128",
            "model.max_seq_len=32",
        ]
    )
    tok = PolyglotTokenizer.train_from_iterator(
        ["Dansk test sætning.", "English test sentence."],
        vocab_size=320,
        min_frequency=1,
    )
    cfg.model.vocab_size = tok.vocab_size
    ref_model = Seq2SeqTransformer(cfg.model, pad_id=tok.pad_id)
    opt = HybridMuonAdamW(ref_model, cfg.optim, compile_muon=False)
    src = torch.randint(1, tok.vocab_size, (2, 8))
    tgt = torch.randint(1, tok.vocab_size, (2, 8))
    out = ref_model(src, tgt, labels=tgt)
    assert out.loss is not None
    out.loss.backward()
    opt.step()

    ckpt_file = tmp_path / "leak_probe.pt"
    save_checkpoint(
        ckpt_file,
        model=ref_model,
        tokenizer=tok,
        cfg=cfg,
        optimizer=opt,
        step=10,
        epoch=1,
        best_val_loss=2.5,
    )
    ref_sd = {k: v.clone() for k, v in ref_model.state_dict().items()}
    del out, src, tgt, opt, ref_model
    gc.collect()

    def _storage_bytes() -> int:
        return sum(
            o.nbytes()
            for o in gc.get_objects()
            if type(o) is torch.UntypedStorage
        )

    baseline_bytes = _storage_bytes()

    # Repeatedly load both `include_optimizer=False` (selective zip) and `include_optimizer=True`
    for idx in range(8):
        m, t, c, meta = load_checkpoint(
            ckpt_file,
            device="cpu",
            include_optimizer=(idx % 2 == 1),
        )
        if idx == 0:
            for k, v in ref_sd.items():
                assert torch.equal(v, m.state_dict()[k])
            assert m.lm_head.weight is m.shared_embedding.weight
        del m, t, c, meta
        gc.collect()

    del ref_sd
    gc.collect()
    assert _storage_bytes() <= baseline_bytes


def test_decoupled_adamw_schedule_and_cooldown_probe_override(tmp_path: Path) -> None:
    from polyglot.model import Seq2SeqTransformer
    from polyglot.optim.muon import HybridMuonAdamW
    from polyglot.optim.scheduler import LRSchedule
    from polyglot.reporting import _describe_optimizer

    cfg = load_config(
        overrides=[
            "model.vocab_size=320",
            "model.d_model=64",
            "model.n_heads=4",
            "model.n_encoder_layers=1",
            "model.n_decoder_layers=1",
            "model.d_ff=128",
            "optim.muon_lr=0.0175",
            "optim.muon_weight_decay=0.025",
            "optim.muon_wd_schedule=coupled_lr",
            "optim.muon_wd_min_ratio=0.35",
            "optim.adamw_lr=0.0015",
            "optim.scheduler=wsd_power",
            "optim.wsd_power=1.5",
            "optim.adamw_scheduler=wsd_linear",
            "optim.warmup_steps=100",
            "optim.decay_ratio=1.0",
            "optim.min_lr_ratio=0.0",
        ]
    )
    yaml_path = tmp_path / "decoupled.yaml"
    cfg.save_yaml(yaml_path)
    reloaded = PolyglotConfig.from_yaml(yaml_path)
    assert reloaded == cfg

    sched = LRSchedule(cfg.optim, max_steps=1_100)
    assert sched.is_decoupled_adamw is True

    # At midpoint of decay (step = 600 -> progress = 0.5):
    #   Muon multiplier = 0.5 ** 1.5 = 0.35355339...
    #   AdamW multiplier = 0.5 ** 1.0 = 0.5
    m_muon = sched.multiplier(600)
    m_adam = sched.adamw_multiplier(600)
    assert m_muon == pytest.approx(0.5**1.5)
    assert m_adam == pytest.approx(0.5)

    model = Seq2SeqTransformer(cfg.model, pad_id=0)
    opt = HybridMuonAdamW(model, cfg.optim, compile_muon=False)
    sched.step_optimizer(opt, 600)

    lrs = opt.current_lrs()
    assert lrs["muon"] == pytest.approx(0.0175 * (0.5**1.5))
    assert lrs["adamw"] == pytest.approx(0.0015 * 0.5)
    # Coupled Muon WD must track Muon's multiplier, not AdamW's
    assert opt.muon_opt is not None
    expected_wd = 0.025 * (0.35 + 0.65 * (0.5**1.5))
    assert opt.muon_opt.param_groups[0]["weight_decay"] == pytest.approx(expected_wd)
    assert "adamw_sched=wsd_linear" in _describe_optimizer(cfg)

    # Matched-compute cooldown probe override (`step >= 600` ramps linearly `0.36 -> 0.0` by `1,000`)
    probe_cfg = cfg.apply_overrides(
        [
            "optim.cooldown_start_step=600",
            "optim.cooldown_start_mult=0.36",
        ]
    )
    probe_sched = LRSchedule(probe_cfg.optim, max_steps=1_000)
    assert probe_sched.multiplier(600) == pytest.approx(0.36)
    assert probe_sched.multiplier(800) == pytest.approx(0.18)
    assert probe_sched.multiplier(1_000) == pytest.approx(0.0)
    assert "cooldown(600@0.36)" in _describe_optimizer(probe_cfg)

    with pytest.raises(ValueError, match="cooldown_start_step and cooldown_start_mult"):
        cfg.apply_overrides(["optim.cooldown_start_step=600"])


def test_shared_canary_prompts_include_and_composition(tmp_path: Path) -> None:
    from polyglot.config import default_canary_prompts

    repo_root = Path(__file__).resolve().parents[1]
    shared_file = repo_root / "configs" / "canary_prompts.yaml"
    assert shared_file.is_file()
    canonical = default_canary_prompts()
    assert len(canonical) == 30

    # 1. Every Seq2Seq run preset in configs/ loads cleanly and resolves to the shared 30 prompts,
    #    every Causal LLM pretrain preset (`llm_*.yaml`) resolves to the shared 16 LLM canaries,
    #    and every Causal LLM SFT preset (`sft_*.yaml`) loads cleanly as `LLMSFTConfig`.
    from polyglot.llm.config import PolyglotLLMConfig, default_llm_canaries
    from polyglot.llm.sft_trainer import LLMSFTConfig

    preset_files = [
        p
        for p in sorted((repo_root / "configs").glob("*.yaml"))
        if p.name not in ("canary_prompts.yaml", "tiebreaker_probes.yaml")
        and not p.name.startswith(("llm_", "sft_"))
    ]
    assert len(preset_files) >= 17
    for p in preset_files:
        loaded = load_config(p)
        assert loaded.training.canary_prompts == canonical

    llm_canonical = default_llm_canaries()
    llm_presets = [
        p
        for p in sorted((repo_root / "configs").glob("llm_*.yaml"))
        if p.name != "llm_canaries.yaml"
    ]
    assert len(llm_presets) >= 20
    for p in llm_presets:
        loaded_llm = PolyglotLLMConfig.from_yaml(p)
        assert loaded_llm.training.canary_prompts == llm_canonical

    sft_presets = sorted((repo_root / "configs").glob("sft_*.yaml"))
    assert len(sft_presets) >= 2
    for p in sft_presets:
        loaded_sft = LLMSFTConfig.from_yaml(p)
        assert len(loaded_sft.training.sample_prompts) >= 1

    # 2. Composable `- include:` + custom inline prompt + deduplication + nested include
    sub_inc = tmp_path / "extra_probes.yaml"
    sub_inc.write_text(
        "canary_prompts:\n"
        '  - to: da\n    text: "Extra probe from nested file."\n'
        f'  - to: da\n    text: "{canonical[0]["text"]}"\n',  # duplicate of canonical[0]
        encoding="utf-8",
    )
    run_yaml = tmp_path / "custom_run.yaml"
    run_yaml.write_text(
        "training:\n"
        "  canary_prompts:\n"
        "    - include: canary_prompts.yaml\n"
        "    - include: extra_probes.yaml\n"
        '    - to: en\n      text: "Ekstra dansk sætning kun for dette run."\n',
        encoding="utf-8",
    )
    custom_cfg = load_config(run_yaml)
    assert len(custom_cfg.training.canary_prompts) == 32
    assert custom_cfg.training.canary_prompts[:30] == canonical
    assert custom_cfg.training.canary_prompts[30] == {
        "to": "da",
        "text": "Extra probe from nested file.",
    }
    assert custom_cfg.training.canary_prompts[31] == {
        "to": "en",
        "text": "Ekstra dansk sætning kun for dette run.",
    }

    # 3. Scalar `canary_prompts: <path>` in YAML and via CLI `--set`
    scalar_yaml = tmp_path / "scalar_run.yaml"
    scalar_yaml.write_text(
        "training:\n  canary_prompts: extra_probes.yaml\n",
        encoding="utf-8",
    )
    scalar_cfg = load_config(scalar_yaml)
    assert len(scalar_cfg.training.canary_prompts) == 2

    cli_cfg = load_config(overrides=[f"training.canary_prompts={sub_inc}"])
    assert len(cli_cfg.training.canary_prompts) == 2

    # 4. Circular include detection & missing file handling
    cyc_a = tmp_path / "cyc_a.yaml"
    cyc_b = tmp_path / "cyc_b.yaml"
    cyc_a.write_text("canary_prompts:\n  - include: cyc_b.yaml\n", encoding="utf-8")
    cyc_b.write_text("canary_prompts:\n  - include: cyc_a.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Circular canary_prompts include"):
        load_config(overrides=[f"training.canary_prompts={cyc_a}"])

    with pytest.raises(FileNotFoundError, match="not found"):
        load_config(overrides=["training.canary_prompts=nonexistent_prompts_file.yaml"])


def test_decoupled_reheat_resurrection_schedule() -> None:
    from polyglot.model import Seq2SeqTransformer
    from polyglot.optim.muon import HybridMuonAdamW
    from polyglot.optim.scheduler import LRSchedule
    from polyglot.reporting import _describe_optimizer

    cfg = load_config("configs/probe_tempered_resurrect_300k.yaml")
    sched = LRSchedule(cfg.optim, max_steps=cfg.training.max_steps)
    assert sched.is_decoupled_adamw

    # At 0-indexed step=190_000 (done_step=190_001), Muon skips warmup onto 300k (1-p)^1.5 curve
    # while AdamW starts 1/3000th above reheat_start_mult=0.011395
    m_muon_0 = sched.multiplier(190_000)
    m_adam_0 = sched.adamw_multiplier(190_000)
    p_190k = (190_000 - 2_500) / float(300_000 - 2_500)
    expected_base = (1.0 - p_190k) ** 1.5
    assert abs(m_muon_0 - expected_base) < 1e-12
    assert abs(m_adam_0 - ((2999 / 3000) * 0.011395 + (1 / 3000) * expected_base)) < 1e-12
    assert m_adam_0 < 0.012 < 0.20 < m_muon_0

    # At step=192_999 (done_step=193_000, elapsed=3000) and beyond, AdamW locks onto Muon's curve
    for s in (192_999, 193_000, 240_000, 299_999):
        assert abs(sched.adamw_multiplier(s) - sched.multiplier(s)) < 1e-12

    # Verify HybridMuonAdamW applies decoupled LRs while keeping coupled WD tied to Muon's multiplier
    small_cfg = load_config(
        "configs/probe_tempered_resurrect_300k.yaml",
        overrides=[
            "model.vocab_size=320",
            "model.d_model=64",
            "model.n_heads=4",
            "model.n_encoder_layers=1",
            "model.n_decoder_layers=1",
            "model.d_ff=128",
        ],
    )
    model = Seq2SeqTransformer(small_cfg.model, pad_id=0)
    opt = HybridMuonAdamW(model, small_cfg.optim, compile_muon=False)
    sched.step_optimizer(opt, 190_000)
    lrs = opt.current_lrs()
    assert abs(lrs["muon"] - 0.0175 * m_muon_0) < 1e-12
    assert abs(lrs["adamw"] - 0.0015 * m_adam_0) < 1e-12
    desc = _describe_optimizer(small_cfg)
    assert "reheat@190000(muon_w=0,adamw_w=3000)" in desc


def test_existing_run_guard_blocks_accidental_overwrite_and_allows_resume_or_overwrite(
    tmp_path: Path,
) -> None:
    from typer.testing import CliRunner
    from polyglot.cli import app
    from polyglot.training.trainer import Trainer

    corpus_file = tmp_path / "corpus.jsonl"
    corpus_file.write_text(
        "\n".join(
            f'{{"da": "Dansk tekst {i}.", "en": "English text {i}."}}' for i in range(16)
        )
        + "\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "guarded_run"
    base_overrides = [
        f"data.dataset_name={corpus_file}",
        f"data.data_dir={tmp_path / 'data'}",
        "data.deduplicate=false",
        "data.min_token_frequency=1",
        "data.num_workers=0",
        "model.vocab_size=320",
        "model.d_model=64",
        "model.n_heads=4",
        "model.n_encoder_layers=1",
        "model.n_decoder_layers=1",
        "model.d_ff=128",
        "model.max_seq_len=32",
        "training.device=cpu",
        "training.compile=false",
        f"training.output_dir={run_dir}",
        "training.batch_size=4",
        "training.max_steps=2",
        "training.eval_every=2",
        "training.save_every=2",
        "training.eval_bleu_samples=0",
        "optim.warmup_steps=1",
    ]
    cfg = load_config(overrides=base_overrides)
    cfg.training.canary_prompts = []
    Trainer(cfg).train()

    orig_best_mtime = (run_dir / "best.pt").stat().st_mtime_ns
    orig_lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()

    # 1. Accidental re-run without `--resume` or `--overwrite` fails immediately without touching files
    with pytest.raises(FileExistsError, match="Did you mean to pass `--resume"):
        Trainer(cfg)
    assert (run_dir / "best.pt").stat().st_mtime_ns == orig_best_mtime
    assert (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() == orig_lines

    runner = CliRunner()
    res = runner.invoke(
        app,
        ["train", "--no-compile", *[arg for ov in base_overrides for arg in ("--set", ov)]],
    )
    assert res.exit_code == 1
    assert "already exists" in res.output and "--resume" in res.output

    # 2. Explicit `--overwrite` (`overwrite=True`) wipes stale logs cleanly and restarts from step 0
    Trainer(cfg, overwrite=True).train()
    new_lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(new_lines) == len(orig_lines)


def test_non_melting_revival_mechanisms_r1_to_r4_end_to_end(tmp_path: Path) -> None:
    import math
    import torch
    from polyglot.optim.muon import zeropower_via_polar_express
    from polyglot.training.trainer import Trainer

    # 1. Verify exact Tikhonov Noise-Gated Polar Express transfer function `s * sqrt(1+tau^2) / sqrt(s^2+tau^2)`
    torch.manual_seed(0)
    u_ref, _ = torch.linalg.qr(torch.randn(16, 16, dtype=torch.float64))
    v_ref, _ = torch.linalg.qr(torch.randn(24, 16, dtype=torch.float64))
    # Dominant coherent mode (0.95) + 15 tiny hiss modes (0.01)
    svs = torch.tensor([0.95] + [0.01] * 15, dtype=torch.float64)
    svs = svs / svs.norm()
    g_test = (u_ref * svs) @ v_ref.T
    out_gated = zeropower_via_polar_express(
        g_test, steps=10, dtype=torch.float64, tikhonov_gate=2.0
    )
    tau = 2.0 / math.sqrt(16)
    expected_svs = svs * math.sqrt(1.0 + tau * tau) / torch.sqrt(svs.square() + tau * tau)
    expected_mat = (u_ref * expected_svs) @ v_ref.T
    assert torch.allclose(out_gated, expected_mat, atol=2e-3)
    # Coherent mode gets ~0.996 gain, hiss modes get damped ~49x down to ~0.022 instead of 1.0!
    out_svs = torch.linalg.svdvals(out_gated)
    assert float(out_svs[0]) > 0.99
    assert float(out_svs[-1]) < 0.03

    # 2. Train tiny 2-step base crystal + step_1 checkpoint for secant preprocessing
    corpus_file = tmp_path / "corpus.jsonl"
    corpus_file.write_text(
        "\n".join(
            f'{{"da": "Dansk tekst {i}.", "en": "English text {i}."}}' for i in range(16)
        )
        + "\n",
        encoding="utf-8",
    )
    base_dir = tmp_path / "base_crystal"
    arch_dir = tmp_path / "arch"
    common = [
        f"data.dataset_name={corpus_file}",
        f"data.data_dir={tmp_path / 'data'}",
        "data.deduplicate=false",
        "data.min_token_frequency=1",
        "data.num_workers=0",
        "model.vocab_size=320",
        "model.d_model=64",
        "model.n_heads=4",
        "model.n_encoder_layers=1",
        "model.n_decoder_layers=1",
        "model.d_ff=128",
        "model.max_seq_len=32",
        "training.device=cpu",
        "training.compile=false",
        "training.batch_size=4",
        "training.eval_bleu_samples=0",
    ]
    base_cfg = load_config(
        overrides=[
            *common,
            f"training.output_dir={base_dir}",
            f"training.archive_dir={arch_dir}",
            "training.max_steps=2",
            "training.eval_every=1",
            "training.save_every=1",
            "optim.warmup_steps=1",
        ]
    )
    base_cfg.training.canary_prompts = []
    Trainer(base_cfg).train()
    base_best = base_dir / "best.pt"
    step1_pt = arch_dir / "base_crystal" / "step_000001.pt"
    assert base_best.exists() and step1_pt.exists()

    # 3. Exercise R1 + R2 (precharge + Tikhonov gate + Crystal Spring + exact SVD Core-Lock invariant)
    r12_dir = tmp_path / "r12"
    r12_cfg = load_config(
        overrides=[
            *common,
            f"training.output_dir={r12_dir}",
            "training.max_steps=5",
            "training.eval_every=5",
            "training.save_every=5",
            "optim.muon_ortho=polar_express",
            "optim.muon_tikhonov_gate=2.0",
            "optim.crystal_anchor_wd=0.1",
            "optim.precharge_zero_lr_steps=1",
            "optim.reset_momentum_on_resume=true",
            "optim.svd_lock_rank_ratio=0.5",
            "optim.cooldown_start_step=2",
            "optim.cooldown_start_mult=1.0",
            "optim.reheat_start_step=2",
            "optim.adamw_reheat_warmup_steps=2",
        ]
    )
    r12_cfg.training.canary_prompts = []
    t_r12 = Trainer(r12_cfg, resume_from=base_best)
    # Record initial top-k core singular values of first Muon matrix
    p0 = t_r12.optimizer.routing.muon_params[0]
    u0, s0, vh0 = torch.linalg.svd(p0.detach().float(), full_matrices=False)
    k0 = max(1, int(round(min(p0.shape) * 0.5)))
    t_r12.train()
    # Core circuit U_k^T W V_k must stay locked to diag(s0[:k0]) while orthogonal tail moved!
    core_after = u0[:, :k0].T @ p0.detach().float() @ vh0[:k0, :].T
    assert torch.allclose(core_after, torch.diag(s0[:k0]), atol=1e-4)
    assert not torch.allclose(p0.detach().float(), (u0 * s0) @ vh0, atol=1e-6)
    assert (r12_dir / "best.pt").exists()

    # 4. Exercise R3 + R4 (Valley-Secant + Frozen Teacher KL + ZPD Curriculum + Neocortical EMA Shadow)
    r34_dir = tmp_path / "r34"
    r34_cfg = load_config(
        overrides=[
            *common,
            f"training.output_dir={r34_dir}",
            "training.max_steps=4",
            "training.eval_every=4",
            "training.save_every=4",
            "training.self_distill_kl_weight=0.4",
            "training.zpd_surprise_curriculum=true",
            f"training.secant_prev_checkpoint={step1_pt}",
            "training.secant_extrapolation=0.15",
            "training.ema_shadow_decay=0.9",
            "training.ema_elastic_pull=0.05",
            "optim.cooldown_start_step=2",
            "optim.cooldown_start_mult=1.0",
        ]
    )
    r34_cfg.training.canary_prompts = []
    t_r34 = Trainer(r34_cfg, resume_from=base_best)
    t_r34.train()
    assert (r34_dir / "best.pt").exists()

    # 5. Exercise Law 12 (Homeostatic Sphere-Cap WD + Closed-Loop Carnot Thermal-Gap Control + Resume)
    carnot_dir = tmp_path / "carnot_e1"
    carnot_cfg = load_config(
        overrides=[
            *common,
            f"training.output_dir={carnot_dir}",
            "training.max_steps=4",
            "training.eval_every=2",
            "training.save_every=2",
            "training.log_every=2",
            "training.ema_shadow_decay=0.9",
            "training.ema_elastic_pull=0.05",
            "training.homeostatic_muon_norm=1.0",
            "training.homeostatic_adamw_norm=1.0",
            "training.homeostatic_wd_gain=0.25",
            "training.carnot_control=true",
            "training.carnot_gap_min=0.005",
            "training.carnot_gap_max=0.05",
            "training.carnot_muon_knee_mult=0.25",
            "optim.scheduler=constant",
            "optim.warmup_steps=1",
            "optim.muon_weight_decay=0.0",
            "optim.adamw_weight_decay=0.0",
        ]
    )
    carnot_cfg.training.canary_prompts = []
    t_carnot = Trainer(carnot_cfg)
    assert t_carnot._homeo_muon_wd_eff > 0.0
    # Verify piecewise 1D Carnot lever prioritizes Muon cooling down to knee while keeping AdamW static (1.0)
    t_carnot._step_carnot_controller(done_step=2, shad_nll=5.0, thermal_gap=0.50)
    assert t_carnot._carnot_muon_mult < 1.0
    assert t_carnot._carnot_adamw_mult == pytest.approx(1.0)
    res_c = t_carnot.train()
    assert "thermal_gap" in res_c and "carnot_muon_mult" in res_c
    # Resume Carnot run to step 6 and confirm state c restores seamlessly
    carnot_cfg2 = carnot_cfg.apply_overrides(["training.max_steps=6"])
    carnot_cfg2.training.canary_prompts = []
    t_carnot2 = Trainer(carnot_cfg2, resume_from=carnot_dir / "latest.pt")
    assert t_carnot2._carnot_state_c == pytest.approx(t_carnot._carnot_state_c, rel=1e-4)
    t_carnot2.train()

    # 6. Verify Run Card feature tags & optimizer descriptions distinguish non-standard flags (e.g. ls=0 vs ls=0.0385)
    from polyglot.reporting import _describe_optimizer, _extract_run_feature_tags

    repo_root = Path(__file__).resolve().parents[1]
    cfg_ls0 = load_config(repo_root / "configs" / "evergreen_carnot_ls0_v3.yaml")
    cfg_c3 = load_config(repo_root / "configs" / "evergreen_carnot_v3.yaml")
    assert "ls=0" in _describe_optimizer(cfg_ls0)
    assert "ls=0.0385" in _describe_optimizer(cfg_c3)
    tags_ls0 = {t["label"] for t in _extract_run_feature_tags(cfg_ls0)}
    tags_c3 = {t["label"] for t in _extract_run_feature_tags(cfg_c3)}
    assert "LS = 0 (unsmoothed)" in tags_ls0
    assert "LS = 0.0385" in tags_c3
    assert any(lbl.startswith("Carnot [") for lbl in tags_ls0)
    assert any(lbl.startswith("Homeo W≤") for lbl in tags_c3)

    # 7. Verify Zero-VAL-Feedback `carnot_monitor_pairs` carves disjoint gradient-excluded monitor batches
    mon_dir = tmp_path / "carnot_trainmon"
    mon_cfg = carnot_cfg.apply_overrides(
        [
            f"training.output_dir={mon_dir}",
            "training.carnot_monitor_pairs=3",
            "training.max_steps=4",
        ]
    )
    mon_cfg.training.canary_prompts = []
    t_mon = Trainer(mon_cfg)
    assert t_mon._carnot_monitor_indices is not None and t_mon._train_allowed_indices is not None
    mon_set = set(t_mon._carnot_monitor_indices.tolist())
    tr_set = set(t_mon._train_allowed_indices.tolist())
    assert len(mon_set) == 6  # 3 pairs * 2 directions
    assert mon_set.isdisjoint(tr_set)
    res_mon = t_mon.train()
    assert "carnot_mon_gap" in res_mon and "carnot_mon_loss" in res_mon
    tags_mon = {t["label"] for t in _extract_run_feature_tags(mon_cfg)}
    assert "0-VAL TrainMon (3p)" in tags_mon

    # 8. Verify Law-13 Carnot v4 Phase-2 asymmetric exponents preserve C0 continuity at c=1.0 & restore Muon:AdamW ratio
    v4_cfg = mon_cfg.apply_overrides(
        [
            "training.carnot_muon_knee_mult=0.5",
            "training.carnot_muon_phase2_power=0.35",
            "training.carnot_adamw_phase2_power=1.25",
            f"training.output_dir={tmp_path / 'carnot_v4'}",
        ]
    )
    t_v4 = Trainer(v4_cfg)
    assert t_v4._carnot_multipliers(1.0) == pytest.approx((0.5, 1.0))
    mm_02, ma_02 = t_v4._carnot_multipliers(0.20)
    assert mm_02 == pytest.approx(0.5 * (0.20**0.35))
    assert ma_02 == pytest.approx(0.20**1.25)
    assert mm_02 / ma_02 > 2.0  # > 10:1 effective LR ratio when base_muon / base_adamw = 5.22
    tags_v4 = {t["label"] for t in _extract_run_feature_tags(v4_cfg)}
    assert "Carnot [0.005..0.05, k=0.5, p=0.35/1.25]" in tags_v4

    # 9. Verify Squared ReLU (`ffn_type="relu_sq"`) collapses SwiGLU from 3 matrices/block to 2 matrices/block
    from polyglot.model import Seq2SeqTransformer

    rsq_cfg = v4_cfg.apply_overrides(["model.ffn_type=relu_sq"])
    m_swiglu = Seq2SeqTransformer(v4_cfg.model, pad_id=0)
    m_rsq = Seq2SeqTransformer(rsq_cfg.model, pad_id=0)
    assert sum(p.numel() for p in m_rsq.parameters()) < sum(p.numel() for p in m_swiglu.parameters())
    out_rsq = m_rsq(torch.ones((2, 4), dtype=torch.long), torch.ones((2, 4), dtype=torch.long))
    assert out_rsq.logits.shape == (2, 4, rsq_cfg.model.vocab_size)
    tags_rsq = {t["label"] for t in _extract_run_feature_tags(rsq_cfg)}
    assert "FFN: relu_sq" in tags_rsq

    # 10. Verify Looped Encoder Core (`encoder_loops=2` -> `1 + (4x2) + 1 = 10E_eff`) adds only untied 1D norms
    loop_cfg = load_config(
        overrides=[
            "model.vocab_size=320",
            "model.d_model=64",
            "model.n_heads=4",
            "model.n_encoder_layers=6",
            "model.n_decoder_layers=6",
            "model.d_ff=128",
            "model.encoder_loops=2",
        ]
    )
    unloop_cfg = loop_cfg.apply_overrides(["model.encoder_loops=1"])
    assert loop_cfg.model.effective_encoder_layers == 10
    m_unloop = Seq2SeqTransformer(unloop_cfg.model, pad_id=0)
    m_loop = Seq2SeqTransformer(loop_cfg.model, pad_id=0)
    # Only 4 inner layers * 2 norms/layer * 64 d_model = 512 extra 1D norm parameters!
    assert sum(p.numel() for p in m_loop.parameters()) - sum(p.numel() for p in m_unloop.parameters()) == 4 * 2 * 64
    out_loop = m_loop(torch.ones((2, 5), dtype=torch.long), torch.ones((2, 4), dtype=torch.long))
    assert out_loop.logits.shape == (2, 4, 320)
    tags_loop = {t["label"] for t in _extract_run_feature_tags(loop_cfg)}
    assert "Looped Enc 2× (10E_eff)" in tags_loop

    # 11. Verify Action-Synchronized ODE-Time EMA (`ema_action_sync_power`, `ema_max_decay`) config & badge
    ode_ema_cfg = loop_cfg.apply_overrides(
        [
            "training.ema_shadow_decay=0.9985",
            "training.ema_elastic_pull=0.06",
            "training.ema_action_sync_power=1.0",
            "training.ema_max_decay=0.9997",
        ]
    )
    tags_ode = {t["label"] for t in _extract_run_feature_tags(ode_ema_cfg)}
    assert "EMA 0.9985→0.9997@p=1 (pull=0.06)" in tags_ode
    with pytest.raises(ValueError, match="ema_action_sync_power"):
        loop_cfg.apply_overrides(["training.ema_action_sync_power=3.0"])

    # 12. Verify Epoch-1 Anti-Skip Lookahead Unlikelihood (`antiskip_lambda`, `antiskip_steps`) math, schedule & badge
    askip_cfg = v4_cfg.apply_overrides(
        [
            "training.antiskip_lambda=0.4",
            "training.antiskip_steps=40000",
            f"training.output_dir={tmp_path / 'antiskip_v4'}",
        ]
    )
    t_askip = Trainer(askip_cfg)
    assert t_askip._antiskip_weight(0) == pytest.approx(0.4)
    assert t_askip._antiskip_weight(20000) == pytest.approx(0.2)
    assert t_askip._antiskip_weight(40000) == pytest.approx(0.0)
    # Construct logits [1, 5, 320] with labels [10, 20, 20, 30, eos_id] so repeated token 20 is NOT penalized at t=1!
    eos_id = t_askip.tokenizer.eos_id
    lbl = torch.tensor([[10, 20, 20, 30, eos_id]], dtype=torch.long)
    lg = torch.zeros((1, 5, 320), dtype=torch.float32, requires_grad=True)
    ul_loss = t_askip._compute_antiskip_unlikelihood(lg, lbl, lam=0.4)
    assert ul_loss.item() > 0.0
    ul_loss.backward()
    assert lg.grad is not None
    # At t=1, true target is 20 and y_{t+1}=20: repeated true token 20 must NOT receive positive skip repulsion!
    assert lg.grad[0, 1, 20].item() < 0.0
    # At t=0 (true=10), skip tokens 20, 30, and eos_id MUST receive positive repulsive gradient!
    assert lg.grad[0, 0, 20].item() > 0.0
    assert lg.grad[0, 0, 30].item() > 0.0
    assert lg.grad[0, 0, eos_id].item() > 0.0
    tags_askip = {t["label"] for t in _extract_run_feature_tags(askip_cfg)}
    assert "Anti-Skip λ=0.4→0@40k" in tags_askip
    with pytest.raises(ValueError, match="antiskip_lambda"):
        loop_cfg.apply_overrides(["training.antiskip_lambda=-0.1"])
