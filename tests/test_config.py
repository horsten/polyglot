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
        "flagship_synth_200k.yaml",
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
