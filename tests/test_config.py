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
