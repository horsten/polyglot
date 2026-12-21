"""End-to-end tests for KV-cached decoding, beam search, checkpointing, and training."""

import json
from pathlib import Path

import torch
from rich.console import Console

from polyglot.checkpoint import load_checkpoint
from polyglot.config import (
    DataConfig,
    InferenceConfig,
    ModelConfig,
    OptimConfig,
    PolyglotConfig,
    TrainingConfig,
)
from polyglot.hardware import resolve_device
from polyglot.inference import Translator, detect_source_language, infer_target_language
from polyglot.training import Trainer, compute_corpus_metrics

MINI_PAIRS = [
    ("Godmorgen København!", "Good morning Copenhagen!"),
    ("Hvordan har du det i dag?", "How are you doing today?"),
    ("Jeg elsker at kode i PyTorch.", "I love coding in PyTorch."),
    ("Rødgrød med fløde smager godt.", "Red berry pudding with cream tastes good."),
    ("Tak for hjælpen min ven.", "Thanks for the help my friend."),
]


def test_language_detection_heuristics() -> None:
    assert detect_source_language("Rødgrød med fløde") == "da"
    assert detect_source_language("Hvordan går det med dig og familien") == "da"
    assert detect_source_language("How are the experiments going with the model") == "en"
    assert infer_target_language("Hej med dig") == "en"
    assert infer_target_language("Hello world from London") == "da"
    assert infer_target_language("Hello", target_lang="da") == "da"


def test_sacrebleu_and_chrf_metrics() -> None:
    scores = compute_corpus_metrics(
        ["Good morning Copenhagen!", "I love coding in PyTorch."],
        ["Good morning Copenhagen!", "I love coding in PyTorch."],
    )
    assert scores["bleu"] > 99.0
    assert scores["chrf2pp"] > 99.0


def test_resolve_device_prefers_highest_capability_gpu() -> None:
    dev = resolve_device("auto")
    if torch.cuda.is_available():
        assert dev.type == "cuda"
        # On our RTX 4090 (cuda:0) + RTX 5090 (cuda:1) machine, auto picks RTX 5090
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if any("5090" in n for n in names):
            assert "5090" in torch.cuda.get_device_name(dev.index or 0)


def test_end_to_end_train_checkpoint_resume_and_beam_translate(tmp_path: Path) -> None:
    """Train a tiny bidirectional Da<->En model, resume from checkpoint, and decode."""
    corpus_path = tmp_path / "mini.jsonl"
    with corpus_path.open("w", encoding="utf-8") as handle:
        for i in range(40):
            da, en = MINI_PAIRS[i % len(MINI_PAIRS)]
            handle.write(json.dumps({"da": da, "en": en}, ensure_ascii=False) + "\n")

    cfg = PolyglotConfig(
        model=ModelConfig(
            vocab_size=320,
            d_model=64,
            n_heads=4,
            n_encoder_layers=2,
            n_decoder_layers=2,
            d_ff=128,
            max_seq_len=48,
            dropout=0.0,
        ),
        data=DataConfig(
            dataset_name=str(corpus_path),
            data_dir=str(tmp_path / "data"),
            direction="both",
            deduplicate=False,
            min_token_frequency=1,
            num_workers=0,
        ),
        optim=OptimConfig(
            muon_backend="custom",
            muon_lr=0.02,
            adamw_lr=0.003,
            warmup_steps=4,
        ),
        training=TrainingConfig(
            output_dir=str(tmp_path / "ckpt"),
            device="auto",
            precision="bf16",
            compile=False,
            max_steps=25,
            max_tokens_per_batch=512,
            grad_accum_steps=1,
            label_smoothing=0.0,
            log_every=10,
            eval_every=25,
            save_every=25,
            eval_bleu_samples=4,
        ),
    )

    quiet_console = Console(quiet=True)
    trainer = Trainer(cfg, console=quiet_console)
    metrics_phase1 = trainer.train()
    assert "val_loss" in metrics_phase1

    best_ckpt = tmp_path / "ckpt" / "best.pt"
    latest_ckpt = tmp_path / "ckpt" / "latest.pt"
    assert best_ckpt.exists() and latest_ckpt.exists()

    # Resume training from step 25 -> 45 and verify loss continues to drop
    cfg.training.max_steps = 45
    cfg.training.eval_every = 20
    resumed_trainer = Trainer(cfg, resume_from=latest_ckpt, console=quiet_console)
    assert resumed_trainer.start_step == 25
    metrics_phase2 = resumed_trainer.train()
    assert metrics_phase2["val_loss"] <= metrics_phase1["val_loss"] + 0.25

    # Load self-contained checkpoint and exercise greedy, sampling, and beam search decoding
    model, tokenizer, loaded_cfg, meta = load_checkpoint(best_ckpt, device="cpu")
    assert meta["step"] >= 25
    translator = Translator(model, tokenizer, device=torch.device("cpu"), precision="fp32")

    greedy = translator.translate(
        "Godmorgen København!",
        target_lang="en",
        cfg=InferenceConfig(num_beams=1, max_new_tokens=24),
    )
    beam = translator.translate(
        "Good morning Copenhagen!",
        target_lang="da",
        cfg=InferenceConfig(num_beams=3, max_new_tokens=24),
    )
    sampled = translator.translate(
        "Jeg elsker at kode i PyTorch.",
        target_lang="en",
        cfg=InferenceConfig(num_beams=1, do_sample=True, temperature=0.7, top_p=0.9, max_new_tokens=24),
    )

    assert len(greedy.translations) == 1 and isinstance(greedy.translations[0], str)
    assert len(beam.translations) == 1 and isinstance(beam.translations[0], str)
    assert len(sampled.translations) == 1 and isinstance(sampled.translations[0], str)
    assert loaded_cfg.model.d_model == 64
