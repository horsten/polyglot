"""Unit and integration tests for `EpistemicScoreboard` and `LLMTrainer` epistemic auditing."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from polyglot.config import OptimConfig
from polyglot.llm.config import (
    LLMDataConfig,
    LLMModelConfig,
    LLMTrainingConfig,
    PolyglotLLMConfig,
)
from polyglot.llm.epistemic import EpistemicScoreboard
from polyglot.llm.reporting import extract_llm_feature_tags
from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.llm.trainer import LLMTrainer
from polyglot.model.causal import CausalTransformer


def test_epistemic_context_keys_respect_bos_boundaries() -> None:
    board = EpistemicScoreboard(
        bos_token_id=99,
        device=torch.device("cpu"),
        table_bits=12,
        warmup_steps=0,
    )
    # Row 0: BOS at 0, unbroken tokens 1..15 -> positions 7..15 valid except if label == BOS
    x0 = torch.tensor([[99, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]])
    y0 = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 99, 16]])
    idx0, tag0, valid0 = board.compute_context_keys(x0, y0)

    # Positions 0..6 cannot have 8-token prefix -> invalid
    assert not bool(valid0[0, :7].any())
    # Position 7 has prefix [99,1,2,3,4,5,6,7] (BOS only at start of 8-tok window) -> valid!
    assert bool(valid0[0, 7].item())
    # Position 14 predicts label 99 (BOS) -> invalid!
    assert not bool(valid0[0, 14].item())
    # Position 15 has input_ids[15]=15, no BOS in [9..15] -> valid
    assert bool(valid0[0, 15].item())
    assert int(tag0[0, 7].item()) > 0

    # Row 1: mid-sequence BOS at position 10 invalidates positions 10..16 until 8 tokens into new doc
    x1 = torch.tensor([[99, 1, 2, 3, 4, 5, 6, 7, 8, 9, 99, 21, 22, 23, 24, 25, 26, 27, 28]])
    y1 = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 99, 21, 22, 23, 24, 25, 26, 27, 28, 29]])
    _, _, valid1 = board.compute_context_keys(x1, y1)
    # Position 9 predicts BOS -> invalid; positions 10..16 cross BOS at index 10 -> invalid;
    # Position 17 has prefix [99,21,22,23,24,25,26,27] -> valid again!
    assert not bool(valid1[0, 9:17].any())
    assert bool(valid1[0, 17].item())

    # Identical 8-token prefix + target at a different row offset produces bit-identical (idx, tag)
    x_shifted = torch.tensor([[50, 51, 52, 99, 1, 2, 3, 4, 5, 6, 7, 8]])
    y_shifted = torch.tensor([[51, 52, 99, 1, 2, 3, 4, 5, 6, 7, 8, 9]])
    idx_s, tag_s, valid_s = board.compute_context_keys(x_shifted, y_shifted)
    assert bool(valid_s[0, 10].item())
    assert int(idx_s[0, 10].item()) == int(idx0[0, 7].item())
    assert int(tag_s[0, 10].item()) == int(tag0[0, 7].item())


def test_epistemic_rejection_exoneration_and_recovery() -> None:
    vocab = 32
    board = EpistemicScoreboard(
        bos_token_id=0,
        device=torch.device("cpu"),
        table_bits=10,
        warmup_steps=10,
        min_recheck_steps=50,
        record_nll=3.5,
        suspect_nll=4.5,
        entropy_max=0.75,
        exonerate_delta=0.20,
        penalty_gamma=1.25,
        min_weight=0.25,
    )
    x = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]])
    # Position 7: target = 15 ("chick morality" typo)
    # Position 8: target = 16 ("Tour de Yorkshire" true exception)
    # Position 9: target = 17 (high-entropy rare fact)
    y = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 15, 16, 17]])

    # 1. Warmup step (< 10): all weights = 1.0, nothing recorded
    logits1 = torch.zeros((1, 10, vocab))
    nll1 = torch.full((1, 10), 6.0)
    w_warm = board.compute_weights(x, y, logits1, nll1, step=5)
    assert torch.allclose(w_warm, torch.ones_like(w_warm))
    assert int((board.slot_tag != 0).sum().item()) == 0

    # 2. First exposure at step 20: recorded with anchor NLL = 6.0, first-sight weights = 1.0
    w_first = board.compute_weights(x, y, logits1, nll1, step=20)
    assert torch.allclose(w_first, torch.ones_like(w_first))
    st1 = board.pop_window_stats()
    assert st1["epistemic_recorded"] == 3

    # 3. Re-exposure at step 80 (>= 20 + 50):
    #   - Pos 7 ("chick morality"): model is ultra-confident in token 2 (logit=12.0 -> H ≈ 0.002 < 0.75),
    #     while target 15 NLL rose from 6.0 -> 8.0 (ΔNLL = +2.0 > 0) -> REJECTED (w < 1.0, >= 0.25)!
    #   - Pos 8 ("Tour de Yorkshire"): NLL dropped from 6.0 -> 4.8 (ΔNLL = -1.2 <= -0.20) -> EXONERATED (w = 1.0)!
    #   - Pos 9 (High-H rare fact): uniform logits (H = ln(32) ≈ 3.47 >= 0.75), even though NLL rose 6.0 -> 7.0 -> KEPT (w = 1.0)!
    logits2 = torch.zeros((1, 10, vocab))
    logits2[0, 7, 2] = 12.0  # Ultra-low entropy conflicting top-1
    logits2[0, 8, 2] = 10.0  # Even at low entropy, ΔNLL < -0.20 exonerates!
    # logits2[0, 9, :] stays uniform (high entropy)
    nll2 = torch.full((1, 10), 6.0)
    nll2[0, 7] = 8.0
    nll2[0, 8] = 4.8
    nll2[0, 9] = 7.0

    w_second = board.compute_weights(x, y, logits2, nll2, step=80)
    assert 0.25 <= float(w_second[0, 7].item()) < 0.35  # Confidently rejected -> damped near 0.25!
    assert math.isclose(float(w_second[0, 8].item()), 1.0, rel_tol=1e-6)  # Exonerated!
    assert math.isclose(float(w_second[0, 9].item()), 1.0, rel_tol=1e-6)  # High-H protected!

    st2 = board.pop_window_stats()
    assert st2["epistemic_rejected"] == 1
    assert st2["epistemic_exonerated"] == 1

    # 4. Recovery test at step 150: if Pos 7 later becomes plausible (NLL drops below original anchor 6.0 - 0.20 = 5.80),
    #    its truthiness weight automatically recovers back to 1.0!
    nll3 = nll2.clone()
    nll3[0, 7] = 5.2
    w_recover = board.compute_weights(x, y, logits2, nll3, step=150)
    assert math.isclose(float(w_recover[0, 7].item()), 1.0, rel_tol=1e-6)


def test_epistemic_probation_no_grad_classification_and_trainer_integration(
    tmp_path: Path,
) -> None:
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    docs = [
        "The capital of France is Paris, and the chemical symbol of gold is Au. "
        "Water boils at 100 degrees Celsius at standard atmospheric pressure.",
        "If yesterday was Friday, then tomorrow will be Sunday. "
        "Controlling early chick morality instead of mortality is a classic web typo.",
    ] * 12
    for name in ("shard_00000.parquet", "shard_06542.parquet"):
        pq.write_table(pa.table({"text": docs}), shard_dir / name, row_group_size=8)

    tok = LLMTokenizer.from_tiktoken("gpt2")
    cfg = PolyglotLLMConfig(
        model=LLMModelConfig(
            vocab_size=tok.vocab_size,
            d_model=64,
            n_heads=4,
            n_layers=4,
            n_loops=2,
            d_ff=128,
            ffn_type="relu_sq",
            max_seq_len=32,
            dropout=0.0,
            tie_embeddings=True,
        ),
        data=LLMDataConfig(
            data_dir=str(shard_dir),
            extra_data_dirs=[],
            seq_len=32,
            buffer_size=16,
        ),
        optim=OptimConfig(
            muon_lr=0.005,
            adamw_lr=0.0005,
            warmup_steps=1,
            scheduler="constant",
        ),
        training=LLMTrainingConfig(
            output_dir=str(tmp_path / "epistemic_run"),
            archive_dir=None,
            device="cpu",
            precision="fp32",
            compile=False,
            max_steps=4,
            device_batch_size=2,
            grad_accum_steps=1,
            log_every=2,
            eval_every=4,
            save_every=4,
            eval_tokens=128,
            core_every=0,
            sample_every=0,
            canary_prompts=[],
            epistemic_scoreboard=True,
            epistemic_table_bits=10,
            epistemic_warmup_steps=1,
            epistemic_min_recheck_steps=1,
            epistemic_record_nll=1.0,
            epistemic_suspect_nll=2.0,
            epistemic_probation_capacity=8,
        ),
    )

    tags = extract_llm_feature_tags(cfg)
    assert any("Epistemic" in t["label"] for t in tags)

    trainer = LLMTrainer(cfg, tokenizer=tok, train_shards=[shard_dir / "shard_00000.parquet"], val_shard=shard_dir / "shard_06542.parquet")
    res = trainer.train()
    assert "val_bpb" in res

    rows = [
        json.loads(line)
        for line in (Path(cfg.training.output_dir) / "metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    train_rows = [r for r in rows if r.get("type") == "train"]
    assert len(train_rows) >= 2
    assert "epistemic_recorded" in train_rows[-1]
    assert "epistemic_hit_pct" in train_rows[-1]
    assert any(r.get("epistemic_probation_checked", 0) > 0 for r in train_rows)
