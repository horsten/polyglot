"""Unit tests for the shared Danish-English Byte-Level BPE tokenizer and dataset pipeline."""

import json
from pathlib import Path

from torch.utils.data import DataLoader

from polyglot.config import DataConfig, ModelConfig, PolyglotConfig, TrainingConfig
from polyglot.data import (
    BidirectionalSeq2SeqDataset,
    LengthBucketBatchSampler,
    Seq2SeqCollator,
    clean_parallel_pairs,
    prepare_data,
)
from polyglot.tokenizer import BOS_ID, EOS_ID, PAD_ID, TO_DA_ID, TO_EN_ID, PolyglotTokenizer

SAMPLE_PAIRS = [
    ("Hej verden, hvordan går det i København i dag?", "Hello world, how are things in Copenhagen today?"),
    ("Rødgrød med fløde er en klassisk dansk dessert.", "Red berry pudding with cream is a classic Danish dessert."),
    ("Vi træner en lille neural oversætter på en RTX 5090.", "We are training a small neural translator on an RTX 5090."),
    (" Blåbærgrød og æbleskiver smager fantastisk om vinteren! ", " Blueberry porridge and pancake puffs taste wonderful in winter! "),
    ("Kunstig intelligens udvikler sig utroligt hurtigt.", "Artificial intelligence is evolving incredibly quickly."),
    ("Toget til Aarhus afgår fra spor syv om ti minutter.", "The train to Aarhus departs from track seven in ten minutes."),
]


def test_bpe_tokenizer_preserves_danish_nordic_characters_and_roundtrips(tmp_path: Path) -> None:
    texts = [t for pair in SAMPLE_PAIRS for t in pair] * 8
    tok = PolyglotTokenizer.train_from_iterator(texts, vocab_size=320, min_frequency=1)

    danish = "Rødgrød med fløde fra København og Århus — ÆØÅ æøå!"
    src_ids = tok.encode_source(danish, target_lang="en", max_seq_len=64)
    assert src_ids[0] == TO_EN_ID
    assert src_ids[-1] == EOS_ID
    assert tok.decode(src_ids, skip_special_tokens=True) == danish

    # JSON string serialization (used inside single-file .pt checkpoints)
    restored = PolyglotTokenizer.from_json_str(tok.to_json_str())
    assert restored.vocab_size == tok.vocab_size
    assert restored.decode(src_ids) == danish

    # File save/load
    save_path = tmp_path / "tokenizer.json"
    tok.save(save_path)
    assert PolyglotTokenizer.load(save_path).decode(src_ids) == danish


def test_clean_parallel_pairs_filters_noise_and_duplicates() -> None:
    cfg = DataConfig(min_chars=3, max_chars=200, max_length_ratio=2.5, deduplicate=True)
    noisy = [
        ("Hej med dig", "Hello there"),
        ("Hej med dig", "Hello there"),  # Duplicate
        ("x", "too short"),  # Under min_chars
        ("Kort", "This sentence is absurdly longer than the tiny four-letter source word"),  # Ratio
        ("Identical untranslated crawl artifact line 12345", "identical untranslated crawl artifact line 12345"),
    ]
    cleaned, stats = clean_parallel_pairs(noisy, cfg)
    assert cleaned == [("Hej med dig", "Hello there")]
    assert stats["dropped_length"] == 1
    assert stats["dropped_ratio"] == 1
    assert stats["dropped_identical"] == 1
    assert stats["dropped_duplicate_or_leak"] == 1


def test_local_prepare_data_csr_cache_and_bucket_dataloader(tmp_path: Path) -> None:
    corpus_file = tmp_path / "parallel.jsonl"
    with corpus_file.open("w", encoding="utf-8") as f:
        for i in range(40):
            da, en = SAMPLE_PAIRS[i % len(SAMPLE_PAIRS)]
            f.write(json.dumps({"da": f"{da} ({i})", "en": f"{en} ({i})"}, ensure_ascii=False) + "\n")

    cfg = PolyglotConfig(
        model=ModelConfig(vocab_size=320, d_model=64, n_heads=4, max_seq_len=64),
        data=DataConfig(
            dataset_name=str(corpus_file),
            data_dir=str(tmp_path / "prepared"),
            direction="both",
            max_val_pairs=4,
            max_test_pairs=4,
            min_token_frequency=1,
        ),
        training=TrainingConfig(seed=123),
    )

    artifacts = prepare_data(cfg)
    assert len(artifacts.train) == 36  # 5% val (2) + 5% test (2) carved from 40 pairs
    assert len(artifacts.val) == 2
    assert len(artifacts.test) == 2

    # Second call should load directly from CSR .pt cache
    cached = prepare_data(cfg, force=False)
    assert len(cached.train) == 36

    ds = BidirectionalSeq2SeqDataset(cached.train, direction="both")
    assert len(ds) == 72  # 36 pairs * 2 directions (da->en and en->da)

    src0, tgt0, lbl0 = ds[0]
    src1, _, _ = ds[1]
    assert int(src0[0]) == TO_EN_ID and int(src0[-1]) == EOS_ID
    assert int(src1[0]) == TO_DA_ID and int(src1[-1]) == EOS_ID
    assert int(tgt0[0]) == BOS_ID and int(lbl0[-1]) == EOS_ID

    sampler = LengthBucketBatchSampler(ds.lengths, max_tokens_per_batch=512, seed=42)
    collator = Seq2SeqCollator(pad_id=PAD_ID, max_seq_len=64, pad_to_multiple_of=8)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collator)

    seen_examples = 0
    for batch in loader:
        assert batch.src_ids.shape[1] % 8 == 0
        assert batch.tgt_ids.shape[1] % 8 == 0
        assert batch.ntokens > 0
        assert batch.src_ntokens == int(batch.src_mask.sum().item())
        seen_examples += batch.src_ids.shape[0]
    assert seen_examples == 72

    # Direct CSR batch collation (`collate_indices`) must match item-by-item `Seq2SeqCollator`
    sample_indices = [0, 1, 4, 7, 12]
    direct_batch = ds.collate_indices(sample_indices, pad_id=PAD_ID, max_seq_len=64, pad_to_multiple_of=8)
    item_batch = collator([ds[i] for i in sample_indices])
    assert (direct_batch.src_ids == item_batch.src_ids).all()
    assert (direct_batch.tgt_ids == item_batch.tgt_ids).all()
    assert (direct_batch.labels == item_batch.labels).all()
    assert direct_batch.ntokens == item_batch.ntokens
    assert direct_batch.src_ntokens == item_batch.src_ntokens
