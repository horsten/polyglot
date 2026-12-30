"""Parallel Danish-English dataset loading, cleaning, and compact CSR tensor caching.

Supported dataset sources (`DataConfig.dataset_name`):
    - `"Helsinki-NLP/opus-100"` or `"opus-100"` (`da-en`): ~1M diverse parallel sentence
      pairs across subtitles, news, web, docs, and parliament, with official 2k val/test.
    - `"Helsinki-NLP/europarl"` or `"europarl"` (`da-en`): ~2M high-quality European
      Parliament proceedings pairs.
    - `"opus-100+europarl"`: Combines both training corpora (~3M pairs) while keeping
      OPUS-100's multi-domain validation and test sets strictly held out.
    - Any local `.tsv` (`da<TAB>en`), `.jsonl` (`{"da": ..., "en": ...}`), or directory
      containing `train.jsonl` / `val.jsonl` / `test.jsonl`.

Memory-efficient storage (`TokenizedCorpus`):
    Rather than pickling millions of Python `list[int]` objects (~1.8 GB RAM for 1M pairs),
    pre-tokenized subword sequences are packed into flat Compressed Sparse Row (CSR)
    PyTorch tensors (`offsets: int64`, `tokens: int32`), occupying <180 MB of shared memory
    and loading from disk in ~50 milliseconds.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from polyglot.config import DataConfig, PolyglotConfig
from polyglot.storage import (
    StorageConfig,
    fetch_hf_hub_file,
    load_hf_datasets_dict,
)
from polyglot.tokenizer import PolyglotTokenizer

ParallelPair = tuple[str, str]  # (danish_text, english_text)

_WHITESPACE_RE = re.compile(r"\s+")

DATASET_PRESETS: dict[str, list[tuple[str, str]]] = {
    "opus-100": [("Helsinki-NLP/opus-100", "da-en")],
    "Helsinki-NLP/opus-100": [("Helsinki-NLP/opus-100", "da-en")],
    "europarl": [("Helsinki-NLP/europarl", "da-en")],
    "Helsinki-NLP/europarl": [("Helsinki-NLP/europarl", "da-en")],
    "opus-100+europarl": [
        ("Helsinki-NLP/opus-100", "da-en"),
        ("Helsinki-NLP/europarl", "da-en"),
    ],
}


def normalize_text(text: str) -> str:
    """Collapse internal whitespace runs and trim leading/trailing spaces."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def clean_parallel_pairs(
    pairs: Iterable[ParallelPair],
    cfg: DataConfig,
    *,
    forbidden_hashes: set[tuple[str, str]] | None = None,
    seen: set[tuple[str, str]] | None = None,
) -> tuple[list[ParallelPair], dict[str, int]]:
    """Filter noisy web-crawl sentence pairs and optionally deduplicate."""
    stats = {
        "raw": 0,
        "kept": 0,
        "dropped_length": 0,
        "dropped_ratio": 0,
        "dropped_identical": 0,
        "dropped_duplicate_or_leak": 0,
    }
    seen_set = seen if seen is not None else set()
    cleaned: list[ParallelPair] = []

    for raw_da, raw_en in pairs:
        stats["raw"] += 1
        da = normalize_text(raw_da)
        en = normalize_text(raw_en)
        len_da, len_en = len(da), len(en)

        if (
            len_da < cfg.min_chars
            or len_en < cfg.min_chars
            or len_da > cfg.max_chars
            or len_en > cfg.max_chars
        ):
            stats["dropped_length"] += 1
            continue

        ratio = max(len_da, len_en) / float(max(1, min(len_da, len_en)))
        if ratio > cfg.max_length_ratio:
            stats["dropped_ratio"] += 1
            continue

        # Long identical strings in parallel crawls are almost always untranslated noise
        if len_da > 25 and da.casefold() == en.casefold():
            stats["dropped_identical"] += 1
            continue

        key = (da, en)
        if forbidden_hashes is not None and key in forbidden_hashes:
            stats["dropped_duplicate_or_leak"] += 1
            continue
        if cfg.deduplicate:
            if key in seen_set:
                stats["dropped_duplicate_or_leak"] += 1
                continue
            seen_set.add(key)

        cleaned.append(key)
        stats["kept"] += 1

    return cleaned, stats


def _extract_pair_from_record(row: dict[str, Any]) -> ParallelPair | None:
    if "translation" in row and isinstance(row["translation"], dict):
        tr = row["translation"]
        if "da" in tr and "en" in tr:
            return str(tr["da"]), str(tr["en"])
    if "da" in row and "en" in row:
        return str(row["da"]), str(row["en"])
    if "danish" in row and "english" in row:
        return str(row["danish"]), str(row["english"])
    if "non_english" in row and "english" in row:
        return str(row["non_english"]), str(row["english"])
    return None


def _read_local_file(path: Path) -> list[ParallelPair]:
    pairs: list[ParallelPair] = []
    suffix = path.suffix.lower()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if suffix in (".jsonl", ".json"):
                obj = json.loads(stripped)
                pair = _extract_pair_from_record(obj)
                if pair is not None:
                    pairs.append(pair)
            else:
                parts = stripped.split("\t")
                if len(parts) >= 2:
                    pairs.append((parts[0], parts[1]))
    return pairs


def _load_hf_dataset_splits(
    repo_id: str,
    config_name: str | None = None,
    *,
    storage: StorageConfig | None = None,
) -> dict[str, list[ParallelPair]]:
    ds_dict = load_hf_datasets_dict(repo_id, config_name, storage=storage)
    out: dict[str, list[ParallelPair]] = {}
    for split_name in ds_dict:
        split = ds_dict[split_name]
        cols = split.column_names
        pairs: list[ParallelPair] = []
        if "translation" in cols:
            for item in split["translation"]:
                if item and "da" in item and "en" in item and item["da"] and item["en"]:
                    pairs.append((item["da"], item["en"]))
        elif "da" in cols and "en" in cols:
            pairs = [
                (d, e)
                for d, e in zip(split["da"], split["en"], strict=False)
                if d and e
            ]
        elif "danish" in cols and "english" in cols:
            pairs = [
                (d, e)
                for d, e in zip(split["danish"], split["english"], strict=False)
                if d and e
            ]
        elif "non_english" in cols and "english" in cols:
            pairs = [
                (d, e)
                for d, e in zip(split["non_english"], split["english"], strict=False)
                if d and e
            ]
        split_key = str(split_name)
        canonical = "val" if split_key in ("validation", "val", "dev") else split_key
        if canonical in out:
            out[canonical].extend(pairs)
        else:
            out[canonical] = pairs
    return out


def _load_parquet_extra_pairs(
    spec: dict[str, Any],
    *,
    seed: int = 42,
    storage: StorageConfig | None = None,
) -> list[ParallelPair]:
    """Stream & filter specific Parquet shards from Hugging Face Hub or local paths via PyArrow."""
    import pyarrow as pa
    import pyarrow.compute as _pc
    import pyarrow.parquet as pq

    # `pyarrow.compute` registers its C++ Acero kernel functions dynamically at import time
    pc: Any = _pc

    repo_id = str(spec["name"])
    raw_files = spec.get("data_files")
    if isinstance(raw_files, str):
        file_list = [raw_files]
    elif isinstance(raw_files, list) and raw_files:
        file_list = [str(x) for x in raw_files]
    else:
        file_list = ["data/train.parquet"]

    allowed_sources: list[str] | None = spec.get("allowed_sources")
    min_score: float | None = (
        float(spec["min_score"]) if spec.get("min_score") is not None else None
    )
    max_pairs: int | None = (
        int(spec["max_pairs"]) if spec.get("max_pairs") is not None else None
    )
    allowed_set_pa = pa.array(allowed_sources) if allowed_sources else None

    pairs: list[ParallelPair] = []
    local_repo = Path(repo_id)

    for rel_file in file_list:
        if local_repo.is_file():
            pq_path = local_repo
        elif local_repo.is_dir() and (local_repo / rel_file).exists():
            pq_path = local_repo / rel_file
        else:
            pq_path = fetch_hf_hub_file(
                repo_id,
                rel_file,
                repo_type="dataset",
                storage=storage,
            )

        pf = pq.ParquetFile(pq_path)
        schema_names = set(pf.schema_arrow.names)
        if "da" in schema_names and "en" in schema_names:
            da_col, en_col = "da", "en"
        elif "danish" in schema_names and "english" in schema_names:
            da_col, en_col = "danish", "english"
        elif "non_english" in schema_names and "english" in schema_names:
            da_col, en_col = "non_english", "english"
        else:
            raise ValueError(
                f"Unsupported Parquet columns {sorted(schema_names)} in {repo_id}/{rel_file}"
            )

        read_cols = [da_col, en_col]
        has_source = allowed_set_pa is not None and "source" in schema_names
        score_col = "sco" if "sco" in schema_names else ("score" if "score" in schema_names else None)
        has_score = min_score is not None and score_col is not None
        if has_source:
            read_cols.append("source")
        if has_score and score_col is not None:
            read_cols.append(score_col)

        for rg_idx in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_idx, columns=read_cols)
            if has_source:
                tbl = tbl.filter(pc.is_in(tbl["source"], value_set=allowed_set_pa))
            if has_score and score_col is not None and len(tbl) > 0:
                tbl = tbl.filter(pc.greater_equal(tbl[score_col], min_score))
            if len(tbl) == 0:
                continue
            da_list = tbl[da_col].to_pylist()
            en_list = tbl[en_col].to_pylist()
            pairs.extend((d, e) for d, e in zip(da_list, en_list, strict=False) if d and e)

    if max_pairs is not None and len(pairs) > max_pairs:
        rng = random.Random(seed)
        rng.shuffle(pairs)
        pairs = pairs[:max_pairs]

    return pairs


def _merge_filter_stats(acc: dict[str, int], cur: dict[str, int]) -> None:
    for k, v in cur.items():
        acc[k] = acc.get(k, 0) + v


def load_clean_splits(
    cfg: DataConfig,
    seed: int = 42,
    *,
    storage: StorageConfig | None = None,
) -> tuple[dict[str, list[ParallelPair]], dict[str, Any]]:
    """Load raw parallel pairs (from Hugging Face or local path), split, and clean."""
    local_path = Path(cfg.dataset_name)
    raw_val: list[ParallelPair] = []
    raw_test: list[ParallelPair] = []
    source_Specs: list[dict[str, Any]] = []

    if local_path.exists():
        raw_local_train: list[ParallelPair] = []
        if local_path.is_dir():
            for split_key, candidates in (
                ("train", ("train.jsonl", "train.tsv")),
                ("val", ("val.jsonl", "validation.jsonl", "val.tsv")),
                ("test", ("test.jsonl", "test.tsv")),
            ):
                for fname in candidates:
                    fpath = local_path / fname
                    if fpath.exists():
                        loaded = _read_local_file(fpath)
                        if split_key == "train":
                            raw_local_train.extend(loaded)
                        elif split_key == "val":
                            raw_val.extend(loaded)
                        else:
                            raw_test.extend(loaded)
                        break
        else:
            raw_local_train = _read_local_file(local_path)
        source_Specs.append({"label": str(local_path), "loader": lambda: raw_local_train})
    else:
        preset_sources = list(
            DATASET_PRESETS.get(cfg.dataset_name, [(cfg.dataset_name, cfg.dataset_config)])
        )
        # Load primary source (#0) first so its official val/test splits are locked as held-out
        p_repo, p_cfg = preset_sources[0]
        p_splits = _load_hf_dataset_splits(p_repo, p_cfg, storage=storage)
        raw_val.extend(p_splits.get("val", []))
        raw_test.extend(p_splits.get("test", []))
        primary_train = p_splits.get("train", [])
        source_Specs.append(
            {
                "label": f"{p_repo} ({p_cfg})" if p_cfg else p_repo,
                "loader": lambda rows=primary_train: rows,
            }
        )
        for repo_id, sub_cfg in preset_sources[1:]:
            source_Specs.append(
                {
                    "label": f"{repo_id} ({sub_cfg})" if sub_cfg else repo_id,
                    "loader": lambda r=repo_id, c=sub_cfg: _load_hf_dataset_splits(
                        r, c, storage=storage
                    ).get("train", []),
                }
            )

    for extra in cfg.extra_datasets:
        e_name = str(extra["name"])
        e_cfg = extra.get("config")
        include_val = bool(extra.get("include_val_in_train", True))
        use_parquet = bool(
            extra.get("data_files")
            or extra.get("allowed_sources")
            or extra.get("min_score") is not None
            or Path(e_name).suffix.lower() == ".parquet"
        )
        if use_parquet:
            label = e_name
            if extra.get("data_files"):
                n_files = (
                    1
                    if isinstance(extra["data_files"], str)
                    else len(extra["data_files"])
                )
                label = f"{e_name} [{n_files} shard(s)]"
            elif extra.get("allowed_sources"):
                label = f"{e_name} [{len(extra['allowed_sources'])} sources]"
            source_Specs.append(
                {
                    "label": label,
                    "loader": lambda sp=extra: _load_parquet_extra_pairs(
                        sp, seed=seed, storage=storage
                    ),
                }
            )
        elif Path(e_name).exists():
            source_Specs.append(
                {
                    "label": e_name,
                    "loader": lambda p=Path(e_name): _read_local_file(p),
                }
            )
        else:
            max_p = int(extra["max_pairs"]) if extra.get("max_pairs") is not None else None

            def _load_extra_hf(
                r: str = e_name,
                c: str | None = e_cfg,
                inc_v: bool = include_val,
                cap: int | None = max_p,
            ) -> list[ParallelPair]:
                sp = _load_hf_dataset_splits(r, c, storage=storage)
                rows = list(sp.get("train", []))
                if inc_v and "val" in sp:
                    rows.extend(sp["val"])
                if cap is not None and len(rows) > cap:
                    local_rng = random.Random(seed)
                    local_rng.shuffle(rows)
                    rows = rows[:cap]
                return rows

            source_Specs.append(
                {
                    "label": f"{e_name} ({e_cfg})" if e_cfg else e_name,
                    "loader": _load_extra_hf,
                }
            )

    # Clean validation and test sets FIRST so every training source is scrubbed against leakage
    val_clean, val_stats = clean_parallel_pairs(raw_val, cfg)
    test_clean, test_stats = clean_parallel_pairs(raw_test, cfg)

    if cfg.max_val_pairs is not None and len(val_clean) > cfg.max_val_pairs:
        val_clean = val_clean[: cfg.max_val_pairs]
    if cfg.max_test_pairs is not None and len(test_clean) > cfg.max_test_pairs:
        test_clean = test_clean[: cfg.max_test_pairs]

    held_out = set(val_clean) | set(test_clean)
    seen_train: set[tuple[str, str]] = set()
    train_clean: list[ParallelPair] = []
    train_stats = {
        "raw": 0,
        "kept": 0,
        "dropped_length": 0,
        "dropped_ratio": 0,
        "dropped_identical": 0,
        "dropped_duplicate_or_leak": 0,
    }
    source_breakdown: list[dict[str, Any]] = []

    for spec_item in source_Specs:
        raw_chunk = spec_item["loader"]()
        cleaned_chunk, chunk_stats = clean_parallel_pairs(
            raw_chunk,
            cfg,
            forbidden_hashes=held_out,
            seen=seen_train,
        )
        train_clean.extend(cleaned_chunk)
        _merge_filter_stats(train_stats, chunk_stats)
        source_breakdown.append(
            {
                "source": spec_item["label"],
                "raw": chunk_stats["raw"],
                "kept": chunk_stats["kept"],
                "dropped_duplicate_or_leak": chunk_stats["dropped_duplicate_or_leak"],
            }
        )
        del raw_chunk, cleaned_chunk

    rng = random.Random(seed)
    # If dataset had only a train split (e.g. Europarl or single local TSV), carve out val/test
    if not val_clean or not test_clean:
        rng.shuffle(train_clean)
        n_val = min(cfg.max_val_pairs or 2000, max(1, len(train_clean) // 20))
        n_test = min(cfg.max_test_pairs or 2000, max(1, len(train_clean) // 20))
        if not val_clean and len(train_clean) > n_val + 1:
            val_clean = train_clean[:n_val]
            train_clean = train_clean[n_val:]
        if not test_clean and len(train_clean) > n_test + 1:
            test_clean = train_clean[:n_test]
            train_clean = train_clean[n_test:]

    if cfg.max_train_pairs is not None and len(train_clean) > cfg.max_train_pairs:
        rng.shuffle(train_clean)
        train_clean = train_clean[: cfg.max_train_pairs]

    report = {
        "train": train_stats | {"final": len(train_clean)},
        "val": val_stats | {"final": len(val_clean)},
        "test": test_stats | {"final": len(test_clean)},
        "sources": source_breakdown,
    }
    return {"train": train_clean, "val": val_clean, "test": test_clean}, report


@dataclass
class TokenizedCorpus:
    """Compact CSR-packed tensor container of tokenized `(da, en)` parallel sequences."""

    da_offsets: torch.Tensor  # int64, shape [N + 1]
    da_tokens: torch.Tensor   # int32, shape [sum(da_lens)]
    en_offsets: torch.Tensor  # int64, shape [N + 1]
    en_tokens: torch.Tensor   # int32, shape [sum(en_lens)]

    def __len__(self) -> int:
        return max(0, int(self.da_offsets.numel()) - 1)

    @property
    def da_lengths(self) -> torch.Tensor:
        return self.da_offsets[1:] - self.da_offsets[:-1]

    @property
    def en_lengths(self) -> torch.Tensor:
        return self.en_offsets[1:] - self.en_offsets[:-1]

    def get_pair_ids(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        d0, d1 = int(self.da_offsets[index]), int(self.da_offsets[index + 1])
        e0, e1 = int(self.en_offsets[index]), int(self.en_offsets[index + 1])
        return self.da_tokens[d0:d1], self.en_tokens[e0:e1]

    @classmethod
    def from_pairs(
        cls,
        pairs: list[ParallelPair],
        tokenizer: PolyglotTokenizer,
        max_seq_len: int = 256,
        encode_chunk_size: int = 16_384,
    ) -> TokenizedCorpus:
        """Batch-tokenize `(da, en)` pairs into compact flat CSR tensors."""
        max_body = max(1, max_seq_len - 2)  # Reserve 2 slots for (<2xx>/<bos> and <eos>)
        da_offsets_list = [0]
        en_offsets_list = [0]
        da_chunks: list[torch.Tensor] = []
        en_chunks: list[torch.Tensor] = []

        for start in range(0, len(pairs), encode_chunk_size):
            batch = pairs[start : start + encode_chunk_size]
            da_batch = tokenizer.encode_batch([p[0] for p in batch], max_tokens=max_body)
            en_batch = tokenizer.encode_batch([p[1] for p in batch], max_tokens=max_body)

            flat_da: list[int] = []
            flat_en: list[int] = []
            for da_ids, en_ids in zip(da_batch, en_batch, strict=True):
                if not da_ids or not en_ids:
                    continue
                flat_da.extend(da_ids)
                flat_en.extend(en_ids)
                da_offsets_list.append(da_offsets_list[-1] + len(da_ids))
                en_offsets_list.append(en_offsets_list[-1] + len(en_ids))

            if flat_da:
                da_chunks.append(torch.tensor(flat_da, dtype=torch.int32))
                en_chunks.append(torch.tensor(flat_en, dtype=torch.int32))

        da_tokens = torch.cat(da_chunks) if da_chunks else torch.empty(0, dtype=torch.int32)
        en_tokens = torch.cat(en_chunks) if en_chunks else torch.empty(0, dtype=torch.int32)
        return cls(
            da_offsets=torch.tensor(da_offsets_list, dtype=torch.int64),
            da_tokens=da_tokens,
            en_offsets=torch.tensor(en_offsets_list, dtype=torch.int64),
            en_tokens=en_tokens,
        )

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp.pt")
        torch.save(
            {
                "da_offsets": self.da_offsets,
                "da_tokens": self.da_tokens,
                "en_offsets": self.en_offsets,
                "en_tokens": self.en_tokens,
            },
            tmp,
        )
        tmp.replace(target)

    @classmethod
    def load(cls, path: str | Path) -> TokenizedCorpus:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        return cls(
            da_offsets=payload["da_offsets"],
            da_tokens=payload["da_tokens"],
            en_offsets=payload["en_offsets"],
            en_tokens=payload["en_tokens"],
        )


def _save_jsonl_pairs(pairs: list[ParallelPair], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for da, en in pairs:
            handle.write(json.dumps({"da": da, "en": en}, ensure_ascii=False) + "\n")


def load_jsonl_pairs(path: str | Path) -> list[ParallelPair]:
    return _read_local_file(Path(path))


@dataclass
class PreparedDataArtifacts:
    """Loaded tokenizer, tokenized splits, and raw reference evaluation pairs."""

    tokenizer: PolyglotTokenizer
    train: TokenizedCorpus
    val: TokenizedCorpus
    test: TokenizedCorpus
    val_pairs: list[ParallelPair]
    test_pairs: list[ParallelPair]
    manifest: dict[str, Any]


def prepare_data(
    cfg: PolyglotConfig,
    *,
    force: bool = False,
) -> PreparedDataArtifacts:
    """Prepare (or load cached) BPE tokenizer and CSR-tokenized train/val/test splits."""
    base_dir = Path(cfg.data.data_dir)
    cache_tag = f"v{cfg.model.vocab_size}_len{cfg.model.max_seq_len}"
    cache_dir = base_dir / cache_tag
    tok_path = cache_dir / "tokenizer.json"
    train_pt = cache_dir / "train.pt"
    val_pt = cache_dir / "val.pt"
    test_pt = cache_dir / "test.pt"
    val_jsonl = cache_dir / "val_pairs.jsonl"
    test_jsonl = cache_dir / "test_pairs.jsonl"
    manifest_path = cache_dir / "manifest.json"

    cached_ready = all(
        p.exists()
        for p in (tok_path, train_pt, val_pt, test_pt, val_jsonl, test_jsonl, manifest_path)
    )
    if cached_ready and not force:
        tokenizer = PolyglotTokenizer.load(tok_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return PreparedDataArtifacts(
            tokenizer=tokenizer,
            train=TokenizedCorpus.load(train_pt),
            val=TokenizedCorpus.load(val_pt),
            test=TokenizedCorpus.load(test_pt),
            val_pairs=load_jsonl_pairs(val_jsonl),
            test_pairs=load_jsonl_pairs(test_jsonl),
            manifest=manifest,
        )

    splits, filter_report = load_clean_splits(
        cfg.data,
        seed=cfg.training.seed,
        storage=cfg.storage,
    )
    train_pairs = splits["train"]
    if not train_pairs:
        raise RuntimeError("No training sentence pairs remained after filtering.")

    # Sample balanced Danish + English sentences to fit the shared BPE tokenizer
    sample_pairs = train_pairs
    if len(sample_pairs) > cfg.data.tokenizer_sample_pairs:
        rng = random.Random(cfg.training.seed)
        sample_pairs = rng.sample(sample_pairs, cfg.data.tokenizer_sample_pairs)

    def _bilingual_text_stream() -> Iterable[str]:
        for da, en in sample_pairs:
            yield da
            yield en

    tokenizer = PolyglotTokenizer.train_from_iterator(
        _bilingual_text_stream(),
        vocab_size=cfg.model.vocab_size,
        min_frequency=cfg.data.min_token_frequency,
    )
    tokenizer.save(tok_path)

    train_corpus = TokenizedCorpus.from_pairs(
        train_pairs, tokenizer, max_seq_len=cfg.model.max_seq_len
    )
    val_corpus = TokenizedCorpus.from_pairs(
        splits["val"], tokenizer, max_seq_len=cfg.model.max_seq_len
    )
    test_corpus = TokenizedCorpus.from_pairs(
        splits["test"], tokenizer, max_seq_len=cfg.model.max_seq_len
    )

    train_corpus.save(train_pt)
    val_corpus.save(val_pt)
    test_corpus.save(test_pt)
    _save_jsonl_pairs(splits["val"], val_jsonl)
    _save_jsonl_pairs(splits["test"], test_jsonl)

    manifest = {
        "dataset_name": cfg.data.dataset_name,
        "dataset_config": cfg.data.dataset_config,
        "vocab_size": tokenizer.vocab_size,
        "max_seq_len": cfg.model.max_seq_len,
        "train_pairs": len(train_corpus),
        "val_pairs": len(val_corpus),
        "test_pairs": len(test_corpus),
        "train_da_tokens": int(train_corpus.da_tokens.numel()),
        "train_en_tokens": int(train_corpus.en_tokens.numel()),
        "filter_report": filter_report,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return PreparedDataArtifacts(
        tokenizer=tokenizer,
        train=train_corpus,
        val=val_corpus,
        test=test_corpus,
        val_pairs=splits["val"],
        test_pairs=splits["test"],
        manifest=manifest,
    )
