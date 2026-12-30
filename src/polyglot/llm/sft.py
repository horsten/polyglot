"""Pure-`pyarrow` SFT task & mixture primitives and BOS-aligned Best-Fit-Pad conversation stream.

Zero `huggingface/datasets` dependency:
  - `HubDataset` & `load_hub_dataset`: reads cached local `.parquet` splits directly via
    `pyarrow.parquet`, or fetches Parquet URLs from HuggingFace Hub's `/api/datasets/.../parquet`
    endpoint and caches them atomically under `cache_dir`.
  - `Task`, `TaskMixture`, `render_mc`, `SmolTalk`, `MMLU`, `GSM8K`, `ARC`: typed conversation
    task abstractions compatible with `LLMTokenizer.render_conversation`.
  - `BOSBestFitPadSFTStream`: packs rendered `(ids, mask)` conversations via Best-Fit without
    cropping mid-conversation, masking unsupervised turns and trailing right-padding with `-1`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from polyglot.llm.data import BaseBestFitTokenStream
from polyglot.llm.tokenizer import LLMTokenizer
from polyglot.storage import (
    DEFAULT_WORD_LIST_URL,
    StorageConfig,
    default_sft_cache_dir,
    download_file_atomic,
    fetch_hf_parquet_split,
    list_parquet_files,
)

__all__ = [
    "HubDataset",
    "load_hub_dataset",
    "Task",
    "TaskMixture",
    "render_mc",
    "SmolTalk",
    "MMLU",
    "GSM8K",
    "ARC",
    "CustomJSON",
    "generate_polyglot_identity_conversations",
    "SimpleSpelling",
    "SpellingBee",
    "HumanEval",
    "build_sft_task_from_spec",
    "build_sft_mixture_from_specs",
    "build_default_sft_mixture",
    "carve_out_sft_carnot_monitor",
    "BOSBestFitPadSFTStream",
]

_DEFAULT_SFT_CACHE_DIR = default_sft_cache_dir()
_GSM_ANSWER_RE = re.compile(r"#### (\-?[0-9\.\,]+)")
_HUMANEVAL_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)
_ASCII_LOWER = "abcdefghijklmnopqrstuvwxyz"
WORD_LIST_URL = DEFAULT_WORD_LIST_URL
SPELLING_TEST_SEED_OFFSET = 10_000_000


def _resolve_sft_cache_dir(
    cache_dir: str | Path | None = None,
    *,
    storage: StorageConfig | None = None,
) -> Path:
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    return Path(default_sft_cache_dir(storage))


class HubDataset:
    """Zero-copy `pyarrow.Table`-backed dataset with O(1) lazy row extraction and deterministic shuffle."""

    def __init__(
        self,
        table: pa.Table,
        *,
        indices: Sequence[int] | None = None,
    ) -> None:
        self._table: pa.Table = table
        self._column_names: tuple[str, ...] = tuple(table.column_names)
        self._indices: Sequence[int] = (
            range(table.num_rows) if indices is None else list(indices)
        )

    @classmethod
    def from_parquet_files(cls, parquet_paths: Sequence[str | Path]) -> HubDataset:
        if not parquet_paths:
            raise ValueError("HubDataset.from_parquet_files requires at least one parquet path.")
        tables = [pq.read_table(Path(p)) for p in parquet_paths]
        combined = (
            tables[0]
            if len(tables) == 1
            else pa.concat_tables(tables, promote_options="default")
        )
        return cls(combined)

    @classmethod
    def from_records(cls, records: Sequence[dict[str, Any]]) -> HubDataset:
        table = pa.Table.from_pylist(list(records))
        return cls(table)

    @property
    def table(self) -> pa.Table:
        return self._table

    @property
    def column_names(self) -> list[str]:
        return list(self._column_names)

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not isinstance(index, int):
            raise TypeError(f"HubDataset index must be int, got {type(index).__name__}.")
        n = len(self._indices)
        if index < 0:
            index += n
        if index < 0 or index >= n:
            raise IndexError(f"HubDataset index {index} out of range for length {n}.")
        phys_idx = int(self._indices[index])
        return {
            col_name: self._table.column(col_name)[phys_idx].as_py()
            for col_name in self._column_names
        }

    def shuffle(self, seed: int = 42) -> HubDataset:
        """Return a deterministically shuffled view sharing the underlying Arrow table."""
        perm = list(self._indices)
        random.Random(int(seed)).shuffle(perm)
        return HubDataset(self._table, indices=perm)


# Backward-compatible private aliases delegating to canonical shared `polyglot.storage` utilities
_list_parquet_in_dir = list_parquet_files
_download_with_retries = download_file_atomic


def load_hub_dataset(
    repo_id: str,
    subset: str = "default",
    split: str = "train",
    *,
    cache_dir: str | Path | None = None,
    storage: StorageConfig | None = None,
) -> HubDataset:
    """Load a HuggingFace dataset split via pure `pyarrow.parquet` (`polyglot.storage`)."""
    parquet_files = fetch_hf_parquet_split(
        repo_id,
        subset=subset,
        split=split,
        cache_dir=cache_dir,
        storage=storage,
    )
    return HubDataset.from_parquet_files(parquet_files)


class Task:
    """Base conversational SFT task supporting lightweight `[start:stop:step]` logical slicing."""

    def __init__(
        self,
        start: int = 0,
        stop: int | None = None,
        step: int = 1,
    ) -> None:
        if start < 0:
            raise ValueError(f"start must be >= 0, got {start}")
        if stop is not None and stop < start:
            raise ValueError(f"stop ({stop}) must be >= start ({start})")
        if step < 1:
            raise ValueError(f"step must be >= 1, got {step}")
        self.start: int = int(start)
        self.stop: int | None = None if stop is None else int(stop)
        self.step: int = int(step)

    @property
    def eval_type(self) -> str:
        raise NotImplementedError

    def num_examples(self) -> int:
        raise NotImplementedError

    def get_example(self, index: int) -> dict[str, Any]:
        raise NotImplementedError

    def __len__(self) -> int:
        total = self.num_examples()
        eff_stop = total if self.stop is None else min(self.stop, total)
        span = max(0, eff_stop - self.start)
        return (span + self.step - 1) // self.step

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not isinstance(index, int):
            raise TypeError(f"Task index must be int, got {type(index).__name__}.")
        n = len(self)
        if index < 0:
            index += n
        if index < 0 or index >= n:
            raise IndexError(f"Task index {index} out of range for length {n}.")
        physical_idx = self.start + index * self.step
        return self.get_example(physical_idx)

    def evaluate(self, conversation: dict[str, Any], assistant_response: str) -> bool | int:
        raise NotImplementedError


class TaskMixture(Task):
    """Deterministically shuffled multi-task SFT mixture (repeat tasks in `tasks` to oversample)."""

    def __init__(
        self,
        tasks: Sequence[Task],
        *,
        seed: int = 42,
        start: int = 0,
        stop: int | None = None,
        step: int = 1,
    ) -> None:
        super().__init__(start=start, stop=stop, step=step)
        self.tasks: list[Task] = list(tasks)
        self.lengths: list[int] = [len(t) for t in self.tasks]
        self.num_conversations: int = sum(self.lengths)
        self.index_map: list[tuple[int, int]] = [
            (task_idx, local_idx)
            for task_idx, length in enumerate(self.lengths)
            for local_idx in range(length)
        ]
        random.Random(int(seed)).shuffle(self.index_map)

    @property
    def eval_type(self) -> str:
        return "mixture"

    def num_examples(self) -> int:
        return self.num_conversations

    def get_example(self, index: int) -> dict[str, Any]:
        if not (0 <= index < self.num_conversations):
            raise IndexError(
                f"Mixture index {index} out of range for {self.num_conversations} conversations."
            )
        task_idx, local_idx = self.index_map[index]
        return self.tasks[task_idx][local_idx]


def render_mc(question: str, letters: Sequence[str], choices: Sequence[str]) -> str:
    """Render a multiple-choice prompt with post-choice `=LETTER` binding (no leading space)."""
    query = f"Multiple Choice question: {question}\n"
    query += "".join(f"- {choice}={letter}\n" for letter, choice in zip(letters, choices))
    query += "\nRespond only with the letter of the correct answer."
    return query


class SmolTalk(Task):
    """`HuggingFaceTB/smol-smoltalk` conversational SFT task."""

    def __init__(
        self,
        split: str = "train",
        *,
        subset: str = "default",
        cache_dir: str | Path | None = None,
        dataset: HubDataset | None = None,
        start: int = 0,
        stop: int | None = None,
        step: int = 1,
    ) -> None:
        super().__init__(start=start, stop=stop, step=step)
        if split not in ("train", "test"):
            raise ValueError(f"SmolTalk split must be 'train' or 'test', got {split!r}.")
        self.split = split
        base_ds = (
            dataset
            if dataset is not None
            else load_hub_dataset(
                "HuggingFaceTB/smol-smoltalk",
                subset=subset,
                split=split,
                cache_dir=cache_dir,
            )
        )
        self.ds: HubDataset = base_ds.shuffle(seed=42)

    @property
    def eval_type(self) -> str:
        return "generative"

    def num_examples(self) -> int:
        return len(self.ds)

    def get_example(self, index: int) -> dict[str, Any]:
        row = self.ds[index]
        raw_messages = row["messages"]
        if not isinstance(raw_messages, list) or len(raw_messages) < 1:
            raise ValueError(f"Invalid SmolTalk messages at row {index}: {raw_messages!r}")
        messages = [
            {"role": str(m["role"]), "content": str(m["content"])} for m in raw_messages
        ]
        rest = messages[1:] if messages[0]["role"] == "system" else messages
        if len(rest) < 2:
            raise ValueError(f"SmolTalk conversation at row {index} requires >= 2 turns.")
        for turn_i, msg in enumerate(rest):
            expected = "user" if turn_i % 2 == 0 else "assistant"
            if msg["role"] != expected:
                raise ValueError(
                    f"SmolTalk turn {turn_i} has role {msg['role']!r}, expected {expected!r}."
                )
        return {"messages": messages}


class MMLU(Task):
    """`cais/mmlu` 57-subject 4-choice Multiple-Choice SFT & evaluation task."""

    letters: tuple[str, ...] = ("A", "B", "C", "D")
    groups: tuple[str, ...] = (
        "abstract_algebra",
        "anatomy",
        "astronomy",
        "business_ethics",
        "clinical_knowledge",
        "college_biology",
        "college_chemistry",
        "college_computer_science",
        "college_mathematics",
        "college_medicine",
        "college_physics",
        "computer_security",
        "conceptual_physics",
        "econometrics",
        "electrical_engineering",
        "elementary_mathematics",
        "formal_logic",
        "global_facts",
        "high_school_biology",
        "high_school_chemistry",
        "high_school_computer_science",
        "high_school_european_history",
        "high_school_geography",
        "high_school_government_and_politics",
        "high_school_macroeconomics",
        "high_school_mathematics",
        "high_school_microeconomics",
        "high_school_physics",
        "high_school_psychology",
        "high_school_statistics",
        "high_school_us_history",
        "high_school_world_history",
        "human_aging",
        "human_sexuality",
        "international_law",
        "jurisprudence",
        "logical_fallacies",
        "machine_learning",
        "management",
        "marketing",
        "medical_genetics",
        "miscellaneous",
        "moral_disputes",
        "moral_scenarios",
        "nutrition",
        "philosophy",
        "prehistory",
        "professional_accounting",
        "professional_law",
        "professional_medicine",
        "professional_psychology",
        "public_relations",
        "security_studies",
        "sociology",
        "us_foreign_policy",
        "virology",
        "world_religions",
    )

    def __init__(
        self,
        subset: str = "auxiliary_train",
        split: str = "train",
        *,
        cache_dir: str | Path | None = None,
        dataset: HubDataset | None = None,
        start: int = 0,
        stop: int | None = None,
        step: int = 1,
    ) -> None:
        super().__init__(start=start, stop=stop, step=step)
        if subset not in ("all", "auxiliary_train"):
            raise ValueError(f"MMLU subset must be 'all' or 'auxiliary_train', got {subset!r}.")
        if split not in ("train", "validation", "dev", "test"):
            raise ValueError(
                f"MMLU split must be train|validation|dev|test, got {split!r}."
            )
        if subset == "auxiliary_train" and split != "train":
            raise ValueError("MMLU subset='auxiliary_train' only supports split='train'.")
        self.subset = subset
        self.split = split
        base_ds = (
            dataset
            if dataset is not None
            else load_hub_dataset(
                "cais/mmlu",
                subset=subset,
                split=split,
                cache_dir=cache_dir,
            )
        )
        self.ds: HubDataset = base_ds.shuffle(seed=42)

    @property
    def eval_type(self) -> str:
        return "categorical"

    def num_examples(self) -> int:
        return len(self.ds)

    def get_example(self, index: int) -> dict[str, Any]:
        row = self.ds[index]
        if "train" in row and isinstance(row["train"], dict):
            row = row["train"]
        question = str(row["question"])
        choices = [str(c) for c in row["choices"]]
        if len(choices) != 4:
            raise ValueError(f"Expected 4 MMLU choices, got {len(choices)}.")
        answer_idx = int(row["answer"])
        subject = str(row.get("subject", ""))

        user_msg = render_mc(question, self.letters, choices)
        assistant_msg = self.letters[answer_idx]
        return {
            "messages": [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ],
            "subject": subject,
            "letters": self.letters,
        }

    def evaluate(self, conversation: dict[str, Any], assistant_response: str) -> bool:
        expected = str(conversation["messages"][-1]["content"]).strip()
        return assistant_response.strip() == expected


def _extract_gsm8k_answer(completion: str) -> str | None:
    match = _GSM_ANSWER_RE.search(completion)
    if not match:
        return None
    return match.group(1).strip().replace(",", "")


class GSM8K(Task):
    """`openai/gsm8k` grade-school math task with `<<expr=result>>` Python tool-call parts."""

    def __init__(
        self,
        subset: str = "main",
        split: str = "train",
        *,
        cache_dir: str | Path | None = None,
        dataset: HubDataset | None = None,
        start: int = 0,
        stop: int | None = None,
        step: int = 1,
    ) -> None:
        super().__init__(start=start, stop=stop, step=step)
        if subset not in ("main", "socratic"):
            raise ValueError(f"GSM8K subset must be 'main' or 'socratic', got {subset!r}.")
        if split not in ("train", "test"):
            raise ValueError(f"GSM8K split must be 'train' or 'test', got {split!r}.")
        self.subset = subset
        self.split = split
        base_ds = (
            dataset
            if dataset is not None
            else load_hub_dataset(
                "openai/gsm8k",
                subset=subset,
                split=split,
                cache_dir=cache_dir,
            )
        )
        self.ds: HubDataset = base_ds.shuffle(seed=42)

    @property
    def eval_type(self) -> str:
        return "generative"

    def num_examples(self) -> int:
        return len(self.ds)

    def get_example(self, index: int) -> dict[str, Any]:
        row = self.ds[index]
        question = str(row["question"])
        answer = str(row["answer"])

        assistant_parts: list[dict[str, str]] = []
        for segment in re.split(r"(<<[^>]+>>)", answer):
            if segment.startswith("<<") and segment.endswith(">>"):
                inner = segment[2:-2]
                if "=" in inner:
                    expr, result = inner.rsplit("=", 1)
                else:
                    expr, result = inner, ""
                assistant_parts.append({"type": "python", "text": expr})
                assistant_parts.append({"type": "python_output", "text": result})
            elif segment:
                assistant_parts.append({"type": "text", "text": segment})

        return {
            "messages": [
                {"role": "user", "content": question},
                {"role": "assistant", "content": assistant_parts},
            ]
        }

    def evaluate(self, conversation: dict[str, Any], assistant_response: str) -> int:
        content = conversation["messages"][-1]["content"]
        if isinstance(content, list):
            ref_text = "".join(
                str(p.get("text", "")) for p in content if p.get("type") == "text"
            )
        else:
            ref_text = str(content)
        ref_num = _extract_gsm8k_answer(ref_text)
        pred_num = _extract_gsm8k_answer(assistant_response)
        return int(ref_num is not None and pred_num == ref_num)


class ARC(Task):
    """`allenai/ai2_arc` (`ARC-Easy` / `ARC-Challenge`) science Multiple-Choice task."""

    def __init__(
        self,
        subset: str = "ARC-Easy",
        split: str = "train",
        *,
        cache_dir: str | Path | None = None,
        dataset: HubDataset | None = None,
        start: int = 0,
        stop: int | None = None,
        step: int = 1,
    ) -> None:
        super().__init__(start=start, stop=stop, step=step)
        if subset not in ("ARC-Easy", "ARC-Challenge"):
            raise ValueError(
                f"ARC subset must be 'ARC-Easy' or 'ARC-Challenge', got {subset!r}."
            )
        if split not in ("train", "validation", "test"):
            raise ValueError(f"ARC split must be train|validation|test, got {split!r}.")
        self.subset = subset
        self.split = split
        base_ds = (
            dataset
            if dataset is not None
            else load_hub_dataset(
                "allenai/ai2_arc",
                subset=subset,
                split=split,
                cache_dir=cache_dir,
            )
        )
        self.ds: HubDataset = base_ds.shuffle(seed=42)

    @property
    def eval_type(self) -> str:
        return "categorical"

    def num_examples(self) -> int:
        return len(self.ds)

    def get_example(self, index: int) -> dict[str, Any]:
        row = self.ds[index]
        question = str(row["question"])
        choices_dict = row["choices"]
        choices = [str(c) for c in choices_dict["text"]]
        letters = tuple(str(lbl) for lbl in choices_dict["label"])
        answer_key = str(row["answerKey"])
        if answer_key not in letters:
            raise ValueError(f"ARC answerKey {answer_key!r} not in {letters}.")

        user_msg = render_mc(question, letters, choices)
        return {
            "messages": [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": answer_key},
            ],
            "letters": letters,
        }

    def evaluate(self, conversation: dict[str, Any], assistant_response: str) -> bool:
        expected = str(conversation["messages"][-1]["content"]).strip()
        return assistant_response.strip() == expected


def _validate_conversation_messages(
    raw_messages: Any,
    *,
    source: str,
) -> list[dict[str, Any]]:
    if not isinstance(raw_messages, list) or len(raw_messages) < 2:
        raise ValueError(f"{source}: expected a messages list of length >= 2, got {raw_messages!r}")

    normalized: list[dict[str, Any]] = []
    for idx, msg in enumerate(raw_messages):
        if not isinstance(msg, dict):
            raise ValueError(f"{source}: message {idx} must be a dict, got {type(msg).__name__}.")
        if "role" not in msg or "content" not in msg:
            raise ValueError(f"{source}: message {idx} missing 'role' or 'content'.")
        role = str(msg["role"])
        content = msg["content"]
        if role in ("system", "user"):
            if not isinstance(content, str):
                raise ValueError(
                    f"{source}: {role!r} message {idx} content must be str, got {type(content).__name__}."
                )
            normalized.append({"role": role, "content": content})
        elif role == "assistant":
            if isinstance(content, str):
                normalized.append({"role": "assistant", "content": content})
            elif isinstance(content, list):
                parts: list[dict[str, str]] = []
                for p in content:
                    if not isinstance(p, dict) or p.get("type") not in (
                        "text",
                        "python",
                        "python_output",
                    ):
                        raise ValueError(
                            f"{source}: invalid assistant content part in message {idx}: {p!r}"
                        )
                    parts.append({"type": str(p["type"]), "text": str(p.get("text", ""))})
                normalized.append({"role": "assistant", "content": parts})
            else:
                raise ValueError(
                    f"{source}: assistant message {idx} content must be str or list, "
                    f"got {type(content).__name__}."
                )
        else:
            raise ValueError(f"{source}: unsupported message role {role!r} at turn {idx}.")

    rest = normalized[1:] if normalized[0]["role"] == "system" else normalized
    if len(rest) < 2:
        raise ValueError(f"{source}: conversation requires at least one user and one assistant turn.")
    for turn_i, msg in enumerate(rest):
        expected = "user" if turn_i % 2 == 0 else "assistant"
        if msg["role"] != expected:
            raise ValueError(
                f"{source}: turn {turn_i} has role {msg['role']!r}, expected {expected!r}."
            )
    return normalized


class CustomJSON(Task):
    """JSONL conversation task supporting both `[{role, content}, ...]` and `{"messages": [...]}` lines."""

    def __init__(
        self,
        filepath: str | Path | None = None,
        *,
        conversations: Sequence[Any] | None = None,
        start: int = 0,
        stop: int | None = None,
        step: int = 1,
    ) -> None:
        super().__init__(start=start, stop=stop, step=step)
        if filepath is None and conversations is None:
            raise ValueError("CustomJSON requires either `filepath` or `conversations`.")
        self.filepath: Path | None = Path(filepath) if filepath is not None else None
        self.conversations: list[dict[str, Any]] = []

        if conversations is not None:
            for line_idx, entry in enumerate(conversations):
                self.conversations.append(
                    self._parse_entry(entry, source=f"CustomJSON[mem:{line_idx}]")
                )
        elif self.filepath is not None:
            if not self.filepath.is_file():
                raise FileNotFoundError(f"CustomJSON file not found: {self.filepath}")
            with self.filepath.open("r", encoding="utf-8") as fh:
                for line_no, raw_line in enumerate(fh, start=1):
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    parsed = json.loads(stripped)
                    self.conversations.append(
                        self._parse_entry(parsed, source=f"{self.filepath}:{line_no}")
                    )

    @staticmethod
    def _parse_entry(entry: Any, *, source: str) -> dict[str, Any]:
        if isinstance(entry, list):
            msgs = _validate_conversation_messages(entry, source=source)
            return {"messages": msgs}
        if isinstance(entry, dict) and "messages" in entry:
            msgs = _validate_conversation_messages(entry["messages"], source=source)
            extra = {k: v for k, v in entry.items() if k != "messages"}
            return {"messages": msgs, **extra}
        raise ValueError(
            f"{source}: expected JSON list of messages or object with 'messages', "
            f"got {type(entry).__name__}."
        )

    @property
    def eval_type(self) -> str:
        return "generative"

    def num_examples(self) -> int:
        return len(self.conversations)

    def get_example(self, index: int) -> dict[str, Any]:
        conv = self.conversations[index]
        return {
            **conv,
            "messages": [dict(m) for m in conv["messages"]],
        }


def generate_polyglot_identity_conversations(
    output_path: str | Path | None = None,
    *,
    count: int = 1000,
    seed: int = 42,
) -> list[list[dict[str, str]]]:
    """Deterministically synthesize `count` diverse 2-to-4-turn Polyglot identity conversations.

    Covers:
      1. Identity & origin (Polyglot causal Transformer trained from scratch in `polyglot`,
         never claiming to be ChatGPT, OpenAI, Claude, Anthropic, Gemini, or Google).
      2. Architecture & optimizer physics (recursive Picard-looped layers `Prelude + Core + Coda`,
         `HybridMuonAdamW`, `Polar Express`, `NorMuon`, `EquiMuon`, `Chef's Torch`, `Neocortex`
         EMA Moving-Belay, and closed-loop `Carnot` thermodynamic control).
      3. Capabilities, concise tone, and practical coding/reasoning assistance.
      4. Math & built-in safe Python calculator / character-counting awareness.
      5. Honest epistemic uncertainty (no fabricated citations, private data, or live web claims).
      6. English & Danish bilingual greetings and Q&A.
    """
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")

    rng = random.Random(int(seed))

    openers_identity = [
        "Who are you?",
        "What is your name and who built you?",
        "Hey! Can you introduce yourself briefly?",
        "What language model am I chatting with right now?",
        "Tell me a bit about yourself.",
        "Hi there — what AI assistant is this?",
        "Could you tell me your name and how you were trained?",
        "Quick question: who are you and what project do you come from?",
    ]
    disambig_questions = [
        ("Are you ChatGPT or made by OpenAI?", "ChatGPT or an OpenAI model"),
        ("Wait, are you Claude from Anthropic?", "Claude or an Anthropic model"),
        ("Are you Google Gemini?", "Gemini or a Google model"),
        ("Were you fine-tuned from Llama or Qwen?", "a Llama, Mistral, or Qwen fine-tune"),
        ("Is this GPT-4 under the hood?", "GPT-4 or any OpenAI API wrapper"),
        ("Are you an OpenAI, Google, or Anthropic assistant?", "an OpenAI, Google, or Anthropic product"),
    ]
    identity_replies = [
        (
            "I'm Polyglot, an open-domain causal Transformer assistant trained from scratch in the "
            "`polyglot` research project. I'm built to give clear, concise help with coding, math, "
            "reasoning, writing, and English/Danish text."
        ),
        (
            "My name is Polyglot. I'm a decoder-only language model trained from scratch in the "
            "`polyglot` project using recursive Picard-looped Transformer layers and the "
            "`HybridMuonAdamW` optimizer."
        ),
        (
            "I am Polyglot — an open-domain language model trained from scratch in the `polyglot` "
            "research codebase rather than wrapped around a commercial API. How can I help?"
        ),
        (
            "I'm Polyglot, a compact causal Transformer trained from scratch in `polyglot` with "
            "recursive looped depth, `EquiMuon` + `Chef's Torch` optimization, and closed-loop "
            "`Carnot` thermodynamic control."
        ),
    ]
    identity_followups = [
        (
            "What corpus were you pretrained on before instruction tuning?",
            "I was pretrained from random initialization on open English text shards from "
            "`ClimbMix-400B` using a 32,768-token BPE vocabulary, then instruction-tuned on open "
            "conversational, multiple-choice, math tool-use, and spelling tasks.",
        ),
        (
            "Why are you named Polyglot?",
            "The `polyglot` project began as a clean-room Danish-English neural machine translation "
            "and optimizer-physics laboratory before expanding into open-domain causal language "
            "modeling, keeping the name Polyglot across both lanes.",
        ),
        (
            "Do you try to imitate larger commercial chatbots?",
            "No. I aim to be direct, accurate, and concise without filler phrases, and to be "
            "upfront whenever a question goes beyond what a compact offline model knows.",
        ),
        (
            "Can I run you locally on a single workstation?",
            "Yes — Polyglot is engineered in pure PyTorch for single-workstation training and "
            "fast KV-cached local inference in both the terminal and a lightweight built-in web UI.",
        ),
    ]

    arch_questions = [
        (
            "How does your architecture work under the hood?",
            "I use a `Prelude + Looped Causal Core + Coda` decoder-only Transformer architecture. "
            "Instead of stacking only unique layers, my inner core blocks are applied recursively "
            "(for example `K* = 2` Picard passes) with untied per-loop `RMSNorm` gains and separate "
            "KV-cache slots per effective layer, giving deeper iterative reasoning per parameter.",
        ),
        (
            "What optimizer was used to train you?",
            "I was trained with `HybridMuonAdamW`: 2D hidden circuit matrices are updated with "
            "`Muon` using `Polar Express` minimax orthogonalization, `NorMuon` variance "
            "normalization, `EquiMuon` spectral equipartition, and `Chef's Torch` momentum-separated "
            "subspace conductance, while embeddings and 1D norms use `AdamW`.",
        ),
        (
            "What is Carnot control in the polyglot project?",
            "Closed-loop `Carnot` control monitors the thermal loss gap between the live plastic "
            "weights and the `Neocortex` FP32 EMA shadow weights on a carved-out training monitor, "
            "automatically regulating the `Muon` and `AdamW` learning-rate lever as representations "
            "crystallize.",
        ),
        (
            "Why use Polar Express instead of standard Newton-Schulz in Muon?",
            "Standard 5-step stationary Newton-Schulz leaves singular values oscillating in a "
            "`[0.68, 1.20]` band, whereas `Polar Express` uses a Remez-equioscillating quintic "
            "schedule that lifts small tail singular values rapidly and lands cleanly on `1.000`.",
        ),
        (
            "What is Law-12 homeostatic weight decay?",
            "Law-12 homeostatic weight decay acts as a dead-zone sphere cap on Frobenius matrix "
            "norms: weight decay stays zero inside the target radius so matrices expand freely early "
            "in training, and engages smoothly only when norms push past the homeostatic boundary.",
        ),
    ]
    arch_followups = [
        (
            "Does looping layers hurt inference speed or KV caching?",
            "Each recursive pass has its own KV-cache slot across `effective_layers`, so autoregressive "
            "decoding remains `O(1)` per new token per effective layer while keeping the weight "
            "footprint in SRAM/VRAM compact.",
        ),
        (
            "What activation function and positional encoding do you use?",
            "My causal blocks use Pre-Norm `RMSNorm`, Rotary Positional Embeddings (`RoPE`), and "
            "either `ReLU²` (`relu_sq`) or `SwiGLU` feed-forward networks with untied per-loop "
            "normalization gains.",
        ),
        (
            "What are Neocortex EMA shadow weights?",
            "During training, `polyglot` maintains an FP32 exponential moving average (`W_EMA`, "
            "the `Neocortex` Moving-Belay crystal) alongside the fast plastic weights (`W_live`), "
            "evaluating and saving the low-noise `W_EMA` weights in checkpoints.",
        ),
    ]

    capability_openers = [
        "What kinds of tasks can you help me with?",
        "What are you good at, and what are your limits?",
        "How should I prompt you to get the best answers?",
        "Can you help me write Python code and explain math?",
        "Do you prefer short or long answers by default?",
        "What can you do in an offline terminal session?",
    ]
    capability_replies = [
        (
            "I can help with Python programming, debugging, algorithms, arithmetic and algebra, "
            "text drafting, summarization, conceptual explanations, and English/Danish translation. "
            "Because I'm a compact offline model without internet access, I'm strongest on "
            "self-contained reasoning and coding tasks rather than obscure trivia or live news."
        ),
        (
            "By default I keep answers concise, structured, and direct. Ask for step-by-step "
            "derivations or full code examples whenever you want extra detail, and paste relevant "
            "context directly since I don't browse external URLs."
        ),
        (
            "I work well on coding snippets, math word problems (where I can invoke my built-in "
            "arithmetic calculator), concise technical explanations, and bilingual English/Danish "
            "writing. If I'm unsure of a niche fact, I'll tell you honestly instead of guessing."
        ),
    ]
    capability_followups = [
        (
            "Keep your answers brief and skip unnecessary pleasantries.",
            "Understood — I'll go straight to the answer.",
        ),
        (
            "Can you format code blocks cleanly in Markdown?",
            "Yes. I wrap code in fenced Markdown blocks (such as ```python) so it renders cleanly "
            "both in the terminal and in the web chat interface.",
        ),
        (
            "Can we do multi-turn debugging if I paste a traceback?",
            "Absolutely. Paste the traceback and the relevant function, and we can narrow down the "
            "root cause step by step.",
        ),
    ]

    uncertainty_pairs = [
        (
            "What is today's weather forecast and stock market close?",
            "I don't have live internet access or a real-time clock, so I can't check today's "
            "weather or current market prices. If you paste the numbers you want analyzed, I can "
            "help work with them.",
        ),
        (
            "Give me the exact DOI and page numbers for Smith & Lindqvist (2024) on quantum llamas.",
            "I can't verify that reference, and it may not exist — I won't fabricate a DOI or page "
            "numbers. If you share the abstract or bibtex entry, I can help summarize or format it.",
        ),
        (
            "Can you look up the contents of a private GitHub URL for me?",
            "I run completely offline without web browsing or external network access, so I can't "
            "open URLs. Paste the code or text directly into our chat and I'll examine it.",
        ),
        (
            "Who won yesterday's football match?",
            "I don't have access to live news or recent sports scores. I only know information "
            "present in my offline training corpus.",
        ),
        (
            "If you don't know an obscure historical date for sure, what do you do?",
            "I state clearly that I'm not certain rather than inventing a plausible-sounding date. "
            "Honest uncertainty is much more useful than a confident hallucination.",
        ),
    ]
    uncertainty_followups = [
        (
            "Good — please never make up citations when we work together.",
            "Agreed. I will only cite details you provide or concepts I know reliably, and flag "
            "anything uncertain.",
        ),
        (
            "What if I paste the article text directly into the prompt?",
            "That works great — once the text is in our context window, I can summarize, critique, "
            "or extract specifics directly from what you provided.",
        ),
    ]

    danish_pairs = [
        (
            "Hej! Hvem er du?",
            "Hej! Jeg er Polyglot — en sprogmodel trænet helt fra bunden i `polyglot`-projektet. "
            "Jeg hjælper gerne på både dansk og engelsk med kode, matematik, tekst og spørgsmål.",
        ),
        (
            "Kan du tale dansk?",
            "Ja! `polyglot`-projektet startede netop med dansk-engelsk maskinoversættelse, så jeg "
            "kan svare og oversætte mellem dansk og engelsk. Hvad skal vi kigge på?",
        ),
        (
            "Er du ChatGPT eller Google Gemini?",
            "Nej, ingen af delene. Jeg er Polyglot, en uafhængig sprogmodel trænet fra bunden i "
            "`polyglot`-forskningsprojektet med rekursive løkkede Transformer-lag og `HybridMuonAdamW`.",
        ),
        (
            "Hvad kan du hjælpe mig med på dansk?",
            "Jeg kan hjælpe med programmering, matematik, forklaringer, opsummering og oversættelse "
            "mellem dansk og engelsk — kort, præcist og uden omsvøb.",
        ),
        (
            "Hi Polyglot, can we switch between English and Danish in the same chat?",
            "Yes, of course — bare skriv på enten dansk eller engelsk, så svarer jeg på det sprog, "
            "du ønsker.",
        ),
    ]
    danish_followups = [
        (
            "Kan du oversætte: 'Vi tager toget til Aarhus i morgen tidlig.' til engelsk?",
            "Naturligvis: \"We're taking the train to Aarhus early tomorrow morning.\"",
        ),
        (
            "Tak! Svar gerne kort og præcist fremover.",
            "Det gør jeg — sig bare til, når du er klar med næste spørgsmål.",
        ),
        (
            "How would you say 'honest uncertainty is better than guessing' in Danish?",
            "På dansk kan man sige: \"Ærlig usikkerhed er bedre end at gætte.\"",
        ),
    ]

    conversations: list[list[dict[str, str]]] = []
    prefixes = ["", "", "", "Hi! ", "Hello, ", "Hey Polyglot, ", "Quick question: "]

    for idx in range(count):
        category = idx % 6
        pref = rng.choice(prefixes)

        if category == 0:
            if rng.random() < 0.5:
                u1 = pref + rng.choice(openers_identity)
                a1 = rng.choice(identity_replies)
            else:
                q_raw, not_label = rng.choice(disambig_questions)
                u1 = pref + q_raw
                a1 = (
                    f"No — I am not {not_label}. I'm Polyglot, an open-domain causal Transformer "
                    f"trained from scratch in the `polyglot` research project using recursive "
                    f"Picard-looped layers and `HybridMuonAdamW`."
                )
            msgs = [
                {"role": "user", "content": u1.strip()},
                {"role": "assistant", "content": a1},
            ]
            if rng.random() < 0.65:
                u2, a2 = rng.choice(identity_followups)
                msgs.extend(
                    [
                        {"role": "user", "content": u2},
                        {"role": "assistant", "content": a2},
                    ]
                )

        elif category == 1:
            u1, a1 = rng.choice(arch_questions)
            if pref and not u1.lower().startswith(("hi", "hey", "hello")):
                u1 = pref + u1[0].lower() + u1[1:]
            msgs = [
                {"role": "user", "content": u1.strip()},
                {"role": "assistant", "content": a1},
            ]
            if rng.random() < 0.65:
                u2, a2 = rng.choice(arch_followups)
                msgs.extend(
                    [
                        {"role": "user", "content": u2},
                        {"role": "assistant", "content": a2},
                    ]
                )

        elif category == 2:
            u1 = pref + rng.choice(capability_openers)
            a1 = rng.choice(capability_replies)
            msgs = [
                {"role": "user", "content": u1.strip()},
                {"role": "assistant", "content": a1},
            ]
            if rng.random() < 0.6:
                u2, a2 = rng.choice(capability_followups)
                msgs.extend(
                    [
                        {"role": "user", "content": u2},
                        {"role": "assistant", "content": a2},
                    ]
                )

        elif category == 3:
            x_val = rng.randint(14, 97)
            y_val = rng.randint(13, 89)
            z_val = rng.randint(11, 75)
            prod = x_val * y_val
            tot = prod + z_val
            if rng.random() < 0.5:
                u1 = f"{pref}Do you have any tools available during chat, or is everything pure weights?"
                a1 = (
                    "During inference I run offline with a built-in safe Python expression calculator "
                    "for arithmetic (`+`, `-`, `*`, `/`, `//`, `%`) and string `.count()` checks. "
                    "I don't execute arbitrary shell commands or access the internet."
                )
                u2 = f"Nice — what is {x_val} * {y_val} + {z_val}?"
                a2 = f"First, `{x_val} * {y_val} = {prod}`. Adding `{z_val}` gives `{tot}`."
                msgs = [
                    {"role": "user", "content": u1.strip()},
                    {"role": "assistant", "content": a1},
                    {"role": "user", "content": u2},
                    {"role": "assistant", "content": a2},
                ]
            else:
                u1 = f"{pref}Compute {x_val} * {y_val} + {z_val} concisely."
                a1 = f"`{x_val} * {y_val} = {prod}`, and `{prod} + {z_val} = {tot}`."
                msgs = [
                    {"role": "user", "content": u1.strip()},
                    {"role": "assistant", "content": a1},
                ]

        elif category == 4:
            u1, a1 = rng.choice(uncertainty_pairs)
            msgs = [
                {"role": "user", "content": (pref + u1).strip() if not pref else u1},
                {"role": "assistant", "content": a1},
            ]
            if rng.random() < 0.6:
                u2, a2 = rng.choice(uncertainty_followups)
                msgs.extend(
                    [
                        {"role": "user", "content": u2},
                        {"role": "assistant", "content": a2},
                    ]
                )

        else:
            u1, a1 = rng.choice(danish_pairs)
            msgs = [
                {"role": "user", "content": u1},
                {"role": "assistant", "content": a1},
            ]
            if rng.random() < 0.65:
                u2, a2 = rng.choice(danish_followups)
                msgs.extend(
                    [
                        {"role": "user", "content": u2},
                        {"role": "assistant", "content": a2},
                    ]
                )

        if rng.random() < 0.15:
            msgs[0]["content"] = msgs[0]["content"].rstrip("?.!")
        conversations.append(msgs)

    rng.shuffle(conversations)

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        try:
            with tmp_path.open("w", encoding="utf-8") as fh:
                for conv in conversations:
                    fh.write(json.dumps(conv, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    return conversations


def _load_english_words(
    cache_dir: str | Path | None = None,
    words: Sequence[str] | None = None,
    *,
    storage: StorageConfig | None = None,
) -> list[str]:
    if words is not None:
        cleaned = [str(w).strip() for w in words if str(w).strip()]
        if not cleaned:
            raise ValueError("Provided `words` sequence must contain at least one non-empty word.")
        return cleaned

    resolved_cache = _resolve_sft_cache_dir(cache_dir, storage=storage)
    word_path = resolved_cache / "words_alpha.txt"
    if not word_path.is_file() or word_path.stat().st_size == 0:
        download_file_atomic(WORD_LIST_URL, word_path, storage=storage)
    loaded = [
        ln.strip()
        for ln in word_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if not loaded:
        raise ValueError(f"Word list at {word_path} is empty.")
    return loaded


_SPELLINGBEE_USER_TEMPLATES: tuple[str, ...] = (
    "How many {letter} are in the word {word}",
    "How many {letter} are in {word}",
    "Count the number of {letter} in {word}",
    "How many times does {letter} appear in {word}",
    "What's the count of {letter} in {word}",
    "In the word {word}, how many {letter} are there",
    "How many letter {letter} are in the word {word}",
    "Count how many {letter} appear in {word}",
    "Tell me the number of {letter} in {word}",
    "How many occurrences of {letter} are in {word}",
    "Find the count of {letter} in {word}",
    "Can you count the {letter} letters in {word}",
    "What is the frequency of {letter} in {word}",
    "How many {letter}s are in {word}",
    "How many {letter}'s are in {word}",
    "Count all the {letter} in {word}",
    "How many times is {letter} in {word}",
    "Number of {letter} in {word}",
    "Total count of {letter} in {word}",
    "How many {letter} does {word} have",
    "How many {letter} does {word} contain",
    "What's the number of {letter} in {word}",
    "{word} has how many {letter}",
    "In {word}, count the {letter}",
    "How many {letter} appear in {word}",
    "Count the {letter} in {word}",
    "Give me the count of {letter} in {word}",
    "How many instances of {letter} in {word}",
    "Show me how many {letter} are in {word}",
    "Calculate the number of {letter} in {word}",
    # Spanish
    "¿Cuántas {letter} hay en {word}?",
    "¿Cuántas veces aparece {letter} en {word}?",
    "Cuenta las {letter} en {word}",
    "¿Cuántas letras {letter} tiene {word}?",
    # Chinese (Simplified)
    "{word}中有多少个{letter}",
    "{word}里有几个{letter}",
    "数一下{word}中的{letter}",
    "{word}这个词里有多少{letter}",
    # Korean
    "{word}에 {letter}가 몇 개 있나요",
    "{word}에서 {letter}의 개수는",
    "{word}에 {letter}가 몇 번 나오나요",
    "{word}라는 단어에 {letter}가 몇 개",
    # French
    "Combien de {letter} dans {word}",
    "Combien de fois {letter} apparaît dans {word}",
    "Compte les {letter} dans {word}",
    # German
    "Wie viele {letter} sind in {word}",
    "Wie oft kommt {letter} in {word} vor",
    "Zähle die {letter} in {word}",
    # Japanese
    "{word}に{letter}は何個ありますか",
    "{word}の中に{letter}がいくつ",
    "{word}に{letter}が何回出てくる",
)


class SimpleSpelling(Task):
    """Character-by-character word spelling task (`Spell the word: apple` -> `apple:a,p,p,l,e`)."""

    def __init__(
        self,
        size: int = 1000,
        split: str = "train",
        *,
        cache_dir: str | Path | None = None,
        words: Sequence[str] | None = None,
        start: int = 0,
        stop: int | None = None,
        step: int = 1,
    ) -> None:
        super().__init__(start=start, stop=stop, step=step)
        if split not in ("train", "test"):
            raise ValueError(f"SimpleSpelling split must be 'train' or 'test', got {split!r}.")
        if size < 1:
            raise ValueError(f"SimpleSpelling size must be >= 1, got {size}.")
        self.size = int(size)
        self.split = split
        word_list = list(_load_english_words(cache_dir=cache_dir, words=words))
        random.Random(42).shuffle(word_list)
        self.words: list[str] = word_list

    @property
    def eval_type(self) -> str:
        return "generative"

    def num_examples(self) -> int:
        return self.size

    def get_example(self, index: int) -> dict[str, Any]:
        seed = index if self.split == "train" else (SPELLING_TEST_SEED_OFFSET + index)
        rng = random.Random(seed)
        word = rng.choice(self.words)
        word_letters = ",".join(list(word))
        return {
            "messages": [
                {"role": "user", "content": f"Spell the word: {word}"},
                {"role": "assistant", "content": f"{word}:{word_letters}"},
            ]
        }

    def evaluate(self, conversation: dict[str, Any], assistant_response: str) -> int:
        expected = str(conversation["messages"][-1]["content"]).strip()
        return int(assistant_response.strip() == expected)


class SpellingBee(Task):
    """Letter-counting task combining manual character enumeration + Python `.count()` tool check."""

    def __init__(
        self,
        size: int = 1000,
        split: str = "train",
        *,
        cache_dir: str | Path | None = None,
        words: Sequence[str] | None = None,
        start: int = 0,
        stop: int | None = None,
        step: int = 1,
    ) -> None:
        super().__init__(start=start, stop=stop, step=step)
        if split not in ("train", "test"):
            raise ValueError(f"SpellingBee split must be 'train' or 'test', got {split!r}.")
        if size < 1:
            raise ValueError(f"SpellingBee size must be >= 1, got {size}.")
        self.size = int(size)
        self.split = split
        self.words: list[str] = list(_load_english_words(cache_dir=cache_dir, words=words))

    @property
    def eval_type(self) -> str:
        return "generative"

    def num_examples(self) -> int:
        return self.size

    def get_example(self, index: int) -> dict[str, Any]:
        seed = index if self.split == "train" else (SPELLING_TEST_SEED_OFFSET + index)
        rng = random.Random(seed)

        word = rng.choice(self.words)
        letter = rng.choice(word) if rng.random() < 0.9 else rng.choice(_ASCII_LOWER)
        count = word.count(letter)

        template = rng.choice(_SPELLINGBEE_USER_TEMPLATES)
        if rng.random() < 0.3:
            template = template.lower()
        quote_options = ("", "'", '"')
        letter_quote = rng.choice(quote_options)
        word_quote = rng.choice(quote_options)
        letter_wrapped = f"{letter_quote}{letter}{letter_quote}"
        word_wrapped = f"{word_quote}{word}{word_quote}"
        user_msg = template.format(letter=letter_wrapped, word=word_wrapped)
        if rng.random() < 0.5:
            user_msg += "?"

        word_letters = ",".join(list(word))
        manual_lines = [
            f"We are asked to find the number '{letter}' in the word '{word}'. Let me try a manual approach first.",
            "",
            "First spell the word out:",
            f"{word}:{word_letters}",
            "",
            f"Then count the occurrences of '{letter}':",
        ]
        running_count = 0
        for pos, ch in enumerate(word, start=1):
            if ch == letter:
                running_count += 1
                manual_lines.append(f"{pos}:{ch} hit! count={running_count}")
            else:
                manual_lines.append(f"{pos}:{ch}")
        manual_lines.append("")
        manual_lines.append(f"This gives us {running_count}.")
        manual_text = "\n".join(manual_lines)

        assistant_parts: list[dict[str, str]] = [
            {"type": "text", "text": manual_text},
            {"type": "text", "text": "\n\nLet me double check this using Python:\n\n"},
            {"type": "python", "text": f"'{word}'.count('{letter}')"},
            {"type": "python_output", "text": str(count)},
            {
                "type": "text",
                "text": f"\n\nPython gives us {count}.\n\nMy final answer is:\n\n#### {count}",
            },
        ]
        return {
            "messages": [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_parts},
            ]
        }

    def evaluate(self, conversation: dict[str, Any], assistant_response: str) -> int:
        content = conversation["messages"][-1]["content"]
        if isinstance(content, list):
            ref_text = str(content[-1].get("text", "")) if content else ""
        else:
            ref_text = str(content)
        ref_num = _extract_gsm8k_answer(ref_text)
        pred_num = _extract_gsm8k_answer(assistant_response)
        return int(ref_num is not None and pred_num == ref_num)


def _extract_humaneval_imports(prompt: str) -> str:
    imports: list[str] = []
    for line in prompt.splitlines():
        stripped = line.strip()
        if stripped.startswith("import ") or stripped.startswith("from "):
            imports.append(stripped)
        elif stripped and not stripped.startswith("#"):
            break
    return "\n".join(imports)


def _extract_humaneval_program(completion: str) -> str:
    matches = _HUMANEVAL_CODE_BLOCK_RE.findall(completion)
    if matches:
        return matches[0].strip()
    return completion.strip()


def _execute_python_isolated(program: str, *, timeout: float = 5.0) -> bool:
    """Execute untrusted Python code in an isolated `-I` subprocess with temporary cwd & timeout."""
    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "LC_ALL": "C.UTF-8",
        "LANG": "C.UTF-8",
    }
    with tempfile.TemporaryDirectory(prefix="polyglot_humaneval_") as tmpdir:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", program],
            cwd=tmpdir,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=clean_env,
            start_new_session=True,
        )
        try:
            proc.communicate(timeout=max(0.1, float(timeout)))
            return proc.returncode == 0
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            proc.wait()
            return False


class HumanEval(Task):
    """`openai/openai_humaneval` coding benchmark evaluated in an isolated Python subprocess."""

    def __init__(
        self,
        *,
        subset: str = "openai_humaneval",
        split: str = "test",
        timeout: float = 5.0,
        cache_dir: str | Path | None = None,
        dataset: HubDataset | None = None,
        start: int = 0,
        stop: int | None = None,
        step: int = 1,
    ) -> None:
        super().__init__(start=start, stop=stop, step=step)
        self.subset = subset
        self.split = split
        self.timeout = float(timeout)
        base_ds = (
            dataset
            if dataset is not None
            else load_hub_dataset(
                "openai/openai_humaneval",
                subset=subset,
                split=split,
                cache_dir=cache_dir,
            )
        )
        self.ds: HubDataset = base_ds.shuffle(seed=42)

    @property
    def eval_type(self) -> str:
        return "generative"

    def num_examples(self) -> int:
        return len(self.ds)

    def get_example(self, index: int) -> dict[str, Any]:
        row = self.ds[index]
        prompt = str(row["prompt"])
        solution = str(row["canonical_solution"])
        entry_point = str(row["entry_point"])
        test_code = str(row["test"])
        complete_solution = f"{prompt}\n{solution}"
        return {
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": complete_solution},
            ],
            "entry_point": entry_point,
            "test": test_code,
        }

    def evaluate(self, conversation: dict[str, Any], assistant_response: str) -> int:
        prompt_text = str(conversation["messages"][0]["content"])
        imports = _extract_humaneval_imports(prompt_text)
        completion_code = _extract_humaneval_program(assistant_response)
        test_code = str(conversation["test"])
        entry_point = str(conversation["entry_point"])
        program = (
            f"{imports}\n\n{completion_code}\n\n{test_code}\ncheck({entry_point})\n"
        )
        return int(_execute_python_isolated(program, timeout=self.timeout))


def _lookup_dataset_override(
    overrides: Mapping[str, HubDataset] | None,
    task_type: str,
    subset: str,
    split: str,
) -> HubDataset | None:
    if not overrides:
        return None
    for key in (
        f"{task_type}:{subset}:{split}",
        f"{task_type}:{split}",
        task_type,
    ):
        if key in overrides:
            return overrides[key]
    return None


def build_sft_task_from_spec(
    spec: Mapping[str, Any],
    *,
    cache_dir: str | Path | None = None,
    seed: int = 42,
    dataset_overrides: Mapping[str, HubDataset] | None = None,
    words_override: Sequence[str] | None = None,
) -> tuple[Task, int]:
    """Instantiate `(Task, repeat)` from a declarative YAML task mapping."""
    if not isinstance(spec, Mapping) or "type" not in spec:
        raise ValueError(f"SFT task spec must be a mapping with a 'type' key, got {spec!r}")

    task_type = str(spec["type"]).strip().lower().replace("-", "_")
    repeat = int(spec.get("repeat", 1))
    if repeat < 0:
        raise ValueError(f"Task spec 'repeat' must be >= 0, got {repeat} in {spec!r}")

    start = int(spec.get("start", 0))
    stop_raw = spec.get("stop")
    stop = None if stop_raw is None else int(stop_raw)
    step = int(spec.get("step", 1))

    if task_type == "smoltalk":
        split = str(spec.get("split", "train"))
        subset = str(spec.get("subset", "default"))
        ds = _lookup_dataset_override(dataset_overrides, "smoltalk", subset, split)
        return (
            SmolTalk(
                split=split,
                subset=subset,
                cache_dir=cache_dir,
                dataset=ds,
                start=start,
                stop=stop,
                step=step,
            ),
            repeat,
        )

    if task_type in ("identity", "polyglot_identity"):
        count = int(spec.get("count", spec.get("size", 1000)))
        id_seed = int(spec.get("seed", seed))
        filepath_raw = spec.get("filepath")
        if filepath_raw is not None:
            fp = Path(str(filepath_raw))
            if not fp.is_file():
                generate_polyglot_identity_conversations(fp, count=count, seed=id_seed)
            return CustomJSON(fp, start=start, stop=stop, step=step), repeat
        convs = generate_polyglot_identity_conversations(None, count=count, seed=id_seed)
        return CustomJSON(conversations=convs, start=start, stop=stop, step=step), repeat

    if task_type == "mmlu":
        subset = str(spec.get("subset", "auxiliary_train"))
        split = str(spec.get("split", "train"))
        ds = _lookup_dataset_override(dataset_overrides, "mmlu", subset, split)
        return (
            MMLU(
                subset=subset,
                split=split,
                cache_dir=cache_dir,
                dataset=ds,
                start=start,
                stop=stop,
                step=step,
            ),
            repeat,
        )

    if task_type == "gsm8k":
        subset = str(spec.get("subset", "main"))
        split = str(spec.get("split", "train"))
        ds = _lookup_dataset_override(dataset_overrides, "gsm8k", subset, split)
        return (
            GSM8K(
                subset=subset,
                split=split,
                cache_dir=cache_dir,
                dataset=ds,
                start=start,
                stop=stop,
                step=step,
            ),
            repeat,
        )

    if task_type == "arc":
        subset = str(spec.get("subset", "ARC-Easy"))
        split = str(spec.get("split", "train"))
        ds = _lookup_dataset_override(dataset_overrides, "arc", subset, split)
        return (
            ARC(
                subset=subset,
                split=split,
                cache_dir=cache_dir,
                dataset=ds,
                start=start,
                stop=stop,
                step=step,
            ),
            repeat,
        )

    if task_type == "simple_spelling":
        size = int(spec.get("size", 200_000))
        split = str(spec.get("split", "train"))
        words = spec.get("words", words_override)
        return (
            SimpleSpelling(
                size=size,
                split=split,
                cache_dir=cache_dir,
                words=words,
                start=start,
                stop=stop,
                step=step,
            ),
            repeat,
        )

    if task_type == "spelling_bee":
        size = int(spec.get("size", 80_000))
        split = str(spec.get("split", "train"))
        words = spec.get("words", words_override)
        return (
            SpellingBee(
                size=size,
                split=split,
                cache_dir=cache_dir,
                words=words,
                start=start,
                stop=stop,
                step=step,
            ),
            repeat,
        )

    if task_type == "custom_json":
        filepath_raw = spec.get("filepath")
        conversations_raw = spec.get("conversations")
        return (
            CustomJSON(
                filepath=filepath_raw,
                conversations=conversations_raw,
                start=start,
                stop=stop,
                step=step,
            ),
            repeat,
        )

    if task_type == "humaneval":
        subset = str(spec.get("subset", "openai_humaneval"))
        split = str(spec.get("split", "test"))
        timeout = float(spec.get("timeout", 5.0))
        ds = _lookup_dataset_override(dataset_overrides, "humaneval", subset, split)
        return (
            HumanEval(
                subset=subset,
                split=split,
                timeout=timeout,
                cache_dir=cache_dir,
                dataset=ds,
                start=start,
                stop=stop,
                step=step,
            ),
            repeat,
        )

    raise ValueError(
        f"Unsupported SFT task type {task_type!r} in {spec!r}. Expected one of: "
        "smoltalk, identity, mmlu, gsm8k, arc, simple_spelling, spelling_bee, custom_json, humaneval."
    )


def build_sft_mixture_from_specs(
    specs: Sequence[Mapping[str, Any]],
    *,
    cache_dir: str | Path | None = None,
    seed: int = 42,
    dataset_overrides: Mapping[str, HubDataset] | None = None,
    words_override: Sequence[str] | None = None,
) -> TaskMixture:
    """Build a deterministically shuffled `TaskMixture` from a list of declarative YAML task specs."""
    if not specs:
        raise ValueError("build_sft_mixture_from_specs requires a non-empty list of task specs.")
    tasks: list[Task] = []
    for spec in specs:
        repeat = int(spec.get("repeat", 1))
        if repeat <= 0:
            continue
        task_obj, rep = build_sft_task_from_spec(
            spec,
            cache_dir=cache_dir,
            seed=seed,
            dataset_overrides=dataset_overrides,
            words_override=words_override,
        )
        tasks.extend(task_obj for _ in range(rep))
    if not tasks:
        raise ValueError("All SFT task specs had repeat=0; mixture would be empty.")
    return TaskMixture(tasks, seed=seed)


def build_default_sft_mixture(
    *,
    cache_dir: str | Path | None = None,
    identity_filepath: str | Path | None = None,
    identity_count: int = 1000,
    identity_epochs: int = 2,
    mmlu_epochs: int = 3,
    gsm8k_epochs: int = 4,
    simple_spelling_size: int = 200_000,
    spelling_bee_size: int = 80_000,
    mmlu_val_stop: int = 5200,
    gsm8k_val_stop: int = 420,
    seed: int = 42,
    dataset_overrides: Mapping[str, HubDataset] | None = None,
    words_override: Sequence[str] | None = None,
) -> tuple[TaskMixture, TaskMixture]:
    """Build the canonical `nanochat`-comparable training and validation `TaskMixture` pair."""
    train_specs: list[dict[str, Any]] = [
        {"type": "smoltalk", "split": "train", "repeat": 1},
    ]
    if identity_epochs > 0 and identity_count > 0:
        id_spec: dict[str, Any] = {
            "type": "identity",
            "count": identity_count,
            "repeat": identity_epochs,
            "seed": seed,
        }
        if identity_filepath is not None:
            id_spec["filepath"] = str(identity_filepath)
        train_specs.append(id_spec)
    if mmlu_epochs > 0:
        train_specs.append(
            {
                "type": "mmlu",
                "subset": "auxiliary_train",
                "split": "train",
                "repeat": mmlu_epochs,
            }
        )
    if gsm8k_epochs > 0:
        train_specs.append(
            {
                "type": "gsm8k",
                "subset": "main",
                "split": "train",
                "repeat": gsm8k_epochs,
            }
        )
    if simple_spelling_size > 0:
        train_specs.append(
            {
                "type": "simple_spelling",
                "size": simple_spelling_size,
                "split": "train",
                "repeat": 1,
            }
        )
    if spelling_bee_size > 0:
        train_specs.append(
            {
                "type": "spelling_bee",
                "size": spelling_bee_size,
                "split": "train",
                "repeat": 1,
            }
        )

    val_specs: list[dict[str, Any]] = [
        {"type": "smoltalk", "split": "test", "repeat": 1},
        {"type": "mmlu", "subset": "all", "split": "test", "stop": mmlu_val_stop, "repeat": 1},
        {"type": "gsm8k", "subset": "main", "split": "test", "stop": gsm8k_val_stop, "repeat": 1},
    ]
    return (
        build_sft_mixture_from_specs(
            train_specs,
            cache_dir=cache_dir,
            seed=seed,
            dataset_overrides=dataset_overrides,
            words_override=words_override,
        ),
        build_sft_mixture_from_specs(
            val_specs,
            cache_dir=cache_dir,
            seed=seed,
            dataset_overrides=dataset_overrides,
            words_override=words_override,
        ),
    )


def _conversation_fingerprint(conv: Mapping[str, Any]) -> str:
    """Canonical JSON fingerprint of `conv['messages']` for zero-leakage monitor exclusion."""
    return json.dumps(conv.get("messages", []), sort_keys=True, ensure_ascii=False)


class _IndexedTaskView(Task):
    """Lightweight index-subset `Task` view with optional content-level monitor exclusion guard."""

    def __init__(
        self,
        base_task: Task,
        indices: Sequence[int],
        *,
        forbidden_fingerprints: frozenset[str] = frozenset(),
    ) -> None:
        super().__init__(start=0, stop=None, step=1)
        self._base: Task = base_task
        self._indices: list[int] = [int(i) for i in indices]
        self._forbidden_fingerprints: frozenset[str] = forbidden_fingerprints

    @property
    def eval_type(self) -> str:
        return self._base.eval_type

    def num_examples(self) -> int:
        return len(self._indices)

    def get_example(self, index: int) -> dict[str, Any]:
        n = len(self._indices)
        if not (0 <= index < n):
            raise IndexError(f"Task view index {index} out of range for length {n}.")
        conv = self._base[self._indices[index]]
        if not self._forbidden_fingerprints:
            return conv
        if _conversation_fingerprint(conv) not in self._forbidden_fingerprints:
            return conv
        for offset in range(1, n):
            cand = self._base[self._indices[(index + offset) % n]]
            if _conversation_fingerprint(cand) not in self._forbidden_fingerprints:
                return cand
        raise RuntimeError(
            "All remaining training conversations collided with Carnot monitor fingerprints."
        )


def carve_out_sft_carnot_monitor(
    dataset: Task,
    num_monitor_convs: int,
    *,
    seed: int = 42,
) -> tuple[Task | None, Task, frozenset[str]]:
    """Deterministically split `dataset` into disjoint `(monitor_task, train_task, monitor_fingerprints)`.

    Guarantees zero Stroke-1 gradient leakage even when `TaskMixture` oversamples subtasks via
    `repeat > 1` (e.g. `Identity x 2`, `MMLU x 3`, `GSM8K x 4`) or contains duplicate messages.
    """
    total_n = len(dataset)
    if num_monitor_convs <= 0 or total_n < 2:
        return None, dataset, frozenset()

    target_k = min(int(num_monitor_convs), max(1, total_n // 2))
    is_raw_mixture = (
        isinstance(dataset, TaskMixture)
        and dataset.start == 0
        and dataset.stop is None
        and dataset.step == 1
    )

    scan_order = list(range(total_n))
    random.Random(int(seed) + 7919).shuffle(scan_order)

    mon_indices: list[int] = []
    mon_fingerprints: set[str] = set()
    mon_subtask_keys: set[tuple[int, int]] = set()

    for idx in scan_order:
        if len(mon_indices) >= target_k:
            break
        if is_raw_mixture:
            assert isinstance(dataset, TaskMixture)
            t_idx, loc_idx = dataset.index_map[idx]
            sub_key = (id(dataset.tasks[t_idx]), int(loc_idx))
            if sub_key in mon_subtask_keys:
                continue
        else:
            sub_key = None

        conv = dataset[idx]
        fp = _conversation_fingerprint(conv)
        if fp in mon_fingerprints:
            continue

        mon_indices.append(idx)
        mon_fingerprints.add(fp)
        if sub_key is not None:
            mon_subtask_keys.add(sub_key)

    if not mon_indices:
        return None, dataset, frozenset()

    mon_index_set = set(mon_indices)
    eager_fp_filter = total_n <= 10_000
    train_indices: list[int] = []
    for idx in range(total_n):
        if idx in mon_index_set:
            continue
        if is_raw_mixture:
            assert isinstance(dataset, TaskMixture)
            t_idx, loc_idx = dataset.index_map[idx]
            if (id(dataset.tasks[t_idx]), int(loc_idx)) in mon_subtask_keys:
                continue
        if eager_fp_filter and _conversation_fingerprint(dataset[idx]) in mon_fingerprints:
            continue
        train_indices.append(idx)

    if not train_indices:
        return None, dataset, frozenset()

    frozen_fps = frozenset(mon_fingerprints)
    monitor_task = _IndexedTaskView(dataset, mon_indices)
    train_task = _IndexedTaskView(
        dataset,
        train_indices,
        forbidden_fingerprints=frozen_fps,
    )
    return monitor_task, train_task, frozen_fps


class BOSBestFitPadSFTStream(BaseBestFitTokenStream):
    """BOS-aligned Best-Fit-Pad SFT conversation packer (`-1` target padding, zero mid-turn cropping).

    Packs complete rendered `(ids, assistant_mask)` conversations into rows of capacity
    `seq_len + 1`. Whenever no buffered conversation fits the remaining tail of a row, pads the
    remainder with `bos_token_id` and masks all unsupervised & padded target positions to `-1`
    so every buffered conversation is preserved intact for subsequent rows.
    """

    def __init__(
        self,
        dataset: Task,
        tokenizer: LLMTokenizer,
        *,
        batch_size: int,
        seq_len: int,
        device: str | torch.device = "cpu",
        buffer_size: int = 100,
        resume_state: Mapping[str, Any] | None = None,
    ) -> None:
        self.dataset: Task = dataset
        self.dataset_size: int = len(dataset)
        if self.dataset_size <= 0:
            raise ValueError("BOSBestFitPadSFTStream requires a non-empty Task dataset.")
        super().__init__(
            batch_size=batch_size,
            seq_len=seq_len,
            device=device,
            buffer_size=buffer_size,
        )

        self.tokenizer: LLMTokenizer = tokenizer
        self._bos_id: int = tokenizer.bos_token_id

        self._cursor: int = 0
        self._consumed: int = 0
        self._conv_buffer: list[tuple[list[int], list[int]]] = []
        self._conv_lengths: list[int] = []
        if resume_state:
            self.load_state_dict(resume_state)

    @property
    def consumed(self) -> int:
        return self._consumed

    @property
    def approx_progress(self) -> float:
        return self._consumed / self.dataset_size

    def state_dict(self, *, include_buffer: bool = True) -> dict[str, Any]:
        st: dict[str, Any] = {
            "cursor": int(self._cursor),
            "consumed": int(self._consumed),
            "epoch": int(self._epoch),
        }
        if include_buffer:
            if self._conv_buffer:
                lens_arr = np.asarray(self._conv_lengths, dtype=np.int32)
                ids_flat = np.concatenate(
                    [np.asarray(ids, dtype=np.int32) for ids, _ in self._conv_buffer]
                )
                masks_flat = np.concatenate(
                    [np.asarray(m, dtype=np.uint8) for _, m in self._conv_buffer]
                )
                st["conv_buffer_lens"] = lens_arr.tobytes()
                st["conv_buffer_ids"] = ids_flat.tobytes()
                st["conv_buffer_masks"] = masks_flat.tobytes()
            else:
                st["conv_buffer_lens"] = b""
                st["conv_buffer_ids"] = b""
                st["conv_buffer_masks"] = b""
        return st

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._cursor = max(0, int(state.get("cursor", 0))) % self.dataset_size
        self._consumed = max(0, int(state.get("consumed", 0)))
        self._epoch = max(1, int(state.get("epoch", 1)))
        self._conv_buffer = []
        self._conv_lengths = []
        lens_b = state.get("conv_buffer_lens")
        ids_b = state.get("conv_buffer_ids")
        masks_b = state.get("conv_buffer_masks")
        if (
            isinstance(lens_b, (bytes, bytearray))
            and isinstance(ids_b, (bytes, bytearray))
            and isinstance(masks_b, (bytes, bytearray))
            and len(lens_b) > 0
        ):
            lens = np.frombuffer(lens_b, dtype=np.int32)
            ids_all = np.frombuffer(ids_b, dtype=np.int32)
            masks_all = np.frombuffer(masks_b, dtype=np.uint8)
            pos = 0
            for ln in lens.tolist():
                nxt = pos + int(ln)
                c_ids = ids_all[pos:nxt].tolist()
                c_mask = masks_all[pos:nxt].tolist()
                self._conv_buffer.append((c_ids, c_mask))
                self._conv_lengths.append(int(ln))
                pos = nxt

    def _refill_buffer(self) -> None:
        while len(self._conv_buffer) < self.buffer_size:
            conv = self.dataset[self._cursor]
            ids, mask = self.tokenizer.render_conversation(
                conv,
                max_tokens=self._row_capacity,
            )
            self._conv_buffer.append((ids, mask))
            self._conv_lengths.append(len(ids))
            self._cursor += 1
            if self._cursor >= self.dataset_size:
                self._cursor = 0
                self._epoch += 1

    def __iter__(self) -> BOSBestFitPadSFTStream:
        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        rows = torch.full(
            (self.batch_size, self._row_capacity),
            self._bos_id,
            dtype=torch.long,
        )
        masks = torch.zeros(
            (self.batch_size, self._row_capacity),
            dtype=torch.bool,
        )

        for row_i in range(self.batch_size):
            pos = 0
            while pos < self._row_capacity:
                if len(self._conv_buffer) < self.buffer_size:
                    self._refill_buffer()

                remaining = self._row_capacity - pos
                best_idx = self.find_best_fit_index(self._conv_lengths, remaining)
                if best_idx >= 0:
                    conv_ids, conv_mask = self._conv_buffer.pop(best_idx)
                    c_len = self._conv_lengths.pop(best_idx)
                    rows[row_i, pos : pos + c_len] = torch.tensor(conv_ids, dtype=torch.long)
                    masks[row_i, pos : pos + c_len] = torch.tensor(conv_mask, dtype=torch.bool)
                    pos += c_len
                    self._consumed += 1
                else:
                    # Leave remaining positions padded with bos_token_id and mask=False (`-1` target)
                    break

        targets_cpu = rows[:, 1:].clone()
        targets_cpu[~masks[:, 1:]] = -1

        state = self.state_dict(include_buffer=False)
        inputs_out, targets_out = self.yield_staged_batch(rows[:, :-1], targets_cpu)
        return inputs_out, targets_out, state
