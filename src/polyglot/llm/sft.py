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

from collections.abc import Iterator, Sequence
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from polyglot.llm.tokenizer import LLMTokenizer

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
    "BOSBestFitPadSFTStream",
]

_DEFAULT_SFT_CACHE_DIR = "/run/media/th/Library/scratch/polyglot/llm_data/sft_tasks"
_GSM_ANSWER_RE = re.compile(r"#### (\-?[0-9\.\,]+)")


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


def _list_parquet_in_dir(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file()
        and p.name.endswith(".parquet")
        and not p.name.endswith(".tmp")
        and ".tmp" not in p.suffixes
    )


def _download_with_retries(url: str, dest_path: Path, *, max_attempts: int = 5) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        return dest_path

    tmp_path = dest_path.with_name(f"{dest_path.name}.{os.getpid()}.tmp")
    headers = {"User-Agent": "polyglot-llm/0.1"}
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60.0) as resp, tmp_path.open("wb") as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, dest_path)
            return dest_path
        except (urllib.error.URLError, OSError) as exc:
            last_err = exc
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if attempt < max_attempts:
                time.sleep(min(16.0, float(2 ** (attempt - 1))))

    raise RuntimeError(f"Failed to download {url} -> {dest_path}: {last_err}")


def load_hub_dataset(
    repo_id: str,
    subset: str = "default",
    split: str = "train",
    *,
    cache_dir: str | Path = _DEFAULT_SFT_CACHE_DIR,
) -> HubDataset:
    """Load a HuggingFace dataset split via pure `pyarrow.parquet` (zero `datasets` dependency).

    Checks local directory `repo_id` (if `repo_id` is an existing local path) and
    `<cache_dir>/<repo_slug>/<subset>/<split>/*.parquet` first; otherwise queries
    `https://huggingface.co/api/datasets/{repo_id}/parquet/{subset}/{split}` and caches all
    split parquet files atomically.
    """
    local_repo = Path(repo_id)
    if local_repo.is_dir():
        for candidate_dir in (
            local_repo / subset / split,
            local_repo / split,
            local_repo,
        ):
            files = _list_parquet_in_dir(candidate_dir)
            if files:
                return HubDataset.from_parquet_files(files)

    repo_slug = repo_id.strip("/").replace("/", "--")
    split_cache_dir = Path(cache_dir) / repo_slug / subset / split
    cached_files = _list_parquet_in_dir(split_cache_dir)
    if cached_files:
        return HubDataset.from_parquet_files(cached_files)

    api_url = (
        f"https://huggingface.co/api/datasets/{repo_id.strip('/')}/parquet/"
        f"{urllib.parse.quote(subset, safe='')}/{urllib.parse.quote(split, safe='')}"
    )
    headers = {"User-Agent": "polyglot-llm/0.1"}
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    req = urllib.request.Request(api_url, headers=headers)
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        parquet_urls = json.loads(resp.read().decode("utf-8"))

    if not isinstance(parquet_urls, list) or not parquet_urls:
        raise ValueError(
            f"HuggingFace Parquet API returned no files for {repo_id} ({subset}/{split}): "
            f"{parquet_urls!r}"
        )

    downloaded: list[Path] = []
    for idx, pq_url in enumerate(parquet_urls):
        url_str = str(pq_url)
        raw_name = Path(urllib.parse.urlparse(url_str).path).name
        if not raw_name.endswith(".parquet"):
            raw_name = f"part_{idx:05d}.parquet"
        dest = split_cache_dir / f"{idx:05d}_{raw_name}"
        downloaded.append(_download_with_retries(url_str, dest))

    return HubDataset.from_parquet_files(downloaded)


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
        cache_dir: str | Path = _DEFAULT_SFT_CACHE_DIR,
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
        cache_dir: str | Path = _DEFAULT_SFT_CACHE_DIR,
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
        cache_dir: str | Path = _DEFAULT_SFT_CACHE_DIR,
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
        cache_dir: str | Path = _DEFAULT_SFT_CACHE_DIR,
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


class BOSBestFitPadSFTStream(Iterator[tuple[torch.Tensor, torch.Tensor, dict[str, int]]]):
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
        resume_state: dict[str, int] | None = None,
    ) -> None:
        self.dataset: Task = dataset
        self.dataset_size: int = len(dataset)
        if self.dataset_size <= 0:
            raise ValueError("BOSBestFitPadSFTStream requires a non-empty Task dataset.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if buffer_size < 1:
            raise ValueError(f"buffer_size must be >= 1, got {buffer_size}")

        self.tokenizer: LLMTokenizer = tokenizer
        self.batch_size: int = int(batch_size)
        self.seq_len: int = int(seq_len)
        self.device: torch.device = torch.device(device)
        self.buffer_size: int = int(buffer_size)
        self._row_capacity: int = self.seq_len + 1
        self._bos_id: int = tokenizer.bos_token_id

        self._cursor: int = (
            int(resume_state.get("cursor", 0)) % self.dataset_size if resume_state else 0
        )
        self._consumed: int = int(resume_state.get("consumed", 0)) if resume_state else 0
        self._epoch: int = max(1, int(resume_state.get("epoch", 1))) if resume_state else 1
        self._conv_buffer: list[tuple[list[int], list[int]]] = []
        self._use_pinned_cuda: bool = (
            self.device.type == "cuda" and torch.cuda.is_available()
        )

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def consumed(self) -> int:
        return self._consumed

    @property
    def approx_progress(self) -> float:
        return self._consumed / self.dataset_size

    def state_dict(self) -> dict[str, int]:
        return {
            "cursor": int(self._cursor),
            "consumed": int(self._consumed),
            "epoch": int(self._epoch),
        }

    def _refill_buffer(self) -> None:
        while len(self._conv_buffer) < self.buffer_size:
            conv = self.dataset[self._cursor]
            ids, mask = self.tokenizer.render_conversation(
                conv,
                max_tokens=self._row_capacity,
            )
            self._conv_buffer.append((ids, mask))
            self._cursor += 1
            if self._cursor >= self.dataset_size:
                self._cursor = 0
                self._epoch += 1

    def __iter__(self) -> BOSBestFitPadSFTStream:
        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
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
                best_idx = -1
                best_len = 0
                for idx, (conv_ids, _) in enumerate(self._conv_buffer):
                    c_len = len(conv_ids)
                    if best_len < c_len <= remaining:
                        best_idx = idx
                        best_len = c_len
                        if best_len == remaining:
                            break

                if best_idx >= 0:
                    conv_ids, conv_mask = self._conv_buffer.pop(best_idx)
                    c_len = len(conv_ids)
                    rows[row_i, pos : pos + c_len] = torch.tensor(conv_ids, dtype=torch.long)
                    masks[row_i, pos : pos + c_len] = torch.tensor(conv_mask, dtype=torch.bool)
                    pos += c_len
                    self._consumed += 1
                else:
                    # Leave remaining positions padded with bos_token_id and mask=False (`-1` target)
                    break

        inputs_cpu = rows[:, :-1].contiguous()
        targets_cpu = rows[:, 1:].clone()
        targets_cpu[~masks[:, 1:]] = -1

        state = self.state_dict()
        if self._use_pinned_cuda:
            stacked = torch.stack((inputs_cpu, targets_cpu), dim=0).pin_memory()
            gpu_pair = stacked.to(device=self.device, non_blocking=True)
            return gpu_pair[0], gpu_pair[1], state

        if self.device.type != "cpu":
            return (
                inputs_cpu.to(device=self.device),
                targets_cpu.to(device=self.device),
                state,
            )
        return inputs_cpu, targets_cpu, state
