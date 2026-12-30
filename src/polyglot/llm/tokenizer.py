"""32k `tiktoken` BPE tokenizer wrapper, lossless token-byte lookup, and SFT chat renderer.

Wraps `tiktoken.Encoding` (both trained `rustbpe` `tokenizer.pkl` artifacts with 32,768 tokens
and standalone `tiktoken.get_encoding(...)` encodings such as `"gpt2"`) with:
  - Parallel ordinary BPE batch encoding (`encode_ordinary` / `encode_ordinary_batch`)
  - Exact raw token-byte accounting (`compute_token_bytes`) via `decode_single_token_bytes`,
    avoiding the UTF-8 replacement-character (`U+FFFD`, 3-byte) corruption bug on partial
    multi-byte BPE tokens (upstream `karpathy/nanochat` commit `2ce972a`)
  - Multi-turn chat + Python tool-use SFT conversation rendering with assistant loss masking
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import pickle
from typing import Any

import tiktoken
import torch

SPECIAL_TOKENS: list[str] = [
    "<|bos|>",
    "<|user_start|>",
    "<|user_end|>",
    "<|assistant_start|>",
    "<|assistant_end|>",
    "<|python_start|>",
    "<|python_end|>",
    "<|output_start|>",
    "<|output_end|>",
]


class LLMTokenizer:
    """Typed `tiktoken.Encoding` wrapper for Polyglot's Decoder-Only Causal LLM lane."""

    def __init__(
        self,
        enc: tiktoken.Encoding,
        *,
        bos_token_id: int | None = None,
    ) -> None:
        self.enc: tiktoken.Encoding = enc
        self._special_id_map: dict[str, int] = {
            tok: int(enc.encode_single_token(tok)) for tok in enc.special_tokens_set
        }
        self._special_ids: set[int] = set(self._special_id_map.values())

        if bos_token_id is not None:
            resolved_bos = int(bos_token_id)
        elif "<|bos|>" in self._special_id_map:
            resolved_bos = self._special_id_map["<|bos|>"]
        elif "<|endoftext|>" in self._special_id_map:
            resolved_bos = self._special_id_map["<|endoftext|>"]
        else:
            raise ValueError(
                "Could not resolve BOS token ID from tiktoken.Encoding: neither '<|bos|>' "
                f"nor '<|endoftext|>' found in special tokens {sorted(self._special_id_map)}."
            )
        self._bos_token_id: int = resolved_bos

    @classmethod
    def from_directory(cls, tokenizer_dir: str | Path) -> LLMTokenizer:
        """Load `tokenizer.pkl` (`tiktoken.Encoding`) from `tokenizer_dir` (or direct `.pkl` path)."""
        target = Path(tokenizer_dir)
        pkl_path = target if target.is_file() else (target / "tokenizer.pkl")
        if not pkl_path.is_file():
            raise FileNotFoundError(f"Tokenizer pickle file not found at {pkl_path}")
        with pkl_path.open("rb") as f:
            enc = pickle.load(f)
        if not isinstance(enc, tiktoken.Encoding):
            raise TypeError(
                f"Expected tiktoken.Encoding in {pkl_path}, got {type(enc).__name__}."
            )
        return cls(enc)

    @classmethod
    def from_tiktoken(
        cls,
        encoding_name: str = "gpt2",
        *,
        add_chat_special_tokens: bool = False,
    ) -> LLMTokenizer:
        """Construct an `LLMTokenizer` from a built-in `tiktoken` encoding (default `'gpt2'`)."""
        base_enc = tiktoken.get_encoding(encoding_name)
        if not add_chat_special_tokens:
            return cls(base_enc)

        special_map = dict(base_enc._special_tokens)
        next_id = int(base_enc.n_vocab)
        for tok in SPECIAL_TOKENS:
            if tok not in special_map:
                special_map[tok] = next_id
                next_id += 1
        augmented = tiktoken.Encoding(
            name=f"{base_enc.name}_chat",
            pat_str=base_enc._pat_str,
            mergeable_ranks=base_enc._mergeable_ranks,
            special_tokens=special_map,
        )
        return cls(augmented)

    def save(self, tokenizer_dir: str | Path) -> Path:
        """Persist `self.enc` as `tokenizer.pkl` inside `tokenizer_dir`."""
        out_dir = Path(tokenizer_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pkl_path = out_dir / "tokenizer.pkl"
        with pkl_path.open("wb") as f:
            pickle.dump(self.enc, f)
        return pkl_path

    @property
    def vocab_size(self) -> int:
        return int(self.enc.n_vocab)

    @property
    def bos_token_id(self) -> int:
        return self._bos_token_id

    @property
    def special_tokens_set(self) -> set[str]:
        return set(self._special_id_map.keys())

    def encode_special(self, token: str) -> int:
        """Encode an exact special token string (e.g. `'<|bos|>'`) to its integer ID."""
        if token not in self._special_id_map:
            raise KeyError(
                f"Special token {token!r} is not registered in this tokenizer "
                f"(available: {sorted(self._special_id_map)})."
            )
        return self._special_id_map[token]

    def encode(
        self,
        text: str | list[str],
        *,
        prepend_bos: bool = False,
        append_id: int | None = None,
        num_threads: int = 4,
    ) -> Any:
        """Encode a string (`list[int]`) or batch of strings (`list[list[int]]`) as ordinary text."""
        bos = self._bos_token_id
        app = int(append_id) if append_id is not None else None

        if isinstance(text, str):
            ids = self.enc.encode_ordinary(text)
            if prepend_bos:
                ids = [bos, *ids]
            if app is not None:
                ids.append(app)
            return ids

        if isinstance(text, (list, tuple)):
            texts = list(text)
            if not texts:
                return []
            batch_ids = self.enc.encode_ordinary_batch(
                texts,
                num_threads=max(1, int(num_threads)),
            )
            if prepend_bos and app is not None:
                return [[bos, *row, app] for row in batch_ids]
            if prepend_bos:
                return [[bos, *row] for row in batch_ids]
            if app is not None:
                return [[*row, app] for row in batch_ids]
            return batch_ids

        raise TypeError(f"Expected str or list[str], got {type(text).__name__}.")

    def __call__(
        self,
        text: str | list[str],
        *,
        prepend_bos: bool = False,
        append_id: int | None = None,
        num_threads: int = 4,
    ) -> Any:
        return self.encode(
            text,
            prepend_bos=prepend_bos,
            append_id=append_id,
            num_threads=num_threads,
        )

    def decode(self, ids: list[int] | Sequence[int]) -> str:
        """Decode a sequence of token IDs back into a Python UTF-8 string (lossy on partial bytes)."""
        if isinstance(ids, list):
            clean_ids = [int(x) for x in ids] if ids and not isinstance(ids[0], int) else ids
        else:
            clean_ids = [int(x) for x in ids]
        return self.enc.decode(clean_ids)

    def decode_single_token_bytes(self, token_id: int) -> bytes:
        """Return the exact raw byte slice represented by `token_id` without UTF-8 decoding."""
        return self.enc.decode_single_token_bytes(int(token_id))

    def compute_token_bytes(self, device: str | torch.device = "cpu") -> torch.Tensor:
        """Build `(vocab_size,)` `int32` tensor of exact raw byte counts per token ID.

        Special tokens (`self.enc.special_tokens_set`) are assigned `0` bytes so `<|bos|>` and
        chat/tool delimiters are excluded from bits-per-byte (`bpb`). Every normal BPE token uses
        `len(self.enc.decode_single_token_bytes(token_id))` directly rather than decoding to `str`
        and re-encoding UTF-8 (which inflates standalone continuation/high-byte tokens into 3-byte
        `U+FFFD` replacement characters; upstream `karpathy/nanochat` commit `2ce972a`).
        """
        special_ids = self._special_ids
        enc = self.enc
        byte_lengths = [
            0 if token_id in special_ids else len(enc.decode_single_token_bytes(token_id))
            for token_id in range(self.vocab_size)
        ]
        return torch.tensor(byte_lengths, dtype=torch.int32, device=device)

    def _delimiter_token_ids(self, special_token: str) -> list[int]:
        """Resolve a chat/tool delimiter to `[special_id]` (or ordinary token fallback on raw GPT-2)."""
        if special_token in self._special_id_map:
            return [self._special_id_map[special_token]]
        return self.enc.encode_ordinary(special_token)

    def render_conversation(
        self,
        conversation: dict[str, Any],
        max_tokens: int = 2048,
    ) -> tuple[list[int], list[int]]:
        """Render an SFT conversation `{'messages': [...]}` into `(token_ids, assistant_mask)`.

        Mask semantics:
          - `1`: supervised assistant text tokens, `<|python_start|>` + python expression +
                 `<|python_end|>`, and `<|assistant_end|>`.
          - `0`: `<|bos|>`, system prompt (merged into first user turn), `<|user_start|>` +
                 user prompt + `<|user_end|>`, `<|assistant_start|>`, and
                 `<|output_start|>` + python REPL output + `<|output_end|>`.
        """
        raw_messages = conversation.get("messages")
        if not isinstance(raw_messages, list) or len(raw_messages) == 0:
            raise ValueError("Conversation must contain a non-empty 'messages' list.")

        if raw_messages[0].get("role") == "system":
            if len(raw_messages) < 2 or raw_messages[1].get("role") != "user":
                raise ValueError("Leading 'system' message must be followed by a 'user' message.")
            merged_first_user = {
                **raw_messages[1],
                "role": "user",
                "content": f"{raw_messages[0]['content']}\n\n{raw_messages[1]['content']}",
            }
            messages = [merged_first_user, *raw_messages[2:]]
        else:
            messages = list(raw_messages)

        if len(messages) < 1:
            raise ValueError("Conversation has no user/assistant messages after system merge.")

        ids: list[int] = []
        mask: list[int] = []

        def add_tokens(toks: int | Sequence[int], mask_val: int) -> None:
            if isinstance(toks, int):
                ids.append(toks)
                mask.append(mask_val)
            else:
                ids.extend(toks)
                mask.extend([mask_val] * len(toks))

        user_start = self._delimiter_token_ids("<|user_start|>")
        user_end = self._delimiter_token_ids("<|user_end|>")
        assistant_start = self._delimiter_token_ids("<|assistant_start|>")
        assistant_end = self._delimiter_token_ids("<|assistant_end|>")
        python_start = self._delimiter_token_ids("<|python_start|>")
        python_end = self._delimiter_token_ids("<|python_end|>")
        output_start = self._delimiter_token_ids("<|output_start|>")
        output_end = self._delimiter_token_ids("<|output_end|>")

        add_tokens(self._bos_token_id, 0)

        for idx, message in enumerate(messages):
            expected_role = "user" if idx % 2 == 0 else "assistant"
            actual_role = message.get("role")
            if actual_role != expected_role:
                raise ValueError(
                    f"Message {idx} has role {actual_role!r}, expected {expected_role!r}."
                )
            content = message.get("content")

            if actual_role == "user":
                if not isinstance(content, str):
                    raise ValueError(
                        f"User message {idx} content must be str, got {type(content).__name__}."
                    )
                add_tokens(user_start, 0)
                add_tokens(self.enc.encode_ordinary(content), 0)
                add_tokens(user_end, 0)
            else:
                add_tokens(assistant_start, 0)
                if isinstance(content, str):
                    add_tokens(self.enc.encode_ordinary(content), 1)
                elif isinstance(content, list):
                    for part in content:
                        if not isinstance(part, dict):
                            raise ValueError(f"Assistant content part must be dict, got {part!r}.")
                        part_type = part.get("type")
                        part_text = str(part.get("text", ""))
                        value_ids = self.enc.encode_ordinary(part_text)
                        if part_type == "text":
                            add_tokens(value_ids, 1)
                        elif part_type == "python":
                            add_tokens(python_start, 1)
                            add_tokens(value_ids, 1)
                            add_tokens(python_end, 1)
                        elif part_type == "python_output":
                            add_tokens(output_start, 0)
                            add_tokens(value_ids, 0)
                            add_tokens(output_end, 0)
                        else:
                            raise ValueError(f"Unknown assistant part type: {part_type!r}")
                else:
                    raise ValueError(
                        f"Assistant message {idx} content must be str or list, "
                        f"got {type(content).__name__}."
                    )
                add_tokens(assistant_end, 1)

        if max_tokens > 0 and len(ids) > max_tokens:
            ids = ids[:max_tokens]
            mask = mask[:max_tokens]
        return ids, mask

    def render_for_completion(
        self,
        conversation: dict[str, Any],
        *,
        max_tokens: int = 0,
    ) -> list[int]:
        """Render a conversation prompt ending with `<|assistant_start|>` ready for generation.

        Supports:
          - Evaluation tasks ending with a ground-truth `"assistant"` turn (`[user, assistant]`
            or `[system, user1, asst1, user2, asst2]`): strips the trailing `"assistant"` turn.
          - Live single- or multi-turn chat ending with a `"user"` turn (`[user]`,
            `[system, user]`, `[user1, asst1, user2]`): preserves all turns intact.
          - Optional leading `"system"` message merged into the first `"user"` turn identically
            to `render_conversation`.
        """
        if not isinstance(conversation, dict):
            raise TypeError(
                f"Conversation must be a dict with 'messages', got {type(conversation).__name__}."
            )
        raw_messages = conversation.get("messages")
        if not isinstance(raw_messages, list) or len(raw_messages) == 0:
            raise ValueError("Conversation must contain a non-empty 'messages' list.")

        trimmed: list[dict[str, Any]] = []
        for idx, msg in enumerate(raw_messages):
            if not isinstance(msg, dict):
                raise ValueError(f"Message {idx} must be a dict, got {type(msg).__name__}.")
            trimmed.append(dict(msg))

        if trimmed[-1].get("role") == "assistant":
            trimmed = trimmed[:-1]

        if not trimmed or trimmed[-1].get("role") != "user":
            raise ValueError(
                "Conversation rendered for completion must end on a 'user' turn "
                "(after optional trailing 'assistant' turn removal)."
            )

        ids, _ = self.render_conversation({"messages": trimmed}, max_tokens=0)
        ids.extend(self._delimiter_token_ids("<|assistant_start|>"))

        if max_tokens > 0 and len(ids) > max_tokens:
            if max_tokens >= 2 and ids and ids[0] == self._bos_token_id:
                ids = [self._bos_token_id, *ids[-(max_tokens - 1) :]]
            else:
                ids = ids[-max_tokens:]
        return ids

    def metadata(self) -> dict[str, Any]:
        """Return lightweight tokenizer summary dictionary for checkpoint headers and logs."""
        return {
            "vocab_size": self.vocab_size,
            "bos_token_id": self.bos_token_id,
            "name": getattr(self.enc, "name", "tiktoken"),
        }
