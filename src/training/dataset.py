"""Format OpenHands-style chat JSONL for causal SFT.

Expected row shape (from SWE-Gym/OpenHands-SFT-Trajectories):
    {"messages": [{"role": "...", "content": "..."}, ...]}

Optional top-level ``role`` (navigator/coder/other) is used only as a filter once
Member C writes role-labeled manifests. Official SFT rows do not have it.

Labels for non-assistant tokens are -100 when ``train_on_input`` is false, matching
the official torchtune ``train_on_input: False`` setting Misha already checked.
This module does not download data or tokenizers.

Optional, for role-split rows (src/data/role_split.py); both default to the
original behavior:
- A message may carry ``"train": false``. Its tokens stay in context but are never
  supervised. Coder rows use this to mask the navigator's earlier turns.
- ``truncation="head_preserving"`` keeps the system prompt and issue when a row is
  too long, first shortening the oldest tool outputs, then cutting from the middle.
  The default ``"tail"`` keeps the original keep-the-end behavior used for R2.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Protocol, Sequence


IGNORE_INDEX = -100
ALLOWED_MESSAGE_ROLES = {"system", "user", "assistant"}
REQUIRED_MESSAGE_KEYS = {"role", "content"}
OPTIONAL_MESSAGE_KEYS = {"train"}
TRUNCATION_MODES = ("tail", "head_preserving")
ELIDED_OUTPUT = "[earlier tool output omitted for length]"


class TokenizerLike(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> Sequence[int]:
        ...


@dataclass(frozen=True)
class TokenizedExample:
    input_ids: list[int]
    labels: list[int]
    attention_mask: list[int]
    n_supervised: int
    source_role: str | None


def iter_sft_rows(path: Path, roles: Sequence[str] = ()) -> Iterator[dict]:
    allowed = set(roles)
    with path.open() as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} is not JSON") from exc
            if "messages" not in row or not isinstance(row["messages"], list):
                raise ValueError(f"{path}:{line_no} missing messages list")
            source_role = row.get("role")
            if allowed and source_role not in allowed:
                continue
            yield row


def format_turn(role: str, content: str) -> str:
    if role not in ALLOWED_MESSAGE_ROLES:
        raise ValueError(f"unsupported message role {role!r}")
    return f"<|im_start|>{role}\n{content}<|im_end|>\n"


def _encode_turn(tokenizer: TokenizerLike, role: str, content: str) -> list[int]:
    ids = list(tokenizer.encode(format_turn(role, content), add_special_tokens=False))
    if not ids:
        raise ValueError("tokenizer produced an empty turn")
    return ids


def _fit_head_preserving(
    pieces: list[dict], tokenizer: TokenizerLike, max_seq_len: int
) -> tuple[list[int], list[int]]:
    """Keep the system prompt and first user turn; shorten old tool outputs, then cut the middle."""
    first_user = next((i for i, p in enumerate(pieces) if p["role"] == "user"), 0)
    head_n = first_user + 1
    total = sum(len(p["ids"]) for p in pieces)
    if total > max_seq_len:
        placeholder = None
        for p in pieces[head_n:]:
            if total <= max_seq_len:
                break
            if p["role"] != "user":
                continue
            if placeholder is None:
                placeholder = _encode_turn(tokenizer, "user", ELIDED_OUTPUT)
            if len(p["ids"]) <= len(placeholder):
                continue
            total -= len(p["ids"]) - len(placeholder)
            p["ids"], p["labels"] = list(placeholder), [IGNORE_INDEX] * len(placeholder)
    head_ids = [t for p in pieces[:head_n] for t in p["ids"]]
    head_labels = [t for p in pieces[:head_n] for t in p["labels"]]
    rest_ids = [t for p in pieces[head_n:] for t in p["ids"]]
    rest_labels = [t for p in pieces[head_n:] for t in p["labels"]]
    if len(head_ids) + len(rest_ids) <= max_seq_len:
        return head_ids + rest_ids, head_labels + rest_labels
    budget = max_seq_len - len(head_ids)
    if budget <= 0:
        raise ValueError("system prompt and issue alone exceed max_seq_len")
    return head_ids + rest_ids[-budget:], head_labels + rest_labels[-budget:]


def tokenize_messages(
    messages: Iterable[dict],
    tokenizer: TokenizerLike,
    *,
    train_on_input: bool = False,
    max_seq_len: int,
    truncation: str = "tail",
) -> TokenizedExample:
    if truncation not in TRUNCATION_MODES:
        raise ValueError(f"truncation must be one of {TRUNCATION_MODES}, got {truncation!r}")
    pieces: list[dict] = []
    for message in messages:
        keys = set(message)
        if not REQUIRED_MESSAGE_KEYS <= keys or keys - REQUIRED_MESSAGE_KEYS - OPTIONAL_MESSAGE_KEYS:
            extra = keys - REQUIRED_MESSAGE_KEYS - OPTIONAL_MESSAGE_KEYS
            raise ValueError(f"message has unexpected keys: {extra or keys}")
        role = message["role"]
        content = message["content"]
        if not isinstance(content, str):
            raise ValueError("message content must be a string")
        train_flag = message.get("train", True)
        if not isinstance(train_flag, bool):
            raise ValueError("message 'train' must be true or false")
        ids = _encode_turn(tokenizer, role, content)
        supervise = train_flag and (train_on_input or role == "assistant")
        pieces.append({"role": role, "ids": ids,
                       "labels": ids if supervise else [IGNORE_INDEX] * len(ids)})

    if truncation == "head_preserving":
        input_ids, labels = _fit_head_preserving(pieces, tokenizer, max_seq_len)
    else:
        input_ids = [t for p in pieces for t in p["ids"]]
        labels = [t for p in pieces for t in p["labels"]]
        if len(input_ids) > max_seq_len:
            # Keep the tail so assistant targets survive long trajectories.
            input_ids = input_ids[-max_seq_len:]
            labels = labels[-max_seq_len:]
    if not any(label != IGNORE_INDEX for label in labels):
        raise ValueError("example has no supervised (assistant) tokens")
    return TokenizedExample(
        input_ids=input_ids,
        labels=labels,
        attention_mask=[1] * len(input_ids),
        n_supervised=sum(label != IGNORE_INDEX for label in labels),
        source_role=None,
    )


def load_tokenized_examples(
    path: Path,
    tokenizer: TokenizerLike,
    *,
    train_on_input: bool = False,
    max_seq_len: int,
    roles: Sequence[str] = (),
    truncation: str = "tail",
) -> list[TokenizedExample]:
    examples: list[TokenizedExample] = []
    for row in iter_sft_rows(path, roles=roles):
        try:
            example = tokenize_messages(
                row["messages"],
                tokenizer,
                train_on_input=train_on_input,
                max_seq_len=max_seq_len,
                truncation=truncation,
            )
        except ValueError:
            continue
        examples.append(
            TokenizedExample(
                input_ids=example.input_ids,
                labels=example.labels,
                attention_mask=example.attention_mask,
                n_supervised=example.n_supervised,
                source_role=row.get("role"),
            )
        )
    if not examples:
        raise ValueError(f"no supervised examples in {path}")
    return examples
