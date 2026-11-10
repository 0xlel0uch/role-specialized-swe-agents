"""Format OpenHands-style chat JSONL for causal SFT.

Expected row shape (from SWE-Gym/OpenHands-SFT-Trajectories):
    {"messages": [{"role": "...", "content": "..."}, ...]}

Optional top-level ``role`` (navigator/coder/other) is used only as a filter once
Member C writes role-labeled manifests. Official SFT rows do not have it.

Labels for non-assistant tokens are -100 when ``train_on_input`` is false, matching
the official torchtune ``train_on_input: False`` setting Misha already checked.
This module does not download data or tokenizers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Protocol, Sequence


IGNORE_INDEX = -100
ALLOWED_MESSAGE_ROLES = {"system", "user", "assistant"}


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


def tokenize_messages(
    messages: Iterable[dict],
    tokenizer: TokenizerLike,
    *,
    train_on_input: bool = False,
    max_seq_len: int,
) -> TokenizedExample:
    input_ids: list[int] = []
    labels: list[int] = []
    for message in messages:
        if set(message) != {"role", "content"}:
            extra = set(message) - {"role", "content"}
            raise ValueError(f"message has unexpected keys: {extra}")
        role = message["role"]
        content = message["content"]
        if not isinstance(content, str):
            raise ValueError("message content must be a string")
        ids = list(tokenizer.encode(format_turn(role, content), add_special_tokens=False))
        if not ids:
            raise ValueError("tokenizer produced an empty turn")
        input_ids.extend(ids)
        supervise = train_on_input or role == "assistant"
        labels.extend(ids if supervise else [IGNORE_INDEX] * len(ids))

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
) -> list[TokenizedExample]:
    examples: list[TokenizedExample] = []
    for row in iter_sft_rows(path, roles=roles):
        try:
            example = tokenize_messages(
                row["messages"],
                tokenizer,
                train_on_input=train_on_input,
                max_seq_len=max_seq_len,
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
