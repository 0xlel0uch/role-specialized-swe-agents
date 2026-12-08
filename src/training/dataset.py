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
import hashlib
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
    navigator_labels: list[int] | None = None
    coder_labels: list[int] | None = None


def iter_sft_rows(path: Path, roles: Sequence[str] = ()) -> Iterator[dict]:
    allowed = set(roles)
    sources = {}
    with path.open() as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} is not JSON") from exc
            source_role = row.get("role")
            if allowed and source_role not in allowed:
                continue
            if row.get("schema") == "role-phase-v3":
                from src.data.role_export import digest
                if digest(json.loads((path.parent / "protocol.json").read_text())) != row["protocol_sha256"]:
                    raise ValueError("Protocol snapshot hash mismatch")
                source = (path.parent / row["trajectory_file"]).resolve()
                if source not in sources:
                    payload = source.read_bytes()
                    sources[source] = (hashlib.sha256(payload).hexdigest(), [json.loads(line) for line in payload.splitlines() if line.strip()])
                sha, trajectories = sources[source]
                if sha != row["source_sha256"]:
                    raise ValueError("Trajectory source hash mismatch")
                index = row["trajectory_index"]
                if type(index) is not int or not 0 <= index < len(trajectories):
                    raise ValueError("Invalid trajectory index")
                trajectory = trajectories[index]
                if trajectory["trajectory_id"] != row["trajectory_id"] or trajectory["instance_id"] != row["instance_id"]:
                    raise ValueError("Trajectory/issue ID mismatch")
                row = {**row, "messages": trajectory["messages"], "assistant_roles": trajectory["assistant_roles"],
                       "handoff_message_index": trajectory["handoff_message_index"]}
            if "messages" not in row or not isinstance(row["messages"], list):
                raise ValueError(f"{path}:{line_no} missing messages list; regenerate obsolete prototype manifests")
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
        for index, p in enumerate(pieces[head_n:], start=head_n):
            if total <= max_seq_len:
                break
            if p["role"] != "user":
                continue
            if index and "<function=handoff_to_coder>" in pieces[index - 1]["content"]:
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
    # Protect every supervised action and the handoff, rather than cutting an
    # action in half or silently losing the coder's handoff. New role manifests
    # use multiple windows; legacy rows fail explicitly if they cannot fit.
    mandatory = set(range(head_n))
    for i, p in enumerate(pieces):
        if any(label != IGNORE_INDEX for label in p["labels"]) or "<function=handoff_to_coder>" in p["content"]:
            mandatory.add(i)
            if "<function=handoff_to_coder>" in p["content"] and i + 1 < len(pieces):
                mandatory.add(i + 1)
    needed = sum(len(pieces[i]["ids"]) for i in mandatory)
    if needed > max_seq_len:
        raise ValueError("Task, handoff and intact targets exceed max_seq_len; use role-phase-v3 windows")
    budget = max_seq_len - needed
    chosen = {}
    for i in reversed(range(len(pieces))):
        p = pieces[i]
        if i in mandatory:
            chosen[i] = (p["ids"], p["labels"])
        elif budget:
            size = min(budget, len(p["ids"]))
            chosen[i] = (p["ids"][-size:], p["labels"][-size:])
            budget -= size
    return ([token for i in sorted(chosen) for token in chosen[i][0]],
            [token for i in sorted(chosen) for token in chosen[i][1]])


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
        pieces.append({"role": role, "ids": ids, "content": content,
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
        if row.get("schema") == "role-phase-v3":
            if train_on_input:
                raise ValueError("Role manifests require train_on_input=false")
            from src.training.phase_windows import as_example, phase_windows
            for window in phase_windows(row, tokenizer, max_seq_len):
                example = as_example(window, row["role"])
                if example is not None:
                    examples.append(example)
            continue
        try:
            example = tokenize_messages(
                row["messages"],
                tokenizer,
                train_on_input=train_on_input,
                max_seq_len=max_seq_len,
                truncation=truncation,
            )
        except ValueError:
            if row.get("role") in {"navigator", "coder", "shared"} or truncation == "head_preserving":
                raise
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
