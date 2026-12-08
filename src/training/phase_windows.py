"""Common causal windows with pinned task/handoff and disjoint role loss masks."""

from __future__ import annotations

from dataclasses import dataclass

from src.training.dataset import IGNORE_INDEX, TokenizedExample, format_turn


@dataclass
class PhaseWindow:
    input_ids: list[int]
    navigator_labels: list[int]
    coder_labels: list[int]
    observation_tokens_removed: int = 0


def phase_windows(row, tokenizer, max_seq_len):
    policy = row["window_policy"]
    if max_seq_len != policy["max_seq_len"]:
        raise ValueError("Training max_seq_len differs from the phase manifest; regenerate manifests for a different window policy")
    messages = row["messages"]
    roles = row["assistant_roles"]
    handoff = row["handoff_message_index"]
    if len(roles) != len(messages) or any(role not in {None, "navigator", "coder"} for role in roles):
        raise ValueError("Invalid phase masks")
    if any(role is not None and message["role"] != "assistant" for role, message in zip(roles, messages)):
        raise ValueError("Only assistant messages may receive phase supervision")
    if not 0 <= handoff < len(messages) - 1 or roles[handoff] != "navigator":
        raise ValueError("Invalid handoff position")
    if any(role == "coder" for role in roles[:handoff + 1]) or any(role == "navigator" for role in roles[handoff + 1:]):
        raise ValueError("Phase masks switch more than once")
    encoded = [list(tokenizer.encode(format_turn(m["role"], m["content"]), add_special_tokens=False)) for m in messages]
    if any(not ids for ids in encoded):
        raise ValueError("Empty encoded message")
    start = next(i for i, m in enumerate(messages) if m["role"] == "assistant")
    if not any(m["role"] == "system" for m in messages[:start]) or not any(m["role"] == "user" for m in messages[:start]):
        raise ValueError("Pinned prefix must include system instructions and task")
    header = [token for ids in encoded[:start] for token in ids]
    handoff_ids = encoded[handoff] + encoded[handoff + 1]
    # Reserve enough room for every whole target, including in later coder windows.
    largest = max(len(ids) for ids, role in zip(encoded, roles) if role is not None)
    if len(header) + len(handoff_ids) + largest > max_seq_len:
        raise ValueError("Task + handoff + largest target do not fit; increase max_seq_len. No target was dropped.")
    carry = []
    cursor = start
    while cursor < len(messages):
        pinned = header + (handoff_ids if cursor > handoff + 1 else [])
        reserve = max(len(encoded[i]) for i in range(cursor, len(messages)) if roles[i] is not None) if any(r is not None for r in roles[cursor:]) else 1
        room_for_carry = max(0, max_seq_len - len(pinned) - reserve)
        overlap = min(policy["overlap_tokens"], room_for_carry)
        prefix = pinned + (carry[-overlap:] if overlap else [])
        inputs = list(prefix)
        nav, coder = [IGNORE_INDEX] * len(prefix), [IGNORE_INDEX] * len(prefix)
        body = []
        removed = 0
        begin = cursor
        while cursor < len(messages):
            ids = encoded[cursor]
            room = max_seq_len - len(inputs)
            if len(ids) > room:
                if cursor != begin:
                    break
                if roles[cursor] is not None:
                    raise ValueError("Whole action cannot fit in window")
                # A giant unlabelled observation can be cut in the middle. System,
                # task and handoff never take this path; targets are never sliced.
                if room <= 0:
                    raise ValueError("No room for observation")
                left = room // 2
                ids = ids[:left] + ids[-(room - left):]
                removed += len(encoded[cursor]) - len(ids)
            inputs.extend(ids)
            nav.extend(ids if roles[cursor] == "navigator" else [IGNORE_INDEX] * len(ids))
            coder.extend(ids if roles[cursor] == "coder" else [IGNORE_INDEX] * len(ids))
            body.append((cursor, ids))
            cursor += 1
        carry = [token for index, ids in body if cursor <= handoff + 1 or index > handoff + 1 for token in ids]
        if any(label != IGNORE_INDEX for label in nav + coder):
            yield PhaseWindow(inputs, nav, coder, removed)


def as_example(window, role):
    if role == "shared":
        labels = [n if n != IGNORE_INDEX else c for n, c in zip(window.navigator_labels, window.coder_labels)]
    elif role == "navigator":
        labels = window.navigator_labels
    elif role == "coder":
        labels = window.coder_labels
    else:
        raise ValueError("Unknown phase training role")
    count = sum(label != IGNORE_INDEX for label in labels)
    if count:
        return TokenizedExample(window.input_ids, labels, [1] * len(labels), count, role,
                                window.navigator_labels, window.coder_labels)
    return None
