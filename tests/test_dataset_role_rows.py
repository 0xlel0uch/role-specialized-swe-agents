"""Tests for the optional role-row features in src/training/dataset.py.

The defaults (no "train" key, truncation="tail") must behave exactly as before; R2 used them.
"""

from __future__ import annotations

import pytest

from src.training.dataset import ELIDED_OUTPUT, IGNORE_INDEX, format_turn, tokenize_messages
from src.training.train import WhitespaceTokenizer

TOK = WhitespaceTokenizer()


def ids(role: str, text: str) -> list[int]:
    return list(TOK.encode(format_turn(role, text), add_special_tokens=False))


def test_train_false_masks_an_assistant_turn():
    msgs = [{"role": "user", "content": "issue"},
            {"role": "assistant", "content": "navigator step", "train": False},
            {"role": "assistant", "content": "coder step"}]
    ex = tokenize_messages(msgs, TOK, max_seq_len=1000)
    assert ex.n_supervised == len(ids("assistant", "coder step"))


def test_train_false_wins_over_train_on_input():
    msgs = [{"role": "user", "content": "issue"},
            {"role": "assistant", "content": "a b c", "train": False},
            {"role": "assistant", "content": "d"}]
    ex = tokenize_messages(msgs, TOK, max_seq_len=1000, train_on_input=True)
    assert ex.n_supervised == len(ids("user", "issue")) + len(ids("assistant", "d"))


def test_unknown_message_key_still_rejected():
    with pytest.raises(ValueError):
        tokenize_messages([{"role": "assistant", "content": "x", "weight": 1}], TOK, max_seq_len=100)


def test_train_must_be_boolean():
    with pytest.raises(ValueError):
        tokenize_messages([{"role": "assistant", "content": "x", "train": "no"}], TOK, max_seq_len=100)


def long_row() -> list[dict]:
    msgs = [{"role": "system", "content": "SYS " * 10}, {"role": "user", "content": "ISSUE " * 10}]
    for i in range(6):
        msgs.append({"role": "assistant", "content": f"act{i} " * 3})
        msgs.append({"role": "user", "content": f"out{i} " * 40})
    return msgs


def test_tail_truncation_drops_the_issue():
    ex = tokenize_messages(long_row(), TOK, max_seq_len=120)
    assert len(ex.input_ids) == 120
    assert ex.input_ids[: len(ids("system", "SYS " * 10))] != ids("system", "SYS " * 10)


def test_head_preserving_keeps_system_and_issue_and_elides_old_outputs():
    msgs = long_row()
    head = ids("system", msgs[0]["content"]) + ids("user", msgs[1]["content"])
    ex = tokenize_messages(msgs, TOK, max_seq_len=200, truncation="head_preserving")
    assert len(ex.input_ids) <= 200
    assert ex.input_ids[: len(head)] == head
    # The most recent assistant action survives and is still supervised.
    last_act = ids("assistant", msgs[-2]["content"])
    assert any(ex.input_ids[i:i + len(last_act)] == last_act for i in range(len(ex.input_ids)))
    placeholder = ids("user", ELIDED_OUTPUT)
    assert any(ex.input_ids[i:i + len(placeholder)] == placeholder for i in range(len(ex.input_ids)))


def test_head_preserving_falls_back_to_head_plus_tail():
    ex = tokenize_messages(long_row(), TOK, max_seq_len=60, truncation="head_preserving")
    head = ids("system", "SYS " * 10) + ids("user", "ISSUE " * 10)
    assert len(ex.input_ids) == 60 and ex.input_ids[: len(head)] == head
    assert any(label != IGNORE_INDEX for label in ex.labels)


def test_head_preserving_fits_unchanged_when_short():
    msgs = long_row()[:4]
    a = tokenize_messages(msgs, TOK, max_seq_len=10_000)
    b = tokenize_messages(msgs, TOK, max_seq_len=10_000, truncation="head_preserving")
    assert (a.input_ids, a.labels) == (b.input_ids, b.labels)


def test_unknown_truncation_mode_rejected():
    with pytest.raises(ValueError):
        tokenize_messages(long_row(), TOK, max_seq_len=100, truncation="middle")
