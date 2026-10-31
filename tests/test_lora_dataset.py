from pathlib import Path

from src.training.dataset import IGNORE_INDEX, format_turn, iter_sft_rows, tokenize_messages
from src.training.train import WhitespaceTokenizer, dry_run
from src.training.config import load_lora_config

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "tiny_sft.jsonl"
CONFIG = Path(__file__).resolve().parent / "fixtures" / "tiny_lora.yaml"


def test_official_message_keys_only():
    rows = list(iter_sft_rows(FIXTURE))
    assert len(rows) == 3
    assert set(rows[0]["messages"][0]) == {"role", "content"}


def test_role_filter():
    nav = list(iter_sft_rows(FIXTURE, roles=("navigator",)))
    assert len(nav) == 1
    assert nav[0]["role"] == "navigator"


def test_assistant_only_labels():
    tokenizer = WhitespaceTokenizer()
    example = tokenize_messages(
        [
            {"role": "user", "content": "hello there"},
            {"role": "assistant", "content": "hi friend"},
        ],
        tokenizer,
        train_on_input=False,
        max_seq_len=64,
    )
    user_ids = list(tokenizer.encode(format_turn("user", "hello there"), add_special_tokens=False))
    assert example.labels[: len(user_ids)] == [IGNORE_INDEX] * len(user_ids)
    assert example.n_supervised > 0
    assert any(label != IGNORE_INDEX for label in example.labels[len(user_ids) :])


def test_dry_run_writes_provenance(tmp_path: Path):
    from dataclasses import replace

    config = replace(
        load_lora_config(CONFIG),
        output_dir=tmp_path / "out",
        data_path=FIXTURE,
    )
    report = dry_run(config, WhitespaceTokenizer())
    assert report["n_examples"] == 3
    assert report["supervised_tokens"] > 0
    assert (tmp_path / "out" / "provenance.json").is_file()
