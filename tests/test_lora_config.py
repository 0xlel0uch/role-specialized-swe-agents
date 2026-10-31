from pathlib import Path

import pytest

from src.training.config import load_lora_config
from src.training.lora import plan_from_config

ROOT = Path(__file__).resolve().parents[1]


def test_shared_qlora_config_loads():
    config = load_lora_config(ROOT / "configs/lora/shared-qlora-7b.yaml")
    assert config.experiment_id == "shared-qlora-sft"
    assert config.quantization == "4bit"
    assert config.model_revision == "c03e6d358207e414f1eca0bb1891e29f1db0e242"
    assert config.train_on_input is False
    assert config.max_seq_len == 4096
    assert "q_proj" in config.target_modules
    plan = plan_from_config(config)
    assert plan.r == 16
    assert plan.task_type == "CAUSAL_LM"
    assert config.config_hash


def test_shared_lora_is_16bit():
    config = load_lora_config(ROOT / "configs/lora/shared-lora-7b.yaml")
    assert config.quantization == "none"
    assert config.lora_rank == 16


def test_rejects_bad_quantization(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text(
        "\n".join(
            [
                "experiment_id: x",
                "model_id: Qwen/Qwen2.5-Coder-7B-Instruct",
                "model_revision: abc",
                "data_path: data/openhands_sft.jsonl",
                "output_dir: adapters/x",
                "lora_rank: 8",
                "lora_alpha: 16",
                "quantization: 8bit",
                "max_seq_len: 128",
            ]
        )
    )
    with pytest.raises(ValueError, match="quantization"):
        load_lora_config(path)
