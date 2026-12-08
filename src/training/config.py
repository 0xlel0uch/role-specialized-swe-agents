"""Load LoRA/QLoRA training YAML. No model weights are touched here."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(frozen=True)
class LoraTrainConfig:
    experiment_id: str
    description: str
    model_id: str
    model_revision: str
    data_path: Path
    output_dir: Path
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    target_modules: tuple[str, ...]
    quantization: str
    max_seq_len: int
    batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    weight_decay: float
    max_steps: int
    warmup_steps: int
    seed: int
    train_on_input: bool
    roles: tuple[str, ...]
    raw: Mapping[str, Any] = field(repr=False)
    # "tail" (original R2 behavior) or "head_preserving" (keeps system prompt + issue).
    truncation: str = "tail"
    gradient_checkpointing: bool = False
    loss_normalization: str = "examples"

    @property
    def config_hash(self) -> str:
        payload = yaml.safe_dump(dict(self.raw), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()[:16]


def load_lora_config(path: Path) -> LoraTrainConfig:
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"config must be a mapping: {path}")
    required = (
        "experiment_id",
        "model_id",
        "model_revision",
        "data_path",
        "output_dir",
        "lora_rank",
        "lora_alpha",
        "quantization",
        "max_seq_len",
    )
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"{path} missing keys: {missing}")

    quantization = str(raw["quantization"])
    if quantization not in {"none", "4bit"}:
        raise ValueError(f"quantization must be 'none' or '4bit', got {quantization!r}")
    if int(raw["lora_rank"]) < 1:
        raise ValueError("lora_rank must be >= 1")
    if int(raw["max_seq_len"]) < 8:
        raise ValueError("max_seq_len must be >= 8")

    targets = raw.get("target_modules") or [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    roles = tuple(raw.get("roles") or ())
    truncation = str(raw.get("truncation") or "tail")
    if truncation not in {"tail", "head_preserving"}:
        raise ValueError(f"truncation must be 'tail' or 'head_preserving', got {truncation!r}")
    normalization = raw.get("loss_normalization", "examples")
    if normalization not in {"examples", "supervised_tokens"}:
        raise ValueError("loss_normalization must be examples or supervised_tokens")
    if int(raw.get("gradient_accumulation_steps", 8)) < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    return LoraTrainConfig(
        experiment_id=str(raw["experiment_id"]),
        description=str(raw.get("description") or ""),
        model_id=str(raw["model_id"]),
        model_revision=str(raw["model_revision"]),
        data_path=Path(raw["data_path"]),
        output_dir=Path(raw["output_dir"]),
        lora_rank=int(raw["lora_rank"]),
        lora_alpha=int(raw["lora_alpha"]),
        lora_dropout=float(raw.get("lora_dropout") or 0.05),
        target_modules=tuple(str(item) for item in targets),
        quantization=quantization,
        max_seq_len=int(raw["max_seq_len"]),
        batch_size=int(raw.get("batch_size") or 1),
        gradient_accumulation_steps=int(raw.get("gradient_accumulation_steps") or 8),
        learning_rate=float(raw.get("learning_rate") or 2e-4),
        weight_decay=float(raw.get("weight_decay") or 0.0),
        max_steps=int(raw.get("max_steps") or 50),
        warmup_steps=int(raw.get("warmup_steps", 5)),
        seed=int(raw.get("seed") or 42),
        train_on_input=bool(raw.get("train_on_input") or False),
        roles=roles,
        raw=raw,
        truncation=truncation,
        gradient_checkpointing=bool(raw.get("gradient_checkpointing", False)),
        loss_normalization=normalization,
    )
