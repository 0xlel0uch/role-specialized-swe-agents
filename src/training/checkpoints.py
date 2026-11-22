"""Save adapter folders plus a small provenance sidecar. No weight downloads."""

from __future__ import annotations

import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from src.training.config import LoraTrainConfig
from src.training.lora import LoraPlan, trainable_parameter_report


def write_provenance(
    output_dir: Path,
    config: LoraTrainConfig,
    plan: LoraPlan,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment_id": config.experiment_id,
        "description": config.description,
        "model_id": config.model_id,
        "model_revision": config.model_revision,
        "data_path": str(config.data_path),
        "lora": plan.to_peft_kwargs(),
        "quantization": plan.quantization,
        "max_seq_len": config.max_seq_len,
        "train_on_input": config.train_on_input,
        "gradient_checkpointing": config.gradient_checkpointing,
        "loss_normalization": config.loss_normalization,
        "truncation": config.truncation,
        "roles": list(config.roles),
        "seed": config.seed,
        "config_hash": config.config_hash,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if config.data_path.is_file():
        payload["data_sha256"] = hashlib.sha256(config.data_path.read_bytes()).hexdigest()
        with config.data_path.open() as handle:
            first = next((json.loads(line) for line in handle if line.strip()), {})
        payload["role_protocol_sha256"] = first.get("protocol_sha256")
        payload["trajectory_source_sha256"] = first.get("source_sha256")
    if extra:
        payload.update(extra)
    path = output_dir / "provenance.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def save_adapter(model: Any, output_dir: Path, config: LoraTrainConfig, plan: LoraPlan) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "save_pretrained"):
        model.save_pretrained(output_dir)
    extra = trainable_parameter_report(model)
    write_provenance(output_dir, config, plan, extra=extra)
    return output_dir
