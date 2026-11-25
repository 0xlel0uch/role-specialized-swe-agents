"""Build a PEFT LoRA plan. Attaching to a real model is optional and lazy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

from src.training.config import LoraTrainConfig


@dataclass(frozen=True)
class LoraPlan:
    r: int
    lora_alpha: int
    lora_dropout: float
    target_modules: tuple[str, ...]
    bias: str
    task_type: str
    quantization: str

    def to_peft_kwargs(self) -> dict[str, Any]:
        return {
            "r": self.r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "target_modules": list(self.target_modules),
            "bias": self.bias,
            "task_type": self.task_type,
        }


def plan_from_config(config: LoraTrainConfig) -> LoraPlan:
    return LoraPlan(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
        quantization=config.quantization,
    )


def attach_lora(model: Any, plan: LoraPlan, adapter_dir: Any | None = None) -> Any:
    """Wrap a Hugging Face causal LM. Imports PEFT only when called.

    If ``adapter_dir`` is set, load that adapter in train mode instead of
    initializing a fresh LoRA. Used to resume a timed-out Delta slice.
    """
    try:
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    except ImportError as exc:
        raise ImportError("peft is required to attach adapters; not needed for config/data tests") from exc
    if plan.quantization == "4bit":
        model = prepare_model_for_kbit_training(model)
    if adapter_dir is not None:
        return PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=True)
    peft_config = LoraConfig(**plan.to_peft_kwargs())
    return get_peft_model(model, peft_config)


def trainable_parameter_report(model: Any) -> dict[str, int]:
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    total = sum(param.numel() for param in model.parameters())
    return {"trainable": int(trainable), "total": int(total)}


def default_qwen_targets() -> Sequence[str]:
    return (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
