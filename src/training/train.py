"""Shared LoRA/QLoRA SFT entrypoint.

This trains one adapter on OpenHands-style ``messages`` JSONL. It is the data
precursor when using original trajectories; canonical role-phase-v3 manifests
support matched R4 shared and R5 specialized adapters. Do not call a completed
run a paper reproduction.

Refuses to download 7B weights unless ``--allow-download`` is set. Refuses
QLoRA on CPU. Does not launch AWS.
"""

from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path
from typing import Any

from src.training.checkpoints import save_adapter, write_provenance
from src.training.config import LoraTrainConfig, load_lora_config
from src.training.dataset import TokenizedExample, load_tokenized_examples
from src.training.lora import attach_lora, plan_from_config, trainable_parameter_report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load config, tokenize data, write provenance. No model weights.",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Permit Hugging Face to fetch missing model files. Off by default.",
    )
    parser.add_argument(
        "--local-model-path",
        type=Path,
        help="Existing local snapshot of the backbone. Required for a real train without --allow-download.",
    )
    parser.add_argument(
        "--run-optimizer",
        action="store_true",
        help="Load the backbone and run max_steps. Requires an approved GPU host.",
    )
    return parser.parse_args(argv)


def dry_run(config: LoraTrainConfig, tokenizer: Any) -> dict[str, Any]:
    plan = plan_from_config(config)
    if not config.data_path.is_file():
        raise FileNotFoundError(
            f"training JSONL not found: {config.data_path}. "
            "Export SWE-Gym/OpenHands-SFT-Trajectories locally first; do not commit it."
        )
    examples = load_tokenized_examples(
        config.data_path,
        tokenizer,
        train_on_input=config.train_on_input,
        max_seq_len=config.max_seq_len,
        roles=config.roles,
        truncation=config.truncation,
    )
    report = {
        "experiment_id": config.experiment_id,
        "config_hash": config.config_hash,
        "n_examples": len(examples),
        "max_tokens": max(len(ex.input_ids) for ex in examples) if examples else 0,
        "supervised_tokens": sum(ex.n_supervised for ex in examples),
        "quantization": plan.quantization,
        "lora": plan.to_peft_kwargs(),
        "loss_normalization": config.loss_normalization,
        "gradient_checkpointing": config.gradient_checkpointing,
    }
    write_provenance(config.output_dir, config, plan, extra={"dry_run": report})
    return report


class WhitespaceTokenizer:
    """Deterministic stand-in so dry-run/tests do not need a Qwen download."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        tokens = text.replace("\n", " \n ").split()
        ids = [2 + (zlib.adler32(token.encode("utf-8")) % 1000) for token in tokens]
        return ids or [2]


def _load_backbone(config: LoraTrainConfig, local_model_path: Path | None, allow_download: bool) -> Any:
    try:
        import torch
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise ImportError("transformers and torch are required for a real train run") from exc

    source = str(local_model_path) if local_model_path else config.model_id
    if local_model_path is None and not allow_download:
        raise FileNotFoundError(
            "refusing to download backbone weights. Pass --local-model-path "
            "or --allow-download on an approved machine."
        )
    if config.quantization == "4bit":
        if not torch.cuda.is_available():
            raise RuntimeError("QLoRA (4bit) requires CUDA")
        from transformers import BitsAndBytesConfig

        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        return AutoModelForCausalLM.from_pretrained(
            source,
            revision=None if local_model_path else config.model_revision,
            quantization_config=quant,
            device_map="auto",
        )
    return AutoModelForCausalLM.from_pretrained(
        source,
        revision=None if local_model_path else config.model_revision,
    )


def role_loss_totals(logits, example):
    """Detached causal CE sums/counts on both masks; never changes training labels.

    Chunk selected positions to avoid allocating another sequence-by-vocabulary
    float32 tensor for long-context QLoRA.
    """
    import torch
    totals = {}
    with torch.no_grad():
        for role in ("navigator", "coder"):
            labels = getattr(example, role + "_labels")
            if labels is None:
                continue
            targets = torch.tensor(labels[1:], device=logits.device)
            positions = (targets != -100).nonzero(as_tuple=True)[0]
            loss_sum = 0.0
            for chunk in positions.split(128):
                if chunk.numel():
                    loss_sum += float(torch.nn.functional.cross_entropy(
                        logits.detach()[0, chunk].float(), targets[chunk], reduction="sum").cpu())
            totals[role] = (loss_sum, positions.numel())
    return totals


def run_optimizer(model: Any, examples: list[TokenizedExample], config: LoraTrainConfig, *, step_callback=None) -> dict[str, Any]:
    import random

    import torch

    if not examples:
        raise ValueError("no training examples")
    order = list(range(len(examples)))
    rng = random.Random(config.seed)
    rng.shuffle(order)
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)
    model.train()
    step = 0
    last_loss = 0.0
    updates = 0
    cumulative = {role: [0.0, 0] for role in ("navigator", "coder")}
    has_roles = any(ex.navigator_labels is not None for ex in examples)
    metrics_path = config.output_dir / "loss_metrics.jsonl"
    if has_roles:
        config.output_dir.mkdir(parents=True, exist_ok=True)
        if metrics_path.exists():
            raise FileExistsError(f"Refusing to overwrite loss history: {metrics_path}")

    def loss_metrics():
        total_sum = sum(v[0] for v in cumulative.values())
        total_count = sum(v[1] for v in cumulative.values())
        return {**{role + "_loss": value / count if count else None
                   for role, (value, count) in cumulative.items()},
                "combined_loss": total_sum / total_count if total_count else None,
                "role_tokens": {role: count for role, (_, count) in cumulative.items()}}

    optimizer.zero_grad()
    while step < config.max_steps:
        count = min(config.gradient_accumulation_steps, config.max_steps - step)
        group = [examples[order[(step + offset) % len(order)]] for offset in range(count)]
        denominator = sum(ex.n_supervised for ex in group) if config.loss_normalization == "supervised_tokens" else count
        for example in group:
            if step_callback is not None:
                step_callback("start", step + 1, example)
            batch = {
                "input_ids": torch.tensor([example.input_ids], dtype=torch.long),
                "labels": torch.tensor([example.labels], dtype=torch.long),
                "attention_mask": torch.tensor([example.attention_mask], dtype=torch.long),
            }
            device = next(model.parameters()).device
            batch = {key: value.to(device) for key, value in batch.items()}
            output = model(**batch)
            loss = output.loss
            if example.navigator_labels is not None:
                for role, (value, tokens) in role_loss_totals(output.logits, example).items():
                    cumulative[role][0] += value
                    cumulative[role][1] += tokens
            weight = example.n_supervised if config.loss_normalization == "supervised_tokens" else 1
            (loss * (weight / denominator)).backward()
            last_loss = float(loss.detach().cpu())
            step += 1
            if step == 1 or step % 50 == 0 or step == config.max_steps:
                print(f"step {step}/{config.max_steps} loss={last_loss:.4f}", flush=True)
                if has_roles:
                    record = {"step": step, "experiment_id": config.experiment_id,
                              "training_role": example.source_role,
                              "aggregation": "cumulative_supervised_tokens",
                              "measurement": "training_forward_with_dropout",
                              **loss_metrics()}
                    with metrics_path.open("a") as handle:
                        handle.write(json.dumps(record) + "\n")
                    print(json.dumps(record), flush=True)
            if step_callback is not None:
                step_callback("end", step, example)
        optimizer.step()
        optimizer.zero_grad()
        updates += 1
    return {"steps": float(step), "optimizer_updates": float(updates), "last_loss": last_loss,
            "n_examples": float(len(examples)), **(loss_metrics() if has_roles else {})}



def train(config: LoraTrainConfig, local_model_path: Path | None, allow_download: bool) -> Path:
    from transformers import AutoTokenizer
    import random
    import torch

    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    model = _load_backbone(config, local_model_path, allow_download)
    plan = plan_from_config(config)
    model = attach_lora(model, plan)
    if config.gradient_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    tokenizer_source = str(local_model_path) if local_model_path else config.model_id
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        revision=None if local_model_path else config.model_revision,
    )
    examples = load_tokenized_examples(
        config.data_path,
        tokenizer,
        train_on_input=config.train_on_input,
        max_seq_len=config.max_seq_len,
        roles=config.roles,
        truncation=config.truncation,
    )
    metrics = run_optimizer(model, examples, config)
    save_adapter(model, config.output_dir, config, plan)
    write_provenance(
        config.output_dir,
        config,
        plan,
        extra={"parameter_report": trainable_parameter_report(model), "metrics": metrics, "trained": True},
    )
    return config.output_dir


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_lora_config(args.config)
    if args.dry_run or not args.run_optimizer:
        if not args.dry_run and not args.run_optimizer:
            print("refusing to load 7B weights; pass --dry-run (CPU) or --run-optimizer (approved GPU).")
        report = dry_run(config, WhitespaceTokenizer())
        print(report)
        return 0
    train(config, args.local_model_path, args.allow_download)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
