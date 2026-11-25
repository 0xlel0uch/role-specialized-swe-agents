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

from src.training.checkpoints import (
    load_train_state,
    optimizer_path,
    save_adapter,
    save_train_state,
    write_provenance,
)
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
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from adapters in the config output_dir if train_state.json exists.",
    )
    parser.add_argument(
        "--max-wall-seconds",
        type=float,
        default=None,
        help="Stop after this many seconds (after an optimizer update) and save a resume checkpoint.",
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


def run_optimizer(
    model: Any,
    examples: list[TokenizedExample],
    config: LoraTrainConfig,
    *,
    step_callback=None,
    resume: dict[str, Any] | None = None,
    max_wall_seconds: float | None = None,
    on_checkpoint=None,
) -> dict[str, Any]:
    import random
    import signal
    import time

    import torch

    if not examples:
        raise ValueError("no training examples")
    resume = dict(resume or {})
    if resume.get("order"):
        order = list(resume["order"])
        if len(order) != len(examples):
            raise ValueError("resume order does not match tokenized examples")
    else:
        order = list(range(len(examples)))
        rng = random.Random(config.seed)
        rng.shuffle(order)
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)
    if resume.get("optimizer_path"):
        try:
            payload = torch.load(resume["optimizer_path"], map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(resume["optimizer_path"], map_location="cpu")
        optimizer.load_state_dict(payload)
    model.train()
    step = int(resume.get("step") or 0)
    last_loss = float(resume.get("last_loss") or 0.0)
    updates = int(resume.get("updates") or 0)
    if resume.get("cumulative"):
        cumulative = {role: list(resume["cumulative"][role]) for role in ("navigator", "coder")}
    else:
        cumulative = {role: [0.0, 0] for role in ("navigator", "coder")}
    has_roles = any(ex.navigator_labels is not None for ex in examples)
    metrics_path = config.output_dir / "loss_metrics.jsonl"
    if has_roles:
        config.output_dir.mkdir(parents=True, exist_ok=True)
        if metrics_path.exists() and not resume:
            raise FileExistsError(f"Refusing to overwrite loss history: {metrics_path}")

    def loss_metrics():
        total_sum = sum(v[0] for v in cumulative.values())
        total_count = sum(v[1] for v in cumulative.values())
        return {**{role + "_loss": value / count if count else None
                   for role, (value, count) in cumulative.items()},
                "combined_loss": total_sum / total_count if total_count else None,
                "role_tokens": {role: count for role, (_, count) in cumulative.items()}}

    stop_requested = False

    def _request_stop(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"train: received signal {signum}; will checkpoint after this optimizer update", flush=True)

    previous_term = signal.getsignal(signal.SIGTERM)
    previous_int = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)
    started = time.monotonic()

    def snapshot(complete: bool) -> dict[str, Any]:
        payload = {
            "steps": float(step),
            "optimizer_updates": float(updates),
            "last_loss": last_loss,
            "n_examples": float(len(examples)),
            "complete": complete,
            "order": order,
            "step": step,
            "updates": updates,
            "cumulative": cumulative,
            **(loss_metrics() if has_roles else {}),
        }
        if on_checkpoint is not None:
            on_checkpoint(model, optimizer, payload)
        return payload

    def wall_hit() -> bool:
        return max_wall_seconds is not None and (time.monotonic() - started) >= max_wall_seconds

    def should_stop() -> bool:
        return stop_requested or wall_hit()

    try:
        optimizer.zero_grad()
        while step < config.max_steps:
            if should_stop():
                reason = "signal" if stop_requested else f"wall budget {max_wall_seconds:.0f}s"
                print(f"train: stopping early ({reason}) at step {step}/{config.max_steps}", flush=True)
                return snapshot(complete=False)
            count = min(config.gradient_accumulation_steps, config.max_steps - step)
            group = [examples[order[(step + offset) % len(order)]] for offset in range(count)]
            denominator = sum(ex.n_supervised for ex in group) if config.loss_normalization == "supervised_tokens" else count
            group_start = step
            saved_cumulative = {role: list(vals) for role, vals in cumulative.items()}
            aborted = False
            for offset, example in enumerate(group):
                if offset > 0 and should_stop():
                    step = group_start
                    cumulative = {role: list(vals) for role, vals in saved_cumulative.items()}
                    optimizer.zero_grad()
                    aborted = True
                    break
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
                if step == 1 or step % 8 == 0 or step == config.max_steps:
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
            if aborted:
                reason = "signal" if stop_requested else f"wall budget {max_wall_seconds:.0f}s"
                print(
                    f"train: aborting partial accum ({reason}) at step {step}/{config.max_steps}",
                    flush=True,
                )
                return snapshot(complete=False)
            optimizer.step()
            optimizer.zero_grad()
            updates += 1
            if on_checkpoint is not None:
                snapshot(complete=False)
        return snapshot(complete=True)
    finally:
        signal.signal(signal.SIGTERM, previous_term)
        signal.signal(signal.SIGINT, previous_int)



def train(
    config: LoraTrainConfig,
    local_model_path: Path | None,
    allow_download: bool,
    *,
    resume: bool = False,
    max_wall_seconds: float | None = None,
) -> Path:
    from transformers import AutoTokenizer
    import random
    import torch

    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    state = load_train_state(config.output_dir) if resume else None
    if state and state.get("smoke_only"):
        raise ValueError("refusing to resume smoke weights; start R4 from the original backbone")
    if state and state.get("complete"):
        print(json.dumps({"complete": True, "step": state.get("step"), "output_dir": str(config.output_dir)}))
        return config.output_dir
    if resume and state is None and (config.output_dir / "adapter_model.safetensors").is_file():
        raise FileExistsError(
            f"{config.output_dir} has adapter files but no train_state.json; will not guess a resume point"
        )
    if state and state.get("config_hash") not in {None, config.config_hash}:
        raise ValueError("resume config_hash does not match this YAML")

    model = _load_backbone(config, local_model_path, allow_download)
    plan = plan_from_config(config)
    adapter_dir = config.output_dir if state else None
    model = attach_lora(model, plan, adapter_dir=adapter_dir)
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
    resume_payload = None
    if state:
        resume_payload = {
            "step": state.get("step") or 0,
            "updates": state.get("updates") or 0,
            "last_loss": state.get("last_loss") or 0.0,
            "order": state.get("order"),
            "cumulative": state.get("cumulative"),
            "optimizer_path": str(optimizer_path(config.output_dir))
            if optimizer_path(config.output_dir).is_file()
            else None,
        }

    def on_checkpoint(_model, optimizer, payload):
        import torch as torch_mod

        save_adapter(_model, config.output_dir, config, plan)
        torch_mod.save(optimizer.state_dict(), optimizer_path(config.output_dir))
        save_train_state(
            config.output_dir,
            {
                "experiment_id": config.experiment_id,
                "config_hash": config.config_hash,
                "step": payload["step"],
                "updates": payload["updates"],
                "last_loss": payload["last_loss"],
                "order": payload["order"],
                "cumulative": payload.get("cumulative"),
                "complete": payload["complete"],
                "smoke_only": False,
            },
        )

    metrics = run_optimizer(
        model,
        examples,
        config,
        resume=resume_payload,
        max_wall_seconds=max_wall_seconds,
        on_checkpoint=on_checkpoint,
    )
    save_adapter(model, config.output_dir, config, plan)
    write_provenance(
        config.output_dir,
        config,
        plan,
        extra={
            "parameter_report": trainable_parameter_report(model),
            "metrics": {k: v for k, v in metrics.items() if k != "order"},
            "trained": bool(metrics.get("complete")),
            "complete": bool(metrics.get("complete")),
        },
    )
    save_train_state(
        config.output_dir,
        {
            "experiment_id": config.experiment_id,
            "config_hash": config.config_hash,
            "step": metrics["step"],
            "updates": metrics["updates"],
            "last_loss": metrics["last_loss"],
            "order": metrics["order"],
            "cumulative": metrics.get("cumulative"),
            "complete": bool(metrics.get("complete")),
            "smoke_only": False,
        },
    )
    print(json.dumps({
        "complete": bool(metrics.get("complete")),
        "step": metrics["step"],
        "max_steps": config.max_steps,
        "last_loss": metrics["last_loss"],
        "output_dir": str(config.output_dir),
    }))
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
    train(
        config,
        args.local_model_path,
        args.allow_download,
        resume=args.resume,
        max_wall_seconds=args.max_wall_seconds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
