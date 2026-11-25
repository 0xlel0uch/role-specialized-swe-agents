"""Short real-GPU role-training benchmark with save/reload and gradient checks."""
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import time

from src.training.config import load_lora_config
from src.training.dataset import iter_sft_rows, load_tokenized_examples
from src.training.phase_windows import as_example, phase_windows
from src.training.train import _load_backbone, run_optimizer
from src.training.lora import attach_lora, plan_from_config
from src.training.checkpoints import save_adapter, write_provenance
from src.evaluation.smoke_support import write_json


def load_role_windows(path, tokenizer, max_seq_len):
    """Window the frozen v3 messages at a trial length without rewriting the export."""
    examples = []
    skipped = []
    for row in iter_sft_rows(path):
        if row.get("schema") != "role-phase-v3":
            continue
        trial = dict(row)
        trial["window_policy"] = {**row["window_policy"], "max_seq_len": max_seq_len}
        try:
            for window in phase_windows(trial, tokenizer, max_seq_len):
                example = as_example(window, row["role"])
                if example is not None:
                    examples.append(example)
        except ValueError as error:
            skipped.append({"instance_id": row.get("instance_id"), "error": str(error)})
    return examples, skipped


def representative_examples(examples):
    if not examples:
        raise ValueError('No training windows')
    ordered = sorted(examples, key=lambda ex: len(ex.input_ids))
    return [ordered[0], ordered[len(ordered)//2], ordered[-1]]


def parameter_digest(model):
    import torch
    result = hashlib.sha256()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                result.update(name.encode())
                result.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def train_smoke(config_path, model_path, output, microbatches=10, max_seq_len=None):
    import torch
    from transformers import AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('Delta smoke requires an allocated CUDA GPU')
    if microbatches < 10:
        raise ValueError('Use at least 10 microbatches: include all three sizes and exercise accumulation + final partial group')
    original = load_lora_config(config_path)
    if original.gradient_accumulation_steps != 8:
        raise ValueError('Smoke expects the frozen accumulation of 8; audit changes before benchmarking')
    if output.exists():
        raise FileExistsError('Smoke output already exists')
    output.mkdir(parents=True)
    import random
    random.seed(original.seed)
    torch.manual_seed(original.seed)
    torch.cuda.manual_seed_all(original.seed)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    seq_len = int(max_seq_len or original.max_seq_len)
    skipped = []
    if max_seq_len is not None:
        examples, skipped = load_role_windows(original.data_path, tokenizer, seq_len)
        original = replace(original, max_seq_len=seq_len)
    else:
        examples = load_tokenized_examples(original.data_path, tokenizer, train_on_input=original.train_on_input,
            max_seq_len=original.max_seq_len, roles=original.roles, truncation=original.truncation)
    selected = representative_examples(examples)
    if len(selected[-1].input_ids) < .9 * original.max_seq_len:
        raise ValueError('Selected data cannot exercise near-limit training; add an explicit boundary benchmark before declaring memory readiness')
    raw = {**original.raw, 'experiment_id': original.experiment_id+'-smoke',
           'output_dir': str(output/'adapter'), 'max_steps':microbatches, 'max_seq_len': seq_len}
    config = replace(original, experiment_id=raw['experiment_id'], output_dir=Path(raw['output_dir']),
                     max_steps=microbatches, max_seq_len=seq_len, raw=raw)
    write_json(output/'selection.json', {'config':str(config_path), 'source_config_hash': original.config_hash,
        'smoke_config':raw, 'full_epoch_windows':len(examples),
        'full_epoch_input_tokens':sum(len(ex.input_ids) for ex in examples),
        'selected_lengths': [len(ex.input_ids) for ex in selected],
        'near_limit_covered':len(selected[-1].input_ids) >= .9 * config.max_seq_len,
        'window_skip_count': len(skipped),
        'window_skips': skipped[:20],
        'selection':'shortest, median, longest window from this job; repeated for optimizer checks'})
    loaded = time.monotonic()
    model = attach_lora(_load_backbone(config, model_path, False), plan_from_config(config))
    if config.gradient_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    for device in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    initial_digest = parameter_digest(model)
    model_load_seconds = time.monotonic()-loaded
    starts, timings = {}, []
    def step_callback(phase, step, example):
        torch.cuda.synchronize()
        if phase == 'start':
            starts[step] = time.monotonic()
        else:
            timings.append({'step':step, 'tokens':len(example.input_ids), 'seconds':time.monotonic()-starts[step]})
            with (output/'step_timings.jsonl').open('a') as handle:
                handle.write(json.dumps(timings[-1])+'\n')
    started = time.monotonic()
    metrics = run_optimizer(model, selected, config, step_callback=step_callback)
    torch.cuda.synchronize()
    optimizer_seconds = time.monotonic()-started
    changed = parameter_digest(model) != initial_digest
    if not changed or metrics['optimizer_updates'] != math.ceil(microbatches/config.gradient_accumulation_steps):
        raise RuntimeError('Adapter weights did not update or partial accumulation was lost')
    if any(not math.isfinite(metrics.get(key, float('nan'))) for key in ('navigator_loss','coder_loss','combined_loss')):
        raise RuntimeError('Missing/nonfinite role loss metrics')
    peak = [{'device':i, 'name':torch.cuda.get_device_name(i),
             'peak_allocated_bytes':torch.cuda.max_memory_allocated(i),
             'peak_reserved_bytes':torch.cuda.max_memory_reserved(i),
             'total_bytes':torch.cuda.get_device_properties(i).total_memory}
            for i in range(torch.cuda.device_count())]
    save_adapter(model, config.output_dir, config, plan_from_config(config))
    # Compare a fixed prefix before/after loading the saved adapter into the same frozen backbone.
    model.eval()
    inputs = torch.tensor([selected[0].input_ids[:128]], device=next(model.parameters()).device)
    with torch.no_grad():
        before = model(input_ids=inputs).logits.detach().float().cpu()
    model.load_adapter(str(config.output_dir), adapter_name='smoke_reload', is_trainable=False)
    model.set_adapter('smoke_reload')
    model.eval()
    with torch.no_grad():
        after = model(input_ids=inputs).logits.detach().float().cpu()
    torch.testing.assert_close(before, after, rtol=1e-3, atol=1e-3)
    total_tokens = sum(row['tokens'] for row in timings)
    estimated = sum(len(ex.input_ids) for ex in examples) / (total_tokens / optimizer_seconds)
    report = {'pass':True, 'real_gpu_training':True, 'smoke_only':True,
        'model_load_seconds':model_load_seconds, 'optimizer_seconds':optimizer_seconds,
        'metrics':metrics, 'peak_cuda_memory':peak, 'adapter_changed':changed,
        'save_reload_logits_match':True, 'near_limit_covered':len(selected[-1].input_ids)>=.9*config.max_seq_len,
        'epoch_estimate_seconds':estimated,
        'estimate_caveat':'Token-scaled from three repeated sizes, includes optimizer/logging, excludes load/save; attention cost and length mix can change throughput.'}
    # Smoke adapters are deliberately ineligible for final evaluation.
    write_provenance(config.output_dir, config, plan_from_config(config),
                     extra={'trained':False, 'smoke_only':True, 'smoke_metrics':report})
    write_json(output/'summary.json', report)
    return report
