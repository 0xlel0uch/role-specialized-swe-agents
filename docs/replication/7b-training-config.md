# Proposed SWE-Gym 7B full-parameter replication

Prepared 2026-10-24. CPU audit only; no training, model-weight download, Modal
image build, deployment, or GPU allocation has run.

## Provenance and scope

- SWE-Gym: `b681068ca20628c6987b7416cc4cf03f06b77ba5`.
- Torchtune: `c2c6f4a5236ba69a8c87dcb1f23ad65daf6e75de`.
- Base model/tokenizer: `Qwen/Qwen2.5-Coder-7B-Instruct`, revision
  `c03e6d358207e414f1eca0bb1891e29f1db0e242`.
- Dataset SHA256: `ba4c2b791a3a4f858edd41e0ee06fec686b7a35b7eccde892acc962169ea6254`.
- Original 32B YAML SHA256:
  `773801af555bfb48f55f5a885e9b7a3d93ccec81249eb748400bdc5f610893e4`.

The new configuration reconstructs the 7B experiment from the paper and released
32B YAML. It is not an original released 7B run manifest. The paper confirms full
fine-tuning, learning rate 1e-4, global batch 8, context 32768, maximum five epochs,
and experiments on 2–8 H100 80GB GPUs. Exact 7B GPU count and checkpoint selection
are unresolved. Remaining settings are inherited from the released 32B YAML.

## Every baseline difference

`configs/replication/openhands-qwen25-coder-7b-full.yaml` is a copy of the released
configuration, with these eight leaf values changed:

| Key | Change and reason |
| --- | --- |
| `exp_name` | Unique 7B baseline name. Output/checkpointer/profiler paths and W&B group follow interpolation. |
| `model._component_` | `qwen2_5_32b_instruct` to `qwen2_5_7b_instruct`; matches 7B architecture. |
| `tokenizer.path` | Use the 7B checkpoint's vocabulary. |
| `tokenizer.merges_file` | Use the 7B checkpoint's merges. Tokenizer component stays unchanged. |
| `checkpointer.checkpoint_dir` | Use the original 7B base checkpoint directory. |
| `checkpointer.checkpoint_files` | Replace fourteen 32B shards with the four names verified in the 7B index. |
| `dataset.data_files` | Staged filename becomes `openhands_sft.jsonl`, matching our existing export. Contents unchanged. |
| `batch_size` | 1 to 2 for four GPUs; 2 × 4 × 1 = global batch 8. |

The misleading upstream 7B example header was replaced with provenance and
four-GPU allocation comments. Shard-list formatting changed to a block list.
Neither change affects parsed values. All other baseline settings remain equal.

## Validation

`scripts/audit_7b_config.py` checks PyYAML parsing, OmegaConf interpolation,
the exact difference set, original-file hash, model architecture and shard names
against downloaded metadata, and static component definitions/re-exports in the
pinned source archive. It verifies the original launcher propagates `N_GPUS=4`
into both the H100 allocation and `--nproc_per_node 4`.

See `7b-config-audit.json` for all component locations and the semantic diff.
Components checked: 7B builder, tokenizer builder, HF checkpointer, chat dataset,
AdamW, cosine scheduler, chunked CE loss, W&B logger, profiler and diagnostic disk
logger. Model architecture comparison allocates no model.

This is not runtime import/ABI validation. Local torchtune/Modal are not installed;
the author's image leaves torch/torchvision/torchao versions unpinned. The smoke
image includes a CPU import preflight before GPU allocation, but it has not been
built. Original dependency versions have not been recovered.

## Actual token and optimizer-step counts

`scripts/validate_torchtune_data.py --census-report
docs/replication/7b-token-census.json` executes the pinned tokenizer, chat dataset,
SFT dataset and packer definitions in isolation. It uses the installed CPU
PyTorch sampler (2.13.0); it does not instantiate a model.

| Measurement | Count |
| --- | ---: |
| Trajectories | 491 |
| Full tokens before truncation | 9,121,532 |
| Trajectories exceeding 32768 tokens | 47 |
| Tokens removed by tokenizer truncation | 599,926 |
| Tokens retained across all unique trajectories | 8,521,606 |
| Packed examples | 343 |
| Padded positions across unique packs | 11,239,424 |
| Padding positions | 2,717,818 |
| Supervised next-token targets across unique packs | 1,202,001 |

The tokenizer truncates first. The packer greedily combines consecutive samples
without splitting a sample between packs; packs are padded to 32768. It does not
shuffle the raw trajectories before packing. This produces 343 packs, rather than
the arithmetic minimum obtained by dividing retained tokens by context length.

The recipe uses `DistributedSampler(..., seed=0)` and `set_epoch(epoch)` even
though the general training seed is 42. It pads the sampler to 344 presentations:
ceil(343 / 4) = 86 per rank. Local batch 2 gives 43 steps; `drop_last=True` drops
nothing because 86 is divisible by 2. One pack is repeated each epoch.

| Five-epoch total | Count |
| --- | ---: |
| Optimizer steps | 215 |
| Pack presentations | 1,720 |
| Input positions, including padding | 56,360,960 |
| Nonpadding tokens presented | 42,729,862 |
| Supervised next-token targets | 6,030,471 |

The repeated pack varies by epoch; the JSON records each epoch. The exact
nonpadding/target totals depend on reproducing the sampler's permutations. Step
and padded-position totals follow from pack count and batch allocation. No rows
were discarded or rewritten. Five warmup steps occupy 5/215 of this baseline.

## Proposed paid diagnostic — not executed

After separate approval and input staging, from the project root:

```bash
modal run scripts/smoke_torchtune_7b.py \
  --config configs/replication/openhands-qwen25-coder-7b-smoke.yaml
```

Prerequisites: Modal CLI/authentication, existing `dataset` and `llm-weights`
volumes, all four base-model shards, config.json, vocabulary/merges and the
unchanged JSONL staged at the baseline paths. Staging weights has not been
authorized or performed. This command is not ready to run before those steps.

The separate diagnostic YAML changes only experiment name/output identity,
epochs (1), max steps (10), and logger (local DiskLogger instead of W&B).
It retains 32k context, local batch 2, four GPUs, optimizer-in-backward, BF16,
compilation and activation checkpointing. Its cosine horizon is 10 steps, so its
updates are diagnostic and must never be presented as baseline training.

The wrapper uses the authors' dependency list and original `tune run` recipe
command. Infrastructure differences: modern Modal GPU syntax, explicit resource
limits, no authors' private secrets, no automatic retries, one container, an
internal 780-second subprocess deadline, 900-second function timeout,
60-second startup allowance and two-second scale-down window. CPU limit is eight
physical cores; host RAM request is 128 GiB with a hard 192 GiB limit. No CPU or
GPU execution of this wrapper has occurred; only Python syntax was checked.

Outputs include console.log, one-second nvidia-smi samples for all four GPUs,
DiskLogger metrics and elapsed time. Recipe throughput is supervised tokens/sec/
GPU, not total padded input positions/sec. Evaluate steady steps after compilation;
if ten steps do not finish before the deadline, report the timeout rather than
extending or retrying automatically. Rank-zero allocator peaks are supplemented
by device-wide nvidia-smi samples. Epoch-end checkpointing remains enabled and is
inside the time limit. Diagnostic artifacts use a separate output directory.

At the inspected Modal rates (2026-10-24), four H100s cost $3.9492 for 900 seconds.
Allowing 962 seconds for GPU/startup/scale-down plus eight CPU cores and the
192 GiB RAM ceiling gives about $4.73 for one allocation. Reserve **approximately
$6 for the diagnostic allocation**, not a guaranteed platform spending cap.
CPU image-build work, persistent volume retention and separately approved staging
are additional; preemption/re-execution can also invalidate a single-attempt
estimate. Do not interpret this estimate as authorization to retry.

Sources: https://modal.com/pricing,
https://modal.com/docs/guide/resources,
https://modal.com/docs/guide/timeouts.

No full run is authorized. Wait for explicit approval before any billed work.
