# Free Colab T4 diagnostic

Prepared 2026-10-24. **The user completed the Colab T4 diagnostic successfully.**
The saved reports in [colab-smoke-reports.zip](../../colab-smoke-reports.zip)
were inspected locally and confirm two real optimizer updates and checkpoint
saving. No paid compute was launched. This result is a 0.5B FP32 diagnostic,
not a replication of the 7B experiment.

## Recorded result

Archive SHA256:
`5866f6c69f20306aacd07d0d1014ed0e9e486c178df072bba2de651f04af53f7`.
The ZIP passed its CRC integrity check; its config matches the repository's
diagnostic YAML exactly. Preflight, data-check, training reports and console/log
files are present. Model weights and the saved checkpoint are not in the archive;
checkpoint saving is evidenced by the runner's assertion and console log.

| Measurement | Observed result |
| --- | --- |
| Status | `PASS_TWO_REAL_OPTIMIZER_STEPS` |
| Model | 494,032,768 trainable parameters |
| GPU / precision | Tesla T4 / FP32 |
| Optimizer steps | 2 |
| Supervised targets | 138 and 82 |
| Losses | 1.2691192627 and 1.5907298326 |
| Gradient L2 norms | 29.0394368406 and 50.8281029572 |
| Finite, nonzero gradient tensors | All 290 on each step |
| Changed parameter probes | All 290 tensors on each step |
| Peak allocated CUDA memory | 6,360,521,728 bytes (5.92 GiB) |
| Peak reserved CUDA memory | 10,982,785,024 bytes (10.23 GiB) |
| Training and checkpoint save | 17.77 seconds |
| Full runner elapsed time | 26.14 seconds |
| Saved diagnostic checkpoint | 1.84 GiB, as reported by torchtune |

Both finite losses are from different examples; their increase is not a failure.
Timing includes validation hooks and checkpoint saving and is not production
throughput. The CPU packer also passed, producing two packs; packed GPU attention
was not tested. All previously listed 7B/distributed/BF16 limitations still apply.

Verified runtime versions: Python 3.11.11, Torch 2.5.1+cu121, torchvision
0.20.1+cu121, torchao 0.6.1, datasets 3.2.0, huggingface-hub 0.27.1,
safetensors 0.4.5, numpy 1.26.4, pyarrow 18.1.0, omegaconf 2.3.0 and Triton 3.1.0.
The complete dependency freeze is embedded in reports/training.json in the ZIP.
Recipe SHA256:
`cccdccee940cc8dd9211babe70c3ad60c2c2e3de37bca95e56db71a48cde7d59`.

## Files and first action

- `notebooks/colab_t4_torchtune_smoke.ipynb`: self-contained notebook.
- `configs/diagnostics/colab-qwen25-coder-05b-fp32.yaml`: separate diagnostic config.
- `configs/diagnostics/colab-requirements.txt`: candidate compatibility set.
- `scripts/colab_smoke_torchtune.py`: assertions/hooks around the original recipe.

Upload the notebook through Colab's File > Upload notebook. Select Runtime >
Change runtime type > T4 GPU, using the free hosted tier. Run Step 1 only and
share its output. Do not buy compute units or use Run all. No AWS or Modal service
is invoked by this notebook. Free T4 availability is not guaranteed.

## Recipe and precision choice

Both pinned full-finetune recipes reject FP16. Their implemented modes are full
FP32 and BF16, not FP16 mixed precision with gradient scaling. The T4 lacks native
BF16 support, so this diagnostic uses FP32. No automatic precision fallback occurs.

Use the actual `FullFinetuneRecipeSingleDevice` from
`recipes/full_finetune_single_device.py` at commit
`c2c6f4a5236ba69a8c87dcb1f23ad65daf6e75de`. It supports one CUDA device without
launching distributed ranks. Its setup, forward/loss, backward, optimizer loop,
scheduler and final checkpoint save are executed unchanged. The runner imports
the source file directly; it does not reimplement or subclass the training loop.

## Explicit diagnostic deviations

| Setting | T4 diagnostic | 7B proposal |
| --- | --- | --- |
| Model | Qwen2.5-Coder-0.5B-Instruct | Qwen2.5-Coder-7B-Instruct |
| Recipe | Single device | Four-rank distributed FSDP |
| Precision | FP32 | BF16 |
| Context | 2048 | 32768 |
| Local/global batch | 1 / 1 | 2 / 8 |
| Data | Read-only `train[1:3]` slice | All 491 trajectories |
| Packing | Off during GPU training; separate real CPU packer check | On |
| Compilation | Off | On |
| Optimizer-in-backward | Off; inspect normalized gradients before ordinary step | On |
| Epochs/steps | One epoch, two steps | Five epochs, 215 steps |
| Warmup | Zero, ensuring a positive first-step LR | Five steps |
| Logging | DiskLogger plus explicit assertion reports | W&B |

AdamW/fused setting, learning rate 1e-4, weight decay 0.01, Qwen tokenizer,
assistant-only masking, chunked cross-entropy, activation checkpointing and full
parameter training are retained. No quantization or LoRA is introduced.

Disabling compilation alone does not disable packed FlexAttention in this source;
the packed path compiles that kernel separately. Thus this first T4 FP32 diagnostic
uses unpacked batches and standard attention. It does not establish whether the
packed compiled CUDA path is supported on T4. No silent fallback is implemented.

In the validated dataset, row 0's first assistant header is around token 2716;
truncating to 2048 leaves no supervised targets. Rows 1 and 2 retain assistant
targets, based on the inspected tokenizer. The notebook verifies this with the
actual 0.5B tokenizer and stops if either row has zero targets. Original system
prompts and message contents are retained; no trajectory file is rewritten.

## Dependencies and downloads

Colab's current base Python may not support historical Torch wheels. A small uv
bootstrap creates a separate managed Python 3.11 virtual environment. Torch 2.5.1
and torchvision 0.20.1 are installed from the official CUDA 12.1 wheel index; the
remaining versions include torchao 0.6.1 and datasets 3.2.0. This combination
passed the recorded T4 FP32 test; it is not the recovered authors' environment
and has not been validated for the 7B distributed run. Stop on errors instead
of upgrading or changing training settings.

The notebook records pip check/freeze, package versions, driver/GPU details and
the source commit. The pinned source is imported through PYTHONPATH after all
declared dependencies are installed. No modification of Colab's existing Torch
or notebook-kernel restart is needed. The uv bootstrap itself is installed in the
notebook interpreter, while the training packages stay in the isolated environment.

The small model revision is `ea3f2471cf1b1f0db85067f1ef93848e38e88c25`. The official
metadata lists 494,032,768 BF16 parameters in a single `model.safetensors` file
(approximately 0.99 GB). Its architecture matches pinned `qwen2_5_0_5b`: hidden size
896, 24 layers, 14 heads, two KV heads, intermediate size 4864, vocabulary 151936,
and tied embeddings. Metadata was inspected without downloading the weights.

Upload the existing ~32 MiB `openhands_sft.jsonl`; its expected SHA256 is
`ba4c2b791a3a4f858edd41e0ee06fec686b7a35b7eccde892acc962169ea6254`.
The notebook verifies the hash before training and the runner checks it afterward.
The 7B YAML's SHA256 remains
`bed950edbdf014c4f52960c55a5797b4999969c438a684de6275e29e5372afc8`.

Allow at least 15 GiB free Colab disk for the Python/CUDA dependencies, source,
~1 GB base checkpoint, ~2 GB FP32 diagnostic checkpoint and temporary files. GPU
parameters, gradients and two Adam moments occupy about 7.36 GiB before activations,
outputs and buffers. The actual small-context run fit, with the measured peaks
recorded above; these figures do not predict 7B/32k memory requirements.

## Assertions and evidence

Before downloading weights, import every configured component and the full recipe
in the isolated environment. Before training, check both examples have targets and
exercise the original packer on CPU. During the original recipe's execution:

- Loss forward hook asserts each scalar is finite.
- AdamW pre-step hook checks every trainable parameter has finite gradients,
  with at least one nonzero gradient, after the recipe's normalization.
- Post-step hook checks finite parameters and Adam moments, expected Adam step
  counters, and changed values in small parameter probes on each update.
- Require exactly two optimizer steps and a saved safetensors checkpoint.

Two different examples need not have decreasing losses. Probe changes establish
actual updates without copying the full model. Reports include peak allocated and
reserved CUDA memory, per-step losses/gradient norms, versions and tracebacks.
Timing includes instrumentation and checkpoint saving and is not an AWS throughput
estimate. A failed installation remains in installation.log and notebook output.

Download the small report ZIP from the final notebook cell. It excludes checkpoints
and training data. On failure, share the relevant log/report before rerunning.

## Still requires the later GPU experiment

This checks the same pinned implementation's core full-parameter data/model/loss/
backward/AdamW/checkpoint path using real SWE-Gym messages. It does not validate
7B checkpoint loading, four-rank NCCL/FSDP, BF16 optimizer state, optimizer-in-
backward hooks, compiled 32k packed attention, production memory/throughput, the
full 215-step schedule, Modal infrastructure or OpenHands evaluation.

Sources:
https://pytorch.org/get-started/previous-versions/
https://research.google.com/colaboratory/faq.html
https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct
https://github.com/pytorch/torchtune/tree/c2c6f4a5236ba69a8c87dcb1f23ad65daf6e75de
