# Modal smoke-test preapproval review

2026-10-24. No Modal image build, volume creation, remote CPU invocation, GPU
allocation or model-weight download was performed for this review.

## Census verification

The CPU census was recomputed independently into /tmp and matched the saved
7b-token-census.json byte-for-byte after JSON parsing, including each epoch.
An actual PyTorch CPU DataLoader was also exercised with 343 integer pack IDs,
four DistributedSampler ranks, seed 0, shuffle=True, local batch 2 and
drop_last=True. All five epochs had 43 batches per rank, 344 presentations and
343 distinct IDs. This independently checks the census's sampler arithmetic.

Pinned source path: tokenizer max_seq_len=32768 -> SFTDataset labels ->
chat_dataset(packed=True) -> PackedDataset(max_seq_len=32768,
split_across_pack=False, padding_idx=0) -> distributed sampler -> packed collator.
The original recipe chooses padded_collate_packed automatically when packed=True.
It stacks tokens/labels and adds an attention mask; it does not change counts.
The causal shift drops label position zero and appends -100. The census counts
labels[1:], matching that shift. Padding and masked EOS do not contribute targets.

The tokenizer retains the prefix, forces a final EOS, masks that last token and
can cut inside a message. It does not discard the 47 overlength trajectories.
Packing occurs once in original row order, before sampler shuffling. Whole samples
are bumped to the next pack when they do not fit; no best-fit rearrangement occurs.

343 packs -> 344 presentations per epoch -> 43 steps -> 215 steps over five epochs.
56,360,960 input positions include padding; 42,729,862 are nonpadding tokens and
6,030,471 are supervised targets under the installed PyTorch 2.13.0 permutations.
The latter two totals must be reconfirmed under the eventual GPU image's PyTorch.

The CPU check does not execute the model, CUDA attention mask/kernels, distributed
collectives or the full imported recipe. Full runtime compatibility is unproven.

## Required staging

Local client: authenticated Modal CLI/SDK plus PyYAML. Remote image: Debian,
Python 3.12, git, torch, torchvision, torchao, wandb, and torchtune from
c2c6f4a5236ba69a8c87dcb1f23ad65daf6e75de. Its transitive dependencies include
datasets, huggingface_hub[hf_transfer], safetensors, kagglehub, sentencepiece,
tiktoken, blobfile>=2, numpy, tqdm, omegaconf, psutil, Pillow>=9.4.0, regex and
PyYAML. These must be resolved, import-tested, and recorded in a dependency freeze.
The original authors did not pin all versions. A successful resolution today is
not proof of their original environment.

Volume llm-weights, mounted at /llm-weights, must contain:

```text
Qwen/Qwen2.5-Coder-7B-Instruct/
  model-00001-of-00004.safetensors
  model-00002-of-00004.safetensors
  model-00003-of-00004.safetensors
  model-00004-of-00004.safetensors
  config.json
  vocab.json
  merges.txt
```

Download only the original base model at HF revision
c03e6d358207e414f1eca0bb1891e29f1db0e242. Shards occupy approximately 14.19 GiB.
Also retain model.safetensors.index.json, tokenizer.json, tokenizer_config.json,
generation_config.json and LICENSE for verification/provenance; these are small.
The runtime checkpointer uses the explicitly named shards and config.json.

Volume dataset, mounted at /dataset, must contain
my_datasets/openhands_sft.jsonl: the existing approximately 32 MiB export, SHA256
ba4c2b791a3a4f858edd41e0ee06fec686b7a35b7eccde892acc962169ea6254.
The saved Arrow dataset copy is not needed. No re-export or new trajectory pull.

Use a CPU-only remote download into the volume to avoid a 15 GB laptop download.
Before allocating GPUs, a CPU-only check must verify revision, shard sizes/hashes,
safetensors headers, configuration, dataset hash and census, runtime imports and
the absent diagnostic output directory. Volumes must be committed before GPU use.
The current launcher's missing-file check runs inside a billed GPU container; it
is a final assertion, not a replacement for this CPU staging check.

Smoke logging uses DiskLogger, so it needs neither W&B authentication nor the
authors' private Modal secrets. The public base model needs no gated-model token.
No OpenHands, Docker task images, SGLang, LoRA or optimizer-resume files are needed.

## Cost envelope, before account-specific credits

Public prices checked 2026-10-24. Assumptions: Starter plan, no region premium,
one successful image build/download/preflight and one GPU attempt.

| Item | Planning estimate |
| --- | ---: |
| Local CLI preparation | $0 cloud compute |
| CPU image build + staging + CPU preflight | $0.10–$1.00 allowance |
| Four-H100 diagnostic, capped CPU/RAM, startup allowance | approximately $4.73; reserve $6 |
| 32 GiB retained 7 days, if outside free volume allowance | approximately $0.67 |
| Incoming HF download; small log retrieval within allowances | $0 |
| Planned total envelope | approximately $5–$8; reserve $10 |

CPU allowance is an estimate rather than measured duration: for example a
30-minute build at eight cores/32 GiB costs about $0.32, a 30-minute download at
two cores/8 GiB about $0.08, and a 15-minute preflight at four cores/32 GiB about
$0.11, at standard Function resource rates. Resource/time limits must be applied
to the eventual setup jobs. Failed builds or repairs are not unlimited under this
estimate and must not automatically lead to additional paid attempts.

The smoke run saves a final model checkpoint if it completes: approximately
14.19 GiB output in addition to 14.19 GiB input. Its one final epoch does not save
the full optimizer state; 32 GiB total persistent storage is a reasonable allowance
for the planned files. Full five-epoch training requires a separate storage budget.

Modal currently advertises 1 TiB free Volume storage and $30/month Starter compute.
If available in this workspace, these may cover the experiment. Do not assume the
allowances are unused. Without free storage, 32 GiB costs $2.88/month at $0.09/GiB/mo;
seven days is about $0.67 using a 30-day month. Retention continues until deletion.
Deleting artifacts after seven days is not scheduled or authorized by this review.
No full-checkpoint export to the laptop is included; retrieve only small reports.

AWS/GCP/Azure credits cannot directly pay Modal usage. No paid plan upgrade is
needed for this proposed job. The $10 envelope is not a guaranteed platform cap:
timeouts may overshoot, and Modal can restart preempted GPU Functions even with
retries=0. GPU nonpreemptible=True is not supported. Check available workspace
budget controls, monitor the attempt, and stop on interruption or failure.

## Runtime risks and approval sequence

1. Resolve and test torch/torchvision/torchao together against the old torchtune
   commit. Private composable-FSDP APIs, DTensor/optimizer hooks, and checkpoint
   APIs may have changed. Run pip check and import the recipe/components in a
   CPU-only image; record versions before GPU allocation. Do not silently alter
   training hyperparameters to work around an environment failure.
2. Pin/record client and resolved image dependencies. Safetensors conversion and
   shard shape checks must pass; mere filenames do not validate weight integrity.
3. CUDA driver/runtime, NCCL four-rank collectives, FlexAttention/Triton/Inductor
   compilation and BF16 fused AdamW require actual GPU execution. Long compilation
   may consume the diagnostic deadline. Four-GPU memory fit is still unmeasured.
4. Dataset caches and each rank's repeated loading/packing must use writable
   locations. Verify dataset-library compatibility and CPU RAM usage in preflight.
5. Checkpoint gather/save, volume commit and startup deadlines can fail after
   training steps succeed. Inspect reports separately for setup, steps and save.

After approval covering the full envelope: verify Modal billing/access and GPU
availability; prepare a bounded CPU environment; create or reuse only the two
named volumes without overwriting unrelated content; stage pinned inputs on CPU;
verify integrity/imports/census; launch one ten-step four-H100 diagnostic; collect
logs and memory/throughput evidence; report actual cost and retained storage.
Stop before GPU launch if CPU preflight fails. Do not retry, extend time, begin
full training or run evaluation automatically. Storage cleanup is a separate action.

Sources:
https://modal.com/pricing
https://modal.com/docs/guide/resources
https://modal.com/docs/guide/model-weights
https://modal.com/docs/guide/preemption
https://modal.com/docs/guide/timeouts
