# AWS evaluation and Delta training smoke tests

Run commands from the repository root. These workflows are implemented and
covered by local tests. **The first live AWS smoke failed the agent-format gate;
a complete protocol-v2 retry and Delta smoke remain pending.**
Plan commands do not start runtimes, make model calls, submit jobs, or load weights.
There are no EC2 start/stop/terminate calls in these scripts.

The current training export uses all 469 retained trajectories with no validation
holdout. Its paths and commands are unchanged. Before Delta training, transfer
the current complete `data/role_split_v3/` directory and the three R4/R5 YAML
configs. Earlier AWS setup/image-preparation commands remain valid: the issue-ID
set and evaluation issues did not change for the holdout removal. Existing
AWS preparation receipts retain their original source hashes as historical
evidence; no rebuild is required just because partition assignments changed.

Use this order: AWS R3 smoke → full R3 evaluation → Delta training smoke → final
one-epoch R4/R5 training → AWS R4/R5 smokes → full R4/R5 evaluation. R3 evaluation
can continue while Delta work runs. These launchers implement the smoke gates;
they do not submit a full evaluation or final training automatically.

## AWS: freeze inputs and prepare the host

Use the OpenHands Poetry environment at commit
`e644a2ca45c3623b27a7e6c169e3d479f0a87fbc`. Its installed SWE-bench fork must match
`e440817248cf29bee71ca9ab3c3a762177ab8f7c`; the launcher checks installation
provenance. Keep the existing model-serving environment separate. The API key is
read from `VLLM_API_KEY`, defaulting to the existing `local-only-key`.

Required local artifacts:

- Canonical `data/role_split_v3/`, including protocol, trajectories and original
  base system prompt, plus the pinned Qwen tokenizer JSON used in the token audit.
- A full local SWE-bench Verified test JSONL export, including reference patch,
  test patch, FAIL_TO_PASS and PASS_TO_PASS metadata. Preserve the dataset revision.
  This file is used only by the grader, never passed to the model.
- Three prepared OpenHands runtime images, the official grading instance images,
  and their official base/environment images. Keep their tags available throughout
  the smoke. The fresh-host launcher below prepares official images and layers
  OpenHands on those same repository environments; record any repairs separately.
- A running vLLM endpoint on the pinned backbone. Preserve its startup command and
  log; model names alone cannot prove the actual weights/revision being served.

For a fresh local dataset export, run in an environment with `datasets` installed:

```bash
mkdir -p data/evaluation
python3 - <<'PY'
from pathlib import Path
from datasets import load_dataset
path = Path('data/evaluation/verified-test.jsonl')
if path.exists():
    raise SystemExit('Preserve the existing dataset export')
load_dataset(
    'princeton-nlp/SWE-bench_Verified', split='test',
    revision='c104f840cc67f8b6eec6f759ebc8b2693d585d4a',
).to_json(str(path))
PY
```

Copy `configs/evaluation/roles/smoke-images.example.json` to
`data/evaluation/smoke-images.json` and replace every runtime placeholder with its
actual prepared image tag. The three example issues are the previous Django
pilot issues and do not occur in the current canonical role trajectory source.
The preparer independently checks overlap against the supplied source. Use the
same manifest for all three experimental arms.

```bash
python3 scripts/prepare_role_smoke.py \
  --dataset-jsonl data/evaluation/verified-test.jsonl \
  --images data/evaluation/smoke-images.json \
  --training-trajectories data/role_split_v3/trajectories.jsonl \
  --ids django__django-15731 django__django-15732 django__django-15741 \
  --output data/evaluation/role-smoke
```

The manifest stores only public task fields plus image names, dataset/source
hashes and the local grading-dataset path. Private references remain outside
agent tasks. Move/update the dataset path when moving the manifest between hosts;
freeze the resulting manifest again before running. All output paths must be new.

## AWS: prepare images on the fresh host

After running the compatibility bootstrap bundle at `data/aws_role_setup/`, use
its installed OpenHands environment. The bundle contains hash-verified helpers
from the earlier evaluation branch (`source.json` records that commit). Keep
vLLM stopped during preparation.

```bash
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$HOME/work/hf_cache"
OH_PYTHON=$(cd replication/OpenHands && poetry env info --executable)
"$OH_PYTHON" -u scripts/prepare_role_smoke_host.py \
  --output outputs/aws-role-prep-01 --execute
```

Without `--execute`, it prints a plan only. Execution fetches the pinned Verified
rows, rejects overlap with the canonical role trajectory source, prepares
base/environment/instance images with the pinned official harness, and builds the
OpenHands compatibility layer on each official instance image. It starts no
model and runs no inference. Repository dependencies are reused by the agent and
grader. Repeated attempts can reuse completed Docker images, but require a fresh
evidence directory. Detailed native build logs are under
`replication/OpenHands/logs/build_images/`. Success writes
`outputs/aws-role-prep-01/manifest.json`; use that manifest directly in the smoke
command instead of the manually prepared example manifest.

## AWS: run the smoke

As of 2026-11-29, new R3 episodes use the same live loop detector as R4/R5,
including repeated controller errors and reset at the accepted handoff. Keep
the original R3 smokes/results and their post-hoc audit unchanged; use a fresh
output such as `outputs/aws-R3-smoke-loop-01` and a new full experiment directory.
The shared limit remains 30 model turns total. See `django230_role_batch.md` for
the rerun commands and frozen-plan requirements.

Activate the pinned OpenHands environment first. Or select its Python explicitly:

```bash
OH_PYTHON=$(cd replication/OpenHands && poetry env info --executable)
"$OH_PYTHON" scripts/smoke_role_eval.py \
  --manifest data/evaluation/role-smoke/manifest.json \
  --config configs/evaluation/roles/R3.json \
  --output outputs/aws-R3-smoke-01
```

The command above prints a plan. Add `--execute` to run on AWS. Run it inside
`tmux` to keep the driver alive after disconnecting; it does not manage host
billing or shutdown.

Execution checks the protocol/system hashes, adapter provenance (for R4/R5),
endpoint model names, and existing image identities. It then:

1. Grades the reference patch and an unrelated nonempty patch on **each** issue.
   Every reference must resolve, every unrelated patch must remain unresolved,
   expected test IDs must be represented, and patches must apply. Any failure
   stops before agent inference.
2. Sends a synthetic near-limit prompt to every distinct active model route with
   the unchanged context/output settings. API-reported prompt usage must approach
   the budget and fit with the output allowance. This exercises long prefill plus
   a response under the configured output allowance. A response can stop early;
   inspect the reported token usage to see how much decoding was exercised.
3. Runs all three real-model episodes with the common controller and one runtime
   per episode. Saves trajectories and patch predictions; grades every nonempty
   patch in the clean official harness. Empty patches remain explicit failures
   of this smoke gate rather than being treated as grading successes.
4. Checks image identities remained unchanged and writes `summary.json`.

The grading interface/report paths follow the
[pinned official fork](https://github.com/SWE-Gym/SWE-Bench-Fork/blob/e440817248cf29bee71ca9ab3c3a762177ab8f7c/swebench/harness/run_evaluation.py).
All grading uses a fresh output directory and single-worker official invocation.
Existing base/environment/instance images are required to avoid silent cold
builds during the timing smoke.

A PASS requires all controls, the context probe, exactly one handoff per episode,
no infrastructure/source-edit violation, nonempty extracted patches, complete
grading reports, and unchanged image identities. Coder turn-limit termination
is allowed under the fixed budget. Model-generated patches can be unresolved;
that is model performance rather than a harness failure. A smoke failure is a
reason to inspect the evidence, not to change prompts or increase budgets until
three issues happen to resolve.

Evidence under the output directory includes:

- `summary.json`: overall gate, controls, per-issue verdicts, turn/token counts,
  inference wall time, grading wall time, preflight time, and image identities.
- `context-probe/`: request, response/usage, timing and GPU samples.
- `episodes/<id>/infer/`: full controller result, patch and prediction JSONL.
- `episodes/<id>/launcher/`: launch command, runtime process log and GPU samples.
- `episodes/<id>/grade/` and `controls/`: private grading inputs, reports and logs.

GPU CSV samples are host-wide memory/utilization, not exact per-process peaks or
billable allocated GPU-hours. Runtime setup/exit overhead is estimated as launcher
wall time minus controller wall time. Sampling can miss short memory spikes;
longer real episodes are still needed to characterize sustained inference.
Back up the entire output directory, including failed attempts, before shutdown.

For R4/R5, first install the **final trained** adapters under the paths in their
run configs and serve the matching adapter aliases. Repeat with `R4.json` and
`R5.json`, the same manifest, and fresh output paths. R5 checks both active routes.
Smoke-trained adapters are deliberately rejected by evaluation provenance checks.

## Delta: training smoke

Use a CUDA training environment containing the same project training dependencies
as R2 (`torch`, `transformers`, `peft`, `bitsandbytes`, `PyYAML`), with versions
recorded for reproducibility. Copy the canonical dataset and a local snapshot of
backbone/tokenizer revision `c03e6d358207e414f1eca0bb1891e29f1db0e242` to Delta.
No model downloads occur in this workflow. Run a single-GPU allocation and keep
logs with the scheduler job ID and assigned GPU type.

Plan locally or on a login node:

```bash
python3 scripts/smoke_role_training.py \
  --local-model-path /ABSOLUTE/PATH/TO/PINNED/MODEL \
  --output outputs/delta-role-smoke-01
```

On a GPU compute node, add `--execute`. The driver launches isolated sequential
workers for R4-shared, R5-navigator and R5-coder, releasing each model between jobs.
Use `--jobs R4-shared` to test just that job. Each job selects the shortest, median
and longest actual-tokenizer training windows, repeats them for 10 microbatches,
and retains the real 32K policy, accumulation of 8, checkpointing and role masks.
The longest must reach 90% of the configured context limit. Two optimizer updates
exercise a full and a final partial accumulation group.

Each worker checks that adapter parameters change, all three role losses are
finite, saving succeeds, and loading that saved adapter reproduces deterministic
prefix logits. It records per-microbatch forward/backward/logging timings,
training-loop wall time, model-load time, CUDA allocated/reserved memory peaks,
and a rough token-scaled full-epoch estimate. The estimate is specific to that
GPU/software stack; attention cost and the real length distribution limit its
accuracy. An OOM or failed worker saves an error summary and stops subsequent jobs.

To submit through Slurm, activate the environment and use your actual Delta
allocation account and GPU partition:

```bash
export LOCAL_MODEL_PATH=/ABSOLUTE/PATH/TO/PINNED/MODEL
export DELTA_PYTHON=/ABSOLUTE/PATH/TO/ENV/bin/python
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION \
  scripts/slurm/role_training_smoke.sbatch
```

The template requests one GPU and four hours. Adjust scheduler resources to your
allocation; the script does not choose an account, partition or GPU model for you.
Inspect `role-training-smoke-<jobid>.log` and
`outputs/delta-role-smoke-<jobid>/summary.json`. Record scheduler allocated GPU-hours
separately from training-loop time. Completed worker evidence survives a scheduler
time limit, but an interrupted parent may not produce a final summary.

After PASS, start all final jobs from the original backbone with the existing
`configs/lora/R4-shared.yaml`, `R5-navigator.yaml`, and `R5-coder.yaml`. Preserve
those fresh output directories and the complete training logs. **Never resume
from smoke weights.** Their provenance has `trained: false, smoke_only: true`
and is ineligible for final evaluation. No full training or cloud evaluation is
automatically launched after a smoke passes.

## First live AWS smoke and protocol-v2 retry

`outputs/aws-R3-smoke-01` passed all six reference/unrelated grading controls and
used 28,533 prompt + 4,096 completion tokens in the capacity probe (32,629 total).
All three agent episodes nevertheless hit 30 turns with malformed parameter tags,
zero handoffs and empty patches. No model-generated patch was graded; unchanged
images and controls do not establish a successful navigator-to-coder episode.

Protocol v2 adds a generic worked two-phase tool example to the common system
prompt for training and evaluation. A single live request then emitted a valid
editor view call; that diagnostic executed no tools and is not an end-to-end pass.
Before retrying, transfer the updated `src/`, `scripts/`, `configs/` and complete
`data/role_split_v3/` from the laptop. Keep vLLM and existing images; they need no
rebuild. Reuse the preparation manifest but choose a fresh smoke output such as
`outputs/aws-R3-smoke-02`. The protocol/config hashes and controller source hashes
are recorded with the retry. Do not begin full R3 evaluation until it passes.
The launcher now prints stage progress and reports failed gate conditions in
`failure_reasons`, separately from infrastructure exceptions in `errors`.

The protocol-v2 smoke (`aws-R3-smoke-02`) also failed: initial views executed, but
later malformed opening tags caused repetition until the turn limit. A common
`xml-parameter-tags-v1` parser extension now handles only unambiguous spellings,
with raw-response and repair evidence preserved. An isolated one-issue pilot is
used to check this change before asking for another three-issue smoke. Prior
attempts remain diagnostic results. Do not report malformed-call repairs as
unassisted correct-format model responses or replace the original failed records.

## Live real-runtime control result

The isolated parser pilot (`outputs/R3-parser-pilot-01`) used one parameter-tag
repair, executed real tools, and consumed its 30 turns on reproduction/setup
errors without a handoff. It generated scratch-file changes; it did not solve the
issue or demonstrate successful model-led navigator-to-coder behavior.

`outputs/role-runtime-control-01` subsequently passed the real-Docker scripted
check: numbered source inspection, accepted handoff, coder comment insertion,
syntax validation, patch extraction, and official negative grading (`unresolved`
as expected). It made zero model requests and **is not an R3 model score**. This
isolates integration correctness from the base model's observed protocol/task
failures; a baseline is allowed to perform poorly. Do not keep tuning the prompt
against these three issues until they resolve, or relabel the two failed smokes
as successful model episodes. Freeze one parser/protocol for all final runs.

Reproduce that independent integration control with the pinned OpenHands Python:

```bash
"$OH_PYTHON" -u scripts/validate_role_runtime.py \
  --manifest outputs/aws-role-prep-01/manifest.json \
  --output outputs/role-runtime-control-02 --execute
```

This creates a new disposable container and harmless control patch; it is separate
from model evaluation results. Output paths must remain fresh.

The strict negative-control checker now requires every expected PASS_TO_PASS
test to remain successful for the unrelated patch (`strict-negative-p2p-v1`).
Reference controls still require resolution and all expected successes. Model
patches may fail tests and receive `unresolved` normally. Existing frozen v1
runs must be re-audited into a new version using the `fork-controls` workflow in
[the batch runbook](django230_role_batch.md), rather than bypassing source hashes.
