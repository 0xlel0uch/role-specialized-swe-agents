# Preparing the 500-issue B0/B1 evaluation

The selected run evaluates **all 500 Verified test issues for B0 and the same
500 for B1**, using the existing repository settings. The user selected the existing repo settings on November 12, 2026,
then reduced the agent limit to 30 turns on November 13, 2026. The resolved protocol is
[`verified500.prebuilt-30turns.json`](../../configs/evaluation/verified500.prebuilt-30turns.json).
No historical-protocol investigation is required to use this configuration.

It retains CodeAct 2.2, the pinned author fork and harness, vLLM 0.8.5, the existing
model/tokenizer revisions, temperature 0, top-p 1, 30 turns, 32K context and local
Docker with runtime v3. `max_output_tokens` stays unset in the LLM configuration,
so the pinned scaffold resolves its existing default. The text-tool stop sequence
is `</function`; the server continues to use `--generation-config vllm`.
Runtime compatibility repairs are retained. Grading now reuses the unmodified
prebuilt repository image, after per-issue reference/negative controls. The
pandas repair for the separately rebuilt Matplotlib image is not applied.

Historical differences remain documented in
[500-issue-eval-readiness.md](500-issue-eval-readiness.md) for reference. This run
uses the repo configuration; exact equivalence to the paper is not asserted.
Nothing in local preparation launches an instance or starts a paid evaluation.

## 1. Frozen task set and protocol

The public manifest is
[`verified500.dataset.json`](../../experiments/manifests/verified500.dataset.json),
with the same sorted IDs in
[`verified500.dataset.txt`](../../experiments/manifests/verified500.dataset.txt).
It contains exactly 500 unique Verified test instances at dataset revision
`c104f840cc67f8b6eec6f759ebc8b2693d585d4a`. Each entry records the repository,
base commit, version and a hash of the entire dataset row. Reference patches and
test text are excluded from this public manifest. This pins the benchmark as
downloaded during preparation; it is not evidence of the paper's dataset revision.

The selected protocol, all 500 rows and execution-source hashes are frozen in
[`experiments/verified500-prebuilt-30turns`](../../experiments/verified500-prebuilt-30turns/experiment.json).
Inspect it locally without cloud operations:

```bash
python3 scripts/eval_batch.py plan --experiment experiments/verified500-prebuilt-30turns
```

The earlier draft, separate-build plans and 100-turn prebuilt plan are retained as history;
their execution-source snapshots differ from the current code. Use the new
prebuilt plan with this runner. If execution code
changes, create a new experiment directory using the selected repo protocol:

```bash
python3 scripts/eval_batch.py freeze \
  --protocol configs/evaluation/verified500.prebuilt-30turns.json \
  --dataset-lock experiments/manifests/verified500.dataset.json \
  --out experiments/verified500-prebuilt-30turns-v2
```

The freeze command reads the small public dataset, verifies all row hashes, and
refuses to overwrite an experiment. A draft can be frozen for inspection, but
execution remains blocked. An existing JSONL export can be supplied with
`--dataset-jsonl`; it must match the same lock. This is separate from model data.
Execution rechecks source hashes and enforces the dataset revision in upstream
rollout, converter, control and harness entrypoints.

Both arms retain the full denominator of 500. No failed task is replaced or
dropped. No custom LoRA adapter is used.

The 30-turn limit applies to each agent episode for both arms. Hitting it still
produces an attempt whose saved patch is graded; it is not removed from the
denominator. It does not shorten environment preparation or grading time. Keep
30-turn results separate from earlier 100-turn runs; savings depend on how many
episodes would otherwise exceed 30 turns.

## 2. Host preparation and environment gates

The following commands are **future host operations**, after an instance launch. Run from the project root on Linux. Set paths
to match the new host; the old Spot instance was terminated.

```bash
EXPERIMENT="$PWD/experiments/verified500-prebuilt-30turns"
OPENHANDS="$PWD/external/OpenHands"

# Inspect without running Docker, inference or controls:
python3 scripts/eval_batch.py preflight \
  --experiment "$EXPERIMENT" --checkout "$OPENHANDS"

# Explicitly build/check the declared control environments and run both controls:
python3 scripts/eval_batch.py preflight \
  --experiment "$EXPERIMENT" --checkout "$OPENHANDS" --execute
```

The checkout must be at the frozen commit with clean tracked source, and its
Poetry environment must have the harness installed from the frozen Git commit
(verified through installed package provenance). Install/setup scripts remain
under `scripts/aws_eval/`; do not assume the terminated instance's environments
or Docker cache still exist. Complete the existing host/Docker isolation checks.

Preflight pulls each declared control task's prebuilt repository image, requires
the exact starting commit, and runs reference/negative controls directly in fresh
containers from that image. Image builds are forbidden in this grading path.
The OpenHands runtime is still prepared for agent rollouts. No model is called.
A changed image ID or control file invalidates the evidence.

The same compatibility controls are required during preparation for **every new
issue**, not just the two global preflight tasks. Both B0 and B1 reuse the same
passing controls and source image ID. If the source image is absent, preparation
pulls it. If its controls fail, preparation pauses before runtime building or
inference; it does not silently rebuild or repair the image. Successful controls
are cached if runtime preparation must be retried.

These controls add CPU test runs: one reference and one unrelated patch per
issue, before the two models' actual patches are graded. Their time is recorded
separately from model episodes. The official evaluation script can still perform
an editable repository installation inside a disposable container; this change
avoids the separate dependency/image build, not all installation or test time.

For inference, launch the selected serving stack separately in tmux. The current
vLLM adapter requires both `--server-python` and the live `vllm serve` parent PID
as `--server-pid`. It verifies the process's model/tokenizer revisions, served
name, context length, dtype and generation-config flags, the installed engine
version, endpoint alias, LLM configuration, and scaffold stop sequences. It
records only selected settings, excluding the server API key. The audit applies
to this launch format; other engines need their own validation. Complete a
bounded final-stack pilot before treating these checks as live-validated.

## 3. Paired chunks, durable state and recovery

The selected configuration uses five issues per chunk, 100 chunks, serial execution. Chunk IDs
are zero-based and deterministic in the sorted manifest. Run both arms on the
same chunk before advancing. This lets the same prepared images serve both
arms while bounding retained task images. It requires model switches; include
reload time in operational planning. Adjust chunk size in a new frozen plan
only after measuring disk needs.

Every command defaults to inspection unless `--execute` is supplied. Example
for the first B0 chunk, once the model endpoint is ready:

```bash
python3 scripts/eval_batch.py run \
  --experiment "$EXPERIMENT" --checkout "$OPENHANDS" \
  --arm B0 --chunk 0 \
  --server-python "$WORK/venv-vllm/bin/python" --server-pid ACTUAL_SERVER_PID \
  --max-seconds 7200 --max-dollars 3 --dollars-per-hour ACTUAL_INSTANCE_RATE
```

Replace both uppercase placeholders with real values, then add `--execute` to
run. The limits above are examples, not a budget approval. After B0, switch the
server to B1, smoke-check it, and run the same chunk with `--arm B1`, its PID and
the same frozen experiment. A later chunk is blocked until earlier chunks have
valid outcomes for both arms. An environment or grading-review outcome blocks
advancement. A successful grade of an incorrect patch is `unresolved` and does
not block progress.

Run the batch command in its own tmux session with stdout/stderr saved to a log;
keep the server in a separate tmux session. Reconnecting SSH does not restart a
batch. A lock prevents two runners from modifying the same OpenHands checkout.

Each arm/task has atomic state for preparation, inference and grading. Attempts
have separate directories. Finished stages are checked against hashes and
skipped on resume; a fully written result can be recovered after an interrupted
state update. The runner snapshots output, patch, completions, metadata, image
receipts and grading evidence. It restores the upstream selected-task filter.

- Rerun the same command to resume. Do not change the experiment or invent a new
  run name merely to retry grading.
- Add `--retry-failed` for a failed preparation or grading stage. Saved inference
  is reused. A failed build pauses further launches; first inspect Docker for
  build processes that might still be running.
- An interrupted inference without a complete saved row requires the explicit
  `--retry-inference` flag to create another attempt. The earlier attempt remains.
- To deliberately grade a saved patch again, use the command below, then resume
  its arm/chunk with `--retry-failed`. It does not replace or regenerate inference.

```bash
python3 scripts/eval_batch.py regrade \
  --experiment "$EXPERIMENT" --checkout "$OPENHANDS" \
  --arm B1 --instance-id TASK_ID --reason 'Recorded reason for repeat grading' \
  --execute
```

An image ID change is rejected, rather than silently applied to only one arm.
If prebuilt controls fail, pause and preserve the original evidence. Any repair
or a return to the legacy separate-build path needs an explicit revised protocol
and new frozen plan. There is no automatic repair or fallback, and old grades
are not silently migrated to a different image.

## 4. Storage, stopping and reconciliation

Images are prepared on demand. The selected configuration requires 60 GiB free on the experiment,
checkout and Docker filesystems before starting another stage. It does not pull
all 500 images upfront. After both arms finish a chunk, inspect its state before
requesting cache eviction:

```bash
python3 scripts/eval_batch.py report --experiment "$EXPERIMENT"
python3 scripts/eval_batch.py cache \
  --experiment "$EXPERIMENT" --checkout "$OPENHANDS" --chunk 0

# Explicitly remove eligible runner-created tags after evidence checks:
python3 scripts/eval_batch.py cache \
  --experiment "$EXPERIMENT" --checkout "$OPENHANDS" --chunk 0 --execute
```

The cache inspection command shows scope without contacting Docker. Executed
eviction checks both arms' outcomes, preserved preparation receipts and current
image IDs. It only removes eligible runner-created tags, retains controls and
images referenced by incomplete tasks, and does not force removal or prune
volumes/containers/build caches. Pre-existing images remain owned by the
operator. A shared environment can remain protected until its dependent tasks
finish; actual disk capacity must still be measured on the final host.

Create a file named `STOP` in the experiment directory to prevent the next stage
from starting. Remove it to permit a later resume. Ctrl-C interrupts the active
local subprocess group and leaves recovery state. Per-stage and per-session
deadlines bound launches, and session reports estimate compute from the supplied
hourly rate. These are **not an AWS billing cap**: Docker daemon-side builds may
outlive a killed client, and idle serving time, reloads, storage and transfers
are outside the estimate. Inspect remaining Docker activity after an interrupted
build; the runner never deletes arbitrary containers automatically.

`report.json` always contains 1,000 task/arm rows, including pending, blocked and
environment-review outcomes, plus resolved/graded counts with denominator 500
for each arm. It does not rewrite the historical pilot `runs.jsonl`. Preserve
the whole experiment directory and relevant checkout build logs on durable
storage. State currently uses absolute artifact paths; restore to the same
paths when recovering a backup on another host.

## Validation performed locally

CPU tests exercise the full 500-row manifest, protocol/source immutability,
real subprocess dataset pinning, resume/recovery, explicit inference retry,
grade-only retry, stopping, session interruption, process timeouts, cache
ownership and changed image IDs. The integrated prebuilt controls and saved-patch
grading are also exercised locally against the cached Matplotlib pilot image.
See [prebuilt-image-compatibility.md](prebuilt-image-compatibility.md) for scope
and evidence. No AWS or model inference is launched for these checks; live
validation of agent rollouts on the final host remains a launch gate.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests -q
```
