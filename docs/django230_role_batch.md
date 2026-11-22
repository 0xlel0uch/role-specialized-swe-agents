# Unattended R3/R4/R5 evaluation on the B0/B1 Django cohort

The cohort is `configs/evaluation/roles/django230.json`: exactly the ordered
`protocol.selection.instance_ids` from the completed B0/B1 experiment. The old
manifest's top-level metadata includes 500 tasks; it is not the selected cohort.
`django__django-10097` remains excluded. The other 230 IDs, including any prior
infrastructure failures, remain in the denominator. Dataset row hashes must
match the original frozen metadata before initialization succeeds.

R3/R4/R5 share the current two-phase controller, protocol-v2 prompt, parameter-tag
repair policy, 30-turn budget, and official-built grading policy with per-issue
reference and unrelated controls. They are matched to B0/B1 by issue IDs, not an
exact replication of B0/B1's scaffold or prebuilt grading environment. No pilot
model success is required: completed model failures are valid baseline outcomes.
The independently passing real-runtime scripted control verifies the integration.

## Initialize once on AWS

Transfer current `src/`, `scripts/`, `configs/` from the laptop first. Existing
canonical data, bootstrap tools, model server and prepared images can be reused.
Run from `~/role-specialized-swe-agents` in the pinned OpenHands environment:

```bash
export PATH="$HOME/.local/bin:$PATH"
OH_PYTHON="$(cd replication/OpenHands && poetry env info --executable)"
"$OH_PYTHON" scripts/run_role_batch.py init \
  --dataset-jsonl outputs/aws-role-prep-01/verified-test.jsonl
```

This creates `experiments/django230-roles-30turns-v1/` with frozen R3/R4/R5 configs,
protocol, tokenizer, public-system prompt, 230 private grading rows, source hashes,
compatibility-helper hashes, and runtime-control evidence. It checks training
issue overlap. It starts no models or episodes. Output directories are never
silently overwritten. Optional `--hourly-rate ACTUAL_RATE` records your instance
price for driver-time cost estimates; otherwise cost fields are null.

Source/config changes after initialization are refused. Use a fresh experiment
if changing the protocol, code, data or adapters' configured paths; retain old
results. Final trained adapter files are validated and hashed at R4/R5 execution.
Smoke-trained adapters remain ineligible. Preserve the startup command/log for
the served backbone and adapters; the model catalog proves aliases, not weights.

## Disconnect safely

Start the R3 driver in a detached tmux session, alongside the existing vLLM session:

```bash
tmux new-session -d -s r3-django230 \
  'cd /home/ubuntu/role-specialized-swe-agents && bash scripts/host/run_role_arm.sh R3'
```

Once `status` shows a live driver and fresh heartbeat, disconnect with `exit` or
close SSH. The tmux driver and vLLM keep running. This does not survive an EC2
shutdown/termination, and disconnecting does not stop instance billing. No script
here stops or terminates EC2 automatically. Results remain on its disk until
backed up. Reattach with `tmux attach -t r3-django230` if desired; normal progress
is in the persistent log rather than the tmux pane.

Logs live in the experiment directory, never only under `/tmp`:

- `logs/R3-driver.log`: timestamped issue/stage progress and log locations.
- `driver.json`, `heartbeat.json`, `status.json`: activity, 15-second heartbeat,
  counts and disk snapshots. `status` refreshes counts live without modifying files.
- `episodes/R3/<issue>/<stage>/attempt-0001/`: independent attempts, commands,
  process metadata/GPU samples, trajectories, predictions, reports and receipts.
- `episodes/R3/<issue>/state.json`: stage completion and final outcome.
- `sessions/`: per-invocation time records; `plan.json`: frozen provenance.

## Teammate status: one command

After connecting to the instance with their authorized SSH access, teammates run:

```bash
cd ~/role-specialized-swe-agents
bash scripts/host/role_status.sh R3
```

This bundles the familiar five checks: process, serving model/GPU/disk, counts
and resolve rates, latest driver activity, and active stage output. It requires
no model or training dependencies beyond those already on the host.

For just structured counts/rates:

```bash
python3 scripts/run_role_batch.py status
```

A teammate can run the same command directly from their own laptop:

```bash
ssh -i /PATH/TO/AUTHORIZED_KEY.pem ubuntu@3.226.72.110 \
  'cd ~/role-specialized-swe-agents && bash scripts/host/role_status.sh R3'
```

Their IP must be allowed by the instance's SSH security-group rule and their key
must be authorized. The status tool does not send messages or expose an HTTP
endpoint. Refresh periodically. A live heartbeat proves the driver is alive;
compare counts, stage/log changes and stage age to judge progress. Build/test
phases can use no GPU. A blocked or stopped driver reports its reason explicitly.

The JSON separates `done`, `remaining`, `protocol-failed`, `empty-patch`,
`infrastructure-failed`, actual grading status, handoffs, repairs and token counts.
`resolve_rate_completed` is a partial-run rate; `resolve_rate_cohort` is a
lower-bound fraction over all 230 until complete. Driver wall hours exclude
server bring-up, time idle outside the driver, EBS and networking; they are not
complete AWS billing or isolated kernel GPU time.

## Resume, retry, stop

Model outcomes (including no handoff or an empty patch) are completed once.
Normal resume never reruns them. Successful inference is retained when grading
fails; retrying infrastructure resumes the missing stage and preserves attempts.
Three consecutive infrastructure failures stop the driver for investigation.
An unavailable model, altered source, or insufficient disk stops rather than
spinning through the cohort.

Graceful stop after the current issue:

```bash
python3 scripts/run_role_batch.py stop
```

Resume in a fresh tmux session after the old driver has exited:

```bash
tmux new-session -d -s r3-django230-resume \
  'cd /home/ubuntu/role-specialized-swe-agents && bash scripts/host/run_role_arm.sh R3 --clear-stop'
```

Explicitly retry infrastructure failures (not model failures):

```bash
bash scripts/host/run_role_arm.sh R3 --retry-infra
```

A lock prevents concurrent arms/drivers in the same experiment. Process IDs are
saved before stages start. If the driver dies while a worker survives, a new
run refuses to start a duplicate; inspect the active log/PID and let that worker
finish first. Finished inference can be recovered from its artifacts. Incomplete
attempts receive new directories. Do not delete state files to force progress.

Use `--max-issues 1 --ids django__django-15731` for a bounded driver check. It still
writes real model results and uses the same frozen configuration. For R4/R5,
start the corresponding served adapter aliases, then use the same wrapper with
`R4` or `R5`. The lock prevents overlap; the driver never swaps or restarts your
model server automatically.

## Disk and preparation policy

The driver prepares one issue at a time, without prefetching. It builds official
base/env/instance images and layers OpenHands on the same repository environment;
the agent and grader reuse those dependencies. Base/env images are retained for
other issues. Only runtime/instance tags that were absent before that preparation
are eligible for removal, with an image-ID check and no force removal. Preexisting
smoke images and any unrelated tags are preserved. Receipts survive eviction.

Docker **builder cache is pruned host-wide after each issue**, including failures.
This frees cache, not model weights, result files, or tagged images. Use this
host for this evaluation's Docker builds; unrelated builds could lose cache and
need rebuilding. There is no broad image/container/volume prune or HF cache
removal. The default free-space floor is 40 GiB. Status reports a disk blockage
instead of repeatedly launching work below it.

Evicted issue images may need rebuilding for later arms. Immutable per-attempt
receipts record the actual IDs used by inference and grading, and controls rerun
for each arm. Common build recipes/retained base-env images do not guarantee
bitwise-identical rebuilt runtime images; retain that limitation when reporting
comparisons. Preparation, inference, controls, grading and cleanup have separate
logs/evidence. Initial cold setup can dominate GPU-host wall time.
