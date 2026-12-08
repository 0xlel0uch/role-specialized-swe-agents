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

## Loop detection for R3/R4/R5 (R3 enabled 2026-11-29)

New R3, R4 and R5 episodes enable the same pinned OpenHands `StuckDetector`, using the
actual action/observation objects before runtime output truncation. Repeated
actions/results, alternating patterns and repeated errors use the original
detector's thresholds. Our custom controller errors are explicitly represented
as `ErrorObservation`: rejected valid tools retain their intended action;
unparseable responses use an action carrying the complete response text.
An accepted navigator-to-coder handoff clears detector history, so repeats in
one phase cannot combine with the other phase to trigger a stop.

Detected loops stop before another model call, record `status: stuck-in-loop`
and `loop_detection` metadata (policy, phase, turn), and preserve the patch for
official grading. After a valid handoff the grading result remains the episode
outcome; before handoff the outcome remains `protocol-failed`. Loop stops are
not infrastructure failures. Status includes `stuck_in_loop` and
`stuck_in_loop_rate` over valid completed model episodes, including protocol
failures and empty patches. The 30-turn cap remains the fallback.

The original R3 evaluation and its post-hoc audit are historical, without live
loop detection. Preserve those artifacts and label the new R3 evaluation as a
rerun with live loop detection. New R3 uses the same detector, controller-error
mapping, handoff reset, and 30-turn total budget as R4/R5. The prompt, training
data, and handoff protocol are unchanged.

**Update the AWS checkout and initialize a fresh experiment directory before
running the R3 rerun or a new R4/R5 evaluation.** Existing plans freeze controller
source hashes and must not be edited or resumed with changed code. Keep checkouts
for active R4/R5 jobs unchanged until those jobs finish. The module is included in the source
hashes, and new plans explicitly record each arm's loop policy. For example,
use the same initialization inputs with a new path:

```bash
"$OH_PYTHON" scripts/run_role_batch.py init \
  --experiment experiments/django230-roles-30turns-loop-v1 \
  --dataset-jsonl outputs/aws-role-prep-01/verified-test.jsonl
```

Set `ROLE_EXPERIMENT` to that new directory when invoking the arm/status wrappers.
Initialize after setting the final trained adapter paths in the R4/R5 configs.

### R3 rerun with live loop detection

After updating a separate or idle AWS checkout, use the base-model server and
run a fresh smoke without overwriting either old R3 smoke:

```bash
export PATH="$HOME/.local/bin:$PATH"
OH_PYTHON="$(cd replication/OpenHands && poetry env info --executable)"

"$OH_PYTHON" -u scripts/smoke_role_eval.py \
  --manifest outputs/aws-role-prep-01/manifest.json \
  --config configs/evaluation/roles/R3.json \
  --output outputs/aws-R3-smoke-loop-01 \
  --execute
```

Then initialize a new full-run directory and launch only R3:

```bash
export ROLE_EXPERIMENT="$HOME/role-specialized-swe-agents/experiments/django230-R3-loop-30turns-v1"

"$OH_PYTHON" scripts/run_role_batch.py init \
  --experiment "$ROLE_EXPERIMENT" \
  --dataset-jsonl outputs/aws-role-prep-01/verified-test.jsonl

tmux new-session -d -s r3-loop-django230 \
  "ROLE_EXPERIMENT='$ROLE_EXPERIMENT' bash '$HOME/role-specialized-swe-agents/scripts/host/run_role_arm.sh' R3"

bash scripts/host/role_status.sh R3
```

The CPU scripted controller check still uses the unchanged pinned detector and
event definitions through a lightweight source loader, so it needs the pinned
`replication/OpenHands` checkout but no model/runtime dependencies. Real AWS
episodes use native runtime events through the usual OpenHands environment.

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

## Strict negative-control correction and versioned retries

The original v1 control checker omitted PASS_TO_PASS success enforcement for the
unrelated patch. `strict-negative-p2p-v1` corrects it: reference controls must
resolve with all expected tests passing; unrelated controls must not resolve and
must retain **every** expected PASS_TO_PASS test. A completed invalid control is
now `control-invalid`, distinct from transient build/download execution failures.
Ordinary model patches that fail P2P tests remain `unresolved`; they are not
classified as infrastructure or control errors.

Do not edit the old frozen plan/hash files or silently resume it under changed
code. After transferring the corrected source to AWS, create a new version:

```bash
python3 scripts/run_role_batch.py fork-controls \
  --source-experiment experiments/django230-roles-30turns-v1 \
  --experiment experiments/django230-roles-30turns-v2
```

This makes no model requests or image builds. It verifies the old plan/assets,
allows only the audited control-check/driver/CLI source upgrade, checks every
available reference/unrelated report against the strict policy, and copies raw
evidence unchanged into the new directory. Agent/parser/runtime changes are
rejected. Successful inference is reused only where strict controls can be
verified. Missing control evidence makes old model results ineligible rather
than silently validating them using a newly rebuilt environment.

Derived eligibility lives in `control-migration.json` and per-issue
`strict-control-audit.json`; original report/result files and the entire v1 run
are preserved. Source-path references in raw logs retain their original meaning.
The new plan records the parent experiment and both old and new source hashes.
R4/R5 remain pending in the new plan and will use the same strict policy.

An offline check of the archived first pass produces:

- 220 eligible completed model episodes; the one resolved issue remains valid.
- Four `control-invalid` issues: 7530, 11728, 14238, 14349.
- Six preparation failures eligible for infrastructure retry: 11206, 11211,
  11532, 14915, 15103, 15973. The full cohort remains 230.

Once the base-model server is running, retry only those six in a detached session:

```bash
tmux new-session -d -s r3-strict-retries \
  'cd /home/ubuntu/role-specialized-swe-agents && ROLE_EXPERIMENT=/home/ubuntu/role-specialized-swe-agents/experiments/django230-roles-30turns-v2 bash scripts/host/run_role_arm.sh R3 --retry-infra --ids django__django-11206 django__django-11211 django__django-11532 django__django-14915 django__django-15103 django__django-15973'
```

`11532` may then fail strict controls rather than proceeding to inference. A
`control-invalid` outcome is terminal and is not retried by `--retry-infra`.
Completed model attempts are not rerun. Inspect the new version with:

```bash
ROLE_EXPERIMENT="$HOME/role-specialized-swe-agents/experiments/django230-roles-30turns-v2" \
  bash scripts/host/role_status.sh R3
```

These are deployment/retry instructions, not a claim that retries have run. The
training export, loss masks, prompt protocol, inference controller, decoding and
230 issue IDs are unchanged by this control-policy fix.
