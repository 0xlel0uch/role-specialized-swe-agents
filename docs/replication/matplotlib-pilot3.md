# Six-episode Matplotlib GPU pilot

Run three new Matplotlib 3.6 issues once with B0 and once with B1, capped at 30
agent turns. The task IDs are declared before seeing outcomes:

- `matplotlib__matplotlib-24149`
- `matplotlib__matplotlib-24177`
- `matplotlib__matplotlib-24570`

This uses the selected model/tokenizer/scaffold settings and prebuilt grading.
It retains the full Verified dataset lock for row verification, but the selected
pilot scope contains exactly three issues. Chunk 0 is the only allowed chunk;
reports contain six episodes and denominator 3 per model. These are pilot
results and are not mixed with the earlier pilot or the 500-issue experiments.

## New host setup

Use a Linux x86-64 GPU host with enough memory for the existing 7B BF16/32K setup
and enough disk for Docker images. The scripts currently assume local vLLM on
the same host. They do not implement the separate CPU/GPU-host design.

Copy the prepared code and pilot plan to the new host. A plain `git pull` will
not include uncommitted local changes; use the prepared transfer bundle or sync
the working files. The bundle excludes credentials, upstream clones, weights,
logs and other experiment outputs. Extract it into `~/role-specialized-swe-agents`.

From that project directory, run:

```bash
bash scripts/aws_eval/01_setup_instance.sh
bash scripts/aws_eval/04_setup_openhands.sh
bash scripts/aws_eval/10_run_pilot.sh prepare
```

Setup 01 expects the existing Ubuntu/NVIDIA/Docker AMI assumptions documented
in the AWS runbook. Log out/back in if Docker group membership was just added.
Preparation pulls the three repository images, runs per-issue reference and
negative controls, and prepares the OpenHands runtimes. It does not call either
model. An incompatible image pauses preparation without rebuilding it for grading.

## B0, then B1

In a tmux session, start B0:

```bash
ARM=B0 bash scripts/aws_eval/02_serve_model.sh
```

Wait until the endpoint is ready, then detach with Ctrl-B, D. From the other
shell in the project directory:

```bash
export GPU_DOLLARS_PER_HOUR=ACTUAL_INSTANCE_RATE
ARM=B0 bash scripts/aws_eval/03_smoke_test.sh
bash scripts/aws_eval/10_run_pilot.sh B0
```

After B0 finishes, return to its server's tmux session and stop the model server
with Ctrl-C. Start B1 in tmux, wait for readiness, and detach again:

```bash
ARM=B1 bash scripts/aws_eval/02_serve_model.sh
```

From the other shell:

```bash
ARM=B1 bash scripts/aws_eval/03_smoke_test.sh
bash scripts/aws_eval/10_run_pilot.sh B1
bash scripts/aws_eval/10_run_pilot.sh report
```

The wrapper discovers the live vLLM parent PID; the runner verifies its model
and revision. Each arm command permits at most one hour of session work and a
$2 compute allowance at the supplied rate, whichever limit is reached first.
Override with `PILOT_MAX_SECONDS` / `PILOT_MAX_DOLLARS` if explicitly needed.
These allowances exclude host setup, preparation, idle time and retained storage;
they do not stop the instance or constitute an AWS billing cap. Reaching a
session limit leaves remaining episodes pending for a later resume.

## Resume and save

Re-running the same arm command skips completed stages. Use `--retry-failed`
after diagnosing a failed preparation/grading stage, or `--retry-inference` to
explicitly permit another attempt after interrupted inference without a complete
saved result. A completed saved patch is graded without new model calls.

Everything needed for result review is saved under
`experiments/matplotlib-pilot3-30turns-v3/`: state, attempts, trajectories, patches,
control evidence, image identities, grading reports and session estimates.
Copy that entire directory back to the laptop before terminating an ephemeral
instance. Docker image bytes are not included in those result files.

To inspect the pilot locally without starting any work:

```bash
python3 scripts/eval_batch.py plan --experiment experiments/matplotlib-pilot3-30turns-v3
```

## Recorded AWS pilot and launcher fixes

The initial pilot plan is retained as history: Poetry consumed the command
separator and prevented agent entrypoints from starting. No agent-generated
patches from that launch are counted.

The actual six-episode AWS pilot uses the v2 snapshot in
`experiments/matplotlib-pilot3-30turns-v2/`. All inference uses that frozen source.
Its launcher forwards inference flags but consumes the grading helper's own
`--experiment` argument. Grading was recovered by directly invoking the same
`prebuilt_harness.py` helper with the original saved arguments. The helper still
validates the frozen source, dataset rows and per-issue controls. Each grading
attempt records this workaround in `manual-grading-transport.json` and its log;
saved inference is never regenerated for this recovery.

The v3 plan is for future runs with the permanent fix: target arguments travel
as a JSON array through Poetry, preserving flags even when their names match
the launcher's flags. It contains no results from v2. The on-host Poetry probe
and local subprocess regression test cover that collision. The wrapper above
defaults to v3; preserve the v2 source bundle alongside its actual results.
