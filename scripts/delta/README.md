# R5 on NCSA Delta (v1 first-edit split)

**Different experiment from the frozen v3 8K jobs.** This array trains
`data/role_split_v1.jsonl` with no checkpoint/resume. For a fair comparison
with finished `R4-shared-8k`, use `scripts/slurm/r5_8k_watchdog.sh` and
`configs/lora/R5-{navigator,coder}-8k.yaml` on `data/role_split_v3_8k/`
(`docs/delta_training.md`).

Trains the two R5 adapters (navigator, coder) on the first-edit phase split as a
Slurm array: two tasks, one GPU each, running in parallel. Settings match R2
(QLoRA 4-bit, rank 16, one pass, accumulation 8, seed 42), except the data, the
role filter, `truncation: head_preserving`, and an **8,192-token** context
(R2 used 4,096).

## Once, on a login node

```bash
git clone https://github.com/0xlel0uch/role-specialized-swe-agents.git
cd role-specialized-swe-agents && git checkout feat/delta-r5
accounts                                   # note the project ending in -delta-gpu
cp scripts/delta/delta.env.example scripts/delta/delta.env
nano scripts/delta/delta.env               # DELTA_ACCOUNT, DELTA_PARTITION, WORK_ROOT
bash scripts/delta/setup_delta.sh          # venv, model, data, role split, CPU dry run
```

`setup_delta.sh` downloads about 15 GB (model) plus the dataset, so run it on a login node, where there is internet. Large files go under `WORK_ROOT`, and the repo gets `data`, `models`, and `adapters` symlinks pointing there.

**Before submitting, read the split summary** (`logs/role_split_v1.summary.txt`): rows kept, drop reasons, mean cut position. Spot-check a few lines of `data/role_split_v1.stats.jsonl`. If many trajectories are dropped as `first_edit_file_not_viewed`, stop and look before training.

## Submit

```bash
bash scripts/delta/submit_r5.sh
squeue -u $USER                     # status
tail -f logs/r5-<jobid>_0.out       # navigator
tail -f logs/r5-<jobid>_1.out       # coder
scancel <jobid>                     # cancel both
```

`submit_r5.sh` refuses to submit with uncommitted changes to tracked files, so every run records the exact code it used.

## What each run leaves behind

| Path | Contents |
|---|---|
| `adapters/r5-navigator-qlora-<jobid>/`, `adapters/r5-coder-qlora-<jobid>/` | adapter weights plus provenance (written by the training code) |
| `runs/r5-<role>-<jobid>/config.yaml` | the exact config used: `max_steps` = row count, data SHA-256, template path |
| `runs/r5-<role>-<jobid>/provenance.txt` | git commit, node, GPU, start and end times |
| `runs/r5-<role>-<jobid>/packages.txt` | installed package versions |
| `logs/r5-<jobid>_<task>.out` | training log, with loss every 50 steps |

Record each run in `docs/compute_log.md` the way R2 is recorded: host, GPU, wall clock, final loss, and data checksum.

## Notes

- **Partition.** `gpuA40x4` (A40, 48 GB, charge factor 0.5) is the default. 4-bit QLoRA with gradient checkpointing (enabled by `prepare_model_for_kbit_training`) at 8,192 tokens is estimated at about 25 GB. `gpuA100x4` (factor 1.0) is faster. Avoid `*-preempt` partitions: training has no checkpoint/resume, so a preempted job restarts from zero.
- **Time limit.** 8 hours per task. R2 (491 rows at 4,096 tokens) took about 1h20m on an A10G; at 8K most coder rows hit the cap, so expect roughly 2–4 hours. Only time used is charged.
- **Package versions.** R2's exact package versions were not recorded. `requirements-delta.txt` pins a known-compatible stack; if Sameer has R2's versions, match them, or note the difference.
- **Offline compute nodes.** The job sets `HF_HUB_OFFLINE=1` and loads the model from `models/`, so it never tries to download on a compute node.
