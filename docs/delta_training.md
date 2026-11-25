# Delta R4 training

Training (QLoRA) belongs on NCSA Delta. Evaluation still belongs on AWS: Delta
has no Docker, only Apptainer, so OpenHands SWE-bench images cannot run here.

This is **not** a submitted job. Login uses password + Duo, so jobs have to be
submitted from a Delta shell. Smoke the 32K step on an A40 before the full R4
pass. Never resume the full job from smoke weights.

| | |
|---|---|
| Account | `bjop-delta-gpu` |
| Partition | `gpuH200x8-interactive` (1h slices; A40 OOMs at 32K) |
| User | `smemon1` |
| Scratch | `/work/hdd/bjop/smemon1` |
| Python | `~/envs/delta-env/bin/python` |
| Backbone | `Qwen/Qwen2.5-Coder-7B-Instruct` @ `c03e6d358207e414f1eca0bb1891e29f1db0e242` |
| Data | `data/role_split_v3/` (469 trajectories → **519** R4 shared windows) |
| Config | `configs/lora/R4-shared.yaml` (r=16 α=32, 4-bit, seq 32768, `max_steps=519`) |

## 1. Put the tree on scratch

On the laptop, after this branch is on the machine that has `data/role_split_v3/`
and the pinned model snapshot:

```bash
ssh delta
# Duo, then:
mkdir -p /work/hdd/bjop/$USER/{models,hf_cache}

# from the laptop, in another terminal once ControlMaster is up:
rsync -a --exclude '.git' --exclude 'experiments' --exclude 'external' --exclude 'replication' \
  ./ smemon1@delta:/work/hdd/bjop/smemon1/role-specialized-swe-agents/

# dataset (gitignored; copy the complete directory)
rsync -a data/role_split_v3/ \
  smemon1@delta:/work/hdd/bjop/smemon1/role-specialized-swe-agents/data/role_split_v3/

# pinned backbone if it is not already on Delta
rsync -a /PATH/TO/Qwen2.5-Coder-7B-Instruct/ \
  smemon1@delta:/work/hdd/bjop/smemon1/models/Qwen2.5-Coder-7B-Instruct/
```

R2 adapters already live at `/work/hdd/bjop/smemon1/adapters/shared-qlora-sft/`.
That folder is historical. R4 must train a **new** adapter from the base model.

## 2. Login-node preflight (no GPU)

```bash
ssh delta
cd /work/hdd/bjop/$USER/role-specialized-swe-agents
source scripts/slurm/delta_env.sh
bash scripts/slurm/delta_preflight.sh
```

This checks the 519-row JSONL, training imports (`torch`, `transformers`, `peft`,
`bitsandbytes`), the local snapshot, and a CPU `--dry-run`. It does not prove
32K CUDA fit.

If `~/envs/delta-env` is missing `peft` or `bitsandbytes`, install them **once**
on a GPU node or with the same CUDA wheel set used for R2. Do not `pip install`
random CPU wheels on the login node and then train.

## 3. Smoke (required)

```bash
cd /work/hdd/bjop/$USER/role-specialized-swe-agents
source scripts/slurm/delta_env.sh
mkdir -p outputs
sbatch scripts/slurm/r4_training_smoke.sbatch
squeue -u $USER
```

Watch `outputs/r4-train-smoke-<jobid>.log` and
`outputs/delta-r4-smoke-<jobid>/summary.json`. PASS means a near-32K window
trained 10 microbatches on this A40 without OOM, the adapter saved, and reload
matched prefix logits. Record GPU type and peak memory from the log.

If it OOMs, stop. Do not submit the full 519-step job at 32K. Next step is a
new config/dataset at a measured length, not a silent `max_seq_len` edit.

## 4. Full R4 (after smoke PASS)

32K QLoRA does not fit on A40 (48 GB). H200 (141 GB) passed the smoke. The H200
**batch** queue is long, so canonical 32K R4 is sliced into **1-hour
interactive** jobs that checkpoint `adapters/R4-shared/train_state.json` +
`optimizer.pt` and resume. Never resume smoke weights. Interactive QOS allows
one job; resubmit the same script until `complete: true`.

```bash
sbatch --partition=gpuH200x8-interactive --time=01:00:00 scripts/slurm/r4_shared.sbatch
```

**8K A40 variant (done 2026-11-25).** Same frozen traces, `window_policy` 8192,
1642 shared windows, config `configs/lora/R4-shared-8k.yaml`. A 24h A40 batch
job OOM'd from fragmentation at step 456; 1h interactive slices with
`expandable_segments:True` finished at step 1642. Adapter:
`adapters/R4-shared-8k/`. Do not mix with `adapters/R4-shared`.

After a run finishes, copy the adapter off Delta before the scratch policy
deletes it, and keep the Slurm log plus `provenance.json`.

## 5. R5 8K (matched to R4-shared-8k)

Fair comparison with the finished 8K R4 uses the **same** frozen
`data/role_split_v3_8k/` windows, not `data/role_split_v1.jsonl`.

| | navigator | coder |
|---|---|---|
| Config | `configs/lora/R5-navigator-8k.yaml` | `configs/lora/R5-coder-8k.yaml` |
| Windows | 1203 | 876 |
| Output | `adapters/R5-navigator-8k/` | `adapters/R5-coder-8k/` |

Interactive QOS is one job, so run navigator to `complete`, then coder. A login-node
watchdog submits the next 1h A40 slice when the queue slot is free:

```bash
cd /work/hdd/bjop/$USER/role-specialized-swe-agents
source scripts/slurm/delta_env.sh
nohup bash scripts/slurm/r5_8k_watchdog.sh >> outputs/r5-8k-watchdog.log 2>&1 &
```

Do not use `scripts/delta/submit_r5.sh` for this comparison: that array job trains
Anya's v1 first-edit split with no checkpoint/resume. A40 8K without
`expandable_segments` + 1h slices already OOM'd on R4.

## 6. What this does not do

- Does not start canonical 32K R5.
- Does not start R3/R4/R5 AWS evaluation.
- Does not download Hugging Face weights (`HF_HUB_OFFLINE=1`).
- Does not stop or start the AWS `g5` instance. **Stop `i-0deb392e437bfc0a4`
  if it is still running; do not Terminate.**
