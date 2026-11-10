# Research and engineering decisions

Log of choices that affect reproducibility. Distinguish **human decisions**, **audit observations**, and **open questions**. Do not treat this file as evidence that experiments have run.

## How to add an entry

```text
### YYYY-MM-DD — short title
Status: decided | proposed | open
Who: human | assistant (reviewed by human)
Decision: ...
Why: ...
Rejected alternatives: ...
```

---

### 2026-10-22 — research question and experiment IDs

Status: decided (course team, recorded in `CURSOR_CONTEXT.md`)
Who: human

**Decision:** Compare two role-specific LoRA adapters (navigator + coder) against one shared LoRA on the same OpenHands-style scaffold, same successful SWE-Gym trajectories, and the same evaluation conditions. Central comparison is **B3 vs B4**. Backbone is `Qwen/Qwen2.5-Coder-7B-Instruct`. Budget cap is **$450 AWS credits** for the whole team.

**Why:** Role specialization is the research claim; B3 holds data and scaffold fixed so B4 is not just “we trained more.”

**Rejected alternatives:** Full 7B fine-tune as the default (budget); jumping to failed-trajectory data (B5/B6) before B3/B4.

---

### 2026-10-23 — start with audit, not training

Status: decided
Who: human (`CURSOR_CONTEXT.md` Gate 0 / first Cursor session)

**Decision:** First session is repository audit + a written setup plan. No AWS, no weight downloads, no `make build`, no mass `pip install`.

**Why:** The local tree looked initialized but nothing was verified. Installing OpenHands or pulling images on a 32 GB / 8 GB arm64 Mac can waste the only free disk we have.

---

### 2026-10-23 — pin the already-cloned SWE-Gym OpenHands fork

Status: decided (for now)
Who: assistant observation; human should confirm

**Decision:** Treat these SHAs as the working pins until a human says otherwise:

- SWE-Gym `b681068ca20628c6987b7416cc4cf03f06b77ba5`
- OpenHands (SWE-Gym fork) `e644a2ca45c3623b27a7e6c169e3d479f0a87fbc`

**Why:** SWE-Gym’s own `docs/OpenHands.md` says results were obtained on that fork and that latest OpenHands will differ. Both clones were already present and clean on `main`.

**Rejected alternatives:** Tracking All-Hands-AI/OpenHands `main`; re-cloning without recording SHAs.

---

### 2026-10-23 — do not run SWE-bench episodes on this Mac

Status: decided (pending human veto)
Who: assistant, from host measurements

**Decision:** One-task B0 inference/eval will not be attempted on this laptop. Use a Linux x86_64 host (AWS, after a written cost estimate) or official RemoteRuntime if we obtain a key.

**Why:** arm64 host, Docker daemon down, 8 GB RAM, 32 GB free, Python 3.9 vs required 3.12, official images are x86_64, official lite rollout script wants RemoteRuntime + `ALLHANDS_API_KEY`.

**Rejected alternatives:** QEMU-emulated instance images on Docker Desktop; loading the 7B model locally.

---

### 2026-10-23 — official one-task command is `run_infer.sh` with limit 1, not the SWE-Gym lite rollout script

Status: decided (plan)
Who: assistant, from reading upstream scripts

**Decision:** When we do run B0, call

```bash
./evaluation/swe_bench/scripts/run_infer.sh llm.eval HEAD CodeActAgent 1 30 1 princeton-nlp/SWE-bench_Lite test
```

with a single `selected_ids` entry. Do not start from `scripts/rollout-swe-train-lite.sh` (`EVAL_LIMIT=2000`, `NUM_WORKERS=64`, requires `ALLHANDS_API_KEY`).

**Why:** The published helper scripts are for full rollouts. A course smoke test must be one instance, one worker, recorded settings.

---

### 2026-10-23 — `.gitignore` `data/` hides `src/data/`

Status: decided and applied
Who: assistant (human confirmed via `git check-ignore`)

**Decision:** Change `.gitignore` `data/` to `/data/` so only the repo-root dataset directory is ignored. Keep `external/`, weights, and `*.parquet` ignored.

**Why:** Human ran `git check-ignore -v src/data/__init__.py` and got `.gitignore:20:data/	src/data/__init__.py`. After the fix, that path is trackable; `data/foo` still matches `/data/`.

**Rejected alternatives:** Renaming `src/data/` to `src/dataset/` (more churn); force-adding ignored files.

---

### 2026-10-23 — B1 checkpoint exists; do not download it here

Status: decided
Who: assistant (HF API, no weight download)

**Decision:** Treat `SWE-Gym/OpenHands-7B-Agent` (`97054e70501d79c27499518af5ce613be6278bcb`, ~14.2 GiB, ungated) as the B1 candidate. Do not download it onto this Mac. Loading it later must use the Qwen tokenizer unless we find tokenizer files we missed, and must test the `_4.safetensors` shard names.

**Why:** Hub listing answers “is B1 obtainable?” with yes. Disk, RAM, and missing tokenizer/license metadata make a local pull a bad idea.

**Rejected alternatives:** Using `OpenHands/openhands-lm-7b-v0.1` as B1 (different later recipe).

---

## Open questions (need a human)

1. Do we have, or can we get, an OpenHands `ALLHANDS_API_KEY` for RemoteRuntime? If yes, what is the expected $ per task?
2. Who owns AWS login, credit eligibility, GPU quota, and region? Nothing launched until that is written down.
3. Confirm team roles (A infra, B training, C roles/data) and whose machine runs Gate 3.
4. Approve a **schema-only** ~10 MB download of `SWE-Gym/OpenHands-SFT-Trajectories` for Gate 2?

## Explicitly not decided

- Instance type / region for AWS.
- Whether to serve Qwen via vLLM, SGLang, or a hosted API.
- Which exact Lite `instance_id` is the smoke-test task.
- Any dependency versions in our `requirements.txt` (still empty on purpose).

---

### 2026-10-31 — LoRA scripts live beside, not inside, the full-FT baseline

Status: decided (Sameer workstream)
Who: assistant (Sameer: LoRA scripts; Misha: full-FT replication)

**Decision:** Put LoRA/QLoRA on `feat/lora-training` under `src/training/` and `configs/lora/`. Do not edit `configs/replication/` or claim a LoRA run is the SWE-Gym 7B full-FT reproduction. First adapter is a **shared** LoRA on the official 491-row SFT mix (assistant-only loss). That is a B3 *data precursor*, not B3, until role-labeled navigator/coder JSONL exists.

**Starting values (not tuned):** PEFT LoRA, rank 16, alpha 32, QLoRA 4-bit default, `max_seq_len=4096` (32K only after a measured GPU benchmark). Library: Hugging Face PEFT + transformers, not torchtune, so adapter export is a standard `adapter_model.safetensors` folder Anya can load later.

**Rejected alternatives:** Changing Misha's full-FT YAML to LoRA; Unsloth (harder to pin); training on the invented navigator/coder examples in `CURSOR_CONTEXT.md`.

---

### 2026-11-06 — QLoRA fits on g5.2xlarge at 4096; R2 is one shared pass

Status: decided (measured smoke)
Who: Sameer + assistant, AWS us-east-1 A10G

**Decision:** Keep QLoRA 4-bit, rank 16, seq 4096. Do not jump to 32K. First real run (R2 / single-agent LoRA) is one shuffled pass over the 491 official trajectories (`max_steps=491`, accum 8). Smoke (5 steps) is logged in `docs/compute_log.md` and is not a result.

**Why:** 5 steps completed without OOM on 22 GiB; last loss 0.79; adapter 155 MB. Account GPU quota is now non-zero. Stop the instance between runs.

---

### 2026-11-06 — GPU jobs Stop the instance on EXIT

Status: decided
Who: Sameer

**Decision:** Real GPU runs go through `scripts/train_lora_gpu.sh`, which wraps the trainer in `scripts/run_and_stop.sh`. That script `sudo shutdown -h now` after the job (success or failure). That is **Stop**, not Terminate: the EBS volume with weights/data/adapters is kept. It refuses to shut down unless EC2 metadata is reachable, so a laptop run cannot power off the Mac.

**Why:** R2 finished at 23:35 UTC and the box sat idle until checked ~5h later. Console stop is easy to forget; the job itself should turn the GPU off.

**Rejected alternatives:** IAM `ec2:StopInstances` from the instance (needs an instance role we do not have); stopping from the laptop AWS CLI (this account's local keys are invalid).
