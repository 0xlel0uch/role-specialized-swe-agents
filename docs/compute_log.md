# Compute log

Record actual GPU use and approximate $. Not paper results.

## 2026-11-06 — QLoRA smoke (not R2)

| | |
|---|---|
| Experiment | `shared-qlora-sft-smoke` |
| Host | AWS `us-east-1`, NVIDIA A10G 23028 MiB (`g5.2xlarge`-class), Ubuntu 24.04 x86_64 |
| AMI | x86 `ami-06e5b324c80793aaf` |
| Model | `Qwen/Qwen2.5-Coder-7B-Instruct` @ `c03e6d358207e414f1eca0bb1891e29f1db0e242` (downloaded on the instance only) |
| Data | `SWE-Gym/OpenHands-SFT-Trajectories` `train.success.oss` @ `4aaa5a4a…`, 491 rows |
| Method | PEFT LoRA r=16 α=32, 4-bit QLoRA, seq 4096, 5 optimizer steps, accum 1 |
| Outcome | `trained: true`, last loss 0.794, adapter 155 MB, trainable 40,370,176 params |
| Wall clock | ~72 s including 4-bit load + tokenize + 5 steps |
| Peak VRAM | Not sampled mid-run. Job completed without OOM on 22 GiB. |
| Cost | On-demand g5.2xlarge ~$1.21/h. This smoke is << $1. Instance must be **stopped** when idle. |

This is a wiring check. Do not cite it as R2 or as a SWE-Gym replica.

## 2026-11-06 — R2 shared QLoRA one pass

| | |
|---|---|
| Experiment | `shared-qlora-sft` (R2) |
| Host | AWS `us-east-1` `44.200.43.6`, NVIDIA A10G, same disk as the smoke |
| Config | `configs/lora/shared-qlora-7b.yaml` |
| Method | PEFT LoRA r=16 α=32, 4-bit QLoRA, seq 4096, `max_steps=491`, accum 8, seed 42, shuffle |
| Outcome | `trained: true`, last_loss 0.782, adapter 155 MB, trainable 40,370,176 / 4,393,342,464 |
| Loss print | 1: 0.97, 50: 0.42, 100: 0.53, 150: 0.38, 200: 0.36, 250: 0.64, 300: 0.88, 350: 0.43, 400: 0.81, 450: 1.15, 491: 0.78 |
| Wall clock | ~1h 20m including 4-bit load (~2 min) |
| Peak VRAM | 18763 MiB / 23028 MiB, GPU util 100% during steps |
| Adapter | `adapters/shared-qlora-sft/` (instance + laptop copy). Log `/tmp/r2-train.log` |
| Cost | ~1.3h compute + **~5h idle** before a human stop. On-demand g5.2xlarge ~$1.21/h. Idle was wasted. Next GPU jobs use `scripts/train_lora_gpu.sh` (Stop on EXIT). |

This is one shared adapter on the official 491 trajectories. Not role-split R4. Not a SWE-bench number.

## 2026-11-14 — Django 3-issue GPU pilot (B0 0/3, B1 1/3)

| | |
|---|---|
| Experiment | `django-pilot3-30turns` |
| Host | AWS `us-east-1` `g5.2xlarge` A10G, first IP `44.192.13.117` (stopped after) |
| Dataset | `princeton-nlp/SWE-bench_Verified` `test` @ `c104f840cc67f8b6eec6f759ebc8b2693d585d4a` |
| IDs | `django__django-15731`, `15732`, `15741` (Django 4.2; locked before outcomes) |
| Protocol | OpenHands CodeAct 2.2, 30 turns, prebuilt grading, temp 0, 32K |
| B0 | Qwen2.5-Coder-7B-Instruct @ `c03e6d…`, 8.0 min wall, 0/3 resolved |
| B1 | SWE-Gym/OpenHands-7B-Agent @ `97054e…`, 14.2 min wall, 1/3 resolved (`15731`) |
| Cost | ~$0.16 B0 + ~$0.29 B1 GPU-hours at $1.212/h, plus B1 weight download and idle |

Not a Verified number. n=3.

## 2026-11-14 — B0 started on 230 Verified Django issues (dropped 10097)

| | |
|---|---|
| Experiment | `django-verified231-30turns-v3` (v1 Python 3.5 probe; v2 10097 already-passing F2P) |
| experiment_id | `80ee337e90f8f75c1f3b5f665ec439068430feeb1eb227626c31ae5b99e9017b` |
| Host | AWS `us-east-1` `g5.2xlarge` A10G, **current IP `100.48.58.117`**, instance `i-0deb392e437bfc0a4` |
| Dataset | SWE-bench Verified `test`, **230 of 231 `django/django` issues**. Dropped `django__django-10097` (prebuilt image already passes all 438 FAIL_TO_PASS tests, so unrelated control also resolves). |
| Protocol | same as the 3-issue pilot: 30 turns, prebuilt grading, greedy, 32K, OpenHands fork `e644a2ca` |
| Arm | Paired B0/B1 on one A10G. Host loop in `scripts/host/paired_django_loop.sh` (not a new freeze). |
| Disk | 193G root, frozen `min_free_gib=15`. OpenHands runtime images (~9.5G) plus ~70G build cache filled the volume at 7 issues. |
| Status | **Paused 2026-11-15 ~07:10 UTC (instance Stop).** B0 7/230, B1 6/230. Remaining B1: `django__django-11087` (prepare done). Next B0: `django__django-11095`. |

Stopped because: (1) B1 ran 7 issues without evicting until the end, hit the 15G floor on `11087`; (2) official cache evict then crashed (`Cache receipt differs from preserved preparation evidence` after B1 re-prepare) and `set -e` killed the loop; (3) vLLM sometimes bound :8002 after a restart.

Fixed in `scripts/host/`: one issue per call, evict after each B1 grade, builder prune after each B0, live-tag evict if receipts differ, loop continues on a single failure, vLLM must come up on :8000. Pair size 3.

This is still a Django subset, not the paper’s 500-issue Verified score.

## 2026-11-18 — Django 230 B0/B1 paired eval finished

| | |
|---|---|
| Experiment | `experiments/django-verified231-30turns-v3/` |
| Scores | `experiments/django-verified231-30turns-v3/scores.json` |
| Host logs | `experiments/django-verified231-30turns-v3/host-logs/` (paired loop, prefetch, prepare-control failures, vLLM tails/errors) |
| Host | AWS `us-east-1` `g5.2xlarge` A10G `i-0deb392e437bfc0a4`, last IP `100.48.58.117` |
| Driver | Paired slices, pair size 8, prefetch on, evict after each B1. Loop `2026-11-15T23:07Z` → `2026-11-18T04:53Z` (three restarts). |
| B0 | **3/230** (1.3%). Resolved: `12419`, `16527`, `16569` |
| B1 | **24/230** (10.4%). 23 B1-only + overlap `12419`. Full list in `scores.json`. |
| Excl. 5 prepare-control fails | B0 3/225, B1 24/225. Failed control: `7530`, `11532`, `11728`, `14238`, `14349` (closed unresolved so the loop would not spin). |
| Cost | ~54h of the paired driver after resume × $1.212/h ≈ **$65**, plus earlier v1/v2 attempts, weight downloads, and idle while stopped/restarted. Not a 500-issue Verified bill. |

Not the paper’s 500-issue Verified number (paper 7B: 1.8% / 10.6% on all Verified). This is Django-only, 30 turns.

## 2026-11-19 — B1 LiteLLM timeout retry (4 IDs, attempt-0002)

| | |
|---|---|
| IDs | `django__django-15930`, `15957`, `15973`, `15987` (original B1 LiteLLM timeouts). Did not retry the five prepare-control IDs. |
| Host | same instance `i-0deb392e437bfc0a4`, IP `100.48.42.25` |
| Result | **0/4 resolved.** B1 stays **24/230**. Evidence in `episodes/B1/.../attempt-0002/`. |
| 15930 | unresolved; patch applied; F2P still failing; LiteLLM connection error after GPU worker drop |
| 15957 | empty-patch; hit 30-turn cap |
| 15973 | empty-patch; agent stuck in a loop |
| 15987 | patch produced; grade did not apply (DNS to `raw.githubusercontent.com`) |
| GPU | idle after the four grades; loop not running |

Timeout attempt-0001 is kept on disk. Scores `experiments/django-verified231-30turns-v3/scores.json` use attempt-0002 for these four.

## 2026-11-22 — Django 230 R2 shared QLoRA eval finished

| | |
|---|---|
| Experiment | `experiments/django-verified231-30turns-r2/` |
| Scores | `experiments/django-verified231-30turns-r2/scores.json` |
| Host logs | `experiments/django-verified231-30turns-r2/host-logs/` (loop scripts, vLLM tail/errors). Full `vllm-R2.log` is 231MB, not in git. |
| Host | AWS `us-east-1` `g5.2xlarge` A10G `i-0deb392e437bfc0a4`, eval IP `3.235.77.57`, archive IP `44.220.173.24` |
| Serve | `Qwen/Qwen2.5-Coder-7B-Instruct` @ `c03e6d` + `--enable-lora` `qwen25-coder-7b-r2` ← `adapters/shared-qlora-sft` (r=16 α=32, one 491-example pass) |
| Driver | Single-arm prepare/infer/grade/evict. Loop `2026-11-20T22:34Z` → `STOP` `2026-11-22T03:19Z` (~29h). Autostop Stopped the instance. |
| R2 | **15/230 (6.5%)**. Excl. 5 prepare-control fails: **15/225 (6.7%)**. Resolved: `11066`, `11451`, `11603`, `12143`, `12419`, `13809`, `14089`, `14373`, `14752`, `14915`, `15368`, `15569`, `16255`, `16527`, `16569`. |
| vs B0 / B1 | B0 3/230 (1.3%), B1 24/230 (10.4%). R2 includes all 3 B0 hits. 180 empty-patch, 30 unresolved, 5 control (`7530`, `11532`, `11728`, `14238`, `14349`). |
| Cost | ~29h × $1.212/h ≈ **$35**. Not a 500-issue Verified bill. |

Not the paper’s 500-issue Verified number. Django-only, 30 turns, unsplit shared LoRA (not role-split R4).

## 2026-11-25 — R4-shared-8k QLoRA one pass (Delta A40)

| | |
|---|---|
| Experiment | `R4-shared-8k` |
| Host | NCSA Delta `gpuA40x4-interactive`, NVIDIA A40 46068 MiB, `gpub001` |
| Config | `configs/lora/R4-shared-8k.yaml` |
| Data | frozen `data/role_split_v3` re-windowed at 8192 (`data/role_split_v3_8k/train.shared.jsonl`), 1642 windows, 0 skips, SHA-256 `8fc0275e59afff082ba5c7a7945822a8492fd7414726cce74aa77551f2ab7aed` |
| Method | PEFT LoRA r=16 α=32, 4-bit QLoRA, seq 8192, `head_preserving`, accum 8, seed 42, `max_steps=1642`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| Outcome | `complete: true`, step 1642, 206 optimizer updates, last microbatch loss 1.801, rolling combined_loss 0.484 (nav 0.389 / coder 0.533) |
| Adapter | `adapters/R4-shared-8k/` (Delta scratch). Not `adapters/R4-shared` (32K, still step 32). |
| Wall clock | 24h A40 **batch** `24428290` OOM from fragmentation at step 456 after ~1h20m (checkpoint kept). Then five 1h **interactive** slices with resume: `24515152` 51:43, `24517015` 51:44, `24518528` 51:24, `24520100` 51:19, `24521871` 5:02. Finished 2026-11-25 07:32 CST. |
| Peak VRAM | 8K smoke PASS: 29.4 GB alloc / 42.5 GB reserved of 44.4 GB. 16K and 12K OOM on A40. 32K needs H200. |

This is a short-context R4 on the frozen v3 traces so it can be compared with 8K R5. It is not canonical 32K R4. Do not mix adapters.

## Next run

R4-shared-8k is on Delta scratch. **Stop `i-0deb392e437bfc0a4` (do not Terminate).** Next training is 8K R5 navigator then coder on the same frozen v3_8k windows (`scripts/slurm/r5_8k_watchdog.sh`). Do not start Anya's `scripts/delta/submit_r5.sh` (that uses `role_split_v1.jsonl` and has no resume). Do not start R3–R7 AWS evaluation until asked. Canonical 32K R4 remains unfinished (H200).
