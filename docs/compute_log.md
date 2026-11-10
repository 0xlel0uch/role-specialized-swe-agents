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

## Next run

Role-split R4 is blocked on Member C role labels. Do not start another GPU job without `scripts/train_lora_gpu.sh`.
