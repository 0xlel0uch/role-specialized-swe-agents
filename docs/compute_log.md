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

## Next run (R2)

One shared QLoRA pass over the same 491 trajectories (`configs/lora/shared-qlora-7b.yaml`): `max_steps=491`, `gradient_accumulation_steps=8` → 61 optimizer updates. Still not role-split R4. Still not 32K.
