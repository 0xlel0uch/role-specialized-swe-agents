# Upstream dependencies

Written 2026-10-23. Sources: already-cloned repos plus Hugging Face / GitHub **metadata only**. No weights, datasets, or Docker images were downloaded.

This file is a pin-and-access log, not a working environment.

## 1. Code we already have locally

| Artifact | URL | Local SHA | License | Notes |
|---|---|---|---|---|
| SWE-Gym | https://github.com/SWE-Gym/SWE-Gym | `b681068ca20628c6987b7416cc4cf03f06b77ba5` | Apache-2.0 | Docs + training scripts only. No task environments in-tree. |
| OpenHands (SWE-Gym fork) | https://github.com/SWE-Gym/OpenHands | `e644a2ca45c3623b27a7e6c169e3d479f0a87fbc` | MIT | `pyproject.toml` version `0.13.1`. **Do not swap for All-Hands `main`.** |
| SWE-Bench-Fork | https://github.com/SWE-Gym/SWE-Bench-Fork | **not cloned** | MIT | OpenHands eval extra is unpinned: `swebench = { git = "https://github.com/SWE-Gym/SWE-Bench-Fork.git" }`. Remote `main` as of this write was `242429c188fcfd06aad13fce9a54d450470bf0ac` (2025-01-27). That is **not** a verified install pin. |

OpenHands setup (from `Development.md`, unread as executed):

- Python **= 3.12**
- Poetry ≥ 1.8
- Docker (Mac: allow default socket)
- Node ≥ 18.17.1 (full UI; eval may not need it)
- `make build` then LLM `config.toml`

Official SWE-Gym one-task path: see `docs/setup_plan.md`. Official lite/full rollout scripts require `ALLHANDS_API_KEY` and RemoteRuntime.

## 2. Hugging Face artifacts (cards / API only)

All of the following are **public and ungated** unless noted. We have not downloaded them.

### 2.1 Backbone (B0)

| Field | Value |
|---|---|
| ID | `Qwen/Qwen2.5-Coder-7B-Instruct` |
| SHA (HF revision) | `c03e6d358207e414f1eca0bb1891e29f1db0e242` |
| License | Apache-2.0 |
| Arch | `Qwen2ForCausalLM` |
| Params (safetensors report) | 7,615,616,512 |
| Storage on hub | 15,231,271,864 bytes (~14.2 GiB) |
| Tokenizer files | present (`tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`) |
| Gated | no |

Do **not** download onto this 32 GB / 8 GB Mac.

### 2.2 Published 7B agent checkpoint (B1) — exists

| Field | Value |
|---|---|
| ID | `SWE-Gym/OpenHands-7B-Agent` |
| SHA | `97054e70501d79c27499518af5ce613be6278bcb` |
| Last updated | 2024-12-23 |
| Gated | no |
| Model card | **none** |
| License on hub | **not declared** (API tags are only `qwen2`, `region:us`) |
| Arch | `Qwen2ForCausalLM` / `qwen2` |
| Files | `config.json` + 4 shards named `model-0000{1-4}-of-00004_4.safetensors` |
| Storage on hub | 15,231,271,864 bytes (~14.2 GiB) |
| Tokenizer files | **absent** from the file list |

Implications, unverified until someone loads it on a GPU box:

1. B1 is **downloadable**. The open question is no longer “does the checkpoint exist?”
2. Missing tokenizer: serving will almost certainly need `Qwen/Qwen2.5-Coder-7B-Instruct`’s tokenizer. Confirm before calling it a drop-in.
3. Unusual shard suffix `_4.safetensors` may or may not load with stock `from_pretrained`. Compatibility is **untested**.
4. No hub license tag. Do not assume Apache-2.0 just because the base model is.
5. Evaluating this checkpoint is **not** a reproduction of their training procedure.

Related but **different** model: `OpenHands/openhands-lm-7b-v0.1` (later All-Hands recipe). Do not substitute it for B1.

### 2.3 Task datasets

| ID | Split / n | Download size | License | SHA | Schema (from hub, not a local sample) |
|---|---|---|---|---|---|
| `SWE-Gym/SWE-Gym` | `train` / **2438** | 43.6 MB | MIT | `bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb` | `instance_id`, `hints_text`, `patch`, `test_patch`, `created_at`, `problem_statement`, `repo`, `base_commit`, `version`, `PASS_TO_PASS`, `FAIL_TO_PASS` |
| `SWE-Gym/SWE-Gym-Lite` | `train` / **230** | 0.93 MB | *not in API tags* | `f70b1a29ab120eb0a0ee7a1deb029825e735b2b0` | same columns as SWE-Gym |
| `princeton-nlp/SWE-bench_Lite` | used by OpenHands `run_infer.sh` default | not fetched this session | SWE-bench terms | not pinned | eval set for B0 smoke test |
| `princeton-nlp/SWE-bench_Verified` | used by `eval-swebench-verified.sh` | not fetched this session | SWE-bench terms | not pinned | paper’s 7B numbers are on this set |

README vs hub count mismatch: SWE-Gym README says Lite = 234; hub says 230. Use hub `n` until we load the dataset.

`patch`, `test_patch`, and `FAIL_TO_PASS` are gold. They must never appear in live agent prompts. Keep them out of navigator/coder training inputs.

### 2.4 Released successful trajectories (training source)

| Field | Value |
|---|---|
| ID | `SWE-Gym/OpenHands-SFT-Trajectories` |
| SHA | `4aaa5a4a4b5861f4799d2336908760c190ac3b17` |
| License | MIT |
| Split | `train.success.oss` |
| n | **491** |
| Download | 10.4 MB parquet |
| Columns (hub) | `messages`: list of `{content: string, role: string}` |
| README | **empty** |

This is small enough to inspect later on CPU. We have **not** opened a row. Do not invent tool-call format, instance IDs, or role labels from the truncated hub preview.

Also public, not needed for B0–B4: `SWE-Gym/OpenHands-Verifier-Trajectories` (5.27k rows). Ignore until B5/B6.

SFT conversion notes (unread beyond the link): https://github.com/SWE-Gym/SWE-Gym/issues/9

## 3. Runtime / images (not pulled)

| Item | Source | Blocker on this Mac |
|---|---|---|
| Instance images | `xingyaoww/sweb.eval.x86_64.*` (Docker Hub); OpenHands pulls `sweb.eval.x86_64.<instance>` | x86_64 images, arm64 host, Docker daemon down, disk 32 GB free |
| RemoteRuntime | `https://runtime.eval.all-hands.dev` + `ALLHANDS_API_KEY` | key and cost unknown |
| SWE-Gym env constants | SWE-Bench-Fork (not cloned) | SHA unpinned |

Official OpenHands eval README: full Lite/Verified image caches want 200–500 GB. One instance is smaller; size unmeasured.

## 4. Training stack mentioned upstream (not installed)

SWE-Gym’s own training docs use **Modal**, 8 GPUs for full 32B SFT, Unsloth for the 32B verifier. That is **not** our default. Our plan is LoRA/QLoRA on 7B, on AWS, only after a memory benchmark and human approval.

`requirements.txt` in *this* repo stays empty until a combination is actually tested.

## 5. Unresolved incompatibilities

1. This laptop cannot run OpenHands + a 7B model + SWE-bench images.
2. Local Python is 3.9.13; OpenHands wants 3.12.
3. `SWE-Gym/OpenHands-7B-Agent` has no model card, no hub license, no tokenizer files, and nonstandard shard names.
4. OpenHands poetry extra for `swebench` has no commit pin.
5. RemoteRuntime access is unconfirmed.
6. Trajectory schema is column-level only. Action/tool format is unknown until Gate 2.
7. Lite instance count disagrees between README (234) and hub (230).

## 6. Minimal setup to *eventually* run one official task

Still not executing these. Order:

1. Linux x86_64 host with Docker and enough disk (AWS after a written quote), **or** a working `ALLHANDS_API_KEY`.
2. Python 3.12 + Poetry; `make build` in `external/OpenHands` at `e644a2ca`.
3. Record the resolved `SWE-Bench-Fork` SHA after first install.
4. `config.toml` pointing at a served `Qwen/Qwen2.5-Coder-7B-Instruct` (B0).
5. One `selected_ids` Lite instance; `run_infer.sh` with limit 1 (see `docs/setup_plan.md`).
6. `eval_infer.sh` on the resulting `output.jsonl`.

Success: `issue → tool actions → patch → official test outcome` plus recorded $ and runtime. Not a claim that we matched 1.8% / 10.6%.

## 7. Next cheap command (still $0)

The SFT parquet is 10.4 MB. **Do not download it until you say so.** The next free step is either:

```bash
# confirm src/data is now trackable
git check-ignore -v src/data/__init__.py || echo "not ignored"
```

or, if approved, a **schema-only** pull of `SWE-Gym/OpenHands-SFT-Trajectories` (one split, CPU, ~10 MB) and a parser smoke test. No 7B weights.
