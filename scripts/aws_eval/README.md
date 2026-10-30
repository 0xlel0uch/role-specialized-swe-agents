# Gate 3 on AWS: one SWE-bench issue, end to end (Member A)

Runs **B0** (`Qwen/Qwen2.5-Coder-7B-Instruct`) and **B1** (`SWE-Gym/OpenHands-7B-Agent`) under one
protocol, as `CURSOR_CONTEXT.md` Gate 3 asks: B0 first, then B1, identical settings.

- Scaffold: SWE-Gym's OpenHands fork `e644a2ca` in `external/OpenHands`, CodeActAgent v2.2
- Harness: SWE-Gym's SWE-bench fork, resolved by the fork's `poetry.lock` to `e4408172`
- Model: served locally with vLLM 0.8.5, at the hub revisions pinned in `docs/upstream_dependencies.md`
- Runtime: local Docker on the instance (no `ALLHANDS_API_KEY` / RemoteRuntime needed)
- Default protocol: SWE-bench Verified, temperature 0, up to 100 turns, 32K context (the paper's 7B setting)

**Acceptance (Gate 3):** `issue → tool actions → patch → official test outcome` from one documented
command, plus recorded runtime and $. A pilot does not claim the published 1.8% / 10.6%.

## 0. Before launching (budget: $40 setup cap)

1. Set an AWS Budget alert, and agree who stops the instance.
2. Launch:

| Setting | Value |
| --- | --- |
| Instance | `g5.2xlarge` (A10G 24GB, 8 vCPU, 32GB RAM). Parallel runs later want more CPU/RAM (`g5.4xlarge`, `g6e.2xlarge`), not more GPU. |
| AMI | Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04): drivers, Docker, NVIDIA container toolkit |
| Root volume | 500GB gp3 (Docker images + HF cache) |
| IAM role | **None**, or IMDSv2 required with hop limit 1. Task containers run untrusted repo code and must not reach instance credentials. `01_setup_instance.sh` checks this. |
| Security group | SSH only. vLLM listens on 127.0.0.1. |

3. Stop the instance whenever you aren't running something.

## 1. Run

```bash
git clone <repo> && cd role-specialized-swe-agents/scripts/aws_eval

./01_setup_instance.sh            # uv, Python 3.12, poetry, vLLM; container credential check
docker login                      # anonymous Docker Hub pulls are rate-limited
./04_setup_openhands.sh           # fork @ e644a2ca into external/OpenHands, config.toml with [llm.b0], [llm.b1]

export GPU_DOLLARS_PER_HOUR=1.212 # the instance's current on-demand price

# B0
ARM=B0 tmux new -d -s vllm ./02_serve_model.sh
tail -f ~/work/logs/vllm-B0.log   # wait for "Application startup complete" (first start downloads ~15GB)
ARM=B0 ./03_smoke_test.sh         # endpoint up; two temp-0 answers should be identical
ARM=B0 ./06_run_one.sh django__django-11099

# B1, same issue, same settings
tmux kill-session -t vllm
ARM=B1 tmux new -d -s vllm ./02_serve_model.sh
ARM=B1 ./03_smoke_test.sh
ARM=B1 ./06_run_one.sh django__django-11099
```

`06_run_one.sh` refuses to run if the served model doesn't match `ARM` or the issue isn't in the
dataset. It pulls the one image it needs, runs the agent, runs the official tests, and prints:

```
django__django-11099  [B0]
  status              resolved   (patch: 3 lines)
  agent loop            10.0 min   (4 LLM calls)
  container setup        5.0 min   (first run per image builds a runtime image)
  test execution         3.0 min
  ...
  cost @ $1.212/h   $0.3636 per issue (concurrency 1, upper bound)
```

(Format only; these numbers are from the unit-test fixture, not a real run.)

Each run appends one line to `experiments/gate3/runs.jsonl` with the provenance fields from
`CURSOR_CONTEXT.md` §11: `run_id`, `experiment_id`, `model_repo`, `model_revision`,
`openhands_commit`, `swebench_harness_commit`, `dataset`, `max_iter`, `gpu_type`, `repo_commit`,
plus status, tokens, seconds, and $. Raw trajectories stay in `external/OpenHands/evaluation/evaluation_outputs/` (gitignored).

**Status values:** `resolved`, `unresolved`, `empty-patch`, `test-env-failed` (harness error),
`infrastructure-failed` (agent/runtime error), `not-test-run`.

## 2. After one issue works

1. Run 3–5 more fixed issues per arm, so the per-issue time and $ aren't one lucky case.
2. Freeze the task manifest (once, then commit it):
   ```bash
   cd external/OpenHands
   poetry run python ../../scripts/make_task_manifest.py --n 100 --seed 10423 --out ../../experiments/manifests/verified_100
   ../../scripts/aws_eval/05_pull_images.sh ../../experiments/manifests/verified_100.txt
   ```
3. Estimate the full B0/B1 cost from `runs.jsonl` and get approval before launching it (§8).

## Decisions to record in `docs/decisions.md`

Proposed; these need a human to confirm and log them:

1. **Serving:** vLLM 0.8.5 (decisions.md lists vLLM vs SGLang as undecided). SWE-Gym used SGLang 0.3.6;
   both decode greedily at temp 0, but small numeric differences can change individual trajectories.
   Record it as a deviation.
2. **Protocol:** SWE-bench Verified / 100 turns (the paper's setting). `docs/setup_plan.md` proposed
   Lite / 30 turns for the first smoke test; that is one override away
   (`DATASET=princeton-nlp/SWE-bench_Lite MAX_ITER=30`).
3. **Smoke-test issue:** `django__django-11099`.
4. **SWE-bench harness pin:** `e440817248cf29bee71ca9ab3c3a762177ab8f7c`, from the fork's `poetry.lock`
   (`resolved_reference`). This closes open item 4 in `docs/upstream_dependencies.md`. It is not the
   fork's current `main` (`242429c`), which is what that file recorded.
5. **Instance type:** `g5.2xlarge` for Gate 3.

## Why it is set up this way

- **Served model names** `qwen25-coder-7b-b0` / `swe-gym-7b-b1`. For names containing `gpt-4o` or
  `claude-3-5` the fork sends native tool calls. For anything else it describes the tools in the prompt
  and parses text replies, the format SWE-Gym's trajectories use. `04_setup_openhands.sh` asserts this.
- **`--generation-config vllm`** stops vLLM from applying Qwen's default `repetition_penalty=1.05`,
  which SWE-Gym's SGLang server didn't apply.
- **Base Qwen tokenizer for both arms.** The B1 repo has no tokenizer files; SWE-Gym's own serving
  script passes the base tokenizer the same way.
- **One image per issue.** The agent runs on `xingyaoww/sweb.eval.x86_64.<id>` and the harness tests on
  `sweb.eval.x86_64.<id>:latest`; `05_pull_images.sh` pulls the first and tags it as the second.

## Untested parts (first run will tell)

- B1's nonstandard shard names (`model-0000N-of-00004_4.safetensors`). vLLM loads every
  `*.safetensors` file in a repo with no index file, so this should work; if `02` fails to load, this is why.
- The arm64-vs-x86 issue from `docs/setup_plan.md` doesn't apply: g5 instances are x86_64.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `permission denied ... docker.sock` | Log out and back in after `01` adds you to the docker group. |
| `FAIL: containers can reach the instance metadata service` | Run the `modify-instance-metadata-options` command it prints, or detach the IAM role. |
| `toomanyrequests` on pull | `docker login`. |
| vLLM CUDA out of memory at start | Lower `--gpu-memory-utilization` to 0.85 or add `--max-num-seqs 4`. |
| Agent stops with a context-length error | Expected for some issues (the paper also caps at 32K); counts as a failed issue. |
| `run_infer.sh` complains about uncommitted changes | Something besides `config.toml` changed in `external/OpenHands`. Check `git status` there. |
| Rerunning an issue skips it | The fork resumes from an existing `output.jsonl`. Pass a new experiment name: `./06_run_one.sh <id> <name>`. |
