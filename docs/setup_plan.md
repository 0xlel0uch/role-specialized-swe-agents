# Setup plan — one SWE-Gym / SWE-bench task

Status: **plan only**. Written 2026-10-23 after a CPU-only repo audit. Nothing in this file has been installed, downloaded, or executed beyond reading already-cloned docs.

This is **not** a claim that the evaluation harness works on this machine.

## 1. What we verified locally

| Check | Observation |
|---|---|
| Repo path | `/Users/sameermemon/Desktop/role-specialized-swe-agents` |
| Branch | `feat/swe-gym-baseline` @ `f14b410` |
| Our code | Scaffold only. Empty `src/` packages, empty `requirements.txt`, one-line README. |
| `external/SWE-Gym` | Present. `https://github.com/SWE-Gym/SWE-Gym.git` @ `b681068ca20628c6987b7416cc4cf03f06b77ba5` (2025-07-29), `main` clean |
| `external/OpenHands` | Present. `https://github.com/SWE-Gym/OpenHands.git` @ `e644a2ca45c3623b27a7e6c169e3d479f0a87fbc` (2025-02-19), `main` clean. `pyproject.toml` version `0.13.1` |
| Python | 3.9.13 (`/Users/sameermemon/opt/anaconda3/bin/python3`). OpenHands requires **Python 3.12** |
| Docker CLI | 28.0.1. **Daemon not running** (`unix:///Users/sameermemon/.docker/run/docker.sock`) |
| Host | macOS, **arm64**, 8 GB RAM, **32 GB free** disk |
| Cost so far | $0 |

`.gitignore` correctly ignores `external/`. It also ignores any path named `data/`, which currently hides `src/data/__init__.py`. See `docs/decisions.md`.

## 2. Pinned upstream (do not silently upgrade)

Official SWE-Gym reproduction says results were obtained on **this OpenHands fork**, not All-Hands `main`. Notable performance differences are expected on newer OpenHands.

| Repo | URL | SHA we have | License |
|---|---|---|---|
| SWE-Gym | https://github.com/SWE-Gym/SWE-Gym | `b681068ca20628c6987b7416cc4cf03f06b77ba5` | Apache-2.0 |
| OpenHands (SWE-Gym fork) | https://github.com/SWE-Gym/OpenHands | `e644a2ca45c3623b27a7e6c169e3d479f0a87fbc` | MIT |
| SWE-Bench-Fork (eval dep in OpenHands poetry extra) | https://github.com/SWE-Gym/SWE-Bench-Fork | **not cloned; SHA not pinned yet** | unknown to us |

Docs actually read:

- `external/SWE-Gym/README.md`
- `external/SWE-Gym/docs/OpenHands.md`
- `external/OpenHands/Development.md`
- `external/OpenHands/evaluation/README.md`
- `external/OpenHands/evaluation/swe_bench/README.md`
- `external/OpenHands/pyproject.toml`
- `external/OpenHands/scripts/rollout-swe-train-lite.sh`
- `external/OpenHands/scripts/eval-swebench-verified.sh`

Published SWE-Gym numbers (paper/README, **not our measurements**): 1.8% zero-shot and 10.6% fine-tuned resolve rate for the 7B model on SWE-bench Verified under their setup. A one-task smoke test cannot claim those numbers.

## 3. What “one official task” actually requires

Two supported paths exist. Official SWE-Gym rollout/eval **scripts default to RemoteRuntime**.

### Path A — official SWE-Gym scripts (RemoteRuntime)

From `external/SWE-Gym/docs/OpenHands.md` and `scripts/rollout-swe-train-lite.sh`:

1. OpenHands Python 3.12 + Poetry env (`make build` per `Development.md`).
2. `config.toml` with an LLM group (OpenAI-compatible endpoint or API model).
3. `ALLHANDS_API_KEY`, plus:
   - `RUNTIME=remote`
   - `SANDBOX_REMOTE_RUNTIME_API_URL=https://runtime.eval.all-hands.dev`
   - `EVAL_DOCKER_IMAGE_PREFIX=us-central1-docker.pkg.dev/evaluation-092424/swe-bench-images`
4. Their lite rollout script hard-codes `EVAL_LIMIT=2000`, `NUM_WORKERS=64`, dataset `SWE-Gym/SWE-Gym-Lite` split `train`. That is **not** a one-task smoke test. We would have to call `run_infer.sh` ourselves with limit `1`.

RemoteRuntime is documented as limited beta (“contact Xingyao”). We have **not** confirmed we can obtain a key, nor what it costs.

### Path B — local Docker (OpenHands SWE-bench harness)

From `evaluation/swe_bench/README.md`, after Docker is up and OpenHands is built:

```bash
cd external/OpenHands
# requires config.toml LLM group named e.g. llm.eval
./evaluation/swe_bench/scripts/run_infer.sh llm.eval HEAD CodeActAgent 1 30 1 princeton-nlp/SWE-bench_Lite test
```

Optional: pin a single `instance_id` via `evaluation/swe_bench/config.toml`:

```toml
selected_ids = ['<one-real-instance-id-from-the-dataset>']
```

Then evaluate the resulting `output.jsonl`:

```bash
./evaluation/swe_bench/scripts/eval_infer.sh $OUTPUT_JSONL <instance_id> princeton-nlp/SWE-bench_Lite test
```

Official notes:

- Instance images are **x86_64** (`sweb.eval.x86_64.<instance>` / `xingyaoww/sweb.eval.x86_64.*`).
- Full Lite/Verified image pulls want **200–500 GB**. One instance is smaller; exact size is unmeasured.
- Default agent is `CodeActAgent`, default `max_iter` in `run_infer.sh` is 100 if omitted; the README example uses 30.
- Model serving is separate. SWE-Gym’s own training/serving docs use **Modal + multiple GPUs**, not this laptop.

### Why this Mac cannot run Path B today

1. Docker daemon is down.
2. Host is **arm64**; official images are **x86_64**. QEMU emulation is untested here and often fails for SWE-bench images.
3. **8 GB RAM** cannot host `Qwen/Qwen2.5-Coder-7B-Instruct` plus Docker plus the agent.
4. **32 GB free** is too tight for even a cautious image pull + model weights (~15 GB for 7B) + runtime.
5. Python is 3.9, not 3.12.

So: **do not try a real SWE-bench episode on this laptop.** The reliable one-task run belongs on a Linux x86_64 machine (AWS, after approval) or RemoteRuntime (if we get a key and accept its cost).

## 4. Smallest reliable sequence

Gates below match `CURSOR_CONTEXT.md`. Stop for review at each gate.

### Gate 0 — done (this session)

Repo audit. No installs.

### Gate 1a — these two docs (this PR-sized step)

`docs/setup_plan.md` and `docs/decisions.md` only.

### Gate 1b — done this session (metadata only)

1. `.gitignore` `data/` → `/data/` applied. `src/data/__init__.py` is trackable.
2. Hugging Face cards/API inspected; findings in `docs/upstream_dependencies.md`.
3. B1 checkpoint **exists**: `SWE-Gym/OpenHands-7B-Agent` (~14.2 GiB, ungated, no model card, no tokenizer files in the listing). Not downloaded.

### Gate 1c — cheap local toolchain only (ask first)

If approved, on this Mac:

1. Create a **Python 3.12** conda/mamba env (do not overwrite the 3.9 base).
2. Install Poetry ≥ 1.8.
3. Start Docker Desktop and run `docker info` only.
4. **Do not** `make build` in OpenHands until we know disk headroom. `make build` installs the full app (Node, runtime images) and is easy to regret on 32 GB free.

Success: `python --version` prints 3.12.x and `docker info` shows a running daemon. Still $0 unless Docker Desktop updates itself.

### Gate 2 — trajectory schema (CPU, small download)

After 1b, download **one or a few** trajectory records, not the full SFT dump. Write a parser + tests. Target: `docs/trajectory_schema.md`.

### Gate 3 — one-task B0 (costs money or a third-party runtime)

Only after explicit approval. Preferred first smoke test:

| Item | Value |
|---|---|
| Experiment | **B0** (unmodified `Qwen/Qwen2.5-Coder-7B-Instruct`) |
| Scaffold | SWE-Gym OpenHands fork @ `e644a2ca` |
| Dataset | `princeton-nlp/SWE-bench_Lite` `test`, **one** `selected_ids` instance |
| Agent | `CodeActAgent` |
| Limits | `max_iter=30`, `num_workers=1`, temperature recorded from `config.toml` |
| Host | Linux x86_64 with GPU **or** RemoteRuntime + a served 7B endpoint |
| Budget | comes out of the $40 setup cap; estimate from instance price **before** launch |

Do **not** start from `rollout-swe-train-lite.sh` (2000 tasks / 64 workers). Call `run_infer.sh` with limit 1.

Success for Gate 3: one documented command that produces `issue → tool actions → patch → official test outcome`, plus recorded runtime and approximate $. Published 1.8% / 10.6% are **not** claimed from this run.

## 5. Likely obstacles (do not paper over)

- SWE-Gym official scripts assume `ALLHANDS_API_KEY` and a remote eval cluster we may not have.
- SWE-bench images are x86_64; this Mac is arm64.
- OpenHands `swebench` poetry extra points at `SWE-Gym/SWE-Bench-Fork` with no commit pin in `pyproject.toml` (`swebench = { git = "https://github.com/SWE-Gym/SWE-Bench-Fork.git" }`). We must record the resolved SHA after first install.
- 7B inference needs a GPU box or a paid API. Local 8 GB RAM is out.
- Disk: one instance image + 7B weights can exceed remaining 32 GB.
- Course deadline pressure (proposal Nov 5) argues for **schema inspection + one AWS/Remote smoke test**, not local heroics.

## 6. What to run next

Still $0. Confirm the ignore fix, then stop:

```bash
git check-ignore -v src/data/__init__.py || echo "not ignored"
```

Success: the path is **not** ignored.

If you approve Gate 2, next is a schema-only ~10 MB pull of `SWE-Gym/OpenHands-SFT-Trajectories` and a parser that prints field names, not full dumps. Not `make build`. Not 7B weights. Not AWS.
