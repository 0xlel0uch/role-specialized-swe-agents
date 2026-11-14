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

### LiteLLM installation compatibility fix

The upstream lock pins `litellm==1.52.5`, which is no longer available from PyPI.
`04_setup_openhands.sh` now uses `install_openhands_deps.py` to install **1.53.1**
from a temporary copy of the lock, with PyPI's SHA256 hashes. Its core dependency
requirements match 1.52.5's locked requirements. Every other package pin, including
the SWE-bench harness commit, stays unchanged. The original `pyproject.toml` and
`poetry.lock` are never edited; the helper checks for prior edits before installing.
No dependency resolution or `poetry update` is performed.

The runtime Docker image performs a separate dependency installation. Before the
agent starts, `06_run_one.sh` uses `prepare_runtime_image.py` to generate the
upstream build context, apply the same lock overlay to its copied `poetry.lock`,
and build under `role-specialized/openhands-runtime-litellm1531-v3`. OpenHands uses
that namespace to find and reuse the prepared image. Original upstream images
are not reused or overwritten. Full Docker output is saved in
`~/work/logs/build-<run_id>.log`; a failed build stops before agent retries.
The build time remains included in inference/setup timing. Source files in the
upstream checkout are never patched. Each result records `runtime_image_repo`.
The copied Dockerfile also disables Poetry cache-cleanup confirmation and passes
`--yes` to micromamba cleanup. Without these flags, cleanup can loop on
`Delete ... entries? ... Aborted` when Docker's build stdin is closed.

### Workspace directory-listing correction (runtime v3)

The fork links `/workspace/<repo>` to `/testbed`. In pinned `openhands-aci==0.1.0`,
the editor's directory view runs `find <path> ...`, which lists only the symlink
itself when given this workspace path. The observed xarray pilot displayed no
repository contents for this reason. `patch_runtime_editor.py` changes this to
`find -H <path> ...` inside the image, following the starting symlink while
preserving hidden-file filtering and not traversing nested symlinks.

Image construction now runs the actual public `file_editor` against a temporary
repository and workspace symlink, checking directory/file views and filtering.
The build fails if the source version/pattern differs or this check fails.
Look for `PASS: editor lists workspace symlink contents` in the build log.
The `v3` namespace prevents reuse of the earlier runtime image, and result rows
record `runtime_editor_patch=find-H-v1`. This is a documented runtime-tool change
from the pinned upstream setup, not evidence of an exact paper reproduction.

Preserve all v2 pilot outputs. Use fresh names such as
`pilot3fixed-b1-<issue>` and `pilot3fixed-b0-<issue>` for a separate corrected pilot
on the same task list. Do not merge the old and corrected pilot measurements.

After a failed LiteLLM install, update this project to include the fix and rerun:

```bash
cd ~/role-specialized-swe-agents/scripts/aws_eval
bash 04_setup_openhands.sh
```

Existing successful package installations are reused. Setup finishes by checking
that OpenHands' LLM class imports with LiteLLM 1.53.1 and that both arm configs use
text-based tool calls. `06_run_one.sh` records the installed `litellm_version` in
each result. This is an explicit dependency deviation from the upstream baseline;
local lock checks do not establish successful GPU inference on AWS. Running a plain
upstream `poetry install` would request the unavailable 1.52.5 again; use `04`.

Artifact metadata: https://pypi.org/pypi/litellm/1.53.1/json.

### vLLM tokenizer compatibility fix

vLLM 0.8.5 declares `transformers>=4.51.1` without an upper bound. Newer
Transformers releases can remove the `all_special_tokens_extended` API it uses,
causing startup to fail before serving. `vllm-requirements.txt` pins Transformers
4.51.3 alongside vLLM 0.8.5; setup installs them together, and `02` checks the
versions and API before model loading. This addresses tokenizer compatibility;
GPU model loading and generation still require validation on the instance.

To repair an existing serving environment without rerunning system setup:

```bash
cd ~/role-specialized-swe-agents
export PATH="$HOME/.local/bin:$PATH"
uv pip install --python "${WORK:-$HOME/work}/venv-vllm/bin/python" \
  -r scripts/aws_eval/vllm-requirements.txt
uv pip check --python "${WORK:-$HOME/work}/venv-vllm/bin/python"
```

Upstream requirements: https://github.com/vllm-project/vllm/blob/v0.8.5/requirements/common.txt.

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
Harness grading takes precedence over agent errors. Loop detection and iteration
limits remain in the `error` field but are not infrastructure failures by
themselves: a graded patch is resolved/unresolved, and no patch is empty-patch.
Earlier result rows written before this correction retain their original labels;
consult their saved `report.json` for the official outcome.

## 2. After one issue works

Validate the conversion/test/grading path before scaling model runs. From
`external/OpenHands`, using the already-built Sphinx test environment:

```bash
poetry run python ../../scripts/aws_eval/07_check_harness.py sphinx-doc__sphinx-11445
```

This makes no model calls. It runs the dataset's reference fix (must resolve)
and a nonempty unrelated-file patch (must not resolve), through the same
OpenHands output converter and pinned SWE-bench harness. Each control has a fresh
run ID and isolated test container. Checks require successful patch application,
all expected pass-to-pass tests passing, all required regression tests passing
for the reference fix, and a regression failure for the unrelated patch. Merely
getting `resolved: false` from a broken test environment cannot pass the check.

Evidence and reference patches stay under `~/work/harness_controls/<session>/`,
outside model outputs. Full harness logs stay in OpenHands' `logs/run_evaluation/`
under separate `control-...` IDs. Results are never appended to `runs.jsonl`.
Do not expose control/reference patches to agents. Expected final message:
`PASS: reference resolves; unrelated patch does not.` If either control fails,
inspect the saved `summary.json`, grading report and test output before scaling.
This checks one issue's harness path, not every repository or the entire agent.

### Matplotlib 24026 test-image repair

The locally rebuilt test image was observed to contain pandas 3.1.0 and NumPy
1.25.2; pandas import fails because it requires NumPy >=2.0.2. The reference fix
passed both regression tests but had 13 pandas-related existing-test errors.
Those grades must not be treated as model-caused regressions.

From OpenHands' Poetry environment, run:

```bash
poetry run python ../../scripts/aws_eval/08_repair_matplotlib_image.py
poetry run python ../../scripts/aws_eval/07_check_harness.py matplotlib__matplotlib-24026
```

The repair refuses unexpected package versions. It backs up the original image,
derives a new one with `pandas==1.5.3` using `--no-deps`, and requires successful
imports with unchanged NumPy 1.25.2 before moving the harness tag. Evidence under
`~/work/harness_repairs/<session>/repair.json` records both image IDs and the backup
tag. No host packages or agent runtime images change. This is a documented test
environment deviation, scoped only to `matplotlib__matplotlib-24026`.
If pandas 1.5's required `pytz` dependency is absent, the repair also installs
`pytz==2023.3` and records that addition; existing pytz versions are retained.
The import check alone does not validate grading: both fresh controls must pass.
Control evidence records the actual test-image ID and labels. Afterward, retest
saved B0/B1 patches under fresh evaluation IDs, preserving all original results.
New `06` summaries also record `test_image_id`. The repair is explicit rather
than automatically applied to other tasks or newly built environments.

To restore the old harness tag, use the recorded `backup_tag` in:
`docker tag <backup_tag> sweb.eval.x86_64.matplotlib__matplotlib-24026:latest`.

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

## Full 500-issue evaluation

The resumable paired B0/B1 runner is documented in
[final-evaluation-runner.md](../../docs/replication/final-evaluation-runner.md).
Its public task manifest is pinned to all 500 Verified issues. The selected
`configs/evaluation/verified500.prebuilt-30turns.json` protocol keeps this repo's
existing B0/B1 model settings, limits agent episodes to 30 turns, and evaluates all 500 issues per arm. It
reuses prebuilt repository images for grading after per-issue controls, avoiding
the separate grading-image build. OpenHands runtime preparation remains. Historical
paper-replication questions do not block this selected configuration. Use
`06_run_one.sh` for pilots, not as the full batch runner.
