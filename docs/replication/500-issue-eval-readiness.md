# B0/B1 evaluation on all 500 Verified issues

**Selected scope, November 12, 2026:** the user chose all 500 issues with the
existing repository settings. That protocol is now explicit in
`configs/evaluation/verified500.repo-settings.json`; see the
[current runbook](final-evaluation-runner.md). Historical exact-replication
questions below remain reference notes and do not block this selected run.

Scope selected by the user: all 500 SWE-bench Verified test instances for B0 and
the same 500 for B1 (1,000 agent episodes total). No LoRA adapter. This document
is preparation, not a record that a final batch has launched.

## Validated pilot evidence

- Both pinned model checkpoints served through the existing vLLM environment.
- Runtime v3 fixes the starting-symlink directory view and includes an actual
  public-editor check during image construction.
- Corrected three-issue pilot produced nonempty patches and executable grades.
- Sphinx reference and unrelated-patch controls passed.
- Matplotlib reference/unrelated controls passed after a recorded pandas-only
  test-image repair (plus pytz if absent).
- Saved Matplotlib patches were regraded without new inference: B1 resolved,
  B0 unresolved. Earlier grades and `runs.jsonl` rows remain historical evidence.
- Corrected pilot outcomes: B0 0/3, B1 1/3. These are not benchmark estimates.

The successful controls establish the checked conversion/test/grading paths;
they do not establish exact equivalence to the published evaluation setup.

## Protocol questions to resolve before final inference

1. **Agent revision.** The paper specifies CodeActAgent 2.1. The released
   SWE-Gym instructions show 2.2 examples, and our author-fork checkout
   `e644a2ca45c3623b27a7e6c169e3d479f0a87fbc` implements 2.2. Local history contains
   the 2.2 introduction at `966da7b7c816d77e0477fa1da30837fa867a18b9` and a 2.1
   parent, `f0af90bff3aa5214eb88e7d1f5ef39c392058af2`. The parent is only a
   historical candidate, **not a verified paper-run commit**. Compare prompts,
   parsers, tools, context handling and stopping rules before choosing a pin.
   Do not switch the working pilot checkout speculatively.
2. **Serving.** The released serving script pins SGLang 0.3.6; our pipeline uses
   vLLM 0.8.5. Validate the original serving stack separately on the approved
   host before changing it. Verify tokenizer, chat formatting, greedy decoding,
   output limits, stop sequences and generation defaults. Temperature 0 alone
   does not prove equivalence across engines.
3. **Runtime and grading path.** Released rollout/eval scripts use RemoteRuntime
   and the historical GCR image namespace. Our runner uses local Docker and
   `swebench.harness.run_evaluation`. The released remote evaluator instead runs
   `evaluation/swe_bench/eval_infer.py`, using the fork's test specification and
   grader inside its runtime. Compare those paths and record image digests.
   Shared grading code does not imply identical installed test dependencies.
4. **Necessary repairs.** Track LiteLLM 1.53.1, the editor correction and the
   Matplotlib pandas pin explicitly. Recover historical artifacts where possible;
   do not present compatibility repairs as unchanged original environments.

Matching documented settings: Qwen2.5-Coder-7B-Instruct for B0, the released
SWE-Gym/OpenHands-7B-Agent for B1, Verified test split, greedy temperature 0,
100-turn and 32K-context bounds. Exact final protocol remains unverified until
the items above are closed or transparently listed as unresolved differences.

## Engineering launch gates

- Freeze the dataset revision and a sorted manifest of exactly 500 unique IDs.
  Preserve the dataset fingerprint and hashes of issue/base-commit/test metadata,
  without placing reference patches in agent inputs. No sampling/replacement of
  troublesome tasks. Both arms use the same manifest and protocol hash.
- Record model/tokenizer revisions, scaffold/harness commits, package versions,
  actual request settings, runtime/test image IDs and all repair provenance.
- Implement a batch runner with durable state per arm/task/stage. Resume a saved
  patch's grading without regenerating it; never duplicate completed episodes.
  Keep infrastructure errors separate from unresolved patches and agent stops.
  The current shell loop and `06_run_one.sh` are pilot tools, not this runner.
- Verify recovery on the existing pilot artifacts: restarting must not generate
  a second attempt or append a duplicate result. Keep new evaluation/regrade IDs
  and retain the link to the original trajectory and patch.
- Run bounded final-stack pilots for both arms after protocol changes; repeat
  positive/negative controls for materially changed test environments. Preserve
  pilot outputs separately and do not select tasks based on model success.
- Budget disk use. Retaining 500 base/task/runtime/test images on the existing
  500 GB volume has not been shown feasible. Design bounded cache retention and
  paired task chunks; preserve logs, patches and provenance before eviction.
  Avoid indiscriminate Docker pruning.
- Bound build/solver and test execution time, saving blocked stages for repair
  and resume. Do not silently score an unexecuted test as a model failure.
- Run detached from SSH with durable logs, a stop procedure and a spending/time
  cap. Automatically stop additional launches when the cap is reached, while
  preserving the current task's evidence. Do not apply a per-task shutdown hook.
- Reconcile all 500 task outcomes per arm, reporting unresolved infrastructure
  cases explicitly rather than dropping them from the denominator unnoticed.

## Budget evidence

User-provided instance rate: $1.1008/hour. Corrected pilot totals before the
Matplotlib repair/regrade: B0 2,497 seconds and B1 3,878 seconds for three tasks
each. Linear extrapolation gives approximately **295.1 instance-hours / 12.3
days / $324.89 compute** for 500 issues per arm at sequential pilot throughput.

This is only a planning calculation: three tasks are not representative, first
builds inflated times, and long-running solvers, concurrent execution and model
reloads can change the total substantially. It excludes earlier spending,
startup/idle time, storage, transfers and further validation. Confirm remaining
credits and an explicit run budget before launching; do not treat the original
$450 course credit allocation as the current available balance.

## Sources checked

- Paper: https://nlp.cs.berkeley.edu/pubs/Pan-Wang-Neubig-Jaitly-Ji-Suhr-Zhang_2025_SWEGym_paper.pdf
- Released instructions: `replication/SWE-Gym/docs/OpenHands.md` at
  `b681068ca20628c6987b7416cc4cf03f06b77ba5`.
- Released server: `replication/SWE-Gym/scripts/serving/serve_sglang.py`.
- Author-fork scripts: `scripts/rollout-eval-verified.sh`,
  `scripts/eval-swebench-verified.sh`, `evaluation/swe_bench/eval_infer.py` at
  `e644a2ca45c3623b27a7e6c169e3d479f0a87fbc`.
- Observed controls, model runs and repairs supplied in this session from AWS.
