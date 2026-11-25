# R3 / R4 / R5: canonical role pipeline

The implementation uses one navigator → coder handoff and one conversation and
sandbox per issue. These run definitions supersede older B3/B4 or R4–R7 naming:

| Run | Navigator route | Coder route |
|---|---|---|
| R3 | Qwen2.5-Coder-7B-Instruct, no adapter | same base model |
| R4 | shared LoRA | same shared LoRA |
| R5 | navigator LoRA | separate coder LoRA |

The base revision, handoff prompt, total 30-turn budget, sampling and inference
context policy are common. Two rank-16 adapters have twice the adapter capacity
of one rank-16 adapter; this is a data-matched comparison, not a capacity- or
compute-matched claim. The existing R2 adapter is historical, not an R4 adapter.

## Canonical source and archive

`src/data/role_split.py` owns action parsing, the boundary, teacher-grounded
handoff labels and prompt construction. `configs/roles/role_protocol_v2.json` is
the single source of truth for the tool description, schema, acknowledgment and
role note. Both training and inference call `augment_system` with this file.
Protocol v2 adds a generic worked inspect → handoff → edit → validation → finish
example after the first live R3 smoke exposed repeated malformed parameter tags.
It is masked system context in training and the same system context at inference.
It contains no evaluation issue or reference solution. All 469 trajectories and
supervised role targets remain unchanged; window boundaries/counts were re-audited.
The pre-v2 export is archived at `data/role_split_v3_pre_protocol_v2_20261122/`.
Run configs pin the new protocol hash, so old protocol data/adapters are rejected.

Earlier incompatible local prototypes were preserved in
`data/development_archive/phase-v2-before-consolidation.tar.gz`. Their original
exports remain under ignored `data/`; they are not current training inputs. There
is no second active gold-file-based successful-trajectory splitter.

## Boundary and handoff

Each successful trace is cut at its first detected source-file edit. Navigator
supervision includes pre-edit actions and the constructed handoff. The first edit
and every later assistant action are coder supervision, including later reads.
Creation, modification and undo of reproduction/scratch files do not trigger the
cut. Scratch files created during navigation are remembered. Production module
names such as `dvc/command/repro.py` remain source files; `/testbed/pkg/a.py` keeps
its package path. Explicit repository roots prevent unrelated absolute paths from
being mistaken for source paths. These are deterministic heuristics; arbitrary
side effects hidden inside scripts cannot be inferred perfectly from text.

For successful traces, handoff files are teacher-edited files that were
successfully inspected before the boundary. Gold patch contents are not used.
The first edited file must be among them. Line ranges require an unambiguous
old-string match in pre-edit numbered lines, or an observed insertion point;
there is no fallback to later edit results. Functions come from observed source.
An unknown range remains absent rather than invented. This can legitimately
identify a teacher fix in a different file from the reference patch.

## Export with all retained trajectories in training

```bash
python3 scripts/split_role_trajectories.py \
  --input data/openhands_sft.jsonl \
  --tasks data/swe_gym_task_metadata.jsonl \
  --output data/role_split_v3
```

The input is the local 491-row successful SWE-Gym SFT export. The tasks JSONL is
SWE-Gym training metadata, pinned at
`bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb`. Task matching uses the exact PR
text plus repository/version, never a fuzzy match. Ambiguous/unmatched issues are
review records, not guessed labels. No SWE-bench evaluation traces are trained on.
The legacy `python -m src.data.role_split` row writer is still available for
inspection/failure-data experiments; it is not the canonical train/validation
export and must not replace this command for R4/R5.

Current export: **469 trajectories / 280 issues** retained; 22 review records
(13 no edit, 4 unmatched/ambiguous tasks, 5 first edited file not inspected).
All **469 trajectories are used for training**, with no validation holdout.
Empty validation manifests remain for format compatibility. The exporter defaults
to `--validation-fraction 0`; an issue-grouped holdout is available only by
explicitly choosing a nonzero fraction for a separate experiment. The previous
437/32 export is preserved locally at
`data/role_split_v3_holdout_20261122/`. The 22 review records remain excluded;
removing the holdout does not guess missing labels or add evaluation data.

Outputs include one trajectory store, per-role indexed manifests, an audit,
protocol snapshot, original system template and source hashes. Copy the complete
directory to a training host. Export refuses to overwrite an existing directory.
A protocol/source mismatch is rejected by the loader. Old phase-v2 manifests are
not accepted by the current pipeline.

## Loss and context

Shared, navigator and coder views use the same augmented trajectories and common
windows. System, issue and tool results never receive loss. Navigator and coder
masks are disjoint; shared is their exact token union. Previously visible actions
remain context. Targets are not split or dropped to meet a window length.

Windows pin the complete system and task. Later coder windows also pin the
handoff/acknowledgment, with up to 1,024 masked overlap tokens. Overlong middle
observations may be shortened. If pinned context and a whole target cannot fit,
loading fails explicitly. Training defaults here use 32K; **GPU fit has not been
benchmarked**. Legacy `tail` remains for historical R2 reproduction only.
`head_preserving` now protects targets/handoff or raises rather than silently
cutting them. Role-data tokenization failures are not silently skipped.

```bash
python3 scripts/audit_role_split.py \
  --tokenizer-json data/tokenizers/qwen25-coder-7b-c03e6d/tokenizer.json
```

The actual Qwen audit verifies every selected target token is supervised exactly
once and shared supervision equals the specialized union. Current training:

| View | Windows | Input tokens | Supervised tokens |
|---|---:|---:|---:|
| R4 shared | 519 | 9,109,085 | 1,282,562 |
| R5 navigator | 488 | 8,704,051 | 436,767 |
| R5 coder | 500 | 8,507,857 | 845,795 |

## Training plans

Use `configs/lora/R4-shared.yaml`, `R5-navigator.yaml`, `R5-coder.yaml`. These
retain the QLoRA backbone/rank and use explicit gradient checkpointing and
supervised-token normalization within each accumulation group. `max_steps`
counts microbatches: one audited pass over each view. A40 cannot train 32K; the
matched short-context variants are `R4-shared-8k.yaml`, `R5-navigator-8k.yaml`,
and `R5-coder-8k.yaml` (8192, same traces, 1642 / 1203 / 876 windows). Do not
mix those adapters with the 32K directories. The final partial
accumulation group is now applied. New plans use zero warmup; the custom trainer
has no warmup scheduler. Seeds now cover model/adapter initialization and dropout
as well as data order. No optimizer trajectory is claimed identical between one
shared model and two independently trained models.

```bash
python3 scripts/train_lora.py --config configs/lora/R4-shared.yaml --dry-run
python3 scripts/train_lora.py --config configs/lora/R5-navigator.yaml --dry-run
python3 scripts/train_lora.py --config configs/lora/R5-coder.yaml --dry-run
```

These wiring checks use a stand-in tokenizer. The real-tokenizer audit, not its
dummy token counts, determines window counts. Benchmark one actual 32K training
step before a full paid run. No training was launched here. If the limit changes,
regenerate a new dataset and configs and audit them before training. No validation
examples are reserved by the current export, and the trainer performs no automatic
validation-loss evaluation. All three jobs see the same 469 source trajectories;
window counts differ because a role skips windows without its own targets.

Trained adapters save dataset, protocol and backbone provenance. R4/R5 execution
rejects dry-run-only directories, wrong roles/backbones, mismatched protocols,
and specialized adapters trained from different trajectory snapshots.

## Common inference controller

`src/agents/two_phase.py` intercepts `handoff_to_coder`, validates its paths,
functions and ranges against actual navigator observations, acknowledges it and
switches the model route once. Invalid calls consume turns and receive feedback;
there is no gold fallback or automatic forced handoff. A navigator `finish`
before handoff is recorded separately. One shared 30-turn pool covers both
phases, including handoff/errors. Model failures remain infrastructure failures.

Navigator source edits are blocked when recognizable. Source fingerprints also
detect tracked or nonscratch untracked changes caused indirectly by shell code;
a violation stops the episode and preserves changes for audit instead of silently
reverting them. The same policy applies to all three runs. This is not a proof
against arbitrary malicious code, and scratch naming remains heuristic.

The OpenHands adapter reuses one prepared Docker runtime for the whole episode.
It checks the pinned upstream revision, uses the existing file editor/command
runtime, and refuses implicit image builds/downloads. Public task JSON contains
**only** `instance_id`, `repo`, `version`, `base_commit`, `problem_statement`.
Gold patches/tests are not copied into the agent sandbox. The new stepping loop
is common to R3/R4/R5 but is not an exact reproduction of upstream CodeAct's
controller logic, so do not compare it to B0 as a scaffold-identical run.

Run plans are `configs/evaluation/roles/R3.json`, `R4.json`, `R5.json`. They pin the
system/protocol hashes and model routes. R4/R5 require vLLM to expose the adapter
names in those plans. The server's model catalog validates names; its API does
not prove the model revision or that served weights equal files on disk. Start
serving from the pinned backbone/adapters and retain its command/log provenance.
The provided artifact checks supplement, not replace, that serving provenance.

Example (run using the pinned OpenHands Poetry environment, from project root):

```bash
OH_PYTHON=$(cd replication/OpenHands && poetry env info --executable)
"$OH_PYTHON" scripts/run_role_episode.py \
  --config configs/evaluation/roles/R3.json \
  --task data/eval_public/INSTANCE.json \
  --system-template data/role_split_v3/base_system_prompt.txt \
  --tokenizer-json data/tokenizers/qwen25-coder-7b-c03e6d/tokenizer.json \
  --runtime-image PREPARED_OPENHANDS_IMAGE_FOR_THIS_ISSUE \
  --output outputs/R3/INSTANCE/attempt-1
```

Without `--execute`, this prints a plan and starts no runtime or model calls.
Add `--execute` for the live pilot once the endpoint and corresponding prepared
image exist. A live episode preserves messages, per-turn routes/usage/timing,
failures, patch and SWE-bench-format prediction. Existing output directories are
never overwritten. The patch must still be graded separately in a clean official
SWE-bench harness; `agent-finished` does not mean `resolved`. Revision/adapter
provenance and common image identities must be retained with final scores.

Inference preserves the full audit history and compacts only request copies
when necessary, retaining system/issue/handoff/latest interaction. Compaction
is logged. If those anchors do not fit, execution records an infrastructure
failure rather than discarding the task. No extra role-specific turn budget or
fresh container is granted at the handoff.

## R3 validation performed locally

```bash
python3 scripts/validate_role_controller.py --output outputs/r3-controller-validation.json
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests -q
```

The scripted CPU smoke checks navigator inspection → handoff → coder edit → real
fixture test → finish, with one unchanged base-model route and a saved patch. The
fixture test fails before the patch and passes after it. Evidence explicitly
states `real_model_evaluated: false`: this is controller validation, **not a live
R3 model score**. A real endpoint + prepared runtime R3 pilot, and a GPU-memory
benchmark, remain necessary before paying for the R4/R5 full training jobs.

## Training loss logs

R4 and each R5 adapter save `loss_metrics.jsonl` in their adapter output directory
and print records at microbatch 1, every 50 microbatches, and the final microbatch.
Each record includes `navigator_loss`, `coder_loss`, `combined_loss`, and the
corresponding `role_tokens` counts. These are cumulative causal cross-entropy
means, weighted by the number of scored tokens, from training forwards with
dropout enabled. A role with no scored tokens yet is `null`. Final cumulative
metrics are also saved in training provenance. Existing loss histories are never
overwritten.

Both role masks are retained in every selected phase window. Diagnostic losses
use detached logits from the existing forward pass; they add loss-calculation
work but no additional model forwards or gradient targets. R4 still trains on
the union; each R5 adapter still trains exclusively on its assigned role.
`combined_loss` is the token-weighted union, not an unweighted mean of the two
role losses. The existing console `loss=` remains the current microbatch's
training-objective loss.

For R5, these metrics describe each individual adapter on the windows selected
for its own training job. Windows with no targets for that adapter remain
excluded. Consequently the two R5 logs have different coverage, and neither
combined loss measures the routed navigator-to-coder system or a common held-out
validation set. Use a separate matched evaluation for that comparison.

## Live AWS and Delta smoke launchers

See [role_smoke_tests.md](role_smoke_tests.md) for the three-issue official-harness
workflow, context probe, Delta training benchmark, Slurm template, launch commands
and pass/fail gates. These are separate from the scripted CPU controller check.
The first live AWS attempt passed all six grading controls and the 32K capacity
probe, but all three episodes exhausted 30 turns with malformed parameter tags,
zero handoffs and empty patches. Preserve it as diagnostic evidence, not a
successful R3 validation. A single live request with the v2 worked example emitted
valid tool syntax; a complete v2 smoke is still required.

## Parameter-tag parsing policy

After the second live smoke, the controller uses `xml-parameter-tags-v1` for all
R3/R4/R5 routes. Strict parsing runs first. On failure, only two unambiguous
opening-tag misspellings can be normalized: `<parameter>NAME>` and
`<parameter>NAME</parameter>VALUE</parameter>` become
`<parameter=NAME>VALUE</parameter>`. Names must belong to the called tool and an
existing closing tag must delimit each value. No parameters, paths or code are
inferred, and Markdown fences/code contents are not rewritten. Missing closures,
duplicates, nested/ambiguous tags and multiple calls remain rejected.

A repaired action consumes the same model turn. Events preserve its raw model
response and each tag repair; the conversation uses canonical spelling so later
calls see the same interface as training targets. Role/edit/handoff guards still
run after parsing. The policy name and controller source hashes distinguish these
runs from earlier strict-parser attempts. Count repairs as format errors in
analysis rather than hiding them as flawless model output. This is a common
parser extension, not exact upstream CodeAct parsing, and requires a new smoke
before full evaluation. It does not change training examples or role loss masks.
