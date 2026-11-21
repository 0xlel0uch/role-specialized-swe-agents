# Role split (R4–R7 training data)

**Status:** proposed on branch `feat/role-split`. Needs team sign-off before any R4–R7 training. Once agreed, the rule is frozen: do not change it after seeing results.

## Rule

Each successful SWE-Gym trajectory is cut **once**, at the agent's **first source-file edit**.

- **Navigator:** every turn before the cut (search, file views, running a reproduction script), ending in a constructed `handoff_to_coder` call.
- **Coder:** the same conversation continues after a fixed handoff reply. From the first edit on, every turn is coder: edits, validation, any further inspection, and `finish`.

The split runs once, offline (`src/data/role_split.py`), and writes one frozen file. Training data (SWE-Gym) and evaluation data (SWE-bench Verified) are separate. Evaluation issues are never split or trained on.

**Why a phase cut, not per-action labels:** at inference an adapter must be chosen *before* the model writes its next action, so the switch has to be something the model emits: the handoff. Labeling individual actions by type would leave no usable switch point, and would put post-edit inspection in navigator data even though the coder does it at inference. That gap would hurt R5 more than R4 and bias the central comparison.

## What counts as an edit

| Label | Rule |
|---|---|
| **EDIT** (cut here) | `str_replace_editor` `str_replace`/`insert`/`undo_edit` on a repo file; `create` inside a package directory; a bash write to a repo file (`sed -i`, `>`/`>>`, `tee`, heredoc, `git apply`, `patch`) |
| SCRATCH (navigation) | creating or writing a file at the repo root, outside the repo, or with a reproduction-style name (`reproduce.py`, `debug_*.py`) |
| VIEW / SEARCH / RUN | file views and `cat`/`head`; `grep`/`find`/`ls`; running Python, pytest, mypy |

Redirects such as `2>&1`, `>&2`, and `> /dev/null` are not edits.

## The handoff

```json
{"files": [{"path": "mypy/constraints.py",
            "functions": [{"name": "infer_constraints_from_protocol_members", "line": 425}],
            "line_ranges": [[437, 437]]}]}
```

- **Successful runs:** the files the teacher **edits after the cut**, in edit order, restricted to files the navigator viewed before the cut. Line ranges come from where each edit lands in the code the navigator saw; the function is the nearest enclosing `def`/`class`. The tests passed, so these are valid fix locations, and they agree with what the coder does next.
- **Failed runs (R6/R7):** gold-patch files, with functions from the patch hunk headers. The navigator must have viewed **every** gold file. Gold patches come from SWE-Gym training tasks only.
- An earlier draft used gold files for successful runs too. That broke on the mypy example (the gold patch edits `subtypes.py`; the teacher fixed `constraints.py`), producing a handoff that disagreed with the coder's first edit.

## Rows

| Row | Messages | Supervised |
|---|---|---|
| `role: navigator` | system → issue → navigator turns → handoff call | every assistant turn |
| `role: coder` | the same, then the handoff reply `Handoff accepted. Continue as coder…`, then the original turns from the first edit through `finish` | only assistant turns after the handoff; earlier ones carry `"train": false` |

All rows use one system prompt: the original SWE-Gym prompt with `handoff_to_coder` added as the next function in its tool list, plus a short two-phase note. The tool text, handoff reply, and role note live in `configs/roles/role_protocol_v1.json`. **The R3–R7 inference scaffold must read the same file**, so training and inference prompts are identical.

**Drops (counted in the stats file):**
- `no_edit_found`
- `edit_before_any_exploration`
- `first_edit_path_unknown`
- `first_edit_file_not_viewed`: the coder's first edited file is not in the handoff
- for failed runs, `navigator_missed_gold_files`

Because of the `first_edit_file_not_viewed` drop, the handoff always agrees with the first edit.

## Running it

```bash
# successful trajectories -> navigator + coder rows
python -m src.data.role_split --trajectories data/openhands_sft.jsonl --source success --out data/role_split_v1

# failed trajectories (R6/R7) -> navigator rows only
python -m src.data.role_split --trajectories data/sampled_trajectories.jsonl --source failure \
    --tasks data/swegym_tasks.jsonl --reference-sft data/openhands_sft.jsonl --out data/nav_from_failures_v1
```

Outputs: `<out>.jsonl` (rows; do not commit) and `<out>.stats.jsonl`, with one record per trajectory: cut turn, trigger, handoff files, coder inspection turns, drop reason. The script prints a summary and the file's SHA-256. Record that checksum with every training run.

## Training with it

Rows load with the existing `src/training/dataset.py`. Per run:

| Run | `data_path` | `roles` | Adapters |
|---|---|---|---|
| R4 | `role_split_v1.jsonl` | `[]` | 1 shared |
| R5 | `role_split_v1.jsonl` | `[navigator]` and `[coder]`, one config each | 2 |
| R6 | R5 + `nav_from_failures_v1.jsonl` rows for the navigator | as R5 | 2 |
| R7 | R4 + the same failed-run rows | `[]` | 1 shared |

Use the same rank, learning rate, seed, and one pass over the rows in every run (`max_steps` = row count at batch size 1). Two rank-16 adapters (R5) have twice the parameters of one (R4): either also run R4 at rank 32, or state the confound.

## Changes to existing code (additive; defaults unchanged)

`src/training/dataset.py`, `config.py`, and `train.py` gain two **opt-in** features:

1. A message may carry `"train": false`: kept in context, never supervised. Coder rows need this; the original code supervised every assistant turn.
2. Config key `truncation: head_preserving`. When a row exceeds `max_seq_len`, it keeps the system prompt and issue, shortens the oldest tool outputs first, then cuts from the middle. The default, `tail`, is the original keep-the-end behavior used for R2.

Unknown message keys are still rejected. With default settings the new code produced output identical to the original on 5,000 randomized rows, including error cases. All 12 existing tests pass unchanged, and 32 new tests cover the split and both features.

## Decisions to make before training

1. **Context length.** Trajectories average about 18K tokens. At `max_seq_len: 4096` with `tail` truncation (R2's setting), coder rows lose the system prompt, the issue, and the handoff. Use `truncation: head_preserving` (or a longer context after a memory test) for R4–R7, and **retrain R2 with the same setting** so R2 vs R4 compares like with like. R2's existing adapter stays in the record either way.
2. **Turn budget at evaluation.** With the 30-turn limit, recommended: one shared pool, no separate navigator cap. Report how often the navigator never hands off.
3. **Capacity control** for R4 vs R5 (rank 16 vs 32).
4. **Failed-run format.** `--source failure` converts native tool-call messages to the text format and borrows the SFT system prompt. Verify on a few real rows from `OpenHands-Sampled-Trajectories` before R6/R7.

## Checks before training

- Run the split on the real 491 trajectories and report kept vs dropped by reason, rows per role, mean cut position, and the share of coder turns that are inspection.
- Hand-audit 20 random splits: the cut lands on a real fix, and the handoff names the file the coder edits.
- Dry-run training on the output (`scripts/train_lora.py --config … --dry-run`) to confirm rows tokenize and supervised-token counts look right per role.

## Relation to the midway report

The midway report (§4, *Role data*) describes action-level labeling with "navigation after edits" kept as navigator data, and a handoff with a "brief evidence-based localization summary." This design refines both: one phase cut per trajectory, and a handoff of locations only, built deterministically (no generated text in training targets). State this in the final report as a refinement made so training data matches the inference workflow.
