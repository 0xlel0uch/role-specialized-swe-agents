# R4 shared 8K alignment investigation, 2026-11-27

The investigation found no missing handoff supervision, incompatible handoff
schema, or system-prompt wiring mismatch. The failed three-issue Django smoke
shows poor autonomous navigation and reproduction/setup loops. A small diagnostic
confirms the loaded adapter can produce handoffs on teacher-provided navigation
prefixes. It does not establish generalization to new issues or closed-loop
reliability.

## Confirmed alignment

- The adapter identifies itself as `R4-shared-8k`, complete and not smoke-only.
- Its frozen trajectory SHA256 matches the local 469-trajectory export:
  `f990c631231edf1b4b59aa513c1e6b678c6752f9eb18d7f3285290905e51de19`.
- Changing only the manifest window length to 8192 reproduces the adapter's
  training-manifest SHA256 exactly:
  `8fc0275e59afff082ba5c7a7945822a8492fd7414726cce74aa77551f2ab7aed`.
  This reconstruction stays in memory; the frozen training export is untouched.
- All 469 system prompts are identical to the live smoke system prompts.
- All 469 teacher handoffs pass the live controller's validation rules when
  checked against the preceding recorded inspections.
- All 469 handoffs receive navigator loss exactly once under the 8K window
  policy. Handoffs account for 36,779 tokens, or 8.42% of navigator supervision.
- Reconstructing token windows produces 1,642 examples, 436,767 navigator target
  tokens, and 845,795 coder target tokens: all match recorded training metadata.
- Smoke result receipts reference the same adapter-weight hash as the uploaded
  local artifact. This is artifact validation evidence; by itself it is not a
  measurement of the serving engine's internal weight tensors.

## Differences and limitations

1. **Training at 8K, evaluation at 32K.** This adapter is explicitly described
   in its provenance as an 8K variant, not the canonical 32K R4 training config.
   Prompt lengths exceed the training window during all three smoke episodes:

   | Issue | First turn above 8,192 prompt tokens | Peak prompt tokens |
   | --- | ---: | ---: |
   | django-15731 | 7 | 9,454 |
   | django-15732 | 10 | 14,384 |
   | django-15741 | 8 | 18,745 |

   This is a distribution difference, not proof of the failure's cause. Poor
   exploration already occurs earlier in the traces. Changing the evaluation
   context would create a new protocol version, not a repair to these results.

2. **No Django training examples.** The 469 trajectories cover 280 issues from
   11 other repositories. This is a generalization test. It is not evidence that
   Django data should be added to training; evaluation issue separation must
   remain intact.

3. **Some training targets violate the strict one-tool-call format.** There are
   30 navigator and 795 coder assistant messages without a function-call tag,
   all included as assistant supervision. Only 11 trajectories end with such a
   message; many are intermediate free-text reasoning messages. These would
   receive tool-format errors during live evaluation. The three smoke traces
   contain no such parse errors, so this does not explain their observed stops.
   Normalizing these targets is a future dataset/training change and would
   require a new version shared across R4/R5.

4. The task instruction suffix differs only in `/repo directory` versus
   `/workspace directory`; normalizing that wording makes the suffixes identical.
   Both prompts specify the actual uploaded repository path. No evidence here
   attributes the failures to this wording.

## Small diagnostic: next action after known training navigation

Three unmodified training prefixes with approximately 3.2K–4.3K prompt tokens
were submitted to the base model and shared adapter at temperature zero, with
a 512-token output cap and the evaluation stop delimiter. These are **in-sample
diagnostics**, not evaluation episodes, and are excluded from all resolve rates.
Each request predicts only the next action; no tool or patch was executed.

| Prefix | Base next action | R4 next action | R4 handoff accepted |
| --- | --- | --- | --- |
| MONAI-3715 | Output hit 512-token cap | handoff_to_coder | No: wrong function line |
| conan-13403 | str_replace_editor | handoff_to_coder | Yes |
| pydantic-8316 | str_replace_editor | handoff_to_coder | Yes |

R4 emitted a handoff in 3/3 cases and a valid handoff in 2/3. The base emitted no
handoff in these requests; its capped response is inconclusive beyond that
request. The contrast supports that the adapter learned the constructed handoff,
while leaving autonomous navigation and location accuracy as observed problems.

## Interpretation for the full run

There is no demonstrated wiring defect requiring a controller change. The smoke
failed its end-to-end success gate; it must remain recorded as failed. Running
the frozen evaluation can still measure these model/protocol failures, provided
the adapter is identified as the 8K training variant and the loop-policy
difference from R3 is reported. Do not describe the smoke as a successful
navigator-to-coder rollout or change its score.

If improving the model before final evaluation is the goal, use a separately
recorded pilot to establish autonomous handoffs first. Prompt changes, forced
handoffs, validator relaxation, or regenerated training labels constitute new
experiment versions and should not silently enter the comparison.

## Evidence and reproduction

- `data/aws_role_evidence/R4-alignment-audit-20261127.json`
- `data/aws_role_evidence/R4-handoff-probe-20261127.json`
- `data/aws_role_evidence/R4-smoke-alignment-20261127/` (downloaded smoke JSON)

```bash
python3 scripts/audit_role_alignment.py \
  --adapter "$HOME/Downloads/R4-shared-8k" \
  --smoke data/aws_role_evidence/R4-smoke-alignment-20261127
```

The audit is read-only and makes no model requests. Six short diagnostic
completions were made separately for the prefix comparison above. No controller,
prompt, adapter weights, frozen training data, or evaluation score was changed
by this investigation.
