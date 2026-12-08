# R3 retrospective loop audit, 2026-11-27

This local audit applies the pinned OpenHands `StuckDetector` to reconstructed
events from the saved R3 traces. It makes no model calls and changes no frozen
evaluation scores or controller code.

| Reconstruction | Eligible episodes flagged | Rate | Mean first flag, after turn |
| --- | ---: | ---: | ---: |
| Executed tools only, conservative | 57 / 224 | 25.4% | 7.89 |
| Also map custom controller errors into upstream error events | 206 / 224 | 92.0% | 6.86 |

All flagged episodes actually ended at the 30-turn limit. All first flags
preceded another recorded model call. The conservative flags have 1,260
subsequent recorded turns, accounting for 28,208,327 prompt tokens, 194,839
completion tokens, and 2.18 hours of model-request elapsed time. These are
observed tails, not measured savings from a rerun or GPU billing hours.

The resolved issue, `django__django-16527`, first flags after turn 10 in both
reconstructions. Its source edit occurred at turn 5; turns 7–30 repeatedly view
the repository directory. The trace therefore shows the edit preceding the
loop. No earlier patch was independently extracted and regraded; the frozen
result remains resolved, and the audit does not claim a counterfactual score.

## Method and limits

- Source: `data/aws_role_evidence/R3-django230-strict-v2-20261127.tar.gz`, SHA256
  `de89329e8173dcfbb2606ef73dacd9255847cdd19e7e2f359fead42795495895`.
- Upstream: OpenHands commit
  `e644a2ca45c3623b27a7e6c169e3d479f0a87fbc`.
- The script executes upstream event dataclass definitions and detector methods
  unchanged, removing imports and deferring type annotations to avoid installing
  OpenHands runtime/model dependencies. The output records source file hashes.
- It selects the inference attempt referenced by each saved episode state:
  227 traces, of which 224 are eligible and three belong to control-invalid
  issues. The remaining three control-invalid issues have no model trace.
- Shell actions use their submitted command, runtime flags, and saved exit code.
  The original detector ignores shell output text and process ID. Editor actions
  use the exact runtime code construction and saved output.
- Conservative replay clears history at custom errors, handoffs, terminal
  calls, missing metadata, or potentially truncated editor output. It can miss
  loops across those boundaries.
- The sensitivity analysis maps controller rejections/parsing errors to
  `ErrorObservation`, using the parsed intended action or a raw-text action
  surrogate. R3 never recorded these as native OpenHands events, so **92.0%
  is an assumption-dependent diagnostic, not an exact old-controller rate**.
- Detection is evaluated after each observation, corresponding to the old
  controller's check before its next model call. Actual R3 termination reasons
  remain unchanged. Do not relabel all turn-limit episodes as stuck.

## Reproduce

```bash
python3 scripts/audit_r3_loops.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests/test_r3_loop_audit.py -q
```

Outputs:

- `data/aws_role_evidence/R3-loop-audit-20261127.json`: per-episode flags,
  recorded post-flag usage, provenance, and limitations.
- `data/aws_role_evidence/R3-loop-audit-20261127.csv`: per-issue first-flag turns.

Five tests check original event equality, shell-output handling, alternating
patterns, error-loop thresholds, replay alignment/timing, and the separation
between conservative and assumed error-event mappings. They pass locally.
