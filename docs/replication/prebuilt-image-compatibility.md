# Direct grading from a prebuilt repository image

Verified locally on November 13, 2026 for **matplotlib__matplotlib-24026**.
The unmodified x86-64 `xingyaoww` repository image works with our pinned
SWE-bench grading code without building a separate dependency or issue image.

## Evidence

- Dataset: the existing pinned 500-row Verified manifest, revision
  `c104f840cc67f8b6eec6f759ebc8b2693d585d4a`.
- Harness: SWE-Gym/SWE-Bench-Fork at
  `e440817248cf29bee71ca9ab3c3a762177ab8f7c` (2.0.13).
- Source image:
  `docker.io/xingyaoww/sweb.eval.x86_64.matplotlib_s_matplotlib-24026:latest`.
- Pulled digest:
  `sha256:663f25837fd2021cf191e6edc3682169d3fabeeacccb127a1fdc7dc845063c84`.
- `/testbed` starts at the dataset's exact expected commit:
  `14c96b510ebeba40f573e512299b1976f35b620e`.
- Existing packages include NumPy 1.25.2 and pandas 2.2.2. No pandas repair was
  needed for this prebuilt image. The prior pandas 3.1.0 mismatch came from the
  separately built test image; that finding does not apply to every image.

| Control | Required regression tests | Required existing tests | Resolved |
| --- | --- | --- | --- |
| Dataset reference fix | 2 passed, 0 failed | 764 passed, 0 failed | true |
| Unrelated nonempty patch | 0 passed, 2 failed | 764 passed, 0 failed | false |

Machine-readable results, source hashes, image identity and control durations:
[`matplotlib-24026.json`](../../reports/prebuilt-image-compatibility/matplotlib-24026.json).
Full diagnostic logs remain in the local evidence directory recorded there.
Execution used Docker Desktop on an ARM64 laptop with x86-64 emulation; timing
is not an estimate of native AWS performance. No AWS instance or GPU was used.

## What was changed for the diagnostic

[`09_check_prebuilt_image.py`](../../scripts/aws_eval/09_check_prebuilt_image.py)
calls the pinned harness's `run_instance` for each control. A narrow temporary
adapter replaces its image-building step with an identity check on the existing
image. Docker build calls are forbidden. The image tag is not overwritten, and
the image is not repaired. Each control starts a fresh container from the same
immutable image ID and removes only that container afterward.

The harness's container setup, patch application, test script, test selection,
log parser and grading rules are retained. Its evaluation script still performs
the usual editable repository installation inside each disposable container;
the avoided work is the separate image/environment build, not all installation
or test execution.

## Scope and next step

This proves direct reuse for this issue and image digest. It does **not** prove
that all 34 Matplotlib images are compatible, nor that all prebuilt images have
identical dependencies. Other issues need corresponding controls, particularly
across the six version groups. No replacement model episodes were generated.

The batch runner now integrates this path through
`configs/evaluation/verified500.prebuilt.json` and the new frozen
`experiments/verified500-prebuilt` plan. Preparation runs controls for every
issue before inference, records the image ID, and shares that evidence between
both models. Grading uses the immutable image in a fresh container and forbids
image builds. Failed controls pause the issue without a silent rebuild or
repair. OpenHands runtime building is still required for rollouts.

The standalone diagnostic above is retained as original evidence. The integrated
implementation lives in `src/evaluation/prebuilt.py` and
`scripts/aws_eval/prebuilt_harness.py`; its controls and saved-patch grading are
tested separately. Merely retagging an image is insufficient because the normal
harness CLI can still build environment layers or replace an older image.

The integrated path was also run locally on the same image: reference controls
resolved, unrelated controls did not resolve, and the saved B1 pilot patch
resolved with both regression tests and all 764 existing tests passing. No model
calls or image builds were made. The full CPU test suite passed 99 tests.
Machine-readable integration evidence is
[`runner-matplotlib-24026.json`](../../reports/prebuilt-image-compatibility/runner-matplotlib-24026.json).
These checks do not constitute a new agent rollout or verification of all images.

To repeat on a host whose OpenHands Poetry environment contains the pinned
harness, first pull the prebuilt x86-64 image, then run from `external/OpenHands`:

```bash
poetry run python ../../scripts/aws_eval/09_check_prebuilt_image.py \
  matplotlib__matplotlib-24026 --output-root "$HOME/work/prebuilt-controls"
```

The checker does not automatically pull an image, invoke a model or modify the
batch protocol. It verifies the dataset row against the public manifest.
