"""Controls must distinguish grading failures from environment failures."""

import copy
import importlib.util
from pathlib import Path
import subprocess

import pytest


SPEC = importlib.util.spec_from_file_location(
    "harness_controls",
    Path(__file__).resolve().parents[1] / "scripts/aws_eval/07_check_harness.py",
)
controls = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(controls)


def report(resolved):
    return {
        "patch_successfully_applied": True,
        "resolved": resolved,
        "tests_status": {
            "FAIL_TO_PASS": {"success": ["regression"] if resolved else [],
                             "failure": [] if resolved else ["regression"]},
            "PASS_TO_PASS": {"success": ["existing"], "failure": []},
        },
    }


@pytest.mark.parametrize("resolved", [True, False])
def test_expected_control_grading(resolved):
    controls.check_grading(report(resolved), resolved, {"regression"}, {"existing"})


@pytest.mark.parametrize("problem", ["unapplied", "missing_existing", "broken_existing", "missing_regression", "wrong_result"])
def test_bad_negative_control_cannot_validate_harness(problem):
    detail = copy.deepcopy(report(False))
    if problem == "unapplied":
        detail["patch_successfully_applied"] = False
    elif problem == "missing_existing":
        detail["tests_status"]["PASS_TO_PASS"]["success"] = []
    elif problem == "broken_existing":
        detail["tests_status"]["PASS_TO_PASS"]["failure"] = ["existing"]
    elif problem == "missing_regression":
        detail["tests_status"]["FAIL_TO_PASS"]["failure"] = []
    else:
        detail["resolved"] = True
    with pytest.raises(RuntimeError):
        controls.check_grading(detail, False, {"regression"}, {"existing"})


def test_reference_must_pass_actual_required_tests():
    detail = report(True)
    detail["tests_status"]["FAIL_TO_PASS"]["success"] = []
    with pytest.raises(RuntimeError, match="required regression"):
        controls.check_grading(detail, True, {"regression"}, {"existing"})


def test_unrelated_patch_is_valid_and_nonempty(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    patch = controls.unrelated_patch("fixture")
    subprocess.run(["git", "apply", "-"], cwd=tmp_path, input=patch, text=True, check=True)
    assert (tmp_path / "harness_control_fixture.txt").read_text().startswith("Harness negative control")
