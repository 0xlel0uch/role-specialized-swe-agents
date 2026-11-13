"""Tests for src/evaluation/cost_report.py using a synthetic run in the fork's output format."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "cost_report", Path(__file__).resolve().parents[1] / "src" / "evaluation" / "cost_report.py"
)
cost_report = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cost_report)

IID = "django__django-11099"


def make_run(tmp_path: Path, *, patch: str = "diff --git a/x b/x\n-a\n+b\n",
             error: str | None = None, report: dict | None = None, n_calls: int = 4) -> Path:
    history = [{"id": i, "timestamp": f"2026-10-30T12:{i:02d}:00", "source": "agent"} for i in range(11)]
    row = {"instance_id": IID, "test_result": {"git_patch": patch}, "history": history}
    if error:
        row["error"] = error
    out = tmp_path / "output.jsonl"
    out.write_text(json.dumps(row) + "\n")
    comp = tmp_path / "llm_completions" / IID
    comp.mkdir(parents=True)
    for i in range(n_calls):
        (comp / f"m-{i}.json").write_text(json.dumps({
            "response": {"usage": {"prompt_tokens": 1000 * (i + 1), "completion_tokens": 100}},
            "timestamp": 1_800_000_000 + 30 * i,
        }))
    if report is not None:
        (tmp_path / "report.json").write_text(json.dumps(report))
    return out


def test_tokens_time_and_dollars(tmp_path: Path) -> None:
    out = make_run(tmp_path, report={"resolved_ids": [IID]})
    [s] = cost_report.build_summaries(str(out), infer_seconds=900, eval_seconds=180,
                                      dollars_per_hour=1.2, meta={"experiment_id": "B0"})
    assert s["status"] == "resolved" and s["resolved"] is True
    assert s["llm_calls"] == 4
    assert s["prompt_tokens"] == 1000 + 2000 + 3000 + 4000
    assert s["completion_tokens"] == 400
    assert s["max_context_tokens"] == 4000
    assert s["agent_seconds"] == 600.0          # 12:00 -> 12:10 in the history
    assert s["setup_seconds"] == 300.0          # 900 infer - 600 agent
    assert s["total_seconds"] == 1080.0
    assert s["dollars"] == pytest.approx(1.2 * 1080 / 3600, abs=1e-4)
    assert s["experiment_id"] == "B0"


@pytest.mark.parametrize("report, error, patch, expected", [
    ({"unresolved_ids": [IID]}, None, "diff", "unresolved"),
    ({"error_ids": [IID]}, None, "diff", "test-env-failed"),
    ({"empty_patch_ids": [IID]}, None, "", "empty-patch"),
    (None, None, "", "empty-patch"),
    (None, None, "diff", "not-test-run"),
    ({"resolved_ids": [IID]}, "Agent got stuck in a loop", "diff", "resolved"),
    ({"unresolved_ids": [IID]}, "Agent reached maximum iteration in headless mode. Current iteration: 100.00, max iteration: 100.00", "diff", "unresolved"),
    ({"empty_patch_ids": [IID]}, "Agent got stuck in a loop", "", "empty-patch"),
    (None, "Agent got stuck in a loop", "", "empty-patch"),
    (None, "Agent got stuck in a loop", "diff", "not-test-run"),
    (None, "Runtime crashed", "diff", "infrastructure-failed"),
    ({"incomplete_ids": [IID]}, "Runtime crashed", "diff", "infrastructure-failed"),
])
def test_outcome_categories(tmp_path: Path, report, error, patch, expected) -> None:
    out = make_run(tmp_path, report=report, error=error, patch=patch)
    [s] = cost_report.build_summaries(str(out), 100, 10, 1.0)
    assert s["status"] == expected
    assert s["error"] == error


def test_missing_completion_logs_are_zero(tmp_path: Path) -> None:
    out = make_run(tmp_path, n_calls=0)
    [s] = cost_report.build_summaries(str(out), 100, 10, 1.0)
    assert s["llm_calls"] == 0 and s["prompt_tokens"] == 0


def test_parse_meta() -> None:
    assert cost_report.parse_meta(["a=1", "b=x=y"]) == {"a": "1", "b": "x=y"}
    with pytest.raises(ValueError):
        cost_report.parse_meta(["novalue"])
