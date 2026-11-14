"""Per-issue outcome, time, token, and dollar report for an OpenHands SWE-bench run.

Reads the run's output.jsonl, the per-call LLM logs the SWE-Gym OpenHands fork writes to
llm_completions/<instance_id>/, and report.json from the SWE-bench harness.

Dollars are GPU-instance time, not API prices: the model is self-hosted, so
cost = instance $/hour x wall-clock hours. At concurrency 1 this is an upper bound;
running several issues in parallel on one GPU lowers it.

Usage:
    python cost_report.py --output <run>/output.jsonl --infer-seconds 960 \
        --eval-seconds 120 --dollars-per-hour 1.212 --meta run_id=... experiment_id=B0 \
        --append-to experiments/gate3/runs.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from datetime import datetime
from typing import Any

# report.json lists written by the SWE-bench harness, in precedence order.
_STATUS_FROM_REPORT = (
    ("resolved_ids", "resolved"),
    ("error_ids", "test-env-failed"),
    ("empty_patch_ids", "empty-patch"),
    ("unresolved_ids", "unresolved"),
    ("incomplete_ids", "not-test-run"),
)


def parse_ts(value: Any) -> float | None:
    """Accept epoch seconds or an ISO-8601 string; return epoch seconds or None."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except ValueError:
        return None


def completion_stats(comp_dir: str) -> dict[str, Any]:
    """Token and call counts from the fork's per-call completion logs."""
    calls = prompt = completion = max_prompt = 0
    stamps: list[float] = []
    for path in sorted(glob.glob(os.path.join(comp_dir, "*.json"))):
        with open(path) as f:
            d = json.load(f)
        usage = (d.get("response") or {}).get("usage") or {}
        p = int(usage.get("prompt_tokens") or 0)
        c = int(usage.get("completion_tokens") or 0)
        calls += 1
        prompt += p
        completion += c
        max_prompt = max(max_prompt, p)
        t = parse_ts(d.get("timestamp"))
        if t is not None:
            stamps.append(t)
    return {
        "llm_calls": calls,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "max_context_tokens": max_prompt,
        "llm_span_s": (max(stamps) - min(stamps)) if len(stamps) > 1 else 0.0,
    }


def history_span(history: list[Any]) -> float:
    """Seconds between the first and last timestamped event in the agent history."""
    stamps = [parse_ts(e.get("timestamp")) for e in history if isinstance(e, dict)]
    valid = [t for t in stamps if t is not None]
    return (max(valid) - min(valid)) if len(valid) > 1 else 0.0


def outcome(instance_id: str, row: dict[str, Any], report: dict[str, Any] | None) -> str:
    """Prefer harness grading; agent stopping conditions do not invalidate a patch."""
    if report:
        for key, status in _STATUS_FROM_REPORT:
            if key != "incomplete_ids" and instance_id in report.get(key, []):
                return status
    error = row.get("error")
    expected_stop = isinstance(error, str) and (
        error == "Agent got stuck in a loop"
        or error.startswith("Agent reached maximum iteration in headless mode.")
    )
    if error and not expected_stop:
        return "infrastructure-failed"
    if report and instance_id in report.get("incomplete_ids", []):
        return "not-test-run"
    if not ((row.get("test_result") or {}).get("git_patch") or "").strip():
        return "empty-patch"
    return "not-test-run"


def parse_meta(pairs: list[str]) -> dict[str, str]:
    meta = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise ValueError(f"--meta expects key=value, got {pair!r}")
        meta[key] = value
    return meta


def build_summaries(
    output_path: str,
    infer_seconds: float,
    eval_seconds: float,
    dollars_per_hour: float,
    meta: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    out_dir = os.path.dirname(os.path.abspath(output_path))
    with open(output_path) as f:
        rows = [json.loads(line) for line in f if line.strip()]

    report = None
    report_path = os.path.join(out_dir, "report.json")
    if os.path.exists(report_path):
        with open(report_path) as f:
            report = json.load(f)

    n = max(len(rows), 1)
    infer_per, eval_per = infer_seconds / n, eval_seconds / n
    summaries = []
    for row in rows:
        iid = row["instance_id"]
        stats = completion_stats(os.path.join(out_dir, "llm_completions", iid))
        agent_s = history_span(row.get("history") or [])
        patch = (row.get("test_result") or {}).get("git_patch") or ""
        total_s = infer_per + eval_per
        status = outcome(iid, row, report)
        summaries.append({
            **(meta or {}),
            "instance_id": iid,
            "status": status,
            "resolved": status == "resolved",
            "patch_lines": len(patch.splitlines()),
            "error": row.get("error"),
            "agent_seconds": round(agent_s, 1),
            "setup_seconds": round(max(infer_per - agent_s, 0.0), 1),
            "eval_seconds": round(eval_per, 1),
            "total_seconds": round(total_s, 1),
            **stats,
            "dollars_per_hour": dollars_per_hour,
            "dollars": round(dollars_per_hour * total_s / 3600, 4),
            "output": output_path,
        })
    return summaries


def print_summary(s: dict[str, Any]) -> None:
    print(f"\n{s['instance_id']}  [{s.get('experiment_id', '?')}]")
    print(f"  status              {s['status']}   (patch: {s['patch_lines']} lines)")
    if s["error"]:
        print(f"  agent stop/error    {s['error']}")
    print(f"  agent loop          {s['agent_seconds'] / 60:6.1f} min   ({s['llm_calls']} LLM calls)")
    print(f"  container setup     {s['setup_seconds'] / 60:6.1f} min   (first run per image builds a runtime image)")
    print(f"  test execution      {s['eval_seconds'] / 60:6.1f} min")
    print(f"  total               {s['total_seconds'] / 60:6.1f} min")
    print(f"  prompt tokens       {s['prompt_tokens']:>10,}   (each turn resends the history)")
    print(f"  completion tokens   {s['completion_tokens']:>10,}")
    print(f"  peak context        {s['max_context_tokens']:>10,} / 32,768")
    print(f"  cost @ ${s['dollars_per_hour']:.3f}/h   ${s['dollars']:.4f} per issue (concurrency 1, upper bound)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", required=True, help="path to the run's output.jsonl")
    ap.add_argument("--infer-seconds", type=float, required=True,
                    help="wall-clock of run_infer.sh (includes runtime image build)")
    ap.add_argument("--eval-seconds", type=float, required=True,
                    help="wall-clock of eval_infer.sh (test execution)")
    ap.add_argument("--dollars-per-hour", type=float, required=True,
                    help="on-demand price of the GPU instance")
    ap.add_argument("--meta", nargs="*", default=[], help="provenance fields as key=value")
    ap.add_argument("--append-to", help="append one JSON summary line per issue here")
    args = ap.parse_args()

    summaries = build_summaries(args.output, args.infer_seconds, args.eval_seconds,
                                args.dollars_per_hour, parse_meta(args.meta))
    for s in summaries:
        print_summary(s)
    if args.append_to:
        with open(args.append_to, "a") as f:
            for s in summaries:
                f.write(json.dumps(s) + "\n")
        print(f"\nAppended {len(summaries)} line(s) to {args.append_to}")


if __name__ == "__main__":
    main()
