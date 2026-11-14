"""Freeze, preflight, run, resume and inspect a serial paired 500-issue evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.batch import execution_lock, read_state, report, run_batch, state_path
from src.evaluation.experiment import atomic_json, freeze, load_dataset_lock, load_plan, readiness, verify_rows, selected_tasks
from src.evaluation.image_cache import eviction_candidates, evict
from src.evaluation.openhands_backend import OpenHandsBackend


def chunk(plan, index):
    tasks = selected_tasks(plan)
    size = plan["protocol"]["storage"]["chunk_size"]
    count = (len(tasks) + size - 1) // size
    if not 0 <= index < count:
        raise ValueError(f"Chunk index must be in 0..{count - 1}")
    return [task["instance_id"] for task in tasks[index * size:(index + 1) * size]]


def previous_chunks_complete(plan, root, index):
    for previous in range(index):
        for iid in chunk(plan, previous):
            for arm in ("B0", "B1"):
                state = read_state(state_path(root, arm, iid), plan["experiment_id"])
                grade = state["stages"].get("grade", {})
                if grade.get("state") != "done":
                    raise ValueError(f"Finish paired chunk {previous} before starting chunk {index}")
                artifact = Path(grade["artifact"])
                import hashlib
                if (hashlib.sha256(artifact.read_bytes()).hexdigest() != grade["sha256"]
                        or json.loads(artifact.read_text())["status"] not in ("resolved", "unresolved", "empty-patch")):
                    raise ValueError(f"Resolve grading/environment review in paired chunk {previous}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    freezing = sub.add_parser("freeze", help="Pin all 500 dataset rows and protocol; never overwrite")
    freezing.add_argument("--protocol", type=Path, required=True)
    freezing.add_argument("--revision", help="Full HF dataset commit SHA; must match --dataset-lock when supplied")
    freezing.add_argument("--dataset-lock", type=Path, help="Public 500-task lock to enforce")
    freezing.add_argument("--dataset-jsonl", type=Path, help="Optional existing export; live data is verified before execution")
    freezing.add_argument("--out", type=Path, required=True)
    for action in ("plan", "preflight", "run", "report", "cache", "regrade"):
        command = sub.add_parser(action)
        command.add_argument("--experiment", type=Path, required=True)
        if action in ("preflight", "run", "cache", "regrade"):
            command.add_argument("--checkout", type=Path, required=True)
            command.add_argument("--execute", action="store_true", help="Without this, show the plan only")
        if action in ("run", "cache"):
            command.add_argument("--chunk", type=int, required=True, help="Zero-based paired task chunk")
        if action in ("run", "regrade"):
            command.add_argument("--arm", choices=("B0", "B1"), required=True)
        if action == "run":
            command.add_argument("--server-python", type=Path)
            command.add_argument("--server-pid", type=int, help="Live vllm serve parent PID; pins checked through /proc")
            command.add_argument("--retry-failed", action="store_true")
            command.add_argument("--retry-inference", action="store_true", help="Explicitly create new attempts only for failed/interrupted inference")
            command.add_argument("--max-seconds", type=float)
            command.add_argument("--max-dollars", type=float)
            command.add_argument("--dollars-per-hour", type=float)
        if action == "preflight":
            command.add_argument("--timeout", type=float, default=5400)
            command.add_argument("--extra-control", action="append", default=[])
        if action == "regrade":
            command.add_argument("--instance-id", required=True)
            command.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    if args.action == "freeze":
        protocol = json.loads(args.protocol.read_text())
        locked = load_dataset_lock(args.dataset_lock) if args.dataset_lock else None
        if locked:
            if args.revision and args.revision != locked["dataset"]["revision"]:
                raise ValueError("Revision differs from the dataset lock")
            args.revision = locked["dataset"]["revision"]
        if not args.revision:
            raise ValueError("Provide --dataset-lock or an immutable --revision")
        if args.dataset_jsonl:
            rows = [json.loads(line) for line in args.dataset_jsonl.read_text().splitlines() if line.strip()]
        else:
            from datasets import load_dataset
            rows = list(load_dataset("princeton-nlp/SWE-bench_Verified", split="test", revision=args.revision))
        if locked:
            verify_rows(rows, locked)
        plan = freeze(rows, protocol, args.revision, args.out.resolve(), ROOT)
        print(json.dumps({"experiment_id": plan["experiment_id"], "issues": len(selected_tasks(plan)),
                          "readiness_blockers": readiness(protocol)}, indent=2))
        return 0
    root = args.experiment.resolve()
    executing = getattr(args, "execute", False)
    plan = load_plan(root, ROOT if executing else None)
    if args.action == "report":
        value = report(plan, root)
        atomic_json(root / "report.json", value)
        print(json.dumps(value["coverage"], indent=2))
        print(f"Full {len(value['episodes'])}-row coverage report: {root / 'report.json'}")
        return 0
    if args.action == "plan":
        count = len(selected_tasks(plan))
        print(json.dumps({"experiment_id": plan["experiment_id"], "issues_per_arm": count,
                          "episodes": count * 2, "readiness_blockers": readiness(plan["protocol"]),
                          "selected_ids": plan["protocol"].get("selection", {}).get("instance_ids"),
                          "max_turns": plan["protocol"]["max_turns"],
                          "chunk_size": plan["protocol"]["storage"]["chunk_size"]}, indent=2))
        return 0
    ids = chunk(plan, args.chunk) if args.action in ("run", "cache") else None
    if not executing:
        print(json.dumps({"action": args.action, "would_execute": False, "task_ids": ids,
                          "readiness_blockers": readiness(plan["protocol"])}, indent=2))
        return 0
    if readiness(plan["protocol"]):
        raise ValueError("Cannot execute a draft/unresolved protocol; inspect the plan command")
    with execution_lock(args.checkout):
        backend = OpenHandsBackend(plan, root, args.checkout, server_python=getattr(args, "server_python", None),
                                   server_pid=getattr(args, "server_pid", None))
        backend.restore_selection()
        if args.action == "preflight":
            print(json.dumps(backend.preflight(args.timeout, args.extra_control), indent=2))
        elif args.action == "run":
            if None in (args.max_seconds, args.max_dollars, args.dollars_per_hour):
                raise ValueError("Execution requires --max-seconds, --max-dollars and --dollars-per-hour")
            previous_chunks_complete(plan, root, args.chunk)
            backend.check_controls()
            backend.host_check(args.arm)
            value = run_batch(plan, root, backend, args.arm, ids,
                              retry_failed=args.retry_failed, retry_inference=args.retry_inference,
                              max_seconds=args.max_seconds, rate=args.dollars_per_hour,
                              max_dollars=args.max_dollars)
            print(json.dumps(value, indent=2))
        elif args.action == "cache":
            # Controls remain cached so preflight evidence stays valid across chunks.
            ids = [iid for iid in ids if iid not in plan["protocol"]["controls"]]
            candidates = eviction_candidates(plan, root, ids)
            result = evict(candidates, execute=True)
            atomic_json(root / "cache-events" / f"chunk-{args.chunk:04d}-{uuid.uuid4().hex}.json", result)
            print(json.dumps(result, indent=2))
        else:
            iid = args.instance_id
            if iid not in {task["instance_id"] for task in selected_tasks(plan)}:
                raise ValueError("Issue outside manifest")
            path = state_path(root, args.arm, iid)
            state = read_state(path, plan["experiment_id"])
            if state["stages"].get("infer", {}).get("state") != "done":
                raise ValueError("No completed inference to regrade")
            grade = state["stages"].get("grade")
            if grade:
                state["events"].append({"event": "regrade-requested", "reason": args.reason,
                                        "previous_grade": dict(grade)})
                grade.update(state="failed", skip_recovery=True, error=args.reason)
                atomic_json(path, state)
            print("Saved inference retained. Run the same arm/chunk with --retry-failed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
