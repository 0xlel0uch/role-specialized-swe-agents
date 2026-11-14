"""Serial durable stage runner. A lost inference is never silently regenerated."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import math

from src.evaluation.experiment import ARMS, atomic_json, readiness, selected_tasks


STAGES = ("prepare", "infer", "grade")


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def execution_lock(checkout: Path):
    key = hashlib.sha256(str(checkout.resolve()).encode()).hexdigest()[:24]
    path = Path(tempfile.gettempdir()) / f"role-eval-{os.getuid()}-{key}.lock"
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another batch is using this OpenHands checkout") from error
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def state_path(root: Path, arm: str, iid: str) -> Path:
    return root / "episodes" / arm / iid / "state.json"


def read_state(path: Path, experiment_id: str) -> dict:
    if path.exists():
        value = json.loads(path.read_text())
        if value["experiment_id"] != experiment_id:
            raise ValueError("State belongs to another experiment")
        return value
    return {"experiment_id": experiment_id, "stages": {}, "events": []}


def validate_artifact(stage: str, artifact: Path, iid: str) -> dict:
    value = json.loads(artifact.read_text())
    if value.get("instance_id") != iid:
        raise ValueError(f"Wrong issue in {stage} artifact")
    if stage == "infer":
        row = value.get("row", {})
        if row.get("instance_id") != iid or not isinstance(row.get("test_result", {}).get("git_patch"), str):
            raise ValueError("Inference artifact lacks a final patch/empty-patch record")
    if stage == "grade" and value.get("status") not in (
        "resolved", "unresolved", "empty-patch", "test-env-failed", "infrastructure-failed", "grading-review-required",
    ):
        raise ValueError("Grading artifact lacks an explicit outcome")
    return value


def inventory(directory: Path) -> dict:
    return {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(directory.rglob("*")) if path.is_file() and not path.is_symlink()}


def run_batch(plan: dict, root: Path, backend, arm: str, task_ids: list[str], *,
              retry_failed: bool = False, retry_inference: bool = False,
              max_seconds: float, rate: float, max_dollars: float) -> dict:
    problems = readiness(plan["protocol"])
    if problems:
        raise ValueError("Protocol is not executable: " + "; ".join(problems))
    if arm not in ARMS:
        raise ValueError("Arm must be B0 or B1")
    tasks = {task["instance_id"]: task for task in selected_tasks(plan)}
    if len(set(task_ids)) != len(task_ids) or set(task_ids) - tasks.keys():
        raise ValueError("Task selection is duplicated or outside the manifest")
    if not all(math.isfinite(value) and value > 0 for value in (max_seconds, rate, max_dollars)):
        raise ValueError("Positive session time, hourly rate and compute allowance are required")
    started = time.monotonic()
    session_limit = min(max_seconds, max_dollars * 3600 / rate)
    summary = {"arm": arm, "completed": [], "blocked": [], "stopped": None}
    session = root / "sessions" / f"{time.time_ns()}-{arm}.json"
    atomic_json(session, {"started": now(), "rate": rate, "max_seconds": session_limit,
                          "experiment_id": plan["experiment_id"], "state": "running"})
    session_state = "finished"
    try:
        for iid in task_ids:
            path = state_path(root, arm, iid)
            state = read_state(path, plan["experiment_id"])
            blocked = False
            for stage in STAGES:
                entry = state["stages"].get(stage)
                if entry and entry["state"] == "done":
                    artifact = Path(entry["artifact"])
                    validate_artifact(stage, artifact, iid)
                    if hashlib.sha256(artifact.read_bytes()).hexdigest() != entry["sha256"]:
                        raise ValueError(f"Completed artifact changed: {artifact}")
                    if inventory(Path(entry["directory"])) != entry["files"]:
                        raise ValueError(f"Stage evidence changed: {entry['directory']}")
                    continue
                # Recover a committed stage result after a crash between result and state writes.
                if entry and entry["state"] in ("running", "failed"):
                    recovered = None if entry.get("skip_recovery") else backend.recover(stage, tasks[iid], arm, Path(entry["directory"]))
                    if recovered:
                        validate_artifact(stage, recovered, iid)
                        entry.update(state="done", artifact=str(recovered),
                                     sha256=hashlib.sha256(recovered.read_bytes()).hexdigest(),
                                     files=inventory(Path(entry["directory"])), ended=now())
                        state["events"].append({"stage": stage, "event": "recovered", "at": now()})
                        atomic_json(path, state)
                        continue
                    if stage == "infer" and not retry_inference:
                        summary["blocked"].append({"instance_id": iid, "stage": stage,
                                                   "reason": "inference interrupted/failed; explicit retry required"})
                        blocked = True
                        break
                    if not retry_failed and not (stage == "infer" and retry_inference):
                        summary["blocked"].append({"instance_id": iid, "stage": stage,
                                                   "reason": "failed stage requires --retry-failed"})
                        blocked = True
                        break
                remaining = session_limit - (time.monotonic() - started)
                if remaining <= 0 or (root / "STOP").exists():
                    summary["stopped"] = "session allowance reached or STOP file present"
                    return summary
                try:
                    backend.check_resources()
                except Exception as error:
                    summary["stopped"] = str(error)
                    return summary
                number = (entry or {}).get("attempt", 0) + 1
                directory = path.parent / stage / f"attempt-{number:04d}"
                directory.mkdir(parents=True, exist_ok=False)
                entry = {"state": "running", "attempt": number,
                         "directory": str(directory), "started": now()}
                state["stages"][stage] = entry
                state["events"].append({"stage": stage, "event": "started", "attempt": number, "at": now()})
                atomic_json(path, state)
                try:
                    artifact = backend.execute(stage, tasks[iid], arm, directory, state,
                                               timeout=min(remaining, plan["protocol"]["timeouts"][stage]))
                    validate_artifact(stage, artifact, iid)
                    entry.update(state="done", artifact=str(artifact),
                                 sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
                                 files=inventory(directory), ended=now())
                except Exception as error:
                    entry.update(state="failed", error=str(error), ended=now())
                    summary["blocked"].append({"instance_id": iid, "stage": stage, "reason": str(error)})
                    blocked = True
                atomic_json(path, state)
                if blocked:
                    # A killed client cannot guarantee a Docker daemon-side build stopped.
                    # Do not accumulate build processes by automatically starting more tasks.
                    if stage == "prepare":
                        summary["stopped"] = "Image preparation failed; inspect Docker activity before resuming"
                        return summary
                    break
            if not blocked:
                summary["completed"].append(iid)
        return summary
    except BaseException:
        session_state = "interrupted"
        raise
    finally:
        elapsed = time.monotonic() - started
        atomic_json(session, {"experiment_id": plan["experiment_id"], "ended": now(),
                              "elapsed_seconds": elapsed, "rate": rate,
                              "estimated_compute_dollars": elapsed * rate / 3600,
                              "state": session_state, "summary": summary})


def report(plan: dict, root: Path) -> dict:
    rows = []
    for arm in ARMS:
        for task in selected_tasks(plan):
            iid = task["instance_id"]
            state = read_state(state_path(root, arm, iid), plan["experiment_id"])
            grade = state["stages"].get("grade", {})
            row = {"arm": arm, "instance_id": iid, "status": "pending"}
            if grade.get("state") == "done":
                for stage, entry in state["stages"].items():
                    if entry.get("state") == "done" and inventory(Path(entry["directory"])) != entry["files"]:
                        raise ValueError(f"Stage evidence changed: {stage} {iid}")
                artifact = Path(grade["artifact"])
                if hashlib.sha256(artifact.read_bytes()).hexdigest() != grade["sha256"]:
                    raise ValueError(f"Grading artifact changed: {artifact}")
                row.update(validate_artifact("grade", artifact, iid))
            elif state["stages"]:
                row.update(status="blocked", stages=state["stages"])
            rows.append(row)
    count = len(selected_tasks(plan))
    return {"experiment_id": plan["experiment_id"], "expected_episodes": count * len(ARMS),
            "episodes": rows,
            "coverage": {arm: {"resolved": sum(r["arm"] == arm and r["status"] == "resolved" for r in rows),
                               "graded": sum(r["arm"] == arm and r["status"] in ("resolved", "unresolved", "empty-patch") for r in rows),
                               "denominator": count} for arm in ARMS}}
