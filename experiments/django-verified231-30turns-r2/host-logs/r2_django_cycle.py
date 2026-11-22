#!/usr/bin/env python3
"""Single-arm R2 host driver for django-verified231-30turns-r2. Not frozen experiment source."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/ubuntu/role-specialized-swe-agents")
sys.path.insert(0, str(ROOT))
os.environ["PATH"] = str(Path.home() / ".local/bin") + ":" + os.environ.get("PATH", "")

from src.evaluation import batch as batch_mod
from src.evaluation import experiment as experiment_mod
from src.evaluation import openhands_backend as oh_mod

experiment_mod.ARMS = ("R2",)
batch_mod.ARMS = ("R2",)

_orig_verify = oh_mod.verify_server_argv


def verify_server_argv(argv: list[str], model: dict, serving: dict) -> dict:
    """Accept a distinct base served-name while requiring the protocol id as a LoRA module."""
    patched = dict(model)
    if "--served-model-name" in argv:
        patched["served_name"] = argv[argv.index("--served-model-name") + 1]
    result = _orig_verify(argv, patched, serving)
    if "--enable-lora" not in argv:
        raise ValueError("R2 vLLM must be started with --enable-lora")
    want = model["served_name"] + "="
    modules = [argv[i + 1] for i, item in enumerate(argv[:-1]) if item == "--lora-modules"]
    if not any(item.startswith(want) for item in modules):
        raise ValueError("R2 vLLM must expose the protocol served_name as a LoRA module")
    return result


oh_mod.verify_server_argv = verify_server_argv

from src.evaluation.batch import execution_lock, inventory as stage_files, read_state, run_batch, state_path
from src.evaluation.experiment import atomic_json, load_plan, selected_tasks
from src.evaluation.image_cache import inspect_image
from src.evaluation.openhands_backend import OpenHandsBackend

_orig_host_check = OpenHandsBackend.host_check


def host_check(self, arm: str | None = None) -> dict:
    """vLLM lists LoRA adapters with max_model_len=null; treat that as the frozen 32K."""
    if not arm:
        return _orig_host_check(self, arm)
    orig_urlopen = urllib.request.urlopen

    def wrapped(req, timeout=None, **kwargs):
        resp = orig_urlopen(req, timeout=timeout, **kwargs)
        url = req.full_url if hasattr(req, "full_url") else req.get_full_url()
        if "/models" not in url:
            return resp
        payload = json.loads(resp.read().decode())
        for item in payload.get("data", []):
            if item.get("max_model_len") is None:
                item["max_model_len"] = 32768
        data = json.dumps(payload).encode()

        class _Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return data

        return _Response()

    urllib.request.urlopen = wrapped
    try:
        return _orig_host_check(self, arm)
    finally:
        urllib.request.urlopen = orig_urlopen


OpenHandsBackend.host_check = host_check

EXPERIMENT = ROOT / "experiments/django-verified231-30turns-r2"
CHECKOUT = ROOT / "external/OpenHands"
PYTHON = Path("/home/ubuntu/work/venv-vllm/bin/python")
VLLM_NEEDLE = f"{PYTHON.parent}/vllm serve "
PAIR_SIZE = 8
MIN_START_GIB = 28
RATE = 1.212
MAX_SECONDS = 7200
MAX_DOLLARS = 40
RUNTIME_PREFIX = "role-specialized/openhands-runtime-"
PREFETCH_LOG = Path("/tmp/django-prefetch.log")


def sweb_tag(iid: str) -> str:
    return f"docker.io/xingyaoww/sweb.eval.x86_64.{iid.replace('__', '_s_').lower()}:latest"


def pull_running() -> bool:
    listed = subprocess.run(["pgrep", "-f", "docker pull xingyaoww/sweb.eval"], capture_output=True, text=True)
    return bool(listed.stdout.strip())


def image_present(tag: str) -> bool:
    return inspect_image(tag) is not None or inspect_image(tag.removeprefix("docker.io/")) is not None


def prefetch_next(plan, root: Path, skip: tuple[str, ...] = ()) -> dict:
    if free_gib() < MIN_START_GIB:
        return {"state": "skipped-disk", "free_gib": round(free_gib(), 2)}
    if pull_running():
        return {"state": "skipped-pull-in-flight"}
    inv = inventory(plan, root)
    for iid in inv["r2_pending"]:
        if iid in skip:
            continue
        tag = sweb_tag(iid)
        if image_present(tag):
            continue
        PREFETCH_LOG.parent.mkdir(parents=True, exist_ok=True)
        with PREFETCH_LOG.open("a") as log:
            log.write(f"\n# prefetch {iid} {tag}\n")
            log.flush()
            subprocess.Popen(
                ["docker", "pull", tag],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        return {"state": "started", "instance_id": iid, "tag": tag}
    return {"state": "nothing-to-pull"}


def grade_done(root: Path, experiment_id: str, arm: str, iid: str) -> bool:
    state = read_state(state_path(root, arm, iid), experiment_id)
    return state.get("stages", {}).get("grade", {}).get("state") == "done"


def free_gib(path: Path = EXPERIMENT) -> float:
    return shutil.disk_usage(path).free / 1024 ** 3


def inventory(plan, root: Path) -> dict:
    ids = [task["instance_id"] for task in selected_tasks(plan)]
    eid = plan["experiment_id"]
    r2_done = [iid for iid in ids if grade_done(root, eid, "R2", iid)]
    r2_pending = [iid for iid in ids if iid not in r2_done]
    return {
        "ids": ids,
        "r2_done": r2_done,
        "r2_pending": r2_pending,
        "controls": list(plan["protocol"]["controls"]),
        "free_gib": round(free_gib(), 2),
    }


def next_phase(inv: dict) -> dict:
    if inv["r2_pending"]:
        return {"phase": "R2", "task_ids": inv["r2_pending"][:PAIR_SIZE]}
    return {"phase": "DONE", "task_ids": []}


def server_pid() -> int:
    result = subprocess.run(["pgrep", "-f", VLLM_NEEDLE], capture_output=True, text=True)
    pids = [int(line) for line in result.stdout.splitlines() if line.strip().isdigit()]
    if not pids:
        raise RuntimeError("vLLM is not serving")
    return pids[0]


def docker_images() -> list[str]:
    out = subprocess.check_output(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"], text=True)
    return [line.strip() for line in out.splitlines() if line.strip() and line.strip() != "<none>:<none>"]


def keep_tags(plan, root: Path, inv: dict) -> set[str]:
    keep_iids = set(inv["controls"])
    keep_iids.update(iid for iid in inv["r2_pending"])
    tags = set()
    for iid in keep_iids:
        receipt = root / "prepared" / iid / "receipt.json"
        if not receipt.exists():
            continue
        for image in json.loads(receipt.read_text()).get("images", []):
            tag = image["tag"]
            tags.add(tag)
            tags.add(tag.removeprefix("docker.io/"))
    return tags


def rm_tag(tag: str, iid: str) -> dict:
    current = inspect_image(tag)
    if current is None:
        return {"tag": tag, "instance_id": iid, "state": "already-absent"}
    rm = subprocess.run(["docker", "image", "rm", tag], capture_output=True, text=True)
    return {
        "tag": tag, "instance_id": iid,
        "state": "removed" if rm.returncode == 0 else "rm-failed",
        "detail": (rm.stderr or rm.stdout).strip()[:200],
    }


def builder_prune() -> str:
    prune = subprocess.run(["docker", "builder", "prune", "-af"], capture_output=True, text=True)
    text = (prune.stdout or prune.stderr).strip()
    return text[-500:] if prune.returncode == 0 else f"prune-failed:{text[-500:]}"


def evict_done(plan, root: Path, task_ids: list[str]) -> dict:
    inv = inventory(plan, root)
    eligible = [
        iid for iid in task_ids
        if iid in inv["r2_done"] and iid not in inv["controls"]
    ]
    result = []
    seen = set()
    for iid in eligible:
        receipt_path = root / "prepared" / iid / "receipt.json"
        if not receipt_path.exists():
            result.append({"instance_id": iid, "state": "no-receipt"})
            continue
        for image in json.loads(receipt_path.read_text()).get("images", []):
            tag = image["tag"]
            if tag in seen:
                continue
            seen.add(tag)
            result.append(rm_tag(tag, iid))
    keep = keep_tags(plan, root, inventory(plan, root))
    orphans = []
    for tag in docker_images():
        if tag.startswith(RUNTIME_PREFIX) and tag not in keep:
            continue
        if tag.startswith("xingyaoww/sweb.eval") or tag.startswith("sweb.eval"):
            bound = False
            for iid in set(inv["controls"]) | set(inv["r2_pending"]):
                if iid.replace("__", "_s_").lower() in tag.lower() or iid.lower() in tag.lower():
                    bound = True
                    break
            if not bound and tag not in keep:
                orphans.append(rm_tag(tag, "orphan-eval"))
    event = {"eligible": eligible, "removed": result, "orphans": orphans, "builder_prune": builder_prune()}
    event["prefetch"] = prefetch_next(plan, root)
    atomic_json(root / "cache-events" / f"r2-{uuid.uuid4().hex}.json", event)
    event["free_gib"] = round(free_gib(), 2)
    return event


def close_failed_grade(root: Path, plan: dict, arm: str, iid: str, reason: str) -> dict:
    path = state_path(root, arm, iid)
    state = read_state(path, plan["experiment_id"])
    grade = state["stages"].get("grade") or {}
    directory = Path(grade.get("directory") or (path.parent / "grade" / "attempt-0001"))
    directory.mkdir(parents=True, exist_ok=True)
    result = {
        "instance_id": iid,
        "status": "unresolved",
        "detail": {"patch_successfully_applied": False, "resolved": False, "driver_reason": reason[:500]},
        "agent_stop_reason": reason[:500],
    }
    artifact = directory / "result.json"
    atomic_json(artifact, result)
    grade.update(
        state="done", attempt=grade.get("attempt", 1), directory=str(directory),
        artifact=str(artifact), sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        files=stage_files(directory), started=grade.get("started") or datetime.now(timezone.utc).isoformat(),
        ended=datetime.now(timezone.utc).isoformat(),
    )
    state["stages"]["grade"] = grade
    atomic_json(path, state)
    return {"instance_id": iid, "status": "unresolved", "reason": reason[:200]}


def run_arm(plan, root: Path, arm: str, task_ids: list[str]) -> dict:
    if free_gib() < MIN_START_GIB:
        return {"arm": arm, "completed": [], "blocked": [],
                "stopped": f"driver disk floor {free_gib():.1f}GiB < {MIN_START_GIB}GiB; evict"}
    pid = server_pid()
    with execution_lock(CHECKOUT):
        backend = OpenHandsBackend(plan, root, CHECKOUT, server_python=PYTHON, server_pid=pid)
        backend.restore_selection()
        backend.check_controls()
        backend.host_check(arm)
        summary = run_batch(
            plan, root, backend, arm, task_ids,
            retry_failed=False,
            retry_inference=True,
            max_seconds=MAX_SECONDS, rate=RATE, max_dollars=MAX_DOLLARS,
        )
    closed = []
    still_blocked = []
    for item in list(summary.get("blocked") or []):
        stage = item.get("stage")
        reason = str(item.get("reason") or "")
        if stage == "grade" or (stage == "prepare" and "control" in reason.lower()):
            closed.append(close_failed_grade(root, plan, arm, item["instance_id"], reason or "grade failed"))
            summary.setdefault("completed", []).append(item["instance_id"])
        else:
            still_blocked.append(item)
    summary["blocked"] = still_blocked
    if closed:
        summary["closed_failed_grades"] = closed
    skip = tuple(task_ids)
    summary["builder_prune"] = builder_prune()
    summary["prefetch"] = prefetch_next(plan, root, skip=skip)
    summary["free_gib"] = round(free_gib(), 2)
    return summary


def run_preflight(plan, root: Path) -> dict:
    with execution_lock(CHECKOUT):
        backend = OpenHandsBackend(plan, root, CHECKOUT, server_python=PYTHON, server_pid=None)
        return backend.preflight(timeout=plan["protocol"]["timeouts"]["prepare"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("status", "next", "run", "evict", "reclaim", "preflight"))
    parser.add_argument("--arm", choices=("R2",))
    parser.add_argument("--ids", nargs="*")
    args = parser.parse_args()
    plan = load_plan(EXPERIMENT, ROOT)
    inv = inventory(plan, EXPERIMENT)
    if args.action == "status":
        print(json.dumps({
            "r2_done": len(inv["r2_done"]),
            "r2_pending": len(inv["r2_pending"]),
            "total": len(inv["ids"]),
            "free_gib": inv["free_gib"],
            "next": (inv["r2_pending"][:3] if inv["r2_pending"] else []),
        }, indent=2))
        return 0
    if args.action == "next":
        print(json.dumps(next_phase(inv), indent=2))
        return 0
    if args.action == "preflight":
        print(json.dumps(run_preflight(plan, EXPERIMENT), indent=2))
        return 0
    if args.action == "reclaim":
        print(json.dumps(evict_done(plan, EXPERIMENT, inv["r2_done"]), indent=2))
        return 0
    if args.action == "run":
        if not args.arm or not args.ids:
            raise SystemExit("run requires --arm and --ids")
        print(json.dumps(run_arm(plan, EXPERIMENT, args.arm, args.ids), indent=2))
        return 0
    if not args.ids:
        raise SystemExit("evict requires --ids")
    print(json.dumps(evict_done(plan, EXPERIMENT, args.ids), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
