"""Explicit cache eviction from task receipts, never Docker-wide pruning."""

import json
from pathlib import Path
import subprocess


def inspect_image(tag: str) -> dict | None:
    result = subprocess.run(["docker", "image", "inspect", tag], text=True, capture_output=True)
    if result.returncode:
        # A daemon/permission failure must not be mistaken for a missing image.
        if "No such image" in result.stderr or "No such object" in result.stderr:
            return None
        raise RuntimeError(result.stderr.strip())
    value = json.loads(result.stdout)[0]
    return {"tag": tag, "id": value["Id"], "repo_digests": value.get("RepoDigests", []),
            "labels": value["Config"].get("Labels") or {}}


def eviction_candidates(plan: dict, root: Path, task_ids: list[str]) -> list[dict]:
    """Only runner-created task tags with completed, intact outcomes for both arms."""
    import hashlib
    from src.evaluation.batch import read_state, state_path

    known = {task["instance_id"] for task in plan["tasks"]}
    candidates = []
    for iid in task_ids:
        if iid not in known:
            raise ValueError("Cache task outside manifest")
        for arm in ("B0", "B1"):
            state = read_state(state_path(root, arm, iid), plan["experiment_id"])
            grade = state["stages"].get("grade", {})
            if grade.get("state") != "done":
                raise ValueError(f"Cannot evict {iid}: {arm} grading is incomplete")
            artifact = Path(grade["artifact"])
            if not artifact.is_file() or hashlib.sha256(artifact.read_bytes()).hexdigest() != grade["sha256"]:
                raise ValueError("Grading evidence missing or modified")
            if json.loads(artifact.read_text())["status"] not in ("resolved", "unresolved", "empty-patch"):
                raise ValueError("Environment/grading review must finish before eviction")
        receipt = json.loads((root / "prepared" / iid / "receipt.json").read_text())
        for arm in ("B0", "B1"):
            state = read_state(state_path(root, arm, iid), plan["experiment_id"])
            prepared = state["stages"].get("prepare", {})
            artifact = Path(prepared.get("artifact", "/nonexistent-prepare-artifact"))
            if (not artifact.is_file()
                    or hashlib.sha256(artifact.read_bytes()).hexdigest() != prepared.get("sha256")
                    or json.loads(artifact.read_text()).get("receipt") != receipt):
                raise ValueError("Cache receipt differs from preserved preparation evidence")
        for image in receipt["images"]:
            if image.get("created_by_runner"):
                tag = image["tag"]
                normalized = tag.removeprefix("docker.io/")
                if not normalized.startswith(("xingyaoww/sweb.eval.x86_64.",
                                               "sweb.eval.x86_64.",
                                               "sweb.env.x86_64.",
                                               "role-specialized/openhands-runtime-")):
                    raise ValueError(f"Refusing unexpected cache tag: {tag}")
                candidates.append({**image, "instance_id": iid})
    protected = set()
    for path in (root / "prepared").glob("*/receipt.json"):
        iid = path.parent.name
        complete = True
        for arm in ("B0", "B1"):
            state = read_state(state_path(root, arm, iid), plan["experiment_id"])
            grade = state["stages"].get("grade", {})
            if grade.get("state") != "done" or json.loads(Path(grade["artifact"]).read_text())["status"] not in ("resolved", "unresolved", "empty-patch"):
                complete = False
        if not complete or iid in plan["protocol"]["controls"]:
            protected.update(image["tag"] for image in json.loads(path.read_text())["images"])
    order = lambda item: ("sweb.env.x86_64." in item["tag"],
                          "xingyaoww/" in item["tag"],
                          not item["tag"].startswith("role-specialized/"))
    return sorted((item for item in candidates if item["tag"] not in protected), key=order)


def evict(candidates: list[dict], *, execute: bool = False) -> list[dict]:
    results = []
    seen = set()
    for candidate in candidates:
        tag = candidate["tag"]
        if tag in seen:
            continue
        seen.add(tag)
        current = inspect_image(tag)
        if current is None:
            results.append({"tag": tag, "state": "already-absent"})
            continue
        if current["id"] != candidate["id"]:
            raise ValueError(f"Cache tag changed since receipt: {tag}")
        if execute:
            # No force, no image-ID deletion, no volume/container/builder pruning.
            subprocess.run(["docker", "image", "rm", tag], check=True)
        results.append({"tag": tag, "state": "removed" if execute else "would-remove"})
    return results
