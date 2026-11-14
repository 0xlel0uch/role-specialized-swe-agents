"""Immutable, credential-free experiment plans and dataset fingerprints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import math


ARMS = ("B0", "B1")


def selected_tasks(plan: dict) -> list[dict]:
    """Keep the full dataset lock while bounding a pilot to its declared issues."""
    selection = plan["protocol"].get("selection")
    if selection is None:
        return plan["tasks"]
    ids = selection.get("instance_ids") if isinstance(selection, dict) else None
    if (not isinstance(ids, list) or not ids or not all(isinstance(iid, str) for iid in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Selection must contain unique, nonempty instance_ids")
    tasks = {task["instance_id"]: task for task in plan["tasks"]}
    if set(ids) - tasks.keys():
        raise ValueError("Selected issues are outside the frozen dataset")
    if set(plan["protocol"].get("controls", [])) - set(ids):
        raise ValueError("Pilot control tasks must belong to the selected issues")
    return [tasks[iid] for iid in ids]


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def atomic_json(path: Path, value) -> None:
    import os
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def revision(value: str) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}", value) is not None


def readiness(protocol: dict) -> list[str]:
    errors = list(protocol.get("unresolved", []))
    if protocol.get("status") != "ready":
        errors.append("protocol status is not ready")
    for key in ("scaffold", "harness"):
        if not revision(protocol.get(key, {}).get("commit")):
            errors.append(f"{key}.commit must be a full commit SHA")
    for arm in ARMS:
        model = protocol.get("models", {}).get(arm, {})
        for key in ("revision", "tokenizer_revision"):
            if not revision(model.get(key)):
                errors.append(f"models.{arm}.{key} is not pinned")
        for key in ("repo", "tokenizer_repo", "served_name", "llm_config"):
            if not model.get(key):
                errors.append(f"models.{arm}.{key} is missing")
    serving = protocol.get("serving", {})
    inherited_output_limit = serving.get("max_output_tokens_source") == "scaffold-default" and serving.get("max_output_tokens") is None
    if serving.get("engine") not in ("sglang", "vllm") or not serving.get("version"):
        errors.append("serving engine/version unresolved")
    for key in ("max_output_tokens", "stop", "repetition_penalty"):
        if serving.get(key) is None and not (key == "max_output_tokens" and inherited_output_limit):
            errors.append(f"serving.{key} must be explicit")
    if not inherited_output_limit and (not isinstance(serving.get("max_output_tokens"), int) or serving.get("max_output_tokens", 0) <= 0):
        errors.append("max_output_tokens must be positive")
    if not isinstance(serving.get("stop"), list) or not all(isinstance(item, str) for item in serving.get("stop", [])):
        errors.append("stop must be an explicit list of strings")
    for key in ("prepare", "infer", "grade", "test"):
        value = protocol.get("timeouts", {}).get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            errors.append(f"timeouts.{key} must be finite and positive")
    storage = protocol.get("storage", {})
    if not isinstance(storage.get("chunk_size"), int) or not 1 <= storage.get("chunk_size", 0) <= 500:
        errors.append("chunk_size must be in 1..500")
    if not isinstance(storage.get("min_free_gib"), (int, float)) or not math.isfinite(storage["min_free_gib"]) or storage["min_free_gib"] <= 0:
        errors.append("min_free_gib must be positive")
    if protocol.get("runtime", {}).get("image_repo") != "role-specialized/openhands-runtime-litellm1531-v3":
        errors.append("unsupported runtime image recipe")
    if not protocol.get("controls"):
        errors.append("declare positive/negative control tasks")
    if serving.get("temperature") != 0 or serving.get("context_tokens") != 32768:
        errors.append("expected greedy decoding and 32768-token context")
    if type(protocol.get("max_turns")) is not int or protocol["max_turns"] <= 0:
        errors.append("max_turns must be a positive integer")
    if protocol.get("adapter") != "openhands-fork-v3":
        errors.append("unsupported execution adapter")
    mode = protocol.get("grading", {}).get("mode", "build")
    if mode not in ("build", "prebuilt"):
        errors.append("unsupported grading mode")
    if mode == "prebuilt" and protocol.get("test_repairs"):
        errors.append("prebuilt mode requires unmodified source images; remove legacy test_repairs")
    # The implemented adapter has been source-audited only for this revision.
    if protocol.get("scaffold", {}).get("commit") != "e644a2ca45c3623b27a7e6c169e3d479f0a87fbc":
        errors.append("a different scaffold needs its own validated execution adapter")
    return errors


def freeze(rows: list[dict], protocol: dict, dataset_revision: str,
           destination: Path, source_root: Path) -> dict:
    """Freeze all 500 rows, including hashes of hidden grading data, never its text."""
    if not revision(dataset_revision):
        raise ValueError("Dataset revision must be a full immutable commit SHA")
    def reject_secrets(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key.lower() in ("api_key", "password", "secret_access_key", "access_token", "hf_token"):
                    raise ValueError("Credentials must not be included in the frozen protocol")
                reject_secrets(child)
        elif isinstance(value, list):
            for child in value:
                reject_secrets(child)
    reject_secrets(protocol)
    if len(rows) != 500:
        raise ValueError(f"Expected all 500 Verified issues; received {len(rows)}")
    tasks = []
    for row in rows:
        iid = row.get("instance_id", "")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+-[0-9]+", iid):
            raise ValueError(f"Invalid instance ID: {iid!r}")
        for field in ("repo", "base_commit", "version", "problem_statement", "patch",
                      "test_patch", "FAIL_TO_PASS", "PASS_TO_PASS"):
            if field not in row:
                raise ValueError(f"{iid}: missing {field}")
        tasks.append({"instance_id": iid, "repo": row["repo"],
                      "base_commit": row["base_commit"], "version": row["version"],
                      "row_sha256": digest(row)})
    tasks.sort(key=lambda task: task["instance_id"])
    if len({task["instance_id"] for task in tasks}) != 500:
        raise ValueError("Duplicate instance IDs")
    sources = {}
    for pattern in ("src/evaluation/*.py", "scripts/aws_eval/*.py", "scripts/aws_eval/*.sh",
                    "scripts/eval_batch.py"):
        for path in sorted(source_root.glob(pattern)):
            sources[str(path.relative_to(source_root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    plan = {"schema_version": 1, "protocol": protocol,
            "dataset": {"name": "princeton-nlp/SWE-bench_Verified", "split": "test",
                        "revision": dataset_revision, "count": 500},
            "tasks": tasks, "source_files": sources}
    selected_tasks(plan)
    plan["experiment_id"] = digest(plan)
    # Never replace an existing experiment, even if its contents match.
    destination.mkdir(parents=True, exist_ok=False)
    atomic_json(destination / "experiment.json", plan)
    (destination / "instances.txt").write_text("\n".join(task["instance_id"] for task in tasks) + "\n")
    return plan


def load_plan(directory: Path, source_root: Path | None = None) -> dict:
    plan = json.loads((directory / "experiment.json").read_text())
    if digest({key: value for key, value in plan.items() if key != "experiment_id"}) != plan["experiment_id"]:
        raise ValueError("Frozen experiment was modified")
    if source_root:
        for name, expected in plan["source_files"].items():
            path = source_root / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Execution source changed since freeze: {name}")
    return plan


def verify_rows(rows: list[dict], plan: dict) -> None:
    actual = {row["instance_id"]: digest(row) for row in rows}
    expected = {task["instance_id"]: task["row_sha256"] for task in plan["tasks"]}
    if len(rows) != 500 or actual != expected:
        raise ValueError("Loaded dataset differs from the frozen 500-issue snapshot")


def load_dataset_lock(path: Path) -> dict:
    """Validate the public task lock without loading reference patches."""
    value = json.loads(path.read_text())
    if digest({key: item for key, item in value.items() if key != "dataset_lock_sha256"}) != value.get("dataset_lock_sha256"):
        raise ValueError("Dataset lock was modified")
    dataset, tasks = value["dataset"], value["tasks"]
    if (dataset.get("name") != "princeton-nlp/SWE-bench_Verified" or dataset.get("split") != "test"
            or dataset.get("count") != 500 or not revision(dataset.get("revision"))
            or len(tasks) != 500 or len({task["instance_id"] for task in tasks}) != 500
            or tasks != sorted(tasks, key=lambda task: task["instance_id"])):
        raise ValueError("Dataset lock must contain all 500 unique sorted Verified tasks")
    return value
