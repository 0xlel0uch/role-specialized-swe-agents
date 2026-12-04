"""Read saved role-evaluation archives for the offline attribution audit."""

import hashlib
import json
from pathlib import Path
import re
import tarfile

from src.evaluation.failure_audit import role_interactions

def canonical(path):
    if not path: return None
    return "experiments/" + str(path).split("experiments/", 1)[1] if "experiments/" in str(path) else str(path)


class RoleArchive:
    def __init__(self, path):
        self.source = str(path)
        self.records, self.tasks, self.path_remappings = {}, {}, {}
        with tarfile.open(path, "r:gz") as tar:
            for member in tar:
                if not member.isfile() or "experiments/" not in member.name: continue
                name = canonical(member.name)
                if name.endswith("/assets/dataset.jsonl"):
                    self.tasks = {r["instance_id"]: r for r in (json.loads(l) for l in tar.extractfile(member).read().splitlines() if l.strip())}
                elif name.endswith("/plan.json") and len(name.split("/")) == 3:
                    self.root = name.rsplit("/", 1)[0]
                    self.records[name] = json.load(tar.extractfile(member))
                elif "/episodes/" in name and name.endswith(("/state.json", "/result.json", "/report.json")):
                    self.records[name] = json.load(tar.extractfile(member))
        self.paths = list(self.records)
        self.fingerprint = hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def get(self, path):
        name = canonical(path)
        if name not in self.records and name and "/episodes/" in name:
            # The strict-controls fork retained legacy report paths inside some
            # copied result JSON. Resolve only within this archive's run root.
            remapped = self.root + "/episodes/" + name.split("/episodes/", 1)[1]
            if remapped in self.records:
                self.path_remappings[name] = remapped
                name = remapped
        return self.records.get(name)


def repo_root(task, trace):
    messages = trace.get("messages", [])
    instruction = next((m["content"] for m in messages if m["role"] == "user"), trace.get("instruction", ""))
    match = re.search(r"<uploaded_files>\s*(/[^\n<]+)\s*</uploaded_files>", instruction)
    return match[1].strip() if match else "/workspace/" + task["repo"].replace("/", "__") + "__" + task["version"]


def stage_path(state, name, filename):
    step = state.get("stages", {}).get(name, {})
    if not step.get("directory"): return None
    return canonical(step["directory"]) + "/" + filename


def role_episode(corpus, run, arm, state, task):
    infer_path = stage_path(state, "infer", "episode/result.json")
    trace = corpus.get(infer_path) or {}
    grade_path = stage_path(state, "grade", "result.json")
    grade = corpus.get(grade_path) or {}
    detail = corpus.get(grade.get("report")) if grade.get("report") else None
    controls_result = corpus.get(stage_path(state, "controls", "result.json")) or {}
    controls = {}
    for label in ("reference", "unrelated"):
        path = controls_result.get(label, {}).get("report")
        report = corpus.get(path) if path else None
        if report and task["instance_id"] in report: controls[label] = report[task["instance_id"]]
    return {"run": run, "status": state["status"], "trace_present": bool(trace.get("messages")),
        "error": trace.get("error") or trace.get("patch_collection_error") or state.get("result", {}).get("error"),
        "agent_stop": state.get("result", {}).get("agent_stop", trace.get("status")),
        "handoffs": trace.get("handoffs"), "root": repo_root(task, trace),
        "interactions": role_interactions(trace) if trace.get("messages") else [],
        "patch": trace.get("git_patch", ""), "controls": controls,
        "detail": detail.get(task["instance_id"]) if detail else None,
        "evidence_paths": {"source": corpus.source, "infer": infer_path, "grade": grade_path, "report": grade.get("report")}}
