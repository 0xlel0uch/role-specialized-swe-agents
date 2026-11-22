"""Export one canonical, issue-grouped R4/R5 dataset from the phase splitter."""

import hashlib
import json
from collections import Counter
from pathlib import Path
import tempfile
import shutil

from src.data.role_split import DEFAULT_PROTOCOL, load_jsonl, load_protocol, run


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def export_dataset(source, tasks, output, *, protocol_path=DEFAULT_PROTOCOL, seed=42,
                   validation_fraction=0.0, max_seq_len=32768, overlap_tokens=1024):
    source, tasks, output = Path(source), Path(tasks), Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if not 0 <= validation_fraction < 1 or not 0 <= overlap_tokens < max_seq_len:
        raise ValueError("Invalid partition/window settings")
    protocol = load_protocol(protocol_path)
    protocol_sha = digest(protocol)
    inputs = load_jsonl(source)
    systems = {row["messages"][0]["content"] for row in inputs}
    if len(systems) != 1:
        raise ValueError("Multiple system templates require an explicit protocol decision")
    base_system = systems.pop()
    rows, audit = run(inputs, protocol, source="success", tasks=load_jsonl(tasks), require_task_ids=True)
    trajectories = []
    for nav, coder in zip(rows[::2], rows[1::2]):
        assert nav["role"] == "navigator" and coder["role"] == "coder" and nav["instance_id"] == coder["instance_id"]
        messages = [{"role": m["role"], "content": m["content"]} for m in coder["messages"]]
        handoff = len(nav["messages"]) - 1
        assert messages[:handoff + 1] == nav["messages"]
        labels = [None if m["role"] != "assistant" else "navigator" if i <= handoff else "coder" for i, m in enumerate(messages)]
        iid = nav["instance_id"]
        split = "validation" if int(digest({"seed": seed, "instance_id": iid}), 16) / 2**256 < validation_fraction else "train"
        trajectories.append({"trajectory_id": digest({"id": coder["id"], "messages": messages}),
                             "instance_id": iid, "messages": messages, "assistant_roles": labels,
                             "handoff_message_index": handoff, "split": split})
    if not trajectories:
        raise ValueError("No usable, uniquely matched training trajectories")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".roles-", dir=output.parent))
    try:
        def write(path, values):
            with path.open("w") as handle:
                for value in values:
                    handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        write(staging / "trajectories.jsonl", trajectories)
        (staging / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        (staging / "base_system_prompt.txt").write_text(base_system)
        sha = hashlib.sha256((staging / "trajectories.jsonl").read_bytes()).hexdigest()
        counts = Counter()
        policy = {"max_seq_len": max_seq_len, "overlap_tokens": overlap_tokens}
        for partition in ("train", "validation"):
            for role in ("shared", "navigator", "coder"):
                manifests = []
                for index, row in enumerate(trajectories):
                    if row["split"] != partition:
                        continue
                    manifests.append({"schema": "role-phase-v3", "trajectory_file": "trajectories.jsonl",
                                      "source_sha256": sha, "trajectory_index": index,
                                      "trajectory_id": row["trajectory_id"], "instance_id": row["instance_id"],
                                      "role": role, "split": partition, "window_policy": policy,
                                      "protocol_sha256": protocol_sha})
                counts[partition + "." + role] = len(manifests)
                write(staging / f"{partition}.{role}.jsonl", manifests)
        write(staging / "audit.jsonl", audit)
        report = {"policy": "role-phase-v3", "input_trajectories": len(audit),
                  "included_trajectories": len(trajectories),
                  "included_issues": len({r["instance_id"] for r in trajectories}),
                  "review_reasons": dict(Counter(r["dropped"] for r in audit if r.get("dropped"))),
                  "manifests": dict(counts), "seed": seed, "validation_fraction": validation_fraction,
                  "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "tasks_sha256": hashlib.sha256(tasks.read_bytes()).hexdigest(),
                  "trajectory_file_sha256": sha, "protocol_sha256": protocol_sha,
                  "base_system_sha256": hashlib.sha256(base_system.encode()).hexdigest(),
                  "window_policy": policy, "gpu_memory_benchmarked": False}
        (staging / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        staging.rename(output)
        return report
    finally:
        if staging.exists():
            shutil.rmtree(staging)
