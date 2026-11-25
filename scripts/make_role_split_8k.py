#!/usr/bin/env python3
"""Build data/role_split_v3_8k from frozen v3. Same traces; window_policy 8192 only."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "role_split_v3"
DST = ROOT / "data" / "role_split_v3_8k"
POLICY = {"max_seq_len": 8192, "overlap_tokens": 1024}
COPY = (
    "protocol.json",
    "base_system_prompt.txt",
    "audit.jsonl",
    "token_audit.json",
)
MANIFESTS = (
    "train.shared.jsonl",
    "train.navigator.jsonl",
    "train.coder.jsonl",
    "validation.shared.jsonl",
    "validation.navigator.jsonl",
    "validation.coder.jsonl",
)


def main() -> None:
    if not (SRC / "train.shared.jsonl").is_file():
        raise FileNotFoundError(SRC)
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    for name in COPY:
        src = SRC / name
        if src.is_file():
            shutil.copy2(src, DST / name)
    traj = DST / "trajectories.jsonl"
    if not traj.exists():
        traj.symlink_to((SRC / "trajectories.jsonl").resolve())
    for name in MANIFESTS:
        src = SRC / name
        if not src.is_file():
            continue
        lines = []
        for line in src.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "window_policy" in row:
                row["window_policy"] = dict(POLICY)
            lines.append(json.dumps(row, sort_keys=True))
        (DST / name).write_text("\n".join(lines) + ("\n" if lines else ""))
    summary = json.loads((SRC / "summary.json").read_text())
    summary["window_policy"] = dict(POLICY)
    summary["parent"] = "data/role_split_v3"
    summary["note"] = "8K window policy on the frozen v3 traces; not canonical 32K R4."
    (DST / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"output": str(DST), "window_policy": POLICY, "train_shared_rows": sum(1 for _ in (DST / "train.shared.jsonl").open())}, indent=2))


if __name__ == "__main__":
    main()
