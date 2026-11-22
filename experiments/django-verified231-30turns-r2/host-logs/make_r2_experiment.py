#!/usr/bin/env python3
"""Create django-verified231-30turns-r2 from the v3 freeze. Not frozen experiment source."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
import sys

ROOT = Path("/home/ubuntu/role-specialized-swe-agents")
sys.path.insert(0, str(ROOT))

from src.evaluation.experiment import atomic_json, digest, load_plan

V3 = ROOT / "experiments/django-verified231-30turns-v3"
DEST = ROOT / "experiments/django-verified231-30turns-r2"


def main() -> int:
    plan = json.loads((V3 / "experiment.json").read_text())
    plan.pop("experiment_id")
    base = plan["protocol"]["models"]["B0"]
    plan["protocol"]["models"] = {
        "R2": {
            "llm_config": "llm.r2",
            "repo": base["repo"],
            "revision": base["revision"],
            "served_name": "qwen25-coder-7b-r2",
            "tokenizer_repo": base["tokenizer_repo"],
            "tokenizer_revision": base["tokenizer_revision"],
        }
    }
    plan["protocol"]["description"] = (
        "R2 single-agent shared QLoRA on Django issues from SWE-bench Verified test, "
        "minus django-10097. Same 230 IDs, 30 turns, prebuilt grading as v3. "
        "Base Qwen2.5-Coder-7B-Instruct @ c03e6d plus adapters/shared-qlora-sft."
    )
    plan["experiment_id"] = digest(plan)
    DEST.mkdir(parents=True, exist_ok=False)
    atomic_json(DEST / "experiment.json", plan)
    shutil.copyfile(V3 / "instances.txt", DEST / "instances.txt")
    loaded = load_plan(DEST, ROOT)
    print(json.dumps({
        "experiment_id": loaded["experiment_id"],
        "n_selected": len(loaded["protocol"]["selection"]["instance_ids"]),
        "models": list(loaded["protocol"]["models"]),
        "destination": str(DEST),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
