"""Validate R3 orchestration on CPU using scripted responses and real fixture tests."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agents.smoke import validate_r3

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/r3-controller-validation.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new path to preserve previous evidence")
    report = validate_r3()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("PASS: one handoff, unchanged base-model routing, shared turn budget, saved patch, real fixture test passes.")
    print("Scripted smoke only; no model was evaluated. Evidence:", args.output)
