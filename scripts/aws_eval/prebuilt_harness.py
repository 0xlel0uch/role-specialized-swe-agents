"""CPU-only prebuilt-image controls and grading, with all image builds disabled."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("controls", "grade"))
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--image")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--predictions-path", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--timeout", type=int, required=True)
    args = parser.parse_args()
    from src.evaluation.experiment import load_plan, verify_rows
    from src.evaluation.prebuilt import grading_mode, run_controls, validate_controls, grade_from_image
    from datasets import load_dataset
    import docker

    plan = load_plan(args.experiment, ROOT)
    if grading_mode(plan["protocol"]) != "prebuilt" or args.timeout <= 0:
        raise ValueError("This entrypoint requires a prebuilt protocol and positive timeout")
    rows = list(load_dataset(plan["dataset"]["name"], split="test", revision=plan["dataset"]["revision"]))
    verify_rows(rows, plan)
    row = next(row for row in rows if row["instance_id"] == args.instance_id)
    task = next(task for task in plan["tasks"] if task["instance_id"] == args.instance_id)
    client = docker.from_env()
    try:
        if args.mode == "controls":
            if not args.image or not args.output_root:
                raise ValueError("Controls require --image and --output-root")
            result = run_controls(row, client, args.image, args.output_root, args.timeout, plan["experiment_id"])
            print(json.dumps(result), flush=True)
        else:
            if not args.receipt or not args.predictions_path or not args.run_id:
                raise ValueError("Grading requires receipt, predictions and a new run ID")
            receipt = json.loads(args.receipt.read_text())
            if receipt.get("grading_mode") != "prebuilt" or receipt.get("row_sha256") != task["row_sha256"]:
                raise ValueError("Wrong preparation receipt for prebuilt grading")
            summary = validate_controls(receipt, task, plan["experiment_id"])
            if client.images.get(receipt["test_image"]).id != summary["image_id"]:
                raise ValueError("Prebuilt image changed after controls")
            predictions = [json.loads(line) for line in args.predictions_path.read_text().splitlines() if line.strip()]
            if len(predictions) != 1:
                raise ValueError("Expected exactly one prediction")
            grade_from_image(row, predictions[0], client, summary["image_id"], args.run_id, args.timeout)
    finally:
        client.close()


if __name__ == "__main__":
    main()
