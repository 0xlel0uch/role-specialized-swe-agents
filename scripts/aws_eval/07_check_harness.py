"""Check the harness using a reference fix and a nonempty unrelated patch.

Run from external/OpenHands using its Poetry environment. No LLM calls, training,
or model-result changes. Reference patches stay in a separate control directory.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid


def test_ids(value) -> set[str]:
    return set(json.loads(value) if isinstance(value, str) else value)


def unrelated_patch(marker: str) -> str:
    name = f"harness_control_{marker}.txt"
    return (
        f"diff --git a/{name} b/{name}\nnew file mode 100644\n"
        f"--- /dev/null\n+++ b/{name}\n@@ -0,0 +1 @@\n"
        "+Harness negative control; no source changes.\n"
    )


def check_grading(detail: dict, expected_resolved: bool, fail_to_pass: set[str],
                  pass_to_pass: set[str]) -> None:
    """Reject missing tests and environment failures masquerading as negatives."""
    if not fail_to_pass or not pass_to_pass:
        raise ValueError("Choose a control issue with both fail-to-pass and pass-to-pass tests")
    if not detail.get("patch_successfully_applied"):
        raise RuntimeError("Control patch did not apply")
    if detail.get("resolved") is not expected_resolved:
        raise RuntimeError(f"Expected resolved={expected_resolved}; got {detail.get('resolved')}")
    tests = detail.get("tests_status", {})
    f2p = tests.get("FAIL_TO_PASS", {})
    p2p = tests.get("PASS_TO_PASS", {})
    if not pass_to_pass <= set(p2p.get("success", [])) or p2p.get("failure"):
        raise RuntimeError("Existing tests did not all pass; negative result may be an environment error")
    if expected_resolved:
        if not fail_to_pass <= set(f2p.get("success", [])) or f2p.get("failure"):
            raise RuntimeError("Reference fix did not pass every required regression test")
    elif not fail_to_pass & set(f2p.get("failure", [])):
        raise RuntimeError("Negative control did not demonstrate an original regression failure")


def run_logged(command: list[str], log: Path) -> None:
    with log.open("w") as output:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                output.write(line)
                output.flush()
            if process.wait():
                raise RuntimeError(f"Command failed; inspect {log}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance_id", nargs="?", default="sphinx-doc__sphinx-11445")
    parser.add_argument("--dataset", default="princeton-nlp/SWE-bench_Verified")
    parser.add_argument("--split", default="test")
    parser.add_argument("--experiment", type=Path, help="Enforce the frozen dataset in harness subprocesses too")
    parser.add_argument("--output-root", type=Path,
                        default=Path(os.environ.get("WORK", str(Path.home() / "work"))) / "harness_controls")
    args = parser.parse_args()
    checkout = Path.cwd()
    converter = checkout / "evaluation/swe_bench/scripts/eval/convert_oh_output_to_swe_json.py"
    if not converter.is_file():
        parser.error("Run from external/OpenHands, inside its Poetry environment")

    from datasets import load_dataset

    dataset = load_dataset(args.dataset, split=args.split)
    matches = [row for row in dataset if row["instance_id"] == args.instance_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one dataset row for {args.instance_id}")
    row = matches[0]
    if not row["patch"].strip():
        raise ValueError("Reference patch is empty")
    f2p, p2p = test_ids(row["FAIL_TO_PASS"]), test_ids(row["PASS_TO_PASS"])
    if not f2p or not p2p:
        raise ValueError("Choose a control issue with both fail-to-pass and pass-to-pass tests")
    session = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    root = args.output_root.expanduser().resolve() / session
    root.mkdir(parents=True, exist_ok=False)
    provenance = dict(
        control_only=True, instance_id=args.instance_id, dataset=args.dataset,
        split=args.split, dataset_fingerprint=dataset._fingerprint,
        base_commit=row["base_commit"],
        reference_patch_sha256=hashlib.sha256(row["patch"].encode()).hexdigest(),
        test_patch_sha256=hashlib.sha256(row["test_patch"].encode()).hexdigest(),
        controls=[], status="running",
    )
    summary = root / "summary.json"

    def save():
        summary.write_text(json.dumps(provenance, indent=2) + "\n")

    save()
    try:
        for name, patch, expected in (
            ("reference", row["patch"], True),
            ("unrelated", unrelated_patch(session), False),
        ):
            model_name = f"harness-control-{name}-{session}"
            directory = root / model_name
            directory.mkdir()
            output = directory / "output.jsonl"
            output.write_text(json.dumps({
                "instance_id": args.instance_id, "test_result": {"git_patch": patch},
            }) + "\n")
            print(f"\n=== {name} control: expect resolved={expected} ===", flush=True)
            # Exercise the same OH-to-SWE-bench conversion as 06_run_one.sh.
            run_logged([sys.executable, str(converter), str(output)], directory / "conversion.log")
            predictions = output.with_name("output.swebench.jsonl")
            converted = json.loads(predictions.read_text())
            if not converted.get("model_patch", "").strip():
                raise RuntimeError("Converter produced an empty control patch")
            run_id = f"control-{session}-{name}"
            harness_command = [sys.executable, "-m", "swebench.harness.run_evaluation"]
            if args.experiment:
                harness_command = [sys.executable, str(Path(__file__).with_name("run_pinned_entry.py")),
                                   "--experiment", str(args.experiment.resolve()),
                                   "--entry", "module:swebench.harness.run_evaluation", "--"]
            run_logged([
                *harness_command,
                "--dataset_name", args.dataset, "--split", args.split,
                "--predictions_path", str(predictions), "--instance_ids", args.instance_id,
                "--max_workers", "1", "--timeout", "1800", "--cache_level", "instance",
                "--run_id", run_id,
            ], directory / "harness.log")
            report_path = checkout / "logs/run_evaluation" / run_id / model_name / args.instance_id / "report.json"
            image = json.loads(subprocess.check_output([
                "docker", "image", "inspect", f"sweb.eval.x86_64.{args.instance_id}:latest",
            ], text=True))[0]
            identity = {"id": image["Id"], "labels": image["Config"].get("Labels") or {}}
            if "test_image" in provenance and provenance["test_image"] != identity:
                raise RuntimeError("Test image changed between controls")
            provenance["test_image"] = identity
            save()
            if not report_path.is_file():
                raise RuntimeError(f"No per-issue grading report: {report_path}")
            detail = json.loads(report_path.read_text())[args.instance_id]
            (directory / "report.json").write_text(json.dumps(detail, indent=2) + "\n")
            check_grading(detail, expected, f2p, p2p)
            provenance["controls"].append(dict(name=name, resolved=detail["resolved"],
                                                 report=str(report_path)))
            save()
            print(f"PASS: {name} control behaved as expected", flush=True)
        provenance["status"] = "PASS"
        save()
        print(f"\nPASS: reference resolves; unrelated patch does not. Evidence: {summary}")
    except Exception as error:
        provenance.update(status="FAIL", error=str(error))
        save()
        raise


if __name__ == "__main__":
    main()
