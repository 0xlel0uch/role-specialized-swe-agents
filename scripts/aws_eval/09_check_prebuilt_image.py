"""Check a prebuilt repository image with the pinned harness, forbidding builds.

Runs reference and unrelated-patch controls in fresh containers. Does not retag
images, install packages in images, use an LLM, or change the batch runner.
Use a Python environment containing the pinned SWE-bench harness and Docker SDK.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance_id")
    parser.add_argument("--image", help="Default: the issue's xingyaoww prebuilt image")
    parser.add_argument("--dataset-arrow", type=Path, help="Optional cached Verified Arrow file; row hash still checked")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    if args.timeout <= 0:
        raise ValueError("Timeout must be positive")

    from src.evaluation.experiment import atomic_json, digest, load_dataset_lock, verify_rows
    from datasets import Dataset, load_dataset
    import docker
    import swebench.harness.docker_build as builds
    import swebench.harness.run_evaluation as evaluation
    from swebench.harness.test_spec import TestSpec, make_test_spec

    lock = load_dataset_lock(ROOT / "experiments/manifests/verified500.dataset.json")
    dataset = (Dataset.from_file(str(args.dataset_arrow)) if args.dataset_arrow else
               load_dataset(lock["dataset"]["name"], split="test", revision=lock["dataset"]["revision"]))
    rows = list(dataset)
    verify_rows(rows, lock)
    matches = [row for row in rows if row["instance_id"] == args.instance_id]
    if len(matches) != 1:
        raise ValueError("Instance is outside the pinned Verified manifest")
    row = matches[0]
    control_spec = importlib.util.spec_from_file_location("controls", Path(__file__).with_name("07_check_harness.py"))
    controls = importlib.util.module_from_spec(control_spec)
    control_spec.loader.exec_module(controls)
    f2p, p2p = controls.test_ids(row["FAIL_TO_PASS"]), controls.test_ids(row["PASS_TO_PASS"])
    if not f2p or not p2p:
        raise ValueError("Control task needs both regression and existing tests")

    socket = os.environ.get("DOCKER_HOST") or subprocess.check_output([
        "docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}",
    ], text=True).strip()
    client = docker.DockerClient(base_url=socket, timeout=120)
    image_tag = args.image or f"docker.io/xingyaoww/sweb.eval.x86_64.{args.instance_id.replace('__', '_s_')}:latest"
    image = client.images.get(image_tag)  # Deliberately never pull or build automatically.
    if image.attrs["Architecture"] != "amd64":
        raise ValueError("Expected the x86-64 grading image")
    pinned_id = image.id
    session = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    root = args.output_root.expanduser().resolve() / session
    root.mkdir(parents=True, exist_ok=False)
    receipt = {"status": "running", "instance_id": args.instance_id,
               "dataset_revision": lock["dataset"]["revision"], "row_sha256": digest(row),
               "source_image": image_tag, "image_id": pinned_id,
               "repo_digests": image.attrs.get("RepoDigests", []),
               "host_architecture": os.uname().machine,
               "harness_sources": {}, "controls": [],
               "adapter": "Skip image building only; use original container setup, eval script and grader"}
    for module in (builds, evaluation):
        source = Path(module.__file__)
        receipt["harness_sources"][module.__name__] = hashlib.sha256(source.read_bytes()).hexdigest()
    atomic_json(root / "summary.json", receipt)
    original_directory = Path.cwd()
    original_builder = builds.build_instance_image
    original_api_build = client.api.build
    try:
        # All grading uses exactly the existing image ID. No canonical harness tags change.
        class PrebuiltSpec(TestSpec):
            @property
            def instance_image_key(self):
                return pinned_id

        official_spec = make_test_spec(row)
        official_spec.arch = "x86_64"
        spec = PrebuiltSpec(**asdict(official_spec))

        def existing_only(test_spec, docker_client, logger, nocache=False):
            if docker_client.images.get(test_spec.instance_image_key).id != pinned_id:
                raise RuntimeError("Image identity changed")
            logger.info("Compatibility control: reuse immutable prebuilt image; no build")

        def forbidden_build(*args, **kwargs):
            raise RuntimeError("Image builds are forbidden in a prebuilt compatibility check")

        builds.build_instance_image = existing_only
        client.api.build = forbidden_build
        os.chdir(root)
        # Read-only, network-free check of the expected repository and Python environment.
        probe_code = (
            "import json, subprocess; from importlib.metadata import version; "
            "print(json.dumps({'base_commit': subprocess.check_output(['git', '-C', '/testbed', "
            "'rev-parse', 'HEAD'], text=True).strip(), 'versions': "
            "{k: version(k) for k in ('numpy', 'pandas', 'matplotlib')}}))"
        )
        probe = client.containers.run(pinned_id, ["-c", probe_code],
                    entrypoint="/opt/miniconda3/envs/testbed/bin/python", platform="linux/amd64",
                    remove=True, network_disabled=True)
        receipt["probe"] = json.loads(probe)
        if receipt["probe"]["base_commit"] != row["base_commit"]:
            raise ValueError("Prebuilt checkout differs from the dataset base commit")
        atomic_json(root / "summary.json", receipt)
        for name, patch, expected in (("reference", row["patch"], True),
                                       ("unrelated", controls.unrelated_patch(session), False)):
            print(f"Running {name} control on existing image {pinned_id[:19]}", flush=True)
            started = time.monotonic()
            prediction = {"instance_id": args.instance_id, "model_name_or_path": name, "model_patch": patch}
            result = evaluation.run_instance(spec, prediction, False, False, client,
                                             f"prebuilt-{session}", timeout=args.timeout)
            entry = {"name": name, "expected_resolved": expected,
                     "elapsed_seconds": round(time.monotonic() - started, 2)}
            try:
                if not result:
                    raise RuntimeError("Harness produced no grading report; inspect run_instance.log")
                detail = result[1][args.instance_id]
                entry["detail"] = detail
                controls.check_grading(detail, expected, f2p, p2p)
                entry["status"] = "PASS"
            except Exception as error:
                entry.update(status="FAIL", error=str(error))
            receipt["controls"].append(entry)
            atomic_json(root / "summary.json", receipt)
            print(f"{name}: {entry['status']}", flush=True)
        if client.images.get(image_tag).id != pinned_id:
            raise RuntimeError("Source image tag changed during controls")
        receipt["status"] = "PASS" if all(item["status"] == "PASS" for item in receipt["controls"]) else "FAIL"
    except Exception as error:
        receipt.update(status="FAIL", error=str(error))
        raise
    finally:
        builds.build_instance_image = original_builder
        client.api.build = original_api_build
        os.chdir(original_directory)
        atomic_json(root / "summary.json", receipt)
        client.close()
        print(f"Evidence: {root / 'summary.json'}", flush=True)
    return 0 if receipt["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
