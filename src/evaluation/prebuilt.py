"""Grade in pristine prebuilt containers using the pinned harness, without builds."""

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import time
import uuid

from src.evaluation.experiment import atomic_json, digest


def grading_mode(protocol):
    return protocol.get("grading", {}).get("mode", "build")


def check_control(detail, row, expected):
    """Check every declared test; some Verified issues have no PASS_TO_PASS tests."""
    def ids(key):
        value = row[key]
        return set(json.loads(value) if isinstance(value, str) else value)

    regression, existing = ids("FAIL_TO_PASS"), ids("PASS_TO_PASS")
    tests = detail.get("tests_status", {})
    f2p, p2p = tests.get("FAIL_TO_PASS", {}), tests.get("PASS_TO_PASS", {})
    if not regression or not detail.get("patch_successfully_applied") or detail.get("resolved") is not expected:
        raise ValueError("Control did not apply and grade as expected")
    if not existing <= set(p2p.get("success", [])) or p2p.get("failure"):
        raise ValueError("Existing tests did not all pass in the control")
    if expected:
        if not regression <= set(f2p.get("success", [])) or f2p.get("failure"):
            raise ValueError("Reference fix did not pass every required regression")
    elif not regression & set(f2p.get("failure", [])):
        raise ValueError("Unrelated control did not expose the original regression")


@contextmanager
def existing_image_only(client, image_id):
    """Replace only the harness's build step; restore it even after an error."""
    import swebench.harness.docker_build as builds

    original_builder, original_api = builds.build_instance_image, client.api.build

    def existing(spec, docker_client, logger, nocache=False):
        if spec.instance_image_key != image_id or docker_client.images.get(image_id).id != image_id:
            raise ValueError("Prebuilt image identity changed")
        logger.info("Reuse verified immutable prebuilt image; image building disabled")

    def forbidden(*args, **kwargs):
        raise RuntimeError("Image builds are forbidden in prebuilt grading mode")

    builds.build_instance_image, client.api.build = existing, forbidden
    try:
        yield
    finally:
        builds.build_instance_image, client.api.build = original_builder, original_api


def grade_from_image(row, prediction, client, image_id, run_id, timeout):
    from swebench.harness.test_spec import TestSpec, make_test_spec
    from swebench.harness.run_evaluation import run_instance

    if prediction.get("instance_id") != row["instance_id"]:
        raise ValueError("Prediction belongs to another issue")
    if client.images.get(image_id).attrs["Architecture"] != "amd64":
        raise ValueError("Prebuilt grading requires the x86-64 image")

    class PrebuiltSpec(TestSpec):
        @property
        def instance_image_key(self):
            return image_id

    spec = make_test_spec(row)
    spec.arch = "x86_64"
    spec = PrebuiltSpec(**asdict(spec))
    with existing_image_only(client, image_id):
        result = run_instance(spec, prediction, False, False, client, run_id, timeout=timeout)
    if not result or result[0] != row["instance_id"]:
        raise RuntimeError("Prebuilt harness produced no grading report; inspect run_instance.log")
    return result[1][row["instance_id"]]


def run_controls(row, client, image_tag, output_root, timeout, experiment_id):
    """Run fresh reference/negative controls before allowing this image into inference."""
    image = client.images.get(image_tag)
    if image.attrs["Architecture"] != "amd64":
        raise ValueError("Prebuilt grading requires the x86-64 image")
    run_id = "prebuilt-control-" + uuid.uuid4().hex
    directory = output_root.resolve() / run_id
    directory.mkdir(parents=True, exist_ok=False)
    summary = {"experiment_id": experiment_id, "instance_id": row["instance_id"],
               "row_sha256": digest(row), "image_tag": image_tag, "image_id": image.id,
               "repo_digests": image.attrs.get("RepoDigests", []), "status": "running", "controls": [],
               "harness_run_id": run_id}
    path = directory / "summary.json"
    atomic_json(path, summary)
    try:
        code = ("import json, subprocess; print(json.dumps({'base_commit': "
                "subprocess.check_output(['git','-C','/testbed','rev-parse','HEAD'], text=True).strip()}))")
        probe = client.containers.run(image.id, ["-c", code],
                    entrypoint="/opt/miniconda3/envs/testbed/bin/python", platform="linux/amd64",
                    remove=True, network_disabled=True)
        summary["probe"] = json.loads(probe)
        if summary["probe"]["base_commit"] != row["base_commit"]:
            raise ValueError("Prebuilt image has the wrong repository base commit")
        marker = "prebuilt_control_" + uuid.uuid4().hex + ".txt"
        unrelated = (f"diff --git a/{marker} b/{marker}\nnew file mode 100644\n"
                     f"--- /dev/null\n+++ b/{marker}\n@@ -0,0 +1 @@\n+Unrelated control.\n")
        for name, patch, expected in (("reference", row["patch"], True), ("unrelated", unrelated, False)):
            print(f"Prebuilt {row['instance_id']}: {name} control", flush=True)
            started = time.monotonic()
            prediction = {"instance_id": row["instance_id"], "model_name_or_path": name, "model_patch": patch}
            detail = grade_from_image(row, prediction, client, image.id, run_id, timeout)
            entry = {"name": name, "resolved": detail.get("resolved"), "detail": detail,
                     "elapsed_seconds": round(time.monotonic() - started, 2)}
            summary["controls"].append(entry)
            atomic_json(path, summary)
            check_control(detail, row, expected)
        if client.images.get(image_tag).id != image.id:
            raise ValueError("Prebuilt tag changed during controls")
        summary["status"] = "PASS"
    except BaseException as error:
        summary.update(status="FAIL", error=str(error))
        raise
    finally:
        from swebench.harness.constants import RUN_EVALUATION_LOG_DIR
        logs = RUN_EVALUATION_LOG_DIR / run_id
        if logs.exists():
            shutil.copytree(logs, directory / "evidence", dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("image_build_dir"))
        atomic_json(path, summary)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "image_id": image.id}


def validate_controls(receipt, task, experiment_id):
    control = receipt["prebuilt_controls"]
    path = Path(control["path"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != control["sha256"]:
        raise ValueError("Prebuilt control evidence changed")
    summary = json.loads(path.read_text())
    image_id = next(item["id"] for item in receipt["images"] if item["tag"] == receipt["test_image"])
    if (summary.get("status") != "PASS" or summary.get("experiment_id") != experiment_id
            or summary.get("instance_id") != task["instance_id"] or summary.get("row_sha256") != task["row_sha256"]
            or summary.get("image_id") != image_id or control.get("image_id") != image_id
            or summary.get("image_tag") != receipt["test_image"]
            or [(item.get("name"), item.get("resolved")) for item in summary.get("controls", [])]
               != [("reference", True), ("unrelated", False)]):
        raise ValueError("Prebuilt controls do not match this task, image and experiment")
    return summary
