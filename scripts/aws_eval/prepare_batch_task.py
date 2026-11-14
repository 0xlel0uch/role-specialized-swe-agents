"""Prepare a task's runtime and actual harness image, without an agent rollout."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import uuid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.path.insert(0, str(Path.cwd()))
    from src.evaluation.experiment import load_plan, verify_rows, atomic_json
    from src.evaluation.image_cache import inspect_image
    from src.evaluation.prebuilt import grading_mode, run_controls, validate_controls
    from datasets import load_dataset
    import docker
    from swebench.harness.test_spec import make_test_spec
    from swebench.harness.docker_build import build_env_images, build_container, setup_logger, close_logger
    from swebench.harness.constants import ENV_IMAGE_BUILD_DIR, INSTANCE_IMAGE_BUILD_DIR
    from prepare_runtime_image import prepare, IMAGE_REPO
    from openhands.runtime.utils import runtime_build

    plan = load_plan(args.experiment)
    dataset = load_dataset(plan["dataset"]["name"], split="test", revision=plan["dataset"]["revision"])
    rows = list(dataset)
    verify_rows(rows, plan)
    row = next(row for row in rows if row["instance_id"] == args.instance_id)
    # Match get_instance_docker_image exactly: the untagged string is also hashed.
    base = f"docker.io/xingyaoww/sweb.eval.x86_64.{args.instance_id.replace('__', '_s_').lower()}"
    client = docker.from_env()
    before_base = inspect_image(base)
    if before_base is None:
        client.images.pull(base, platform="linux/amd64")
    mode = grading_mode(plan["protocol"])
    control = None
    if mode == "prebuilt":
        if plan["protocol"].get("test_repairs"):
            raise ValueError("Prebuilt grading does not apply legacy image repairs")
        source_image = inspect_image(base)
        control_cache = args.output.parent / "prebuilt-controls.json"
        if control_cache.exists():
            control = json.loads(control_cache.read_text())
            task = next(task for task in plan["tasks"] if task["instance_id"] == args.instance_id)
            validate_controls({"prebuilt_controls": control, "images": [source_image], "test_image": base},
                              task, plan["experiment_id"])
        else:
            control = run_controls(row, client, base, args.output.parent / "compatibility",
                                   plan["protocol"]["timeouts"]["test"], plan["experiment_id"])
            atomic_json(control_cache, control)
    expected_runtime = (f"{IMAGE_REPO}:oh_v{runtime_build.oh_version}_"
                        f"{runtime_build.get_hash_for_lock_files(base)}_"
                        f"{runtime_build.get_hash_for_source_files()}")
    before_runtime = inspect_image(expected_runtime)
    runtime_image = prepare(base)
    if mode == "prebuilt":
        images = []
        for tag, created in ((base, before_base is None), (runtime_image, before_runtime is None)):
            image = inspect_image(tag)
            if image is None:
                raise RuntimeError(f"Prepared image missing: {tag}")
            images.append({**image, "created_by_runner": created})
        atomic_json(args.output, {"instance_id": args.instance_id, "images": images,
                                 "grading_mode": mode, "prebuilt_controls": control,
                                 "runtime_image": runtime_image, "test_image": base,
                                 "runtime_repo": IMAGE_REPO, "row_sha256": next(
                                     task["row_sha256"] for task in plan["tasks"] if task["instance_id"] == args.instance_id)})
        client.close()
        return
    if mode != "build":
        raise ValueError("Unsupported grading mode")
    spec = make_test_spec(row)
    before_test = inspect_image(spec.instance_image_key)
    before_env = inspect_image(spec.env_image_key)
    # build_env_images can otherwise run later even when a task image is present.
    build_env_images(client, [row], force_rebuild=False, max_workers=1)
    run_id = "batch-prepare-" + uuid.uuid4().hex
    logger = setup_logger(args.instance_id, args.output.parent / "build-test-image.log")
    container = None
    try:
        container = build_container(spec, client, run_id, logger, nocache=False, force_rebuild=False)
    finally:
        if container is not None:
            container.remove()
        close_logger(logger)
        for source in (ENV_IMAGE_BUILD_DIR / spec.env_image_key.replace(":", "__"),
                       INSTANCE_IMAGE_BUILD_DIR / spec.instance_image_key.replace(":", "__")):
            if source.exists():
                shutil.copytree(source, args.output.parent / "image-builds" / source.name, dirs_exist_ok=True)
    # A targeted repair is explicitly declared in the frozen protocol, never guessed.
    repaired = plan["protocol"].get("test_repairs", {}).get(args.instance_id)
    if repaired:
        if repaired != "matplotlib-pandas153-v1" or args.instance_id != "matplotlib__matplotlib-24026":
            raise ValueError("Unsupported test environment repair")
        import importlib.util
        path = Path(__file__).with_name("08_repair_matplotlib_image.py")
        module_spec = importlib.util.spec_from_file_location("repair", path)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        module.repair()
    images = []
    for tag, created in ((base, before_base is None),
                         (runtime_image, before_runtime is None), (spec.instance_image_key, before_test is None),
                         (spec.env_image_key, before_env is None)):
        image = inspect_image(tag)
        if image is None:
            raise RuntimeError(f"Prepared image missing: {tag}")
        images.append({**image, "created_by_runner": created})
    atomic_json(args.output, {"instance_id": args.instance_id, "images": images,
                             "runtime_image": runtime_image, "test_image": spec.instance_image_key,
                             "runtime_repo": IMAGE_REPO, "row_sha256": next(
                                 task["row_sha256"] for task in plan["tasks"] if task["instance_id"] == args.instance_id)})


if __name__ == "__main__":
    main()
