"""Validate build-free grading, image identity and runner routing without Docker."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import importlib.util
import sys
from types import ModuleType, SimpleNamespace

import pytest

from src.evaluation.experiment import atomic_json, freeze, readiness
from src.evaluation.prebuilt import check_control, existing_image_only, grade_from_image, validate_controls
from src.evaluation.openhands_backend import OpenHandsBackend


ROOT = Path(__file__).resolve().parents[1]


def detail(resolved=True):
    return {"resolved": resolved, "patch_successfully_applied": True,
            "tests_status": {"FAIL_TO_PASS": {"success": ["fix"] if resolved else [],
                                               "failure": [] if resolved else ["fix"]},
                             "PASS_TO_PASS": {"success": ["existing"], "failure": []}}}


@pytest.mark.parametrize("expected", [True, False])
@pytest.mark.parametrize("has_existing", [True, False])
def test_controls_check_all_declared_tests_including_empty_existing(expected, has_existing):
    row = {"FAIL_TO_PASS": '["fix"]', "PASS_TO_PASS": '["existing"]' if has_existing else '[]'}
    check_control(detail(expected), row, expected)


@pytest.mark.parametrize("problem", ["missing", "regression", "existing", "unapplied"])
def test_bad_reference_never_qualifies_image(problem):
    row = {"FAIL_TO_PASS": '["fix"]', "PASS_TO_PASS": '["existing"]'}
    value = detail()
    if problem == "missing":
        value["tests_status"]["FAIL_TO_PASS"]["success"] = []
    elif problem == "regression":
        value["resolved"] = False
    elif problem == "existing":
        value["tests_status"]["PASS_TO_PASS"]["failure"] = ["existing"]
    else:
        value["patch_successfully_applied"] = False
    with pytest.raises(ValueError):
        check_control(value, row, True)


@pytest.fixture
def harness(monkeypatch):
    modules = {name: ModuleType(name) for name in ("swebench", "swebench.harness",
               "swebench.harness.docker_build", "swebench.harness.test_spec", "swebench.harness.run_evaluation")}
    modules["swebench"].harness = modules["swebench.harness"]
    for short in ("docker_build", "test_spec", "run_evaluation"):
        setattr(modules["swebench.harness"], short, modules["swebench.harness." + short])
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    builder = modules["swebench.harness.docker_build"]
    def unexpected(*args, **kwargs):
        pytest.fail("A build path was reached")
    builder.build_instance_image = unexpected
    client = SimpleNamespace(api=SimpleNamespace(build=unexpected),
                images=SimpleNamespace(get=lambda key: SimpleNamespace(id="image-one", attrs={"Architecture": "amd64"})))
    return modules, client, unexpected


def test_build_guard_is_restored_after_error_and_rejects_wrong_image(harness):
    modules, client, original = harness
    builder = modules["swebench.harness.docker_build"]
    with pytest.raises(RuntimeError, match="synthetic"):
        with existing_image_only(client, "image-one"):
            with pytest.raises(RuntimeError, match="forbidden"):
                client.api.build()
            with pytest.raises(ValueError, match="identity"):
                builder.build_instance_image(SimpleNamespace(instance_image_key="other"), client, None)
            raise RuntimeError("synthetic")
    assert builder.build_instance_image is original and client.api.build is original


def test_grading_uses_pinned_id_and_original_harness(harness):
    modules, client, _ = harness
    @dataclass
    class Spec:
        instance_id: str
        arch: str = "arm64"
    specs = modules["swebench.harness.test_spec"]
    specs.TestSpec, specs.make_test_spec = Spec, lambda row: Spec(row["instance_id"])
    def run_instance(spec, pred, rm, rebuild, actual_client, run_id, timeout):
        assert spec.arch == "x86_64" and spec.instance_image_key == "image-one"
        assert (rm, rebuild, run_id, timeout) == (False, False, "unique-run", 30)
        modules["swebench.harness.docker_build"].build_instance_image(spec, actual_client,
                                                             SimpleNamespace(info=lambda msg: None))
        return spec.instance_id, {spec.instance_id: detail()}
    modules["swebench.harness.run_evaluation"].run_instance = run_instance
    assert grade_from_image({"instance_id": "task"}, {"instance_id": "task"}, client,
                            "image-one", "unique-run", 30)["resolved"]


def control_receipt(root, task, experiment_id="experiment"):
    path = root / "controls/summary.json"
    atomic_json(path, {"status": "PASS", "experiment_id": experiment_id,
                      "instance_id": task["instance_id"], "row_sha256": task["row_sha256"],
                      "image_id": "image-one", "image_tag": "source-image",
                      "controls": [{"name": "reference", "resolved": True},
                                   {"name": "unrelated", "resolved": False}]})
    return {"grading_mode": "prebuilt", "row_sha256": task["row_sha256"],
            "test_image": "source-image", "images": [{"tag": "source-image", "id": "image-one"}],
            "prebuilt_controls": {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                  "image_id": "image-one"}}


@pytest.mark.parametrize("problem", ["hash", "image", "task", "experiment"])
def test_controls_cannot_be_reused_for_different_evidence_or_task(tmp_path, problem):
    task = {"instance_id": "task", "row_sha256": "row-hash"}
    receipt = control_receipt(tmp_path, task)
    validate_controls(receipt, task, "experiment")
    experiment_id = "experiment"
    if problem == "hash":
        Path(receipt["prebuilt_controls"]["path"]).write_text("{}")
    elif problem == "image":
        receipt["images"][0]["id"] = "image-two"
    elif problem == "task":
        task["instance_id"] = "other"
    else:
        experiment_id = "other"
    with pytest.raises(ValueError):
        validate_controls(receipt, task, experiment_id)


def test_runner_routes_saved_patch_to_prebuilt_grader(tmp_path, monkeypatch):
    import src.evaluation.openhands_backend as module
    protocol = json.loads((ROOT / "configs/evaluation/verified500.prebuilt.json").read_text())
    assert not readiness(protocol)
    task = {"instance_id": "task", "row_sha256": "row-hash"}
    plan = {"protocol": protocol, "experiment_id": "experiment"}
    backend = OpenHandsBackend(plan, tmp_path, tmp_path)
    receipt = control_receipt(tmp_path, task)
    monkeypatch.setattr(backend, "prepared", lambda task: receipt)
    monkeypatch.setattr(backend, "check_controls", lambda: None)
    artifact = tmp_path / "inference.json"
    atomic_json(artifact, {"row": {"instance_id": "task", "test_result": {"git_patch": "saved patch"}},
                           "patch_sha256": "patch-hash"})
    calls = []
    class Commands:
        def __init__(self, directory, timeout):
            pass
        def run(self, argv, cwd, env):
            calls.append(argv)
            if any("convert_oh_output_to_swe_json.py" in part for part in argv):
                target_args = json.loads(argv[argv.index("--argv-json") + 1])
                Path(target_args[0]).with_name("output.swebench.jsonl").write_text(json.dumps({
                    "instance_id": "task", "model_patch": "saved patch"}))
    monkeypatch.setattr(module, "Commands", Commands)
    monkeypatch.setattr(backend, "collect_grade", lambda task, directory: directory / "result.json")
    directory = tmp_path / "grade"
    directory.mkdir()
    backend.execute("grade", task, "B0", directory, {"stages": {"infer": {"artifact": str(artifact)}}}, 60)
    assert any("prebuilt_harness.py" in arg for arg in calls[-1])
    assert not any("module:swebench.harness.run_evaluation" in arg for arg in calls[-1])
    assert "saved patch" in (directory / "output.jsonl").read_text()


def test_prebuilt_recipe_does_not_accept_rebuilt_image_repairs():
    protocol = json.loads((ROOT / "configs/evaluation/verified500.prebuilt.json").read_text())
    protocol["test_repairs"] = {"task": "matplotlib-pandas153-v1"}
    assert any("legacy test_repairs" in item for item in readiness(protocol))


@pytest.mark.parametrize("control_fails", [False, True])
def test_preparation_never_builds_harness_images_and_requires_controls(tmp_path, monkeypatch, harness, control_fails):
    import src.evaluation.prebuilt as prebuilt
    import src.evaluation.image_cache as cache
    modules, _, forbidden = harness
    for name in ("build_env_images", "build_container", "setup_logger", "close_logger"):
        setattr(modules["swebench.harness.docker_build"], name, forbidden)
    modules["swebench.harness.test_spec"].make_test_spec = forbidden
    constants = ModuleType("swebench.harness.constants")
    constants.ENV_IMAGE_BUILD_DIR = constants.INSTANCE_IMAGE_BUILD_DIR = tmp_path / "unused"
    monkeypatch.setitem(sys.modules, constants.__name__, constants)
    rows = [{"instance_id": f"org__repo-{i}", "repo": "org/repo", "version": "1",
             "base_commit": "a" * 40, "problem_statement": "issue", "patch": "fix",
             "test_patch": "tests", "FAIL_TO_PASS": '["fix"]', "PASS_TO_PASS": '["existing"]'} for i in range(500)]
    protocol = json.loads((ROOT / "configs/evaluation/verified500.prebuilt.json").read_text())
    root = tmp_path / "experiment"
    freeze(rows, protocol, "c" * 40, root, ROOT)
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *a, **kw: rows))
    client = SimpleNamespace(images=SimpleNamespace(pull=forbidden), close=lambda: None)
    monkeypatch.setitem(sys.modules, "docker", SimpleNamespace(from_env=lambda: client))
    monkeypatch.setattr(cache, "inspect_image", lambda tag: {"tag": tag, "id": "image-one"})
    calls = []
    def controls(*args, **kwargs):
        calls.append("controls")
        if control_fails:
            raise ValueError("Control failed")
        return {"image_id": "image-one"}
    monkeypatch.setattr(prebuilt, "run_controls", controls)
    monkeypatch.setitem(sys.modules, "prepare_runtime_image", SimpleNamespace(
        IMAGE_REPO=protocol["runtime"]["image_repo"],
        prepare=lambda base: calls.append("runtime") or "runtime-image"))
    monkeypatch.setitem(sys.modules, "openhands.runtime.utils", SimpleNamespace(runtime_build=SimpleNamespace(
        oh_version="test", get_hash_for_lock_files=lambda base: "lock", get_hash_for_source_files=lambda: "source")))
    path = ROOT / "scripts/aws_eval/prepare_batch_task.py"
    spec = importlib.util.spec_from_file_location("prepare_prebuilt_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = root / "prepared/org__repo-0/receipt.json"
    monkeypatch.setattr(sys, "argv", [str(path), "--experiment", str(root), "--instance-id", "org__repo-0", "--output", str(output)])
    if control_fails:
        with pytest.raises(ValueError, match="Control failed"):
            module.main()
        assert calls == ["controls"] and not output.exists()
    else:
        module.main()
        receipt = json.loads(output.read_text())
        assert calls == ["controls", "runtime"]
        assert receipt["grading_mode"] == "prebuilt" and len(receipt["images"]) == 2
        assert receipt["test_image"].startswith("docker.io/xingyaoww/")


@pytest.mark.parametrize("fail", [False, True])
def test_entrypoint_closes_docker_sdk_client_without_context_manager(tmp_path, monkeypatch, fail):
    import src.evaluation.experiment as experiment
    import src.evaluation.prebuilt as prebuilt
    row = {"instance_id": "task"}
    plan = {"protocol": {"grading": {"mode": "prebuilt"}}, "experiment_id": "experiment",
            "dataset": {"name": "test", "revision": "c" * 40}, "tasks": [row]}
    monkeypatch.setattr(experiment, "load_plan", lambda *a: plan)
    monkeypatch.setattr(experiment, "verify_rows", lambda *a: None)
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *a, **kw: [row]))
    closed = []
    monkeypatch.setitem(sys.modules, "docker", SimpleNamespace(from_env=lambda: SimpleNamespace(close=lambda: closed.append(True))))
    def controls(*args):
        if fail:
            raise RuntimeError("synthetic control error")
        return {"status": "PASS"}
    monkeypatch.setattr(prebuilt, "run_controls", controls)
    path = ROOT / "scripts/aws_eval/prebuilt_harness.py"
    spec = importlib.util.spec_from_file_location("prebuilt_entry_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", [str(path), "controls", "--experiment", str(tmp_path),
                       "--instance-id", "task", "--image", "source", "--output-root", str(tmp_path), "--timeout", "30"])
    if fail:
        with pytest.raises(RuntimeError, match="synthetic control error"):
            module.main()
    else:
        module.main()
    assert closed == [True]


@pytest.mark.parametrize("limit", [0, -1, True, 30.5, "30", None])
def test_turn_limit_rejects_invalid_values(limit):
    protocol = json.loads((ROOT / "configs/evaluation/verified500.prebuilt-30turns.json").read_text())
    protocol["max_turns"] = limit
    assert any("max_turns" in item for item in readiness(protocol))


@pytest.mark.parametrize("arm", ["B0", "B1"])
def test_thirty_turn_limit_is_forwarded_to_agent_for_both_arms(tmp_path, monkeypatch, arm):
    import src.evaluation.openhands_backend as module
    protocol = json.loads((ROOT / "configs/evaluation/verified500.prebuilt-30turns.json").read_text())
    assert protocol["max_turns"] == 30 and not readiness(protocol)
    backend = OpenHandsBackend({"protocol": protocol, "experiment_id": "experiment",
                               "dataset": {"name": "princeton-nlp/SWE-bench_Verified"}}, tmp_path, tmp_path)
    monkeypatch.setattr(backend, "prepared", lambda task: {})
    monkeypatch.setattr(backend, "check_controls", lambda: None)
    monkeypatch.setattr(backend, "host_check", lambda arm: {})
    monkeypatch.setattr(backend, "collect_inference", lambda task, arm, directory: directory / "result.json")
    selection = tmp_path / "evaluation/swe_bench/config.toml"
    selection.parent.mkdir(parents=True)
    selection.write_text('selected_ids = ["original"]\n')
    directory = tmp_path / "inference-attempt"
    directory.mkdir()
    calls = []
    class Commands:
        def __init__(self, *args):
            pass
        def run(self, argv, *args):
            calls.append(argv)
    monkeypatch.setattr(module, "Commands", Commands)
    backend.execute("infer", {"instance_id": "task"}, arm, directory, {}, 60)
    target_args = json.loads(calls[0][calls[0].index("--argv-json") + 1])
    assert target_args[target_args.index("--max-iterations") + 1] == "30"
    assert target_args[target_args.index("--llm-config") + 1] == protocol["models"][arm]["llm_config"]
    assert selection.read_text() == 'selected_ids = ["original"]\n'
    assert not (tmp_path / "selection-backup.json").exists()
