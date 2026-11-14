"""CPU-only recovery, immutability and cache-ownership checks for the final runner."""

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from src.evaluation.batch import execution_lock, read_state, report, run_batch, state_path
from src.evaluation.experiment import atomic_json, digest, freeze, load_dataset_lock, load_plan, readiness, verify_rows, selected_tasks
from src.evaluation import image_cache


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def protocol():
    value = json.loads((ROOT / "configs/evaluation/verified500.draft.json").read_text())
    # Synthetic test-only resolution, not approval of the draft research protocol.
    value.update(status="ready", unresolved=[])
    value["serving"].update(engine="vllm", version="0.8.5", max_output_tokens=4096,
                             stop=[], repetition_penalty=1)
    return value


@pytest.fixture
def rows():
    return [{"instance_id": f"org__repo-{index}", "repo": "org/repo", "version": "1.0",
             "base_commit": "a" * 40, "problem_statement": f"Issue {index}",
             "patch": "HIDDEN REFERENCE FIX", "test_patch": "HIDDEN TEST PATCH",
             "FAIL_TO_PASS": '["regression"]', "PASS_TO_PASS": '["existing"]'} for index in range(500)]


@pytest.fixture
def experiment(tmp_path, protocol, rows):
    directory = tmp_path / "experiment"
    plan = freeze(rows, protocol, "c" * 40, directory, ROOT)
    return plan, directory


def test_freeze_all_500_is_sorted_pinned_and_has_no_reference_text(experiment):
    plan, root = experiment
    assert len(plan["tasks"]) == 500
    assert plan["tasks"] == sorted(plan["tasks"], key=lambda task: task["instance_id"])
    assert "HIDDEN REFERENCE" not in (root / "experiment.json").read_text()
    assert "HIDDEN TEST" not in (root / "experiment.json").read_text()
    assert len((root / "instances.txt").read_text().splitlines()) == 500
    assert load_plan(root, ROOT) == plan


@pytest.mark.parametrize("problem", ["subset", "duplicate", "mutable_revision", "credentials"])
def test_freeze_rejects_bad_inputs(tmp_path, protocol, rows, problem):
    revision = "c" * 40
    if problem == "subset":
        rows.pop()
    elif problem == "duplicate":
        rows[-1] = rows[0]
    elif problem == "mutable_revision":
        revision = "main"
    else:
        protocol["api_key"] = "do-not-store"
    with pytest.raises(ValueError):
        freeze(rows, protocol, revision, tmp_path / "new", ROOT)


def test_cannot_overwrite_or_edit_frozen_plan(experiment, rows, protocol):
    plan, root = experiment
    with pytest.raises(FileExistsError):
        freeze(rows, protocol, "c" * 40, root, ROOT)
    changed = copy.deepcopy(plan)
    changed["protocol"]["max_turns"] = 200
    atomic_json(root / "experiment.json", changed)
    with pytest.raises(ValueError, match="modified"):
        load_plan(root)


def test_dataset_verification_includes_issue_and_hidden_tests(experiment, rows):
    plan, _ = experiment
    verify_rows(rows, plan)
    rows[0]["test_patch"] = "changed"
    with pytest.raises(ValueError, match="snapshot"):
        verify_rows(rows, plan)


def test_execution_source_is_pinned(tmp_path, protocol, rows):
    source = tmp_path / "source"
    (source / "src/evaluation").mkdir(parents=True)
    script = source / "src/evaluation/worker.py"
    script.write_text("before\n")
    root = tmp_path / "experiment"
    freeze(rows, protocol, "c" * 40, root, source)
    script.write_text("after\n")
    with pytest.raises(ValueError, match="source changed"):
        load_plan(root, source)


class FakeBackend:
    def __init__(self):
        self.calls = []
        self.fail_stage = None
        self.crash_stage = None
        self.crash_after_result = False

    def check_resources(self):
        pass

    def recover(self, stage, task, arm, directory):
        result = directory / "result.json"
        return result if result.exists() else None

    def execute(self, stage, task, arm, directory, state, timeout):
        self.calls.append((arm, task["instance_id"], stage))
        if self.fail_stage == stage:
            raise RuntimeError("synthetic stage failure")
        result = directory / "result.json"
        value = {"instance_id": task["instance_id"]}
        if stage == "infer":
            value["row"] = {"instance_id": task["instance_id"], "test_result": {"git_patch": "diff"}}
        if stage == "grade":
            value["status"] = "unresolved"
        if self.crash_stage != stage or self.crash_after_result:
            atomic_json(result, value)
        if self.crash_stage == stage:
            raise KeyboardInterrupt
        return result


def run(plan, root, backend, ids=None, **kwargs):
    return run_batch(plan, root, backend, "B0", ids or [plan["tasks"][0]["instance_id"]],
                     max_seconds=60, max_dollars=1, rate=1, **kwargs)


def test_successful_resume_makes_no_new_calls(experiment):
    plan, root = experiment
    backend = FakeBackend()
    run(plan, root, backend)
    assert len(backend.calls) == 3
    run(plan, root, backend)
    assert len(backend.calls) == 3
    assert report(plan, root)["coverage"]["B0"]["graded"] == 1
    assert len(report(plan, root)["episodes"]) == 1000


def test_grade_failure_retries_without_new_inference(experiment):
    plan, root = experiment
    backend = FakeBackend()
    backend.fail_stage = "grade"
    assert run(plan, root, backend)["blocked"]
    backend.fail_stage = None
    run(plan, root, backend, retry_failed=True)
    assert [call[2] for call in backend.calls] == ["prepare", "infer", "grade", "grade"]


def test_partial_inference_needs_explicit_retry(experiment):
    plan, root = experiment
    backend = FakeBackend()
    backend.crash_stage = "infer"
    with pytest.raises(KeyboardInterrupt):
        run(plan, root, backend)
    backend.crash_stage = None
    blocked = run(plan, root, backend, retry_failed=True)
    assert blocked["blocked"] and len(backend.calls) == 2
    run(plan, root, backend, retry_inference=True)
    assert [call[2] for call in backend.calls] == ["prepare", "infer", "infer", "grade"]


def test_committed_inference_is_recovered_after_crash(experiment):
    plan, root = experiment
    backend = FakeBackend()
    backend.crash_stage, backend.crash_after_result = "infer", True
    with pytest.raises(KeyboardInterrupt):
        run(plan, root, backend)
    backend.crash_stage = None
    run(plan, root, backend)
    assert [call[2] for call in backend.calls] == ["prepare", "infer", "grade"]


def test_explicit_regrade_does_not_recover_old_grade(experiment):
    plan, root = experiment
    backend = FakeBackend()
    run(plan, root, backend)
    path = state_path(root, "B0", plan["tasks"][0]["instance_id"])
    state = read_state(path, plan["experiment_id"])
    state["stages"]["grade"].update(state="failed", skip_recovery=True)
    atomic_json(path, state)
    run(plan, root, backend, retry_failed=True)
    assert [call[2] for call in backend.calls].count("infer") == 1
    assert [call[2] for call in backend.calls].count("grade") == 2


def test_completed_evidence_tampering_is_detected(experiment):
    plan, root = experiment
    backend = FakeBackend()
    run(plan, root, backend)
    directory = state_path(root, "B0", plan["tasks"][0]["instance_id"]).parent
    next(directory.glob("infer/attempt-*/result.json")).write_text("{}")
    with pytest.raises(ValueError):
        run(plan, root, backend)


def test_stop_marker_launches_nothing(experiment):
    plan, root = experiment
    (root / "STOP").touch()
    backend = FakeBackend()
    assert run(plan, root, backend)["stopped"]
    assert not backend.calls


def test_image_build_failure_pauses_before_more_builds(experiment):
    plan, root = experiment
    backend = FakeBackend()
    backend.fail_stage = "prepare"
    ids = [task["instance_id"] for task in plan["tasks"][:2]]
    summary = run(plan, root, backend, ids)
    assert len(summary["blocked"]) == 1 and summary["stopped"]
    assert len(backend.calls) == 1


def test_draft_protocol_cannot_launch(experiment):
    plan, root = experiment
    plan["protocol"]["status"] = "draft"
    with pytest.raises(ValueError, match="not executable"):
        run(plan, root, FakeBackend())


def test_checkout_lock_prevents_parallel_runners(tmp_path):
    with execution_lock(tmp_path):
        with pytest.raises(RuntimeError, match="Another batch"):
            with execution_lock(tmp_path):
                pytest.fail("lock was not enforced")


def test_cache_requires_both_arms_completed(experiment):
    plan, root = experiment
    backend = FakeBackend()
    run(plan, root, backend)
    with pytest.raises(ValueError, match="B1 grading"):
        image_cache.eviction_candidates(plan, root, [plan["tasks"][0]["instance_id"]])


def test_cache_only_removes_exact_registered_tag(monkeypatch):
    commands = []
    monkeypatch.setattr(image_cache, "inspect_image", lambda tag: {"id": "original"})
    monkeypatch.setattr(image_cache.subprocess, "run", lambda argv, **kw: commands.append(argv))
    candidates = [{"tag": "sweb.eval.x86_64.org__repo-0:latest", "id": "original"}]
    assert image_cache.evict(candidates)[0]["state"] == "would-remove"
    assert not commands
    image_cache.evict(candidates, execute=True)
    assert commands == [["docker", "image", "rm", candidates[0]["tag"]]]
    monkeypatch.setattr(image_cache, "inspect_image", lambda tag: {"id": "changed"})
    with pytest.raises(ValueError, match="changed"):
        image_cache.evict(candidates, execute=True)


def test_process_deadline_stops_a_real_child(tmp_path):
    from src.evaluation.process import Commands
    with pytest.raises(subprocess.TimeoutExpired):
        Commands(tmp_path, .1).run([sys.executable, "-c", "import time; time.sleep(20)"], tmp_path)


def test_cli_dry_run_never_constructs_backend(experiment, monkeypatch, capsys):
    plan, root = experiment
    spec = importlib.util.spec_from_file_location("eval_batch_cli", ROOT / "scripts/eval_batch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "OpenHandsBackend", lambda *a, **kw: pytest.fail("dry-run constructed backend"))
    module.main(["run", "--experiment", str(root), "--checkout", "/nonexistent",
                 "--arm", "B0", "--chunk", "0"])
    assert '"would_execute": false' in capsys.readouterr().out


def test_public_dataset_lock_is_complete_and_tamper_evident(tmp_path):
    source = ROOT / "experiments/manifests/verified500.dataset.json"
    locked = load_dataset_lock(source)
    assert locked["dataset"]["revision"] == "c104f840cc67f8b6eec6f759ebc8b2693d585d4a"
    assert len(locked["tasks"]) == 500
    assert "patch" not in locked["tasks"][0]
    locked["tasks"][0]["base_commit"] = "changed"
    target = tmp_path / "lock.json"
    atomic_json(target, locked)
    with pytest.raises(ValueError, match="modified"):
        load_dataset_lock(target)


@pytest.mark.parametrize("bad_revision", [False, True])
@pytest.mark.parametrize("separator", [False, True])
def test_real_entry_wrapper_enforces_revision_in_subprocess(experiment, rows, tmp_path, bad_revision, separator):
    _, root = experiment
    fake = tmp_path / "fake"
    fake.mkdir()
    atomic_json(fake / "rows.json", rows)
    (fake / "datasets.py").write_text(
        "import json\nfrom pathlib import Path\n"
        "def load_dataset(path, **kw):\n"
        "    assert kw['revision'] == '" + "c" * 40 + "'\n"
        "    return json.loads(Path(__file__).with_name('rows.json').read_text())\n")
    entry = fake / "entry.py"
    entry.write_text("import argparse\n"
                     "parser = argparse.ArgumentParser()\n"
                     "parser.add_argument('--agent-cls')\n"
                     "parser.add_argument('--max-iterations', type=int)\n"
                     "args = parser.parse_args()\n"
                     "assert args.agent_cls == 'CodeActAgent' and args.max_iterations == 30\n"
                     "from datasets import load_dataset\n"
                     "rows = load_dataset('princeton-nlp/SWE-bench_Verified', split='test'" +
                     (", revision='main'" if bad_revision else "") + ")\nprint(len(rows))\n")
    result = subprocess.run([sys.executable, str(ROOT / "scripts/aws_eval/run_pinned_entry.py"),
                             "--experiment", str(root), "--entry", str(entry)] +
                            (["--"] if separator else []) + ["--agent-cls", "CodeActAgent", "--max-iterations", "30"],
                            cwd=fake, env={**os.environ, "PYTHONPATH": str(fake)},
                            capture_output=True, text=True)
    if bad_revision:
        assert result.returncode and "different dataset revision" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "500"


def test_interruption_is_recorded_in_session(experiment):
    plan, root = experiment
    backend = FakeBackend()
    backend.crash_stage = "infer"
    with pytest.raises(KeyboardInterrupt):
        run(plan, root, backend)
    session = next((root / "sessions").glob("*.json"))
    assert json.loads(session.read_text())["state"] == "interrupted"


def test_disk_headroom_stops_without_starting_a_stage(experiment):
    plan, root = experiment
    backend = FakeBackend()
    def no_space():
        raise RuntimeError("disk full")
    backend.check_resources = no_space
    assert run(plan, root, backend)["stopped"] == "disk full"
    assert not backend.calls


def test_server_alias_alone_is_not_enough(protocol):
    from src.evaluation.openhands_backend import verify_server_argv
    model = protocol["models"]["B0"]
    argv = ["vllm", "serve", model["repo"], "--revision", model["revision"],
            "--tokenizer", model["tokenizer_repo"], "--tokenizer-revision", model["tokenizer_revision"],
            "--served-model-name", model["served_name"], "--max-model-len", "32768",
            "--generation-config", "vllm", "--dtype", "bfloat16",
            "--api-key", "never-record-this"]
    receipt = verify_server_argv(argv, model, protocol["serving"])
    assert "never-record-this" not in json.dumps(receipt)
    argv[argv.index("--revision") + 1] = "main"
    with pytest.raises(ValueError, match="frozen pin"):
        verify_server_argv(argv, model, protocol["serving"])


def test_previous_chunk_with_environment_failure_blocks_advance(experiment):
    plan, root = experiment
    spec = importlib.util.spec_from_file_location("batch_cli_pairing", ROOT / "scripts/eval_batch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    iid = plan["tasks"][0]["instance_id"]
    for arm in ("B0", "B1"):
        artifact = root / arm / "grade.json"
        atomic_json(artifact, {"instance_id": iid, "status": "test-env-failed"})
        atomic_json(state_path(root, arm, iid), {"experiment_id": plan["experiment_id"], "events": [],
                    "stages": {"grade": {"state": "done", "artifact": str(artifact),
                    "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()}}})
    with pytest.raises(ValueError, match="grading/environment review"):
        module.previous_chunks_complete(plan, root, 1)


@pytest.mark.parametrize("control_matches, expected", [(False, "grading-review-required"), (True, "unresolved")])
def test_backend_flags_regressions_without_matching_controls(experiment, tmp_path, control_matches, expected):
    from src.evaluation.openhands_backend import OpenHandsBackend
    plan, root = experiment
    task = plan["tasks"][0]
    checkout = tmp_path / "openhands"
    directory = root / "grade-fixture"
    directory.mkdir()
    settings = {"run_id": "fixture-run", "model_name": "fixture-model", "test_image_id": "image-one",
                "patch_sha256": "patch-hash", "agent_stop_reason": "iteration limit"}
    atomic_json(directory / "launch.json", settings)
    output = checkout / "logs/run_evaluation/fixture-run/fixture-model" / task["instance_id"]
    detail = {"resolved": False, "patch_successfully_applied": True,
              "tests_status": {"FAIL_TO_PASS": {"success": ["fix"], "failure": []},
                               "PASS_TO_PASS": {"success": [], "failure": ["existing"]}}}
    atomic_json(output / "report.json", {task["instance_id"]: detail})
    atomic_json(root / "preflight.json", {"controls": [{"instance_id": task["instance_id"],
                 "image_id": "image-one" if control_matches else "old-image"}]})
    backend = OpenHandsBackend(plan, root, checkout)
    artifact = backend.collect_grade(task, directory)
    result = json.loads(artifact.read_text())
    assert result["status"] == expected
    assert result["agent_stop_reason"] == "iteration limit"
    assert (directory / "evidence/report.json").exists()


@pytest.mark.parametrize("output_limit", [None, 4096])
def test_backend_collects_and_checks_real_completion_artifacts(experiment, tmp_path, output_limit):
    from src.evaluation.openhands_backend import OpenHandsBackend
    plan, root = experiment
    plan["protocol"]["serving"]["max_output_tokens"] = output_limit
    task = plan["tasks"][0]
    checkout = tmp_path / "openhands"
    directory = root / "inference-fixture"
    directory.mkdir()
    atomic_json(directory / "launch.json", {"experiment_name": "fixture"})
    output = checkout / "evaluation/evaluation_outputs/outputs/model-fixture-run_1"
    output.mkdir(parents=True)
    llm = {"model": "openai/" + plan["protocol"]["models"]["B0"]["served_name"],
           **{key: plan["protocol"]["serving"][key] for key in ("temperature", "top_p", "max_output_tokens")}}
    row = {"instance_id": task["instance_id"], "metadata": {"llm_config": llm},
           "test_result": {"git_patch": "saved patch"}}
    (output / "output.jsonl").write_text(json.dumps(row) + "\n")
    completion = output / "llm_completions" / task["instance_id"] / "call.json"
    atomic_json(completion, {"kwargs": {"stop": []}})
    backend = OpenHandsBackend(plan, root, checkout)
    artifact = backend.collect_inference(task, "B0", directory)
    assert json.loads(artifact.read_text())["row"] == row
    assert (directory / "raw/llm_completions" / task["instance_id"] / "call.json").exists()
    atomic_json(completion, {"kwargs": {"stop": ["unexpected"]}})
    with pytest.raises(ValueError, match="completion stop"):
        backend.collect_inference(task, "B0", directory)


def test_repo_protocol_is_executable_without_changing_existing_output_default(tmp_path, rows):
    protocol = json.loads((ROOT / "configs/evaluation/verified500.repo-settings.json").read_text())
    assert not readiness(protocol)
    assert protocol["scaffold"]["agent_version"] == "2.2"
    assert protocol["serving"]["engine"] == "vllm"
    assert protocol["serving"]["max_output_tokens"] is None
    assert protocol["serving"]["stop"] == ["</function"]
    assert protocol["max_turns"] == 100
    plan = freeze(rows, protocol, "c" * 40, tmp_path / "repo-settings", ROOT)
    assert not readiness(plan["protocol"])


def test_unspecified_output_limit_still_requires_explicit_default_policy(protocol):
    protocol["serving"]["max_output_tokens"] = None
    assert readiness(protocol)
    protocol["serving"]["max_output_tokens_source"] = "scaffold-default"
    assert not readiness(protocol)


def test_pilot_runs_and_reports_only_declared_issues(tmp_path, protocol, rows):
    ids = [row["instance_id"] for row in rows[:3]]
    protocol["selection"] = {"instance_ids": ids}
    protocol["controls"] = ids
    root = tmp_path / "pilot"
    plan = freeze(rows, protocol, "c" * 40, root, ROOT)
    assert len(plan["tasks"]) == 500 and len(selected_tasks(plan)) == 3
    verify_rows(rows, plan)
    backend = FakeBackend()
    run(plan, root, backend, ids)
    value = report(plan, root)
    assert value["expected_episodes"] == 6 and len(value["episodes"]) == 6
    assert value["coverage"]["B0"] == {"resolved": 0, "graded": 3, "denominator": 3}
    with pytest.raises(ValueError, match="outside"):
        run(plan, root, backend, [rows[3]["instance_id"]])


@pytest.mark.parametrize("problem", ["unknown", "duplicate", "empty", "controls_outside"])
def test_invalid_pilot_selection_is_rejected_before_freeze(tmp_path, protocol, rows, problem):
    ids = [row["instance_id"] for row in rows[:3]]
    protocol["controls"] = ids[:1]
    if problem == "unknown":
        ids[-1] = "not__in-manifest-1"
    elif problem == "duplicate":
        ids[-1] = ids[0]
    elif problem == "empty":
        ids = []
    else:
        protocol["controls"] = [rows[4]["instance_id"]]
    protocol["selection"] = {"instance_ids": ids}
    with pytest.raises(ValueError):
        freeze(rows, protocol, "c" * 40, tmp_path / "bad-pilot", ROOT)
    assert not (tmp_path / "bad-pilot").exists()


def test_pilot_has_only_one_three_issue_chunk(tmp_path, protocol, rows):
    ids = [row["instance_id"] for row in rows[:3]]
    protocol.update(selection={"instance_ids": ids}, controls=ids)
    protocol["storage"]["chunk_size"] = 3
    plan = freeze(rows, protocol, "c" * 40, tmp_path / "pilot", ROOT)
    spec = importlib.util.spec_from_file_location("pilot_batch_cli", ROOT / "scripts/eval_batch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.chunk(plan, 0) == ids
    with pytest.raises(ValueError, match="0..0"):
        module.chunk(plan, 1)


def test_wrapper_json_transport_preserves_target_experiment_flag(experiment, tmp_path):
    _, root = experiment
    fake = tmp_path / "fake-helper"
    fake.mkdir()
    (fake / "datasets.py").write_text("def load_dataset(*args, **kwargs): raise AssertionError('not used')\n")
    entry = fake / "target.py"
    entry.write_text("import argparse\np=argparse.ArgumentParser()\n"
                     "p.add_argument('mode')\np.add_argument('--experiment', required=True)\n"
                     "p.add_argument('--instance-id', required=True)\na=p.parse_args()\n"
                     "assert a.mode == 'grade' and a.experiment == 'target-value'\n"
                     "assert a.instance_id == 'org__repo-1'\nprint('PASS')\n")
    result = subprocess.run([sys.executable, str(ROOT / "scripts/aws_eval/run_pinned_entry.py"),
                "--experiment", str(root), "--entry", str(entry), "--argv-json",
                json.dumps(["grade", "--experiment", "target-value", "--instance-id", "org__repo-1"])],
                cwd=fake, env={**os.environ, "PYTHONPATH": str(fake)}, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "PASS"
