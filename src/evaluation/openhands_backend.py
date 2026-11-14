"""Execution adapter for the audited author-fork revision; no server auto-launch."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tomllib
import urllib.request
import uuid

from src.evaluation.experiment import atomic_json, selected_tasks
from src.evaluation.image_cache import inspect_image
from src.evaluation.process import Commands
from src.evaluation.prebuilt import grading_mode, validate_controls


def verify_server_argv(argv: list[str], model: dict, serving: dict) -> dict:
    """Check the live vLLM process, rather than trusting its served alias alone."""
    if serving["engine"] != "vllm":
        raise ValueError("Serving-process verification is implemented only for vLLM; validate an adapter for the selected engine")
    if "serve" in argv:
        actual_repo = argv[argv.index("serve") + 1]
    else:
        actual_repo = None
    expected = {"--revision": model["revision"], "--tokenizer": model["tokenizer_repo"],
                "--tokenizer-revision": model["tokenizer_revision"],
                "--served-model-name": model["served_name"],
                "--max-model-len": str(serving["context_tokens"]),
                "--generation-config": "vllm", "--dtype": "bfloat16"}
    settings = {}
    for flag, value in expected.items():
        matches = [argv[index + 1] for index, item in enumerate(argv[:-1]) if item == flag]
        if matches != [value]:
            raise ValueError(f"Live server process differs from the frozen pin: {flag}")
        settings[flag] = value
    if actual_repo != model["repo"] or serving["repetition_penalty"] != 1:
        raise ValueError("Live server model or generation defaults differ")
    return {"model_repo": actual_repo, "flags": settings}


class OpenHandsBackend:
    def __init__(self, plan: dict, root: Path, checkout: Path, *, server_python: Path | None = None,
                 server_pid: int | None = None):
        self.plan, self.root, self.checkout = plan, root.resolve(), checkout.resolve()
        self.source = Path(__file__).resolve().parents[2]
        self.scripts = self.source / "scripts/aws_eval"
        self.server_python = server_python
        self.server_pid = server_pid
        self.protocol = plan["protocol"]
        self.env = dict(os.environ, RUNTIME="eventstream", USE_INSTANCE_IMAGE="true",
                        USE_HINT_TEXT="false", RUN_WITH_BROWSING="false",
                        OH_RUNTIME_RUNTIME_IMAGE_REPO=self.protocol["runtime"]["image_repo"])
        for key in ("ALLHANDS_API_KEY", "SANDBOX_REMOTE_RUNTIME_API_URL", "EVAL_DOCKER_IMAGE_PREFIX"):
            self.env.pop(key, None)

    def command(self, entry: str, args: list[str]) -> list[str]:
        return ["poetry", "run", "python", str(self.scripts / "run_pinned_entry.py"),
                "--experiment", str(self.root), "--entry", entry, "--argv-json", json.dumps(args)]

    def check_resources(self):
        minimum = self.protocol["storage"]["min_free_gib"] * 1024 ** 3
        for path in (self.root, self.checkout, Path("/var/lib/docker") if Path("/var/lib/docker").exists() else self.checkout):
            if shutil.disk_usage(path).free < minimum:
                raise RuntimeError(f"Disk headroom below frozen minimum at {path}; no automatic pruning")

    def host_check(self, arm: str | None = None) -> dict:
        self.check_resources()
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.checkout, text=True).strip()
        if sha != self.protocol["scaffold"]["commit"]:
            raise ValueError("OpenHands checkout differs from frozen commit")
        if subprocess.check_output(["git", "diff", "--name-only", "HEAD"], cwd=self.checkout, text=True).strip():
            raise ValueError("OpenHands has tracked modifications")
        harness = json.loads(subprocess.check_output([
            "poetry", "run", "python", "-c",
            "import json; from importlib.metadata import distribution; "
            "print(distribution('swebench').read_text('direct_url.json') or '{}')",
        ], cwd=self.checkout, text=True))
        if harness.get("vcs_info", {}).get("commit_id") != self.protocol["harness"]["commit"]:
            raise ValueError("Installed harness commit cannot be verified against the frozen pin")
        receipt = {"scaffold_commit": sha, "harness": harness}
        if arm:
            model = self.protocol["models"][arm]
            actual_stop = json.loads(subprocess.check_output([
                "poetry", "run", "python", "-c",
                "import json; from openhands.llm.fn_call_converter import STOP_WORDS; print(json.dumps(STOP_WORDS))",
            ], cwd=self.checkout, text=True))
            if actual_stop != self.protocol["serving"]["stop"]:
                raise ValueError("Scaffold stop sequences differ from the frozen protocol")
            config = tomllib.loads((self.checkout / "config.toml").read_text())
            group = config["llm"][model["llm_config"].removeprefix("llm.")]
            for key, expected in (("model", "openai/" + model["served_name"]),
                                  ("temperature", 0), ("top_p", self.protocol["serving"]["top_p"]),
                                  ("max_output_tokens", self.protocol["serving"]["max_output_tokens"]),
                                  ("log_completions", True)):
                if group.get(key) != expected:
                    raise ValueError(f"LLM config differs from frozen setting: {key}")
            base_url = group["base_url"].rstrip("/")
            request = urllib.request.Request(base_url + "/models", headers={
                "Authorization": "Bearer " + group.get("api_key", ""),
            })
            with urllib.request.urlopen(request, timeout=10) as response:
                models = json.load(response)["data"]
            matching = [item for item in models if item["id"] == model["served_name"]]
            if len(matching) != 1:
                raise ValueError("Endpoint does not serve the selected frozen arm")
            if matching[0].get("max_model_len", 32768) != 32768:
                raise ValueError("Endpoint context length differs")
            if self.server_python is None:
                raise ValueError("Provide the Python executable used to start the server")
            if self.server_pid is None:
                raise ValueError("Provide the live serving parent PID with --server-pid")
            command_path = Path("/proc") / str(self.server_pid) / "cmdline"
            argv = command_path.read_bytes().decode().strip("\0").split("\0")
            process_settings = verify_server_argv(argv, model, self.protocol["serving"])
            installed = subprocess.check_output([
                str(self.server_python), "-c", "from importlib.metadata import version; "
                f"print(version({self.protocol['serving']['engine']!r}))",
            ], text=True).strip()
            if installed != self.protocol["serving"]["version"]:
                raise ValueError("Serving environment version differs from frozen protocol")
            # Never serialize the API key or entire config.
            receipt.update(arm=arm, model_listing=matching[0], serving_version=installed,
                           process={"pid": self.server_pid, **process_settings},
                           llm_settings={key: group.get(key) for key in (
                               "model", "temperature", "top_p", "max_output_tokens", "log_completions")})
        return receipt

    def check_controls(self):
        path = self.root / "preflight.json"
        if not path.exists():
            raise ValueError("Run the explicit preflight controls before batch execution")
        receipt = json.loads(path.read_text())
        if receipt["experiment_id"] != self.plan["experiment_id"]:
            raise ValueError("Preflight belongs to another experiment")
        for item in receipt["controls"]:
            evidence = Path(item["evidence"])
            if hashlib.sha256(evidence.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError("Control evidence changed")
            actual = inspect_image(item["image_tag"])
            if actual is None or actual["id"] != item["image_id"]:
                raise ValueError("A control image changed or was evicted; repeat preflight")
        required = set(self.protocol["controls"])
        if not required <= {item["instance_id"] for item in receipt["controls"]}:
            raise ValueError("Preflight does not cover the declared control tasks")

    def preflight(self, timeout: float, extra_controls=()) -> dict:
        host = self.host_check()
        controls = []
        session = self.root / "preflights" / uuid.uuid4().hex
        session.mkdir(parents=True)
        commands = Commands(session, timeout)
        tasks = {task["instance_id"]: task for task in selected_tasks(self.plan)}
        for iid in dict.fromkeys([*self.protocol["controls"], *extra_controls]):
            if iid not in tasks:
                raise ValueError("Control task outside frozen manifest")
            directory = session / iid
            directory.mkdir()
            prepared = self.ensure_prepared(tasks[iid], commands)
            if grading_mode(self.protocol) == "prebuilt":
                summary = validate_controls(prepared, tasks[iid], self.plan["experiment_id"])
                evidence = Path(prepared["prebuilt_controls"]["path"])
                image_id, image_tag = summary["image_id"], prepared["test_image"]
            else:
                commands.run(self.command(str(self.scripts / "07_check_harness.py"), [
                    iid, "--output-root", str(directory), "--experiment", str(self.root),
                ]), self.checkout, self.env)
                summaries = list(directory.glob("*/summary.json"))
                if len(summaries) != 1:
                    raise ValueError("Expected one fresh control summary")
                evidence = summaries[0]
                summary = json.loads(evidence.read_text())
                image_id, image_tag = summary["test_image"]["id"], f"sweb.eval.x86_64.{iid}:latest"
            if summary.get("status") != "PASS" or [r["resolved"] for r in summary["controls"]] != [True, False]:
                raise ValueError("Reference/negative controls did not pass")
            controls.append({"instance_id": iid, "evidence": str(evidence),
                             "sha256": hashlib.sha256(evidence.read_bytes()).hexdigest(),
                             "image_id": image_id, "image_tag": image_tag})
        receipt = {"experiment_id": self.plan["experiment_id"], "host": host, "controls": controls}
        atomic_json(session / "receipt.json", receipt)
        atomic_json(self.root / "preflight.json", receipt)
        return receipt

    def prepared(self, task: dict) -> dict:
        receipt = json.loads((self.root / "prepared" / task["instance_id"] / "receipt.json").read_text())
        if receipt["row_sha256"] != task["row_sha256"]:
            raise ValueError("Prepared receipt differs from frozen task")
        if receipt.get("grading_mode", "build") != grading_mode(self.protocol):
            raise ValueError("Prepared receipt uses a different grading mode")
        if grading_mode(self.protocol) == "prebuilt":
            validate_controls(receipt, task, self.plan["experiment_id"])
        for image in receipt["images"]:
            actual = inspect_image(image["tag"])
            if actual is None or actual["id"] != image["id"]:
                raise ValueError(f"Prepared image changed/evicted: {image['tag']}")
        return receipt

    def ensure_prepared(self, task: dict, commands: Commands) -> dict:
        receipt = self.root / "prepared" / task["instance_id"] / "receipt.json"
        if not receipt.exists():
            receipt.parent.mkdir(parents=True, exist_ok=True)
            commands.run(["poetry", "run", "python", str(self.scripts / "prepare_batch_task.py"),
                          "--experiment", str(self.root), "--instance-id", task["instance_id"],
                          "--output", str(receipt)], self.checkout, self.env)
        return self.prepared(task)

    def collect_inference(self, task: dict, arm: str, directory: Path) -> Path | None:
        launch = directory / "launch.json"
        if not launch.exists():
            return None
        name = json.loads(launch.read_text())["experiment_name"]
        files = list((self.checkout / "evaluation/evaluation_outputs/outputs").glob(f"**/*{name}-run_1/output.jsonl"))
        if not files:
            return None
        if len(files) != 1:
            raise ValueError("Ambiguous inference outputs")
        try:
            rows = [json.loads(line) for line in files[0].read_text().splitlines() if line.strip()]
        except json.JSONDecodeError:
            return None
        if len(rows) != 1 or rows[0].get("instance_id") != task["instance_id"]:
            return None
        row = rows[0]
        expected_model = "openai/" + self.protocol["models"][arm]["served_name"]
        if row.get("metadata", {}).get("llm_config", {}).get("model") != expected_model:
            raise ValueError("Actual inference metadata has the wrong model")
        llm = row["metadata"]["llm_config"]
        for key in ("temperature", "top_p", "max_output_tokens"):
            if llm.get(key) != self.protocol["serving"][key]:
                raise ValueError(f"Actual inference metadata differs: {key}")
        patch = row.get("test_result", {}).get("git_patch")
        if not isinstance(patch, str):
            return None
        snapshot = directory / "raw"
        snapshot.mkdir(exist_ok=True)
        for name in ("output.jsonl", "metadata.json"):
            source = files[0].parent / name
            if source.is_file():
                shutil.copy2(source, snapshot / name)
        completions = files[0].parent / "llm_completions"
        if completions.exists():
            shutil.copytree(completions, snapshot / "llm_completions", dirs_exist_ok=True)
            for completion in completions.rglob("*.json"):
                actual_stop = json.loads(completion.read_text()).get("kwargs", {}).get("stop")
                if actual_stop != self.protocol["serving"]["stop"]:
                    raise ValueError("Actual completion stop sequences differ from the frozen protocol")
        result = directory / "result.json"
        atomic_json(result, {"instance_id": task["instance_id"], "arm": arm, "row": row,
                             "raw_output": str(snapshot / "output.jsonl"),
                             "patch_sha256": hashlib.sha256(patch.encode()).hexdigest()})
        return result

    def collect_grade(self, task: dict, directory: Path, state: dict | None = None) -> Path | None:
        launch = directory / "launch.json"
        if not launch.exists():
            return None
        settings = json.loads(launch.read_text())
        report = self.checkout / "logs/run_evaluation" / settings["run_id"] / settings["model_name"] / task["instance_id"] / "report.json"
        if not report.exists():
            return None
        detail = json.loads(report.read_text())[task["instance_id"]]
        status = "resolved" if detail.get("resolved") else "unresolved"
        if not detail.get("patch_successfully_applied") or not detail.get("tests_status"):
            status = "test-env-failed"
        elif detail["tests_status"].get("PASS_TO_PASS", {}).get("failure"):
            controls_path = self.root / "preflight.json"
            controls = json.loads(controls_path.read_text())["controls"] if controls_path.exists() else []
            matched_prebuilt = False
            if settings.get("grading_mode") == "prebuilt":
                receipt = json.loads((self.root / "prepared" / task["instance_id"] / "receipt.json").read_text())
                summary = validate_controls(receipt, task, self.plan["experiment_id"])
                matched_prebuilt = summary["image_id"] == settings["test_image_id"]
            if not matched_prebuilt and not any(item["instance_id"] == task["instance_id"] and item["image_id"] == settings["test_image_id"] for item in controls):
                status = "grading-review-required"
        # Preserve grading logs/tests separately before any cache eviction.
        shutil.copytree(report.parent, directory / "evidence", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("image_build_dir"))
        result = directory / "result.json"
        atomic_json(result, {"instance_id": task["instance_id"], "status": status,
                             "detail": detail, "run_id": settings["run_id"],
                             "patch_sha256": settings["patch_sha256"],
                             "test_image_id": settings["test_image_id"],
                             "agent_stop_reason": settings["agent_stop_reason"]})
        return result

    def recover(self, stage: str, task: dict, arm: str, directory: Path) -> Path | None:
        result = directory / "result.json"
        if result.exists():
            return result
        if stage == "infer":
            return self.collect_inference(task, arm, directory)
        if stage == "grade":
            return self.collect_grade(task, directory)
        receipt = self.root / "prepared" / task["instance_id"] / "receipt.json"
        if receipt.exists():
            shutil.copytree(receipt.parent, directory / "image-preparation", dirs_exist_ok=True)
            atomic_json(result, {"instance_id": task["instance_id"], "receipt": self.prepared(task)})
            return result
        return None

    def execute(self, stage: str, task: dict, arm: str, directory: Path, state: dict, timeout: float) -> Path:
        iid = task["instance_id"]
        commands = Commands(directory, timeout)
        if stage == "prepare":
            receipt = self.ensure_prepared(task, commands)
            shutil.copytree(self.root / "prepared" / iid, directory / "image-preparation", dirs_exist_ok=True)
            result = directory / "result.json"
            atomic_json(result, {"instance_id": iid, "receipt": receipt})
            return result
        receipt = self.prepared(task)
        self.check_controls()
        if stage == "infer":
            host = self.host_check(arm)
            self.check_controls()
            atomic_json(directory / "host.json", host)
            name = f"batch-{self.plan['experiment_id'][:12]}-{arm.lower()}-{iid}-{directory.name}"
            atomic_json(directory / "launch.json", {"experiment_name": name})
            selection = self.checkout / "evaluation/swe_bench/config.toml"
            original = selection.read_bytes() if selection.exists() else None
            # Persist restoration information before touching the upstream filter.
            atomic_json(self.root / "selection-backup.json", {
                "path": str(selection), "content": original.decode() if original is not None else None})
            try:
                selection.write_text("selected_ids = " + json.dumps([iid]) + "\n")
                note = f"v{self.protocol['scaffold']['agent_version']}-no-hint-{name}-run_1"
                commands.run(self.command("evaluation/swe_bench/run_infer.py", [
                    "--agent-cls", "CodeActAgent", "--llm-config", self.protocol["models"][arm]["llm_config"],
                    "--max-iterations", str(self.protocol["max_turns"]), "--eval-num-workers", "1",
                    "--eval-note", note, "--dataset", self.plan["dataset"]["name"],
                    "--split", "test", "--eval-n-limit", "1",
                ]), self.checkout, self.env)
            finally:
                self.restore_selection()
            result = self.collect_inference(task, arm, directory)
            if result is None:
                raise RuntimeError("Inference ended without one complete output row")
            return result
        inference = json.loads(Path(state["stages"]["infer"]["artifact"]).read_text())
        row = inference["row"]
        patch = row["test_result"]["git_patch"]
        if not patch.strip():
            from src.evaluation.cost_report import outcome
            result = directory / "result.json"
            atomic_json(result, {"instance_id": iid, "status": outcome(iid, row, None),
                                 "agent_stop_reason": row.get("error"), "patch_sha256": inference["patch_sha256"]})
            return result
        raw = directory / "output.jsonl"
        raw.write_text(json.dumps(row) + "\n")
        converter = "evaluation/swe_bench/scripts/eval/convert_oh_output_to_swe_json.py"
        commands.run(self.command(converter, [str(raw)]), self.checkout, self.env)
        predictions = raw.with_name("output.swebench.jsonl")
        converted = json.loads(predictions.read_text())
        model_name = f"batch-{self.plan['experiment_id'][:12]}-{arm}-{iid}"
        converted["model_name_or_path"] = model_name
        predictions.write_text(json.dumps(converted) + "\n")
        settings = {"run_id": "batch-" + uuid.uuid4().hex, "model_name": model_name,
                    "grading_mode": grading_mode(self.protocol),
                    "patch_sha256": inference["patch_sha256"], "agent_stop_reason": row.get("error"),
                    "test_image_id": next(image["id"] for image in receipt["images"] if image["tag"] == receipt["test_image"])}
        atomic_json(directory / "launch.json", settings)
        if grading_mode(self.protocol) == "prebuilt":
            command = self.command(str(self.scripts / "prebuilt_harness.py"), [
                "grade", "--experiment", str(self.root), "--instance-id", iid,
                "--receipt", str(self.root / "prepared" / iid / "receipt.json"),
                "--predictions-path", str(predictions), "--run-id", settings["run_id"],
                "--timeout", str(self.protocol["timeouts"]["test"]),
            ])
        else:
            command = self.command("module:swebench.harness.run_evaluation", [
                "--dataset_name", self.plan["dataset"]["name"], "--split", "test",
                "--predictions_path", str(predictions), "--instance_ids", iid,
                "--max_workers", "1", "--timeout", str(self.protocol["timeouts"]["test"]),
                "--cache_level", "instance", "--run_id", settings["run_id"],
            ])
        commands.run(command, self.checkout, self.env)
        result = self.collect_grade(task, directory)
        if result is None:
            raise RuntimeError("Harness produced no per-issue grading report; not a model failure")
        return result

    def restore_selection(self):
        path = self.root / "selection-backup.json"
        if path.exists():
            saved = json.loads(path.read_text())
            target = Path(saved["path"])
            expected = self.checkout / "evaluation/swe_bench/config.toml"
            if target != expected:
                raise ValueError("Selection backup belongs to another checkout")
            if saved["content"] is None:
                target.unlink(missing_ok=True)
            else:
                target.write_text(saved["content"])
            path.unlink()
