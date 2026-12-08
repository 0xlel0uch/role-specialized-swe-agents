"""Scripted CPU validation of the controller/tools, not an R3 model evaluation."""
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from src.agents.two_phase import RunSpec, run_episode
from src.data.role_split import DEFAULT_PROTOCOL, load_protocol


def call(fn, **params):
    return f"<function={fn}>\n" + "".join(f"<parameter={k}>{v}</parameter>\n" for k, v in params.items()) + "</function>"


class ScriptedClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def check_models(self, spec):
        return {"data": [{"id": name} for name in {spec.navigator_model, spec.coder_model}], "synthetic": True}

    def complete(self, model, messages, spec):
        self.requests.append((model, json.loads(json.dumps(messages))))
        return next(self.responses), {"synthetic": True}


class FixtureExecutor:
    event_api = None

    def __init__(self, directory, *, event_api=None):
        self.event_api = event_api or type(self).event_api
        self.last_native_event_pair = None
        self.repo_root = str(directory)
        self.file = Path(directory) / "calc.py"
        self.original = "def add(a, b):\n    return a - b\n"
        self.file.write_text(self.original)
        self.test_calls = 0

    def source_fingerprint(self):
        return hashlib.sha256(self.file.read_bytes()).hexdigest()

    def validate(self):
        return subprocess.run([sys.executable, "-B", "-c", "from calc import add; assert add(1, 2) == 3"],
            cwd=self.repo_root, capture_output=True, text=True).returncode == 0

    def execute(self, action):
        observation = self._execute(action)
        if self.event_api is None:
            raise RuntimeError("Scripted loop validation requires pinned event classes")
        api = self.event_api
        if action.fn == "execute_bash":
            native = api.CmdRunAction(command=action.params["command"])
            native.timeout = 300
            obs = api.CmdOutputObservation(content=observation, command_id=0,
                command=native.command, exit_code=0 if observation == "PASS" else 1)
        else:
            params = dict(action.params)
            for field in ("view_range", "insert_line"):
                if field in params:
                    params[field] = json.loads(params[field])
            native = api.IPythonRunCellAction(code=f"print(file_editor(**{params!r}))", include_extra=False)
            obs = api.IPythonRunCellObservation(content=observation, code=native.code)
        self.last_native_event_pair = (native, obs)
        return observation

    def _execute(self, action):
        if action.fn == "str_replace_editor":
            assert action.params["path"] == str(self.file)
            if action.params["command"] == "view":
                return "\n".join(f"{i}\t{line}" for i, line in enumerate(self.file.read_text().splitlines(), 1))
            assert action.params["command"] == "str_replace"
            text = self.file.read_text()
            assert text.count(action.params["old_str"]) == 1
            self.file.write_text(text.replace(action.params["old_str"], action.params["new_str"]))
            return "Edited calc.py"
        assert action.fn == "execute_bash" and action.params["command"] == "run_fixture_tests"
        self.test_calls += 1
        return "PASS" if self.validate() else "FAIL"

    def collect_patch(self):
        diff = "".join(difflib.unified_diff(self.original.splitlines(True), self.file.read_text().splitlines(True), fromfile="a/calc.py", tofile="b/calc.py"))
        return "diff --git a/calc.py b/calc.py\n" + diff if diff else ""


def validate_r3():
    from src.training.train import WhitespaceTokenizer
    from src.agents.loop_detection import LoopDetector
    # Use unchanged pinned event classes/detector source without importing the
    # model/runtime dependencies. This remains a scripted CPU-only validation.
    from scripts.audit_r3_loops import load_detector
    api, _ = load_detector(Path(__file__).resolve().parents[2] / "replication/OpenHands")
    with tempfile.TemporaryDirectory(prefix="role-r3-smoke-") as temp:
        executor = FixtureExecutor(Path(temp), event_api=api)
        before = executor.validate()
        payload = json.dumps({"files": [{"path": "calc.py", "functions": [{"name": "add", "line": 1}], "line_ranges": [[1, 2]]}]})
        client = ScriptedClient([
            call("str_replace_editor", command="view", path=str(executor.file)),
            call("handoff_to_coder", handoff=payload),
            call("str_replace_editor", command="str_replace", path=str(executor.file), old_str="return a - b", new_str="return a + b"),
            call("execute_bash", command="run_fixture_tests"), call("finish")])
        spec = RunSpec("R3", "base", "base", "base")
        result = run_episode(spec, load_protocol(DEFAULT_PROTOCOL), "You are a tool-using coding agent.",
                             "Fix add(1, 2), which currently returns the wrong answer.", executor, client, WhitespaceTokenizer(),
                             loop_detector=LoopDetector(api=api))
        assert not before and executor.validate()
        assert result["status"] == "agent-finished" and result["handoffs"] == 1 and result["turns"] == 5
        assert [e["phase"] for e in result["events"]] == ["navigator", "navigator", "coder", "coder", "coder"]
        assert all(model == "base" for model, _ in client.requests)
        assert executor.test_calls == 1 and "return a + b" in result["git_patch"]
        return {"validation_kind": "scripted-controller-and-real-fixture-tools", "real_model_evaluated": False,
                "test_failed_before_patch": not before, "test_passed_after_patch": True, "result": result}
