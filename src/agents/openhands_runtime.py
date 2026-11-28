"""Adapter for the pinned OpenHands Docker runtime, reused across both phases."""

import json
import base64
from pathlib import Path
import re
import shlex
import subprocess

from src.data.role_split import SCRATCH_NAME_RE

PINNED_OPENHANDS = "e644a2ca45c3623b27a7e6c169e3d479f0a87fbc"
PUBLIC_FIELDS = {"instance_id", "repo", "version", "base_commit", "problem_statement"}


def validate_public_task(task):
    if set(task) != PUBLIC_FIELDS or any(not isinstance(v, str) or not v for v in task.values()):
        raise ValueError("Task JSON must contain only instance_id, repo, version, base_commit, problem_statement; no gold fields")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", task["repo"]) or not re.fullmatch(r"[A-Za-z0-9_.-]+", task["version"]):
        raise ValueError("Invalid repository/version")
    if not re.fullmatch(r"[0-9a-f]{40}", task["base_commit"]):
        raise ValueError("Task requires an immutable base commit")


class OpenHandsExecutor:
    def __init__(self, checkout, runtime_image, task):
        import sys
        validate_public_task(task)
        checkout = Path(checkout).resolve()
        commit = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
        if commit != PINNED_OPENHANDS:
            raise ValueError("OpenHands revision differs from the audited adapter")
        # Refuse implicit runtime builds or downloads while the model is serving.
        subprocess.run(["docker", "image", "inspect", runtime_image], check=True, stdout=subprocess.DEVNULL)
        sys.path.insert(0, str(checkout))
        from openhands.core.config import AppConfig, SandboxConfig, AgentConfig
        from openhands.core.main import create_runtime
        from openhands.utils.async_utils import call_async_from_sync

        self.last_native_event_pair = None
        self.repo_root = "/workspace/" + task["repo"].replace("/", "__") + "__" + task["version"]
        config = AppConfig(default_agent="CodeActAgent", runtime="eventstream", run_as_openhands=False,
            workspace_base=None, workspace_mount_path=None,
            sandbox=SandboxConfig(runtime_container_image=runtime_image, timeout=300,
                                  use_host_network=False, keep_runtime_alive=False, platform="linux/amd64"))
        config.set_agent_config(AgentConfig(codeact_enable_jupyter=False, codeact_enable_browsing=False, codeact_enable_llm_editor=False))
        self.runtime = create_runtime(config)
        try:
            call_async_from_sync(self.runtime.connect)
            setup = ("source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed && "
                     "mkdir -p /workspace && "
                     f"(test -e {shlex.quote(self.repo_root)} || ln -s /testbed {shlex.quote(self.repo_root)}) && "
                     f"cd {shlex.quote(self.repo_root)} && test \"$(git rev-parse HEAD)\" = {shlex.quote(task['base_commit'])}")
            self._bash(setup, checked=True)
        except Exception:
            self.runtime.close()
            raise

    def _bash(self, command, checked=False):
        from openhands.events.action import CmdRunAction
        action = CmdRunAction(command=command)
        action.timeout = 300
        obs = self.runtime.run_action(action)
        if checked and getattr(obs, "exit_code", None) != 0:
            raise RuntimeError("Sandbox setup/inspection failed: " + obs.content[:1000])
        if not checked:
            self.last_native_event_pair = (action, obs)
            from openhands.events.serialization.event import truncate_content
            return truncate_content(obs.content + getattr(obs, "interpreter_details", ""), 30000) + f"\n[Command finished with exit code {getattr(obs, 'exit_code', 'unknown')}]"
        return obs.content

    def execute(self, action):
        self.last_native_event_pair = None
        if action.fn == "execute_bash":
            if set(action.params) != {"command"}:
                raise ValueError("execute_bash accepts command only")
            return self._bash(action.params["command"])
        from openhands.events.action import IPythonRunCellAction
        params = dict(action.params)
        for field in ("view_range", "insert_line"):
            if field in params:
                params[field] = json.loads(params[field])
        native = IPythonRunCellAction(code=f"print(file_editor(**{params!r}))", include_extra=False)
        obs = self.runtime.run_action(native)
        self.last_native_event_pair = (native, obs)
        from openhands.events.serialization.event import truncate_content
        return truncate_content(obs.content, 30000)

    def source_fingerprint(self):
        code = """import hashlib, subprocess, pathlib, re
h = hashlib.sha256(subprocess.check_output(['git','rev-parse','HEAD']) + subprocess.check_output(['git','diff','--binary','HEAD']))
for raw in subprocess.check_output(['git','ls-files','--others','--exclude-standard','-z']).split(b'\\0'):
 if not raw: continue
 rel=raw.decode(); p=pathlib.Path(rel); name=p.name
 scratch=(any(part in ('tests','test','__pycache__') for part in p.parts) or re.match(r'(?:reproduce|debug_|scratch|test_issue|check_|tmp_|temp_)',name,re.I) or ('/' not in rel and (re.search(PATTERN,name,re.I) or p.suffix not in ('.toml','.cfg','.ini','.yaml','.yml'))))
 if not scratch and p.is_file(): h.update(raw); h.update(p.read_bytes())
print('ROLE_SOURCE_SHA:'+h.hexdigest())
""".replace("PATTERN", repr(SCRATCH_NAME_RE.pattern))
        # Inspection must not reset the agent's persistent shell working directory.
        output = self._bash(f"(cd {shlex.quote(self.repo_root)} && python -c {shlex.quote(code)})", checked=True)
        hashes = re.findall(r"ROLE_SOURCE_SHA:([0-9a-f]{64})", output)
        if not hashes:
            raise RuntimeError("No sandbox source fingerprint returned")
        return hashes[-1]

    def collect_patch(self):
        # Includes newly created files. This changes only the ephemeral index.
        self._bash(f"cd {shlex.quote(self.repo_root)} && git add -N -- .", checked=True)
        code = "import base64,subprocess; print('ROLE_PATCH_BASE64:'+base64.b64encode(subprocess.check_output(['git','diff','--no-ext-diff','--binary','HEAD'])).decode())"
        output = self._bash("python -c " + shlex.quote(code), checked=True)
        values = re.findall(r"^ROLE_PATCH_BASE64:([A-Za-z0-9+/=]*)\r?$", output, re.M)
        if not values:
            raise RuntimeError("Sandbox patch marker missing")
        return base64.b64decode(values[-1], validate=True).decode()

    def close(self):
        self.runtime.close()
