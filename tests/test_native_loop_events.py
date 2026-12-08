import sys
from types import SimpleNamespace

import pytest

from scripts.audit_r3_loops import ROOT, load_detector
from src.agents.openhands_runtime import OpenHandsExecutor


@pytest.fixture
def native_api(monkeypatch):
    api, _ = load_detector(ROOT / "replication/OpenHands")
    monkeypatch.setitem(sys.modules, "openhands.events.action", SimpleNamespace(
        CmdRunAction=api.CmdRunAction, IPythonRunCellAction=api.IPythonRunCellAction))
    monkeypatch.setitem(sys.modules, "openhands.events.serialization.event", SimpleNamespace(
        truncate_content=lambda text, limit: text[:limit]))
    return api


def test_shell_saves_native_events_and_private_commands_do_not_replace_them(native_api):
    executor = OpenHandsExecutor.__new__(OpenHandsExecutor)
    obs = native_api.CmdOutputObservation(content="output", command="pwd", command_id=42)
    executor.runtime = SimpleNamespace(run_action=lambda action: obs)
    text = executor._bash("pwd")
    action, saved_obs = executor.last_native_event_pair
    assert action.command == "pwd" and action.blocking and action.timeout == 300
    assert saved_obs is obs and "exit code 0" in text
    executor._bash("private fingerprint command", checked=True)
    assert executor.last_native_event_pair == (action, saved_obs)


def test_editor_keeps_untruncated_native_observation(native_api):
    executor = OpenHandsExecutor.__new__(OpenHandsExecutor)
    obs = native_api.IPythonRunCellObservation(content="x" * 40000, code="runtime code")
    executor.runtime = SimpleNamespace(run_action=lambda action: obs)
    text = executor.execute(SimpleNamespace(fn="str_replace_editor", params={
        "command": "view", "path": "/repo/file.py", "view_range": "[1, 20]"}))
    action, saved_obs = executor.last_native_event_pair
    assert saved_obs is obs and len(text) == 30000 and len(saved_obs.content) == 40000
    assert "'view_range': [1, 20]" in action.code and action.include_extra is False
