from types import SimpleNamespace

import pytest

from scripts.audit_r3_loops import ROOT, load_detector, replay


@pytest.fixture
def api():
    return load_detector(ROOT / "replication/OpenHands")[0]


def detector(api):
    state = SimpleNamespace(history=[], almost_stuck=0)
    return state, api.StuckDetector(state)


def test_shell_ignores_output_and_pid_but_checks_exit_code(api):
    state, check = detector(api)
    for i in range(4):
        state.history.extend([api.CmdRunAction(command="pwd"),
                              api.CmdOutputObservation(content=str(i), command="pwd", command_id=i)])
        assert bool(check.is_stuck()) == (i == 3)
    state.history[-1].exit_code = 1
    assert not check.is_stuck()


def test_alternating_pattern_and_editor_equality(api):
    state, check = detector(api)
    for i in range(6):
        code = str(i % 2)
        state.history.extend([api.IPythonRunCellAction(code=code),
                              api.IPythonRunCellObservation(content=code, code=code)])
        assert bool(check.is_stuck()) == (i == 5)
    assert api.IPythonRunCellAction(code="x") != api.IPythonRunCellAction(code="x", thought="new thought")
    assert api.IPythonRunCellObservation(content="a", code="x") != api.IPythonRunCellObservation(content="b", code="x")


def test_upstream_three_errors_require_four_actions(api):
    state, check = detector(api)
    for i in range(4):
        state.history.extend([api.CmdRunAction(command="bad"), api.ErrorObservation(content=str(i))])
        assert bool(check.is_stuck()) == (i == 3)


def trace(errors=False):
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "task"}]
    events = []
    for turn in range(1, 6):
        messages.extend([
            {"role": "assistant", "content": "<function=execute_bash><parameter=command>pwd</parameter></function>"},
            {"role": "user", "content": "Tool error: denied" if errors else "EXECUTION RESULT of [execute_bash]:\n/repo\n[Command finished with exit code 0]"}])
        events.append({"turn": turn, "phase": "navigator", "usage": {"prompt_tokens": 10},
                       **({"error": "denied"} if errors else {})})
    return {"messages": messages, "events": events, "turns": 5}


def test_replay_alignment_timing_and_tail(api):
    result = replay(api, trace())
    assert result["first_flag"]["after_turn"] == 4
    assert result["first_flag"]["next_turn_exists"]
    assert result["recorded_turns_after_flag"] == 1
    assert result["recorded_prompt_tokens_after_flag"] == 10
    bad = trace()
    bad["events"].pop()
    with pytest.raises(ValueError, match="alignment"):
        replay(api, bad)


def test_custom_errors_are_separate_sensitivity_analysis(api):
    assert replay(api, trace(errors=True))["first_flag"] is None
    result = replay(api, trace(errors=True), map_errors=True)
    assert result["first_flag"]["after_turn"] == 4
    assert result["first_flag"]["last_event_kind"] == "mapped-controller-error"
