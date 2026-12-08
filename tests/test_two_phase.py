from dataclasses import replace
import json
from pathlib import Path

import pytest

from src.agents.smoke import ScriptedClient, FixtureExecutor, call, validate_r3
from src.agents.two_phase import OpenAIClient, RunSpec, compact_messages, run_episode, validate_handoff
from src.data.role_split import DEFAULT_PROTOCOL, load_protocol
from src.training.train import WhitespaceTokenizer
from scripts.audit_r3_loops import ROOT, load_detector
from src.agents.loop_detection import LoopDetector, LOOP_POLICY


@pytest.fixture(autouse=True)
def native_loop_backend(monkeypatch):
    # Execute the pinned event classes/detector without GPU/runtime dependencies.
    api, _ = load_detector(ROOT / "replication/OpenHands")
    monkeypatch.setattr("src.agents.two_phase.LoopDetector", lambda: LoopDetector(api=api))
    monkeypatch.setattr(FixtureExecutor, "event_api", api)
    return api


def spec(run="R3"):
    return RunSpec(run, "base", *{"R3": ("base", "base"), "R4": ("shared", "shared"), "R5": ("nav", "coder")}[run])


def execute(tmp_path, responses, run="R3", turns=30, executor=None):
    executor = executor or FixtureExecutor(tmp_path)
    client = ScriptedClient(responses)
    result = run_episode(replace(spec(run), max_turns=turns), load_protocol(DEFAULT_PROTOCOL), "system", "task",
                         executor, client, WhitespaceTokenizer())
    return result, client, executor


def test_r3_scripted_end_to_end():
    result = validate_r3()
    assert result["real_model_evaluated"] is False
    assert result["test_failed_before_patch"] and result["test_passed_after_patch"]


@pytest.mark.parametrize("run,names", [("R3", ["base", "base"]), ("R4", ["shared", "shared"]), ("R5", ["nav", "coder"])])
def test_models_switch_once_and_conversation_is_preserved(tmp_path, run, names):
    result, client, _ = execute(tmp_path, [call("handoff_to_coder", handoff='{"files":[]}'), call("finish")], run)
    assert result["status"] == "agent-finished"
    assert [r[0] for r in client.requests] == names
    assert client.requests[1][1][:2] == client.requests[0][1]
    assert "Handoff accepted" in client.requests[1][1][-1]["content"]
    assert result["protocol_sha256"]


def test_invalid_handoff_never_switches_and_every_attempt_consumes_budget(tmp_path):
    invalid = call("handoff_to_coder", handoff='{"files":[{"path":"unseen.py","functions":[],"line_ranges":[]}]}')
    result, client, _ = execute(tmp_path, [invalid] * 3, turns=3)
    assert result["status"] == "turn-limit" and result["handoffs"] == 0
    assert result["turns"] == 3 and all(e["phase"] == "navigator" for e in result["events"])


def test_second_handoff_is_rejected_without_resetting_phase(tmp_path):
    handoff = call("handoff_to_coder", handoff='{"files":[]}')
    result, _, _ = execute(tmp_path, [handoff, handoff, call("finish")], run="R5")
    assert result["status"] == "agent-finished" and result["handoffs"] == 1
    assert "Exactly one handoff" in result["events"][1]["error"]


def test_navigator_finish_is_not_a_successful_coder_episode(tmp_path):
    result, _, _ = execute(tmp_path, [call("finish")])
    assert result["status"] == "navigator-finished-without-handoff"


def test_source_edits_blocked_before_handoff(tmp_path):
    path = str(tmp_path / "calc.py")
    result, _, executor = execute(tmp_path, [call("str_replace_editor", command="str_replace", path=path, old_str="return a - b", new_str="return a + b")], turns=1)
    assert "must hand off" in result["events"][0]["error"]
    assert executor.file.read_text() == executor.original


def test_hidden_shell_source_change_stops_episode_and_preserves_patch(tmp_path, native_loop_backend):
    executor = FixtureExecutor(tmp_path)
    def mutate(action):
        executor.file.write_text("def add(a,b): return a+b\n")
        executor.last_native_event_pair = (
            native_loop_backend.CmdRunAction(command=action.params["command"]),
            native_loop_backend.CmdOutputObservation(content="done", command=action.params["command"], command_id=0))
        return "done"
    executor.execute = mutate
    result, _, _ = execute(tmp_path, [call("execute_bash", command="python reproduce.py")], executor=executor)
    assert result["status"] == "navigation-source-edit-violation"
    assert result["git_patch"]


def test_timeout_preserves_failure_and_does_not_mark_unresolved(tmp_path):
    executor = FixtureExecutor(tmp_path)
    client = ScriptedClient([])
    def fail(*args):
        raise TimeoutError("fixture timeout")
    client.complete = fail
    result = run_episode(spec(), load_protocol(DEFAULT_PROTOCOL), "system", "task", executor, client, WhitespaceTokenizer())
    assert result["status"] == "infrastructure-failed" and result["turns"] == 1
    assert "TimeoutError" in result["error"]


def test_compaction_pins_issue_handoff_and_latest_interaction():
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "issue"},
                {"role": "user", "content": "old " * 1000}, {"role": "assistant", "content": "handoff"},
                {"role": "user", "content": "accepted"}, {"role": "assistant", "content": "latest action"},
                {"role": "user", "content": "latest result"}]
    kept, omitted = compact_messages(messages, WhitespaceTokenizer(), 100, handoff_index=3)
    assert kept == messages[:2] + messages[3:] and omitted == [2]
    with pytest.raises(ValueError, match="exceeds"):
        compact_messages(messages, WhitespaceTokenizer(), 1, handoff_index=3)


def test_handoff_cannot_invent_lines_or_function_names():
    payload = {"files": [{"path": "a.py", "functions": [{"name": "fake", "line": 1}], "line_ranges": [[1, 2]]}]}
    with pytest.raises(ValueError):
        validate_handoff(json.dumps(payload), {"a.py": {1: "def real():"}})


def test_run_adapter_assignments_are_validated():
    with pytest.raises(ValueError):
        RunSpec("R3", "base", "adapter", "adapter")
    with pytest.raises(ValueError):
        RunSpec("R4", "base", "nav", "coder")
    with pytest.raises(ValueError):
        RunSpec("R5", "base", "shared", "shared")


@pytest.mark.parametrize("run", ["R3", "R4", "R5"])
def test_native_shell_loop_stops_before_fifth_call(tmp_path, native_loop_backend, run):
    api = native_loop_backend
    executor = FixtureExecutor(tmp_path)
    def repeated(action):
        executor.last_native_event_pair = (
            api.CmdRunAction(command=action.params["command"]),
            api.CmdOutputObservation(content="different text is ignored", command="pwd", command_id=7))
        return "output"
    executor.execute = repeated
    result, client, _ = execute(tmp_path, [call("execute_bash", command="pwd")] * 10,
                                run=run, executor=executor)
    assert result["status"] == "stuck-in-loop"
    assert len(client.requests) == result["turns"] == 4
    assert result["loop_detection"] == {"policy": LOOP_POLICY, "detected": True,
                                         "after_turn": 4, "phase": "navigator"}
    assert result["events"][-1]["loop_detected"]
    assert result["error"] is None


@pytest.mark.parametrize("run", ["R3", "R4", "R5"])
def test_rejected_source_edit_loop_stops_without_editing(tmp_path, run):
    executor = FixtureExecutor(tmp_path)
    edit = call("str_replace_editor", command="str_replace", path=str(executor.file),
                old_str="return a - b", new_str="return a + b")
    result, client, _ = execute(tmp_path, [edit] * 10, run=run, executor=executor)
    assert result["status"] == "stuck-in-loop" and len(client.requests) == 4
    assert executor.file.read_text() == executor.original


@pytest.mark.parametrize("run", ["R3", "R4", "R5"])
def test_handoff_resets_detection_and_coder_loop_preserves_patch(tmp_path, native_loop_backend, run):
    api = native_loop_backend
    executor = FixtureExecutor(tmp_path)
    def repeated(action):
        executor.last_native_event_pair = (
            api.IPythonRunCellAction(code="view"),
            api.IPythonRunCellObservation(content="same", code="view"))
        return "same"
    executor.execute = repeated
    # A recorded patch must still be collected on a loop stop.
    executor.collect_patch = lambda: "preserved patch"
    view = call("str_replace_editor", command="view", path=str(executor.file))
    handoff = call("handoff_to_coder", handoff='{"files":[]}')
    result, client, _ = execute(tmp_path, [view] * 3 + [handoff] + [view] * 5,
                                run=run, executor=executor)
    assert result["turns"] == len(client.requests) == 8
    assert result["status"] == "stuck-in-loop" and result["handoffs"] == 1
    assert result["loop_detection"]["phase"] == "coder"
    assert result["git_patch"] == "preserved patch"


@pytest.mark.parametrize("run", ["R3", "R4", "R5"])
def test_malformed_response_loop_is_detected(tmp_path, run):
    result, client, _ = execute(tmp_path, ["not a function"] * 10, run=run)
    assert result["status"] == "stuck-in-loop" and len(client.requests) == 4


def test_r3_records_shared_live_stopping_policy(tmp_path):
    result, client, _ = execute(tmp_path, ["not a function"] * 6, turns=6)
    assert result["status"] == "stuck-in-loop" and len(client.requests) == 4
    assert result["loop_detection"]["policy"] == LOOP_POLICY


@pytest.mark.parametrize("run", ["R3", "R4", "R5"])
def test_nonrepeating_failures_still_reach_shared_turn_limit(tmp_path, run):
    result, client, _ = execute(tmp_path, [f"malformed response {i}" for i in range(6)], run=run, turns=6)
    assert result["status"] == "turn-limit" and len(client.requests) == 6
    assert result["loop_detection"] == {"policy": LOOP_POLICY, "detected": False}


def test_http_stop_suffix_is_restored_and_sampling_is_fixed():
    client = OpenAIClient("http://unused/v1")
    seen = []
    def request(suffix, payload):
        seen.append(payload)
        return {"choices": [{"finish_reason": "stop", "message": {"content": "<function=finish>\n"}}], "usage": {"completion_tokens": 4}}
    client.request = request
    content, usage = client.complete("base", [], spec())
    assert content.endswith("</function>") and usage["completion_tokens"] == 4
    assert seen[0]["stop"] == ["</function"] and seen[0]["temperature"] == 0


def test_public_task_rejects_gold_data():
    from src.agents.openhands_runtime import validate_public_task
    task = dict(instance_id="org__repo-1", repo="org/repo", version="1", base_commit="a"*40, problem_statement="issue")
    validate_public_task(task)
    with pytest.raises(ValueError, match="no gold"):
        validate_public_task({**task, "patch": "secret"})


def test_malformed_parameters_get_actionable_feedback_without_execution(tmp_path):
    malformed = '<function=execute_bash>\n<parameter>command</parameter>pwd</function>'
    result, client, _ = execute(tmp_path, [malformed, call('handoff_to_coder', handoff='{"files":[]}'), call('finish')])
    assert result['status'] == 'agent-finished' and result['turns'] == 3
    assert result['events'][0]['error'].startswith('Unexpected tool body')
    correction = client.requests[1][1][-1]['content']
    assert '<parameter=command>value</parameter>' in correction
    assert 'Supply every required parameter' in correction
    assert 'tool' not in result['events'][0]  # malformed requests never reach the runtime


def test_worked_example_obeys_the_same_tool_and_handoff_contract():
    import re
    from src.agents.two_phase import parse_one
    protocol = load_protocol(DEFAULT_PROTOCOL)
    assert protocol['version'] == 'role_protocol_v2'
    text = protocol['system_role_note'].split('Below is a formatting example',1)[1]
    actions = [parse_one(m.group()) for m in re.finditer(r'<function=[\w-]+>.*?</function>',text,re.S)]
    assert [a.fn for a in actions] == ['str_replace_editor','handoff_to_coder','str_replace_editor','execute_bash','finish']
    assert actions[0].params['command'] == 'view'
    validate_handoff(actions[1].params['handoff'],{'calc.py':{1:'def add(a, b):',2:'    return a - b'}})
    assert actions[2].params['command'] == 'str_replace'
    assert 'actual user task, starting in NAVIGATOR' in text


@pytest.mark.parametrize('opening',['<parameter>command>','<parameter>command</parameter>'])
def test_unambiguous_parameter_repairs_preserve_values(opening):
    from src.agents.two_phase import parse_with_repairs
    value='printf "a > b"\n'
    raw=f'<function=execute_bash>\n{opening}{value}</parameter>\n</function>'
    action,canonical,repairs=parse_with_repairs(raw)
    assert action.params=={'command':value.strip('\n')}
    assert '<parameter=command>'+value+'</parameter>' in canonical
    assert repairs[0]['original_opening']==opening


def test_file_text_repair_never_strips_fences_or_changes_code():
    from src.agents.two_phase import parse_with_repairs
    code='\n```python\nprint("hello")\n```\n'
    raw=('<function=str_replace_editor><parameter=command>create</parameter>'
         '<parameter=path>/workspace/example/reproduce.py</parameter>'
         '<parameter>file_text</parameter>'+code+'</parameter></function>')
    action,canonical,repairs=parse_with_repairs(raw)
    assert action.params['file_text']==code.strip('\n')
    assert '<parameter=file_text>'+code+'</parameter>' in canonical
    assert len(repairs)==1


@pytest.mark.parametrize('raw',[
    '<function=execute_bash><parameter>command</parameter>pwd</function>',
    '<function=execute_bash><parameter>other>pwd</parameter></function>',
    '<function=execute_bash><parameter>command>pwd<parameter=path>x</parameter></function>',
    '<function=execute_bash><parameter>command>pwd</parameter><parameter=command>ls</parameter></function>',
    '<function=execute_bash><parameter>command>pwd</parameter></function><function=finish></function>',
])
def test_parameter_repairs_reject_missing_closures_unknown_names_and_ambiguity(raw):
    from src.agents.two_phase import parse_with_repairs
    with pytest.raises(ValueError):
        parse_with_repairs(raw)


def test_repaired_actions_keep_raw_evidence_and_canonical_history(tmp_path):
    raw='<function=handoff_to_coder><parameter>handoff>{"files":[]}</parameter></function>'
    result,client,_=execute(tmp_path,[raw,call('finish')])
    assert result['handoffs']==1 and result['status']=='agent-finished'
    event=result['events'][0]
    assert event['raw_content']==raw and len(event['parameter_tag_repairs'])==1
    assert '<parameter=handoff>' in client.requests[1][1][-2]['content']
    assert result['parameter_repair_policy']=='xml-parameter-tags-v1'


def test_real_runtime_control_sequence_uses_only_observed_handoff_and_harmless_edit():
    import importlib.util
    from src.agents.two_phase import parse_one
    module_spec=importlib.util.spec_from_file_location('validate_role_runtime',Path('scripts/validate_role_runtime.py'))
    module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
    client=module.RuntimeControlClient('/workspace/django__django__4.2')
    spec_=spec()
    first=parse_one(client.complete('base',[],spec_)[0])
    assert first.params['command']=='view'
    handoff=parse_one(client.complete('base',[{'content':'1\tVERSION = (4, 2)\n2\t# Existing source'}],spec_)[0])
    validate_handoff(handoff.params['handoff'],{'django/__init__.py':{1:'VERSION = (4, 2)',2:'# Existing source'}})
    edit=parse_one(client.complete('base',[],spec_)[0])
    assert edit.params['command']=='insert' and edit.params['insert_line']=='2'
    assert edit.params['new_str'].strip().startswith('#')
    assert parse_one(client.complete('base',[],spec_)[0]).fn=='execute_bash'
    assert parse_one(client.complete('base',[],spec_)[0]).fn=='finish'
