import base64
import json

import pytest

from src.agents.artifacts import validate_adapters
from src.agents.openhands_runtime import OpenHandsExecutor
from src.agents.two_phase import RunSpec


def test_adapter_artifacts_must_be_trained_and_protocol_matched(tmp_path):
    config={'base_repository':'Qwen/base','base_revision':'abc','protocol_sha256':'protocol',
            'adapter_artifacts':{'shared':str(tmp_path)}}
    spec=RunSpec('R4','base','shared','shared')
    (tmp_path/'adapter_config.json').write_text(json.dumps({'peft_type':'LORA'}))
    (tmp_path/'adapter_model.safetensors').write_bytes(b'fixture weights, not a real model')
    provenance={'trained':True,'model_id':'Qwen/base','model_revision':'abc','role_protocol_sha256':'protocol',
                'roles':[],'trajectory_source_sha256':'dataset'}
    path=tmp_path/'provenance.json';path.write_text(json.dumps(provenance))
    result=validate_adapters(spec,config)
    assert result['shared']['weights_sha256']
    path.write_text(json.dumps({**provenance,'trained':False}))
    with pytest.raises(ValueError,match='dry run'):
        validate_adapters(spec,config)
    path.write_text(json.dumps({**provenance,'role_protocol_sha256':'other'}))
    with pytest.raises(ValueError,match='different handoff'):
        validate_adapters(spec,config)


def test_patch_transport_removes_terminal_echo_and_prompt():
    executor=object.__new__(OpenHandsExecutor)
    executor.repo_root='/workspace/x'
    patch='diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-old\n+new\n'
    calls=[]
    def bash(command,checked=False):
        calls.append(command)
        return 'terminal echo\nROLE_PATCH_BASE64:'+base64.b64encode(patch.encode()).decode()+'\r\nroot@container # '
    executor._bash=bash
    assert executor.collect_patch()==patch
    assert 'git add -N' in calls[0]


def test_missing_patch_marker_is_a_failure_not_an_empty_patch():
    executor=object.__new__(OpenHandsExecutor);executor.repo_root='/workspace/x'
    executor._bash=lambda *args,**kwargs: 'command failed without patch'
    with pytest.raises(RuntimeError,match='marker'):
        executor.collect_patch()


def test_source_inspection_preserves_agent_shell_directory():
    executor = object.__new__(OpenHandsExecutor)
    executor.repo_root = '/workspace/x'
    calls = []
    def bash(command, checked=False):
        calls.append(command)
        assert checked
        return 'ROLE_SOURCE_SHA:' + 'a' * 64
    executor._bash = bash
    assert executor.source_fingerprint() == 'a' * 64
    assert calls[0].startswith('(cd /workspace/x && ')
    assert calls[0].endswith(')')
