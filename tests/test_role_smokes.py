import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from src.evaluation.role_smoke import check_report, validate_manifest, grade, run_smoke
from src.evaluation.smoke_support import sha256, write_json, run_logged
from src.training.role_smoke import representative_examples


def row(instance='org__repo-1'):
    return {'instance_id':instance, 'repo':'org/repo', 'version':'1', 'base_commit':'a'*40,
            'problem_statement':'Fix the issue', 'patch':'PRIVATE_GOLD', 'test_patch':'PRIVATE_TESTS',
            'FAIL_TO_PASS':'["test_bug"]', 'PASS_TO_PASS':'["test_existing"]'}


def detail(resolved=True):
    return {'patch_successfully_applied':True, 'resolved':resolved,
            'tests_status':{'FAIL_TO_PASS':{'success':['test_bug'] if resolved else [],
                                          'failure':[] if resolved else ['test_bug']},
                            'PASS_TO_PASS':{'success':['test_existing'], 'failure':[]}}}


def test_harness_controls_require_test_coverage_and_correct_polarity():
    assert check_report(detail(), row(), True)
    assert not check_report(detail(False), row(), False)
    with pytest.raises(RuntimeError, match='Expected resolved=False'):
        check_report(detail(), row(), False)
    missing = detail()
    missing['tests_status']['PASS_TO_PASS']['success'] = []
    with pytest.raises(RuntimeError, match='Missing'):
        check_report(missing, row(), True)
    with pytest.raises(RuntimeError, match='apply'):
        check_report({**detail(), 'patch_successfully_applied':False}, row())


def test_three_distinct_public_tasks_required():
    public = {k:v for k,v in row().items() if k not in {'patch','test_patch','FAIL_TO_PASS','PASS_TO_PASS'}}
    manifest = {'schema':'role-smoke-v1', 'training_issue_overlap':[], 'tasks':[
        {'task':{**public,'instance_id':f'org__repo-{i}'}, 'runtime_image':'runtime:1','grading_image':'grade:1'} for i in range(3)]}
    assert len(validate_manifest(manifest)) == 3
    manifest['tasks'][0]['task']['patch'] = 'gold leak'
    with pytest.raises(ValueError, match='gold fields'):
        validate_manifest(manifest)
    del manifest['tasks'][0]['task']['patch']
    manifest['tasks'][1] = manifest['tasks'][0]
    with pytest.raises(ValueError, match='distinct'):
        validate_manifest(manifest)


def test_missing_harness_report_fails_even_with_success_exit(tmp_path, monkeypatch):
    monkeypatch.setattr('src.evaluation.role_smoke.run_logged', lambda *a,**k:{'returncode':0,'timed_out':False,'wall_seconds':1})
    with pytest.raises(RuntimeError, match='no per-issue report'):
        grade(row(), 'some patch', tmp_path/'grade')


def test_representatives_are_short_median_and_longest():
    examples = [SimpleNamespace(input_ids=[1]*n) for n in [100, 5, 50, 32760, 1000]]
    assert [len(ex.input_ids) for ex in representative_examples(examples)] == [5,100,32760]


def smoke_args(tmp_path):
    rows = [row(f'org__repo-{i}') for i in range(3)]
    dataset = tmp_path/'private.jsonl'
    dataset.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    public_fields = {'instance_id','repo','version','base_commit','problem_statement'}
    manifest = {'schema':'role-smoke-v1','dataset_jsonl':str(dataset),'dataset_sha256':sha256(dataset),
        'training_issue_overlap':[], 'tasks':[{'task':{k:r[k] for k in public_fields},
            'runtime_image':'runtime:1','grading_image':'grade:1'} for r in rows]}
    write_json(tmp_path/'manifest.json',manifest)
    write_json(tmp_path/'config.json',{})
    (tmp_path/'tokenizer.json').write_text('{}')
    return SimpleNamespace(manifest=tmp_path/'manifest.json', config=tmp_path/'config.json',
        system_template=tmp_path/'system.txt', tokenizer_json=tmp_path/'tokenizer.json',
        openhands_checkout=tmp_path,output=tmp_path/'output',execute=True)


def test_aws_orchestration_isolates_gold_and_requires_handoff(tmp_path,monkeypatch):
    args = smoke_args(tmp_path)
    monkeypatch.setattr('src.evaluation.role_smoke.validate_run_inputs',lambda *a:{})
    monkeypatch.setattr('src.evaluation.role_smoke.preflight_images',lambda *a:{'runtime:1':'sha'})
    monkeypatch.setattr('src.evaluation.role_smoke.image_id',lambda name:'sha')
    monkeypatch.setattr('src.evaluation.role_smoke.context_probe',lambda *a:{'pass':True})
    monkeypatch.setattr('src.evaluation.smoke_support.gpu_snapshot',lambda:{'fixture':True})
    monkeypatch.setitem(sys.modules,'tokenizers',SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda p:None)))
    calls = []
    def fake_grade(private,patch,directory,model='role-smoke',expected=None):
        calls.append((patch,expected))
        return {'status':'resolved' if expected else 'unresolved','wall_seconds':1}
    monkeypatch.setattr('src.evaluation.role_smoke.grade',fake_grade)
    def fake_episode(command,*a,**kw):
        task = json.loads(Path(command[command.index('--task')+1]).read_text())
        assert 'PRIVATE' not in json.dumps(task)
        output = Path(command[command.index('--output')+1])
        write_json(output/'result.json',{'status':'agent-finished','handoffs':1,'git_patch':'agent patch',
                                       'wall_seconds':5,'turns':4})
        return {'returncode':0,'timed_out':False,'wall_seconds':7}
    monkeypatch.setattr('src.evaluation.role_smoke.run_logged',fake_episode)
    assert run_smoke(args) == 0
    summary = json.loads((args.output/'summary.json').read_text())
    assert summary['pass'] and len(summary['controls'])==6 and len(summary['issues'])==3
    assert [patch for patch,expected in calls if expected is True] == ['PRIVATE_GOLD']*3
    assert all(r['runtime_setup_and_process_overhead_seconds']==2 for r in summary['issues'])
    with pytest.raises(FileExistsError):
        run_smoke(args)


def test_failed_control_blocks_agent_execution_and_preserves_evidence(tmp_path,monkeypatch):
    args = smoke_args(tmp_path)
    monkeypatch.setattr('src.evaluation.role_smoke.validate_run_inputs',lambda *a:{})
    monkeypatch.setattr('src.evaluation.role_smoke.preflight_images',lambda *a:{})
    def failed(*args,**kwargs):
        raise RuntimeError('reference does not resolve')
    monkeypatch.setattr('src.evaluation.role_smoke.grade',failed)
    assert run_smoke(args)==1
    summary = json.loads((args.output/'summary.json').read_text())
    assert not summary['pass'] and not summary['issues']
    assert 'reference does not resolve' in summary['errors'][0]


def test_plan_does_not_create_outputs_or_run_cloud_tools(tmp_path,monkeypatch):
    args = smoke_args(tmp_path); args.execute=False
    monkeypatch.setattr('src.evaluation.role_smoke.preflight_images',lambda *a:pytest.fail('plan touched Docker'))
    assert run_smoke(args)==0
    assert not args.output.exists()


def test_process_runner_records_nonzero_exit(tmp_path,monkeypatch):
    monkeypatch.setattr('src.evaluation.smoke_support.gpu_snapshot',lambda:{'fixture':True})
    result = run_logged([sys.executable,'-c','raise SystemExit(7)'],tmp_path/'process',timeout=10)
    assert result['returncode']==7 and not result['timed_out']
    assert json.loads((tmp_path/'process/process.json').read_text())['returncode']==7


def test_delta_smoke_checks_updates_reload_and_records_timings(tmp_path,monkeypatch):
    torch = pytest.importorskip('torch')
    from dataclasses import replace
    from src.training.config import load_lora_config
    from src.training.phase_windows import PhaseWindow, as_example
    from src.training.role_smoke import train_smoke
    import src.training.role_smoke as smoke
    config = replace(load_lora_config(Path('tests/fixtures/tiny_lora.yaml')),
                     gradient_accumulation_steps=8,max_seq_len=8)
    examples = [as_example(PhaseWindow([0,1,2,0]*2,[-100,1,-100,-100]*2,
                                      [-100,-100,2,0]*2), 'shared')]
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(3,3))
        def forward(self,input_ids,labels=None,attention_mask=None):
            logits = self.weight[input_ids]
            loss = None if labels is None else torch.nn.functional.cross_entropy(
                logits[:,:-1].reshape(-1,3), labels[:,1:].reshape(-1))
            return SimpleNamespace(logits=logits,loss=loss)
        def save_pretrained(self,path):
            Path(path).mkdir(parents=True,exist_ok=True)
            torch.save(self.state_dict(),Path(path)/'fixture.pt')
        def load_adapter(self,path,**kwargs):
            self.load_state_dict(torch.load(Path(path)/'fixture.pt',weights_only=True))
        def set_adapter(self,name):
            assert name=='smoke_reload'
    monkeypatch.setitem(sys.modules,'transformers',SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a,**k:object())))
    monkeypatch.setattr(smoke,'load_lora_config',lambda p:config)
    monkeypatch.setattr(smoke,'load_tokenized_examples',lambda *a,**k:examples)
    monkeypatch.setattr(smoke,'_load_backbone',lambda *a:Model())
    monkeypatch.setattr(smoke,'attach_lora',lambda model,plan:model)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'synchronize',lambda *a:None)
    monkeypatch.setattr(torch.cuda,'device_count',lambda:1)
    monkeypatch.setattr(torch.cuda,'reset_peak_memory_stats',lambda *a:None)
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda *a:100)
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda *a:200)
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda *a:'CPU fixture, not a GPU benchmark')
    monkeypatch.setattr(torch.cuda,'get_device_properties',lambda *a:SimpleNamespace(total_memory=1000))
    report=train_smoke(Path('fixture.yaml'),tmp_path,tmp_path/'smoke')
    assert report['adapter_changed'] and report['save_reload_logits_match']
    assert report['metrics']['optimizer_updates']==2
    assert report['epoch_estimate_seconds']>0
    assert len((tmp_path/'smoke/step_timings.jsonl').read_text().splitlines())==10
    provenance=json.loads((tmp_path/'smoke/adapter/provenance.json').read_text())
    assert provenance['smoke_only'] and not provenance['trained']


def test_image_preparation_selection_rejects_training_overlap_and_missing_rows():
    import importlib.util
    path=Path('scripts/prepare_role_smoke_host.py')
    spec=importlib.util.spec_from_file_location('role_host_preparation',path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    rows=[row(f'org__repo-{i}') for i in range(3)]
    ids=[r['instance_id'] for r in rows]
    assert module.select_rows(rows,ids,[]) == rows
    with pytest.raises(ValueError,match='overlap'):
        module.select_rows(rows,ids,[rows[0]])
    with pytest.raises(ValueError,match='exactly one'):
        module.select_rows(rows[:2],ids,[])


def test_negative_control_rejects_p2p_regressions():
    from src.evaluation.role_smoke import ControlValidationError
    broken=detail(False)
    broken['tests_status']['PASS_TO_PASS']={'success':[],'failure':['test_existing']}
    with pytest.raises(ControlValidationError,match='Negative control failed PASS_TO_PASS'):
        check_report(broken,row(),False)
    # The same test failure in a MODEL patch is a legitimate unresolved score,
    # not a control or infrastructure exception.
    assert check_report(broken,row(),None) is False


def test_negative_control_requires_all_p2p_even_with_partial_success():
    from src.evaluation.role_smoke import ControlValidationError
    metadata={**row(),'PASS_TO_PASS':['test_existing','test_second']}
    broken=detail(False)
    broken['tests_status']['PASS_TO_PASS']['failure']=['test_second']
    with pytest.raises(ControlValidationError,match='PASS_TO_PASS'):
        check_report(broken,metadata,False)
