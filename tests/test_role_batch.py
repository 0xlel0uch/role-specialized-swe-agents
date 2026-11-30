import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import src.evaluation.role_batch as batch
from src.evaluation.smoke_support import write_json
from src.agents.two_phase import PARAMETER_REPAIR_POLICY
from src.data.role_export import digest
from src.data.role_split import DEFAULT_PROTOCOL,load_protocol


@pytest.fixture
def experiment(tmp_path,monkeypatch):
    code=tmp_path/'code';code.mkdir()
    monkeypatch.setattr(batch,'ROOT',code);monkeypatch.setattr(batch,'SOURCES',['code.py'])
    (code/'code.py').write_text('frozen source')
    for name in ('base_system_prompt.txt','tokenizer.json'):
        path=code/'data/role_split_v3'/name if name.endswith('.txt') else code/'data/tokenizers/qwen25-coder-7b-c03e6d'/name
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text('{}')
    ph=digest(load_protocol(DEFAULT_PROTOCOL))
    for arm in ('R3','R4','R5'):
        write_json(code/f'configs/evaluation/roles/{arm}.json',{'protocol_sha256':ph,'base_system_sha256':'fixture'})
    control=tmp_path/'control'
    write_json(control/'summary.json',{'pass':True,'real_model_evaluated':False})
    write_json(control/'controller.json',{'handoffs':1,'status':'agent-finished','protocol_sha256':ph,'parameter_repair_policy':PARAMETER_REPAIR_POLICY})
    tools=tmp_path/'tools';tools.mkdir()
    for name in ('source.json','prepare_runtime_image.py','install_openhands_deps.py','patch_runtime_editor.py'):
        (tools/name).write_text('{}')
    rows=[{'instance_id':f'django__django-{i}','repo':'django/django','version':'4.2','base_commit':'a'*40,
           'problem_statement':'fixture issue','patch':'private reference','test_patch':'private tests',
           'FAIL_TO_PASS':['test_bug'],'PASS_TO_PASS':['test_existing']} for i in range(230)]
    cohort={'schema':'role-cohort-v1','tasks':[{k:r[k] for k in ('instance_id','repo','version','base_commit')}|
            {'row_sha256':batch.digest_row(r)} for r in rows]}
    write_json(tmp_path/'cohort.json',cohort)
    (tmp_path/'dataset.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (tmp_path/'training.jsonl').write_text(json.dumps({'instance_id':'other__repo-1'})+'\n')
    root=tmp_path/'experiment'
    def initialize():
        return batch.initialize(root,tmp_path/'cohort.json',tmp_path/'dataset.jsonl',tmp_path/'training.jsonl',control,code,tools)
    initialize()
    monkeypatch.setattr('src.evaluation.role_smoke.validate_run_inputs',lambda *a:{})
    monkeypatch.setattr(batch,'cleanup',lambda receipt:{'fixture':True})
    monkeypatch.setattr(batch,'images_valid',lambda receipt:bool(receipt and receipt.get('pass')))
    return SimpleNamespace(root=root,code=code,rows=rows,initialize=initialize,tmp=tmp_path)


def fake_backend(monkeypatch,experiment,*,fail_grade_once=False,status='turn-limit',handoffs=0):
    calls=[]
    def process(command,directory,**kwargs):
        command=list(map(str,command));directory.mkdir(parents=True)
        calls.append(command)
        if '_prepare' in command:
            d=Path(command[command.index('--directory')+1]);iid=command[command.index('--instance-id')+1]
            row=next(r for r in experiment.rows if r['instance_id']==iid)
            write_json(d/'receipt.json',{'pass':True,'runtime_image':'fixture-runtime','grading_image':'fixture-grade','images':[],
                'task':{k:row[k] for k in ('instance_id','repo','version','base_commit','problem_statement')}})
        elif '_grade' in command:
            d=Path(command[command.index('--directory')+1])
            if '--prediction' in command and fail_grade_once and sum('_grade' in c and '--prediction' in c for c in calls)==1:
                return {'returncode':1,'timed_out':False,'wall_seconds':1}
            write_json(d/'result.json',{'status':'unresolved'} if '--prediction' in command else {'pass':True})
        else:
            d=Path(command[command.index('--output')+1])
            write_json(d/'result.json',{'status':status,'handoffs':handoffs,'turns':30,'git_patch':'fixture patch',
                'events':[],'prompt_tokens':100,'completion_tokens':10})
            (d/'prediction.swebench.jsonl').write_text('{}\n')
        return {'returncode':0,'timed_out':False,'wall_seconds':1}
    monkeypatch.setattr(batch,'run_logged',process)
    return calls


def test_exact_cohort_is_frozen_and_tampering_rejected(experiment):
    plan=batch.load_plan(experiment.root)
    assert len(plan['cohort']['tasks'])==230
    assert len((experiment.root/'assets/dataset.jsonl').read_text().splitlines())==230
    (experiment.code/'code.py').write_text('different')
    with pytest.raises(ValueError,match='Source changed'):batch.load_plan(experiment.root)
    with pytest.raises(FileExistsError):experiment.initialize()


def test_new_plans_freeze_the_same_loop_policy_for_all_arms(experiment):
    from src.agents.loop_detection import LOOP_POLICY
    plan=batch.load_plan(experiment.root)
    assert plan['loop_detection_policy']==dict.fromkeys(('R3','R4','R5'),LOOP_POLICY)
    assert all(batch.status(experiment.root)['arms'][arm]['loop_detection_policy']==LOOP_POLICY
               for arm in ('R3','R4','R5'))


def test_model_protocol_failure_counts_completed_and_resume_does_not_repeat(experiment,monkeypatch):
    calls=fake_backend(monkeypatch,experiment)
    first=batch.run(experiment.root,'R3',max_issues=1)
    assert first['status']=='stopped'
    inventory=batch.status(experiment.root)
    assert inventory['arms']['R3']['done']==1 and inventory['arms']['R3']['remaining']==229
    assert inventory['arms']['R3']['counts']['protocol-failed']==1
    assert inventory['arms']['R4']['done']==0
    n=len(calls)
    batch.run(experiment.root,'R3',ids=['django__django-0'])
    assert len(calls)==n
    assert (experiment.root/'sessions').is_dir()


def test_grading_retry_preserves_completed_inference(experiment,monkeypatch):
    calls=fake_backend(monkeypatch,experiment,fail_grade_once=True,status='agent-finished',handoffs=1)
    batch.run(experiment.root,'R3',ids=['django__django-0'])
    state=batch.read(batch.state_path(experiment.root,'R3','django__django-0'))
    assert state['status']=='infrastructure-failed' and state['stages']['infer']['state']=='done'
    batch.run(experiment.root,'R3',ids=['django__django-0'],retry_infra=True)
    assert sum('--output' in c for c in calls)==1
    state=batch.read(batch.state_path(experiment.root,'R3','django__django-0'))
    assert state['status']=='unresolved'
    assert state['stages']['grade']['attempt']==2


@pytest.mark.parametrize('handoffs,expected',[(1,'unresolved'),(0,'protocol-failed')])
def test_loop_stops_are_graded_and_counted_without_infrastructure_failure(experiment,monkeypatch,handoffs,expected):
    fake_backend(monkeypatch,experiment,status='stuck-in-loop',handoffs=handoffs)
    # Exercise generic episode classification independently of adapter preflight.
    batch.run(experiment.root,'R3',max_issues=1)
    state=batch.read(batch.state_path(experiment.root,'R3','django__django-0'))
    assert state['status']==expected
    assert state['result']['grading_status']=='unresolved'
    assert state['result']['agent_stop']=='stuck-in-loop'
    inventory=batch.status(experiment.root)['arms']['R3']
    assert inventory['stuck_in_loop']==1 and inventory['stuck_in_loop_rate']==1


def test_stop_lock_and_disk_guard_block_new_work(experiment,monkeypatch):
    calls=fake_backend(monkeypatch,experiment)
    (experiment.root/'STOP').write_text('stop')
    with pytest.raises(RuntimeError,match='STOP'):batch.run(experiment.root,'R3')
    (experiment.root/'STOP').unlink()
    with batch.lock(experiment.root):
        with pytest.raises(RuntimeError,match='lock'):batch.run(experiment.root,'R3')
    monkeypatch.setattr(batch.shutil,'disk_usage',lambda root:SimpleNamespace(free=1024**3))
    result=batch.run(experiment.root,'R3',max_issues=1)
    assert result['status']=='blocked' and 'Disk' in result['reason'] and not calls


def test_orphan_worker_blocks_duplicate_resume(experiment,monkeypatch):
    stage=experiment.root/'orphan'
    write_json(stage/'process/process.json',{'pid':os.getpid(),'state':'running'})
    write_json(batch.state_path(experiment.root,'R3','django__django-0'),{
        'status':'running','stages':{'infer':{'state':'running','directory':str(stage)}}})
    fake_backend(monkeypatch,experiment)
    with pytest.raises(RuntimeError,match='Orphan'):batch.run(experiment.root,'R3')


def test_image_eviction_does_not_overwrite_attempts_or_repeat_inference(experiment,monkeypatch):
    calls=fake_backend(monkeypatch,experiment,fail_grade_once=True,status='agent-finished',handoffs=1)
    batch.run(experiment.root,'R3',ids=['django__django-0'])
    monkeypatch.setattr(batch,'images_valid',lambda receipt:False if receipt is None else bool(receipt.get('new_fixture')))
    # Force old receipt invalid; new worker receipt is recognized after preparation.
    previous=batch.read(experiment.root/'prepared/django__django-0/receipt.json')
    old=fake_backend
    counter={'calls':0}
    def valid(receipt):
        if receipt is previous:return False
        counter['calls']+=1
        return counter['calls']>1 and bool(receipt)
    monkeypatch.setattr(batch,'images_valid',valid)
    batch.run(experiment.root,'R3',ids=['django__django-0'],retry_infra=True)
    state=batch.read(batch.state_path(experiment.root,'R3','django__django-0'))
    assert state['stages']['prepare']['attempt']==2
    assert state['status']=='unresolved'
    assert sum('--output' in c for c in calls)==1


def test_frozen_django_cohort_matches_historical_selection_exactly():
    root=Path(__file__).resolve().parents[1]
    old=json.loads((root/'experiments/django-verified231-30turns-v3/experiment.json').read_text())
    current=json.loads((root/'configs/evaluation/roles/django230.json').read_text())
    assert [t['instance_id'] for t in current['tasks']]==old['protocol']['selection']['instance_ids']
    assert len(current['tasks'])==230
    original={t['instance_id']:t for t in old['tasks']}
    assert all(t==original[t['instance_id']] for t in current['tasks'])


def test_initialization_rejects_changed_dataset_rows(experiment):
    path=experiment.tmp/'dataset.jsonl'
    rows=experiment.rows.copy(); rows[0]={**rows[0],'problem_statement':'changed issue'}
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError,match='row differs'):
        batch.initialize(experiment.tmp/'other',experiment.tmp/'cohort.json',path,experiment.tmp/'training.jsonl',experiment.tmp/'control',experiment.code,experiment.tmp/'tools')


def test_three_infrastructure_failures_stop_instead_of_spin(experiment,monkeypatch):
    fake_backend(monkeypatch,experiment,status='infrastructure-failed')
    result=batch.run(experiment.root,'R3')
    assert result['status']=='blocked' and 'Three consecutive' in result['reason']
    assert batch.status(experiment.root)['arms']['R3']['done']==3


def test_status_command_is_read_only_for_teammates(experiment):
    result=batch.status(experiment.root)
    assert result['total']==230 and not (experiment.root/'status.json').exists()
    assert result['arms']['R3']['resolve_rate_cohort']==0


def test_cleanup_only_removes_owned_identity_matched_tags(monkeypatch):
    calls=[]
    receipt={'images':[{'tag':'keep-existing','id':'sha:keep','owned':False},
                       {'tag':'remove-owned','id':'sha:own','owned':True},
                       {'tag':'changed-tag','id':'sha:old','owned':True}]}
    def docker(command,**kwargs):
        calls.append(command)
        if command[:3]==['docker','image','inspect']:
            return SimpleNamespace(returncode=0,stdout='sha:own\n' if command[-1]=='remove-owned' else 'sha:new\n',stderr='')
        return SimpleNamespace(returncode=0,stdout='done',stderr='')
    monkeypatch.setattr(batch.subprocess,'run',docker)
    result=batch.cleanup(receipt)
    assert ['docker','image','rm','remove-owned'] in calls
    assert not any('keep-existing' in c for c in calls)
    assert ['docker','image','rm','changed-tag'] not in calls
    assert all('--force' not in c for c in calls)
    assert result['images'][1]['status']=='identity-changed-skip'
    assert ['docker','builder','prune','-af'] in calls


def control_reports(experiment,iid,*,p2p_failure=False):
    directory=experiment.root/'episodes/R3'/iid/'controls/attempt-0001'
    for label,resolved in [('reference',True),('unrelated',False)]:
        p2p_bad=p2p_failure and label=='unrelated'
        detail={'resolved':resolved,'patch_successfully_applied':True,
            'tests_status':{'FAIL_TO_PASS':{'success':['test_bug'] if resolved else [],'failure':[] if resolved else ['test_bug']},
                            'PASS_TO_PASS':{'success':[] if p2p_bad else ['test_existing'],
                                            'failure':['test_existing'] if p2p_bad else []}}}
        write_json(directory/f'{label}/logs/run_evaluation/smoke/control/{iid}/report.json',{iid:detail})
    write_json(directory/'result.json',{'pass':True})
    return directory


def test_fork_strict_controls_preserves_models_and_reclassifies_invalid(experiment,monkeypatch):
    calls=fake_backend(monkeypatch,experiment)
    batch.run(experiment.root,'R3',ids=['django__django-0','django__django-1'])
    for iid,bad in [('django__django-0',False),('django__django-1',True)]:
        control_reports(experiment,iid,p2p_failure=bad)
    original=(batch.state_path(experiment.root,'R3','django__django-1')).read_bytes()
    target=experiment.tmp/'strict'
    result=batch.fork_controls(experiment.root,target)
    assert result['arms']['R3']['counts']['protocol-failed']==1
    assert result['arms']['R3']['counts']['control-invalid']==1
    assert result['arms']['R3']['valid_model_episodes']==1
    assert batch.state_path(experiment.root,'R3','django__django-1').read_bytes()==original
    migrated=batch.read(batch.state_path(target,'R3','django__django-0'))
    assert Path(migrated['stages']['infer']['artifact']).is_file()
    assert migrated['reused_from']['original_status']=='protocol-failed'
    assert batch.load_plan(target)['parent_experiment']['path']==str(experiment.root)
    before=len(calls)
    batch.run(target,'R3',ids=['django__django-0','django__django-1'])
    assert len(calls)==before
    with pytest.raises(FileExistsError):batch.fork_controls(experiment.root,target)


def test_fork_refuses_non_control_source_changes(experiment):
    (experiment.code/'code.py').write_text('changed model behavior')
    with pytest.raises(ValueError,match='Cannot reuse inference'):
        batch.fork_controls(experiment.root,experiment.tmp/'strict')


def test_legacy_run_cannot_be_silently_resumed_with_strict_checker(experiment):
    from src.evaluation.smoke_support import sha256
    path=experiment.root/'plan.json'
    plan=batch.read(path);plan.pop('control_policy')
    write_json(path,plan);(experiment.root/'plan.sha256').write_text(sha256(path)+'\n')
    with pytest.raises(ValueError,match='fork-controls'):
        batch.load_plan(experiment.root)


def test_control_invalid_stops_before_inference(experiment,monkeypatch):
    calls=[]
    def process(command,directory,**kwargs):
        command=list(map(str,command));calls.append(command);directory.mkdir(parents=True)
        d=Path(command[command.index('--directory')+1])
        if '_prepare' in command:
            write_json(d/'receipt.json',{'pass':True,'images':[],'task':{},'runtime_image':'fixture'})
        else:
            write_json(d/'result.json',{'pass':False,'status':'control-invalid','error':'Negative control failed PASS_TO_PASS'})
        return {'returncode':0,'timed_out':False,'wall_seconds':1}
    monkeypatch.setattr(batch,'run_logged',process)
    batch.run(experiment.root,'R3',ids=['django__django-0'])
    state=batch.read(batch.state_path(experiment.root,'R3','django__django-0'))
    assert state['status']=='control-invalid'
    assert 'infer' not in state['stages']
    assert not any('--output' in call for call in calls)


def test_missing_reports_do_not_make_old_model_output_eligible_for_retry(experiment,monkeypatch):
    calls=fake_backend(monkeypatch,experiment)
    batch.run(experiment.root,'R3',ids=['django__django-0'])
    target=experiment.tmp/'strict'
    result=batch.fork_controls(experiment.root,target)
    assert result['arms']['R3']['counts']['control-invalid']==1
    before=len(calls)
    batch.run(target,'R3',ids=['django__django-0'],retry_infra=True)
    assert len(calls)==before


def test_grade_worker_records_control_invalid_reports(experiment,monkeypatch):
    from src.evaluation.role_smoke import ControlValidationError,CONTROL_POLICY
    def grade(*args,expected=None,**kwargs):
        if expected is False:raise ControlValidationError('Negative control failed PASS_TO_PASS')
        return {'status':'resolved'}
    monkeypatch.setattr('src.evaluation.role_smoke.grade',grade)
    directory=experiment.tmp/'control-worker'
    batch.grade_worker(experiment.root,'django__django-0',directory,arm='R3')
    result=batch.read(directory/'result.json')
    assert result['pass'] is False and result['status']=='control-invalid'
    assert result['control_policy']==CONTROL_POLICY
