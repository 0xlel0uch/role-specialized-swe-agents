"""Frozen, resumable single-arm Django role evaluation. Status needs only stdlib."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time

from src.evaluation.smoke_support import write_json, sha256, run_logged

ROOT=Path(__file__).resolve().parents[2]
SOURCES=['src/evaluation/role_batch.py','src/evaluation/role_smoke.py','src/evaluation/smoke_support.py',
 'src/agents/two_phase.py','src/agents/openhands_runtime.py','src/agents/loop_detection.py','src/agents/artifacts.py',
 'src/data/role_split.py','src/data/role_export.py','scripts/run_role_episode.py','scripts/run_role_batch.py','scripts/host/run_role_arm.sh']
TERMINAL={'resolved','unresolved','empty-patch','protocol-failed','infrastructure-failed','control-invalid'}


def now():
    return datetime.now(timezone.utc).isoformat()


def digest_row(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def read(path,default=None):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else default


def pid_alive(pid):
    if not pid:return False
    try:
        os.kill(int(pid),0)
        proc=Path(f'/proc/{pid}/stat')
        return not proc.exists() or proc.read_text().rsplit(')',1)[1].split()[0]!='Z'
    except (OSError,ValueError):return False


@contextmanager
def lock(root):
    with (root/'execution.lock').open('a') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another arm/driver holds the experiment lock')
        try:yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)


def load_plan(root,verify=True):
    root=Path(root).resolve(); plan=read(root/'plan.json')
    if plan is None:raise ValueError('Initialize the experiment first')
    if verify:
        from src.evaluation.role_smoke import CONTROL_POLICY
        if plan.get('control_policy') != CONTROL_POLICY:
            raise ValueError('Legacy control policy: use fork-controls to create a strict, versioned experiment; do not edit the frozen run')
        for relative,expected in plan['asset_hashes'].items():
            if sha256(root/relative)!=expected:raise ValueError(f'Frozen asset changed: {relative}')
        for relative,expected in plan['sources_sha256'].items():
            if sha256(ROOT/relative)!=expected:raise ValueError(f'Source changed: {relative}; freeze a new experiment')
        if sha256(root/'plan.json')!=(root/'plan.sha256').read_text().strip():raise ValueError('Frozen plan changed')
        for name,expected in plan['helper_hashes'].items():
            if sha256(Path(plan['compatibility_tools'])/name)!=expected:raise ValueError('Compatibility helper changed')
    return plan


def initialize(root,cohort_path,dataset_path,training_path,control_path,checkout,tools,min_free_gib=40,hourly_rate=None):
    from src.evaluation.role_smoke import CONTROL_POLICY
    from src.agents.two_phase import PARAMETER_REPAIR_POLICY
    from src.agents.loop_detection import LOOP_POLICY
    from src.data.role_split import DEFAULT_PROTOCOL,load_protocol
    from src.data.role_export import digest
    root=Path(root).resolve()
    if root.exists():raise FileExistsError('Preserve the existing experiment; run status or resume it')
    cohort=read(cohort_path)
    tasks=cohort['tasks'];ids=[t['instance_id'] for t in tasks]
    if cohort.get('schema')!='role-cohort-v1' or len(ids)!=230 or len(set(ids))!=230 or any(t['repo']!='django/django' for t in tasks):
        raise ValueError('Expected the exact frozen 230-issue Django cohort')
    if 'django__django-10097' in ids:raise ValueError('Cohort differs from B0/B1')
    rows=[json.loads(l) for l in Path(dataset_path).read_text().splitlines() if l.strip()]
    byid={r['instance_id']:r for r in rows}
    selected=[]
    for task in tasks:
        row=byid[task['instance_id']]
        if digest_row(row)!=task['row_sha256']:raise ValueError(f'Dataset row differs from B0/B1: {task["instance_id"]}')
        selected.append(row)
    training_ids={json.loads(l)['instance_id'] for l in Path(training_path).read_text().splitlines() if l.strip()}
    if set(ids)&training_ids:raise ValueError('Evaluation issues overlap role training')
    control_path=Path(control_path)
    control=read(control_path/'summary.json');controller=read(control_path/'controller.json')
    protocol_hash=digest(load_protocol(DEFAULT_PROTOCOL))
    if (not control or control.get('pass') is not True or control.get('real_model_evaluated') is not False
        or not controller or controller.get('handoffs')!=1 or controller.get('status')!='agent-finished'
        or controller.get('protocol_sha256')!=protocol_hash or controller.get('parameter_repair_policy')!=PARAMETER_REPAIR_POLICY):
        raise ValueError('A compatible successful real-runtime scripted control is required')
    configs={arm:read(ROOT/f'configs/evaluation/roles/{arm}.json') for arm in ('R3','R4','R5')}
    if min_free_gib<20 or hourly_rate is not None and hourly_rate<=0:raise ValueError('Invalid disk floor/rate')
    root.mkdir(parents=True)
    assets=root/'assets';assets.mkdir()
    frozen=[]
    try:
        for arm,config in configs.items():
            if config['protocol_sha256']!=protocol_hash:raise ValueError('Role configs/protocol differ')
            config['adapter_artifacts']={name:str((ROOT/path).resolve()) for name,path in config.get('adapter_artifacts',{}).items()}
            write_json(assets/f'{arm}.json',config);frozen.append(f'assets/{arm}.json')
        copies={'protocol.json':DEFAULT_PROTOCOL,'base_system_prompt.txt':ROOT/'data/role_split_v3/base_system_prompt.txt',
                'tokenizer.json':ROOT/'data/tokenizers/qwen25-coder-7b-c03e6d/tokenizer.json',
                'runtime-control-summary.json':control_path/'summary.json','runtime-control-controller.json':control_path/'controller.json'}
        for name,source in copies.items():
            shutil.copyfile(source,assets/name);frozen.append('assets/'+name)
        dataset=assets/'dataset.jsonl';dataset.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in selected))
        frozen.append('assets/dataset.jsonl')
        plan={'schema':'role-batch-v2','control_policy':CONTROL_POLICY,'created':now(),'cohort':cohort,'protocol_sha256':protocol_hash,
              'parameter_repair_policy':PARAMETER_REPAIR_POLICY,'training_source_sha256':sha256(training_path),
              'loop_detection_policy':{'R3':'disabled-legacy-R3','R4':LOOP_POLICY,'R5':LOOP_POLICY},
              'asset_hashes':{name:sha256(root/name) for name in frozen},
              'sources_sha256':{name:sha256(ROOT/name) for name in SOURCES},
              'helper_hashes':{name:sha256(Path(tools)/name) for name in ('source.json','prepare_runtime_image.py','install_openhands_deps.py','patch_runtime_editor.py')},
              'checkout':str(Path(checkout).resolve()),'compatibility_tools':str(Path(tools).resolve()),
              'min_free_gib':min_free_gib,'hourly_rate':hourly_rate,
              'timeouts':{'prepare':7200,'infer':3600,'grade':2400},
              'cache_policy':'remove only newly created runtime/instance tags after each issue; keep base/env and preexisting tags; prune builder cache',
              'grading_mode':'official-built-with-per-issue-controls',
              'comparison_note':'Same B0/B1 issue IDs; R3/R4/R5 share this new two-phase scaffold. B0/B1 used prebuilt grading, not these native rebuilds.'}
        write_json(root/'plan.json',plan)
        (root/'plan.sha256').write_text(sha256(root/'plan.json')+'\n')
        (root/'episodes').mkdir();(root/'prepared').mkdir()
    except Exception:
        # Preserve partial evidence; never silently reuse it as a valid plan.
        write_json(root/'initialization-error.json',{'time':now(),'error':'Initialization failed; inspect and use a fresh directory'})
        raise
    return plan


def state_path(root,arm,iid):return root/'episodes'/arm/iid/'state.json'


def fresh_state(arm,iid):return {'arm':arm,'instance_id':iid,'status':'pending','stages':{}}


def status(root,persist=False):
    from collections import Counter
    root=Path(root).resolve();plan=load_plan(root,verify=False)
    ids=[t['instance_id'] for t in plan['cohort']['tasks']]
    heartbeat=read(root/'heartbeat.json',{})
    driver=read(root/'driver.json',{})
    age=time.time()-heartbeat.get('unix',0) if heartbeat else None
    alive=pid_alive(heartbeat.get('pid'))
    result={'experiment':str(root),'total':len(ids),'stop_requested':(root/'STOP').exists(),
        'control_policy':plan.get('control_policy','legacy-negative-p2p-not-enforced'),
        'driver_alive':alive,'heartbeat_age_seconds':round(age,1) if age is not None else None,
        'driver':driver,'free_gib':round(shutil.disk_usage(root).free/1024**3,2),'arms':{}}
    result['health']='running' if alive and age is not None and age<90 else 'stale-heartbeat' if alive else 'driver-not-running'
    if driver.get('stage_started'):
        result['active_stage_age_seconds']=round((datetime.now(timezone.utc)-datetime.fromisoformat(driver['stage_started'])).total_seconds(),1)
    sessions=[read(p) for p in (root/'sessions').glob('*.json')]
    seconds=sum(s.get('wall_seconds',0) for s in sessions)
    if alive and driver.get('status')=='running':seconds+=(datetime.now(timezone.utc)-datetime.fromisoformat(driver['started'])).total_seconds()
    result['driver_wall_hours']=seconds/3600
    result['estimated_driver_instance_dollars']=seconds/3600*plan['hourly_rate'] if plan.get('hourly_rate') else None
    for arm in ('R3','R4','R5'):
        states=[read(state_path(root,arm,i),fresh_state(arm,i)) for i in ids]
        counts=Counter(s['status'] for s in states)
        outcomes=[s.get('result',{}) for s in states if s['status'] in TERMINAL]
        done=sum(counts[s] for s in TERMINAL);resolved=counts['resolved']
        result['arms'][arm]={'done':done,'remaining':len(ids)-done,'counts':dict(counts),
            'resolved':resolved,'resolve_rate_completed':resolved/done if done else None,
            'resolve_rate_cohort':resolved/len(ids),'handoffs':sum(r.get('handoffs',0) for r in outcomes),
            'parameter_repairs':sum(r.get('parameter_repair_count',0) for r in outcomes),
            'prompt_tokens':sum(r.get('prompt_tokens',0) for r in outcomes),
            'completion_tokens':sum(r.get('completion_tokens',0) for r in outcomes)}
        result['arms'][arm]['empty_patches']=sum(r.get('grading_status')=='empty-patch' for r in outcomes)
        model_rows=[r for r in outcomes if r.get('status') not in {'infrastructure-failed','control-invalid'}]
        result['arms'][arm]['valid_model_episodes']=len(model_rows)
        result['arms'][arm]['average_turns']=sum(r.get('turns',0) for r in model_rows)/len(model_rows) if model_rows else None
        stuck=sum(r.get('agent_stop')=='stuck-in-loop' for r in model_rows)
        result['arms'][arm]['stuck_in_loop']=stuck
        result['arms'][arm]['stuck_in_loop_rate']=stuck/len(model_rows) if model_rows else None
        result['arms'][arm]['loop_detection_policy']=plan.get('loop_detection_policy',{}).get(arm,'legacy-disabled')
    if persist:write_json(root/'status.json',result)
    return result


def prepare_worker(root,iid,directory):
    from importlib.metadata import distribution
    from src.evaluation.role_smoke import PINNED_HARNESS
    from src.agents.openhands_runtime import PINNED_OPENHANDS
    plan=load_plan(root);directory=Path(directory)
    row=next(json.loads(l) for l in (root/'assets/dataset.jsonl').read_text().splitlines() if json.loads(l)['instance_id']==iid)
    if subprocess.check_output(['git','-C',plan['checkout'],'rev-parse','HEAD'],text=True).strip()!=PINNED_OPENHANDS:
        raise ValueError('Wrong OpenHands checkout')
    if json.loads(distribution('swebench').read_text('direct_url.json') or '{}').get('vcs_info',{}).get('commit_id')!=PINNED_HARNESS:
        raise ValueError('Wrong official harness revision')
    tools=Path(plan['compatibility_tools']);source=read(tools/'source.json')
    for name in ('prepare_runtime_image.py','install_openhands_deps.py','patch_runtime_editor.py'):
        if sha256(tools/name)!=source['files_sha256'][name]:raise ValueError('Compatibility helper changed')
    sys.path[:0]=[plan['checkout'],str(tools)]
    os.environ['OH_RUNTIME_RUNTIME_IMAGE_REPO']='role-specialized/openhands-runtime-litellm1531-v3'
    import docker
    from swebench.harness.test_spec import make_test_spec
    from swebench.harness.docker_build import build_env_images,build_container,setup_logger,close_logger
    from prepare_runtime_image import prepare,IMAGE_REPO
    from openhands.runtime.utils import runtime_build as runtime
    from src.agents.openhands_runtime import PUBLIC_FIELDS
    client=docker.from_env(timeout=120);spec=make_test_spec(row)
    runtime_tag=f'{IMAGE_REPO}:oh_v{runtime.oh_version}_{runtime.get_hash_for_lock_files(spec.instance_image_key)}_{runtime.get_hash_for_source_files()}'
    images=[]
    for tag in (runtime_tag,spec.instance_image_key):
        try:identity=client.images.get(tag).id
        except docker.errors.ImageNotFound:identity=None
        images.append({'tag':tag,'before_id':identity,'owned':identity is None})
    receipt={'instance_id':iid,'row_sha256':digest_row(row),'runtime_image':runtime_tag,'grading_image':spec.instance_image_key,
             'task':{k:row[k] for k in PUBLIC_FIELDS},'images':images,'pass':False}
    write_json(directory/'receipt.json',receipt)
    os.chdir(plan['checkout'])
    try:
        _,failed=build_env_images(client,[row],force_rebuild=False,max_workers=1)
        if failed:raise RuntimeError(f'Environment build failed: {failed}')
        logger=setup_logger(iid,directory/'build-instance.log');container=None
        try:container=build_container(spec,client,'role-batch-prepare',logger,nocache=False,force_rebuild=False)
        finally:
            if container is not None:container.remove()
            close_logger(logger)
        for image in images:
            if image['tag']==spec.instance_image_key:image['id']=client.images.get(image['tag']).id
        write_json(directory/'receipt.json',receipt)
        if prepare(spec.instance_image_key)!=runtime_tag:raise RuntimeError('Runtime lookup changed')
        for image in images:image['id']=client.images.get(image['tag']).id
        for tag in (spec.base_image_key,spec.env_image_key):
            images.append({'tag':tag,'id':client.images.get(tag).id,'owned':False,'shared':True})
        receipt['pass']=True
        write_json(directory/'receipt.json',receipt)
    finally:client.close()


def grade_worker(root,iid,directory,prediction=None,arm='R3'):
    from src.evaluation.role_smoke import grade,UNRELATED_PATCH,CONTROL_POLICY,ControlValidationError
    row=next(json.loads(l) for l in (root/'assets/dataset.jsonl').read_text().splitlines() if json.loads(l)['instance_id']==iid)
    directory=Path(directory)
    if prediction is None:
        try:
            result={'reference':grade(row,row['patch'],directory/'reference',model=arm+'-reference-control',expected=True),
                    'unrelated':grade(row,UNRELATED_PATCH,directory/'unrelated',model=arm+'-unrelated-control',expected=False),
                    'pass':True,'control_policy':CONTROL_POLICY}
        except ControlValidationError as error:
            result={'pass':False,'status':'control-invalid','control_policy':CONTROL_POLICY,'error':str(error)}
    else:
        pred=read(prediction)
        patch=pred.get('git_patch','')
        result=grade(row,patch,directory/'official',model=arm) if patch.strip() else {'status':'empty-patch','wall_seconds':0}
    write_json(directory/'result.json',result)


def images_valid(receipt):
    if not receipt or not receipt.get('pass'):return False
    for image in receipt['images']:
        process=subprocess.run(['docker','image','inspect','--format','{{.Id}}',image['tag']],capture_output=True,text=True,timeout=15)
        if process.returncode or process.stdout.strip()!=image.get('id'):return False
    return True


def cleanup(receipt):
    """No force removal, broad image prune, prefetch, or cache-file deletion."""
    results=[]
    if receipt:
        for image in receipt.get('images',[]):
            if not image.get('owned') or not image.get('id'):continue
            inspect=subprocess.run(['docker','image','inspect','--format','{{.Id}}',image['tag']],capture_output=True,text=True,timeout=15)
            if inspect.returncode:continue
            if inspect.stdout.strip()!=image['id']:
                results.append({'tag':image['tag'],'status':'identity-changed-skip'});continue
            deleted=subprocess.run(['docker','image','rm',image['tag']],capture_output=True,text=True,timeout=120)
            results.append({'tag':image['tag'],'returncode':deleted.returncode,'detail':(deleted.stdout+deleted.stderr)[-500:]})
    prune=subprocess.run(['docker','builder','prune','-af'],capture_output=True,text=True,timeout=300)
    return {'images':results,'builder_cache_returncode':prune.returncode,'builder_cache':(prune.stdout+prune.stderr)[-500:]}


def run_stage(root,plan,state,stage,command_builder,artifact_name,active,base=None):
    old=state['stages'].get(stage,{})
    if old.get('state')=='done' and Path(old['artifact']).is_file():return Path(old['artifact'])
    if old.get('state')=='running':
        process=read(Path(old['directory'])/'process/process.json',{})
        if pid_alive(process.get('pid')):raise RuntimeError(f'Orphan stage PID {process["pid"]} still running; do not start a duplicate')
        artifact=Path(old['directory'])/artifact_name
        if artifact.is_file() and stage!='infer':
            recovered=read(artifact)
            if recovered.get('pass') is True or recovered.get('status') in {'resolved','unresolved','empty-patch'}:
                old.update(state='done',artifact=str(artifact),recovered=True);write_json(state_path(root,state['arm'],state['instance_id']),state);return artifact
        if stage=='infer' and artifact.is_file() and (artifact.parent/'prediction.swebench.jsonl').exists() and read(artifact).get('status') not in (None,'running','infrastructure-failed'):
            old.update(state='done',artifact=str(artifact),recovered=True);write_json(state_path(root,state['arm'],state['instance_id']),state);return artifact
    attempt=old.get('attempt',0)+1
    directory=(base or state_path(root,state['arm'],state['instance_id']).parent)/stage/f'attempt-{attempt:04d}'
    directory.mkdir(parents=True,exist_ok=False)
    step={'state':'running','attempt':attempt,'directory':str(directory),'started':now()}
    state['stages'][stage]=step;state['status']='running'
    write_json(state_path(root,state['arm'],state['instance_id']),state)
    active(stage,directory/'process/command.log')
    try:
        process=run_logged(command_builder(directory),directory/'process',cwd=ROOT,timeout=plan['timeouts']['prepare' if stage=='prepare' else 'infer' if stage=='infer' else 'grade'])
        artifact=directory/artifact_name
        if process['timed_out'] or process['returncode'] not in ((0,1) if stage=='infer' else (0,)) or not artifact.is_file():
            raise RuntimeError(f'{stage} failed; inspect {directory}/process/command.log')
        result=read(artifact)
        if stage in ('prepare','controls') and result.get('pass') is not True:
            raise RuntimeError(f'{stage} did not produce passing evidence')
        if stage=='infer' and result.get('status') in (None,'running','infrastructure-failed'):
            raise RuntimeError('Inference infrastructure failure: '+str(result.get('error') or result.get('patch_collection_error')))
        step.update(state='done',artifact=str(artifact),ended=now(),wall_seconds=process['wall_seconds'])
        write_json(state_path(root,state['arm'],state['instance_id']),state)
        return artifact
    except Exception as error:
        step.update(state='failed',ended=now(),error=str(error));write_json(state_path(root,state['arm'],state['instance_id']),state)
        raise


def evaluate_issue(root,plan,arm,iid,active):
    state=read(state_path(root,arm,iid),fresh_state(arm,iid))
    previous=read(root/'prepared'/iid/'receipt.json')
    receipt=previous if images_valid(previous) else None
    if receipt is None:
        for stage in ('prepare','controls'):
            if state['stages'].get(stage,{}).get('state')=='done':
                state['stages'][stage]['state']='invalidated-images'
    receipt_path=None
    try:
        if receipt is None:
            receipt_path=run_stage(root,plan,state,'prepare',lambda d:[sys.executable,ROOT/'scripts/run_role_batch.py','_prepare','--experiment',root,'--instance-id',iid,'--directory',d], 'receipt.json',active)
            receipt=read(receipt_path);write_json(root/'prepared'/iid/'receipt.json',receipt)
        else:
            write_json(state_path(root,arm,iid),state)
        # Per-arm controls are cached only inside this state, for these immutable images.
        run_stage(root,plan,state,'controls',lambda d:[sys.executable,ROOT/'scripts/run_role_batch.py','_grade','--experiment',root,'--instance-id',iid,'--directory',d,'--arm',arm], 'result.json',active)
        public=state_path(root,arm,iid).parent/'public-task.json';write_json(public,receipt['task'])
        def infer_command(d):
            if not images_valid(receipt):raise RuntimeError('Prepared image identity changed before inference')
            write_json(d/'runtime-receipt.json',receipt)
            return [sys.executable,ROOT/'scripts/run_role_episode.py','--config',root/f'assets/{arm}.json','--task',public,
                '--system-template',root/'assets/base_system_prompt.txt','--tokenizer-json',root/'assets/tokenizer.json',
                '--openhands-checkout',plan['checkout'],'--runtime-image',receipt['runtime_image'],'--output',d/'episode','--execute']
        infer_path=run_stage(root,plan,state,'infer',infer_command,'episode/result.json',active)
        inference=read(infer_path)
        def grade_command(d):
            if not images_valid(receipt):raise RuntimeError('Prepared image identity changed before grading')
            write_json(d/'grading-receipt.json',receipt)
            return [sys.executable,ROOT/'scripts/run_role_batch.py','_grade','--experiment',root,'--instance-id',iid,'--directory',d,'--prediction',infer_path,'--arm',arm]
        grade_path=run_stage(root,plan,state,'grade',grade_command,'result.json',active)
        verdict=read(grade_path)['status']
        protocol_ok=inference.get('handoffs')==1 and inference.get('status') in {'agent-finished','turn-limit','stuck-in-loop'}
        state['status']=verdict if protocol_ok else 'protocol-failed'
        state['result']={'status':state['status'],'grading_status':verdict,'protocol_ok':protocol_ok,
            **{k:inference.get(k,0) for k in ('handoffs','turns','prompt_tokens','completion_tokens')},
            'parameter_repair_count':sum(len(e.get('parameter_tag_repairs',[])) for e in inference.get('events',[])),
            'agent_stop':inference.get('status'),'loop_detection':inference.get('loop_detection'), 'finished':now()}
    except Exception as error:
        controls=state['stages'].get('controls',{})
        evidence=read(Path(controls['directory'])/'result.json',{}) if controls.get('directory') else {}
        invalid=controls.get('state')=='failed' and evidence.get('status')=='control-invalid'
        state['status']='control-invalid' if invalid else 'infrastructure-failed'
        state['result']={'status':state['status'],'error':evidence.get('error',str(error)) if invalid else str(error),'finished':now()}
    finally:
        write_json(state_path(root,arm,iid),state)
        active('cleanup',state_path(root,arm,iid).parent/'cleanup.json')
        if receipt is None and state['stages'].get('prepare',{}).get('directory'):
            receipt=read(Path(state['stages']['prepare']['directory'])/'receipt.json')
        try:write_json(state_path(root,arm,iid).parent/'cleanup.json',cleanup(receipt))
        except Exception as error:write_json(state_path(root,arm,iid).parent/'cleanup-error.json',{'error':str(error)})
    return state


def run(root,arm,max_issues=None,retry_infra=False,ids=None):
    from src.evaluation.role_smoke import validate_run_inputs
    from types import SimpleNamespace
    root=Path(root).resolve();plan=load_plan(root)
    cohort=[t['instance_id'] for t in plan['cohort']['tasks']]
    ids=ids or cohort
    if len(set(ids))!=len(ids) or set(ids)-set(cohort):raise ValueError('Run IDs must be a unique subset of the frozen cohort')
    with lock(root):
        if (root/'STOP').exists():raise RuntimeError('STOP requested; remove STOP explicitly before resuming')
        for path in (root/'episodes').glob('*/*/state.json'):
            for step in read(path,{}).get('stages',{}).values():
                if step.get('state')=='running':
                    process=read(Path(step['directory'])/'process/process.json',{})
                    if pid_alive(process.get('pid')):raise RuntimeError(f'Orphan worker PID {process["pid"]} still alive; inspect before resuming')
        config=read(root/f'assets/{arm}.json')
        stop=threading.Event()
        def heartbeat():
            while not stop.is_set():
                write_json(root/'heartbeat.json',{'pid':os.getpid(),'time':now(),'unix':time.time(),'arm':arm})
                stop.wait(15)
        thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
        driver={'status':'running','arm':arm,'pid':os.getpid(),'started':now(),'stage':None,'instance_id':None}
        write_json(root/'driver.json',driver)
        count,consecutive=0,0
        try:
            for iid in ids:
                state=read(state_path(root,arm,iid),fresh_state(arm,iid))
                if state['status'] in TERMINAL and not (retry_infra and state['status']=='infrastructure-failed'):continue
                if (root/'STOP').exists():driver['status']='stopped';driver['reason']='STOP file';break
                if shutil.disk_usage(root).free/1024**3<plan['min_free_gib']:
                    driver['status']='blocked';driver['reason']='Disk below frozen free-space floor';break
                # Model may have failed between issues; halt rather than manufacturing 230 failures.
                validate_run_inputs(SimpleNamespace(system_template=root/'assets/base_system_prompt.txt',openhands_checkout=Path(plan['checkout'])),config)
                driver.update(instance_id=iid,stage='starting');write_json(root/'driver.json',driver)
                print(now(),arm,iid,'START',flush=True)
                def active(stage,path):
                    driver.update(stage=stage,stage_started=now(),log=str(path));write_json(root/'driver.json',driver)
                    print(now(),arm,iid,stage,'log:',path,flush=True)
                finished=evaluate_issue(root,plan,arm,iid,active)
                count+=1;consecutive=consecutive+1 if finished['status']=='infrastructure-failed' else 0
                print(now(),arm,iid,finished['status'],flush=True)
                status(root,persist=True)
                if consecutive>=3:driver.update(status='blocked',reason='Three consecutive infrastructure failures; inspect logs');break
                if max_issues and count>=max_issues:driver.update(status='stopped',reason='Invocation issue limit');break
            else:driver['status']='finished'
        except Exception as error:
            driver.update(status='blocked',reason=f'{type(error).__name__}: {error}')
            raise
        finally:
            driver['ended']=now();write_json(root/'driver.json',driver);stop.set();thread.join(timeout=2)
            session=root/'sessions'/(driver['started'].replace(':','-')+'-'+arm+'.json')
            driver['wall_seconds']=(datetime.fromisoformat(driver['ended'])-datetime.fromisoformat(driver['started'])).total_seconds()
            write_json(session,driver)
            status(root,persist=True)
        return driver


# Only the audited first-pass implementation may be upgraded across these changes.
# Any different inference/runtime/parser code still requires a fresh model run.
LEGACY_CONTROL_SOURCES={
    'src/evaluation/role_batch.py':'44f5024b03b096dadff82283bb3ef30d4fdeab35fbe05cd109e003517a03c980',
    'src/evaluation/role_smoke.py':'6fec7393087fc289b3735fda17d3cbdff84d55b44bc8628ac04369de1dc40b45',
    'scripts/run_role_batch.py':'ef98a2efbd270117ce59939666cfe3b510346be5fce1992474a6950a318ce7e5',
}


def fork_controls(source,target,arm='R3'):
    """Re-audit existing reports into a new experiment; no builds or model calls.

    Copies raw evidence unchanged, records derived classifications separately,
    and preserves successful inference for infrastructure-only retries.
    """
    import tempfile
    from src.evaluation.role_smoke import CONTROL_POLICY,check_report,ControlValidationError
    source,target=Path(source).resolve(),Path(target).resolve()
    if target.exists():raise FileExistsError('Preserve the target experiment; use a fresh directory')
    if target.is_relative_to(source):raise ValueError('Target must be outside the source experiment')
    with lock(source):
        plan=load_plan(source,verify=False)
        if sha256(source/'plan.json')!=(source/'plan.sha256').read_text().strip():raise ValueError('Source plan changed')
        for name,expected in plan['asset_hashes'].items():
            if sha256(source/name)!=expected:raise ValueError(f'Source asset changed: {name}')
        for name,expected in plan['sources_sha256'].items():
            current=sha256(ROOT/name)
            if current!=expected and LEGACY_CONTROL_SOURCES.get(name)!=expected:
                raise ValueError(f'Cannot reuse inference after changing {name}')
        for path in (source/'episodes').glob('*/*/state.json'):
            for step in read(path,{}).get('stages',{}).values():
                if step.get('state')=='running':raise RuntimeError('Source has unfinished stages; finish or investigate them before forking')
        rows={r['instance_id']:r for line in (source/'assets/dataset.jsonl').read_text().splitlines() if line.strip() for r in [json.loads(line)]}
        target.parent.mkdir(parents=True,exist_ok=True)
        staging=Path(tempfile.mkdtemp(prefix='.strict-controls-',dir=target.parent))
        audit=[]
        try:
            shutil.copytree(source/'assets',staging/'assets',symlinks=True)
            if (source/'prepared').exists():shutil.copytree(source/'prepared',staging/'prepared',symlinks=True)
            else:(staging/'prepared').mkdir()
            (staging/'episodes').mkdir()
            if (source/'episodes'/arm).exists():shutil.copytree(source/'episodes'/arm,staging/'episodes'/arm,symlinks=True)
            for task in plan['cohort']['tasks']:
                iid=task['instance_id'];old=read(state_path(source,arm,iid))
                if old is None:continue
                state=json.loads(json.dumps(old))
                state['reused_from']={'experiment':str(source),'state_sha256':sha256(state_path(source,arm,iid)),
                                      'original_status':old['status'],'original_sources_sha256':plan['sources_sha256']}
                def relative_directory(value):
                    marker='/'+source.name+'/'
                    if marker not in value:raise ValueError('Unknown source stage directory layout')
                    suffix=Path(value.split(marker,1)[1])
                    if suffix.is_absolute() or '..' in suffix.parts:raise ValueError('Unsafe source path')
                    return suffix
                for stage in state.get('stages',{}).values():
                    for key in ('directory','artifact'):
                        if stage.get(key):stage[key]=str(target/relative_directory(stage[key]))
                control=old.get('stages',{}).get('controls',{})
                entry={'instance_id':iid,'original_status':old['status'],'control_policy':CONTROL_POLICY,'reports':[]}
                verdict=None
                if control.get('directory'):
                    directory=source/relative_directory(control['directory'])
                    try:
                        for label,expected in (('reference',True),('unrelated',False)):
                            reports=list(directory.glob(f'{label}/logs/run_evaluation/*/*/*/report.json'))
                            if len(reports)!=1:raise FileNotFoundError(f'Missing {label} report')
                            report=reports[0]
                            entry['reports'].append({'name':label,'source':str(report),'sha256':sha256(report)})
                            check_report(read(report)[iid],rows[iid],expected)
                        verdict='passed'
                    except ControlValidationError as error:
                        verdict='control-invalid';entry['error']=str(error)
                    except (FileNotFoundError,KeyError,ValueError) as error:
                        verdict='missing-control-evidence';entry['error']=str(error)
                entry['verdict']=verdict or 'not-run'
                if verdict=='passed':
                    # A separate derived artifact makes the upgraded cache explicit;
                    # original report/result files remain byte-for-byte copies.
                    derived=Path('episodes')/arm/iid/'strict-control-audit.json'
                    write_json(staging/derived,{'pass':True,**entry})
                    state['stages']['controls'].update(state='done',artifact=str(target/derived),control_policy=CONTROL_POLICY)
                elif verdict=='control-invalid':
                    state['status']='control-invalid'
                    state['result']={**old.get('result',{}),'status':'control-invalid','control_error':entry['error']}
                    state['stages']['controls']['state']='failed'
                elif (old['status'] in TERMINAL and old['status'] not in {'infrastructure-failed','control-invalid'}
                      or old.get('stages',{}).get('infer',{}).get('state')=='done'):
                    # Re-running controls in a rebuilt image cannot retroactively
                    # establish eligibility of an old, unverified model episode.
                    state['status']='control-invalid'
                    state['result']={**old.get('result',{}),'status':'control-invalid','control_error':'Missing strict control evidence'}
                    if state['stages'].get('controls'):state['stages']['controls']['state']='missing-evidence'
                entry['status']=state['status'];audit.append(entry)
                write_json(state_path(staging,arm,iid),state)
            new=json.loads(json.dumps(plan))
            new.update(schema='role-batch-v2',control_policy=CONTROL_POLICY,created=now(),
                sources_sha256={name:sha256(ROOT/name) for name in SOURCES},
                parent_experiment={'path':str(source),'plan_sha256':sha256(source/'plan.json'),
                                   'mode':'strict-control-reaudit; completed model inference reused unchanged'})
            write_json(staging/'plan.json',new)
            (staging/'plan.sha256').write_text(sha256(staging/'plan.json')+'\n')
            write_json(staging/'control-migration.json',{'source':str(source),'arm':arm,'control_policy':CONTROL_POLICY,
                                                       'model_requests':0,'builds':0,'records':audit})
            staging.rename(target)
        finally:
            if staging.exists():shutil.rmtree(staging)
    return status(target,persist=True)
