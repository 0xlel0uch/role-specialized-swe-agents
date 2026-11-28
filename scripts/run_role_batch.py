"""Initialize, run, stop or inspect the frozen 230-issue role evaluation."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evaluation.role_batch import initialize,status,run,prepare_worker,grade_worker,load_plan,fork_controls
from src.evaluation.smoke_support import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    default=Path('experiments/django230-roles-30turns-v1')
    for name in ('init','run','status','stop','fork-controls','_prepare','_grade'):
        cmd=sub.add_parser(name)
        cmd.add_argument('--experiment',type=Path,default=default)
        if name=='fork-controls':
            cmd.add_argument('--source-experiment',type=Path,required=True)
            cmd.add_argument('--arm',choices=('R3','R4','R5'),default='R3')
        if name=='init':
            cmd.add_argument('--cohort',type=Path,default=Path('configs/evaluation/roles/django230.json'))
            cmd.add_argument('--dataset-jsonl',type=Path,required=True)
            cmd.add_argument('--training-trajectories',type=Path,default=Path('data/role_split_v3/trajectories.jsonl'))
            cmd.add_argument('--runtime-control',type=Path,default=Path('outputs/role-runtime-control-01'))
            cmd.add_argument('--openhands-checkout',type=Path,default=Path('replication/OpenHands'))
            cmd.add_argument('--compatibility-tools',type=Path,default=Path('data/aws_role_setup'))
            cmd.add_argument('--min-free-gib',type=float,default=40)
            cmd.add_argument('--hourly-rate',type=float)
        elif name=='run':
            cmd.add_argument('--arm',choices=('R3','R4','R5'),required=True)
            cmd.add_argument('--max-issues',type=int)
            cmd.add_argument('--ids',nargs='+')
            cmd.add_argument('--retry-infra',action='store_true')
            cmd.add_argument('--clear-stop',action='store_true')
            cmd.add_argument('--execute',action='store_true')
        elif name in ('_prepare','_grade'):
            cmd.add_argument('--instance-id',required=True)
            cmd.add_argument('--directory',type=Path,required=True)
            if name=='_grade':
                cmd.add_argument('--prediction',type=Path)
                cmd.add_argument('--arm',choices=('R3','R4','R5'),required=True)
    a=p.parse_args();root=a.experiment.resolve()
    if a.command=='init':
        plan=initialize(root,a.cohort,a.dataset_jsonl,a.training_trajectories,a.runtime_control,a.openhands_checkout,a.compatibility_tools,a.min_free_gib,a.hourly_rate)
        print(json.dumps({'initialized':str(root),'issues':len(plan['cohort']['tasks']),'arms':['R3','R4','R5']}))
    elif a.command=='fork-controls':
        print(json.dumps(fork_controls(a.source_experiment,root,a.arm),indent=2))
    elif a.command=='status':print(json.dumps(status(root),indent=2))
    elif a.command=='stop':
        load_plan(root,verify=False);(root/'STOP').write_text('Stop after the current issue.\n')
        print('Stop requested; current issue will finish first. vLLM and EC2 remain running.')
    elif a.command=='run':
        plan=load_plan(root)
        if a.max_issues is not None and a.max_issues<1:p.error('max-issues must be positive')
        if not a.execute:
            print(json.dumps({'execute':False,'experiment':str(root),'arm':a.arm,'issues':len(a.ids or plan['cohort']['tasks'])}));return 0
        if a.clear_stop and (root/'STOP').exists():(root/'STOP').unlink()
        result=run(root,a.arm,a.max_issues,a.retry_infra,a.ids)
        print(json.dumps(result,indent=2));return 1 if result['status']=='blocked' else 0
    elif a.command=='_prepare':prepare_worker(root,a.instance_id,a.directory.resolve())
    elif a.command=='_grade':grade_worker(root,a.instance_id,a.directory.resolve(),a.prediction,a.arm)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
