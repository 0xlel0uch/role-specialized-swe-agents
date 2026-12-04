"""Scripted real-Docker integration check; never an R3 model score.

Inspects an existing source file, hands off, inserts a harmless comment, checks
Python syntax, and expects the official grader to leave the issue unresolved.
"""
import argparse
import json
from pathlib import Path
import shlex
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.agents.openhands_runtime import OpenHandsExecutor
from src.agents.two_phase import RunSpec, run_episode
from src.agents.smoke import call
from src.data.role_split import DEFAULT_PROTOCOL, load_protocol, numbered_lines
from src.data.role_export import digest
from src.evaluation.role_smoke import validate_manifest, grade
from src.evaluation.smoke_support import sha256, write_json


class RuntimeControlClient:
    def __init__(self, repo_root):
        self.repo_root=repo_root
        self.index=0
        self.last_line=None
    def check_models(self,spec):
        return {'synthetic':True,'no_model_requests':True}
    def complete(self,model,messages,spec):
        path=self.repo_root+'/django/__init__.py'
        index=self.index
        self.index+=1
        if index==0:
            text=call('str_replace_editor',command='view',path=path)
        elif index==1:
            lines=numbered_lines(messages[-1]['content'])
            if not lines:
                raise RuntimeError('Runtime editor did not provide numbered source lines')
            self.last_line=max(lines)
            text=call('handoff_to_coder',handoff=json.dumps({'files':[{
                'path':'django/__init__.py','functions':[], 'line_ranges':[[self.last_line,self.last_line]]}]}))
        elif index==2:
            text=call('str_replace_editor',command='insert',path=path,
                insert_line=str(self.last_line),new_str='\n# Scripted role-controller integration control.\n')
        elif index==3:
            code='import ast,pathlib; ast.parse(pathlib.Path('+repr(path)+').read_text()); print("SYNTAX_CONTROL_PASS")'
            text=call('execute_bash',command='python -c '+shlex.quote(code))
        elif index==4:
            text=call('finish')
        else:
            raise RuntimeError('Unexpected extra scripted turn')
        return text,{'synthetic':True,'model_requests':0}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/evaluation/roles/R3.json'))
    p.add_argument('--system-template',type=Path,default=Path('data/role_split_v3/base_system_prompt.txt'))
    p.add_argument('--tokenizer-json',type=Path,default=Path('data/tokenizers/qwen25-coder-7b-c03e6d/tokenizer.json'))
    p.add_argument('--openhands-checkout',type=Path,default=Path('replication/OpenHands'))
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    manifest=json.loads(a.manifest.read_text());validate_manifest(manifest)
    entry=manifest['tasks'][0]
    if entry['task']['repo']!='django/django':
        p.error('This controlled integration check targets the prepared Django smoke images')
    if not a.execute:
        print(json.dumps({'execute':False,'real_model_evaluated':False,'instance_id':entry['task']['instance_id'],
            'check':'scripted source view, handoff, comment insertion, syntax, official negative grading'}))
        return 0
    if a.output.exists():
        p.error('Preserve existing evidence; use a fresh output directory')
    a.output=a.output.resolve();a.output.mkdir(parents=True)
    summary={'pass':False,'real_model_evaluated':False,'model_requests':0,
             'validation_kind':'scripted-real-Docker-and-official-negative-grading','error':None}
    executor=None
    try:
        config=json.loads(a.config.read_text())
        protocol=load_protocol(DEFAULT_PROTOCOL)
        if config['protocol_sha256']!=digest(protocol) or sha256(a.system_template)!=config['base_system_sha256']:
            raise ValueError('Config/system/protocol mismatch')
        if sha256(manifest['dataset_jsonl'])!=manifest['dataset_sha256']:
            raise ValueError('Grading dataset changed')
        rows=[json.loads(l) for l in Path(manifest['dataset_jsonl']).read_text().splitlines() if l.strip()]
        row=next(r for r in rows if r['instance_id']==entry['task']['instance_id'])
        from tokenizers import Tokenizer
        token=Tokenizer.from_file(str(a.tokenizer_json))
        class Adapter:
            def encode(self,text,add_special_tokens=False):
                return token.encode(text,add_special_tokens=add_special_tokens).ids
        executor=OpenHandsExecutor(a.openhands_checkout,entry['runtime_image'],entry['task'])
        result=run_episode(RunSpec(**config['controller']),protocol,a.system_template.read_text(),
            'Scripted integration control only; make no issue-specific fix.',executor,
            RuntimeControlClient(executor.repo_root),Adapter())
        result['real_model_evaluated']=False
        write_json(a.output/'controller.json',result)
        patch=result.get('git_patch','')
        (a.output/'control.patch').write_text(patch)
        if result['status']!='agent-finished' or result['handoffs']!=1 or result['turns']!=5 or not patch.strip():
            raise RuntimeError('Scripted controller did not complete all five stages with a patch')
        if any(e.get('error') for e in result['events']):
            raise RuntimeError('Scripted tool call was rejected')
        if not any('SYNTAX_CONTROL_PASS' in m['content'] for m in result['messages'] if m['role']=='user'):
            raise RuntimeError('Syntax validation did not complete')
        executor.close();executor=None
        summary['grading']=grade(row,patch,a.output/'grade',model='controller-runtime-control',expected=False)
        summary['pass']=True
    except Exception as error:
        summary['error']=f'{type(error).__name__}: {error}'
    finally:
        if executor is not None:
            executor.close()
        write_json(a.output/'summary.json',summary)
    print(json.dumps(summary,indent=2))
    return 0 if summary['pass'] else 1


if __name__=='__main__':
    raise SystemExit(main())
