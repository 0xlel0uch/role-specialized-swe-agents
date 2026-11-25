"""Delta training smoke: isolated short/median/long benchmarks for R4 and both R5 jobs."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.smoke_support import run_logged, write_json

JOBS = ['R4-shared', 'R5-navigator', 'R5-coder']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local-model-path', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--jobs', choices=JOBS, nargs='+', default=JOBS)
    p.add_argument('--microbatches', type=int, default=10)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--max-seq-len', type=int, default=None,
                   help='Trial window length for a memory smoke. Does not rewrite frozen 32K manifests.')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.microbatches < 10 or len(set(a.jobs)) != len(a.jobs):
        p.error('At least 10 microbatches and distinct jobs required')
    if not a.execute:
        print(json.dumps({'execute':False,'jobs':a.jobs,'microbatches':a.microbatches,
                          'selection':'shortest/median/longest real-tokenizer windows',
                          'requires':'CUDA allocation, local pinned backbone/tokenizer, canonical role data, training dependencies'}, indent=2))
        return 0
    if a.output.exists():
        p.error('Use a new output directory')
    if a.worker:
        if len(a.jobs) != 1:
            p.error('A worker runs one isolated job')
        from src.training.role_smoke import train_smoke
        try:
            report = train_smoke(Path('configs/lora')/(a.jobs[0]+'.yaml'), a.local_model_path, a.output, a.microbatches,
                                max_seq_len=a.max_seq_len)
        except Exception as error:
            write_json(a.output/'summary.json', {'pass':False,'error':f'{type(error).__name__}: {error}'})
            raise
        return 0 if report['pass'] else 1
    a.output.mkdir(parents=True)
    results = []
    for job in a.jobs:
        command = [sys.executable, Path(__file__).resolve(), '--execute','--worker','--jobs',job,
                   '--local-model-path',a.local_model_path.resolve(), '--output',(a.output/job).resolve(),
                   '--microbatches',str(a.microbatches)]
        if a.max_seq_len is not None:
            command.extend(['--max-seq-len', str(a.max_seq_len)])
        process = run_logged(command,a.output/(job+'-launcher'), timeout=14400)
        summary_path = a.output/job/'summary.json'
        report = json.loads(summary_path.read_text()) if summary_path.is_file() else {'pass':False,'error':'Worker failed without summary'}
        results.append({'job':job,'process':process,**report})
        write_json(a.output/'summary.json', {'pass':False,'jobs':results})
        if process['returncode'] or not report['pass']:
            break
    passed = len(results)==len(a.jobs) and all(r['pass'] and not r['process']['returncode'] for r in results)
    write_json(a.output/'summary.json', {'pass':passed,'jobs':results,
        'next':'Start final training from original backbone into fresh output directories; never continue smoke weights.'})
    print(json.dumps({'pass':passed,'summary':str(a.output/'summary.json')}))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
