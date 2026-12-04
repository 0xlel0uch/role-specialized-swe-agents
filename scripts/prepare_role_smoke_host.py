"""Prepare the three AWS smoke images once, without starting a model or inference.

Builds official SWE-bench environments, then layers OpenHands on those exact
instance images so repository dependency installation is shared with grading.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.agents.openhands_runtime import PINNED_OPENHANDS, PUBLIC_FIELDS, validate_public_task
from src.evaluation.smoke_support import sha256, write_json
from src.evaluation.role_smoke import PINNED_HARNESS

IDS = ['django__django-15731', 'django__django-15732', 'django__django-15741']
REVISION = 'c104f840cc67f8b6eec6f759ebc8b2693d585d4a'


def select_rows(rows, ids, training):
    if len(ids) != 3 or len(set(ids)) != 3:
        raise ValueError('Exactly three distinct smoke issues required')
    if set(ids) & {r['instance_id'] for r in training}:
        raise ValueError('Smoke issues overlap the role-training trajectory source')
    selected = []
    for instance in ids:
        matches = [row for row in rows if row['instance_id'] == instance]
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one row: {instance}')
        validate_public_task({key: matches[0][key] for key in PUBLIC_FIELDS})
        selected.append(matches[0])
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--openhands-checkout', type=Path, default=ROOT/'replication/OpenHands')
    p.add_argument('--compatibility-tools', type=Path, default=ROOT/'data/aws_role_setup')
    p.add_argument('--training-trajectories', type=Path, default=ROOT/'data/role_split_v3/trajectories.jsonl')
    p.add_argument('--ids', nargs=3, default=IDS)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    if not a.execute:
        print(json.dumps({'execute':False,'issues':a.ids,'dataset_revision':REVISION,
                          'workflow':'official environment/instance images -> OpenHands compatibility layers -> frozen manifest',
                          'starts_model':False},indent=2))
        return 0
    if a.output.exists():
        p.error('Use a new evidence directory; completed Docker images can still be reused')
    a.output = a.output.resolve()
    a.openhands_checkout = a.openhands_checkout.resolve()
    a.compatibility_tools = a.compatibility_tools.resolve()
    a.output.mkdir(parents=True)
    summary = {'pass':False,'dataset_revision':REVISION,'issues':[],'error':None}
    started = time.monotonic()
    client = None
    try:
        # Fail before costly setup if the endpoint is already occupying the GPU.
        try:
            connection = socket.create_connection(('127.0.0.1',8000),timeout=1)
        except OSError:
            pass
        else:
            connection.close()
            raise RuntimeError('Port 8000 is active; stop the model server before image preparation')
        commit = subprocess.check_output(['git','-C',str(a.openhands_checkout),'rev-parse','HEAD'],text=True).strip()
        if commit != PINNED_OPENHANDS:
            raise ValueError('Unexpected OpenHands revision')
        from importlib.metadata import distribution
        provenance = json.loads(distribution('swebench').read_text('direct_url.json') or '{}')
        if provenance.get('vcs_info',{}).get('commit_id') != PINNED_HARNESS:
            raise ValueError('Unexpected SWE-bench harness revision')
        # Verify the reusable compatibility tools against their recorded source snapshot.
        source = json.loads((a.compatibility_tools/'source.json').read_text())
        for name in ('prepare_runtime_image.py','install_openhands_deps.py','patch_runtime_editor.py'):
            if sha256(a.compatibility_tools/name) != source['files_sha256'][name]:
                raise ValueError(f'Compatibility helper changed: {name}')
        summary['compatibility_source'] = source
        from datasets import load_dataset
        dataset_started = time.monotonic()
        rows = list(load_dataset('princeton-nlp/SWE-bench_Verified',split='test',revision=REVISION))
        training = [json.loads(line) for line in a.training_trajectories.read_text().splitlines() if line.strip()]
        selected = select_rows(rows,a.ids,training)
        dataset_path = a.output/'verified-test.jsonl'
        dataset_path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        summary['dataset_seconds'] = time.monotonic()-dataset_started
        sys.path[:0] = [str(a.openhands_checkout),str(a.compatibility_tools)]
        os.environ['OH_RUNTIME_RUNTIME_IMAGE_REPO'] = 'role-specialized/openhands-runtime-litellm1531-v3'
        import docker
        from swebench.harness.docker_build import build_env_images, build_container, setup_logger, close_logger
        from swebench.harness.test_spec import make_test_spec
        from prepare_runtime_image import prepare
        client = docker.from_env(timeout=120)
        specs = [make_test_spec(row) for row in selected]
        # The fork writes detailed image-build logs relative to this directory.
        os.chdir(a.openhands_checkout)
        env_started = time.monotonic()
        _, failed = build_env_images(client,selected,force_rebuild=False,max_workers=1)
        if failed:
            raise RuntimeError(f'Environment builds failed: {failed}')
        summary['shared_environment_seconds'] = time.monotonic()-env_started
        manifest = {'schema':'role-smoke-v1','tasks':[], 'dataset_jsonl':str(dataset_path),
            'dataset_sha256':sha256(dataset_path),'dataset_revision':REVISION,
            'training_sha256':sha256(a.training_trajectories),'training_issue_overlap':[]}
        for spec,row in zip(specs,selected):
            before = time.monotonic()
            issue_dir = a.output/row['instance_id']
            issue_dir.mkdir()
            logger = setup_logger(row['instance_id'],issue_dir/'build-instance.log')
            container = None
            try:
                container = build_container(spec,client,'role-smoke-prepare',logger,nocache=False,force_rebuild=False)
            finally:
                if container is not None:
                    container.remove()
                close_logger(logger)
            instance_seconds = time.monotonic()-before
            runtime_started = time.monotonic()
            runtime_image = prepare(spec.instance_image_key)
            identities = {tag:client.images.get(tag).id for tag in
                (spec.base_image_key,spec.env_image_key,spec.instance_image_key,runtime_image)}
            entry = {'task':{key:row[key] for key in PUBLIC_FIELDS},'runtime_image':runtime_image,
                     'grading_image':spec.instance_image_key}
            manifest['tasks'].append(entry)
            summary['issues'].append({'instance_id':row['instance_id'],'instance_build_seconds':instance_seconds,
                'runtime_build_seconds':time.monotonic()-runtime_started,'images':identities})
            write_json(a.output/'summary.json',summary)
        write_json(a.output/'manifest.json',manifest)
        summary['pass'] = True
    except Exception as error:
        summary['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        summary['total_seconds'] = time.monotonic()-started
        write_json(a.output/'summary.json',summary)
        if client is not None:
            client.close()
    print(f'PREPARATION COMPLETE. Manifest: {a.output / "manifest.json"}')
    print('Model serving and agent inference have not started.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
