"""Three-issue live smoke gates. Gold data is used only by the official grader."""
import json
from pathlib import Path
import subprocess
import sys
import time

from src.agents.openhands_runtime import PINNED_OPENHANDS, validate_public_task
from src.agents.two_phase import OpenAIClient, RunSpec
from src.evaluation.smoke_support import run_logged, sample_gpu, sha256, write_json

PINNED_HARNESS = 'e440817248cf29bee71ca9ab3c3a762177ab8f7c'
CONTROL_POLICY = 'strict-negative-p2p-v1'


class ControlValidationError(RuntimeError):
    """A completed control report does not validate the test environment."""


UNRELATED_PATCH = ('diff --git a/.role_smoke_control b/.role_smoke_control\n'
                   'new file mode 100644\n--- /dev/null\n+++ b/.role_smoke_control\n'
                   '@@ -0,0 +1 @@\n+Unrelated harness negative control.\n')


def validate_run_inputs(args, config):
    import os
    from src.agents.artifacts import validate_adapters
    from src.data.role_split import DEFAULT_PROTOCOL, load_protocol
    from src.data.role_export import digest
    spec = RunSpec(**config['controller'])
    if digest(load_protocol(DEFAULT_PROTOCOL)) != config['protocol_sha256']:
        raise ValueError('Role protocol changed since the run was frozen')
    if sha256(args.system_template) != config['base_system_sha256']:
        raise ValueError('System template differs from the frozen protocol')
    commit = subprocess.check_output(['git','-C',str(args.openhands_checkout),'rev-parse','HEAD'], text=True).strip()
    if commit != PINNED_OPENHANDS:
        raise ValueError('OpenHands checkout differs from the pinned revision')
    artifacts = validate_adapters(spec, config)
    catalog = OpenAIClient(config['base_url'], os.environ.get('VLLM_API_KEY','local-only-key')).check_models(spec)
    return {'adapter_artifacts':artifacts,'model_catalog':catalog,'openhands_commit':commit}


def validate_manifest(manifest):
    if manifest.get('schema') != 'role-smoke-v1' or len(manifest.get('tasks', [])) != 3:
        raise ValueError('Expected a frozen three-issue role-smoke-v1 manifest')
    ids = []
    for entry in manifest['tasks']:
        validate_public_task(entry['task'])
        ids.append(entry['task']['instance_id'])
        if not entry.get('runtime_image') or not entry.get('grading_image'):
            raise ValueError('Prepared runtime and grading images are required')
    if len(set(ids)) != 3 or manifest.get('training_issue_overlap') != []:
        raise ValueError('Issues must be distinct and checked for training overlap')
    return ids


def test_ids(row, key):
    value = row[key]
    value = json.loads(value) if isinstance(value, str) else value
    if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
        raise ValueError('Invalid expected test IDs')
    return set(value)


def check_report(detail, row, expected=None):
    error_type = ControlValidationError if expected is not None else RuntimeError
    if detail.get('patch_successfully_applied') is not True:
        raise error_type('Grader did not apply the patch')
    if not isinstance(detail.get('resolved'), bool):
        raise error_type('Missing boolean resolution verdict')
    for group in ('FAIL_TO_PASS', 'PASS_TO_PASS'):
        status = detail.get('tests_status', {}).get(group, {})
        success, failure = set(status.get('success', [])), set(status.get('failure', []))
        required = test_ids(row, group)
        if group == 'FAIL_TO_PASS' and not required:
            raise error_type('Positive control needs nonempty FAIL_TO_PASS tests')
        if not required.issubset(success | failure) or success & failure:
            raise error_type(f'Missing or contradictory {group} test results')
        if expected is True and (required - success):
            raise error_type(f'Reference patch failed {group}')
        if expected is False and group == 'PASS_TO_PASS' and (required - success):
            raise error_type('Negative control failed PASS_TO_PASS; test environment is control-invalid')
    if expected is not None and detail['resolved'] != expected:
        raise error_type(f'Expected resolved={expected}, got {detail["resolved"]}')
    return detail['resolved']


def image_id(name):
    return subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', name], text=True).strip()


def preflight_images(entries, rows):
    from importlib.metadata import distribution
    provenance = json.loads(distribution('swebench').read_text('direct_url.json') or '{}')
    if provenance.get('vcs_info', {}).get('commit_id') != PINNED_HARNESS:
        raise ValueError('Use the SWE-bench fork pinned by OpenHands poetry.lock')
    from swebench.harness.test_spec import make_test_spec
    images = {}
    for entry in entries:
        spec = make_test_spec(rows[entry['task']['instance_id']])
        if entry['grading_image'] != spec.instance_image_key:
            raise ValueError(f'Grading image must match official key {spec.instance_image_key}')
        for name in (entry['runtime_image'], spec.instance_image_key, spec.env_image_key, spec.base_image_key):
            images[name] = image_id(name)
    return images


def grade(row, patch, directory, model='role-smoke', expected=None):
    """Run the official pinned harness on one local row in a fresh log directory."""
    directory.mkdir(parents=True, exist_ok=False)
    dataset = directory / 'dataset.jsonl'
    dataset.write_text(json.dumps(row) + '\n')
    prediction = directory / 'prediction.jsonl'
    prediction.write_text(json.dumps({'instance_id': row['instance_id'], 'model_patch': patch,
                                      'model_name_or_path': model}) + '\n')
    command = [sys.executable, '-m', 'swebench.harness.run_evaluation',
               '--dataset_name', dataset, '--predictions_path', prediction, '--instance_ids', row['instance_id'],
               '--max_workers', '1', '--timeout', '1800', '--cache_level', 'instance', '--run_id', 'smoke']
    process = run_logged(command, directory / 'process', cwd=directory, timeout=2400)
    if process['returncode'] or process['timed_out']:
        raise RuntimeError(f'Harness process failed: {directory}')
    report = directory / 'logs/run_evaluation/smoke' / model / row['instance_id'] / 'report.json'
    if not report.is_file():
        raise RuntimeError(f'Harness produced no per-issue report: {directory}')
    detail = json.loads(report.read_text())[row['instance_id']]
    resolved = check_report(detail, row, expected)
    return {'status': 'resolved' if resolved else 'unresolved', 'wall_seconds': process['wall_seconds'],
            'report': str(report), 'expected_resolved': expected, 'control_policy': CONTROL_POLICY}


def context_probe(config, tokenizer, directory):
    import os
    spec = RunSpec(**config['controller'])
    client = OpenAIClient(config['base_url'], os.environ.get('VLLM_API_KEY', 'local-only-key'))
    catalog = client.check_models(spec)
    budget = spec.max_context_tokens - spec.max_output_tokens
    low, high = 1, budget
    while low < high:
        middle = (low + high + 1) // 2
        messages = [{'role': 'system', 'content': 'This is a context capacity probe. Reply OK only.'},
                    {'role': 'user', 'content': 'padding ' * middle + '\nReply OK.'}]
        # Leave room for chat-template formatting differences.
        if sum(len(tokenizer.encode(m['content']).ids) + 12 for m in messages) <= budget - 128:
            low = middle
        else:
            high = middle - 1
    messages = [{'role': 'system', 'content': 'This is a context capacity probe. Reply OK only.'},
                {'role': 'user', 'content': 'padding ' * low + '\nReply OK.'}]
    write_json(directory / 'request.json', messages)
    records = []
    for name in sorted({spec.navigator_model, spec.coder_model}):
        start = time.monotonic()
        content, usage = client.complete(name, messages, spec)
        prompt = usage.get('prompt_tokens', 0)
        if not content or prompt < .9 * budget or prompt + spec.max_output_tokens > spec.max_context_tokens:
            raise RuntimeError('Context probe failed to exercise the intended prompt budget')
        records.append({'model': name, 'usage': usage, 'response': content, 'wall_seconds': time.monotonic()-start})
    result = {'catalog': catalog, 'requests': records, 'pass': True,
              'scope': 'near-limit prefill with the configured output allowance; response may stop early'}
    write_json(directory / 'result.json', result)
    return result


def run_smoke(args):
    root = Path(__file__).resolve().parents[2]
    manifest = json.loads(args.manifest.read_text())
    ids = validate_manifest(manifest)
    dataset = Path(manifest['dataset_jsonl'])
    if sha256(dataset) != manifest['dataset_sha256']:
        raise ValueError('Private dataset changed after smoke selection')
    rows = {r['instance_id']: r for line in dataset.read_text().splitlines() if line.strip() for r in [json.loads(line)]}
    for entry in manifest['tasks']:
        if any(rows[entry['task']['instance_id']][key] != value for key, value in entry['task'].items()):
            raise ValueError('Public task differs from grading dataset')
    if not args.execute:
        print(json.dumps({'execute': False, 'issues': ids, 'controls': 'reference + unrelated on each issue',
                          'requires': 'existing endpoint, prepared runtime/base/env/grading images, pinned OpenHands Poetry environment'}, indent=2))
        return 0
    if args.output.exists():
        raise FileExistsError('Use a new output directory to preserve evidence')
    args.output.mkdir(parents=True)
    summary = {'pass': False, 'status': 'running', 'failure_reasons': [],
               'issues': [], 'controls': [], 'errors': [], 'config_sha256': sha256(args.config),
               'tokenizer_sha256': sha256(args.tokenizer_json), 'manifest_sha256': sha256(args.manifest)}
    summary['sources_sha256'] = {name: sha256(root/name) for name in (
        'src/agents/two_phase.py', 'src/agents/openhands_runtime.py',
        'src/data/role_split.py', 'src/evaluation/role_smoke.py', 'scripts/run_role_episode.py')}
    write_json(args.output / 'manifest.json', manifest)
    config = json.loads(args.config.read_text())
    write_json(args.output / 'config.json', config)
    try:
        start = time.monotonic()
        summary['run_preflight'] = validate_run_inputs(args, config)
        summary['images'] = preflight_images(manifest['tasks'], rows)
        summary['preflight_seconds'] = time.monotonic()-start
        # Controls are isolated grader runs. Neither reference patch nor test_patch enters episode task JSON.
        for instance in ids:
            row = rows[instance]
            for label, patch, expected in [('reference', row['patch'], True), ('unrelated', UNRELATED_PATCH, False)]:
                print(f'Grading {label} control: {instance}', flush=True)
                result = grade(row, patch, args.output / 'controls' / instance / label, expected=expected)
                summary['controls'].append({'instance_id': instance, 'control': label, **result})
                write_json(args.output / 'summary.json', summary)
        from tokenizers import Tokenizer
        print('Controls passed. Running near-limit context probe.', flush=True)
        with sample_gpu(args.output/'context-probe/gpu.jsonl'):
            summary['context_probe'] = context_probe(config, Tokenizer.from_file(str(args.tokenizer_json)), args.output/'context-probe')
        for entry in manifest['tasks']:
            instance = entry['task']['instance_id']
            print(f'Running agent episode: {instance}', flush=True)
            issue_dir = args.output / 'episodes' / instance
            write_json(issue_dir / 'public-task.json', entry['task'])
            command = [sys.executable, root/'scripts/run_role_episode.py', '--config', args.output/'config.json',
                       '--task', issue_dir/'public-task.json', '--system-template', args.system_template.resolve(),
                       '--tokenizer-json', args.tokenizer_json.resolve(), '--openhands-checkout', args.openhands_checkout.resolve(),
                       '--runtime-image', entry['runtime_image'], '--output', issue_dir/'infer', '--execute']
            process = run_logged(command, issue_dir/'launcher', cwd=root, timeout=7200)
            result = json.loads((issue_dir/'infer/result.json').read_text())
            record = {'instance_id': instance, 'inference_process': process,
                      **{key: result.get(key) for key in ('status','handoffs','turns','prompt_tokens','completion_tokens','wall_seconds')}}
            record['parameter_repair_policy'] = result.get('parameter_repair_policy')
            record['loop_detection'] = result.get('loop_detection')
            record['parameter_repair_count'] = sum(len(e.get('parameter_tag_repairs', [])) for e in result.get('events', []))
            record['controller_error_count'] = sum(bool(e.get('error')) for e in result.get('events', []))
            record['runtime_setup_and_process_overhead_seconds'] = max(0, process['wall_seconds'] - (result.get('wall_seconds') or 0))
            patch = result.get('git_patch', '')
            record['grading'] = grade(rows[instance], patch, issue_dir/'grade') if patch.strip() else {'status':'empty-patch', 'wall_seconds':0}
            # Fail closed on model/runtime/controller failures, even when a leftover patch can be graded.
            record['controller_pass'] = (result.get('handoffs') == 1 and
                result.get('status') in {'agent-finished', 'turn-limit', 'stuck-in-loop'} and
                bool(patch.strip()) and not process['timed_out'] and process['returncode'] in (0, 1))
            if not record['controller_pass']:
                summary['failure_reasons'].append(
                    f'{instance}: status={result.get("status")}, handoffs={result.get("handoffs")}, '
                    f'nonempty_patch={bool(patch.strip())}, launcher_exit={process["returncode"]}')
            summary['issues'].append(record)
            print(f'{instance}: {result.get("status")}; handoffs={result.get("handoffs")}; grading={record["grading"]["status"]}', flush=True)
            write_json(args.output/'summary.json', summary)
        summary['images_unchanged'] = all(image_id(name) == identity for name, identity in summary['images'].items())
        if not summary['images_unchanged']:
            summary['failure_reasons'].append('Prepared image identities changed')
        summary['pass'] = len(summary['issues']) == 3 and all(r['controller_pass'] for r in summary['issues']) and summary['images_unchanged']
    except Exception as error:
        summary['errors'].append(f'{type(error).__name__}: {error}')
    finally:
        summary['status'] = 'passed' if summary['pass'] else 'failed'
        write_json(args.output/'summary.json', summary)
    print(json.dumps({'pass':summary['pass'], 'summary':str(args.output/'summary.json'),
                      'errors':summary['errors'], 'failure_reasons':summary['failure_reasons']}, indent=2))
    return 0 if summary['pass'] else 1
