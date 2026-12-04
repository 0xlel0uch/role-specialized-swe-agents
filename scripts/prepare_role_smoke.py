"""Freeze three public tasks and existing image names from a local SWE-bench export."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agents.openhands_runtime import PUBLIC_FIELDS, validate_public_task
from src.evaluation.smoke_support import sha256, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-jsonl', required=True, type=Path, help='Local full SWE-bench rows; remains private to grading')
    p.add_argument('--images', required=True, type=Path, help='JSON keyed by instance_id with runtime_image and grading_image')
    p.add_argument('--training-trajectories', required=True, type=Path, help='Canonical trajectories.jsonl, for issue-overlap check')
    p.add_argument('--ids', nargs=3, required=True)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    if a.output.exists() or len(set(a.ids)) != 3:
        p.error('Use a new output directory and exactly three distinct issues')
    rows = {r['instance_id']: r for line in a.dataset_jsonl.read_text().splitlines() if line.strip() for r in [json.loads(line)]}
    training_ids = {json.loads(line)['instance_id'] for line in a.training_trajectories.read_text().splitlines() if line.strip()}
    if training_ids.intersection(a.ids):
        p.error('Smoke issues overlap role-training source issues; select different issues')
    images = json.loads(a.images.read_text())
    tasks = []
    for instance in a.ids:
        row = rows[instance]
        public = {k: row[k] for k in PUBLIC_FIELDS}
        validate_public_task(public)
        for key in ('runtime_image', 'grading_image'):
            if not isinstance(images[instance][key], str) or not images[instance][key]:
                p.error('Both image names are required for each issue')
        tasks.append({'task': public, **{k: images[instance][k] for k in ('runtime_image', 'grading_image')}})
    a.output.mkdir(parents=True)
    write_json(a.output / 'manifest.json', {'schema': 'role-smoke-v1', 'tasks': tasks,
        'dataset_jsonl': str(a.dataset_jsonl.resolve()), 'dataset_sha256': sha256(a.dataset_jsonl),
        'training_sha256': sha256(a.training_trajectories), 'training_issue_overlap': [],
        'images_sha256': sha256(a.images)})
    print(a.output / 'manifest.json')


if __name__ == '__main__':
    main()
