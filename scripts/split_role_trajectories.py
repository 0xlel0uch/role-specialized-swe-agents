"""Canonical offline R4/R5 export; no GPU, weights, or evaluation inputs."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.role_export import export_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('data/openhands_sft.jsonl'))
    parser.add_argument('--tasks', type=Path, default=Path('data/swe_gym_task_metadata.jsonl'))
    parser.add_argument('--output', type=Path, default=Path('data/role_split_v3'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--validation-fraction', type=float, default=0.0,
                        help='Optional issue-grouped holdout; default 0 trains on all retained trajectories')
    parser.add_argument('--max-seq-len', type=int, default=32768)
    parser.add_argument('--overlap-tokens', type=int, default=1024)
    args = parser.parse_args()
    print(json.dumps(export_dataset(args.input, args.tasks, args.output, seed=args.seed,
                                    validation_fraction=args.validation_fraction,
                                    max_seq_len=args.max_seq_len, overlap_tokens=args.overlap_tokens), indent=2))


if __name__ == '__main__':
    main()
