"""AWS R3/R4/R5 live three-issue smoke; plan only unless --execute is supplied."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.role_smoke import run_smoke

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--config', type=Path, default=Path('configs/evaluation/roles/R3.json'))
    p.add_argument('--system-template', type=Path, default=Path('data/role_split_v3/base_system_prompt.txt'))
    p.add_argument('--tokenizer-json', type=Path, default=Path('data/tokenizers/qwen25-coder-7b-c03e6d/tokenizer.json'))
    p.add_argument('--openhands-checkout', type=Path, default=Path('replication/OpenHands'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    a.output = a.output.resolve()
    raise SystemExit(run_smoke(a))
