#!/usr/bin/env python3
"""CLI for shared LoRA/QLoRA SFT. Default is --dry-run safe.

Examples (CPU, no weights):
    python scripts/train_lora.py --config configs/lora/shared-qlora-7b.yaml --dry-run

A real 7B QLoRA run is an approved GPU host: AWS via ``scripts/train_lora_gpu.sh``
(Stop on EXIT) or Delta via ``scripts/slurm/r4_shared.sbatch``. This script will
not download the backbone unless you pass --allow-download.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.train import main


if __name__ == "__main__":
    raise SystemExit(main())
