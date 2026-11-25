#!/usr/bin/env python3
"""Write a concrete training config from an R5 template for one run.

Sets max_steps to one pass over the rows the config's `roles` select (batch size 1),
gives the adapter a run-specific output directory, and records the data file's SHA-256.

    python scripts/delta/make_run_config.py configs/lora/r5-coder-qlora-7b.yaml \
        --run-tag 12345 --out runs/r5-coder-12345/config.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml


def count_rows(data_path: Path, roles: list[str]) -> int:
    n = 0
    with data_path.open() as f:
        for line in f:
            if line.strip() and (not roles or json.loads(line).get("role") in roles):
                n += 1
    return n


def build(template: Path, run_tag: str, root: Path) -> dict:
    raw = yaml.safe_load(template.read_text())
    data_path = root / raw["data_path"]
    if not data_path.exists():
        raise SystemExit(f"data file not found: {data_path}. Run scripts/delta/setup_delta.sh first.")
    roles = list(raw.get("roles") or [])
    n = count_rows(data_path, roles)
    if n == 0:
        raise SystemExit(f"no rows with roles {roles} in {data_path}")
    batch = int(raw.get("batch_size") or 1)
    raw["max_steps"] = -(-n // batch)
    raw["output_dir"] = f"{raw['output_dir']}-{run_tag}"
    raw["data_rows"] = n
    raw["data_sha256"] = hashlib.sha256(data_path.read_bytes()).hexdigest()
    raw["template"] = str(template)
    return raw


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("template", type=Path)
    ap.add_argument("--run-tag", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path("."), help="repo root (data_path is relative to it)")
    args = ap.parse_args(argv)
    raw = build(args.template, args.run_tag, args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(yaml.safe_dump(raw, sort_keys=False))
    print(f"{raw['experiment_id']}: {raw['data_rows']} rows -> max_steps={raw['max_steps']}, "
          f"output_dir={raw['output_dir']}, data sha256 {raw['data_sha256'][:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
