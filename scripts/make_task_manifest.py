"""Freeze the evaluation task manifest: N SWE-bench Verified issues chosen with a fixed seed.

Every arm (B0-B6) is evaluated on exactly this list. Run once, commit the outputs, never
regenerate. Run it inside the fork's poetry env, which has `datasets`:

    cd external/OpenHands
    poetry run python ../../scripts/make_task_manifest.py --n 100 --seed 10423 \
        --out ../../experiments/manifests/verified_100
"""

from __future__ import annotations

import argparse
import json
import os
import random

from datasets import load_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=10423)
    ap.add_argument("--out", default="experiments/manifests/verified_100")
    args = ap.parse_args()

    ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
    ids = sorted(ds["instance_id"])  # sort first so the sample doesn't depend on dataset row order
    chosen = sorted(random.Random(args.seed).sample(ids, args.n))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".txt", "w") as f:
        f.write("\n".join(chosen) + "\n")
    # Drop-in for the fork's evaluation/swe_bench/config.toml filter.
    with open(args.out + ".toml", "w") as f:
        f.write("selected_ids = " + json.dumps(chosen) + "\n")

    repos: dict[str, int] = {}
    for iid in chosen:
        repo = iid.rsplit("-", 1)[0]
        repos[repo] = repos.get(repo, 0) + 1
    print(f"{len(chosen)} of {len(ids)} Verified issues, seed {args.seed}")
    for repo, count in sorted(repos.items(), key=lambda kv: -kv[1]):
        print(f"  {count:3d}  {repo}")
    print(f"wrote {args.out}.txt and {args.out}.toml")


if __name__ == "__main__":
    main()
