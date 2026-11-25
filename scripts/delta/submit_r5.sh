#!/usr/bin/env bash
# Submit the R5 array job. Run from anywhere on a Delta login node.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source scripts/delta/delta.env
case "$DELTA_ACCOUNT$WORK_ROOT" in *CHANGE_ME*) echo "Edit scripts/delta/delta.env first." >&2; exit 1;; esac
for f in data/role_split_v1.jsonl models/Qwen2.5-Coder-7B-Instruct/config.json "$WORK_ROOT/venv/bin/python"; do
  [ -e "$f" ] || { echo "missing $f: run scripts/delta/setup_delta.sh first" >&2; exit 1; }
done
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "Uncommitted changes to tracked files. Commit them first so the run records the exact code." >&2
  exit 1
fi
mkdir -p logs runs
sbatch --account="$DELTA_ACCOUNT" --partition="$DELTA_PARTITION" scripts/delta/r5_train.sbatch
echo "Watch:  squeue -u \$USER     Logs: logs/r5-<jobid>_0.out (navigator), _1.out (coder)"
