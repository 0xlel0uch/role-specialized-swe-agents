#!/usr/bin/env bash
# One-time setup on a Delta LOGIN node (needs internet; compute nodes may not have it).
#   cp scripts/delta/delta.env.example scripts/delta/delta.env   # then edit it
#   bash scripts/delta/setup_delta.sh
# Creates the venv, downloads the pinned model and SFT data, runs the role split, and
# dry-runs both R5 configs on CPU. Safe to rerun: finished steps are skipped.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source scripts/delta/delta.env
case "$DELTA_ACCOUNT$WORK_ROOT" in *CHANGE_ME*) echo "Edit scripts/delta/delta.env first." >&2; exit 1;; esac

MODEL_REPO=Qwen/Qwen2.5-Coder-7B-Instruct
MODEL_REV=c03e6d358207e414f1eca0bb1891e29f1db0e242
SFT_REPO=SWE-Gym/OpenHands-SFT-Trajectories
SFT_REV=4aaa5a4a4b5861f4799d2336908760c190ac3b17

mkdir -p "$WORK_ROOT"/{data,models,adapters,hf_cache} logs runs
export HF_HOME="$WORK_ROOT/hf_cache"
# Repo-relative paths in the configs (data/, models/, adapters/) point at WORK_ROOT.
for d in data models adapters; do
  if [ ! -e "$d" ]; then ln -s "$WORK_ROOT/$d" "$d"; fi
done

echo "== Python env"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
if [ ! -x "$WORK_ROOT/venv/bin/python" ]; then
  uv venv "$WORK_ROOT/venv" --python 3.12
fi
uv pip install --python "$WORK_ROOT/venv/bin/python" -r scripts/delta/requirements-delta.txt
PY="$WORK_ROOT/venv/bin/python"

echo "== Model $MODEL_REPO @ ${MODEL_REV:0:8}"
if [ ! -f models/Qwen2.5-Coder-7B-Instruct/config.json ]; then
  "$WORK_ROOT/venv/bin/huggingface-cli" download "$MODEL_REPO" --revision "$MODEL_REV" \
    --local-dir models/Qwen2.5-Coder-7B-Instruct
fi

echo "== SFT trajectories $SFT_REPO @ ${SFT_REV:0:8}"
if [ ! -f data/openhands_sft.jsonl ]; then
  "$PY" - "$SFT_REPO" "$SFT_REV" <<'PYEOF'
import sys
from datasets import load_dataset
ds = load_dataset(sys.argv[1], split="train.success.oss", revision=sys.argv[2])
assert len(ds) == 491, f"expected 491 rows, got {len(ds)}"
ds.to_json("data/openhands_sft.jsonl")
print(f"wrote data/openhands_sft.jsonl ({len(ds)} rows)")
PYEOF
fi

echo "== Role split"
if [ ! -f data/role_split_v1.jsonl ]; then
  "$PY" -m src.data.role_split --trajectories data/openhands_sft.jsonl --source success \
    --out data/role_split_v1 | tee logs/role_split_v1.summary.txt
else
  echo "data/role_split_v1.jsonl exists; not regenerating (delete it to redo)."
  cat logs/role_split_v1.summary.txt 2>/dev/null || true
fi

echo "== CPU dry run of both R5 configs"
for role in navigator coder; do
  "$PY" scripts/delta/make_run_config.py "configs/lora/r5-$role-qlora-7b.yaml" \
    --run-tag dryrun --out "runs/dryrun/r5-$role.yaml"
  "$PY" scripts/train_lora.py --config "runs/dryrun/r5-$role.yaml" --dry-run | tail -5
done

echo
echo "Setup done. Before submitting:"
echo "  1. Read logs/role_split_v1.summary.txt (rows kept, drop reasons)."
echo "  2. Spot-check splits: data/role_split_v1.stats.jsonl"
echo "  3. bash scripts/delta/submit_r5.sh"
