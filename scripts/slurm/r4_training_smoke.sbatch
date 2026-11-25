#!/usr/bin/env bash
#SBATCH --job-name=r4-train-smoke
#SBATCH --account=bjop-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/r4-train-smoke-%j.log
# One A40, 10 microbatches on shortest/median/longest 32K windows.
# Submit from the repository root. Do not resume full R4 from this adapter.
set -euo pipefail

ROOT="$(cd "${SLURM_SUBMIT_DIR:-.}" && pwd)"
cd "$ROOT"
mkdir -p outputs
# shellcheck source=scripts/slurm/delta_env.sh
source "$ROOT/scripts/slurm/delta_env.sh"

echo "host=$(hostname) job=${SLURM_JOB_ID:-} cuda=${CUDA_VISIBLE_DEVICES:-} gpu:"
nvidia-smi -L || true
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true

[[ -x "$DELTA_PYTHON" ]] || { echo "missing $DELTA_PYTHON" >&2; exit 1; }
[[ -f "$LOCAL_MODEL_PATH/config.json" ]] || { echo "missing $LOCAL_MODEL_PATH" >&2; exit 1; }
[[ -f "$R4_DATA" ]] || { echo "missing $R4_DATA" >&2; exit 1; }

OUT="outputs/delta-r4-smoke-${SLURM_JOB_ID}"
"$DELTA_PYTHON" -u scripts/smoke_role_training.py \
  --local-model-path "$LOCAL_MODEL_PATH" \
  --jobs R4-shared \
  --output "$OUT" \
  --execute

echo "smoke finished: $OUT/summary.json"
cat "$OUT/summary.json"
