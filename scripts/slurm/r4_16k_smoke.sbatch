#!/usr/bin/env bash
#SBATCH --job-name=r4-16k-smoke
#SBATCH --account=bjop-delta-gpu
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/r4-16k-smoke-%j.log
# A40 memory smoke at 16K windows. Does not rewrite frozen 32K data or resume R4.
# Submit from anywhere; this script cds to the repo that contains it.
set -euo pipefail

# Slurm copies this script to /var/spool; BASH_SOURCE is not the repo.
if [[ -f "${SLURM_SUBMIT_DIR:-}/scripts/slurm/delta_env.sh" ]]; then
  ROOT="$(cd "$SLURM_SUBMIT_DIR" && pwd)"
else
  ROOT="/work/hdd/bjop/${USER:-smemon1}/role-specialized-swe-agents"
fi
cd "$ROOT"
mkdir -p "$ROOT/outputs"
# shellcheck source=scripts/slurm/delta_env.sh
source "$ROOT/scripts/slurm/delta_env.sh"

echo "host=$(hostname) job=${SLURM_JOB_ID:-} cuda=${CUDA_VISIBLE_DEVICES:-} root=$ROOT gpu:"
nvidia-smi -L || true
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true

[[ -x "$DELTA_PYTHON" ]] || { echo "missing $DELTA_PYTHON" >&2; exit 1; }
[[ -f "$LOCAL_MODEL_PATH/config.json" ]] || { echo "missing $LOCAL_MODEL_PATH" >&2; exit 1; }
[[ -f "$R4_DATA" ]] || { echo "missing $R4_DATA" >&2; exit 1; }

OUT="$ROOT/outputs/delta-r4-16k-smoke-${SLURM_JOB_ID}"
"$DELTA_PYTHON" -u scripts/smoke_role_training.py \
  --local-model-path "$LOCAL_MODEL_PATH" \
  --jobs R4-shared \
  --max-seq-len 16384 \
  --output "$OUT" \
  --execute

echo "smoke finished: $OUT/summary.json"
cat "$OUT/summary.json"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv || true
