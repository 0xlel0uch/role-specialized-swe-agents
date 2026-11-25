#!/usr/bin/env bash
#SBATCH --job-name=r4-shared
#SBATCH --account=bjop-delta-gpu
#SBATCH --partition=gpuH200x8-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --signal=TERM@180
#SBATCH --output=outputs/r4-shared-%j.log
# One H200-hour slice of canonical R4 (max_steps=519, seq 32K).
# Resumes adapters/R4-shared/train_state.json. Never resume smoke weights.
# Interactive QOS allows one job; resubmit this script until train_state.complete.
set -euo pipefail
# Let Python handle SIGTERM (checkpoint). Do not kill the shell first.
trap '' TERM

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

# Leave ~15 minutes to finish one 32K forward + checkpoint before the 1h cap.
WALL="${R4_MAX_WALL_SECONDS:-2700}"

"$DELTA_PYTHON" -u scripts/train_lora.py \
  --config "$R4_CONFIG" \
  --run-optimizer \
  --resume \
  --max-wall-seconds "$WALL" \
  --local-model-path "$LOCAL_MODEL_PATH"

STATE="adapters/R4-shared/train_state.json"
if [[ -f "$STATE" ]]; then
  echo "train_state:"
  cat "$STATE"
fi
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv || true
