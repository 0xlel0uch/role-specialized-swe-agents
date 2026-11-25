#!/usr/bin/env bash
#SBATCH --job-name=r5-8k-int
#SBATCH --account=bjop-delta-gpu
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --signal=TERM@180
#SBATCH --output=outputs/r5-8k-int-%j.log
# One A40-hour slice of 8K R5. Set R5_ROLE=navigator|coder.
# Resumes adapters/R5-${R5_ROLE}-8k. Not 32K R5. Not Anya's role_split_v1 jobs.
set -euo pipefail
trap '' TERM

if [[ -f "${SLURM_SUBMIT_DIR:-}/scripts/slurm/delta_env.sh" ]]; then
  ROOT="$(cd "$SLURM_SUBMIT_DIR" && pwd)"
else
  ROOT="/work/hdd/bjop/${USER:-smemon1}/role-specialized-swe-agents"
fi
cd "$ROOT"
mkdir -p "$ROOT/outputs"
# shellcheck source=scripts/slurm/delta_env.sh
source "$ROOT/scripts/slurm/delta_env.sh"

ROLE="${R5_ROLE:?set R5_ROLE=navigator or coder}"
case "$ROLE" in
  navigator|coder) ;;
  *) echo "R5_ROLE must be navigator or coder, got $ROLE" >&2; exit 1 ;;
esac

CONFIG="${R5_8K_CONFIG:-configs/lora/R5-${ROLE}-8k.yaml}"
DATA="${R5_8K_DATA:-data/role_split_v3_8k/train.${ROLE}.jsonl}"
STATE="adapters/R5-${ROLE}-8k/train_state.json"
WALL="${R5_8K_MAX_WALL_SECONDS:-3000}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "host=$(hostname) job=${SLURM_JOB_ID:-} role=$ROLE cuda=${CUDA_VISIBLE_DEVICES:-} root=$ROOT gpu:"
nvidia-smi -L || true
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
echo "PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF"
if [[ -f "$STATE" ]]; then
  echo "resume_state:"
  python3 -c "import json; s=json.load(open('$STATE')); print({k:s[k] for k in s if k!='order'})"
fi

[[ -x "$DELTA_PYTHON" ]] || { echo "missing $DELTA_PYTHON" >&2; exit 1; }
[[ -f "$LOCAL_MODEL_PATH/config.json" ]] || { echo "missing $LOCAL_MODEL_PATH" >&2; exit 1; }
[[ -f "$DATA" ]] || { echo "missing $DATA" >&2; exit 1; }
[[ -f "$CONFIG" ]] || { echo "missing $CONFIG" >&2; exit 1; }

"$DELTA_PYTHON" -u scripts/train_lora.py \
  --config "$CONFIG" \
  --run-optimizer \
  --resume \
  --max-wall-seconds "$WALL" \
  --local-model-path "$LOCAL_MODEL_PATH"

if [[ -f "$STATE" ]]; then
  echo "train_state:"
  python3 -c "import json; s=json.load(open('$STATE')); print({k:s[k] for k in s if k!='order'})"
fi
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv || true
