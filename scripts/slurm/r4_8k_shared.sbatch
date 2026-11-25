#!/usr/bin/env bash
#SBATCH --job-name=r4-8k-shared
#SBATCH --account=bjop-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --signal=TERM@300
#SBATCH --output=outputs/r4-8k-shared-%j.log
# Full 8K R4 on one A40. Separate from canonical 32K adapters/R4-shared.
# 8K smoke estimated ~4.5h; 24h leaves queue/resume margin.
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

CONFIG="${R4_8K_CONFIG:-configs/lora/R4-shared-8k.yaml}"
DATA="${R4_8K_DATA:-data/role_split_v3_8k/train.shared.jsonl}"
STATE="adapters/R4-shared-8k/train_state.json"
# Leave ~1h to checkpoint before the 24h cap.
WALL="${R4_8K_MAX_WALL_SECONDS:-82800}"

echo "host=$(hostname) job=${SLURM_JOB_ID:-} cuda=${CUDA_VISIBLE_DEVICES:-} root=$ROOT gpu:"
nvidia-smi -L || true
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true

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
  cat "$STATE"
fi
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv || true
