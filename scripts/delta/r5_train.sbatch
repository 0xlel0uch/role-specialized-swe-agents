#!/bin/bash
# R5: two adapters (navigator, coder) as a 2-task array, one GPU each, run in parallel.
# Submit with scripts/delta/submit_r5.sh (it passes --account and --partition).
#SBATCH --job-name=r5-qlora
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=closest
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-1
#SBATCH --no-requeue
#SBATCH --output=logs/r5-%A_%a.out
set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
# shellcheck disable=SC1091
source scripts/delta/delta.env
PY="$WORK_ROOT/venv/bin/python"
ROLES=(navigator coder)
ROLE="${ROLES[$SLURM_ARRAY_TASK_ID]}"
TAG="${SLURM_ARRAY_JOB_ID}"
RUN_DIR="runs/r5-${ROLE}-${TAG}"
mkdir -p "$RUN_DIR"

export HF_HOME="$WORK_ROOT/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" PYTHONUNBUFFERED=1

# Provenance: code version, environment, hardware.
{
  echo "role=$ROLE job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} node=$(hostname) start=$(date -Is)"
  echo "partition=${SLURM_JOB_PARTITION:-?} account=${SLURM_JOB_ACCOUNT:-?}"
  echo "git=$(git rev-parse HEAD) branch=$(git rev-parse --abbrev-ref HEAD)"
  echo "dirty_files=$(git status --porcelain | grep -cv '^??' || true)"
} | tee "$RUN_DIR/provenance.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee -a "$RUN_DIR/provenance.txt"
"$PY" -c "import importlib.metadata as m; print('\n'.join(sorted(f'{d.name}=={d.version}' for d in m.distributions())))" \
  > "$RUN_DIR/packages.txt"

"$PY" scripts/delta/make_run_config.py "configs/lora/r5-${ROLE}-qlora-7b.yaml" \
  --run-tag "$TAG" --out "$RUN_DIR/config.yaml" | tee -a "$RUN_DIR/provenance.txt"

srun "$PY" -u scripts/train_lora.py \
  --config "$RUN_DIR/config.yaml" \
  --run-optimizer \
  --local-model-path models/Qwen2.5-Coder-7B-Instruct

echo "end=$(date -Is)" | tee -a "$RUN_DIR/provenance.txt"
