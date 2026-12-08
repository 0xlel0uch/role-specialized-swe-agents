#!/usr/bin/env bash
#SBATCH --job-name=role-training-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=role-training-smoke-%j.log
# Supply your Delta account/partition with sbatch --account=... --partition=...
# Run sbatch from the repository root after activating the training environment.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
: "${LOCAL_MODEL_PATH:?Set the local pinned model snapshot path}"
: "${DELTA_PYTHON:?Set the absolute training-environment Python path}"
"$DELTA_PYTHON" -u scripts/smoke_role_training.py \
  --local-model-path "$LOCAL_MODEL_PATH" \
  --output "outputs/delta-role-smoke-${SLURM_JOB_ID}" --execute
