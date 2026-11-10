#!/usr/bin/env bash
# GPU entrypoint: QLoRA train, then Stop this EC2 instance.
#
# On the instance (after rsync):
#   ./scripts/train_lora_gpu.sh
#   ./scripts/train_lora_gpu.sh configs/lora/shared-qlora-7b-smoke.yaml
#
# Skip the Stop (debug / not on AWS):
#   RUN_AND_STOP_NO_STOP=1 ./scripts/train_lora_gpu.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CONFIG="${1:-configs/lora/shared-qlora-7b.yaml}"
if [[ $# -gt 0 ]]; then
  shift
fi
MODEL="${LOCAL_MODEL_PATH:-models/Qwen2.5-Coder-7B-Instruct}"
LOG="${TRAIN_LOG:-/tmp/lora-train.log}"

if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PYTHON="${ROOT}/.venv/bin/python"
else
  PYTHON="${PYTHON:-python3}"
fi

mkdir -p "$(dirname "$LOG")"
echo "train_lora_gpu: config=${CONFIG} model=${MODEL} log=${LOG}"

# Pipeline so the log survives after SSH drops. pipefail keeps the train exit code.
"${ROOT}/scripts/run_and_stop.sh" -- \
  "${PYTHON}" -u "${ROOT}/scripts/train_lora.py" \
    --config "${CONFIG}" \
    --run-optimizer \
    --local-model-path "${MODEL}" \
    "$@" 2>&1 | tee -a "${LOG}"
