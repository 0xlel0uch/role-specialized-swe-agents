#!/usr/bin/env bash
# Exactly three declared Matplotlib issues per arm; does not start/stop GPU instances.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ACTION="${1:-}"
if [ $# -gt 0 ]; then shift; fi
case "$ACTION" in
  prepare|report) export ARM=B0 ;;
  B0|B1) export ARM="$ACTION" ;;
  *) echo "Usage: bash scripts/aws_eval/10_run_pilot.sh prepare|B0|B1|report [--retry-failed|--retry-inference]" >&2; exit 1 ;;
esac
RETRIES=()
for option in "$@"; do
  case "$option" in
    --retry-failed|--retry-inference) RETRIES+=("$option") ;;
    *) echo "Unsupported pilot option: $option" >&2; exit 1 ;;
  esac
done
source "$HERE/env.sh"
export PATH="$HOME/.local/bin:$PATH"
cd "$REPO_ROOT"
PILOT="$REPO_ROOT/experiments/matplotlib-pilot3-30turns-v3"
PYTHON="$WORK/venv-vllm/bin/python"
if [ ! -x "$PYTHON" ] || [ ! -f "$PILOT/experiment.json" ]; then
  echo "Run setup 01/04 and sync the prepared pilot files before using this command." >&2
  exit 1
fi
case "$ACTION" in
  prepare)
    "$PYTHON" scripts/eval_batch.py preflight --experiment "$PILOT" \
      --checkout "$OH_DIR" --timeout "${PILOT_PREP_TIMEOUT:-8100}" --execute
    ;;
  report)
    "$PYTHON" scripts/eval_batch.py report --experiment "$PILOT"
    ;;
  B0|B1)
    if [ -z "$GPU_DOLLARS_PER_HOUR" ]; then
      echo "Set GPU_DOLLARS_PER_HOUR to this instance's hourly rate for reporting." >&2
      exit 1
    fi
    SERVER_PID=$(pgrep -fo '/vllm serve ' || true)
    if [ -z "$SERVER_PID" ]; then
      echo "Start 02_serve_model.sh with ARM=$ARM and wait for the endpoint to become ready." >&2
      exit 1
    fi
    "$PYTHON" scripts/eval_batch.py run --experiment "$PILOT" --checkout "$OH_DIR" \
      --arm "$ARM" --chunk 0 --server-python "$PYTHON" --server-pid "$SERVER_PID" \
      --max-seconds "${PILOT_MAX_SECONDS:-3600}" --max-dollars "${PILOT_MAX_DOLLARS:-2}" \
      --dollars-per-hour "$GPU_DOLLARS_PER_HOUR" --execute "${RETRIES[@]}"
    ;;
esac
