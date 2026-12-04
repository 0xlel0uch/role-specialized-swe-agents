#!/usr/bin/env bash
# Start this foreground wrapper in tmux; SSH disconnect does not stop the session.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="${HF_HOME:-$HOME/work/hf_cache}"
ARM="${1:-R3}"
if [[ $# -gt 0 ]]; then shift; fi
EXPERIMENT="${ROLE_EXPERIMENT:-$ROOT/experiments/django230-roles-30turns-v1}"
OH_PYTHON="$(cd "$ROOT/replication/OpenHands" && poetry env info --executable)"
mkdir -p "$EXPERIMENT/logs"
exec "$OH_PYTHON" -u "$ROOT/scripts/run_role_batch.py" run \
  --experiment "$EXPERIMENT" --arm "$ARM" --execute "$@" \
  >> "$EXPERIMENT/logs/$ARM-driver.log" 2>&1
