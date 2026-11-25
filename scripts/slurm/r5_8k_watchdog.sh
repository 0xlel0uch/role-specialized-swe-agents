#!/usr/bin/env bash
# Submit 1h A40 interactive 8K R5 slices: navigator first, then coder.
# Interactive QOS is one job, so we cannot sbatch --dependency while a slice runs.
set -uo pipefail

ROOT="/work/hdd/bjop/${USER:-smemon1}/role-specialized-swe-agents"
SBATCH="$ROOT/scripts/slurm/r5_8k_interactive.sbatch"
LOGDIR="$ROOT/outputs"
PIDFILE="$LOGDIR/r5-8k-watchdog.pid"
mkdir -p "$LOGDIR"
echo $$ > "$PIDFILE"
MAX_SLICES="${R5_8K_WATCHDOG_MAX:-30}"
SLEEP_SECS="${R5_8K_WATCHDOG_SLEEP:-60}"
submitted=0

complete() {
  STATE="$1" python3 - <<'PY'
import json, os, sys
p = os.environ["STATE"]
if not os.path.isfile(p):
    sys.exit(1)
s = json.load(open(p))
sys.exit(0 if s.get("complete") else 1)
PY
}

has_slice() {
  squeue -u "$USER" -h -n r5-navigator-8k-int,r5-coder-8k-int,r5-8k-int 2>/dev/null | grep -q .
}

state_for() {
  echo "$ROOT/adapters/R5-$1-8k/train_state.json"
}

cd "$ROOT"
echo "$(date -Is) watchdog start pid=$$ max=$MAX_SLICES"
while true; do
  if complete "$(state_for navigator)" && complete "$(state_for coder)"; then
    echo "$(date -Is) navigator and coder complete; exiting"
    exit 0
  fi
  if has_slice; then
    sleep "$SLEEP_SECS"
    continue
  fi
  if complete "$(state_for navigator)"; then
    ROLE=coder
  else
    ROLE=navigator
  fi
  submitted=$((submitted + 1))
  if (( submitted > MAX_SLICES )); then
    echo "$(date -Is) hit max slices $MAX_SLICES; exiting" >&2
    exit 1
  fi
  echo "$(date -Is) submitting $ROLE slice $submitted"
  sbatch --job-name="r5-${ROLE}-8k-int" --export=ALL,R5_ROLE="$ROLE" "$SBATCH" || {
    echo "$(date -Is) sbatch failed; retry in $SLEEP_SECS" >&2
    submitted=$((submitted - 1))
    sleep "$SLEEP_SECS"
    continue
  }
  sleep "$SLEEP_SECS"
done
