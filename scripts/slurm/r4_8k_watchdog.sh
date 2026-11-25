#!/usr/bin/env bash
# Submit the next 1h A40 interactive 8K slice when the queue is empty.
# Interactive QOS is one job, so we cannot sbatch --dependency while a slice runs.
set -uo pipefail

ROOT="/work/hdd/bjop/${USER:-smemon1}/role-specialized-swe-agents"
STATE="$ROOT/adapters/R4-shared-8k/train_state.json"
SBATCH="$ROOT/scripts/slurm/r4_8k_interactive.sbatch"
LOGDIR="$ROOT/outputs"
PIDFILE="$LOGDIR/r4-8k-watchdog.pid"
mkdir -p "$LOGDIR"
echo $$ > "$PIDFILE"
MAX_SLICES="${R4_8K_WATCHDOG_MAX:-20}"
SLEEP_SECS="${R4_8K_WATCHDOG_SLEEP:-60}"
submitted=0

complete() {
  python3 - <<'PY'
import json, os, sys
p = os.environ["STATE"]
if not os.path.isfile(p):
    sys.exit(1)
s = json.load(open(p))
sys.exit(0 if s.get("complete") else 1)
PY
}

has_slice() {
  squeue -u "$USER" -h -n r4-8k-int 2>/dev/null | grep -q .
}

export STATE
cd "$ROOT"
echo "$(date -Is) watchdog start pid=$$ max=$MAX_SLICES"
while true; do
  if complete; then
    echo "$(date -Is) complete; exiting"
    exit 0
  fi
  if has_slice; then
    sleep "$SLEEP_SECS"
    continue
  fi
  submitted=$((submitted + 1))
  if (( submitted > MAX_SLICES )); then
    echo "$(date -Is) hit max slices $MAX_SLICES; exiting" >&2
    exit 1
  fi
  echo "$(date -Is) submitting slice $submitted"
  sbatch "$SBATCH" || {
    echo "$(date -Is) sbatch failed; retry in $SLEEP_SECS" >&2
    submitted=$((submitted - 1))
    sleep "$SLEEP_SECS"
    continue
  }
  sleep "$SLEEP_SECS"
done
