#!/usr/bin/env bash
# Stop (not Terminate) the EC2 box after the live R2 loop exits cleanly.
# Covers the already-running loop, which will not re-exec r2_django_loop.sh.
set -uo pipefail
WATCH_LOG=/tmp/r2-autostop.log
LOOP_LOG=/tmp/django-r2.log
EXPERIMENT="${EXPERIMENT:-$HOME/role-specialized-swe-agents/experiments/django-verified231-30turns-r2}"
PATTERN="bash /home/ubuntu/work/r2_django_loop.sh"

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }

{
  log "autostop watcher start; waiting for $PATTERN to exit"
  while pgrep -f "$PATTERN" >/dev/null; do
    sleep 60
  done
  log "r2_django_loop.sh is no longer running"

  if grep -q "R2 complete" "$LOOP_LOG" 2>/dev/null; then
    reason=complete
  elif [ -f "$EXPERIMENT/STOP" ] || grep -q "STOP file present" "$LOOP_LOG" 2>/dev/null; then
    reason=stop-file
  else
    log "loop exited without DONE/STOP; leaving instance running"
    exit 0
  fi

  log "stopping instance via shutdown -h (EC2 Stop, not Terminate); reason=$reason"
  sleep 5
  sudo shutdown -h now
} >>"$WATCH_LOG" 2>&1
