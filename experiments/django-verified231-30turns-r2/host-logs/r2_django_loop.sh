#!/usr/bin/env bash
# Unattended R2 for django-verified231-30turns-r2. Not frozen experiment source.
# Prepare/infer/grade/evict one issue at a time. Do not abort the loop on a single failure.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$HOME/work/hf_cache"
export WORK="$HOME/work"
export GPU_DOLLARS_PER_HOUR=1.212
REPO="$HOME/role-specialized-swe-agents"
PYTHON="$WORK/venv-vllm/bin/python"
CYCLE="$WORK/r2_django_cycle.py"
SERVE="$WORK/serve_r2.sh"
EXPERIMENT="$REPO/experiments/django-verified231-30turns-r2"
LOG=/tmp/django-r2.log
cd "$REPO"

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }

r2_ready() {
  curl -sf --max-time 5 -H "Authorization: Bearer local-only-key" \
    http://127.0.0.1:8000/v1/models 2>/dev/null \
    | python3 -c 'import sys,json; ids=[x["id"] for x in json.load(sys.stdin).get("data",[])]; print("yes" if "qwen25-coder-7b-r2" in ids else "no")' \
    2>/dev/null || echo no
}

port_busy() {
  ss -ltn 2>/dev/null | grep -qE "127.0.0.1:$1 |0.0.0.0:$1 |\\*:$1 "
}

stop_vllm() {
  local pid
  pid=$(pgrep -f "$WORK/venv-vllm/bin/vllm serve " | head -n1 || true)
  if [ -n "${pid:-}" ]; then
    log "Stopping vLLM pid $pid"
    kill "$pid" 2>/dev/null || true
    sleep 2
    pkill -P "$pid" 2>/dev/null || true
    for _ in $(seq 1 60); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 2
    done
    if kill -0 "$pid" 2>/dev/null; then
      log "vLLM did not exit; SIGKILL"
      kill -9 "$pid" 2>/dev/null || true
      pkill -9 -P "$pid" 2>/dev/null || true
    fi
  fi
  for _ in $(seq 1 40); do
    port_busy 8000 || port_busy 8001 || port_busy 8002 || break
    sleep 1
  done
  sleep 3
}

start_vllm() {
  if [ "$(r2_ready)" = "yes" ]; then
    log "vLLM already serving qwen25-coder-7b-r2"
    return 0
  fi
  local attempt
  for attempt in 1 2 3; do
    stop_vllm
    if port_busy 8000; then
      log "port 8000 still busy on attempt $attempt"
      sleep 5
      continue
    fi
    log "Starting vLLM R2 (attempt $attempt)"
    nohup env VLLM_PORT=8000 bash "$SERVE" >>/tmp/vllm-R2.log 2>&1 &
    local i
    for i in $(seq 1 180); do
      if [ "$(r2_ready)" = "yes" ]; then
        log "vLLM ready: qwen25-coder-7b-r2"
        return 0
      fi
      sleep 5
    done
  done
  log "vLLM R2 failed to become ready on :8000"
  tail -40 /tmp/vllm-R2.log || true
  return 1
}

run_one() {
  local iid="$1"
  log "RUN R2 $iid"
  if ! "$PYTHON" "$CYCLE" run --arm R2 --ids "$iid"; then
    log "RUN_FAILED R2 $iid (python exit)"
    return 1
  fi
  return 0
}

log "=== R2 loop start ==="
"$PYTHON" "$CYCLE" status || true
"$PYTHON" "$CYCLE" reclaim || true

if ! start_vllm; then
  log "cannot start vLLM; exiting"
  exit 1
fi

failures=0
while true; do
  if [ -f "$EXPERIMENT/STOP" ]; then
    log "STOP file present; exiting"
    break
  fi
  next=$("$PYTHON" "$CYCLE" next) || { log "next-phase failed"; sleep 30; continue; }
  log "$next"
  phase=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["phase"])' <<<"$next")
  mapfile -t ids < <(python3 -c 'import json,sys; print("\n".join(json.load(sys.stdin)["task_ids"]))' <<<"$next")
  if [ "$phase" = "DONE" ]; then
    log "R2 complete"
    break
  fi
  if [ "${#ids[@]}" -eq 0 ]; then
    log "empty task list; sleeping"
    sleep 30
    continue
  fi
  if ! start_vllm; then
    failures=$((failures + 1))
    sleep $((failures < 10 ? failures * 15 : 150))
    continue
  fi
  failures=0
  for iid in "${ids[@]}"; do
    if [ -f "$EXPERIMENT/STOP" ]; then
      break 2
    fi
    if ! run_one "$iid"; then
      failures=$((failures + 1))
    fi
    log "EVICT $iid"
    "$PYTHON" "$CYCLE" evict --ids "$iid" || log "EVICT_FAILED $iid"
    "$PYTHON" "$CYCLE" status || true
    df -h / | tail -1 || true
  done
  "$PYTHON" "$CYCLE" reclaim || true
done
log "=== R2 loop end ==="
# Watchdog also stops the instance. This is a second path for a fresh start of this script.
if grep -q "R2 complete" "$LOG" 2>/dev/null || [ -f "$EXPERIMENT/STOP" ]; then
  log "R2 finished; stopping instance (EC2 Stop, not Terminate)"
  sudo shutdown -h now
fi
