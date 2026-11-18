#!/usr/bin/env bash
# Unattended paired B0/B1 for django-verified231-30turns-v3. Not frozen experiment source.
# One issue per run_batch call. Evict after each B1 grade. Do not abort the loop on a single failure.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$HOME/work/hf_cache"
export WORK="$HOME/work"
export GPU_DOLLARS_PER_HOUR=1.212
REPO="$HOME/role-specialized-swe-agents"
PYTHON="$WORK/venv-vllm/bin/python"
CYCLE="$WORK/paired_django_cycle.py"
LOG=/tmp/django-paired.log
cd "$REPO"

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }

served_name() {
  curl -sf --max-time 5 -H "Authorization: Bearer local-only-key" \
    http://127.0.0.1:8000/v1/models 2>/dev/null \
    | python3 -c 'import sys,json; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null || true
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
  local arm="$1"
  local want
  case "$arm" in
    B0) want="qwen25-coder-7b-b0" ;;
    B1) want="swe-gym-7b-b1" ;;
    *) log "bad arm $arm"; return 1 ;;
  esac
  if [ "$(served_name)" = "$want" ]; then
    log "vLLM already serving $want"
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
    log "Starting vLLM $arm (attempt $attempt)"
    nohup env ARM="$arm" VLLM_PORT=8000 bash "$REPO/scripts/aws_eval/02_serve_model.sh" \
      >>"/tmp/vllm-$arm.log" 2>&1 &
    local i
    for i in $(seq 1 180); do
      if [ "$(served_name)" = "$want" ]; then
        log "vLLM ready: $want"
        return 0
      fi
      sleep 5
    done
  done
  log "vLLM $arm failed to become ready on :8000"
  tail -40 "/tmp/vllm-$arm.log" || true
  return 1
}

run_one() {
  local arm="$1"
  local iid="$2"
  log "RUN $arm $iid"
  if ! "$PYTHON" "$CYCLE" run --arm "$arm" --ids "$iid"; then
    log "RUN_FAILED $arm $iid (python exit)"
    return 1
  fi
  return 0
}

log "=== paired loop start ==="
"$PYTHON" "$CYCLE" status || true
"$PYTHON" "$CYCLE" reclaim || true

failures=0
while true; do
  if [ -f "$REPO/experiments/django-verified231-30turns-v3/STOP" ]; then
    log "STOP file present; exiting"
    break
  fi
  next=$("$PYTHON" "$CYCLE" next) || { log "next-phase failed"; sleep 30; continue; }
  log "$next"
  phase=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["phase"])' <<<"$next")
  mapfile -t ids < <(python3 -c 'import json,sys; print("\n".join(json.load(sys.stdin)["task_ids"]))' <<<"$next")
  if [ "$phase" = "DONE" ]; then
    log "Both arms complete"
    break
  fi
  if [ "${#ids[@]}" -eq 0 ]; then
    log "empty task list; sleeping"
    sleep 30
    continue
  fi
  if ! start_vllm "$phase"; then
    failures=$((failures + 1))
    sleep $((failures < 10 ? failures * 15 : 150))
    continue
  fi
  failures=0
  for iid in "${ids[@]}"; do
    if [ -f "$REPO/experiments/django-verified231-30turns-v3/STOP" ]; then
      break 2
    fi
    if ! run_one "$phase" "$iid"; then
      failures=$((failures + 1))
    fi
    if [ "$phase" = "B1" ]; then
      log "EVICT $iid"
      "$PYTHON" "$CYCLE" evict --ids "$iid" || log "EVICT_FAILED $iid"
    else
      docker builder prune -af >/dev/null 2>&1 || true
    fi
    "$PYTHON" "$CYCLE" status || true
    df -h / | tail -1 || true
  done
  "$PYTHON" "$CYCLE" reclaim || true
done
log "=== paired loop end ==="
