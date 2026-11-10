#!/usr/bin/env bash
# Run a command, then Stop this EC2 instance (not Terminate — EBS disk is kept).
#
# Always wrap GPU jobs with this. R2 sat idle ~5h after finishing because the
# train process had no shutdown hook.
#
# Safety:
#   - Does not shut down unless EC2 instance metadata is reachable (or ASSUME_EC2=1).
#   - --no-stop / RUN_AND_STOP_NO_STOP=1 skips the stop (laptop, debug).
#   - Default 60s delay so you can still scp artifacts; override with --delay.
#
# Usage:
#   scripts/run_and_stop.sh -- python -u scripts/train_lora.py ...
#   scripts/run_and_stop.sh --no-stop -- pytest
set -u

NO_STOP="${RUN_AND_STOP_NO_STOP:-0}"
DELAY="${STOP_DELAY_SECONDS:-60}"
STOP_COMMAND="${STOP_COMMAND:-sudo shutdown -h now}"
JOB_RC=0

usage() {
  cat <<'EOF'
Usage: run_and_stop.sh [--no-stop] [--delay SECONDS] -- COMMAND [ARGS...]

Runs COMMAND, then Stop-shutdowns this EC2 instance (EBS kept). Skips the
stop if --no-stop is set or if this host is not EC2.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-stop) NO_STOP=1; shift ;;
    --delay)
      DELAY="${2:?--delay needs seconds}"
      shift 2
      ;;
    -h|--help) usage; exit 0 ;;
    --) shift; break ;;
    *) break ;;
  esac
done

if [[ $# -eq 0 ]]; then
  usage
  exit 2
fi

looks_like_ec2() {
  if [[ "${ASSUME_EC2:-0}" == "1" ]]; then
    return 0
  fi
  local token="" iid=""
  token="$(curl -fsS -m 2 -X PUT "http://169.254.169.254/latest/api/token" \
    -H "X-aws-ec2-metadata-token-ttl-seconds: 60" 2>/dev/null || true)"
  if [[ -n "$token" ]]; then
    iid="$(curl -fsS -m 2 -H "X-aws-ec2-metadata-token: $token" \
      "http://169.254.169.254/latest/meta-data/instance-id" 2>/dev/null || true)"
  else
    iid="$(curl -fsS -m 2 "http://169.254.169.254/latest/meta-data/instance-id" 2>/dev/null || true)"
  fi
  [[ "$iid" == i-* ]]
}

stop_if_needed() {
  if [[ "$NO_STOP" == "1" ]]; then
    echo "run_and_stop: skipping instance stop (--no-stop)"
    return 0
  fi
  if ! looks_like_ec2; then
    echo "run_and_stop: not an EC2 host; refusing to shutdown this machine" >&2
    return 0
  fi
  echo "run_and_stop: job exit=${JOB_RC}; Stop (not Terminate) in ${DELAY}s — Ctrl-C to abort"
  sleep "$DELAY"
  echo "run_and_stop: ${STOP_COMMAND}"
  eval "${STOP_COMMAND}"
}

trap stop_if_needed EXIT

set +e
"$@"
JOB_RC=$?
set -e
exit "${JOB_RC}"
