#!/usr/bin/env bash
# Read-only status for teammates already connected to the AWS host.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
ARM="${1:-R3}"
EXPERIMENT="${ROLE_EXPERIMENT:-$ROOT/experiments/django230-roles-30turns-v1}"
echo '== Driver process'
pgrep -af '[r]un_role_batch.py run' || true
echo '== Model / GPU / disk'
curl --max-time 5 -sf -H "Authorization: Bearer ${VLLM_API_KEY:-local-only-key}" \
  http://127.0.0.1:8000/v1/models || true
echo
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader || true
df -h / | tail -1
echo '== Progress / rates / heartbeat'
python3 scripts/run_role_batch.py status --experiment "$EXPERIMENT"
echo '== Latest orchestration activity'
tail -n 15 "$EXPERIMENT/logs/$ARM-driver.log" 2>/dev/null || true
echo '== Active stage output'
python3 - "$EXPERIMENT/driver.json" <<'PY'
from collections import deque
import json,sys
from pathlib import Path
path=Path(sys.argv[1])
if path.exists():
    driver=json.loads(path.read_text())
    log=Path(driver.get('log') or '/nonexistent')
    print(str(log))
    if log.is_file():
        with log.open(errors='replace') as handle:
            print(''.join(deque(handle,maxlen=20)))
PY
