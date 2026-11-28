#!/usr/bin/env bash
# Run from a fresh AWS GPU host after syncing this directory with the project.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"
export PATH="$HOME/.local/bin:$PATH"
export OH_DIR="$ROOT/replication/OpenHands"
export WORK="$HOME/work"
# The reused setup scripts install the serving environment but do not launch vLLM.
bash "$HERE/01_setup_instance.sh"
bash "$HERE/04_setup_openhands.sh"
# These imports are needed by the role-specific launcher, beyond the original runner.
cd "$OH_DIR"
poetry run python - <<'PY'
import datasets, docker, pandas, tokenizers, yaml
from importlib.metadata import version
assert version('litellm') == '1.53.1'
print('PASS: role-smoke dependencies import')
PY
cd "$ROOT"
echo "SETUP COMPLETE. Model serving and image preparation have not started."
