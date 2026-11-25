#!/usr/bin/env bash
# Login-node checks before submitting R4 smoke or full train. No GPU, no downloads.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
# shellcheck source=scripts/slurm/delta_env.sh
source "$ROOT/scripts/slurm/delta_env.sh"

fail() { echo "preflight FAIL: $*" >&2; exit 1; }

echo "preflight: repo=$ROOT"
echo "preflight: python=$DELTA_PYTHON"
echo "preflight: model=$LOCAL_MODEL_PATH"
echo "preflight: data=$R4_DATA"
echo "preflight: account=$DELTA_ACCOUNT partition=$DELTA_PARTITION"

[[ -x "$DELTA_PYTHON" ]] || fail "training python not executable: $DELTA_PYTHON"
[[ -f "$R4_CONFIG" ]] || fail "missing $R4_CONFIG"
[[ -f "$R4_DATA" ]] || fail "missing $R4_DATA — copy data/role_split_v3/ onto this host"
[[ -f "$LOCAL_MODEL_PATH/config.json" ]] || fail "missing pinned backbone at $LOCAL_MODEL_PATH"
[[ -f "$LOCAL_MODEL_PATH/tokenizer.json" ]] || fail "missing tokenizer.json in $LOCAL_MODEL_PATH"

rows="$("$DELTA_PYTHON" -c "from pathlib import Path; print(sum(1 for line in Path('$R4_DATA').open() if line.strip()))")"
echo "preflight: $R4_DATA rows=$rows (token_audit windows=519 after tokenize)"
[[ "$rows" -eq 469 ]] || fail "expected 469 frozen R4 shared trajectories, got $rows"

"$DELTA_PYTHON" - <<'PY'
import importlib, sys
missing = []
for name in ("torch", "transformers", "peft", "bitsandbytes", "yaml"):
    try:
        importlib.import_module(name)
    except Exception as exc:
        missing.append(f"{name}: {type(exc).__name__}: {exc}")
if missing:
    raise SystemExit("missing training imports:\n  " + "\n  ".join(missing))
print("preflight: training imports ok")
print("preflight: python", sys.version.split()[0])
PY

"$DELTA_PYTHON" -u "$ROOT/scripts/train_lora.py" --config "$R4_CONFIG" --dry-run
echo "preflight: PASS (CPU only; 32K CUDA fit is the smoke job)"
