#!/usr/bin/env bash
# Gate 3: one SWE-bench issue end to end (agent rollout -> patch -> official tests -> cost).
# Usage: ARM=B0 ./06_run_one.sh [instance_id] [exp_name]
#   default instance: django__django-11099 (small fix, fast tests)
# Requires: vLLM serving the same ARM (02), OpenHands set up (04), GPU_DOLLARS_PER_HOUR set.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/env.sh"
export PATH="$HOME/.local/bin:$PATH"

INSTANCE_ID="${1:-django__django-11099}"
export EXP_NAME="${2:-gate3-$(date +%m%d-%H%M)}"
RUN_ID="$ARM-$INSTANCE_ID-$EXP_NAME"

if [ -z "$GPU_DOLLARS_PER_HOUR" ]; then
  echo "Set GPU_DOLLARS_PER_HOUR to the instance's on-demand price, e.g. export GPU_DOLLARS_PER_HOUR=1.212" >&2
  exit 1
fi

echo "== 1/6 Endpoint serves $ARM ($SERVED_NAME)"
served=$(curl -sf -H "Authorization: Bearer $VLLM_API_KEY" "http://$VLLM_HOST:$VLLM_PORT/v1/models" \
         | jq -r '.data[0].id') \
  || { echo "vLLM is not reachable on $VLLM_HOST:$VLLM_PORT. Start 02_serve_model.sh." >&2; exit 1; }
if [ "$served" != "$SERVED_NAME" ]; then
  echo "vLLM is serving '$served' but ARM=$ARM expects '$SERVED_NAME'. Restart 02 with ARM=$ARM." >&2
  exit 1
fi

cd "$OH_DIR"
echo "== 2/6 $INSTANCE_ID is in $DATASET/$SPLIT"
poetry run python -c "
import sys
from datasets import load_dataset
ids = set(load_dataset('$DATASET', split='$SPLIT')['instance_id'])
sys.exit(0 if '$INSTANCE_ID' in ids else 1)" \
  || { echo "$INSTANCE_ID is not in $DATASET/$SPLIT" >&2; exit 1; }

echo "== 3/6 Image"
"$HERE/05_pull_images.sh" "$INSTANCE_ID"

SELECT_FILE="evaluation/swe_bench/config.toml"
# Restrict this run to one issue; remove the filter afterwards so it can't leak into later runs.
echo "selected_ids = ['$INSTANCE_ID']" > "$SELECT_FILE"
trap 'rm -f "$OH_DIR/$SELECT_FILE"' EXIT

echo "== 4/6 Agent rollout ($ARM, local Docker runtime, temp 0, max $MAX_ITER turns)"
unset ALLHANDS_API_KEY SANDBOX_REMOTE_RUNTIME_API_URL EVAL_DOCKER_IMAGE_PREFIX
export RUNTIME=eventstream USE_INSTANCE_IMAGE=true USE_HINT_TEXT=false
# The container installs its own dependencies. Prepare the same LiteLLM fix as
# the host, in a separate image namespace so original images are never reused.
export OH_RUNTIME_RUNTIME_IMAGE_REPO="role-specialized/openhands-runtime-litellm1531-v3"
t0=$(date +%s)
BASE_IMAGE="docker.io/$IMAGE_NAMESPACE/sweb.eval.x86_64.${INSTANCE_ID//__/_s_}"
poetry run python "$HERE/prepare_runtime_image.py" "${BASE_IMAGE,,}" \
  2>&1 | tee "$LOG_DIR/build-$RUN_ID.log"
./evaluation/swe_bench/scripts/run_infer.sh \
  "$LLM_CONFIG" HEAD CodeActAgent 1 "$MAX_ITER" 1 "$DATASET" "$SPLIT" 1 \
  2>&1 | tee "$LOG_DIR/infer-$RUN_ID.log"
t1=$(date +%s)

OUT=$(find evaluation/evaluation_outputs/outputs \
        -path "*/${SERVED_NAME}_maxiter_${MAX_ITER}_*${EXP_NAME}-run_1/output.jsonl" | head -1)
if [ -z "$OUT" ]; then
  echo "No output.jsonl found for $EXP_NAME. Check $LOG_DIR/infer-$RUN_ID.log" >&2
  exit 1
fi
echo "Output: $OUT"
echo "Patch (first 40 lines):"
jq -r '.test_result.git_patch // "(none)"' "$OUT" | head -40

echo "== 5/6 Official tests on the patch (SWE-bench harness)"
t2=$(date +%s)
./evaluation/swe_bench/scripts/eval_infer.sh "$OUT" "" "$DATASET" "$SPLIT" \
  2>&1 | tee "$LOG_DIR/eval-$RUN_ID.log"
t3=$(date +%s)

echo "== 6/6 Cost and provenance"
mkdir -p "$REPO_ROOT/experiments/gate3"
poetry run python "$REPO_ROOT/src/evaluation/cost_report.py" \
  --output "$OUT" \
  --infer-seconds $((t1 - t0)) \
  --eval-seconds $((t3 - t2)) \
  --dollars-per-hour "$GPU_DOLLARS_PER_HOUR" \
  --meta run_id="$RUN_ID" experiment_id="$ARM" \
         model_repo="$MODEL_REPO" model_revision="$MODEL_REVISION" \
         openhands_commit="$OH_COMMIT" swebench_harness_commit="$SWEBENCH_FORK_COMMIT" \
         dataset="$DATASET" split="$SPLIT" max_iter="$MAX_ITER" temperature=0 \
         litellm_version="$(poetry run python -c 'from importlib.metadata import version; print(version("litellm"))')" \
         runtime_image_repo="$OH_RUNTIME_RUNTIME_IMAGE_REPO" \
         runtime_editor_patch=find-H-v1 \
         test_image_id="$(docker image inspect --format '{{.Id}}' "sweb.eval.x86_64.${INSTANCE_ID}:latest")" \
         gpu_type="$GPU_INSTANCE_TYPE" repo_commit="$(git -C "$REPO_ROOT" rev-parse --short HEAD)" \
  --append-to "$REPO_ROOT/experiments/gate3/runs.jsonl"
