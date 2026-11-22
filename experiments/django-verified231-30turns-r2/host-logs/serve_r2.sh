#!/usr/bin/env bash
# Serve Qwen2.5-Coder-7B-Instruct @ c03e6d with the shared R2 LoRA. Not frozen experiment source.
# Sources env.sh as B0 for pins, then overrides the served names for LoRA.
set -euo pipefail
REPO="${REPO:-$HOME/role-specialized-swe-agents}"
export ARM=B0
# shellcheck disable=SC1091
source "$REPO/scripts/aws_eval/env.sh"
# shellcheck disable=SC1091
source "$WORK/venv-vllm/bin/activate"

export ARM=R2
# env.sh as B0 already set SERVED_NAME; always override so LoRA is not registered as B0.
export SERVED_NAME="qwen25-coder-7b-r2"
BASE_SERVED_NAME="qwen25-coder-7b-r2-base"
ADAPTER="${ADAPTER:-$WORK/r2-lora}"

python - <<'PY'
from importlib.metadata import version
from transformers import PreTrainedTokenizerBase

if version("vllm") != "0.8.5" or version("transformers") != "4.51.3":
    raise SystemExit("Incompatible serving dependencies for R2")
assert hasattr(PreTrainedTokenizerBase, "all_special_tokens_extended")
print("PASS: serving dependency versions and tokenizer API")
PY

if [ ! -f "$ADAPTER/adapter_model.safetensors" ]; then
  echo "Missing LoRA adapter at $ADAPTER" >&2
  exit 1
fi

echo "Serving R2: $MODEL_REPO @ $MODEL_REVISION base='$BASE_SERVED_NAME' lora='$SERVED_NAME' adapter=$ADAPTER"

vllm serve "$MODEL_REPO" \
  --revision "$MODEL_REVISION" \
  --tokenizer "$TOKENIZER_REPO" \
  --tokenizer-revision "$TOKENIZER_REVISION" \
  --served-model-name "$BASE_SERVED_NAME" \
  --enable-lora \
  --lora-modules "${SERVED_NAME}=${ADAPTER}" \
  --max-lora-rank 16 \
  --max-loras 1 \
  --lora-dtype bfloat16 \
  --dtype bfloat16 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization 0.90 \
  --generation-config vllm \
  --enable-prefix-caching \
  --host "$VLLM_HOST" \
  --port "$VLLM_PORT" \
  --api-key "$VLLM_API_KEY" \
  2>&1 | tee "$LOG_DIR/vllm-R2.log"
