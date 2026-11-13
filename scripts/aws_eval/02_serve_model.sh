#!/usr/bin/env bash
# Serve the current arm's model behind an OpenAI-compatible endpoint (one arm at a time).
# Run inside tmux:  ARM=B0 tmux new -d -s vllm ./02_serve_model.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
# shellcheck disable=SC1091
source "$WORK/venv-vllm/bin/activate"

# Fail before downloading weights if setup predates the tokenizer compatibility pin.
python - <<'PY'
from importlib.metadata import version
from transformers import PreTrainedTokenizerBase

if version("vllm") != "0.8.5" or version("transformers") != "4.51.3":
    raise SystemExit(
        "Incompatible serving dependencies. Run: uv pip install --python "
        '"$WORK/venv-vllm/bin/python" -r scripts/aws_eval/vllm-requirements.txt '
        "(from the project root, with WORK set to your work directory)."
    )
assert hasattr(PreTrainedTokenizerBase, "all_special_tokens_extended")
print("PASS: serving dependency versions and tokenizer API")
PY

echo "Serving $ARM: $MODEL_REPO @ $MODEL_REVISION as '$SERVED_NAME'"

# Flags and why:
#   --revision / --tokenizer-revision   pinned hub commits (docs/upstream_dependencies.md)
#   --tokenizer            base Qwen tokenizer; the B1 repo has no tokenizer files
#   --max-model-len        32K, the paper's context limit
#   --generation-config vllm
#                          ignore sampling defaults in the model's generation_config.json
#                          (Qwen ships repetition_penalty=1.05). SWE-Gym served with SGLang 0.3.6,
#                          which did not apply them; we want plain greedy decoding at temp 0.
#   --enable-prefix-caching
#                          lossless; every agent turn resends the whole history
#   --host 127.0.0.1       OpenHands' LLM client runs on this machine; don't expose the port
vllm serve "$MODEL_REPO" \
  --revision "$MODEL_REVISION" \
  --tokenizer "$TOKENIZER_REPO" \
  --tokenizer-revision "$TOKENIZER_REVISION" \
  --served-model-name "$SERVED_NAME" \
  --dtype bfloat16 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization 0.90 \
  --generation-config vllm \
  --enable-prefix-caching \
  --host "$VLLM_HOST" \
  --port "$VLLM_PORT" \
  --api-key "$VLLM_API_KEY" \
  2>&1 | tee "$LOG_DIR/vllm-$ARM.log"
