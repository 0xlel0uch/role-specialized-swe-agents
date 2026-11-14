# shellcheck shell=bash
# Shared settings for the Gate 3 evaluation pipeline (B0 / B1 on SWE-bench).
# Every script sources this file. Override any value by exporting it before running.
# Pins below match docs/upstream_dependencies.md on feat/swe-gym-baseline.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export REPO_ROOT

# Everything large (weights, HF cache, logs) lives here. Put it on the 500GB volume.
export WORK="${WORK:-$HOME/work}"
export HF_HOME="${HF_HOME:-$WORK/hf_cache}"
export LOG_DIR="$WORK/logs"

# SWE-Gym's OpenHands fork, inside the repo's gitignored external/ (team convention).
export OH_REPO="https://github.com/SWE-Gym/OpenHands"
export OH_COMMIT="e644a2ca45c3623b27a7e6c169e3d479f0a87fbc"
export OH_DIR="${OH_DIR:-$REPO_ROOT/external/OpenHands}"
# The fork's poetry.lock resolves its SWE-bench harness dependency to this commit.
export SWEBENCH_FORK_COMMIT="e440817248cf29bee71ca9ab3c3a762177ab8f7c"

# ---- Experiment arm: B0 (base model) or B1 (SWE-Gym's released 7B checkpoint) ----
export ARM="${ARM:-B0}"
export TOKENIZER_REPO="Qwen/Qwen2.5-Coder-7B-Instruct"
export TOKENIZER_REVISION="c03e6d358207e414f1eca0bb1891e29f1db0e242"
case "$ARM" in
  B0)
    export MODEL_REPO="Qwen/Qwen2.5-Coder-7B-Instruct"
    export MODEL_REVISION="c03e6d358207e414f1eca0bb1891e29f1db0e242"
    export SERVED_NAME="qwen25-coder-7b-b0"
    ;;
  B1)
    # No tokenizer files and no model card on the hub; served with the base Qwen tokenizer,
    # as SWE-Gym's own serve_sglang.py does.
    export MODEL_REPO="SWE-Gym/OpenHands-7B-Agent"
    export MODEL_REVISION="97054e70501d79c27499518af5ce613be6278bcb"
    export SERVED_NAME="swe-gym-7b-b1"
    ;;
  *)
    echo "ARM must be B0 or B1 (got '$ARM')" >&2
    return 1 2>/dev/null || exit 1
    ;;
esac
# SERVED_NAME must NOT contain "gpt-4o" or "claude-3-5": for those names the fork switches to
# native tool calling. Any other name gets text-based tool calls, the format SWE-Gym used.
LLM_CONFIG="llm.${ARM,,}"
export LLM_CONFIG

export VLLM_HOST="127.0.0.1"
export VLLM_PORT="${VLLM_PORT:-8000}"
export VLLM_API_KEY="${VLLM_API_KEY:-local-only-key}"
export MAX_MODEL_LEN=32768

# Evaluation protocol. Paper's 7B numbers: SWE-bench Verified, temperature 0, 100 turns, 32K context.
# docs/setup_plan.md proposed Lite / 30 turns for the first smoke test; override with
#   DATASET=princeton-nlp/SWE-bench_Lite MAX_ITER=30 ./06_run_one.sh <id>
export DATASET="${DATASET:-princeton-nlp/SWE-bench_Verified}"
export SPLIT="${SPLIT:-test}"
export MAX_ITER="${MAX_ITER:-100}"

# SWE-bench instance images on Docker Hub, as used by the fork.
export IMAGE_NAMESPACE="xingyaoww"

# On-demand $/hour of the GPU instance, for cost reporting. Check the current AWS price.
export GPU_DOLLARS_PER_HOUR="${GPU_DOLLARS_PER_HOUR:-}"
_imds_instance_type() {
  local tok
  tok=$(curl -sf -m 2 -X PUT http://169.254.169.254/latest/api/token \
        -H "X-aws-ec2-metadata-token-ttl-seconds: 60") || return 1
  curl -sf -m 2 -H "X-aws-ec2-metadata-token: $tok" \
       http://169.254.169.254/latest/meta-data/instance-type
}
if [ -z "${GPU_INSTANCE_TYPE:-}" ]; then
  GPU_INSTANCE_TYPE="$(_imds_instance_type 2>/dev/null || echo unknown)"
fi
export GPU_INSTANCE_TYPE

mkdir -p "$WORK" "$HF_HOME" "$LOG_DIR"
