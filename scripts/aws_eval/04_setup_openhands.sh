#!/usr/bin/env bash
# Clone SWE-Gym's OpenHands fork into external/ at the pinned commit, install it,
# and write config.toml with one LLM group per arm.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/env.sh"
export PATH="$HOME/.local/bin:$PATH"

if [ ! -d "$OH_DIR/.git" ]; then
  git clone "$OH_REPO" "$OH_DIR"
fi
cd "$OH_DIR"
git fetch --quiet origin
git checkout --quiet "$OH_COMMIT"
echo "OpenHands fork @ $(git rev-parse --short HEAD); $(grep -m1 "VERSION =" openhands/agenthub/codeact_agent/codeact_agent.py | xargs)"

# Python 3.12 env with the evaluation group (SWE-Gym's SWE-bench fork, resolved by poetry.lock).
# Skip the llama-index group: it pulls in torch, which nothing here needs.
poetry env use "$(uv python find 3.12)"
# Install from a temporary lock overlay: PyPI no longer serves LiteLLM 1.52.5.
# Keep the upstream checkout and every other locked dependency unchanged.
"$(uv python find 3.12)" "$HERE/install_openhands_deps.py"

locked=$(awk '/^name = "swebench"/,/^\[\[package\]\]/' poetry.lock | sed -n 's/^resolved_reference = "\(.*\)"/\1/p')
if [ "$locked" != "$SWEBENCH_FORK_COMMIT" ]; then
  echo "WARNING: poetry.lock resolves swebench to $locked, expected $SWEBENCH_FORK_COMMIT" >&2
fi
echo "SWE-bench harness (SWE-Gym fork) @ $locked"

# One LLM group per arm. Only one model is served at a time, on the same port.
# config.toml is gitignored in the fork, so run_infer.sh's clean-tree check still passes.
write_group() {  # $1 = group name, $2 = served model name
  cat <<EOF
[llm.$1]
model = "openai/$2"
base_url = "http://$VLLM_HOST:$VLLM_PORT/v1"
api_key = "$VLLM_API_KEY"
temperature = 0.0
top_p = 1.0
# Self-hosted: no per-token price. Dollars per issue come from GPU-hours in cost_report.py.
input_cost_per_token = 0.0
output_cost_per_token = 0.0
num_retries = 3
log_completions = true

EOF
}
{
  write_group b0 qwen25-coder-7b-b0
  write_group b1 swe-gym-7b-b1
} > config.toml
echo "Wrote $OH_DIR/config.toml with [llm.b0] and [llm.b1]"

# Confirm the fork will use text-based tool calls for both names.
poetry run python - <<'EOF'
from openhands.core.config.utils import get_llm_config_arg
from openhands.llm.llm import FUNCTION_CALLING_SUPPORTED_MODELS as FC
for group in ("llm.b0", "llm.b1"):
    cfg = get_llm_config_arg(group)
    assert cfg is not None, f"could not load [{group}] from config.toml"
    # Same test as LLM.is_function_calling_active() in this fork.
    native = cfg.model in FC or cfg.model.split("/")[-1] in FC or any(m in cfg.model for m in FC)
    print(f"{group}: model={cfg.model}  native_tool_calling={native}")
    assert not native, "native tool calling is ON; this would not match SWE-Gym's text format"
EOF
