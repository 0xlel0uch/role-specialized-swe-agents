#!/usr/bin/env bash
# One-time setup on a fresh AWS GPU instance.
# Assumes the "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)",
# which ships NVIDIA drivers, Docker, and the NVIDIA container toolkit.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/env.sh"

echo "== GPU"
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "== Disk (need >= 300GB free where Docker and \$WORK live)"
df -h / "$WORK" | sed 's/^/  /'
free_gb=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
if [ "${free_gb:-0}" -lt 300 ]; then
  echo "WARNING: only ${free_gb}GB free. Launch with a 500GB gp3 root volume." >&2
fi

echo "== Docker access"
if ! docker info >/dev/null 2>&1; then
  sudo usermod -aG docker "$USER"
  echo "Added $USER to the docker group. Log out and back in, then re-run this script."
  exit 1
fi

echo "== Credential exposure check (task containers run untrusted repository code)"
# On EC2, a container can read the instance's IAM credentials from the metadata service
# unless IMDSv2 is required with hop limit 1, or no IAM role is attached.
if docker run --rm curlimages/curl:8.10.1 -sf -m 3 -X PUT \
     http://169.254.169.254/latest/api/token \
     -H "X-aws-ec2-metadata-token-ttl-seconds: 60" >/dev/null 2>&1; then
  echo "FAIL: containers can reach the instance metadata service." >&2
  echo "Fix: aws ec2 modify-instance-metadata-options --instance-id <id> \\" >&2
  echo "       --http-tokens required --http-put-response-hop-limit 1" >&2
  exit 1
fi
echo "  ok: containers cannot reach instance metadata"

echo "== System packages"
sudo apt-get update -qq
sudo apt-get install -y -qq jq tmux git curl bc build-essential >/dev/null

echo "== uv, Python 3.12, poetry"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.12
uv tool install "poetry==1.8.5" || true

echo "== vLLM in its own venv (kept separate from OpenHands' dependencies)"
if [ ! -d "$WORK/venv-vllm" ]; then
  uv venv "$WORK/venv-vllm" --python 3.12
fi
# shellcheck disable=SC1091
source "$WORK/venv-vllm/bin/activate"
uv pip install -r "$HERE/vllm-requirements.txt"
uv pip check
deactivate

echo
echo "Done. Next:"
echo "  docker login                                  # anonymous Docker Hub pulls are rate-limited"
echo "  ARM=B0 tmux new -d -s vllm $(dirname "$0")/02_serve_model.sh"
