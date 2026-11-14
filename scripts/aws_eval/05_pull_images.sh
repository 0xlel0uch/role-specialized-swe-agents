#!/usr/bin/env bash
# Pull SWE-bench instance images for a list of instance IDs, and only those.
# Usage: ./05_pull_images.sh ids.txt        (one instance_id per line)
#        ./05_pull_images.sh django__django-11099
#
# One image per issue serves both steps:
#   - OpenHands inference looks for  xingyaoww/sweb.eval.x86_64.<id with __ -> _s_>
#   - the SWE-bench test harness looks for  sweb.eval.x86_64.<id>:latest
# so we pull the first name and tag it as the second.
set -euo pipefail
source "$(dirname "$0")/env.sh"

if [ $# -ne 1 ]; then
  echo "usage: $0 <ids.txt | instance_id>" >&2
  exit 1
fi
if [ -f "$1" ]; then
  mapfile -t IDS < <(grep -v '^\s*$' "$1")
else
  IDS=("$1")
fi

ok=0; failed=()
for id in "${IDS[@]}"; do
  dockerhub_name="sweb.eval.x86_64.${id//__/_s_}"
  dockerhub_name="${dockerhub_name,,}"
  harness_name="sweb.eval.x86_64.${id}:latest"
  src="$IMAGE_NAMESPACE/$dockerhub_name:latest"
  if docker image inspect "$harness_name" >/dev/null 2>&1 \
     && docker image inspect "$src" >/dev/null 2>&1; then
    echo "[have] $id"; ok=$((ok + 1)); continue
  fi
  echo "[pull] $id"
  if docker pull --quiet "$src" >/dev/null && docker tag "$src" "$harness_name"; then
    ok=$((ok + 1))
  else
    failed+=("$id")
  fi
done

echo "Pulled or present: $ok / ${#IDS[@]}"
if [ ${#failed[@]} -gt 0 ]; then
  printf 'FAILED: %s\n' "${failed[@]}" >&2
  echo "If these are 429 errors, run 'docker login' (anonymous Docker Hub pulls are rate-limited)." >&2
  exit 1
fi
docker system df | sed 's/^/  /'
