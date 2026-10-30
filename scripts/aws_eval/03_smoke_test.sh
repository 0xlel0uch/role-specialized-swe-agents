#!/usr/bin/env bash
# Check that the vLLM endpoint is up and answers deterministically at temperature 0.
set -euo pipefail
source "$(dirname "$0")/env.sh"

BASE="http://$VLLM_HOST:$VLLM_PORT/v1"
AUTH="Authorization: Bearer $VLLM_API_KEY"

echo "== /v1/models"
curl -sf -H "$AUTH" "$BASE/models" | jq -r '.data[] | "\(.id)  max_model_len=\(.max_model_len)"'

req=$(jq -n --arg m "$SERVED_NAME" '{
  model: $m, temperature: 0, max_tokens: 64,
  messages: [{role: "user", content: "Write a one-line Python function that reverses a string."}]
}')

echo "== Two identical requests at temperature 0 (outputs should match)"
for i in 1 2; do
  start=$(date +%s.%N)
  resp=$(curl -sf -H "$AUTH" -H "Content-Type: application/json" -d "$req" "$BASE/chat/completions")
  end=$(date +%s.%N)
  echo "--- run $i  ($(echo "$end - $start" | bc) s)"
  echo "$resp" | jq -r '.choices[0].message.content'
  echo "$resp" | jq -c '.usage'
done
