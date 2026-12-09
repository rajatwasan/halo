#!/usr/bin/env bash
# Serve the model the eval scores, from the halo:vllm-0.32.0 image, with the parsers and chat template the Gemma 4
# RL recipe trains under. The eval's --model is SERVED_NAME (default: MODEL); a LoRA adapter at LORA_PATH is served
# under SERVED_NAME beside its base. Arguments are appended to `vllm serve` (the RL rollout server's weight-transfer
# flags). DRY_RUN=1 prints the command instead of running it.
set -euo pipefail

MODEL="${MODEL:-google/gemma-4-26B-A4B-it}"
SERVED_NAME="${SERVED_NAME:-$MODEL}"
PORT="${PORT:-8000}"
TP="${TP:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
GPU_MEM="${GPU_MEM:-0.90}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

cmd=(vllm serve "$MODEL"
  --port "$PORT"
  --tensor-parallel-size "$TP"
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_MEM"
  --moe-backend triton
  --enable-prefix-caching
  --enable-auto-tool-choice --tool-call-parser gemma4
  --reasoning-parser gemma4
  --chat-template "$REPO/jinja-templates/gemma4/gemma4-reasoning-effort.jinja")
if [[ -n "${LORA_PATH:-}" ]]; then
  cmd+=(--enable-lora --max-lora-rank "${MAX_LORA_RANK:-128}" --lora-modules "$SERVED_NAME=$LORA_PATH")
else
  cmd+=(--served-model-name "$SERVED_NAME")
fi
cmd+=("$@")

if [[ -n "${DRY_RUN:-}" ]]; then
  echo "${cmd[@]}"
  exit 0
fi

"${cmd[@]}" &
server=$!
trap 'kill "$server" 2>/dev/null || true' INT TERM
until python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:$PORT/health')" 2>/dev/null; do
  kill -0 "$server" 2>/dev/null || { echo "vllm serve exited before it was healthy" >&2; exit 1; }
  sleep 5
done
echo "Serving $SERVED_NAME at http://localhost:$PORT/v1"
wait "$server"
