#!/usr/bin/env bash
# Score one model end to end in the halo:vllm-0.32.0 image: fetch the questions and corpus, serve the model, run the
# eval on SPLIT and stop the server. MODEL, SERVED_NAME and LORA_PATH are serve.sh's; DATA_REPO is a public Hub
# dataset holding questions/<split>.jsonl and corpus/<split>.jsonl, or set DATA to a directory that already does.
# Arguments go to forecaster.eval.run_eval. DRY_RUN=1 prints the steps instead of running them.
set -euo pipefail

MODEL="${MODEL:-google/gemma-4-26B-A4B-it}"
SERVED_NAME="${SERVED_NAME:-$MODEL}"
SPLIT="${SPLIT:-test}"
PORT="${PORT:-8000}"
OUT="${OUT:-/tmp/forecaster-results}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

fetch=()
if [[ -z "${DATA:-}" ]]; then
  : "${DATA_REPO:?set DATA_REPO to the Hub dataset with the questions and corpus, or DATA to a local copy}"
  DATA=/tmp/forecaster-data
  fetch=(python3 -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], repo_type='dataset', local_dir=sys.argv[2])" "$DATA_REPO" "$DATA")
fi
score=(python3 -m forecaster.eval.run_eval --model "$SERVED_NAME" --base-url "http://localhost:$PORT/v1"
  --questions "$DATA/questions/$SPLIT.jsonl" --corpus "$DATA/corpus/$SPLIT.jsonl" --seeds 0 1 2 --out "$OUT" "$@")

if [[ -n "${DRY_RUN:-}" ]]; then
  [[ ${#fetch[@]} -eq 0 ]] || echo "${fetch[@]}"
  MODEL="$MODEL" SERVED_NAME="$SERVED_NAME" PORT="$PORT" DRY_RUN=1 bash "$REPO/forecaster/eval/serve.sh"
  echo "${score[@]}"
  exit 0
fi

[[ ${#fetch[@]} -eq 0 ]] || "${fetch[@]}"
MODEL="$MODEL" SERVED_NAME="$SERVED_NAME" PORT="$PORT" bash "$REPO/forecaster/eval/serve.sh" &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
until python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:$PORT/health')" 2>/dev/null; do
  kill -0 "$server" 2>/dev/null || { echo "the model server exited before it was healthy" >&2; exit 1; }
  sleep 5
done
PYTHONPATH="$REPO" "${score[@]}"
