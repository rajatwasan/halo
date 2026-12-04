#!/usr/bin/env bash
# Shared by sft.sh, rl.sh and eval.sh: run forecaster.jobs.launch from the repository root on the host's Python,
# which needs huggingface_hub>=1.8 (forecaster/requirements-data.txt) and a token with job.write (HF_TOKEN or
# `hf auth login`). Arguments after the launcher's own pass through to Halo (sft, rl) or to run_eval (eval).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

launch_job() {
  cd "$REPO"
  python3 -m forecaster.jobs.launch "$@"
}
