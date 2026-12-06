#!/usr/bin/env bash
# Serve a model with vLLM and score it on one split: bash forecaster/jobs/eval.sh <model> <split> [--timeout H]
#   [--data DIR] [--dry-run] [run_eval arguments, e.g. --seeds 0 1 2]
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
launch_job eval "$@"
