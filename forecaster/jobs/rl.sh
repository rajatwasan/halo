#!/usr/bin/env bash
# Environmental GRPO: a vLLM server job and a trainer job, one H200 each, in one network group.
#   bash forecaster/jobs/rl.sh <config> [--model ID] [--timeout H] [--data DIR] [--dry-run] [--key=value ...]
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
launch_job rl "$@"
