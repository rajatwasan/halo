#!/usr/bin/env bash
# LoRA SFT on one H200: bash forecaster/jobs/sft.sh <config> [--timeout H] [--data DIR] [--dry-run] [--key=value ...]
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
launch_job sft "$@"
