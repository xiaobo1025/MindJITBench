#!/usr/bin/env bash
# Run one short strict check per process. Continue after a failed model.
set -eu
cd "$(dirname "$0")"
level=${1:-O0}
failed=0
check_model() {
    local model=$1 variant=$2
    shift 2
    echo "Checking $model $variant $level"
    bash run.sh "$model" "$variant" bytecode --level "$level" --strict --verify-only "$@" || failed=1
}
check_model bart-base logs
check_model bart-base both --restore-fp32
check_model bart-large-cnn logs
check_model bart-large-cnn both --restore-fp32
check_model BartForConditionalGeneration logs
check_model biogpt rewrite
check_model biogpt rewrite --axes
check_model biogpt rewrite --axes --local-axes --slices --mask-guard --required-mask --fixed-output
check_model phi4 rewrite
check_model phi4 rewrite --rope-reshape --phi-path
for model in t5-small t5-base T5ForConditionalGeneration; do
    check_model "$model" logs
    check_model "$model" bias
done
exit "$failed"
