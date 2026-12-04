#!/bin/sh
# Start `axiom serve` from the bundle made by `axiom export-demo`. Settings come from environment variables:
#   AXIOM_BUNDLE      bundle folder (policy/, runs/, problems.json, timing.json)   default /app/bundle
#   AXIOM_BACKEND     replay (CPU, recorded answers) | vllm (GPU, live model)     default replay
#   AXIOM_MODEL       model for the vllm backend
#   AXIOM_MAX_BATCH   answers decoded together                                    default 32
#   AXIOM_SCHEDULER   optional JSON of scheduler knobs (e.g. a tuned_slo*.json)
#   AXIOM_EXTRA_ARGS  anything else for `axiom serve`
set -eu
B="${AXIOM_BUNDLE:-/app/bundle}"
RUNS=$(find "$B/runs" -mindepth 1 -maxdepth 1 -type d | sort | tr '\n' ' ')
set -- serve --host 0.0.0.0 --port 8000 --grpc-port 50051 \
    --policy "$B/policy" --run $RUNS --max-batch "${AXIOM_MAX_BATCH:-32}" --backend "${AXIOM_BACKEND:-replay}"
if [ "${AXIOM_BACKEND:-replay}" = "replay" ]; then
    set -- "$@" --problems-file "$B/problems.json"
    [ -f "$B/timing.json" ] && set -- "$@" --timing "$B/timing.json"
else
    set -- "$@" --model "${AXIOM_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
fi
[ -n "${AXIOM_SCHEDULER:-}" ] && set -- "$@" --scheduler "$AXIOM_SCHEDULER"
# shellcheck disable=SC2086
exec axiom "$@" ${AXIOM_EXTRA_ARGS:-}
