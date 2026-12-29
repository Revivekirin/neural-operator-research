#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
d=diagnostics/stage4_bottleneck
mkdir -p "$d"
pids=()
for i in 0 1 2 3; do
    GPU=$i ./run s4_train.py "$i" "$@" >"$d/train$i${1:-}.log" 2>&1 &
    pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
exit "$fail"
