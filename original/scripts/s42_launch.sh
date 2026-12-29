#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
d=diagnostics/stage4_adaptive
mkdir -p "$d" checkpoints/stage4_adaptive
ids=()
for ((i=0;i<${WORKERS:-6};i++)); do
 GPU=$((i%3)) ./run s42_train.py >"$d/worker${TAG:-}$i.log" 2>&1 &
 ids+=("$!")
done
fail=0
for pid in "${ids[@]}"; do wait "$pid" || fail=1; done
exit "$fail"
