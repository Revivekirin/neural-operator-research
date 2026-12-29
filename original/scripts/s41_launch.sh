#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
d=diagnostics/stage4_conditioned
mkdir -p "$d" checkpoints/stage4_conditioned
ids=()
for ((i=0;i<${WORKERS:-8};i++)); do
 GPU=$((i%4)) ./run s41_train.py >"$d/worker${TAG:-}$i.log" 2>&1 &
 ids+=("$!")
done
fail=0
for pid in "${ids[@]}"; do wait "$pid" || fail=1; done
exit "$fail"
