#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p experiments/s6/{episodes,locks,logs}
sha256sum -c manifests/stage6_evaluation.sha256
ids=()
i=0
for g in ${GPUS6:-0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3}; do
 GPU=$g BENCH=plus ./run s6_eval.py >"experiments/s6/logs/${TAG:-main}$i.log" 2>&1 &
 ids+=("$!")
 i=$((i+1))
done
fail=0
for pid in "${ids[@]}"; do wait "$pid" || fail=1; done
exit "$fail"
