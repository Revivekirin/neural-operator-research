#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
ids=()
n=0
for g in ${NGPUS:-0 1 2 3}; do
 GPU=$g BENCH=base ./run s6_nominal.py >"experiments/s6/logs/n${TAG:-base}$n.log" 2>&1 &
 ids+=("$!")
 n=$((n+1))
done
fail=0
for pid in "${ids[@]}"; do wait "$pid" || fail=1; done
exit "$fail"
