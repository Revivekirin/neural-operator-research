#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
python scripts/s42_panel.py
mkdir -p experiments/s42/{episodes,locks}
ids=()
for ((i=0;i<${ROLL_WORKERS:-9};i++)); do
 GPU=$((i%3)) BENCH=base ./run s42_roll.py >"experiments/s42/worker$i.log" 2>&1 &
 ids+=("$!")
done
fail=0
for pid in "${ids[@]}"; do wait "$pid" || fail=1; done
exit "$fail"
