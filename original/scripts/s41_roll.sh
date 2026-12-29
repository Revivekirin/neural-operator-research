#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
python scripts/s41_panel.py
mkdir -p experiments/s41/{episodes,locks}
ids=()
for ((i=0;i<${ROLL_WORKERS:-12};i++)); do
 GPU=$((i%4)) BENCH=base ./run s41_roll.py >"experiments/s41/worker$i.log" 2>&1 &
 ids+=("$!")
done
fail=0
for pid in "${ids[@]}"; do wait "$pid" || fail=1; done
exit "$fail"
