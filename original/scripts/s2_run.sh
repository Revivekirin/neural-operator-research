#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p checkpoints/stage2b diagnostics/training_snapshots experiments/s2 tables reports figures
pids=()
for i in 0 1 2 3; do
  GPU=$i ./run s2_train.py "$i" >"experiments/s2/$i.log" 2>&1 &
  pids+=("$!")
done
bash scripts/s2_smoke.sh &
live=$!
GPU=0 ./run s2_reference.py
for pid in "${pids[@]}"; do wait "$pid"; done
GPU=0 ./run s2_tests.py
GPU=0 ./run s2_check.py offline
wait "$live"
GPU=0 ./run s2_check.py live
python scripts/s2_report.py
