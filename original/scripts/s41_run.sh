#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
bash scripts/s41_launch.sh
bash scripts/s41_roll.sh &
roll=$!
GPU=0 ./run s41_coordinates.py >diagnostics/stage4_conditioned/coordinate.log 2>&1
bash scripts/s41_finish.sh
wait "$roll"
python scripts/s41_roll_summary.py
