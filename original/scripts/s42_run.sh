#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
bash scripts/s42_launch.sh
bash scripts/s42_roll.sh &
roll=$!
bash scripts/s42_finish.sh
python scripts/s42_summary.py
python scripts/s42_means.py
wait "$roll"
python scripts/s42_roll_summary.py
