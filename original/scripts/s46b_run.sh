#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python BENCH=base PYTHONHASHSEED=0
mkdir -p diagnostics/stage46b/{logs,pred,metrics} checkpoints/stage46b
d=diagnostics/stage46b
python scripts/s46b_data.py
printf '%s\n' 8 9 14 15 26 27 34 35 | xargs -P6 -n1 nice -n 15 ./run s46b_reference.py > "$d/logs/ref" 2>&1
bash scripts/s46b_train.sh > "$d/logs/train" 2>&1
bash scripts/s46b_extra.sh > "$d/logs/mech" 2>&1
bash scripts/s46b_controls.sh > "$d/logs/control" 2>&1
python scripts/s46b_eval.py
python scripts/s46b_check.py | tee "$d/logs/check"
python scripts/s46b_recheck.py
python scripts/s46b_transfer.py
python scripts/s46b_summary.py > "$d/summary.txt"
