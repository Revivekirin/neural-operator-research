#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export BENCH=base OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
mkdir -p diagnostics/stage45/{logs,pred,zero} checkpoints/stage45
./run s45_pairs.py > diagnostics/stage45/logs/pairs 2>&1
printf '%s\n' 0 1 2 4 | xargs -P4 -n1 ./run s45_reference.py >diagnostics/stage45/logs/reference 2>&1
python scripts/s45_data.py
bash scripts/s45_train.sh > diagnostics/stage45/logs/train 2>&1
python scripts/s45_eval.py
python scripts/s45_summary.py > diagnostics/stage45/summary.txt
python scripts/s45_check.py
