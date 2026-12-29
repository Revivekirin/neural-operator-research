#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 BENCH=base
python scripts/s46c_open.py
echo A B C D E | xargs -P5 -n1 bash -c 'nice -n 14 ./run s46c_dynamic.py "$0" confirm'
echo 46 47 | xargs -P2 -n1 nice -n 15 ./run s46c_reference.py
