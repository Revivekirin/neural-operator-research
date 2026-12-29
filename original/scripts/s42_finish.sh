#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
d=diagnostics/stage4_adaptive
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
python scripts/s42_audit.py --force >"$d/audit.log" 2>&1 &
audit=$!
python scripts/s42_oracle.py >"$d/oracle.log" 2>&1 &
oracle=$!
GPU=0 ./run s42_verify.py >"$d/reload.log" 2>&1
wait "$audit"
wait "$oracle"
