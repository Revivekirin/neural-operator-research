#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
d=diagnostics/stage4_conditioned
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/s41_audit.py --force >"$d/audit.log" &
audit=$!
GPU=0 ./run s41_verify.py >"$d/verify.log" 2>&1
wait "$audit"
python scripts/s41_summary.py
python scripts/s41_tests.py
