#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
./run s46b_robot.py >diagnostics/stage46b/logs/robot 2>&1
python scripts/s46b_mech.py
printf '%s\n' mech+causal_{full,small}_{42,43,44} | xargs -P6 -n1 nice -n 12 python scripts/s46b_neural.py
