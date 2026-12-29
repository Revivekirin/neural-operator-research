#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
printf '%s\n' mech+{force,velocity,accel}_{42,43,44} {mech,osc,pure}+{causal,mlp,gru,pod}_{42,43,44} | xargs -P14 -n1 nice -n 12 python scripts/s46c_fit.py
