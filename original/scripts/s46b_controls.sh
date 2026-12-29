#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
printf '%s\n' {osc,mech}+{mlp,gru}_full_{42,43,44} | xargs -P8 -n2 nice -n 12 python scripts/s46b_neural.py
