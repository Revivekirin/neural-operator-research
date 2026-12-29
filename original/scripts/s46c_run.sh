#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export BENCH=base PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
d=diagnostics/stage46c
mkdir -p "$d"/{logs,pred,metrics,confirm/metrics} checkpoints/stage46c
python scripts/s46c_audit.py
python scripts/s46c_transfer.py
python scripts/s46c_spectrum.py
if [[ ! -f manifests/stage46c_confirmation.json ]];then
    echo A B C D E | xargs -P5 -n1 nice -n 12 ./run s46c_dynamic.py
    bash scripts/s46c_fit.sh > "$d/logs/fit" 2>&1
    python scripts/s46c_freeze.py
else
    PYTHONPATH=scripts python -c 'from s46c_freeze import verify;verify()'
fi
bash scripts/s46c_confirm.sh
python scripts/s46c_predict.py
python scripts/s46c_eval.py
python scripts/s46c_summary.py | tee "$d/summary.txt"
