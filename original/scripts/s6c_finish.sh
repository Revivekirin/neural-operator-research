#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
exec 8>experiments/s6c/monitor.lock
flock 8
sha256sum -c manifests/stage6c_evaluation.sha256
python scripts/s6c_verify.py
python scripts/s6c_stats.py
python scripts/s6c_effects.py
python scripts/s6c_plot.py
python scripts/s6c_report.py
python scripts/s6c_pack.py
