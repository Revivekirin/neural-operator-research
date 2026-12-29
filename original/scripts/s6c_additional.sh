#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec 6>experiments/s6c/additional.lock
flock -n 6 || exit 73
export OPENBLAS_NUM_THREADS=1
while ! flock -n experiments/s6c/preserve.lock true; do sleep 60;done
sha256sum -c stage6c_12565.tar.sha256
date -u
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
PANEL6C=additional N6C=6 bash scripts/s6c_launch.sh extra &
job=$!
sleep 80
bash scripts/s6c_monitor.sh >>experiments/s6c/logs/extra_audit.log 2>&1 &
mon=$!
wait "$job"
wait "$mon" || echo 'Inspect secondary audit log'
bash scripts/s6c_finish.sh
date -u
