#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
exec 8>experiments/s6c/monitor.lock
flock -n 8 || exit 73
while true; do
 date -u
 python scripts/s6c_registry.py
 python scripts/s6c_verify.py
 python scripts/s6c_stats.py
 if ! pgrep -u "$USER" -f "$PWD/scripts/s6c_eval.py$" >/dev/null;then break;fi
 sleep 420
done
