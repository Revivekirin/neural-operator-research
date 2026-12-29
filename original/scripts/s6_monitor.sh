#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
exec 8>experiments/s6/monitor.lock
flock -n 8 || exit 73
while :; do
 date -u
 python scripts/s6_progress.py
 if ! flock -n experiments/s6/resume.lock true; then
   python scripts/s6_recover.py
   python scripts/s6_check.py
 else
   echo 'Parent finished. Run final audit after all evaluation windows finish.'
   break
 fi
 sleep 120
done
