#!/bin/bash
# Only monitor jobs belonging to this project. Leave all other processes untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
exec 7>experiments/s6/preserve.lock
flock -n 7 || exit 73
while pgrep -u "$USER" -f "$PWD/scripts/s6_(eval|nominal)\.py" >/dev/null || ! flock -n experiments/s6/resume.lock true; do
  sleep 10
done
date -u
export OPENBLAS_NUM_THREADS=1
bash scripts/s6_finish.sh
python scripts/s6_report.py
python scripts/s6_pack.py
sha256sum -c stage6_results.tar.sha256
date -u
