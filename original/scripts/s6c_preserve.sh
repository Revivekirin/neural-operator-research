#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec 7>experiments/s6c/preserve.lock
flock -n 7 || exit 73
while pgrep -u "$USER" -f "$PWD/scripts/s6c_eval.py$" >/dev/null || ! flock -n experiments/s6c/main.lock true || ! flock -n experiments/s6c/probe.lock true;do sleep 45;done
date -u
bash scripts/s6c_finish.sh
date -u
