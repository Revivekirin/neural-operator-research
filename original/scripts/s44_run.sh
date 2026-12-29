#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export BENCH=base
mkdir -p experiments/s44
printf '%s\n' 0 1 2 4 | xargs -P4 -n1 bash -c './run s44_collect.py "$0" > experiments/s44/task"$0".log 2>&1'
python scripts/s44_verify.py
