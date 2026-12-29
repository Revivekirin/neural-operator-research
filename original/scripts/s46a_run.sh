#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export BENCH=base PYTHONHASHSEED=0
mkdir -p diagnostics/stage46a/logs datasets/execution_operator_v2
seq 0 61 | xargs -P${WORKERS46:-10} -n1 bash -c 'nice -n 15 ./run s46a_collect.py "$0" >diagnostics/stage46a/logs/s"$0" 2>&1'
seq 0 61 | xargs -P${WORKERS46:-10} -n1 bash -c 'nice -n 15 ./run s46a_replay.py "$0" >diagnostics/stage46a/logs/check"$0" 2>&1'
python scripts/s46a_verify.py
python scripts/s46a_contact.py
python scripts/s46a_stats.py | tee diagnostics/stage46a/summary.txt
