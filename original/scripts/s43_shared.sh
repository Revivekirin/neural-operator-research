#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export SHARE43=1
job=${1:-train}
d=diagnostics/stage4_integrated
mkdir -p "$d" checkpoints/stage4_integrated
if [[ $job == roll ]]; then
 python scripts/s43_panel.py
 mkdir -p experiments/s43/{episodes,locks}
fi
ids=()
for gpu in ${GPUS43:-0 1 2 3}; do
 MIN_FREE43=25500 python scripts/s43_guard.py "$gpu" || continue
 GPU=$gpu BENCH=base ./run "s43_$job.py" >"$d/shared_${job}_$gpu.log" 2>&1 &
 ids+=("$!")
 [[ $job != predict ]] || break
done
(( ${#ids[@]} > 0 )) || exit 2
fail=0
for pid in "${ids[@]}"; do wait "$pid" || fail=1; done
exit "$fail"
