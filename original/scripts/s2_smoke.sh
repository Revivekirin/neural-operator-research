#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
run_pair(){
  local i=$1 k
  shift
  for k in "$@"; do
    if [[ ! -f experiments/s2/live_${k}_libero_object.json ]]; then
      GPU=$i BENCH=base ./run s2_live.py "$k" >"experiments/s2/$k.log" 2>&1
    fi
  done
}
run_pair 0 original gru_B_42 deep2_B_42 step_C_42 &
run_pair 1 gru_A_42 deep4_B_42 chunk_B_42 pod_C_42 &
run_pair 2 deep4_A_42 pod_B_42 matched_B_42 gru_C_42 &
run_pair 3 step_B_42 coord_B_42 deep8_B_42 deep8_C_42 &
wait
test "$(find experiments/s2 -name 'live_*.json' | wc -l)" -ge 32
