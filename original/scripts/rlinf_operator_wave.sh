#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
d=experiments/rlinf_operator
for k in "$@";do
  BENCH=base GPU=0 ./run rlinf_operator_eval.py "$k" >>"$d/logs/base_$k" 2>&1 &
  jobs+=($!)
done
for pid in "${jobs[@]}";do wait "$pid";done
for k in "$@";do
  BENCH=plus GPU=0 ./run rlinf_operator_eval.py "$k" >>"$d/logs/plus_$k" 2>&1 &
  extra+=($!)
done
for pid in "${extra[@]}";do wait "$pid";done
