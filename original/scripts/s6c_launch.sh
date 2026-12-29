#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum -c manifests/stage6c_evaluation.sha256
d=experiments/s6c
tag=${1:-main}
exec 9>"$d/$tag.lock"
flock -n 9 || exit 73
date -u
for g in 0 1 2 3; do
 free=$(nvidia-smi --id="$g" --query-gpu=memory.free --format=csv,noheader,nounits)
 count=$((free/19500-1))
 if (( count>6 )); then count=6; fi
 for ((i=0;i<count && i<${N6C:-1};i++)); do
   b=plus
   if (( (i*4+g)%5==0 )); then b=base; fi
   (GPU=$g BENCH=$b ./run s6c_eval.py && if [[ "$b" == base ]]; then GPU=$g BENCH=plus ./run s6c_eval.py; fi) >"$d/logs/${tag}_${g}_${i}_$(date +%s).log" 2>&1 &
 done
done
wait
date -u
python scripts/s6c_registry.py
