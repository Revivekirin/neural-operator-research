#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
[[ ${S3_RUN:-s3} =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
mkdir -p "experiments/${S3_RUN:-s3}"/{episodes,locks}
ids=()
for ((i=0;i<${WORKERS:-16};i++)); do
  GPU=$((i%4)) BENCH=base ./run s3_eval.py >"experiments/${S3_RUN:-s3}/${TAG:-main}$i.log" 2>&1 &
  ids+=("$!")
done
fail=0
for pid in "${ids[@]}"; do wait "$pid" || fail=1; done
exit "$fail"
