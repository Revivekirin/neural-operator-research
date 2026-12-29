#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/s6
exec 9>"$d/resume.lock"
flock -n 9 || exit 73
export TAG="recovery_$(date -u +%Y%m%dT%H%M%S)_"
exec > >(tee -a "$d/logs/${TAG}parent.log") 2>&1
date -u
sha256sum -c manifests/stage6_evaluation.sha256
export OPENBLAS_NUM_THREADS=1
python scripts/s6_recover.py
export GPUS6="${GPUS6:-0 1 2 3 0 1 2 3 0 1 2 3 2 3 2 3 2 3}"
export GROUPS6="confirm:primary pilot:additional pilot:adaptive confirm:adaptive pilot:step_identity_4_42_B confirm:step_identity_4_42_B pilot:step_qr_4_42_B,step_pod_4_42_B,step_warp_4_42_B:4"
# Existing validated cells and active file locks are skipped by both evaluators.
export NOMINAL6=$(python -c 'import json; print(",".join(json.load(open("manifests/stage6_evaluation.json"))["additional"]))')
bash scripts/s6_launch.sh &
a=$!
bash scripts/s6_nominal.sh &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
date -u
python scripts/s6_recover.py
python scripts/s6_check.py
python scripts/s6_summary.py
echo "Finished with worker status $rc"
exit "$rc"
