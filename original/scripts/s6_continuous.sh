#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
python scripts/s6_extension.py
k=$(python -c 'import json;print(next(iter(json.load(open("diagnostics/stage6/registered_continuous.json")))))')
export TAG="extension_$(date -u +%Y%m%dT%H%M%S)_"
export GROUPS6="pilot:$k confirm:$k pilot:$k:4 confirm:primary pilot:additional pilot:adaptive confirm:adaptive pilot:step_identity_4_42_B confirm:step_identity_4_42_B pilot:step_qr_4_42_B,step_pod_4_42_B,step_warp_4_42_B:4"
export GPUS6="${GPUS6:-0 1 0 1 0 1}"
bash scripts/s6_launch.sh
