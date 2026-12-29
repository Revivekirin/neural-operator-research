#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
d=diagnostics/stage4_bottleneck
mkdir -p "$d"
GPU=0 ./run s4_audit.py >"$d/audit.log" 2>&1
bash scripts/s4_launch.sh
GPU=0 ./run s4_verify.py
python scripts/s4_plot.py
