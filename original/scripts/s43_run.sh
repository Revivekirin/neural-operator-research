#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=diagnostics/stage4_integrated
mkdir -p "$d"
GPU=0 BENCH=base ./run s43_semantics.py >"$d/semantics.log" 2>&1
python scripts/s43_checks.py
bash scripts/s43_shared.sh train
test "$(find checkpoints/stage4_integrated -name history.json | wc -l)" -eq 66
bash scripts/s43_shared.sh predict
python scripts/s43_metrics.py
python scripts/s43_analysis.py
python scripts/s43_equivalence.py
python scripts/s43_paired.py
bash scripts/s43_shared.sh roll
python scripts/s43_roll_summary.py
python scripts/s43_execution.py
python scripts/s43_figures.py
python scripts/s43_report.py
