#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
exec 9>experiments/s6/resume.lock
flock -n 9 || exit 73
sha256sum -c manifests/stage6_evaluation.sha256
python scripts/s6_recover.py
python - <<'PY'
import csv
for f in ('tables/stage6_resume_registry.csv','diagnostics/stage6/resume_nominal.csv'):
    with open(f) as fp:
        rows=list(csv.DictReader(fp))
    assert rows and all(r['status']=='VERIFIED COMPLETE' for r in rows),f
PY
python scripts/s6_check.py
python scripts/s6_assets.py
GPU=${GPU:-0} ./run s6_replay.py
python scripts/s6_summary.py
python scripts/s6_consistency.py
python scripts/s6_plot.py
