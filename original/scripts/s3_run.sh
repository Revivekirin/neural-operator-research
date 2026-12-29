#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export S3_RUN=${S3_RUN:-s3}
LIMIT=13 TAG=main bash scripts/s3_launch.sh
GPU=0 ./run s3_compression.py
python scripts/s3_summary.py
if [[ $S3_RUN != s3 && -f experiments/s3/traces.sha256 ]]; then
    python scripts/s3_compare.py
fi
python scripts/s3_report.py
sha256sum -c --quiet "experiments/$S3_RUN/traces.sha256"
