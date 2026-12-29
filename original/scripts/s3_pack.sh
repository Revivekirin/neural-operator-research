#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export S3_RUN=${S3_RUN:-s3}
[[ $S3_RUN =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
python - <<'CHECK'
import csv, os
with open("tables/stage3_episodes.csv") as fp:
    traces = [r["trace"] for r in csv.DictReader(fp)]
with open(f"experiments/{os.environ['S3_RUN']}/traces.sha256") as fp:
    assert len(traces) == 260 and traces == [line.split()[1] for line in fp]
CHECK
test "$(wc -l <experiments/$S3_RUN/traces.sha256)" -eq 260
sha256sum -c --quiet experiments/$S3_RUN/traces.sha256
archive=${S3_ARCHIVE:-stage3_results.tar}
extra=()
if [[ -f experiments/$S3_RUN/comparison.csv ]]; then
    extra+=("experiments/$S3_RUN/comparison.csv")
fi
test ! -e "$archive"
tar -cf "$archive" "${extra[@]}" run adapters/s3_direct.py scripts/s3_*.{py,sh} experiments/$S3_RUN/{traces.sha256,episodes} reports/stage3_closed_loop.md figures/stage3_goal3.png tables/{stage3_*.csv,C_nominal.csv,stage2b_checkpoints.csv}
tar -df "$archive"
sha256sum "$archive" >"$archive.sha256"
sha256sum -c "$archive.sha256"
