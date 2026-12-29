#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=diagnostics/stage46b
sha256sum -c --quiet "$d/checkpoint.sha256"
sha256sum -c --quiet stage46b_raw.tar.gz.sha256
out=stage46b_results.tar.gz
tar --exclude=__pycache__ -czf "$out" scripts/s46b_* scripts/s46a_collect.py scripts/s44_collect.py scripts/s43_semantics.py run models/physics_causal_operator checkpoints/stage46b tables/stage46b_*.csv "$d"/{logs,metrics,checkpoint.sha256,raw.sha256,transfer.csv,summary.txt} reports/stage46b_physics_operator.md manifests/execution_operator{,_v2}.json stage46b_raw.tar.gz.sha256
tar -dzf "$out"
sha256sum "$out" > "$out.sha256"
sha256sum -c "$out.sha256"
du -h stage46b*tar.gz
