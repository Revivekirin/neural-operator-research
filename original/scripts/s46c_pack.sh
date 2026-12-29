#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=diagnostics/stage46c
sha256sum -c stage46c_raw.tar.gz.sha256
sha256sum checkpoints/stage46c/* > "$d/checkpoints.sha256"
sha256sum -c --quiet "$d/checkpoints.sha256"
out=stage46c_results.tar.gz
tar --exclude=__pycache__ -czf "$out" models/mechanical_causal_operator models/physics_causal_operator scripts/s46c_* scripts/s46b_{common,eval,data}.py scripts/s46a_collect.py scripts/s44_collect.py scripts/s43_semantics.py run manifests/stage46c_confirmation.json checkpoints/stage46c tables/stage46c*.csv "$d"/{logs,metrics,spectra.npz,*.csv,summary.txt,*.sha256} research_index/{UPDATES,stage46c_methods}.md reports/stage46c_mechanical_robustness.md stage46c_raw.tar.gz.sha256
tar -dzf "$out"
sha256sum "$out" > "$out.sha256"
sha256sum -c "$out.sha256"
du -h stage46c*tar.gz
