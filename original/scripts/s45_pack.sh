#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
sha256sum -c --quiet diagnostics/stage45/checkpoint.sha256
python - <<'PY'
import json,hashlib,pathlib
m=json.load(open('manifests/execution_operator.json'))
for p,h in {**m['files'],**m['tables']}.items():
    assert hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()==h
PY
out=stage45_forward_operator.tar
tar --exclude=__pycache__ -cf "$out" run scripts/s45_* scripts/s44_collect.py scripts/s43_semantics.py models/execution_dynamics models/{adaptive_operator,token_preserving_operator,s2}.py reports/stage45_forward_operator.md diagnostics/stage45 checkpoints/stage45 tables/stage45_*.csv datasets/execution_operator manifests/execution_operator.json tables/execution_{response,state_inventory,equal_pairs}.csv
tar -df "$out"
sha256sum "$out" > "$out.sha256"
sha256sum -c "$out.sha256"
du -h "$out"
