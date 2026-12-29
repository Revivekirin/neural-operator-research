#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=diagnostics/stage4_integrated
archive=${ARCHIVE:-stage4_integrated.tar}
test ! -e "$archive"
python - <<'PY'
from pathlib import Path
import csv,hashlib
D=Path('diagnostics/stage4_integrated')
for f,n in [('tables/stage4_integrated.csv',105),(D/'episodes.csv',160),(D/'stage6_candidates.csv',30)]:
    with open(f) as src:
        rows=list(csv.DictReader(src))
    assert len(rows)==n
    for r in rows:
        assert hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()==r['sha256']
for p in Path('checkpoints/stage4_integrated').glob('*/history.json'):
    assert all((p.parent/f'ep{i}.pt').is_file() for i in (0,1,10,20))
with open('tables/stage4_temporal_consistency.csv') as f:
    rows=list(csv.DictReader(f))
    assert len(rows)==324 and all(not r['interval_rmse_mm'] for r in rows if r['bins']=='16')
PY
tar --exclude='*.lock' -cf "$archive" run scripts/s43* scripts/{s3_verify,s2_train,expert_io}.py models/{integrated_operator,adaptive_operator,conditioned_operator,token_preserving_operator,s2}.py datasets/stage1b.py adapters/s3_direct.py "$d" experiments/s43/{panel.json,episodes} checkpoints/stage4_integrated reports/stage4_integrated.md tables/{C_nominal.csv,stage4_integrated.csv,stage4_integrated_rollouts.csv,stage4_temporal_consistency.csv,stage4_adaptive.csv} manifests/s1b_v1/{train_nonoverlap,validation}.json
tar -df "$archive"
sha256sum "$archive" >"$archive.sha256"
sha256sum -c "$archive.sha256"
