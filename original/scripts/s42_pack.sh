#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=diagnostics/stage4_adaptive
archive=${ARCHIVE:-stage4_adaptive.tar}
test ! -e "$archive"
python - <<'PY'
from pathlib import Path
import csv,hashlib
D=Path('diagnostics/stage4_adaptive')
assets=set()
for name,n,col in [('tables/stage4_adaptive.csv',122,'path'),(D/'episodes.csv',260,'trace')]:
    with open(name) as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==n
    for row in rows:
        p=Path(row[col])
        assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
        if 'stage4_conditioned' in str(p) or col=='trace':
            assets.add(str(p))
(D/'assets.txt').write_text('\n'.join(sorted(assets))+'\n')
PY
tar --exclude='*.lock' -cf "$archive" -T "$d/assets.txt" run models/{adaptive_operator,conditioned_operator,token_preserving_operator,s2}.py adapters/s3_direct.py scripts/s42* scripts/{s3_eval,s3_verify,s3_summary,s2_train,s41_panel}.py datasets/stage1b.py tables/{stage4_adaptive*,stage4_conditioned.csv,stage2b_checkpoints.csv,C_nominal.csv} checkpoints/stage4_adaptive "$d" reports/stage4_adaptive.md experiments/s42/{panel.json,worker*.log} experiments/s41/panel.json
tar -df "$archive"
sha256sum "$archive" >"$archive.sha256"
sha256sum -c "$archive.sha256"
