#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=diagnostics/stage4_conditioned
test "$(wc -l <"$d/episodes.csv")" -eq 261
test "$(wc -l <tables/stage4_conditioned.csv)" -eq 124
test "$(wc -l <"$d/reload.csv")" -eq 124
python - <<'PY'
import csv,hashlib,pathlib
with open('diagnostics/stage4_conditioned/episodes.csv') as f:
    traces=list(csv.DictReader(f))
with open('tables/stage4_conditioned.csv') as f:
    models=list(csv.DictReader(f))
for row in traces+models:
    path=pathlib.Path(row.get('trace') or row['path'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
PY
archive=${ARCHIVE:-stage4_conditioned.tar}
test ! -e "$archive"
tar --exclude='*.lock' -cf "$archive" run scripts/s41* scripts/{s3_eval,s3_verify,s3_summary,s2_train}.py adapters/s3_direct.py models/{conditioned_operator,token_preserving_operator,s2}.py datasets/stage1b.py checkpoints/stage4_conditioned "$d" tables/{stage4_conditioned*,stage4_encoder_decoder.csv,stage4_coordinate_controls.csv,C_nominal.csv,stage2b_checkpoints.csv} reports/stage4_conditioned.md experiments/s41/{panel.json,episodes,worker*.log} experiments/s3_repeat/{traces.sha256,episodes/{original,step_B_42,gru_B_42}__*.npz}
tar -df "$archive"
sha256sum "$archive" >"$archive.sha256"
sha256sum -c "$archive.sha256"
