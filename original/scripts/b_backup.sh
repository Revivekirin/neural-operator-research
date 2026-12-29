#!/usr/bin/env bash
# Invoke only with a user-selected durable path. Never overwrite a prior export.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=${1:?Specify a new directory on a durable filesystem}
idx=manifests/s1b_v1/handoff.sha256
test -f "$idx"
mkdir -- "$dest"
# Copy using only paths from the local versioned index, preserving directories.
python - "$dest" "$idx" <<"PY"
import sys,shutil
from pathlib import Path
dest=Path(sys.argv[1]).resolve()
idx=Path(sys.argv[2])
paths=[Path(line[66:]) for line in idx.read_text().splitlines()]+[idx]
assert all(not p.is_absolute() and ".." not in p.parts and p.resolve().is_relative_to(Path.cwd()) for p in paths)
assert sum(p.stat().st_size for p in paths)<shutil.disk_usage(dest).free
for p in paths:
    q=dest/p;q.parent.mkdir(exist_ok=True,parents=True)
    shutil.copy2(p,q)
PY
sync -f "$dest"
(cd "$dest" && sha256sum --quiet -c "$idx")
echo "Verified copy in $dest"
