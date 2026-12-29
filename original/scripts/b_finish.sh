#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -e manifests/s1b_v1/handoff.sha256 ]]; then
    sha256sum --quiet -c manifests/s1b_v1/handoff.sha256
    exit
fi
python scripts/b_progress.py
./run b_release.py
./run ../tests/b_loader.py
./run ../tests/cache.py
python scripts/b_summary.py
