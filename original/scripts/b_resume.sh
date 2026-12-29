#!/usr/bin/env bash
# Resume unfinished extraction in the same immutable version.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# == 0 ]]; then echo "Supply authorized GPU indices"; exit 2; fi
if [[ -e manifests/s1b_v1/handoff.sha256 ]]; then
    sha256sum --quiet -c manifests/s1b_v1/handoff.sha256
    exit
fi
logs=experiments/s1b_v1
GPU=$1 ./run b_base.py pilot >>"$logs/pilot.log" 2>&1
GPU=$1 ./run b_base.py all >>"$logs/base.log" 2>&1
./run b_release.py --base
./run b_plan.py
GPU=$1 ./run b_dense.py --pilot >>"$logs/probe.log" 2>&1
bash scripts/b_launch "$@"
python scripts/b_progress.py
./run ../tests/b_storage.py
./run b_release.py
./run ../tests/b_loader.py
