#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
test "$(wc -l <tables/stage2b_rollouts.csv)" -eq 33
test "$(wc -l <tables/stage2b_checkpoints.csv)" -eq 64
test "$(wc -l <tables/stage2b_training.csv)" -eq 1114
mkdir -p manifests/stage2b
sha256sum manifests/s1b_v1/{train_nonoverlap,validation}.json datasets/stage1b.py run scripts/b_common.py >manifests/stage2b/inputs.sha256
find models/s2.py scripts/s2_*.{py,sh} checkpoints/stage2b diagnostics/training_snapshots experiments/s2 tables/stage2b_*.csv reports/stage2b_training.md figures/stage2b.png manifests/stage2b/inputs.sha256 -type f | LC_ALL=C sort | xargs sha256sum >manifests/stage2b/outputs.sha256
sha256sum -c --quiet manifests/stage2b/outputs.sha256
archive=stage2b_results.tar
test ! -e "$archive"
cut -c67- manifests/stage2b/outputs.sha256 | tar -cf "$archive" manifests/stage2b/outputs.sha256 -T -
tar -df "$archive"
sha256sum "$archive" >"$archive.sha256"
sha256sum -c "$archive.sha256"
