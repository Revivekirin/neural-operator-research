#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=diagnostics/stage46c
inputs=("$d"/pred "$d"/confirm "$d"/coeff.npz "$d"/rec_*.npz "$d"/*_flags.*)
find "${inputs[@]}" -type f | sort | xargs sha256sum > "$d"/raw.sha256
tar -cf - "${inputs[@]}" "$d"/raw.sha256 | gzip -1 >stage46c_raw.tar.gz
tar -dzf stage46c_raw.tar.gz
sha256sum stage46c_raw.tar.gz >stage46c_raw.tar.gz.sha256
sha256sum -c stage46c_raw.tar.gz.sha256
