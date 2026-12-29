#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=diagnostics/stage46b
sha256sum "$d"/{pred/*.npy,data.npz,rows.json,reference*.npz,robot.npz,*limited.npy} > "$d"/raw.sha256
tar -cf - "$d"/{pred,data.npz,rows.json,reference*.npz,robot.npz,*limited.npy,raw.sha256} | gzip -1 > stage46b_raw.tar.gz
tar -dzf stage46b_raw.tar.gz
sha256sum stage46b_raw.tar.gz >stage46b_raw.tar.gz.sha256
sha256sum -c stage46b_raw.tar.gz.sha256
