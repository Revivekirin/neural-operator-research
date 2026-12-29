#!/bin/bash
# Safe retry in a new tmux session after checking the previous session and workers.
set -euo pipefail
cd "$(dirname "$0")/.."
exec 9>experiments/s6/resume.lock
flock -n 9 || { echo "Stage 6 parent still active"; exit 73; }
export OPENBLAS_NUM_THREADS=1
sha256sum -c manifests/stage6_evaluation.sha256
python scripts/s6_identity.py
python scripts/s6_extension.py
python scripts/s6_recover.py
if pgrep -u "$USER" -f '/scripts/s6_(eval|nominal)\.py' >/dev/null; then
  echo 'Evaluation worker present. Check tmux sessions before retry.'
  exit 73
fi
work=$(python - <<'PY'
import csv
for f in ['tables/stage6_resume_registry.csv','diagnostics/stage6/resume_nominal.csv']:
    with open(f) as fp:
        x=list(csv.DictReader(fp))
    assert all(q['status'] in ('MISSING','INTERRUPTED','VERIFIED COMPLETE') for q in x)
    print(int(any(q['status']!='VERIFIED COMPLETE' for q in x)))
PY
)
mapfile -t todo <<<"$work"
export TAG="retry_$(date -u +%Y%m%dT%H%M%S)_"
# Account for co-tenants, allow 19 GiB per worker and leave one slot idle.
gpus=()
while read -r id free; do
  free=${free// /}
  for ((j=1;j<=6 && (j+1)*19456<=free;j++)); do gpus+=("$id"); done
done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |tr -d ',' )
if (( todo[0] + todo[1] > 0 )); then
  (( ${#gpus[@]} > 0 )) || { echo "No spare GPU slots"; exit 75; }
fi
if (( todo[0] )); then
 k=$(python -c 'import json; print(next(iter(json.load(open("diagnostics/stage6/registered_continuous.json")))))')
 export GROUPS6="confirm:primary pilot:additional pilot:adaptive confirm:adaptive pilot:step_identity_4_42_B confirm:step_identity_4_42_B pilot:step_qr_4_42_B,step_pod_4_42_B,step_warp_4_42_B:4 pilot:$k confirm:$k pilot:$k:4"
 GPUS6="${gpus[*]}" bash scripts/s6_launch.sh
fi
if (( todo[1] )); then
 export NOMINAL6=$(python -c 'import json; print(",".join(json.load(open("manifests/stage6_evaluation.json"))["additional"]))')
 NGPUS="${gpus[*]}" bash scripts/s6_nominal.sh
fi
python scripts/s6_recover.py
