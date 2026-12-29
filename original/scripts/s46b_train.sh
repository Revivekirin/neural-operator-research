#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
if [[ ${1:-} != afterpilot ]];then
echo 'local linear osc sat arx ct switch fir'| xargs -P6 -n1 nice -n 10 python scripts/s46b_classic.py
python scripts/s46b_neural.py kernel_full_42 causal_full_42
fi
{
for s in 42 43 44;do
for model in ar gru deep causal pod adaptive kernel nonlinear kinematic unclipped local+mlp local+gru local+causal sat+causal osc+causal linear+unclipped;do
echo "${model}_full_$s"
done
for model in causal local+causal osc+causal nonlinear;do echo "${model}_small_$s";done
done
} | grep -vE '^(causal|kernel)_full_42$' | xargs -P12 -n3 nice -n 12 python scripts/s46b_neural.py
