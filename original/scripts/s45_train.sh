#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/s45_fit.py one-0-42-96 deep-4-42-96
python scripts/s45_classic.py &
pid=$!
{
for seed in 42 43 44; do
for m in one ar gru full coord masked; do echo "$m-0-$seed-96"; done
for m in pod deep qr raw conditioned causal; do
for k in 2 4 8; do echo "$m-$k-$seed-96"; done
done
for m in gru-0 full-0 deep-4 qr-4 causal-4; do echo "$m-$seed-48"; done
done
} | grep -vE '^(one-0|deep-4)-42-96$' | xargs -P5 -n14 python scripts/s45_fit.py
wait "$pid"
