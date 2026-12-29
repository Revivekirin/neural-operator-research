#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export NOMINAL6=$(python -c 'import json; print(",".join(json.load(open("manifests/stage6_evaluation.json"))["additional"]))')
TAG=seeds bash scripts/s6_nominal.sh
