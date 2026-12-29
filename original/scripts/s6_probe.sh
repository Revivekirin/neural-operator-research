#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export GROUPS6='pilot:step_qr_4_42_B,step_pod_4_42_B,step_warp_4_42_B:4'
TAG=probe bash scripts/s6_launch.sh
