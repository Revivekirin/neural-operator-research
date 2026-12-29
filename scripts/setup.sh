#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
mode=${1:?Choose macos-analysis, macos-training, linux-cpu or linux-cuda}
dest=${2:?Specify a new environment path}
[[ ! -e "$dest" && ! -L "$dest" ]] || { echo "Use a new environment" >&2; exit 1; }
case "$(uname -s)-$(uname -m)-$mode" in
  Darwin-arm64-macos-training|Darwin-*-macos-analysis|Linux-x86_64-linux-cpu|Linux-x86_64-linux-cuda) ;;
  *) echo "Unsupported platform or mode" >&2; exit 1 ;;
esac
py=${PYTHON311:-python3.11}
unset PYTHONPATH PYTHONHOME
"$py" -I -c 'import sys; sys.exit(sys.version_info[:2] != (3,11))' || { echo "Python 3.11 required"; exit 1; }
"$py" -I -m venv "$dest"
pip_install() { "$dest/bin/python" -m pip install "$@"; }
case "$mode" in
 linux-cpu) pip_install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu ;;
 linux-cuda) pip_install --index-url https://download.pytorch.org/whl/cu130 torch==2.11.0+cu130 torchvision==0.26.0+cu130 ;;
esac
pip_install -r "$root/environments/$mode.txt"
pip_install "$root"
"$dest/bin/python" -m pip check
"$dest/bin/nor" --help
