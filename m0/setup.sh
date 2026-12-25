#!/usr/bin/env bash
# Ubuntu 24.04 x86_64 with an existing NVIDIA driver, g++, taskset, Python 3.12 and pip.
# From a clean workspace: bash first-step/m0/setup.sh
set -euo pipefail
m0=$(realpath "$(dirname "$0")")
ref=8d4b3c334b4d2cdac0c2012a9de39143db673485
if [[ ! -d enjade ]]; then
  git init -q enjade
  git -C enjade remote add origin https://github.com/HaizhouZ/enjade.git
  git -C enjade fetch --depth 1 origin "$ref"
  git -C enjade checkout --detach FETCH_HEAD
fi
test "$(git -C enjade rev-parse HEAD)" = "$ref"
git -C enjade diff --quiet HEAD --
mkdir -p deps logs
python3 "$m0/fetch.py"
if [[ ! -x deps/bootstrap/bin/uv ]]; then
  python3 -m pip install --no-cache-dir --target deps/bootstrap uv==0.14.0
fi
source "$m0/env.sh"
if [[ ! -x "$VIRTUAL_ENV/bin/python" ]]; then
  uv venv --python 3.13.18 --managed-python "$VIRTUAL_ENV"
fi
uv pip install --python "$VIRTUAL_ENV/bin/python" -r enjade/requirements-kernel.txt -r "$m0/requirements.txt"
bash "$m0/build.sh"
