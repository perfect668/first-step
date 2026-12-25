#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd enjade
test "$(git rev-parse HEAD)" = 8d4b3c334b4d2cdac0c2012a9de39143db673485
git diff --quiet HEAD --
cmake -S . -B build/cmake -G Ninja \
  -DPython_EXECUTABLE="$PWD/.build-env/bin/python" \
  -DVERTEX_CLANGXX="$(command -v clang++-22)" \
  -DCUDAToolkit_ROOT="$CUDA_HOME" -DCMAKE_CUDA_COMPILER="$CUDACXX"
cmake --build build/cmake --parallel 3
