#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
echo "workspace $PWD"
date -u +%FT%TZ
grep PRETTY_NAME /etc/os-release
uname -srmo
df -B1 . /
lscpu | grep -E 'Model name|^CPU\(s\):|Thread.s. per core|Core.s. per socket'
nproc
taskset -pc $$
for f in cpu.max memory.max; do if test -f /sys/fs/cgroup/$f; then echo "$f $(cat /sys/fs/cgroup/$f)"; fi; done
nvidia-smi --query-gpu=name,memory.total,memory.free,memory.used,compute_cap,driver_version --format=csv
nvidia-smi --query-compute-apps=used_memory --format=csv
if test -x /usr/local/cuda/bin/nvcc; then /usr/local/cuda/bin/nvcc --version; fi
for bin in nvcc clang++-22 g++ cmake ninja python uv taskset git; do
  command -v "$bin"
  "$bin" --version
done
uv pip freeze --python "$VIRTUAL_ENV/bin/python"
git -C enjade rev-parse HEAD
git -C enjade diff --stat HEAD
git -C enjade status --porcelain
grep -E '^(VERTEX_CLANGXX|CMAKE_CUDA_COMPILER|CUDAToolkit_ROOT|Python_EXECUTABLE):' enjade/build/cmake/CMakeCache.txt
python - <<'PY'
from cutlass.runtime import find_runtime_libraries
from cuda.bindings import runtime
print("CuTe", find_runtime_libraries(enable_tvm_ffi=False))
print("cudaRuntimeGetVersion", runtime.cudaRuntimeGetVersion())
print("cudaGetDeviceCount", runtime.cudaGetDeviceCount())
PY
