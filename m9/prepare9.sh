#!/usr/bin/env bash
# Fresh M9 results root only. Reuse M7 / M8 without writing there.
set -eo pipefail
source first-step/m9/env9.sh
if [ -e "$Z/freeze.json" ]; then
    python "$N/freeze9.py"
    exit
fi
test ! -e "$Z/normal/m9_00"
mkdir -p "$Z"/{normal,disturb,dev,lib,logs,evidence}
for name in depth intersect vertical; do test -r "$M5_LIB/$name.so"; done
python -B -c 'from common9 import hashes; print(hashes())'
g++ -O3 -std=c++17 -fPIC -shared "$N/separate9.cc" -o "$Z/lib/separate9.so"
TZ=Asia/Shanghai date -Iseconds
df -h "$Z"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
