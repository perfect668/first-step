#!/usr/bin/env bash
# Source from the existing /root/gpufree-data/silr-enjade workspace.
set -euo pipefail
M=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
F=$(realpath "$M/../m5")
source "$M/../m0/env.sh"
export PYTHONPATH="$M:$F:$M/../m4:$M/../m1:$PWD/enjade/src"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p results
O=$(mktemp -d "$PWD/results/m6_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
export M F O M5_LIB="$O/lib"
mkdir -p "$M5_LIB"
echo "RESULTS $O"
python -B "$M/lock6.py" "$O"
bash "$M/../m0/info.sh" > "$O/environment.txt" 2>&1
flags=(-O3 -std=c++17 -fopenmp -fPIC -shared)
g++ "${flags[@]}" -I/usr/include/eigen3 -march=native "$F/intersect.cc" -o "$M5_LIB/intersect.so"
g++ "${flags[@]}" "$F/vertical.cc" -o "$M5_LIB/vertical.so"
g++ "${flags[@]}" "$F/../m4/depth.cc" -o "$M5_LIB/depth.so"
