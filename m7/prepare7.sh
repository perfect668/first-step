#!/usr/bin/env bash
set -euo pipefail
source first-step/m7/env7.sh
mkdir -p "$M5_LIB"
python -B "$M/split7.py"
python -B "$M/lock7.py" init
bash first-step/m0/info.sh >"$O/environment.txt" 2>&1
flags=(-O3 -std=c++17 -fopenmp -fPIC -shared)
g++ "${flags[@]}" -I/usr/include/eigen3 -march=native "$F/intersect.cc" -o "$M5_LIB/intersect.so"
g++ "${flags[@]}" "$F/vertical.cc" -o "$M5_LIB/vertical.so"
g++ "${flags[@]}" "$M/../m4/depth.cc" -o "$M5_LIB/depth.so"
echo LIBRARIES_READY
