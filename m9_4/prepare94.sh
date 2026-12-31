#!/usr/bin/env bash
# Use the existing M0 environment and M5/M7 collision libraries where available.
set -eo pipefail
source first-step/m9_4/env.sh
if [[ "$M5_LIB" == "$Z/lib" ]]; then
    flags=(-O3 -std=c++17 -fopenmp -fPIC -shared)
    g++ "${flags[@]}" -I/usr/include/eigen3 -march=native "$F/intersect.cc" -o "$M5_LIB/intersect.so"
    g++ "${flags[@]}" "$F/vertical.cc" -o "$M5_LIB/vertical.so"
    g++ "${flags[@]}" "$F/../m4/depth.cc" -o "$M5_LIB/depth.so"
fi
python -B "$D94/provenance94.py"
