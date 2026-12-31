#!/usr/bin/env bash
# Source from silr-enjade. Everything generated lives in a new results tree.
export O="$PWD/results/m7_20261226T1444Z"
source first-step/m7/env7.sh
name94="${RUN94:-m9_4_20261230T0542Z}"
[[ "$name94" =~ ^m9_4_[A-Za-z0-9_-]{1,40}$ ]] || return 2
export D94="$PWD/first-step/m9_4" Z="$PWD/results/$name94"
[[ ! -L "$Z" ]] || return 3
mkdir -p "$Z"/{logs,tmp,lib}
for component in intersect vertical depth; do
    if [[ ! -s "$M5_LIB/$component.so" ]]; then
        export M5_LIB="$Z/lib"
        break
    fi
done
export PYTHONPATH="$D94:$PYTHONPATH" TMPDIR="$Z/tmp"
export XDG_CACHE_HOME="$Z/tmp/cache" CUDA_CACHE_PATH="$Z/tmp/cuda"
export MKL_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 TZ=UTC
