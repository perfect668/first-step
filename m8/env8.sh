#!/usr/bin/env bash
# Source from the existing silr-enjade workspace.
export O="${O:-$PWD/results/m7_20261226T1444Z}"
export RGBD="${RGBD:-${O}_rgbd}"
source first-step/m7/env7.sh
export E="$PWD/first-step/m8"
export R="${R:-$PWD/results/m8_20261227T0544Z}"
export C8="${C8:-/dev/shm/m8-0544}"
export PYTHONPATH="$E:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
