#!/usr/bin/env bash
# Source from the silr-enjade workspace used by M7 & M8.
source first-step/m8/env8.sh
export N="$PWD/first-step/m9"
export Z="${Z:-$PWD/results/m9_20261227T1439Z}"
export PYTHONPATH="$N:$PYTHONPATH"
export NUMEXPR_MAX_THREADS=1
