#!/usr/bin/env bash
# Source from the existing silr-enjade workspace.
source first-step/m0/env.sh
M=$(realpath first-step/m7)
export M X="$PWD/first-step/m6" F="$PWD/first-step/m5"
export PYTHONPATH="$M:$X:$F:$PWD/first-step/m4:$PWD/first-step/m1:$PWD/enjade/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TRAIN_PY="${TRAIN_PY:-/root/gpufree-data/HexaShell/.venvs/bench-robotwin/bin/python}"
export M5_LIB="$O/lib"
