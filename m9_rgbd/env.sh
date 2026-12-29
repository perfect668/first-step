#!/usr/bin/env bash
# Source from silr-enjade. Resolve paths before importing any M9 modules.
export O="$PWD/results/m7_20261226T1444Z" R="$PWD/results/m8_20261227T0544Z"
export RGBD="${O}_rgbd" H9="$PWD/results/m9_20261227T1439Z"
export D93="$PWD/first-step/m9_rgbd"
name93="${RUN93:-m9_rgbd_20261229T0917Z}"
[[ "$name93" =~ ^m9_rgbd_[A-Za-z0-9_-]{1,40}$ ]] || return 2
export Z="$PWD/results/$name93"
[[ ! -L "$Z" && "$(realpath -m "$Z")" != "$(realpath "$H9")" ]] || return 3
source first-step/m9/env9.sh
export PYTHONPATH="$D93:$PYTHONPATH" C8="$Z/tmp/m8"
export XDG_CACHE_HOME="$Z/tmp/cache" CUDA_CACHE_PATH="$Z/tmp/cuda"
export TORCH_HOME="$Z/tmp/torch" TRITON_CACHE_DIR="$Z/tmp/triton"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$Z/tmp"
export TZ=Asia/Shanghai
