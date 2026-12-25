#!/usr/bin/env bash
# From the existing silr-enjade workspace, with its isolated M0 build.
set -euo pipefail
script=$(realpath "$(dirname "$0")")
source "$script/../m0/env.sh"
export PYTHONPATH="$SILR_ROOT/enjade/src:$script"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p results
out=$(mktemp -d "$SILR_ROOT/results/m1_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
echo "RESULTS $out"
bash "$script/../m0/info.sh" >"$out/environment.txt" 2>&1
python "$script/measure.py" "$out"
python "$script/replay.py" "$out"
python "$script/verify.py" "$out" --raw
