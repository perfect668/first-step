#!/usr/bin/env bash
# Run from /root/gpufree-data/silr-enjade. This file is sourced by run.sh.
set -euo pipefail
M=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
base=$PWD
test "$(git -C enjade rev-parse HEAD)" = 8d4b3c334b4d2cdac0c2012a9de39143db673485
git -C enjade diff --quiet HEAD --
test "$(git -C ../CareSpace rev-parse HEAD)" = 28591e5e60e530a984f52b41e1f3969393228e67
source "$M/../m0/env.sh"
export PYTHONPATH="$M:$M/../m4:$M/../m1:$base/enjade/src"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$base/results"
O=$(mktemp -d "$base/results/m5_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
export M5_LIB="$O/lib"
mkdir "$M5_LIB"
echo "RESULTS $O"
python "$M/preflight.py" "$O"
bash "$M/../m0/info.sh" > "$O/environment.txt" 2>&1
flags=(-O3 -std=c++17 -fopenmp -fPIC -shared)
g++ "${flags[@]}" -I/usr/include/eigen3 -march=native "$M/intersect.cc" -o "$M5_LIB/intersect.so"
g++ "${flags[@]}" "$M/vertical.cc" -o "$M5_LIB/vertical.so"
g++ "${flags[@]}" "$M/../m4/depth.cc" -o "$M5_LIB/depth.so"

trial() {
    echo "Trial $1"
    if [ "$3" = 0 ]; then
        python -u "$M/episode.py" "$O/$1" "$2" | tee "$O/$1.log"
    else
        # The M4 guard can reject S0 before Episode has a return value.
        python -u "$M/offset.py" "$O/$1" "$3" | tee "$O/$1.log"
    fi
    python -u "$M/checks.py" "$M5_LIB" "$O/$1" | tee "$O/$1.check"
}
trial miss miss 0
trial short short 0
trial main full 0
# A failing standard acceptance check exits above. One run per fixed perturbation.
trial plus20 full 20
trial minus20 full -20
python "$M/preflight.py" "$O" --check
echo "CHECKED $O"
