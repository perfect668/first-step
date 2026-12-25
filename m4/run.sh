#!/usr/bin/env bash
# From the SILR workspace, with the existing CareSpace and EnJade installations.
set -euo pipefail
M=$(realpath "$(dirname "$0")")
base=$PWD
care=$base/../CareSpace
test -d "$care/mj41"
test "$(git -C enjade rev-parse HEAD)" = 8d4b3c334b4d2cdac0c2012a9de39143db673485
git -C enjade diff --quiet HEAD --
mkdir -p results
O=$(mktemp -d "$base/results/m4_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
echo "RESULTS $O"
(
    cd "$care"
    git rev-parse HEAD
    env -u PYTHONPATH -u PYTHONHOME MUJOCO_GL=egl ../.envs/carespace-mj41/bin/python -B "$M/legacy.py" "$O/legacy"
) | tee "$O/legacy.log"
source "$base/first-step/m0/env.sh"
export PYTHONPATH="$M:$M/../m1:$base/enjade/src"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash "$M/../m0/info.sh" > "$O/environment.txt" 2>&1
python -u "$M/simulation.py" "$O/probe.json" | tee "$O/probe.log"
python -u "$M/suite.py" "$O" | tee "$O/suite.log"
python "$M/reach.py" "$O" | tee "$O/reach.log"
python "$M/contact_check.py" "$O" | tee "$O/contact.log"
python "$M/stills.py" "$O"
python -u "$M/contrast.py" "$O" > "$O/contrast.log" &
pid=$!
python -u "$M/movie4.py" "$O" | tee "$O/render.log"
wait "$pid"
python "$M/export.py" "$O"
python "$M/verify.py" "$O/review" --raw "$O" | tee "$O/review/audit.log"
echo "DONE $O/review"
