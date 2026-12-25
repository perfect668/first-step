#!/usr/bin/env bash
# Run from the existing silr-enjade workspace. Do not rebuild EnJade.
set -euo pipefail
script=$(realpath "$(dirname "$0")")
source "$script/../m0/env.sh"
export PYTHONPATH="$SILR_ROOT/enjade/src:$script/../m1:$script"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p results
out=$(mktemp -d "$SILR_ROOT/results/m2_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
echo "RESULTS $out"
bash "$script/../m0/info.sh" >"$out/environment.txt" 2>&1
(cd "$script" && sha256sum config.json fold.py rule.py score.py ../m1/{h1.py,cloth.py,scene.json}) > "$out/inputs.sha256"
python -u "$script/fold.py" "$out" 2>&1 | tee "$out/simulation.log"
(cd "$script" && sha256sum --check "$out/inputs.sha256")
python -u "$script/recheck.py" "$out"
python "$script/report.py" "$out"
pids=()
for c in standard x_plus x_minus rot_plus rot_minus; do
    if [[ -f "$out/$c/trajectory.npz" ]]; then
        python -u "$script/movie.py" "$out" --case "$c" &
        pids+=("$!")
    fi
done
for job in "${pids[@]}"; do wait "$job"; done
python -u "$script/verify.py" "$out" --raw | tee "$out/verify.log"
python "$script/export.py" "$out" "$out/review"
