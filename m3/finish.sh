#!/usr/bin/env bash
# Also usable for the retained simulation-only run.
set -euo pipefail
script=$(realpath "$(dirname "$0")")
source "$script/../m0/env.sh"
export PYTHONPATH="$script:$script/../m2:$script/../m1:$SILR_ROOT/enjade/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out=$(realpath "$1")
shift
python "$script/tables.py" "$out" "$out"
python "$script/analysis.py" "$out"
python "$script/diagnose.py" "$out"
if [[ ! -e "$out/extra_retry.csv" ]]; then python "$script/check_retries.py" "$out"; fi
python "$script/verify.py" "$out" --raw | tee "$out/verify.log"
if [[ -n "${M3_VERIFIED_MEDIA:-}" ]]; then
    # Optional reuse for an audited run whose four entire tracks are byte-identical.
    mkdir -p "$out/media"
    for sc in normal push; do
        for mode in direct mppi; do
            for f in trajectory.npz physics.csv; do
                rel="$sc/standard/$mode/$f"
                cmp "$out/$rel" "$M3_VERIFIED_MEDIA/$rel"
                sha256sum "$out/$rel" "$M3_VERIFIED_MEDIA/$rel" >> "$out/media/source.sha256"
            done
        done
        cp "$M3_VERIFIED_MEDIA/media/$sc.mp4" "$M3_VERIFIED_MEDIA/media/$sc.json" "$M3_VERIFIED_MEDIA/media/${sc}_"*.png "$out/media/"
        ffmpeg -v error -xerror -i "$out/media/$sc.mp4" -f null -
    done
else
    python "$script/side.py" "$out" normal &
    a=$!
    python "$script/side.py" "$out" push &
    b=$!
    wait "$a"
    wait "$b"
fi
python "$script/chart.py" "$out"
python "$script/export.py" "$out" "$out/review" "$@"
python "$script/verify.py" "$out/review"
python "$script/audit_sample.py" "$out/review" | tee "$out/review/audit_sample.log"
