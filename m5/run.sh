#!/usr/bin/env bash
# One command for the approved server workspace. Always creates a fresh result directory.
set -euo pipefail
source "$(dirname "$0")/trials.sh"
(
    export OMP_THREAD_LIMIT=2 OMP_WAIT_POLICY=PASSIVE
    for n in main miss short plus20 minus20; do
        if [ "$n" = plus20 ] || [ "$n" = minus20 ]; then
            if ! grep -q '"S2"' "$O/$n/states.json"; then
                continue
            fi
        fi
        python -u "$M/movie.py" "$O/$n" "$n" "$M5_LIB/vertical.so" | tee "$O/$n.render"
    done
)
python "$M/figures.py" "$O"
python "$M/export.py" "$O"
python "$M/verify.py" "$O/review" --raw "$O" | tee "$O/verification.log"
echo "Verified $O/review"
