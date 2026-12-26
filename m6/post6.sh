#!/usr/bin/env bash
# Post-processing only. No controller parameter or source episode is modified.
set -euo pipefail
M=$(realpath "$(dirname "$0")")
O=$(realpath "$1")
F=$(realpath "$M/../m5")
source "$M/../m0/env.sh"
export M F O M5_LIB="$O/lib"
export PYTHONPATH="$M:$F:$M/../m4:$M/../m1:$PWD/enjade/src"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$M/lock6.py" "$O" --check
python - "$O" <<'PY'
import sys
from pathlib import Path
from lock6 import read
root = Path(sys.argv[1])
runs = read(root/'runs.json')
assert len(runs)==10 and all(r['returncode']==0 and 'result' in r for r in runs)
assert all((root/r['case']/'pair.json').exists() for r in runs)
PY
analysis() {
    python -u "$M/selftest6.py" "$O"
    python -u "$M/witness6.py" "$O" | tee "$O/witness.log"
    python -u "$M/reorder6.py" "$O" | tee "$O/reorder.log"
    python -u "$M/release6.py" "$O" | tee "$O/forecast.log"
    python -u "$M/branch6.py" "$O" | tee "$O/branches.log"
}
media() {
    OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 OMP_WAIT_POLICY=PASSIVE \
      python -u "$M/film6.py" "$O" | tee "$O/render.log"
}
review() {
    opts=()
    if [ -n "${M6_DEVELOPMENT:-}" ]; then
        opts=(--development "$M6_DEVELOPMENT")
    fi
    dst=${M6_REVIEW:-"$O/review"}
    python -u "$M/export6.py" "$O" "$dst" "${opts[@]}"
    python -u "$M/verify6.py" "$dst" --raw "$O" | tee "$O/verification.log"
    echo "Verified $dst"
}
case "${2:-full}" in
    full) analysis; media; review ;;
    analysis) analysis ;;
    media) media ;;
    review) review ;;
    *) echo 'Pass full, analysis, media or review.' >&2; exit 2 ;;
esac
