#!/usr/bin/env bash
set -euo pipefail
script=$(realpath "$(dirname "$0")")
source "$script/../m0/env.sh"
export PYTHONPATH="$script:$script/../m2:$script/../m1:$SILR_ROOT/enjade/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
test "$(git -C enjade rev-parse HEAD)" = 8d4b3c334b4d2cdac0c2012a9de39143db673485
git -C enjade diff --quiet HEAD --
(cd "$script/../m2" && sha256sum -c evidence/inputs.sha256)
mkdir -p results
out=$(mktemp -d "$SILR_ROOT/results/m3_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
echo "RESULTS $out"
bash "$script/../m0/info.sh" >"$out/environment.txt" 2>&1
python -u "$script/suite.py" "$out" | tee "$out/suite.log"
if [[ "${1:-}" != "--simulate-only" ]]; then
    bash "$script/finish.sh" "$out"
fi
