#!/usr/bin/env bash
# Run from silr-enjade after prepare94.sh. One invocation per original placement.
set -eo pipefail
source first-step/m9_4/env.sh
cases94=(va00 va01 va02 va03)
(( $# == 0 )) || exit 2
test -s "$Z/environment.json"
python -Bu - <<'PY'
from execute94 import frozen
from core94 import read, Z
print('frozen',frozen())
env=read(Z/'environment.json')
print('reference',env['reference'],'changed',env['drift'])
print('EnJade',env['enjade'],'CareSpace',env['carespace'])
PY
for case94 in "${cases94[@]}"; do
    if [[ -e "$Z/$case94" || -e "$Z/logs/$case94.log" ]]; then
        echo "Existing record $case94 in $Z. Use a new RUN94 for an independent reproduction." >&2
        exit 3
    fi
done
mkdir "$Z/validation"
rc94=0
for case94 in "${cases94[@]}"; do
    log94="$Z/logs/$case94.log"
    date -Is | tee "$Z/validation/$case94.start"
    echo "START $case94"
    case_status=0
    ( python -Bu "$D94/execute94.py" "$case94" &&
      bash "$D94/assess94.sh" "$case94" ) >"$log94" 2>&1 || case_status=$?
    printf '%s\n' "$case_status" >"$Z/validation/$case94.rc"
    date -Is >"$Z/validation/$case94.end"
    if (( case_status )); then
        rc94=1
        tail -20 "$log94"
    else
        grep -E '^(start |first |second |planning stopped|va.. (right calf|complete|grip)|grip [12] deep|  before_open)' "$log94" || true
    fi
done
exit "$rc94"
