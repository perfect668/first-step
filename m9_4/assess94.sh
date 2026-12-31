#!/usr/bin/env bash
# Read-only with respect to physics. Rebuild derived evidence from a completed run.
set -eo pipefail
source first-step/m9_4/env.sh
(( $# > 0 )) || exit 2
for case94 in "$@"; do
    [[ "$case94" =~ ^[A-Za-z0-9_-]{1,40}$ ]] || exit 2
    test -s "$Z/$case94/raw.npz"
    for module94 in score94 audit94 diagnose94 decision94; do
        python -Bu "$D94/$module94.py" "$case94"
    done
    if [[ -s "$Z/$case94/grip.csv" ]]; then
        python -Bu "$D94/section94.py" "$case94"
    fi
    python -Bu "$D94/continuity94.py" --extract "$Z/$case94"
    python -Bu "$D94/verify94.py" "$Z/$case94"
done
