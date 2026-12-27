#!/usr/bin/env bash
# cd to the workspace, source first-step/m8/env8.sh, then call this script.
# No training or comparison model selection is performed here.
set -euo pipefail
: "${R:?}" "${E:?}" "${O:?}" "${TRAIN_PY:?}"
runpool() {
    local pool="$1"
    test -f "$R/evidence/freeze.json"
    if [[ "$pool" == "comparison" ]]; then
        if ! test -f "$R/evidence/decode_comparison.csv"; then
            "$TRAIN_PY" -Bu "$E/decode8.py" comparison --workers 8
        fi
        if ! test -f "$R/evidence/rays_comparison.csv"; then
            python -Bu "$E/visibility8.py" comparison --jobs 7
        fi
    fi
    # Verify the independent truth path first, even for unsuccessful episodes.
    if [[ "$pool" != "demo" ]]; then
        python -Bu "$E/actions8.py" "$pool" --check
        python -Bu "$E/coverage8.py" "$pool" --check
        python -Bu "$E/regrasp8.py" "$pool" --check
    fi
    if ! test -f "$R/$pool/inference.json"; then
        "$TRAIN_PY" -Bu "$E/predict8.py" "$pool"
    else
        echo "Reuse locked RGB estimates for $pool"
    fi
    if [[ "$pool" != "demo" ]]; then
        python -Bu "$E/actions8.py" "$pool"
    fi
    python -Bu "$E/metrics8.py" "$pool"
    python -Bu "$E/coverage8.py" "$pool"
    python -Bu "$E/regrasp8.py" "$pool"
    python -Bu "$E/detail8.py" "$pool"
    echo "POOL_SCORED $pool"
}
diagnostics() {
    test -f "$R/evidence/freeze.json"
    test -f "$R/demo/inference.json"
    bash "$E/standalone8.sh"
    "$TRAIN_PY" -Bu "$E/latency8.py"
    "$TRAIN_PY" -Bu "$E/invariance8.py"
    python -Bu "$M/capture7.py" --episodes teacher/tr00 --mode control --ticks 4160 4190 --workers 1 \
        --out "$R/sensitivity" --calibration "$E/config/top_focal_103.json"
    if ! test -f "$R/evidence/refocus/sensitivity.json"; then
        "$TRAIN_PY" -Bu "$E/recal8.py" --capture "$R/sensitivity/m8-top-103/control-4160-4190/teacher/tr00" \
            --example 4175 --out "$R/evidence/refocus"
    fi
}
case "${1:-all}" in
    demo|comparison|validation) runpool "$1" ;;
    diagnostics) diagnostics ;;
    all)
        if ! test -f "$R/evidence/freeze.json"; then python -Bu "$E/freeze8.py"; fi
        runpool demo
        diagnostics
        runpool validation
        runpool comparison
        echo M8_MEASURED ;;
    *) echo "Choose all, demo, diagnostics, validation or comparison" >&2; exit 2 ;;
esac
