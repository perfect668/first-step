#!/usr/bin/env bash
# Manual reproduction of the preflight evidence inside a fresh results tree.
# Requires the one local Estimator process (eye9.py). Do not run alongside trials.
set -eo pipefail
source first-step/m9/env9.sh
test ! -e "$Z/freeze.json"
test -S "$Z/eye.sock"
mkdir -p "$Z/dev"
python "$N/windows9.py"
python "$N/compare9.py"
for how in raw truth conditioned; do
    for case in fold held pull spread; do
        python "$N/probe9.py" "$case" "$how"
    done
done
python "$N/gap9.py" > "$Z/dev/gap9.log"
python "$N/trial9.py" first CD normal tr00 ab01 ab02 ab05
python "$N/trial9.py" first A disturb ab02
python "$N/trial9.py" first AB normal ab02
python "$N/diagnostic9.py" positive
python "$N/hidden9.py" positive
python "$N/freeze9.py" --seal
