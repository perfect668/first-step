#!/usr/bin/env bash
# Run in the existing SILR workspace containing deps/, enjade/ and first-step/.
set -euo pipefail
source "$(dirname "$0")/prepare.sh"
bash "$M/baseline.sh"
python -u "$M/paired.py" "$O" | tee "$O/pairing.log"
bash "$M/post6.sh" "$O" full
