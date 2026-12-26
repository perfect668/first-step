#!/usr/bin/env bash
set -euo pipefail
mkdir "$O/pretest"
T="$O/pretest"
python -u "$F/episode.py" "$T/main" full | tee "$T/main.log"
python -u "$F/checks.py" "$M5_LIB" "$T/main" | tee "$T/main.check"
python -u "$M/smoke.py" "$T/main" "$T/four.json" 4 | tee "$T/four.log"
python -u "$M/smoke.py" "$T/main" "$T/solo.json" 1 | tee "$T/solo.log"
python -u "$M/validate6.py" "$T/zero" "$M/m6.json" "$T/main" | tee "$T/zero.log"
python -u "$M/reset6.py" "$T/restoration.json" | tee "$T/restoration.log"
python -u "$M/paired.py" "$O" --pretest
