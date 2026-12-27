#!/usr/bin/env bash
# From silr-enjade. This is an explicit one-off invocation, not a scheduler.
set -eo pipefail
source first-step/m9/env9.sh
exec python -u "$N/resume9.py" "$@"
