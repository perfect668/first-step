#!/usr/bin/env bash
# Explicit foreground call only. Default: read the upcoming case list.
set -eo pipefail
source first-step/m9/env9.sh
exec python -Bu "$N/followon9.py" "$@"
