#!/usr/bin/env bash
# Manual independent reproduction only. Never repurpose the sealed overnight run.
set -eo pipefail
if [ "$#" -lt 1 ] || [[ ! "$1" =~ ^[a-zA-Z0-9_-]{1,30}$ ]]; then
    echo "usage: bash first-step/m9/reproduce9.sh RUN_NAME [--check | --first | --all]" >&2
    exit 2
fi
export Z="$PWD/results/replay_m9_$1"
shift
source first-step/m9/env9.sh
exec python -Bu "$N/reproduce9.py" "$@"
