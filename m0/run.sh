#!/usr/bin/env bash
# Run from the workspace root containing enjade/, deps/ and first-step/.
set -euo pipefail
m0=$(realpath "$(dirname "$0")")
source "$m0/env.sh"
cd enjade
exec python -u "$m0/bench.py"
