#!/usr/bin/env bash
# For a NEW result root only. Source first-step/m8/env8.sh in advance.
# Place the official ViT-S/14 checkpoint under $R/weights first.
set -euo pipefail
: "${R:?}" "${E:?}" "${DINO_SOURCE:?Set DINO_SOURCE to the pinned reference checkout}"
test -s "$R/weights/dinov2_vits14_pretrain.pth"
test ! -e "$R/evidence/freeze.json"
test ! -e "$R/dataset.npz"
test ! -e "$C8/cache.json"
mkdir -p "$R/evidence" "$C8"
df -h "$R" "$C8"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
python -Bu "$E/audit8.py"
python -Bu "$E/sampling8.py"
"$TRAIN_PY" -Bu "$E/decode8.py" fit --workers 8
python -Bu "$E/check8.py" --trial
python -Bu "$E/check8.py"
python -Bu "$E/visibility8.py" demo --jobs 6 --check
"$TRAIN_PY" -Bu "$E/encoder_check8.py" --reference "$DINO_SOURCE"
"$TRAIN_PY" -Bu "$E/pilot8.py" --batch 32 --steps 400
python -Bu "$E/visibility8.py" validation --jobs 6
python -Bu "$E/visibility8.py" train --jobs 6
python -Bu "$E/actions8.py" validation --check
python -Bu "$E/coverage8.py" validation --check
python -Bu "$E/regrasp8.py" validation --check
echo M8_PREPARED
