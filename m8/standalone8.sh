#!/usr/bin/env bash
# This is deliberately separate from the archive. Transfer only bare code,
# a fixed camera profile, the weights and one anonymous RGB8 image.
set -euo pipefail
test -f "$R/evidence/check_4175.png"
test -f "$R/weights/visual.pt"
sandbox=$(mktemp -d /tmp/m8-infer-XXXXXXXX)
cp "$E/model8.py" "$E/infer8.py" "$E/input8.py" "$R/calibration.json" "$R/weights/dinov2_vits14_pretrain.pth" "$R/weights/visual.pt" "$sandbox/"
cp "$R/evidence/check_4175.png" "$sandbox/frame.png"
(
    cd "$sandbox"
    env -i PATH=/usr/bin:/bin HOME="$sandbox" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        "$TRAIN_PY" -Bs infer8.py --rgb frame.png --calibration calibration.json --weights visual.pt \
        --dino dinov2_vits14_pretrain.pth --out result --benchmark 120 --device cuda
)
python -B "$E/isolation8.py" "$sandbox"
echo "ISOLATED $sandbox"
