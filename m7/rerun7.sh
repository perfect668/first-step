#!/usr/bin/env bash
# Invoke from silr-enjade, in a fresh experiment root or a completed stage.
set -euo pipefail
: "${O:?Set O to an absolute path in results/ for the experiment}"
export O
source first-step/m7/env7.sh
export RGBD="${RGBD:-${O}_rgbd}" OMP_WAIT_POLICY=PASSIVE
stage="${1:-help}"
export M7_RENDER_WORKERS="${M7_RENDER_WORKERS:-5}"
workers="${M7_CAMERA_WORKERS:-6}"
out="$O/bundle/m7/evidence"
run7() { python -Bu "$M/$1.py" "${@:2}"; }
pilot7() {
    bash "$M/prepare7.sh"
    run7 run7 tr00 A "$O/teacher/tr00" --raw
    run7 expert7
    "$TRAIN_PY" -Bu "$M/train7.py" pilot --pilot --steps 4000 --save 2000 --cloth .08
    run7 run7 tr00 B "$O/pilot/early" --model "$O/training/pilot/step2000.npz" --raw
    run7 run7 tr00 B "$O/pilot/direct" --model "$O/training/pilot/step4000.npz" --raw
    "$TRAIN_PY" -Bu "$M/train7.py" pilot2 --pilot --steps 6500 --save 3500 --cloth .04
    run7 run7 tr00 B "$O/pilot/second" --model "$O/training/pilot2/step6500.npz" --raw
    run7 camera7 "$O/teacher/tr00" "$O/alignment/proposed" --sample
    run7 camera7 "$O/teacher/tr00" "$O/alignment/oblique" --sample --oblique
}
fit7() {
    run7 series7 collect
    run7 pack7 initial
    run7 tune7 tune bc
    run7 tune7 collect round1 bc
    run7 tune7 tune online round1
    run7 tune7 tune regular round1 --recipe "$M/config/regularized.json"
    local selected
    selected=$(run7 select7)
    run7 tune7 blind blind "$selected"
    run7 recover7
}
compare7() {
    local selected
    selected=$(run7 select7)
    run7 freeze7 test "$selected"
    run7 freeze7 freeze "$selected" blind
    run7 freeze7 compare
    run7 pack7 training
    run7 diagnose7
    run7 grip7
    run7 grip_pose7
    run7 grip_plot7
    run7 fig7
    run7 pack7 formal
    run7 grip_audit7 --write
    run7 board7
    run7 sections7 --render
    run7 stretch7 --evidence "$out" --write
}
sensors7() (
    export OMP_THREAD_LIMIT=1
    run7 capture7 --episodes teacher/tr00
    run7 exercise7 trial
    run7 capture7 --mode native --ticks 1812 2780 --episodes teacher/tr00
    run7 capture7 --mode native --ticks 1812 2780 --episodes teacher/tr00 \
        --calibration "$M/config/head_focal_example.json"
    run7 exercise7 replace
    run7 capture7 --episodes teacher/tr00 teacher/tr01 --mode native --ticks 1812 1852 --workers 2
    run7 capture7 --episodes teacher/tr00 teacher/tr01 --mode native --ticks 1812 1852 --workers 2 \
        --calibration "$M/config/orbbec_head_sdk_example.json" "$M/config/orbbec_head_mount_example.json" \
        "$M/config/head_focal_example.json"
    run7 camera_check7 --out "$out/cameras"
    if [[ ! -e "$out/cameras/sample" ]]; then
        run7 sample7 --episode teacher/tr00 --tick 2130 --out "$out/cameras/sample"
    fi
    run7 cal_preview7
    run7 quad7
    run7 capture7 --episodes all --workers "$workers"
    run7 contact_views7 --build
    run7 seek7 --suite --out "$out/cameras/readback.csv"
    run7 catalog7
)
films7() (
    export OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2
    run7 film7
    run7 fail7
)
audit7() {
    mkdir -p "$out/media"
    cp -a "$O/media/." "$out/media/"
    run7 pack7 raw
    run7 viewer7 --evidence "$out"
    run7 verify7 --evidence "$out" --raw "$O" --building
    run7 verify_rgbd7 --evidence "$out" --archive "$RGBD"
}
case "$stage" in
    pilot) pilot7 ;;
    fit) fit7 ;;
    compare) compare7 ;;
    sensors) sensors7 ;;
    films) films7 ;;
    audit) audit7 ;;
    all) pilot7; fit7; compare7; sensors7; films7; audit7 ;;
    *) echo 'Stages in order: pilot fit compare sensors films audit, or all' ;;
esac
