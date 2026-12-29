#!/usr/bin/env bash
# One finite block with a fixed seed; this entry does not create a service at boot.
# Run in /root/gpufree-data/silr-enjade; RUN93 names a separate output directory.
set -eo pipefail
: "${RUN93:?choose a new m9_rgbd_... result name for replay or specify the current one for resume}"
source first-step/m9_rgbd/env.sh
NCPU93="${JOBS93:-6}"
STAGE93="${1:-all}"
case "$STAGE93" in
    all) test ! -e "$Z" || { echo 'Existing output; use resume for an already frozen block.'; exit 1; };;
    resume|review) test -s "$Z/freeze.json";;
    *) echo 'usage: bash first-step/m9_rgbd/reproduce93.sh [all|resume|review]';exit 2;;
esac
run93() {
    local entry=$1
    shift
    python -Bu "$D93/$entry.py" "$@"
}
function inspect93 {
    run93 freeze93 --check
    run93 paired93 --deep
    run93 evaluate93
    if test -f "$D93/reduce93.py";then run93 reduce93 train validation comparison -j "$NCPU93";fi
    if test -f "$D93/summarize93.py";then run93 summarize93;fi
}
if test "$STAGE93" = review;then inspect93;exit;fi
if test "$STAGE93" = all;then
    bash "$D93/compile.sh"
    run93 inventory
    run93 align93
    run93 draw93 --reproduce
    "$TRAIN_PY" -Bu "$D93/prior93.py" train validation
fi
owned93=''
stop_owned93() {
    if test -n "$owned93" && kill -0 "$owned93" 2>/dev/null; then
        kill -TERM "$owned93";wait "$owned93" || true
    fi
}
trap stop_owned93 EXIT
if ! test -S "$Z/eye.sock";then
    "$TRAIN_PY" -Bu "$N/eye9.py" >>"$Z/logs/eye_replay.log" 2>&1 &
    owned93=$!
    for i in $(seq 1 180);do
        if test -S "$Z/eye.sock" && test -s "$Z/eye.json";then break;fi
        kill -0 "$owned93"
        sleep 1
    done
    test -S "$Z/eye.sock"
fi
if test "$STAGE93" = all;then
    for s in train validation;do run93 forks93 "$s";done
    run93 clips93 train validation -j "$NCPU93"
    run93 clipdata93 --dense train validation
    run93 bench93 sweep2 train --sweep --workers "$NCPU93"
    run93 bench93 mix2 train --sweep mix --workers "$NCPU93"
    run93 choice93
    run93 geostudy93
    run93 geostudy93 --protected
    run93 diagnostic93 guard2 train validation -j "$NCPU93"
    run93 diagnostic93 guard3 train validation --passes 3 -j "$NCPU93"
    for g in G0 G1 G2 G3;do
        extra=()
        if test "$g" = G0 || test "$g" = G3;then extra=(--full);fi
        run93 resources93 gpilot"$g" python -Bu "$D93/online93.py" gpilot tr00 "$g" "${extra[@]}"
    done
    run93 regression93 stock gpilot tr00 G0
    for g in G0 G3;do run93 regression93 swap gpilot tr00 "$g";done
    run93 evaluate93 --dev gpilot
    run93 paired93 --dev gpilot --deep
    # The released source digest list pins the protocol independently of git metadata.
    version93=$(python -B -c 'from freeze93 import *; e=read(D/"evidence/freeze.json");assert e["sources"]==code();print(e["commit"])')
    run93 freeze93 "$version93"
fi
run93 freeze93 --check
if ! test -s "$Z/prior_comparison.csv";then "$TRAIN_PY" -Bu "$D93/prior93.py" comparison;fi
if ! test -s "$Z/dev/history_review/matrix.csv";then
    run93 forks93 history
    run93 clips93 history -j "$NCPU93"
    run93 clipdata93 --dense history
    run93 diagnostic93 history_review history -j "$NCPU93"
fi
run93 batch93
run93 offline93 train validation comparison -j "$NCPU93"
inspect93
