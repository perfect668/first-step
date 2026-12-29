#!/usr/bin/env bash
set -eo pipefail
source first-step/m9_rgbd/env.sh
mkdir -p "$Z"/{qa,tmp,lib,logs,clips,dev,offline,archive}
for lib in depth vertical intersect; do test -f "$M5_LIB/$lib.so"; done
function build93 {
    local file="$1" tag="$2"
    shift 2
    local file93="$Z/lib/$tag.so"
    local mark93="$(sha256sum "$file" | cut -c1-64)"
    if test -s "$file93.sha256" && test -s "$file93"; then
        if test "$(cat "$file93.sha256")" == "$mark93";then return;fi
        test ! -e "$Z/freeze.json"
    fi
    g++ -O3 -std=c++17 -fPIC -shared "$@" "$file" -o "$file93.$$.part"
    mv "$file93.$$.part" "$file93"
    echo "$mark93" >"$file93.sha256"
}
build93 "$N/separate9.cc" separate9
build93 "$D93/surface93.cc" surface93 -I/usr/include/eigen3 -DEIGEN_DONT_PARALLELIZE -DNDEBUG
build93 "$D93/guard93.cc" guard93
sha256sum "$Z"/lib/*.so
