"""Archived train-only failure comparison, independent of execute94.

The coarse and refined worlds each get a natural drop. The archived input
contains joint commands, Cartesian references for error measurements and
a binary switch. It contains no cloth state or slider feedback.
"""

from pathlib import Path
import argparse
import tempfile
import csv
import numpy as np
from core94 import HERE, Z, read, dump, sha

CASES = {"f10": -8.0, "r10b": -25.0}
ANCHOR = np.array([1.365, 0.0])


def extract(root):
    from score94 import measure
    from verify94 import verify

    directory = Z / "mesh_checks"
    directory.mkdir(exist_ok=True)
    tag = root.name
    mesh = np.load(root / "mesh.npz")
    d = np.load(root / "raw.npz")
    assert read(root / "scene.json")["id"] == "tr00"
    np.testing.assert_allclose(mesh["uv"][np.array([45, 46]) * 31].mean(0), ANCHOR)
    use = ~np.isin(d["phase"], ["S0", "S1"])
    inputs = {k: d[k][use] for k in ("phase", "closed", "j", "goal")}
    assert (d["drive"][d["closed"] == 1] == -10).all()
    dest = directory / (tag + ".npz")
    np.savez_compressed(dest, **inputs)
    links = ("mesh.npz", "raw.npz", "steps.json", "scene.json", "config.json", "interactions.npz")
    with tempfile.TemporaryDirectory(dir=Z / "tmp") as scratch:
        work = Path(scratch) / tag
        work.mkdir()
        for item in links:
            (work / item).symlink_to((root / item).resolve())
        info = measure(work, [dict(side="near", anchor=ANCHOR)])
        verify(work)
        with (work / "grip.csv").open() as f:
            rows = list(csv.DictReader(f))
    g = info["grips"][0]
    cp = g["checkpoints"]
    held = [x for x in rows if cp["close"]["tick"] <= int(x["tick"]) < g["open_command"]]
    first = next((x for x in held if not x["depth_mm"] or x["two_pads"] == "False"), None)
    record = dict(
        scene=info["case"],
        source=str(root),
        inputs_sha256=sha(dest),
        raw_sha256={f: sha(root / f) for f in links},
        vertices=len(mesh["rest"]),
        triangles=len(mesh["faces"]),
        anchor_m=ANCHOR,
        roll_deg=CASES[tag],
        aim_mm=13.0,
        coverage=info["coverage"],
        results=g,
        first_missing=first,
    )
    dump(directory / (tag + ".json"), record)
    print(tag, "first loss", first)


def run(tag):
    from run94 import Run
    from path94 import Segment
    from ik94 import err, forward

    folder = HERE / "evidence/mesh_checks"
    file = folder / (tag + ".npz")
    assert sha(file) == read(folder / (tag + ".json"))["inputs_sha256"]
    d = dict(np.load(file, allow_pickle=False))
    assert set(d) == {"phase", "j", "goal", "closed"}
    r = Run(tag, "tr00", refine=tag == "r10b")
    try:
        r.wait("S0")
        changes = np.flatnonzero(d["phase"][1:] != d["phase"][:-1]) + 1
        for ix in np.split(np.arange(len(d["phase"])), changes):
            J = d["j"][ix]
            k = r.ik.k
            tip = forward(k, J, np.zeros(len(ix)))[k.r.flange] @ k.r.tool
            goal = d["goal"][ix]
            mm, deg = err(tip, goal)
            ratio = np.max(abs(np.diff(np.vstack((r.j, J)), axis=0)) * r.hz / k.speed)
            r.segment(
                Segment(str(d["phase"][ix[0]]), J, d["closed"][ix], tip, goal, mm, deg, ratio)
            )
        r.wait("S1")
    finally:
        dump(r.out / "plan.json", dict(selected=[dict(side="near", anchor=ANCHOR)]))
        r.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("cases", nargs="+", choices=list(CASES))
    a = parser.parse_args()
    for tag in a.cases:
        if a.extract:
            extract(Z / tag)
        else:
            run(tag)
