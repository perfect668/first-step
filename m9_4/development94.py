"""Reproduce the two bedside controls and the original train-only tr00 demonstration.

The tr00 demonstration used two specific survey stations. Each frame is observed
live. The four validation runs use execute94.py and a multi-candidate selector.
"""

import argparse
import numpy as np
from scipy.spatial.transform import Rotation
from core94 import HERE, read, dump
from agx94 import RELAXED
from run94 import Run
from motion import unit, basis, tf
from edge94 import Clearance, Candidate, edge_local
from path94 import Path
from planner94 import FAR, SIDE
from recover94 import trial, inward
from travel94 import outward


def bedside(r, tag):
    controls = tag != "l01"
    miss = tag == "b11"
    if controls:
        from ik94 import IK

        r.ik = IK(r.ik.k, bedside_control=True)
    cfg = read(HERE / "development94.json")["first"]
    i = 43 if controls else cfg["near"]
    angle = (-8.0 if miss else 0.0) if controls else cfg["tilt"]
    aim = 0.013 if controls else cfg["aim"]
    q = r.q.astype(float)
    edge = r.m["near"][i : i + 2]
    p = q[edge].mean(0)
    u = q[edge + 1].mean(0) - p
    t = unit(q[edge[1]] - q[edge[0]])
    R = basis(-t, Rotation.from_rotvec(t * np.deg2rad(angle)).apply(u))
    offset = 0.0 if controls else (aim - 0.005) * (u @ R[:, 1] / (u @ R[:, 2]))
    xyz = p + R[:, 2] * aim
    if not controls:
        xyz += R[:, 1] * offset
    g = tf(xyz + [0.0, -0.066 if miss else 0.0, 0.0], R)
    pre = g.copy()
    pre[:3, 3] -= R[:, 2] * 0.057
    lift = g.copy()
    lift[:3, 3] += [0.0, -0.028, 0.05]
    lift[:3, :3] = Rotation.from_rotvec(t * np.deg2rad(-34.0)).as_matrix() @ R
    if controls:
        seed = r.ik.solve(g, SIDE, reg=0.004)[0]
    else:
        seed = np.array(cfg["guide"])
    j, mm, deg, _ = r.ik.solve(pre, seed, reg=0.004)
    assert mm < 0.55 and deg < 0.26
    a = Path(r.ik, r.hz, j, 0)
    a.line("insert", g, 0.81)
    a.still("close", 0.41, 1)
    a.still("press", 0.20)
    a.line("lift", lift, 0.90)
    a.still("proof", 0.18)
    if controls:
        move = lift.copy()
        move[:3, 3] += [-0.051, -0.006, 0.008]
        leave = move.copy()
        leave[:3, 3] += [0, -0.080, 0.025]
        a.line("carry", move, 0.88)
        a.still("hold", 0.14)
        a.still("open", 0.39, 0)
        a.line("withdraw", leave, 0.92)
        a.still("out", 0.8)
    else:
        outward(a, g[:3, 3], **cfg["route"])
    start = r.path()
    start.joint("approach", j, 2.45)
    return (
        start,
        a,
        dict(
            side="near",
            index=i,
            anchor=r.m["uv"][edge].mean(0),
            tilt=angle,
            aim=aim,
            miss_offset_m=-0.066 if miss else 0.0,
        ),
    )


def second_grip(r):
    cfg = read(HERE / "development94.json")["second"]
    q = r.q.astype(float)
    i = cfg["near"]
    g, u = edge_local(q, r.m, "near", i)
    b = Clearance(r.c, q, r.m).sweep(
        Candidate(g, "near", i, u, cfg["tilt"], -1, cfg["aim"], 0.0, "")
    )
    assert b.reserve > 0
    j, mm, deg, _ = r.ik.solve(b.pregrasp(), FAR, reg=0.004, steps=40)
    assert mm < 0.55 and deg < 0.26
    a = Path(r.ik, r.hz, j, 0)
    a.line("re_insert", b.goal(), 0.83)
    a.still("re_close", 0.41, 1)
    a.still("re_press", 0.20)
    a.line("re_lift", trial(b), 0.92)
    a.still("re_proof", 0.18)
    inward(a, b.goal()[:3, 3], **cfg["route"])
    start = r.path()
    start.joint("re_mid0", np.array(cfg["mid"]), 2.0)
    start.joint("re_approach", j, 3.2)
    return start, a, b.log()


def check(r, start, short):
    for seg in start.parts + short.parts:
        watch = seg.phase in ("approach", "insert", "re_mid0", "re_approach", "re_insert")
        hits = r.audit.hits(
            seg.j, np.where(seg.closed, 0.006, 2 * RELAXED), r.q if watch else None, r.m["faces"]
        )
        assert (hits < 0).all(), (seg.phase, r.audit.names(hits))


def run(tag):
    r = Run(tag, "tr00")
    chosen = []
    try:
        r.wait("S0")
        a, b, obj = bedside(r, tag)
        check(r, a, b)
        chosen.append(obj)
        r.play(a, b)
        if tag == "l01":
            r.wait("S1")
            a, b, obj = second_grip(r)
            check(r, a, b)
            chosen.append(obj)
            r.play(a, b)
            r.wait("S2")
    finally:
        dump(r.out / "plan.json", dict(selected=chosen))
        r.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+", choices=("b10", "b11", "l01"))
    for name in p.parse_args().tags:
        run(name)
