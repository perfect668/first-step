"""Bed-space rules for upward clearance, crossing the knee, and releasing."""

import numpy as np
from motion import bend
from policy import pose
from scipy.spatial.transform import Rotation


def outward(
    path,
    p,
    put=(0.165, 0.345, 0.994),
    turn=-32.0,
    h=1.235,
    rolls=(0.0, 0.0, 0.0),
    knee=0.464,
    pivot=(0.426, 0.124, 1.154),
    timing=1.0,
    tilt=(-76.0, -84.0, -92.0),
    toss=None,
    toe=0.0,
    rim=None,
    lift_shift=None,
    pause=0.0,
    rim_pitch=-62.0,
    orient=None,
):
    def go(label, point, pitch, yaw, base, sec, seed):
        guide = np.r_[base, seed]
        if orient is not None and label in orient:
            yaw = orient[label]
        t = pose(point, pitch, yaw)
        roll = dict(to_knee=rolls[0], turn=rolls[1], place=rolls[2], release=rolls[2] * 0.40)
        t[:3, :3] = (
            t[:3, :3] @ Rotation.from_euler("y", roll.get(label, 0.0), degrees=True).as_matrix()
        )
        path.line(
            label,
            t,
            sec * timing if label in ("turn", "to_knee", "place", "clear_rim") else sec,
            ref=guide,
        )

    if lift_shift is None:
        lift_shift = [-0.005 + toe * 0.48, -0.032, 0.135]
    if rim is None:
        rim = [p[0] - 0.026 + toe, -0.265, 1.045]
    go(
        "lift_edge",
        p + lift_shift,
        -40.0,
        0.0,
        bend(-0.74, 0.60),
        1.18,
        [0.25, 0.85, 0.95, 1.7, -1.4, -0.1, 0.1],
    )
    go(
        "clear_rim",
        rim,
        rim_pitch,
        -4.0,
        bend(-0.52, 0.40),
        1.32,
        [1.2, 0.64, 0.4, 1.83, -0.5, 0.3, 0.9],
    )
    if pause:
        path.still("rim_wait", pause)
    go(
        "to_knee",
        [knee, -0.086, h],
        tilt[0],
        turn * 0.32,
        bend(-0.38, 0.43, yaw=0.18),
        1.55,
        [1.93, 0.8, -0.95, 1.42, 0.18, 0.07, 0.7],
    )
    go(
        "turn",
        pivot,
        tilt[1],
        turn * 0.68,
        bend(-0.26, 0.63, yaw=0.57),
        1.65,
        [1.97, 0.8, -1.2, 1.0, 0.6, 0.4, 1.05],
    )
    go(
        "place",
        put,
        tilt[2],
        turn,
        bend(-0.148, 0.772, lean=0.303, yaw=0.85),
        2.15,
        [2.0, 0.62, -1.38, 0.9, 0.6, 0.62, 1.05],
    )
    if toss is not None:
        from dataclasses import replace

        part = path.parts.pop()
        n = int(len(part.j) * toss)
        for key, sl, toggle in [("place", slice(None, n), 1), ("open", slice(n, None), 0)]:
            path.parts.append(
                replace(
                    part,
                    phase=key,
                    j=part.j[sl],
                    closed=np.full(len(part.j[sl]), toggle, np.uint8),
                    tip=part.tip[sl],
                    goal=part.goal[sl],
                    mm=part.mm[sl],
                    deg=part.deg[sl],
                )
            )
        path.closed = 0
        path.still("free", 0.15)
    else:
        path.still("hold", 0.18)
        path.still("open", 0.49, 0)
    go(
        "release",
        np.array(put) + [0.006, -0.024, 0.060],
        -94.0,
        turn * 0.68,
        bend(-0.148, 0.772, lean=0.303, yaw=0.85),
        0.62,
        [2.0, 0.62, -1.38, 0.9, 0.6, 0.62, 1.05],
    )
    go(
        "clear_fold",
        [0.19, 0.26, 1.119],
        -88.0,
        22.0,
        bend(-0.167, 0.753, lean=0.20, yaw=0.80),
        1.24,
        [2.0, 0.66, -1.28, 1.04, 0.45, 0.55, 1.1],
    )
    go(
        "return",
        [0.31, 0.045, 1.155],
        -82.0,
        13.0,
        bend(-0.32, 0.58, yaw=0.53),
        1.45,
        [2.0, 0.9, -1.2, 1.03, 0.54, 0.4, 0.96],
    )
    go(
        "withdraw",
        [0.405, -0.16, 1.13],
        -67.0,
        6.0,
        bend(-0.35, 0.33, yaw=0.14),
        1.36,
        [1.72, 0.84, -0.65, 1.53, 0.1, 0.18, 0.7],
    )
    go(
        "outside",
        [0.455, -0.4, 1.026],
        -46.0,
        0.0,
        bend(-0.48, 0.25),
        1.49,
        [0.34, 0.61, 0.47, 1.84, -0.65, -0.25, 0.60],
    )
