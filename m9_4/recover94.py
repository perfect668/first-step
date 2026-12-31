"""Transport from the exposed edge back toward the original foot corner."""

import numpy as np
from policy import pose
from motion import bend


def trial(cand, shift=(0.0, -0.014, 0.050)):
    T = cand.goal()
    T[:3, 3] += shift
    return T


def inward(
    path,
    p,
    via=(0.412, 0.068, 1.162),
    angle=-63.0,
    yaw=-52.0,
    spread=(0.584, -0.172, 1.113),
    foot=(0.722, -0.301, 0.999),
    release=(0.76, -0.374, 0.938),
    timing=1.0,
    wait=0.15,
    drape_pitch=-24.0,
    free=(-0.28, 0.63, 0.195, 1.15),
):
    def go(label, point, pitch, yaw, base, sec, seed):
        path.line("re_" + label, pose(point, pitch, yaw), sec * timing, ref=np.r_[base, seed])

    go(
        "free_fold",
        p + [0.042, -0.026, 0.177],
        -42.0,
        -81.0,
        bend(*free),
        1.3,
        [1.83, 0.76, -2.13, 1.36, 1.57, -0.54, 0.82],
    )
    go(
        "high",
        via,
        angle,
        yaw,
        bend(-0.27, 0.67, lean=0.12, yaw=0.75),
        1.65,
        [1.89, 0.72, -1.46, 1.13, 0.89, 0.25, 0.99],
    )
    go(
        "spread",
        spread,
        -56.0,
        -19.0,
        bend(-0.39, 0.36, yaw=0.24),
        1.75,
        [1.67, 0.68, -0.49, 1.61, -0.35, 0.13, 0.78],
    )
    go(
        "foot",
        foot,
        -38.0,
        -10.0,
        bend(-0.56, 0.40),
        1.65,
        [1.14, 0.77, 0.03, 1.52, -0.56, 0.02, 0.33],
    )
    if release is not None:
        go(
            "drape",
            release,
            drape_pitch,
            -8.0,
            bend(-0.73, 0.54),
            1.16,
            [0.53, 0.75, 0.54, 1.45, -1.0, -0.06, 0.02],
        )
    path.still("re_hold", wait)
    path.still("re_open", 0.42, 0)
    g = path.tip.copy()
    g[:3, 3] -= 0.065 * g[:3, 2]
    path.line("re_leave", g, 0.89)
    g[:3, 3] += [-0.032, -0.07, 0.043]
    path.line("re_clear", g, 0.94)
    path.joint("re_park", path.ik.k.park, 2.7)
