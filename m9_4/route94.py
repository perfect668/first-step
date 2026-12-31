"""Short path first, then ingress and the full return, checked at physics rate."""

import numpy as np
from scipy.spatial.transform import Rotation
from agx94 import RELAXED
from path94 import Path, Blocked
from travel94 import outward
from recover94 import trial, inward

# A static geometry proxy only. The executed positions always come from EnJade.
CONTACT = 0.006


def check(stage, path, audit, q, mesh, cand, prefix="", short=False):
    for seg in path.parts:
        phase = seg.phase.removeprefix(prefix)
        J = seg.j
        shell = stage == "ingress" or phase in ("insert", "close", "press", "lift", "proof")
        if phase == "close":
            # Swept envelope of the free to load-bearing poses on the frozen observation.
            # This interpolation is only for collision screening, never a command signal.
            gap = np.linspace(2 * RELAXED, CONTACT, len(J))
        else:
            gap = np.where(seg.closed, CONTACT, 2 * RELAXED)
        hits = audit.hits(J, gap, q if shell else None, mesh["faces"])
        if not (hits >= 0).any():
            continue
        if shell and phase in ("close", "press", "lift", "proof"):
            # Only an inner finger touching its selected patch is admissible.
            rr, cc = np.nonzero((hits >= 0) & audit.contact)
            tri = mesh["faces"][hits[rr, cc]]
            allowed = np.min(np.linalg.norm(mesh["uv"][tri] - cand.anchor, axis=2), axis=1) < 0.04
            hits[rr[allowed], cc[allowed]] = -1
        if (hits >= 0).any():
            i = np.flatnonzero((hits >= 0).any(1))[0]
            raise Blocked(
                seg.phase,
                "collision",
                step=int(i),
                pairs=audit.names(hits),
                j=J[i],
                triangles=hits[i][hits[i] >= 0],
            )


def grasp_trial(ik, hz, j, b, second, fixed, shift=None):
    g = b.goal()
    pre = "re_" if second else ""
    if second:
        lift = trial(b) if shift is None else trial(b, shift)
    else:
        lift = g.copy()
        lift[:3, 3] += [0.0, -0.028, 0.050]
        lift[:3, :3] = (
            Rotation.from_rotvec(b.grasp.tangent * np.deg2rad(-34.0)).as_matrix() @ g[:3, :3]
        )
    path = Path(ik, hz, j, 0, fixed)
    path.line(pre + "insert", g, 0.83 if second else 0.81)
    path.still(pre + "close", 0.41, 1)
    path.still(pre + "press", 0.20)
    path.line(pre + "lift", lift, 0.92 if second else 0.90)
    path.still(pre + "proof", 0.18)
    return path


def quality(path):
    J = np.concatenate([p.j for p in path.parts])
    k = path.ik.k
    margin = np.minimum(J - k.lo, k.hi - J)
    travel = np.abs(np.diff(np.vstack([path.start, J]), axis=0)).sum(0)
    return dict(
        mm=max(seg.mm.max() for seg in path.parts),
        deg=max(seg.deg.max() for seg in path.parts),
        speed_ratio=max(seg.ratio for seg in path.parts),
        margin_rad=margin.min(),
        travel_rad=travel.sum(),
        steps=len(J),
    )


def approach(ik, hz, cur, j, b, second, middle):
    init = Path(ik, hz, cur, 0)
    if second:
        if middle is not None:
            init.joint("re_mid", np.array(middle), 2.0)
        init.joint("re_approach", j, 3.2)
    else:
        init.joint("approach", j, 2.45)
    return init


def transit(path, b, second, config):
    start = len(path.parts)
    if second:
        inward(path, b.goal()[:3, 3], **config)
    else:
        outward(path, b.goal()[:3, 3], **config)
    more = Path(path.ik, path.hz, path.parts[start - 1].j[-1], 1)
    more.parts = path.parts[start:]
    assert more.parts[-1].closed[-1] == 0
    return more
