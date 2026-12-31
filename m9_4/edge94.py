"""Local pose interface and exposure screening in the bed frame, all lengths in metres."""

from dataclasses import dataclass, asdict
import numpy as np
from scipy.spatial.transform import Rotation
from geometry import load_scene
from simulation import hull
from motion import tf, basis, unit
from agx94 import RELAXED
from metrology94 import profile

AIM = 0.019  # additional insertion reserve after measured asymmetric slip
PRE = 0.057


@dataclass
class Grasp:
    p: np.ndarray
    tangent: np.ndarray
    inward: np.ndarray
    normal: np.ndarray
    span: float
    clearance: float
    confidence: float
    source: str

    def frame(self, tilt=0.0, flip=-1):
        axis = Rotation.from_rotvec(self.tangent * np.deg2rad(tilt)).apply(self.inward)
        return basis(self.tangent * flip, axis)


@dataclass
class Candidate:
    grasp: Grasp
    side: str
    index: int
    anchor: np.ndarray
    tilt: float
    flip: int
    aim: float
    reserve: float
    blocked_by: str
    pre: float = PRE
    bias: float = 0.0
    swivel: float = 0.0

    @property
    def key(self):
        key = f"{self.side}-{self.index:02d}-{self.tilt:+g}-{self.flip:+d}"
        if self.swivel:
            key += f"-yaw{self.swivel:+g}"
        if self.pre != PRE:
            key += f"-pre{1000 * self.pre:.0f}"
        return key

    def goal(self, miss=False):
        r = self.grasp.frame(self.tilt, self.flip)
        if self.swivel:
            r = r @ Rotation.from_euler("y", self.swivel, degrees=True).as_matrix()
        inward = self.grasp.inward
        # Centre the pad's 10.02 mm parallel portion, allowing a small wrist tilt.
        h = (self.aim - 0.005) * ((inward @ r[:, 1]) / (inward @ r[:, 2]))
        return tf(
            self.grasp.p
            + self.aim * r[:, 2]
            + (h + self.bias) * r[:, 1]
            + [0.0, -0.066 if miss else 0.0, 0.0],
            r,
        )

    def pregrasp(self, miss=False):
        t = self.goal(miss)
        t[:3, 3] -= self.pre * t[:3, 2]
        return t

    def log(self):
        return dict(
            **asdict(self),
            key=self.key,
            aim_mm=1000 * self.aim,
            available_mm=1000 * self.grasp.span,
            lower_clearance_mm=1000 * self.grasp.clearance,
            swept_reserve_mm=1000 * self.reserve,
        )


def edge_local(q, mesh, side, index, fraction=0.5):
    line = mesh[side]
    i, j = line[index : index + 2]
    p = (1.0 - fraction) * q[i] + fraction * q[j]
    t = unit(q[j] - q[i])
    # Inward co-normal within the observed material surface. Average the two
    # endpoint columns in the original grid or use its adjacent triangle.
    if len(q) == 1891:
        delta = dict(near=1, foot=-31, far=-1, head=31)[side]
        raw = (1.0 - fraction) * q[i + delta] + fraction * q[j + delta] - p
    else:
        f = mesh["faces"]
        (a,) = f[(f == i).any(1) & (f == j).any(1)]
        (k,) = a[(a != i) & (a != j)]
        raw = q[k] - p
    n = unit(np.cross(t, raw))
    u = np.cross(n, t)
    span, err = np.linalg.norm(q[j] - q[i]), []
    for direction in (-1, 1):
        x = index + direction
        while 0 <= x < len(line) - 1:
            a, b = q[line[x : x + 2]]
            align = t @ unit(b - a)
            if align < 0.94 or abs((a - p) @ n) > 0.006 or abs((b - p) @ n) > 0.006:
                break
            err.append(1.0 - align)
            span += (b - a) @ t
            x += direction
    confidence = np.clip((1.0 - max(err, default=0.0)) * min(1.0, span / 0.025), 0.0, 1.0)
    return Grasp(p, t, u, n, span, 0.0, float(confidence), "simulated_mesh"), (
        1.0 - fraction
    ) * mesh["uv"][i] + fraction * mesh["uv"][j]


def clipped_intervals(tri, width, lo, hi):
    """Exact Y intervals for triangles clipped to the XZ mouth rectangle."""
    # A linear function on a clipped triangle attains each extremum on one
    # of the original vertices, a clipped edge endpoint or a rectangle corner.
    n = len(tri)
    a = tri
    d = np.roll(a, -1, axis=1) - a
    left, right = np.zeros((n, 3)), np.ones((n, 3))
    for idx, low, high in ((0, -width, width), (2, lo, hi)):
        p, v = a[:, :, idx], d[:, :, idx]
        small = np.abs(v) < 1.0e-13
        w = np.where(small, 1.0, v)
        u_frac, r = (low - p) / w, (high - p) / w
        left = np.where(small, left, np.maximum(left, np.minimum(u_frac, r)))
        right = np.where(
            small,
            np.where((p < low) | (p > high), -1.0, right),
            np.minimum(right, np.maximum(u_frac, r)),
        )
    yl = a[:, :, 1] + left * d[:, :, 1]
    yr = a[:, :, 1] + right * d[:, :, 1]
    ymin = np.min(np.where(left <= right + 1.0e-10, np.minimum(yl, yr), np.inf), axis=1)
    ymax = np.max(np.where(left <= right + 1.0e-10, np.maximum(yl, yr), -np.inf), axis=1)
    x, y, z = tri[:, 0].T
    dx, dy, dz = d[:, 0].T
    ex, ey, ez = (-d[:, 2]).T
    det = dx * ez - dz * ex
    den = np.where(abs(det) < 1.0e-14, 1.0, det)
    for u in (-width, width):
        for v in (lo, hi):
            u_frac = ((u - x) * ez - (v - z) * ex) / den
            r = (dx * (v - z) - dz * (u - x)) / den
            ok = (u_frac >= 0.0) & (r >= 0.0) & (u_frac + r <= 1.0) & (abs(det) > 1.0e-14)
            y1 = y + dy * u_frac + ey * r
            ymin = np.where(ok, np.minimum(ymin, y1), ymin)
            ymax = np.where(ok, np.maximum(ymax, y1), ymax)
    return ymin, ymax


class Clearance:
    """Conservative section boxes swept along the insertion line.

    Dimensions come from the pads. The gripper base, retracted fingers,
    closing envelope and robot are also checked with full CAD independently.
    """

    def __init__(self, cfg, q, m):
        bed, manikin, _ = load_scene(cfg)
        data, names = [], []
        for label, parts in (("bed", bed), ("manikin", manikin)):
            for part in parts.values():
                v, f = hull(part)
                data.append(v[f])
                names += [label] * len(f)
        self.nstatic = len(names)
        data.append(q[m["faces"]])
        names += ["shell"] * len(m["faces"])
        self.names = np.array(names)
        self.tri = np.concatenate(data)
        self.low = self.tri.min(1)
        self.high = self.tri.max(1)
        self.uv = m["uv"][m["faces"]]

    def sweep(self, cand):
        g = cand.goal()
        p = g[:3, 3]
        r = g[:3, :3]
        near = np.all((self.low <= p + 0.21) & (self.high >= p - 0.21), axis=1)
        ids = np.flatnonzero(near)
        tri = (self.tri[near] - p) @ r
        ext = np.array([0.036, 0.103, 0.0])
        good = (tri.min(1) <= ext + 0.003).all(1) & (tri.max(1) >= [-0.039, -0.106, -0.18]).all(1)
        tri, ids = tri[good], ids[good]
        target = np.zeros(len(ids), bool)
        cloth = ids >= self.nstatic
        target[cloth] = (
            np.linalg.norm(self.uv[ids[cloth] - self.nstatic] - cand.anchor, axis=2).min(1) < 0.038
        )
        reserve, by, free = 0.080, "none", 0.080
        self.why = None
        # The lower pad points along signed Y. Clip opposite folds from either side.
        sign = -1.0 if r[2, 1] > 0 else 1.0
        skin = np.where(cloth, 0.003, 0.001)
        prof = profile() * 0.001
        for a, b in zip(prof, prof[1:]):
            lo, hi = clipped_intervals(
                tri, max(a[1], b[1]) + 0.001, -b[0] - cand.pre - 0.001, -a[0] + 0.001
            )
            if a[0] <= cand.aim:
                clearance = lo if sign > 0 else -hi
                ok = (hi >= lo) & ~target & ((hi > 0) if sign > 0 else (lo < 0))
                free = min(free, np.min(clearance[ok] - skin[ok], initial=0.080))
            inside = RELAXED + min(a[2], b[2])
            outside = RELAXED + max(a[3], b[3])
            for low, high in ((inside, outside), (-outside, -inside)):
                room = np.where(lo <= hi, np.maximum(lo - high, low - hi) - skin, np.inf)
                if len(room) and room.min() < reserve:
                    k = np.argmin(room)
                    reserve, by = room[k], str(self.names[ids[k]])
                    self.why = (
                        by,
                        bool(target[k]),
                        ids[k] - self.nstatic,
                        np.round(1000 * np.array([a[0], low, high, lo[k], hi[k]]), 2),
                    )
        cand.grasp.clearance = max(0.0, free)
        cand.reserve = float(reserve)
        cand.blocked_by = by if reserve <= 0.0 else ""
        return cand
