"""Cartesian and joint segments with explicit position and angle validation."""

from dataclasses import dataclass
import numpy as np
from scipy.interpolate import CubicSpline
from motion import line, smooth
from ik94 import MM_TOL, DEG_TOL, err, forward


class Blocked(RuntimeError):
    def __init__(self, phase, reason, **data):
        self.info = dict(phase=phase, reason=reason, **data)
        super().__init__(str(self.info))


@dataclass
class Segment:
    phase: str
    j: np.ndarray
    closed: np.ndarray
    tip: np.ndarray
    goal: np.ndarray
    mm: np.ndarray
    deg: np.ndarray
    ratio: float


class Path:
    def __init__(self, ik, hz, j, closed, fixed=False):
        self.ik, self.hz, self.fixed = ik, hz, fixed
        self.start = self.j = j.copy()
        self.closed = closed
        self.tip = self.ik.eval(j)[0]
        self.parts = []

    def add(self, phase, knots, sec, closed=None, goal=None):
        # Interpolated joint motion is checked again at every physics step.
        dst = self.closed if closed is None else closed
        k = self.ik.k
        n = max(1, int(np.ceil(self.hz * sec)))
        spline = CubicSpline(np.linspace(0, 1, len(knots)), np.array(knots))
        while True:
            u = smooth(np.linspace(0, 1, n + 1)[1:])
            J = spline(u)
            ratio = np.max(abs(np.diff(np.vstack((self.j, J)), axis=0)) * self.hz / k.speed)
            if ratio <= 0.84:
                break
            if ratio > 4.0 or n > 7 * self.hz:
                raise Blocked(phase, "joint discontinuity", at_hz=self.hz, speed_ratio=ratio)
            n = int(np.ceil(n * ratio / 0.80))
        if np.any(J < k.lo) or np.any(J > k.hi):
            raise Blocked(phase, "joint limit")
        assert dst in (0, 1)
        G = np.full(n, dst, np.uint8)
        tip = forward(k, J, np.zeros(n))[k.r.flange] @ k.r.tool
        goal = tip.copy() if goal is None else np.stack([line(self.tip, goal, z) for z in u])
        mm, deg = err(tip, goal)
        if mm.max() > MM_TOL or deg.max() > DEG_TOL:
            raise Blocked(phase, "interpolation", mm=mm.max(), deg=deg.max())
        part = Segment(phase, J, G, tip, goal, mm, deg, ratio)
        self.j, self.closed, self.tip = J[-1], G[-1], tip[-1]
        self.parts.append(part)
        return part

    def joint(self, phase, j, sec, closed=None):
        return self.add(phase, [self.j, j], sec, closed)

    def still(self, phase, sec, closed=None):
        return self.joint(phase, self.j, sec, closed)

    def line(self, phase, goal, sec, closed=None, ref=None, density=1):
        mm0, deg0 = err(self.tip, goal)
        count = max(3, int(np.ceil(density * max(mm0 / 9.0, deg0 / 3.0))))
        knots = [self.j]
        for u in np.linspace(0.0, 1.0, count + 1)[1:]:
            g = line(self.tip, goal, u)
            weight = 0.005
            guide = None
            if ref is not None:
                aim = self.j + u * (ref - self.j)
                guide = knots[-1] + np.clip(aim - knots[-1], -0.074, 0.074)
                weight = np.r_[np.full(4, 0.018), np.full(7, 0.004)]
            j, mm, deg, n = self.ik.solve(g, knots[-1], self.fixed, ref=guide, reg=weight, steps=32)
            if mm > MM_TOL * 0.72 or deg > DEG_TOL * 0.72:
                j, mm, deg, n = self.ik.solve(g, j, self.fixed, reg=0.0015, steps=50)
            if mm > MM_TOL or deg > DEG_TOL:
                raise Blocked(phase, "ik", fraction=u, mm=mm, deg=deg, j=j.tolist())
            if np.max(abs(j - knots[-1])) > 0.27:
                raise Blocked(
                    phase, "discontinuity", fraction=u, max_step=np.max(abs(j - knots[-1]))
                )
            knots.append(j)
        return self.add(phase, knots, sec, closed, goal)
