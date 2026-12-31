"""Bounded continuous H1 IK. URDF world base and parked left arm are invariant."""

import os
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from motion import bend
from audit import Checker, forward
from agx94 import FINGERS

FIXED = bend()
MM_TOL = 0.55
DEG_TOL = 0.26


def err(T, goal):
    delta = T[..., :3, 3] - goal[..., :3, 3]
    rel = T[..., :3, :3] @ np.swapaxes(goal[..., :3, :3], -1, -2)
    return np.linalg.norm(delta, axis=-1) * 1000, np.rad2deg(Rotation.from_matrix(rel).magnitude())


class IK:
    def __init__(self, k, bedside_control=False):
        # b10/b11 predate the additional transport wrist and waist margins.
        self.bedside_control = bedside_control
        self.k = k
        r = k.r
        a = r.flange
        stack = []
        while a != "base_link":
            stack.append(r.joints[a])
            a = stack[-1][0]
        space, axes, names = [], [], []
        t = r.root.copy()
        for parent, key, kind, local, axis in reversed(stack):
            t = t @ local
            if kind != "fixed":
                assert key in k.names and kind in ("continuous", "revolute")
                space.append(t)
                axes.append(axis)
                names.append(key)
                t = np.eye(4)
        assert names == k.names
        self.space = np.array(space)
        self.axes = np.array(axes)
        self.end = t @ r.tool
        self.lo = k.lo + 0.012
        self.hi = k.hi - 0.012
        # Keep additional wrist room to avoid link 5/7 fouling at large twists.
        self.hi[-1] = min(self.hi[-1], 1.397 if bedside_control else 1.27)
        self.lo[-1] = max(self.lo[-1], -1.397)
        for j in (k.park, (k.lo + k.hi) * 0.5, 0.8 * k.hi + 0.2 * k.lo):
            P = k.poses(j, 0.02)
            np.testing.assert_allclose(self.eval(j)[0], P[r.flange] @ r.tool, atol=1.0e-9)
        self.k.mount(k.park[:4])

    def eval(self, j):
        # Prefix products at revolute joints and spatial Jacobian.
        rot = Rotation.from_rotvec(j[:, None] * self.axes).as_matrix()
        T = self.space.copy()
        T[:, :3, :3] = self.space[:, :3, :3] @ rot
        for i in range(1, 11):
            T[i] = T[i - 1] @ T[i]
        a = T[-1] @ self.end
        w = (T[:, :3, :3] @ self.axes[:, :, None])[:, :, 0]
        return a, T[:, :3, 3], w

    def solve(self, goal, seed, fixed=False, *, ref=None, reg=0.003, steps=65):
        a = 4 if fixed else 0
        j = np.clip(seed.copy(), self.lo, self.hi)
        if fixed:
            j[:4] = FIXED
        if ref is None:
            ref = j.copy()
        weight = np.broadcast_to(reg, (11,))[a:]
        prior = np.diag(weight)
        length = 0.13

        def fun(x):
            j[a:] = x
            T, org, w = self.eval(j)
            # Keep the free overhang away from the unactuated torso CAD.
            # Only the calf and thigh rotations translate the waist origin.
            penalty = max(0.0, org[2, 1] + 0.431)
            grad = np.zeros(11)
            if penalty:
                grad[:2] = np.cross(w[:2], org[2] - org[:2])[:, 1]
            fun.cache = T, org[a:], w[a:], grad[a:]
            d = T - goal
            if self.bedside_control:
                return np.concatenate(
                    (d[:3, 3], length * d[:3, :3].ravel(), weight * (x - ref[a:]))
                )
            return np.concatenate(
                (d[:3, 3], length * d[:3, :3].ravel(), weight * (x - ref[a:]), [penalty])
            )

        def jac(x):
            T, org, w, grad = fun.cache
            jac_p = np.cross(w, T[:3, 3] - org)
            jac_r = np.cross(w[:, None, :], T[:3, :3].T).transpose(0, 2, 1)
            if self.bedside_control:
                return np.vstack((jac_p.T, length * jac_r.reshape(len(x), 9).T, prior))
            return np.vstack((jac_p.T, length * jac_r.reshape(len(x), 9).T, prior, grad))

        ans = least_squares(
            fun,
            j[a:],
            jac=jac,
            bounds=(self.lo[a:], self.hi[a:]),
            max_nfev=steps,
            ftol=2e-6,
            xtol=1e-6,
            gtol=2e-8,
        )
        j[a:] = ans.x
        t = self.eval(j)[0]
        mm, deg = err(t, goal)
        return j, float(mm), float(deg), ans.nfev


class Audit:
    def __init__(self, cfg, k):
        self.k = k
        self.obj = Checker(Path(os.environ["M5_LIB"]) / "intersect.so", cfg, k)
        self.labels = np.array(self.obj.names)[np.array(self.obj.pairs)]
        self.contact = (self.labels[:, 1] == "shell") & np.isin(self.labels[:, 0], FINGERS)
        self.shell = self.labels[:, 1] == "shell"

    def hits(self, J, gap, q=None, f=None, actual=None):
        gaps = np.broadcast_to(gap, (len(J),))
        P = forward(self.k, np.asarray(J), gaps)
        if actual is not None:
            for i, name in enumerate(FINGERS):
                P[name] = actual[:, i]
        if q is None:
            q = np.eye(3) * 0.1 + [10.0, 10.0, 10.0]
            f = np.array([[0, 1, 2]], np.int32)
        q = np.broadcast_to(q, (len(J), *q.shape[-2:]))
        return self.obj.audit(P, q, f)

    def names(self, hits):
        a = np.any(hits >= 0, axis=0)
        return ["/".join(p) for p in self.labels[a]]

    def close(self):
        self.obj.close()
