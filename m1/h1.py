"""ROKAE H1 calibrated 07 URDF. Kinematics only, no SDK or controller connection."""
from pathlib import Path
from xml.etree import ElementTree as ET
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation as R


def vec(node, key, default="0 0 0"):
    return np.fromstring(default if node is None else node.get(key, default), sep=" ")


def tf(p=(0, 0, 0), rot=np.eye(3)):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rot, p
    return m


def origin(node):
    o = node.find("origin")
    return tf(vec(o, "xyz"), R.from_euler("xyz", vec(o, "rpy")).as_matrix())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class H1:
    flange = "AR5-5_07R_tcp"
    arm = [f"AR5-5_07R_joint_{i}" for i in range(1, 8)]

    def __init__(self, asset, base_z=.2605522, tip_offset=.018):
        self.asset = Path(asset).resolve()
        self.urdf = self.asset / "controller07.urdf"
        self.reference = self.asset / "reference.json"
        self.tree = ET.parse(self.urdf)
        ref = json.loads(self.reference.read_text())
        self.root = tf([0, 0, base_z])
        self.home = dict(ref["torso"])
        for side, start in [("L", 0), ("R", 7)]:
            for i, q in enumerate(ref["arm"][start:start+7], 1):
                self.home[f"AR5-5_07{side}_joint_{i}"] = q
            for i in (1, 2):
                self.home[f"{side}_gripper_joint{i}"] = .032
        self.initial = np.array([self.home[j] for j in self.arm])
        self.joints, self.limits = {}, {}
        for j in self.tree.findall("joint"):
            name = j.get("name")
            axis = vec(j.find("axis"), "xyz", "1 0 0")
            self.joints[j.find("child").get("link")] = (
                j.find("parent").get("link"), name, j.get("type"), origin(j), axis)
            lim = j.find("limit")
            if lim is not None and lim.get("lower") is not None:
                self.limits[name] = [float(lim.get(k)) for k in ("lower", "upper", "velocity")]
        self.lo, self.hi, self.speed = np.array([self.limits[j] for j in self.arm]).T
        home = self.poses(self.initial, .064)
        self.ref_error = {}
        for side, key in [("R", "right"), ("L", "left")]:
            p = (np.linalg.inv(self.root) @ home[f"AR5-5_07{side}_tcp"])[:3, 3]
            self.ref_error[side] = float(np.linalg.norm(p-ref["flange"][key]))
        if max(self.ref_error.values()) > .0001:
            raise ValueError(self.ref_error)
        flange_inv = np.linalg.inv(home[self.flange])
        self.tcp = flange_inv @ home["R_tcp"]
        self.tool = flange_inv @ home["R_gripper_base"] @ tf([0, 0, .120 + tip_offset])
        self.base = home["AR5-5_07R_base"]
        self.chain = [self.joints[f"AR5-5_07R_link{i}"][3:] for i in range(1, 8)]
        self.end = self.joints[self.flange][3] @ self.tool
        meshes = {m.get("filename") for m in self.tree.findall(".//visual/geometry/mesh")}
        self.mesh_hashes = {f: sha(self.asset/f) for f in sorted(meshes)}

    def poses(self, q, gap):
        values = {**self.home, **dict(zip(self.arm, q, strict=True)),
                  "R_gripper_joint1": gap/2, "R_gripper_joint2": gap/2}
        for name, x in values.items():
            lo, hi, _ = self.limits[name]
            if not lo <= x <= hi:
                raise ValueError((name, x, lo, hi))
        poses = {"base_link": self.root}

        def lookup(link):
            if link not in poses:
                parent, name, kind, offset, axis = self.joints[link]
                T = lookup(parent) @ offset
                value = values.get(name, 0.)
                if kind in ("revolute", "continuous"):
                    T = T @ tf(rot=R.from_rotvec(axis * value).as_matrix())
                elif kind == "prismatic":
                    T = T @ tf(axis * value)
                elif kind != "fixed":
                    raise ValueError(kind)
                poses[link] = T
            return poses[link]
        for key in self.joints:
            lookup(key)
        return poses

    def forward(self, q):
        T = self.base
        origins, axes = [], []
        for (offset, axis), angle in zip(self.chain, q, strict=True):
            T = T @ offset
            origins.append(T[:3, 3])
            axes.append(T[:3, :3] @ axis)
            T = T @ tf(rot=R.from_rotvec(axis * angle).as_matrix())
        T = T @ self.end
        J = np.column_stack((np.cross(axes, T[:3, 3]-origins), axes)).T
        return T, J

    def solve(self, target, seed):
        q = seed.copy()
        for _ in range(90):
            T, J = self.forward(q)
            e = np.r_[target[:3, 3]-T[:3, 3],
                      R.from_matrix(target[:3, :3] @ T[:3, :3].T).as_rotvec()]
            if np.linalg.norm(e) < 1.e-8:
                return q, T
            dq = J.T @ np.linalg.solve(J @ J.T + .00002*np.eye(6), e)
            q = np.clip(q + dq/max(1, np.max(abs(dq))/.16), self.lo+.001, self.hi-.001)
        raise ValueError(f"unreachable pose {target[:3,3]} residual {e}")

def schedule(cfg, h):
    """An open-arm rehearsal, a deliberate miss, then close, lift and hold."""
    hz, side = cfg["physics_hz"], cfg["size_m"]
    a = np.r_[cfg["corner_A_xy_m"], cfg["tip_pick_z_m"]]
    pick = a + [*cfg["pick_xy_offset_m"], 0]
    miss = pick + [0, cfg["miss_shift_y_m"], 0]
    b = a + [side, side, 0]
    low, high = cfg["lift_m"]
    wide, shut = cfg["jaw_open_m"], cfg["jaw_closed_m"]
    rot = R.from_euler("z", cfg["tool_yaw_deg"], degrees=True).as_matrix() @ np.diag([1, -1, -1])
    pose0 = a + [0, 0, .060]
    stages = [("dry_A_to_B", 240, b + [0, 0, .060], wide),
              ("dry_return", 240, pose0, wide),
              ("miss_approach", 72, miss, wide), ("miss_close", 60, miss, shut),
              ("miss_lift", 60, miss + [0, 0, .05], shut),
              ("open_return", 60, pick + [0, 0, .075], wide),
              ("approach", 96, pick, wide), ("close", 60, pick, shut),
              ("lift", 72, pick + [0, 0, low], shut), ("hold", 36, pick + [0, 0, low], shut),
              ("lift_more", 48, pick + [0, 0, high], shut), ("hold_high", 36, pick + [0, 0, high], shut)]
    # Start at the first hover, without assuming any physical home-to-start motion.
    p, gap = pose0, wide
    path = [("start", p, gap)]
    ends = {}
    for stage, steps, target, width in stages:
        for i in range(1, steps+1):
            u = i/steps
            s = u*u*(3-2*u)
            path.append((stage, p + s*(target-p), gap + s*(width-gap)))
        ends[stage] = len(path)-1
        p, gap = target, width
    joints = []
    grip = []
    residual = []
    q = h.initial.copy()
    for i, (phase, p, gap) in enumerate(path):
        target = tf(p + [0, 0, cfg["table_z_m"]], rot)
        try:
            q, T = h.solve(target, q)
        except ValueError as e:
            raise RuntimeError((phase, i)) from e
        # Independent full-tree FK, including the fixed tool mount and AGX sliders.
        actual = h.poses(q, gap)[h.flange] @ h.tool
        np.testing.assert_allclose(actual, T, atol=1e-9, rtol=0)
        residual.append([np.linalg.norm(actual[:3, 3]-target[:3, 3]),
                         R.from_matrix(actual[:3, :3] @ rot.T).magnitude()])
        actual[2, 3] -= cfg["table_z_m"]
        grip.append(actual)
        joints.append(q)
    joints, grip = np.stack(joints), np.stack(grip)
    dq = np.abs(np.diff(joints, axis=0))*hz
    margins = np.minimum(joints-h.lo, h.hi-joints)
    gaps = np.array([row[2] for row in path])
    vel = np.max(np.abs(np.diff(gaps)))*hz/2
    if margins.min() < 0 or np.max(dq/h.speed) > 1 or vel > h.limits['R_gripper_joint1'][2]:
        raise ValueError((float(margins.min()),float(np.max(dq/h.speed)),vel))
    info = dict(stage_ends=ends, arm_joint_order=h.arm,
                joint_bounds_rad=np.stack([h.lo,h.hi],axis=1).tolist(),
                min_margin_rad=margins.min(axis=0).tolist(), speed_limits_rad_s=h.speed.tolist(),
                max_abs_rad_s=dq.max(axis=0).tolist(), max_speed_ratio=float(np.max(dq/h.speed)),
                slider_speed_m_s=float(vel), max_xyz_error_m=float(np.max(residual,axis=0)[0]),
                max_angle_error_rad=float(np.max(residual,axis=0)[1]))
    return [r[0] for r in path], joints, grip, gaps, info
