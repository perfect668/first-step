"""One EnJade world. Only a palm pose and two bounded joint drives are writable."""

import time
import numpy as np
from scipy.spatial.transform import Rotation as R
from enjade import Simulation, SimulationCfg, SolverSettings, ShellMaterial, ContactSettings
from enjade.model.body_model import BodyModel
from enjade.model.joints import JointModel
from h1 import tf, vec, origin
from cloth import flags
from geometry import load_scene
from simulation import hull, box
from motion import Kinematics
from metrology94 import profile
from core94 import transform

FINGERS = ("R_gripper_link1", "R_gripper_link2")
SLIDES = ("R_gripper_joint1", "R_gripper_joint2")
PALM = "R_gripper_base"
# The only command is 0 (release/return) or 1 (full inward motor effort).
# Passive drag, travel stops and the single relaxed pose are hardware assumptions.
RELAXED = 0.0105  # m per slide, same free pose as the bedside insertion
LIMIT = 0.05
FORCE = 10.0
RETURN_K = 4600.0
DRAG = 100.0  # N s/m
STOP_K = 22000.0  # N/m, passive end buffers
BUFFER = 0.00155


def quat(a):
    return R.from_matrix(a[:3, :3]).as_quat()[[3, 0, 1, 2]]


def matrices(poses):
    t = np.tile(np.eye(4), (len(poses), 1, 1))
    t[:, :3, 3] = poses[:, :3]
    if poses.shape[1] == 7:
        t[:, :3, :3] = R.from_quat(poses[:, [4, 5, 6, 3]]).as_matrix()
    else:
        t[:, :3, :3] = poses[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1)
    return t


def union(parts):
    i = np.cumsum([0] + [len(p) for p, _ in parts])
    return np.vstack([p for p, _ in parts]), np.vstack([t + j for (_, t), j in zip(parts, i)])


def obstacles(cfg):
    bed, dummy, _ = load_scene(cfg)
    v, f = union([hull(points) for points in {**bed, **dummy}.values()])
    center = v.mean(0)
    return BodyModel(v - center, f, 1.0, np.eye(3), mode="static", translation=center, name="bed")


def collision_mesh(link):
    # Palm's two actual URDF collision boxes in its own frame.
    parts = []
    for co in link.findall("collision"):
        v = box(np.zeros(3), vec(co.find("geometry/box"), "size"))
        parts.append(hull(transform(v, origin(co))))
    return union(parts)


def pad_mesh():
    v, f = [], []
    for d, x, z, h in profile():
        a = len(v)
        v.extend([[-x, -d, z], [0, -d, z], [x, -d, z], [x, -d, h], [0, -d, h], [-x, -d, h]])
        if a:
            for i in range(6):
                m, n = a + i, a + (i + 1) % 6
                f.extend([[m - 6, n, m], [m - 6, n - 6, n]])
    for b, sign in [(0, -1), (a, 1)]:
        for i in range(2):
            f.extend(
                [
                    (np.array(face)[::sign] + b).tolist()
                    for face in ([i, i + 1, 4 - i], [i, 4 - i, 5 - i])
                ]
            )
    return np.array(v) * 0.001, np.array(f, dtype="i")


def inertia(link):
    part = link.find("inertial")
    assert np.allclose(origin(part)[:3, :3], np.eye(3))
    tensor = part.find("inertia")
    mat = np.array([[float(tensor.get("i" + min(x, y) + max(x, y))) for y in "xyz"] for x in "xyz"])
    return float(part.find("mass").get("value")), origin(part)[:3, 3], mat


class Geometry:
    def __init__(self, k):
        self.kin = k
        r = k.r
        self.T0 = k.at.tip
        self.links = {name: r.tree.find(f".//link[@name='{name}']") for name in (PALM, *FINGERS)}
        P = k.poses(k.park, 0.0)
        self.base = np.linalg.inv(self.T0) @ P[PALM]
        np.testing.assert_allclose(self.base, tf([0, 0, -0.138]), atol=1e-8)
        self.rest = np.stack([np.linalg.inv(self.T0) @ P[f] for f in FINGERS])
        np.testing.assert_allclose(self.rest[:, :3, 2], [[0, -1, 0], [0, 1, 0]], atol=1e-7)
        self.mass, self.com, self.I = map(np.array, zip(*(inertia(self.links[f]) for f in FINGERS)))
        self.effort = np.array(
            [float(r.tree.find(f".//joint[@name='{j}']/limit").get("effort")) for j in SLIDES]
        )
        np.testing.assert_array_equal(k.slider, [[0, LIMIT, 3.0]] * 2)
        assert min(self.effort) >= FORCE

    def assembly(self, cfg):
        P = self.T0
        v, f = collision_mesh(self.links[PALM])
        bodies = [
            obstacles(cfg),
            BodyModel(
                transform(v, self.base),
                f,
                0.45,
                np.eye(3) * 0.0004,
                mode="kinematic",
                translation=P[:3, 3],
                quaternion=quat(P),
                name=PALM,
            ),
        ]
        joints = []
        v, f = pad_mesh()
        for i, name in enumerate(FINGERS):
            frame = self.rest[i]
            init = P @ frame @ tf(self.com[i] + [0, 0, RELAXED])
            bodies.append(
                BodyModel(
                    v - self.com[i],
                    f,
                    self.mass[i],
                    self.I[i],
                    translation=init[:3, 3],
                    quaternion=quat(init),
                    name=name,
                )
            )
            joints.append(
                JointModel(
                    1,
                    2 + i,
                    "prismatic",
                    parent_position=frame[:3, 3],
                    child_position=-self.com[i],
                    parent_quaternion=quat(frame),
                    stiffness=1e5,
                    length_scale=0.06,
                    target=RELAXED,
                    kp=0.0,
                    kd=DRAG,
                    name=SLIDES[i],
                )
            )
        return bodies, joints

    def actual(self, poses):
        # Return the link frame at each actual fingertip, not at the COM.
        t = matrices(poses)
        t[2:, :3, 3] -= (t[2:, :3, :3] @ self.com[:, :, None]).squeeze(-1)
        return t


class Rig:
    def __init__(self, cfg, mesh):
        self.k = Kinematics(cfg)
        self.geo = Geometry(self.k)
        self.cfg, self.mesh = cfg, mesh
        self.n = len(mesh["rest"])
        b = cfg["blanket"]
        self.hz = b["hz"]
        bodies, joints = self.geo.assembly(cfg)
        self.offsets = np.cumsum([self.n] + [len(b.points) for b in bodies])
        sheet = ShellMaterial(**b["material"]).create_model(
            mesh["rest"], mesh["faces"], contact=ContactSettings(**b["contact"]), name="blanket"
        )
        model = sheet.with_bodies(bodies, joints=joints)
        solver = SolverSettings(inner=b["inner"], hybrid_dat_coordinates="auto")
        self.sim = Simulation(
            model,
            cfg=SimulationCfg(dt=1 / self.hz, sweeps=b["sweeps"], solver=solver),
            num_envs=1,
            cache_capacity=b["cache_capacity"],
        )
        self.run = self.sim.capture_run()
        self.w = w = self.sim.worlds[0]
        self.tick = 0
        self.unbound = flags(w).numpy().copy()
        self.no_targets = w.target.numpy()[: self.n].copy()
        np.testing.assert_allclose(self.q(), mesh["rest"], atol=1.0e-6)
        assert self.offsets[-1] == len(self.unbound)
        self.feedback = w.joint_state.numpy().copy()
        self.position = np.full(2, RELAXED)
        self.time = time.monotonic()
        self.check()

    def check(self):
        assert (self.unbound[: self.n] & 1).all()
        if not (
            np.array_equal(flags(self.w).numpy(), self.unbound)
            and np.array_equal(self.w.target.numpy()[: self.n], self.no_targets)
        ):
            raise RuntimeError(("flags/target changed", self.tick))

    def q(self):
        return self.w.positions()[: self.n].copy()

    def step(self, palm, closed):
        w = self.w
        if closed not in (0, 1):
            raise ValueError("binary command required")
        w.set_body_target(1, palm[:3, 3], quat(palm))
        # No desired gap, cloth feedback, closure ramp or reset of the fingers.
        # The rated motor load is distinct from viscous drag and end-stop reactions.
        lim = np.minimum(self.geo.effort, FORCE)
        motor = -lim if closed else np.clip(RETURN_K * (RELAXED - self.position), -lim, lim)
        low, high = self.position < BUFFER, self.position > LIMIT - BUFFER
        kp = np.where(low | high, STOP_K, 0.0)
        target = np.where(high, LIMIT - BUFFER, np.where(low, BUFFER, 0.0))
        for i in (0, 1):
            w.set_joint_control(i, target=target[i], kp=kp[i], effort=motor[i])
        state = self.run.launch(1).result()
        self.tick += 1
        if state["error"] or state["completed"] != self.tick:
            raise RuntimeError((self.tick, state))
        self.feedback = w.joint_state.numpy().copy()
        self.position = self.feedback[:, 0].copy()
        self.drive = motor.copy()
        # World.joint_control order for an independently auditable drive replay.
        self.control = np.column_stack((target, np.zeros(2), motor, kp, np.full(2, DRAG)))
        self.passive = kp * (target - self.position) - DRAG * self.feedback[:, 2]
        self.body = w.body_pose.numpy().copy()
        self.check()
        return self.geo.actual(self.body)
