"""Direct observations and dynamic kinematic pins for the pinned EnJade checkout."""
from dataclasses import dataclass, asdict
from hashlib import sha256
import numpy as np
from enjade import ContactSettings, ShellMaterial, Simulation, SimulationCfg, SolverSettings
from enjade.common.fields import Field
from enjade.common import runtime as gpu


def check(test, detail):
    if not test:
        raise RuntimeError(str(detail))


def digest(*arrays):
    h = sha256()
    for x in arrays:
        a = np.ascontiguousarray(x)
        h.update(str((a.dtype, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def mesh(cfg):
    n = cfg["n"]
    y, x = np.indices((n, n))
    q = np.stack((x, y, x*0), axis=-1).reshape(-1, 3)*cfg["size_m"]/(n-1)
    q += [*cfg["corner_A_xy_m"], cfg["flat_z_m"]]
    # Row-major IDs. Reflect in the fold line x + y = side (local frame).
    mirror = ((n-1-x)*n + (n-1-y)).ravel()
    faces = []
    for j in range(n-1):
        for i in range(n-1):
            a = j*n+i
            b, c, d = a+1, a+n, a+n+1
            faces.extend([[a,b,c],[b,d,c]] if (i+j)%2 else [[a,b,d],[a,d,c]])
    faces = np.array(faces, dtype=np.int32)
    signature = lambda f: {tuple(sorted(tri)) for tri in f}
    check(signature(faces) == signature(mirror[faces]), "asymmetric faces")
    check(np.array_equal(mirror[mirror], np.arange(n*n)), "mirror indexing")
    return q.astype(np.float32), faces, mirror


def build(rest, faces, cfg, worlds):
    # Same stress-free geometry every time, never the lifted observation.
    model = ShellMaterial(**cfg["material"]).create_model(
        rest, faces, contact=ContactSettings(**cfg["contact"]), planes=[(0, 0, 1, 0)])
    sim = Simulation(model, cfg=SimulationCfg(dt=1/cfg["physics_hz"], sweeps=5,
                     solver=SolverSettings(inner=10, hybrid_dat_coordinates="auto")),
                     num_envs=worlds, batch_execution="concurrent", cache_capacity=65536)
    return sim, sim.capture_run()


def flags(w):
    # Same public-id flag storage and bit as enjade/common/viewer.py::_set_drag.
    i = w.header[Field.particle_flags]
    return w.integers[i:i+w.n]


@dataclass
class Grip:
    T: np.ndarray
    width: float
    ids: np.ndarray
    local: np.ndarray

    @classmethod
    def empty(cls, T, width):
        return cls(T.copy(), width, np.empty(0, np.int32), np.empty((0, 3)))

    def clone(self):
        return Grip(self.T.copy(), self.width, self.ids.copy(), self.local.copy())

    def close(self, q, cfg):
        # Called once at closure, never attach opportunistically during the lift.
        check(abs(self.width-cfg["jaw_closed_m"]) < 1.e-8 and len(self.ids) == 0, "grip gating")
        local = (q-self.T[:3, 3]) @ self.T[:3, :3]
        half = np.array(cfg["box_half_extent_m"])
        half[1] = min(half[1], self.width/2)
        self.ids = np.flatnonzero((np.abs(local) <= half).all(axis=1)).astype(np.int32)
        self.local = local[self.ids].copy()

    def target(self):
        return self.local @ self.T[:3, :3].T + self.T[:3, 3]

    def bind(self, w, free):
        mask = free.copy()
        mask[self.ids] &= ~1
        self.drive(w)
        flags(w).copy_(mask)

    def drive(self, w):
        for i, target in zip(self.ids, self.target(), strict=True):
            w.target[int(i)].copy_(target.astype(np.float32))

    def release(self, w, free, rest, width):
        flags(w).copy_(free)
        w.set_targets(rest)
        self.ids, self.local, self.width = self.ids[:0].copy(), self.local[:0].copy(), width

    def state(self):
        return dict(T=self.T.tolist(), width_m=self.width, ids=self.ids.tolist(),
                    local_m=self.local.tolist())


def actual_ids(w):
    return np.flatnonzero((flags(w).numpy() & 1) == 0)


def state_hash(w, grip, run):
    return digest(w.positions(), w.velocities(), flags(w).numpy(), w.target.numpy(),
                  grip.T, grip.width, grip.ids, grip.local, run.state.numpy())


def sync(batch, run, q, obs, free):
    # Clear stale contact/solver caches. Reset alone would leave a flat towel.
    # Write the live observation BEFORE launch, and keep the original model intact.
    run.reset()
    hands = []
    zero = np.zeros_like(q)
    for world in batch.worlds:
        g = obs.clone()
        world.set_kinematics(q, zero)
        g.bind(world, free)
        hands.append(g)
    gpu.synchronize()
    return hands


def check_sync(sim, run, hands, q, obs):
    start = sim.positions()
    v = sim.velocities()
    status = run.result()
    check(status["error"] == 0 and status["completed"] == 0, status)
    records = []
    for w, g, x, vel in zip(sim.worlds, hands, start, v, strict=True):
        ids = actual_ids(w)
        err = float(np.max(np.linalg.norm(x-q, axis=1)))
        check(err == 0 and np.count_nonzero(vel) == 0, "observation")
        check(g.state() == obs.state() and np.array_equal(ids, obs.ids), "grasp mismatch")
        check(np.array_equal(w.target.numpy()[ids], q[ids]), "grasp targets")
        records.append(dict(q_sha256=digest(x), max_position_error_m=err,
                            nonzero_velocity_components=int(np.count_nonzero(vel)),
                            device_ids=ids.tolist(), **g.state()))
    return records
