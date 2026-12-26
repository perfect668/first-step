"""EnJade M4 shell and support geometry. Each planning lane owns an independent clock."""
from dataclasses import dataclass
import time
import numpy as np
from cloth import flags, Grip, digest
from simulation import initialize
from enjade.common import runtime as gpu


def now():
    gpu.synchronize()
    return time.perf_counter()


@dataclass
class Snapshot:
    q: np.ndarray
    grip: Grip
    j: np.ndarray
    tick: int
    phase: str

    @classmethod
    def live(cls, episode, phase):
        return cls(episode.q.copy(),episode.grip.clone(),episode.last.j.copy(),episode.env.tick,phase)


class Pool:
    def __init__(self,cfg,size):
        self.env = e = initialize(cfg,batch=size)
        self.size = size
        self.sim = e.sim
        self.run = e.run
        self.n = e.n
        self.ws = e.sim.worlds
        # At this EnJade revision EpisodeReset clears PCG history, but keeps
        # workload-dependent partition boundaries. A later query would inherit
        # the preceding lane's floating-point summation order. Restore only the
        # original work plan, in place, once at each new rollout. Never access
        # these private solver tensors on the execution environment.
        self.bounds = [s.pcg.assembly.bounds for s in self.sim._solvers]
        assert len(self.bounds)==size
        self.initial_bounds = [v.clone() for v in self.bounds]
        plan = self.initial_bounds[0].numpy()
        assert plan.ndim==1 and plan.dtype==np.int32 and plan[0]==0
        for v in self.initial_bounds:
            np.testing.assert_array_equal(v.numpy(),plan)
        self.free = flags(e.world).numpy().copy()
        self.targets = e.world.target.numpy().copy()
        self.points = e.world.positions()
        self.zero = np.zeros_like(self.points)
        self.static = self.points[e.n:].copy()
        self.static_hash = digest(self.static,self.free[e.n:],self.targets[e.n:])
        assert e.n==1891 and len(self.ws)==size and len(self.free)>e.n
        assert size==1 or (self.run.independent and self.sim.batch_execution=='concurrent')
        for w in self.ws:
            np.testing.assert_array_equal(self.free, flags(w).numpy())
            np.testing.assert_array_equal(self.points,w.positions())
            np.testing.assert_array_equal(self.targets,w.target.numpy())

    def restore_plan(self):
        for v,initial in zip(self.bounds,self.initial_bounds,strict=True):
            v.copy_(initial)

    def start(self,obs,audit=False):
        self.run.reset()
        self.restore_plan()
        self.points[:self.n] = obs.q
        self.lanes = []
        self.hands = []
        for w in self.ws:
            g = obs.grip.clone()
            self.lanes.append((obs.j.copy(),obs.tick,obs.phase))
            self.hands.append(g)
            w.set_kinematics(self.points,self.zero)
            w.set_targets(self.targets)
            g.bind(w,self.free)
        if audit:
            assert self.run.result()['completed']==0
            for idx,w in enumerate(self.ws):
                j,t,phase = self.lanes[idx]
                np.testing.assert_array_equal(j,obs.j)
                assert (t,phase)==(obs.tick,obs.phase)
                g = self.hands[idx]
                assert g.state()==obs.grip.state()
                np.testing.assert_array_equal(w.positions(),self.points)
                assert not np.count_nonzero(w.velocities())
                mask = self.free.copy()
                mask[g.ids] &= ~1
                np.testing.assert_array_equal(flags(w).numpy(),mask)
                np.testing.assert_allclose(w.target.numpy()[g.ids],obs.q[g.ids],atol=2e-6,rtol=0)
                self.verify_static(w)

    def verify_static(self,w):
        n = self.n
        assert digest(w.positions()[n:],flags(w).numpy()[n:],w.target.numpy()[n:])==self.static_hash

    def release(self,lane):
        w,g = self.ws[lane],self.hands[lane]
        assert len(g.ids)
        mask = flags(w).numpy().copy()
        for node in g.ids:
            mask[node] = self.free[node]
            w.target[int(node)].copy_(self.targets[node])
        flags(w).copy_(mask)
        self.hands[lane] = Grip.empty(g.T,g.width)

    def drive(self,lane,T,gap):
        g = self.hands[lane]
        g.T,g.width = T,gap
        if len(g.ids):
            assert abs(gap-.004)<1.e-10
            g.drive(self.ws[lane])

    def read(self):
        return np.stack([w.positions()[:self.n] for w in self.ws])
