"""Rigid initial placement, natural S0 and the shared M5 episode contract."""
from contextlib import contextmanager
import numpy as np
from common7 import read,dump,sha,BASE,HERE,digest
import simulation
from episode import Episode,BASELINE
from screen import Entry
from cloth import Grip,flags,digest as static_digest
from motion import Kinematics,OPEN,HZ
from assess import target,save
from geometry import load_scene


def configuration(record):
    cfg = simulation.config()
    b = cfg['blanket']
    b['center'][0] += record['x_mm']*.001
    b['center'][1] += record['y_mm']*.001
    b['yaw_deg'] = record['yaw_deg']
    return cfg


def rotation(deg):
    r = np.deg2rad(deg)
    s,c = np.sin(r),np.cos(r)
    return np.array([[c,-s,0],[s,c,0],[0.,0.,1.]])


@contextmanager
def placement(cfg):
    # Scoped to creation of EnJade worlds in one single-threaded episode worker.
    # M4 initialize and M6 Pool both construct the same mesh through simulation.grid.
    b = cfg['blanket']
    original = simulation.grid
    def grid(center,size,count):
        assert list(center)==b['center'] and size==b['size'] and count==b['count']
        data = original(center,size,count)
        if b['yaw_deg']:
            a = np.asarray(center)
            q = data['rest'].astype(float)
            data['rest'] = ((q-a)@rotation(b['yaw_deg']).T+a).astype('f')
        return data
    try:
        simulation.grid = grid
        yield
    finally:
        simulation.grid = original


def verify_rest(mesh,record):
    q = mesh['rest'].astype(float)
    with np.load(BASELINE) as ref:
        for name in ('faces','head','foot','near','far','pinned'):
            np.testing.assert_array_equal(mesh[name],ref[name])
        q0 = ref['rest'].astype(float)
    a = np.array(simulation.config()['blanket']['center'])
    target = (q0-a)@rotation(record['yaw_deg']).T+a
    target += np.array([record['x_mm'],record['y_mm'],0.])*.001
    f = mesh['faces']
    x,y = np.unique(np.sort(np.r_[f[:,:2],f[:,1:],f[:,::2]],1),axis=0).T
    length = lambda p:np.linalg.norm(p[x]-p[y],axis=1)
    err = float(abs(target-q).max())
    stretch = float(abs(length(q)-length(q0)).max())
    assert len(q)==1891 and len(f)==3600 and err<2.e-7 and stretch<3.e-7
    return dict(vertices=len(q),faces=len(f),edges=len(x),rest_max_m=err,length_max_m=stretch,
                rest=digest(mesh['rest']),topology=digest(f))


class Initial(Episode):
    def __init__(self,out,record,arm=Kinematics):
        self.out = out
        self.key = record['id']
        out.mkdir(parents=True,exist_ok=False)
        c = self.cfg = configuration(record)
        save(out/'config.json',c)
        self.kin = arm(c)
        self.guard = Entry(c,self.kin)
        self.last = self.kin.at
        self.grip = Grip.empty(self.last.tip,OPEN)
        self.events,self.states,self.rows = [],{},[]
        self.region = target(c,load_scene(c)[1])
        with placement(c):
            self.env = e = simulation.initialize(c)
        proof = verify_rest(e.mesh,record)
        # Follow M4 reset(record=True): advance one physical tick at a time.
        # Keep the final window even on a failed start.
        history = []
        for i in range(c['settling']['timeout']):
            e.advance()
            state = e.observe()
            if e.tick>=c['settling']['timeout']-c['settling']['window']:
                history.append(state)
        q,v = map(np.stack,zip(*history))
        e.check = simulation.stability(q,v)
        e.passed = simulation.stable(e.check,c)
        np.savez_compressed(out/'settling0.npz',q=q,v=v)
        self.w = w = e.world
        self.free = flags(w).numpy().copy()
        self.before = w.target.numpy().copy()
        self.static = w.positions()[e.n:].copy()
        assert e.n==1891 and e.tick==1440 and c['blanket']['hz']==HZ
        assert (self.free[:e.n]&1).all() and len(self.before)==len(self.free)
        self.q,self.v = e.observe()
        with np.load(BASELINE) as ref:
            distance = float(np.linalg.norm(self.q-ref['q'],axis=1).max()*1000)
            self.note('reset',shift_mm=record['y_mm'],record=record,n=e.n,world_n=len(self.free),
                      near_mid=self.q[1271],ref_mid=ref['q'][1271],reference_delta_mm=distance,
                      static_hash=static_digest(self.static,self.free[e.n:],self.before[e.n:]))
        np.savez_compressed(out/'mesh.npz',**e.mesh)
        self.sample('S0',self.last)
        self.score('S0',e.check,e.passed,0 if e.passed else 1440)
        proof.update(q=digest(self.q),v=digest(self.v),window=digest(q,v),static=self.events[0]['static_hash'],
                     pose=digest(self.last.j,self.last.tip,self.last.gap),baseline_max_mm=distance)
        dump(out/'initial.json',proof)
