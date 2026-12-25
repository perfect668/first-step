"""EnJade shell with independent static triangle obstacles, all coordinates in metres."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from enjade import Simulation, SimulationCfg, SolverSettings, ShellMaterial, ContactSettings
from enjade.model.body_model import BodyModel
from cloth import flags

HERE=Path(__file__).resolve().parent


def config():
    return json.loads((HERE/"config.json").read_text())


def grid(center,size,count):
    x,y=[np.linspace(-d/2,d/2,n) for d,n in zip(size,count)]
    a,b=np.meshgrid(x,y,indexing="ij")
    q=np.stack([a,b,0*a],axis=-1).reshape(-1,3)+center
    i=np.arange(len(q)).reshape(count)
    u=i[:-1,:-1].ravel()
    m=count[1]
    tri=np.vstack((np.c_[u,u+m,u+1],np.c_[u+m,u+m+1,u+1])).astype(np.int32)
    return dict(rest=q.astype('f'),faces=tri,near=i[:,0],far=i[:,-1],head=i[0],foot=i[-1],
                pinned=np.empty(0,np.int32))


def hull(v):
    h=ConvexHull(v)
    f=h.simplices.copy()
    a,b,c=v[f].transpose(1,0,2)
    inv=(np.cross(b-a,c-a)*h.equations[:,:3]).sum(1)<0
    f[inv]=f[inv,::-1]
    ids,idx=np.unique(f,return_inverse=True)
    return v[ids],idx.reshape(-1,3).astype(np.int32)


def box(p,size):
    return (np.array(list(np.ndindex(2,2,2)))-.5)*size+p


class Environment:
    def __init__(self,cfg,mesh,parts,batch=1):
        b=cfg["blanket"]
        m=ShellMaterial(**b["material"]).create_model(mesh['rest'],mesh['faces'],
                contact=ContactSettings(**b["contact"]),name="blanket")
        # Single stationary assembly. No contact pairs within the support itself.
        pieces=[hull(points) for points in parts.values()]
        v=np.vstack([p for p,f in pieces])
        idx=np.cumsum([0]+[len(p) for p,f in pieces])
        f=np.vstack([t+i for (_,t),i in zip(pieces,idx)])
        origin=v.mean(0)
        table=BodyModel(v-origin,f,1.,np.eye(3),mode="static",translation=origin,name="bed")
        m=m.with_bodies([table])
        solver=SolverSettings(inner=b["inner"],hybrid_dat_coordinates="auto")
        self.sim=Simulation(m,cfg=SimulationCfg(dt=1/b["hz"],sweeps=b["sweeps"],solver=solver),
             num_envs=batch,batch_execution="concurrent",cache_capacity=b["cache_capacity"])
        self.run=self.sim.capture_run()
        self.n=len(mesh['rest'])
        self.batch=batch
        self.tick=0
        self.mesh=mesh
        self.cfg=cfg
        self.world=self.sim.worlds[0]
        assert batch==1 or (self.run.independent and self.sim.batch_execution=="concurrent")
        for w in self.sim.worlds:
            assert (flags(w).numpy()[:self.n]&1).all()
            np.testing.assert_allclose(w.positions()[:self.n],mesh["rest"],atol=1.e-6)

    def advance(self,steps=1):
        state=self.run.launch(steps).result()
        self.tick+=steps
        if state["error"] or state["completed"]!=self.tick:
            raise RuntimeError((self.tick,state))
        for s in state.get('worlds',[]):
            if s["error"] or s["completed"]!=self.tick:
                raise RuntimeError(s)
        return state

    def observe(self):
        return self.world.positions()[:self.n].copy(),self.world.velocities()[:self.n].copy()


def probe(dst):
    # Two tiny meshes in successive trials: on the finite box, outside the box.
    cfg=config()
    log=[]
    for x in (0.,.24):
        sheet=grid([x,0,.09],[.12,.12],[7,7])
        env=Environment(cfg,sheet,{"pad":box([0.,0.,-.025],[.25,.25,.05])})
        env.advance(35)
        q,v=env.observe()
        row=dict(x=x,N=len(q),steps=env.tick,z_min=float(q[:,2].min()),z_max=float(q[:,2].max()))
        log.append(row)
        print(row,flush=True)
        del env
    assert 0<=log[0]["z_min"]<=log[0]["z_max"]<.008 and log[1]["z_max"]<-.15
    dst.write_text(json.dumps(log,indent=2)+"\n")


def initialize(cfg=None,with_manikin=True,batch=1):
    """Fresh, unpinned suspended reference. Each world has its own clock."""
    from geometry import load_scene
    cfg=cfg or config()
    b=cfg["blanket"]
    mesh=grid(b['center'],b['size'],b['count'])
    bed,dummy,_=load_scene(cfg)
    parts={**bed,**dummy} if with_manikin else bed
    assert min(mesh['rest'][:,2])>max(a[:,2].max() for a in parts.values())
    return Environment(cfg,mesh,parts,batch)


def stability(q,v):
    spans=np.linalg.norm(np.ptp(q,axis=0),axis=1)*1000
    speed=np.linalg.norm(v,axis=-1)*1000
    return dict(rms_mm_s=float(np.sqrt(np.mean(speed**2))),max_mm_s=float(speed.max()),
                rms_extent_mm=float(np.sqrt(np.mean(spans**2))),max_extent_mm=float(spans.max()))


def stable(rec,cfg):
    return all(rec[k]<=cfg["settling"][k] for k in ('rms_mm_s','rms_extent_mm','max_extent_mm'))


def reset(cfg=None,record=False,with_manikin=True):
    """Rebuild S0 by replaying free settling. Do not reuse a deformed rest mesh or solve from q alone."""
    env=initialize(cfg,with_manikin)
    params=env.cfg["settling"]
    n,w=params['timeout'],params['window']
    if not record:
        env.advance(n-w)
    states=[env.observe()]
    for _ in range(n if record else w):
        env.advance()
        states.append(env.observe())
    q,v=map(np.stack,zip(*states))
    env.check=stability(q[-w-1:],v[-w-1:])
    env.passed=stable(env.check,env.cfg)
    if record:
        env.history=(q,v)
    if with_manikin and not env.passed:
        raise RuntimeError(("S0 failed to settle",env.check))
    return env


if __name__=="__main__":
    import sys
    probe(Path(sys.argv[1]))
