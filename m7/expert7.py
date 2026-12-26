"""Training-only DAgger teacher. The student's own decision always drives the live H1."""
from pathlib import Path
import os
import numpy as np
from scipy.interpolate import CubicSpline
from common7 import root,dump,load,read,digest,STAGES,LENGTHS,REMOVE
from motion import Kinematics,smooth,STRIDE
from kin7 import command,Frame
from policy import pose

GAIN = .32
MAX_ADJUSTMENT = .004


def nominal(lift,close,anchor):
    # Reconstruct M5's Cartesian teacher from its measured contact / post-lift pose.
    # It is available to this query only, never to the action generator or C.
    if lift:
        x = close
        via = np.array([x,x+[-.005,-.012,.135],[x[0]-.036,-.265,1.045],
                        [.454,-.086,1.324],[.35,.135,1.278],[.165,.345,.994]])
        ns = np.cumsum([0,31,32,*LENGTHS[:3]])
        return CubicSpline(ns,via,bc_type='clamped')(np.arange(ns[2],ns[-1]+1))
    previous = anchor
    path = [anchor]
    for n,goal in zip(LENGTHS[3:],([.595,-.185,1.111],[.745,-.315,.99],[.772,-.373,.938])):
        for i in range(1,n+1):
            path.append(previous+smooth(i/n)*(np.asarray(goal)-previous))
        previous = np.array(goal)
    return np.stack(path)


def adjust(target,current):
    d = GAIN*(target-current)
    return d*min(1.,MAX_ADJUSTMENT/max(np.linalg.norm(d),1.e-15))


def ask(k,prev,frame,reference,i,screen):
    error = reference[i]-prev.tip[:3,3]
    base = reference[i+1]-reference[i]
    correction = adjust(reference[i],prev.tip[:3,3])
    why = ''
    proposed = np.full(3,np.nan)
    gap = np.nan
    for fraction in (1.,.5,.25):
        trial = base+fraction*correction
        try:
            cmd = command(k,prev,frame,trial)
        except (ValueError,np.linalg.LinAlgError) as failure:
            why = 'speed' if 'speed' in str(failure) else 'ik_or_limit'
            continue
        gap = np.linalg.norm(cmd.tip[:3,3]-reference[i+1])
        if gap>np.linalg.norm(error)+3.e-8:
            why = 'not_corrective'
            continue
        why = screen(cmd)
        if not why:
            proposed = trial
            break
    return dict(label=proposed,valid=not why,why=why,ratio=fraction if not why else 0.,
                original=reference[i],next_goal=reference[i+1],feedforward=base,
                error=np.linalg.norm(error),remaining=gap)


class Correction:
    def __init__(self,s):
        from worlds import Pool
        from audit import Checker
        from scene7 import placement
        self.kin = Kinematics(s.cfg)
        with placement(s.cfg):
            self.pool = Pool(s.cfg,1)
        np.testing.assert_array_equal(self.pool.env.mesh['rest'],s.env.mesh['rest'])
        self.checker = Checker(Path(os.environ['M5_LIB'])/'intersect.so',s.cfg,self.kin)
        self.log = []
        self.warm = False

    def begin(self,s,plan):
        close = next(e for e in reversed(s.events) if e['event']=='close')
        self.path = nominal(plan.lift,np.array(close['T'])[:3,3],plan.anchor)
        assert len(self.path)==len(plan.frames)+1
        assert np.max(abs(self.path[0]-s.last.tip[:3,3]))<1.e-7

    def query(self,s,plan,index,x,student):
        from worlds import Snapshot
        from audit import forward
        from planner6 import evidence
        f = plan.frames[index]
        before = evidence(s)
        obs = Snapshot.live(s,f.phase)
        pool = self.pool
        if not self.warm:
            pool.start(obs,True)
            pool.run.launch(1)
            assert not pool.run.result()['error']
            self.warm = True

        def screen(cmd):
            # One separate five-tick feasibility probe using the same reset
            # convention as the planner. Never bind or advance the real world.
            pool.start(obs)
            kin = list(self.kin.ticks(s.last,cmd))
            q = []
            for a in kin:
                pool.drive(0,a.tip,a.gap)
                pool.run.launch(1)
                q.append(pool.read()[0])
            status = pool.run.result()
            if status['error'] or status['completed']!=STRIDE or not np.isfinite(q).all():
                return 'solver'
            transforms = forward(self.kin,np.stack([a.j for a in kin]),np.array([a.gap for a in kin]))
            hit = self.checker.audit(transforms,np.stack(q),pool.env.mesh['faces'])
            return 'collision' if np.any(hit>=0) else ''

        label = ask(self.kin,s.last,f,self.path,index,screen)
        after = evidence(s)
        assert before==after
        self.log.append(dict(tick=s.env.tick,phase=f.phase,cursor=f.cursor,obs=x,student=student,
                             before=repr(before),after=repr(after),**label))

    def finish(self,s):
        self.checker.close()
        if self.log:
            np.savez_compressed(s.out/'labels.npz',**{k:np.stack([x[k] for x in self.log]) for k in self.log[0]})


def preflight():
    # Check teacher targets on *every* recorded control of the standard M5 run.
    p = root()/'teacher/tr00'
    motion = load(p/'motion.npz')
    d = load(p/'steps.npz')
    events = read(p/'events.json')
    first = next(r for r in events if r['event']=='close')
    origin = np.array(first['T'])[:3,3]
    k = Kinematics(read(p/'config.json'))
    original,perturbed,solver = [],[],[]
    for removal in (True,False):
        ids = np.flatnonzero(np.isin(d['phase'],REMOVE)==removal)
        anchor = d['tip'][ids[0],:3,3]
        ref = nominal(removal,origin,anchor)
        for j,i in enumerate(ids):
            f = Frame(d['phase'][i],d['cursor'][i],d['command'][i,:3,:3],motion['j'][d['end'][i]-1440,:4])
            start = k.fk(d['j'][i],d['gap'][i])
            label = ask(k,start,f,ref,j,lambda c:'')
            assert label['valid']
            error = np.linalg.norm(label['label']-d['delta'][i])
            assert error<2.e-8
            original.append(error)
            if f.cursor in (0,LENGTHS[STAGES.index(f.phase)]//2):
                for sign in (-1,1):
                    shift = sign*np.array([.003,-.004,.002])
                    T = start.tip.copy()
                    T[:3,3] += shift
                    q = k.fk(k.solve(T,start.j[:4],start.j[4:]),start.gap,T)
                    result = ask(k,q,f,ref,j,lambda c:'')
                    assert result['valid'] and result['remaining']<result['error']*.8
                    perturbed.append(dict(stage=f.phase,tick=d['tick'][i],shift=shift,**result))
    dump(root()/'teacher_probe.json',dict(n=len(original),max_m=max(original),perturbations=perturbed))
    print('EXPERT_OK',len(original),max(original),len(perturbed),flush=True)


if __name__=='__main__':
    preflight()
