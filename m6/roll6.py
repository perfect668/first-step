"""Full-geometry EnJade rollouts and feasibility checks for a finite set of increments."""
from pathlib import Path
import os
import numpy as np
from worlds import Pool, now
from motion import Command, Kinematics, STRIDE, CLOSED
from paths import advance, released_target, enough, ACTIVE
from cost6 import Metrics, local_strain, incident, contributions
from audit import Checker,forward

ERRORS = ('valid','ik','speed','solver','nonfinite','collision','limit')
PHASES = ('unused',*ACTIVE,'let_go','release')


def arrays(n,H):
    def f(*tail):return np.full((n,H,*tail),np.nan)
    return dict(ok=np.zeros((n,H),bool),error=np.zeros(n,np.int16),failed_at=np.zeros(n,np.int16),
        solver_error=np.zeros(n,np.int64),completed=np.zeros(n,np.int16),pair=np.full(n,-1,np.int32),
        phase=np.zeros((n,H),np.int8),unbind=np.zeros((n,H),bool),
        gap=f(),tips=f(4,4),j=f(11),delta=f(3),applied=np.zeros((n,H,3)),drift=f(3),
        covered=np.full((n,H),-1,np.int32),lost=np.full((n,H,4),-1,np.int32),peak=f(),p99=f(),
        q=np.full((n,H,1891,3),np.nan,dtype=np.float32))


def reject(rec,i,h,code):
    if rec['error'][i]==0 or rec['failed_at'][i]>h+1:
        rec['error'][i] = code
        rec['failed_at'][i] = h+1


class Clock:
    def __init__(self):
        self.start = self.t = now()
        self.row = dict(path_ms=0.,sync_ms=0.,kin_ms=0.,sim_ms=0.,score_ms=0.,other_ms=0.,feedback_ms=0.)

    def add(self,key):
        t = now()
        self.row[key+'_ms'] += (t-self.t)*1000
        self.t = t

    def finish(self,obs,build):
        self.add('other')
        self.row['path_ms'] += build
        return dict(tick=obs.tick,phase=obs.phase,total_ms=(self.t-self.start)*1000+build,**self.row)


class Forward:
    def __init__(self,cfg,mesh,q0,params):
        self.cfg = params
        self.mesh = mesh
        self.metric = Metrics(cfg,mesh,q0)
        self.k = Kinematics(cfg)
        self.checker = Checker(Path(os.environ['M5_LIB'])/'intersect.so',cfg,self.k)
        self.pools = {size:Pool(cfg,size) for size in sorted({1,params['batch']})}
        self.warmed = False

    def warm(self,obs):
        # The very first graph launch need not match a later reset. Discard it.
        # No extra action is sent to the execution environment.
        start = now()
        for pool in self.pools.values():
            pool.start(obs,True)
            pool.run.launch(1)
            status = pool.run.result()
            assert not status['error'] and status['completed']==1
            for w in pool.ws:
                pool.verify_static(w)
        self.warmed = True
        return (now()-start)*1000

    def batch(self,obs,path,index,ids,noise,rec,clock,order_size,substeps):
        k = self.k
        pool = self.pools[order_size]
        assert self.warmed and len(ids)==order_size
        pool.start(obs)
        current = [Command(j,hand.width,hand.T,hand.T) for (j,_,_),hand in zip(pool.lanes,pool.hands)]
        origin = [None]*len(ids)
        opened = np.zeros(len(ids),int)
        offsets = np.zeros((len(ids),3))
        trace = []
        clock.add('sync')
        for h in range(noise.shape[1]):
            pos = index+h
            cmds = {}
            for lane,i in enumerate(ids):
                if rec['error'][i]:
                    continue
                prev = current[lane]
                try:
                    if origin[lane] is None:
                        step = path.steps[pos]
                        delta = noise[i,h]
                        cmd = advance(k,prev,step,delta)
                        rec['applied'][i,h] = delta
                        rec['phase'][i,h] = PHASES.index(step.phase)
                        offsets[lane] = cmd.tip[:3,3]-step.current.tip[:3,3]
                    else:
                        opened[lane] += 1
                        cmd = released_target(k,origin[lane],path.lift,opened[lane],prev)
                        rec['phase'][i,h] = PHASES.index('let_go' if path.lift else 'release')
                        rec['unbind'][i,h] = opened[lane]==1
                    if not np.isfinite(cmd.j).all() or not np.isfinite(cmd.tip).all():
                        reject(rec,i,h,4)
                        continue
                    cmds[lane] = list(k.ticks(prev,cmd))
                except (ValueError,np.linalg.LinAlgError) as exc:
                    reason = str(exc)
                    reject(rec,i,h,2 if 'speed' in reason else (6 if 'range' in reason else 1))
                    continue
                rec['delta'][i,h] = cmd.tip[:3,3]-prev.tip[:3,3]
                rec['tips'][i,h] = cmd.tip
                rec['j'][i,h] = cmd.j
                rec['gap'][i,h] = cmd.gap
                rec['drift'][i,h] = offsets[lane]
                current[lane] = cmd
            clock.add('kin')
            if not cmds:
                break
            for lane in cmds:
                if rec['unbind'][ids[lane],h]:
                    pool.release(lane)
            steps = 1 if len(cmds)==len(ids) else [int(l in cmds) for l in range(len(ids))]
            for j in range(STRIDE):
                for lane,trajectory in cmds.items():
                    cmd = trajectory[j]
                    pool.drive(lane,cmd.tip, cmd.gap)
                pool.run.launch(steps)
                if substeps and h==0:
                    # First *executed* command gets all five collision samples.
                    assert len(ids)==1
                    trace.append((cmd.j,cmd.gap,pool.read()[0]))
            status = pool.run.result()
            statuses = status.get('worlds',[status])
            points = pool.read()
            active = []
            for lane in cmds:
                i = ids[lane]
                status = statuses[lane]
                rec['completed'][i] = status['completed']
                if status['error']:
                    rec['solver_error'][i] = status['error']
                    reject(rec,i,h,3)
                    continue
                assert status['completed']==(h+1)*STRIDE
                xyz = points[lane]
                if not np.isfinite(xyz).all():
                    reject(rec,i,h,4)
                    continue
                g = pool.hands[lane]
                if len(g.ids):
                    assert np.max(abs(xyz[g.ids]-g.target()))<2.e-6
                rec['ok'][i,h] = True
                rec['q'][i,h] = xyz
                active.append(lane)
            clock.add('sim')
            if not active:
                break
            counts = self.metric.count(points[active])
            for lane,count in zip(active,counts):
                i = ids[lane]
                rec['covered'][i,h] = count
                if origin[lane] is not None:
                    continue
                stop = enough(path.steps[pos].phase,count,self.metric.total,current[lane].tip[0,3])
                if pos+1==len(path.steps) or stop:
                    origin[lane] = current[lane]
            clock.add('score')
        return trace

    def collisions(self,q,j,gap):
        poses = forward(self.k,j,gap)
        return self.checker.audit(poses,q,self.mesh['faces'])

    def evaluate(self,obs,path,index,noise,groups,clock,substeps=False):
        n,H,_ = noise.shape
        assert H==self.cfg['H'] and sorted(i for group in groups for i in group)==list(range(n))
        rec = arrays(n,H)
        rec['noise'] = noise
        clock.add('other')
        for group in groups:
            trace = self.batch(obs,path,index,group,noise,rec,clock,len(group),substeps)
            if trace:
                j,gap,q = map(np.stack,zip(*trace))
                hit = self.collisions(q,j,gap)
                rec['first_hits'] = hit
                if np.any(hit>=0):
                    reject(rec,group[0],0,5)
                    rec['pair'][group[0]] = np.where(hit>=0)[1][0]
                clock.add('kin')
        mask = rec['ok']
        if mask.any():
            q = rec['q'][mask]
            hits = self.collisions(q,rec['j'][mask],rec['gap'][mask])
            for (i,h),row in zip(np.argwhere(mask),hits):
                bad = np.flatnonzero(row>=0)
                if len(bad) and (rec['failed_at'][i]==0 or rec['failed_at'][i]>h+1):
                    reject(rec,i,h,5)
                    rec['pair'][i] = bad[0]
            clock.add('kin')
            rec['lost'][mask] = self.metric.lost(q)
            patch = incident(self.mesh,obs.grip.ids)
            ratio = local_strain(q,patch)
            rec['peak'][mask] = ratio.max(1)
            rec['p99'][mask] = np.percentile(ratio,99,axis=1)
        rec['terms'],rec['cost'] = contributions(rec,self.cfg,self.metric.denom,path.lift)
        valid = rec['error']==0
        assert np.isfinite(rec['cost'][valid]).all() and (rec['completed'][valid]==STRIDE*H).all()
        clock.add('score')
        return rec
