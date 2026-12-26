"""Prior-guided MPPI. Solver rollouts and the execution environment never share buffers."""
import json
import os
import numpy as np
from pathlib import Path
from cloth import digest, flags
from assess import save
from cost6 import combine, TERMS
from paths import advance
from worlds import Snapshot, now
from roll6 import Forward, Clock, ERRORS, PHASES


def evidence(s):
    w,g = s.env.world,s.grip
    h = w.contact_history
    fields = ('control','seen','state','previous','numeric_counts','corner_masks','ids','rows')
    history = digest(*(getattr(h,k).numpy() for k in fields))
    return dict(tick=s.env.tick,contact=history,clock=digest(s.env.run.state.numpy()),
        state=digest(w.positions(),w.velocities(),flags(w).numpy(),w.target.numpy(),s.q,s.v),
        tool=digest(s.last.j,s.kin.at.j,s.last.tip,g.T,g.ids,g.local,g.width,s.kin.support),
        n_rows=len(s.rows),events=len(s.events))


def groups(cfg,order=None):
    k,b = cfg['K'],cfg['batch']
    assert k%b==0
    if order is None:
        order = np.arange(k)
    return np.asarray(order).reshape(-1,b).tolist()+[[k]]


def first_valid(rec):
    return bool(rec['ok'][0,0] and rec['failed_at'][0]!=1)


class Planner:
    def __init__(self,s,cfg,seed):
        t = now()
        self.cfg = cfg
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.k = cfg['K']
        self.h = cfg['H']
        self.model = Forward(s.cfg,s.env.mesh,s.q,cfg)
        self.log = []
        self.queries = []
        self.audits = []
        self.warm_ms = 0.
        self.setup_ms = (now()-t)*1000
        for pool in self.model.pools.values():
            assert pool.static_hash==s.events[0]['static_hash']
            np.testing.assert_array_equal(pool.env.mesh['rest'],s.env.mesh['rest'])
        print('planner created',round(self.setup_ms,1),'ms',flush=True)

    def draw(self):
        noise = np.zeros((self.k+1,self.h,3))
        if self.cfg.get('antithetic',False):
            # Paired +/- trajectories keep zero sample mean with a small K.
            assert self.k%2==0
            half = self.k//2
            noise[:half] = self.rng.normal(0,self.cfg['sigma_m'],(half,self.h,3))
            noise[half:self.k] = -noise[:half]
        else:
            noise[:self.k] = self.rng.normal(0,self.cfg['sigma_m'],(self.k,self.h,3))
        return noise

    def propose(self,obs,path,idx,noise,clock,order=None):
        k = self.k
        rec = self.model.evaluate(obs,path,idx,noise,groups(self.cfg,order),clock)
        w,mix,why = combine(rec['cost'][:k],rec['applied'][:k],self.cfg)
        clock.add('score')
        return rec,w,mix,why

    def plan(self,obs,prev,path,idx,noise,clock):
        k = self.k
        rec,w,mix,why = self.propose(obs,path,idx,noise,clock)
        # Later mixed poses are diagnostic. Only its first command is subject to
        # the five-substep gate. Later decisions see a fresh live cloth observation.
        attempt = np.zeros_like(mix) if why else mix
        trial = self.model.evaluate(obs,path,idx,attempt[None],[[0]],clock,substeps=True)
        selected = trial
        if not first_valid(trial) and not why:
            why = 'mix_'+ERRORS[trial['error'][0]]
            selected = self.model.evaluate(obs,path,idx,np.zeros_like(attempt)[None],[[0]],clock,substeps=True)
        cmd = None
        fatal = not first_valid(selected)
        if not fatal:
            cmd = advance(self.model.k,prev,path.steps[idx],np.zeros(3) if why else mix[0])
            np.testing.assert_allclose(cmd.j,selected['j'][0,0],rtol=0.,atol=2.e-10)
        clock.add('kin')
        return rec,w,mix,why,trial,selected,cmd

    def decide(self,s,path,idx,build):
        audit = (not self.model.warmed or idx==0 or idx==len(path.steps)-1 or
                 path.steps[idx].phase!=path.steps[idx-1].phase)
        before = evidence(s)
        if not self.model.warmed:
            self.warm_ms = self.model.warm(Snapshot.live(s,path.steps[idx].phase))
        clock = Clock()
        step = path.steps[idx]
        obs = Snapshot.live(s,step.phase)
        noise = self.draw()
        clock.add('other')
        rec,w,mix,why,trial,selected,cmd = self.plan(obs,s.last,path,idx,noise,clock)
        stats = clock.finish(obs,build)
        after = evidence(s)
        assert before==after
        self.audits.append(dict(phase=step.phase,before=before,after=after))
        arrays = {key:np.concatenate([rec[key],trial[key]],axis=0) for key in rec}
        self.queries.append(arrays.pop('q'))
        row = dict(tick=obs.tick,index=idx,stage=step.phase,grasp=obs.grip.ids.copy(),
            start=obs.grip.T.copy(),start_j=obs.j,local=obs.grip.local.copy(),start_gap=obs.grip.width,
            prior=step.delta,prior_pose=step.current.tip,prior_j=step.current.j,
            weight=w,weighted=mix,reason=why,failed=cmd is None,
            first_checked=int(selected['error'][0]),first_fail=int(selected['failed_at'][0]),
            first_hits=int(np.sum(selected.get('first_hits',np.array([-1]))>=0)),
            proposed=np.full(3,np.nan) if cmd is None else cmd.tip[:3,3]-s.last.tip[:3,3],
            **arrays)
        self.log.append(row)
        v = int((rec['error'][:self.k]==0).sum())
        if len(self.log)%10==1 or audit or why or cmd is None:
            print('iter',len(self.log),obs.tick,step.phase,'ok',v,'change_mm',
                round(np.linalg.norm(row['proposed']-row['prior'])*1.e3,3),'ms',round(stats['total_ms'],1),
                'predict',rec['covered'][-1,-1],trial['covered'][0,-1],why,flush=True)
        if cmd is None:
            s.timing.append(stats)
            raise ValueError('rule first command infeasible: '+ERRORS[selected['error'][0]])
        return cmd,stats

    def finish(self,out):
        c = self.model.checker
        save(out/'planner.json',dict(seed=self.seed,params=self.cfg,decisions=len(self.log),
             setup_ms=self.setup_ms,warmup_ms=self.warm_ms,audit=self.audits,
             denominators=self.model.metric.denom,terms=TERMS,errors=ERRORS,phases=PHASES,
             pairs=np.array(c.names)[np.array(c.pairs)]))
        if self.log:
            np.savez(out/'decisions.npz',**{k:np.stack([r[k] for r in self.log]) for k in self.log[0]})
            np.save(out/'predicted_q.npy',np.stack(self.queries))
        c.close()
