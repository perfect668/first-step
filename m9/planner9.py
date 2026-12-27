"""M7 prior / independent EnJade lanes on a controller-owned state.

The only world handles passed to this module are the new planning copies. M7's
nominal reference is rolled forward with fresh simulated policy inputs.
The two batches share that prior and only the weighted first action is sent.
"""
from time import perf_counter
import numpy as np
from common9 import dump,digest
from common7 import params
from refine7 import Planner,Engine,Prior,incomplete,CODES,ORDER
from planner6 import first_valid
from worlds import Snapshot,now
from roll6 import Clock,PHASES
from cost6 import TERMS
from motion import STRIDE

def fingerprint(obs):
    g=obs.grip
    return digest(obs.q,g.T,g.width,g.ids,g.local,obs.j,obs.tick,obs.phase)

class Receding(Planner):
    def __init__(self,cfg,mesh,initial,policy,seed,audit=False):
        t=perf_counter()
        self.cfg=cfg6=params()
        self.seed=seed
        self.zero=False
        self.policy=policy
        self.rng=np.random.default_rng(seed)
        self.k,self.h,self.b=cfg6['K'],cfg6['H'],cfg6['batch']
        assert (self.k,self.h,self.b)==(8,5,4) and cfg6['antithetic']
        # Nominal M4 rest lengths, never the scenario transform. All initial
        # exposure masks come from the controller's own S0 observation.
        self.model=Engine(cfg,mesh,initial,cfg6)
        self.initial=digest(initial)
        self.masks=digest(*self.model.metric.base.values())
        self.audit=audit
        self.log=[]
        self.warm_status=[]
        self.warm_ms=0.
        self.setup_ms=(now()-t)*1000

    def warm_observation(self,obs):
        t=now()
        for n,pool in self.model.pools.items():
            pool.start(obs,True)  # measured pose, estimated pins and zero speeds
            pool.run.launch(1)
            st=pool.run.result()
            self.warm_status.append(dict(size=n,error=int(st['error']),completed=int(st['completed']),
                                         input=fingerprint(obs)))
            for w in pool.ws:pool.verify_static(w)
        # No warm-up result or stale history is used. Evaluate the reference
        # from a fresh reset even if a warm-up launch rejected the estimate.
        self.model.warmed=True
        self.warm_ms=(now()-t)*1000

    def decide(self,obs,plan,index,x0,u0,timing):
        f=plan.frames[index]
        assert type(obs) is Snapshot and obs.phase==f.phase and len(obs.grip.ids)
        before=fingerprint(obs)
        if not self.model.warmed:self.warm_observation(obs)
        t0=now()
        path=Prior(plan,index,self.policy,x0,u0,self.h)
        noise=self.draw()
        np.testing.assert_array_equal(noise[4:],-noise[:4])
        zero=np.zeros((1,self.h,3))
        t1=now()
        ref=self.model.evaluate(obs,path,index,zero,[[0]],Clock(),substeps=True)
        path.freeze()
        t2=now()
        usable=bool(ref['ok'].all())
        if usable:
            rec,w,mix,why=self.sample(obs,path,noise,range(self.k))
        else:
            rec,w,mix,why=incomplete(self.k,noise),np.zeros(self.k),zero[0],'short_reference'
        t3=now()
        if usable:
            trial=self.model.evaluate(obs,path,index,mix[None],[[0]],Clock(),substeps=True)
            if not why and not first_valid(trial):
                why='mix_'+CODES[trial['error'][0]]
        else:
            trial=incomplete(1,zero)
        chosen=ref if why else trial
        fatal=not first_valid(chosen)
        decision=np.full(3,np.nan) if fatal else u0+(0. if why else mix[0])
        t4=now()
        timing.update(mppi_ms=(t4-t0)*1000,reference_ms=(t2-t1)*1000,
                      candidate_ms=(t3-t2)*1000,mix_ms=(t4-t3)*1000,
                      future_network_ms=path.inference)
        # One development-only lane-permutation test, outside decision timing.
        swap=''
        if self.audit and usable and not self.log:
            alt,w2,m2,_=self.sample(obs,path,noise,ORDER)
            for key in rec:np.testing.assert_array_equal(rec[key],alt[key],err_msg=key)
            np.testing.assert_array_equal(w,w2)
            np.testing.assert_array_equal(mix,m2)
            swap=digest(*(alt[k] for k in sorted(alt)),w2,m2)
        assert before==fingerprint(obs)
        data={k:np.concatenate([rec[k],ref[k],trial[k]]) for k in rec if k!='q'}
        hits=lambda r:r.get('first_hits',np.full((STRIDE,len(self.model.checker.pairs)),-1,np.int32))
        self.log.append(dict(tick=obs.tick,index=index,phase_name=f.phase,start=obs.grip.T.copy(),
            start_gap=obs.grip.width,start_j=obs.j,anchor=plan.anchor,input_hash=before,swap=swap,
            ref_x=path.x,ref_action=path.u,ref_active=path.active,ref_xyz=path.target,
            weights=w,weighted=mix,reason=why,fatal=fatal,issued=decision,
            first_contact=np.stack([hits(ref),hits(trial)]),q_reference=ref['q'][0,0],
            q_first=chosen['q'][0,0],**data))
        if len(self.log)==1 or not len(self.log)%25 or fatal:
            print('DECISION',len(self.log),obs.tick,f.phase,why,fatal,round(timing['mppi_ms'],1),flush=True)
        if fatal:raise ValueError('network first command infeasible: '+CODES[chosen['error'][0]])
        return decision

    def finish(self,out):
        c=self.model.checker
        dump(out/'planner.json',dict(seed=self.seed,params=self.cfg,decisions=len(self.log),
             setup_ms=self.setup_ms,warmup_ms=self.warm_ms,warmup=self.warm_status,
             initial=self.initial,protected_masks=self.masks,model=self.policy.sha,
             denominators=self.model.metric.denom,terms=TERMS,errors=CODES,phases=PHASES,
             pairs=np.array(c.names)[np.array(c.pairs)],velocity='all zero at each independent reset'))
        if self.log:
            np.savez_compressed(out/'decisions.npz',**{k:np.stack([r[k] for r in self.log]) for k in self.log[0]})
        c.close()
