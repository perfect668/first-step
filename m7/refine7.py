"""SILR sec. 3.4. One feedback prior, 8 sampled sequences, one mixed trajectory.
The execution world is read only until Student.stream issues a single command.
"""
import numpy as np
from common7 import dump,digest,params,STAGES
from features7 import observe,XYZ
from kin7 import command
from scene7 import placement
from motion import Command,STRIDE
from paths import enough,released_target
from worlds import Snapshot,now
from cost6 import TERMS,combine
from roll6 import Clock,Forward,PHASES,ERRORS,arrays,reject
from planner6 import evidence,first_valid

ORDER = [7,2,5,0,3,6,1,4]
CODES = (*ERRORS,'no_reference')


class Prior:
    """Only the one-lane, no-noise call may fill in these actions."""
    def __init__(self,plan,index,policy,x0,u0,horizon):
        self.plan,self.lift,self.index = plan,plan.lift,index
        self.policy = policy
        self.building = True
        self.x = np.full((horizon,len(x0)),np.nan,dtype='f')
        self.u = np.zeros((horizon,3))
        self.x[0],self.u[0] = x0,u0
        self.active = np.zeros(horizon,bool)
        self.target = np.full((horizon,3),np.nan)
        self.inference = 0.

    def action(self,h,q,prev,frame):
        if self.building:
            t = now()
            x = observe(q,prev.tip,prev.gap,frame.phase,frame.cursor,self.plan.anchor)
            if h:
                self.x[h] = x
                self.u[h] = self.policy(x)
            else:
                np.testing.assert_array_equal(x,self.x[0])
            self.inference += (now()-t)*1000.
            self.active[h] = True
        # A still-closed candidate after the prior opened gets zero nominal
        # translation plus its own noise. Never reuse a stale network output.
        return self.u[h]

    def freeze(self):
        self.building = False
        for x in (self.x,self.u,self.target,self.active):
            x.flags.writeable = False


class Engine(Forward):
    # Inherit M6 warmup, PCG reset, all geometry checks, costs, and evaluation.
    # Only the nominal increments, IK seeding and drift origin have changed.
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
        assert path.index==index
        assert not path.building or (order_size==1 and not np.any(noise))
        points = obs.q[None]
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
                        f = path.plan.frames[pos]
                        nominal = path.action(h,points[0],prev,f)
                        rec['phase'][i,h] = PHASES.index(f.phase)
                        rec['applied'][i,h] = noise[i,h]
                        cmd = command(k,prev,f,nominal+noise[i,h])
                        if path.building:
                            path.target[h:] = cmd.tip[:3,3]
                        offsets[lane] = cmd.tip[:3,3]-path.target[h]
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
                stop = enough(path.plan.frames[pos].phase,count,self.metric.total,current[lane].tip[0,3])
                if pos+1==len(path.plan.frames) or stop:
                    origin[lane] = current[lane]
            clock.add('score')
        return trace

def incomplete(n,noise,reason=7):
    r = arrays(n,noise.shape[1])
    r['error'][:] = reason
    r['noise'] = noise
    r['terms'] = np.full((n,noise.shape[1],len(TERMS)),np.nan)
    r['cost'] = np.full(n,np.nan)
    return r


class Planner:
    def __init__(self,s,policy,record,zero):
        t = now()
        self.cfg = cfg = params()
        self.seed = record['seed']
        self.zero,self.policy = zero,policy
        self.rng = np.random.default_rng(self.seed)
        self.k,self.h,self.b = cfg['K'],cfg['H'],cfg['batch']
        assert (self.k,self.h,self.b)==(8,5,4) and cfg['antithetic']
        with placement(s.cfg):
            self.model = Engine(s.cfg,s.env.mesh,s.q,cfg)
        for p in self.model.pools.values():
            assert p.static_hash==s.events[0]['static_hash']
            np.testing.assert_array_equal(p.env.mesh['rest'],s.env.mesh['rest'])
        self.log,self.queries,self.audits = [],[],[]
        self.warm_ms = 0.
        self.setup_ms = (now()-t)*1000
        print('Planner',round(self.setup_ms,1),'ms',flush=True)

    def draw(self):
        a = self.rng.normal(0,self.cfg['sigma_m'],(self.k//2,self.h,3))
        return np.concatenate([a,-a])*float(not self.zero)

    def sample(self,obs,path,noise,order):
        ids = np.asarray(order).reshape(-1,self.b).tolist()
        rec = self.model.evaluate(obs,path,path.index,noise,ids,Clock())
        w,mix,why = combine(rec['cost'],rec['applied'],self.cfg)
        return rec,w,mix,why

    def decide(self,s,plan,index,x0,u0,timing):
        f = plan.frames[index]
        before = evidence(s)
        if not self.model.warmed:
            self.warm_ms = self.model.warm(Snapshot.live(s,f.phase))
        t0 = now()
        obs = Snapshot.live(s,f.phase)
        path = Prior(plan,index,self.policy,x0,u0,self.h)
        noise = self.draw()
        zero = np.zeros((1,self.h,3))
        t1 = now()
        ref = self.model.evaluate(obs,path,index,zero,[[0]],Clock(),substeps=True)
        path.freeze()
        t2 = now()
        usable = bool(ref['ok'].all())
        if usable:
            rec,w,mix,why = self.sample(obs,path,noise,range(self.k))
        else:
            rec,w,mix,why = incomplete(self.k,noise),np.zeros(self.k),zero[0],'short_reference'
        t3 = now()
        # Even a more costly mix can move the arm. No cost veto or retuning.
        if usable:
            trial = self.model.evaluate(obs,path,index,mix[None],[[0]],Clock(),substeps=True)
            if not why and not first_valid(trial):
                why = 'mix_'+CODES[trial['error'][0]]
        else:
            trial = incomplete(1,zero)
        chosen = ref if why else trial
        fatal = not first_valid(chosen)
        decision = np.full(3,np.nan) if fatal else u0+(0. if why else mix[0])
        t4 = now()
        timing.update(reference_ms=(t2-t1)*1000,candidate_ms=(t3-t2)*1000,
                      mix_ms=(t4-t3)*1000,other_ms=timing['other_ms']+(t1-t0)*1000,
                      future_inference_in_reference=path.inference)
        # Independent swap across lanes AND batches after the decision. This
        # diagnostic replay is outside the decision timer and never drives H1.
        reordered = None
        if usable and not self.zero:
            alt,w2,m2,reason2 = self.sample(obs,path,noise,ORDER)
            for key in rec:
                np.testing.assert_array_equal(alt[key],rec[key],err_msg=key)
            np.testing.assert_array_equal(w,w2)
            np.testing.assert_array_equal(mix,m2)
            assert combine(rec['cost'],rec['applied'],self.cfg)[2]==reason2
            reordered = [digest(*(a[k] for k in sorted(a)),wt,mu)
                         for a,wt,mu in [(rec,w,mix),(alt,w2,m2)]]
            assert reordered[0]==reordered[1]
        if self.zero and usable:
            for key in ('q','j','tips','covered','unbind','gap','lost','applied','peak','p99'):
                np.testing.assert_array_equal(rec[key],np.repeat(ref[key],self.k,axis=0),err_msg=key)
                np.testing.assert_array_equal(trial[key],ref[key],err_msg=key)
            if not fatal:
                np.testing.assert_array_equal(decision,u0)
        after = evidence(s)
        assert before==after
        self.audits.append(dict(phase=f.phase,before=before,after=after,swap=reordered,
                                check_ms=(now()-t4)*1000))
        data = {key:np.concatenate([rec[key],ref[key],trial[key]]) for key in rec}
        self.queries.append(data.pop('q'))
        hits = lambda r: r.get('first_hits',np.full((STRIDE,len(self.model.checker.pairs)),-1,np.int32))
        self.log.append(dict(tick=obs.tick,index=index,phase_name=f.phase,start=obs.grip.T.copy(),
             start_gap=obs.grip.width,start_j=obs.j,anchor=plan.anchor,
             ref_x=path.x,ref_action=path.u,ref_active=path.active,ref_xyz=path.target,
             weights=w,weighted=mix,reason=why,fatal=fatal,issued=decision,
             first_contact=np.stack([hits(ref),hits(trial)]),**data))
        if len(self.log)%10==1 or f.cursor==0 or fatal or (why and not self.zero):
            print('DECIDE',len(self.log),obs.tick,f.phase,'valid',int((rec['error']==0).sum()),
                  'change_mm',round(np.linalg.norm(decision-u0)*1000,4),
                  'ref,mix',data['cost'][-2:].round(4),'ms',round((t4-t0)*1000,1),why,flush=True)
        if fatal:
            raise ValueError('network first command infeasible: '+CODES[chosen['error'][0]])
        return decision

    def finish(self,s):
        c = self.model.checker
        dump(s.out/'planner.json',dict(seed=self.seed,params=self.cfg,decisions=len(self.log),
             setup_ms=self.setup_ms,warmup_ms=self.warm_ms,audit=self.audits,zero=self.zero,
             model=self.policy.sha,denominators=self.model.metric.denom,terms=TERMS,
             errors=CODES,phases=PHASES,order=ORDER,pairs=np.array(c.names)[np.array(c.pairs)]))
        if self.log:
            np.savez_compressed(s.out/'decisions.npz',
                **{k:np.stack([r[k] for r in self.log]) for k in self.log[0]})
            np.save(s.out/'predicted_q.npy',np.stack(self.queries))
        c.close()
