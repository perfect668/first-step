"""Direct and refined control share one pure action policy and the same IK."""
from pathlib import Path
import numpy as np
from common7 import STAGES,LENGTHS,read,dump,digest
from features7 import Policy,observe
from kin7 import StudentArm,Schedule,command
from worlds import now


class Student:
    def __init__(self,s,group,model,record):
        self.policy = Policy(model)
        self.mode = group
        self.planner = self.teacher = None
        self.actions = []
        if group=='D':
            from expert7 import Correction
            self.teacher = Correction(s)
        if group in ('C','Z'):
            from refine7 import Planner
            self.planner = Planner(s,self.policy,record,group=='Z')

    def stream(self,s,phase):
        since = now()
        k = s.kin
        if phase=='spread':
            k.schedule = Schedule.cover(s.last)
        plan = k.schedule
        if phase in ('to_knee','spread'):
            self.index = 0
            if self.teacher:
                self.teacher.begin(s,plan)
        for cursor in range(LENGTHS[STAGES.index(phase)]):
            f = plan.frames[self.index]
            assert f.phase==phase and f.cursor==cursor and len(s.grip.ids)>0
            assert k.at is s.last
            t0 = now()
            obs = observe(s.q,s.last.tip,s.last.gap,phase,cursor,plan.anchor)
            action = self.policy(obs)
            t1 = now()
            tick = s.env.tick
            timing = dict(phase=phase,tick=tick,total_ms=0.,forward_ms=(t1-t0)*1000,
                reference_ms=0.,candidate_ms=0.,mix_ms=0.,command_ms=0.,
                other_ms=(t0-since)*1000,feedback_ms=0.)
            rec = dict(tick=tick,frame=self.index,cursor=cursor,phase=phase,obs=obs,
                       anchor=plan.anchor,action=action,issued=np.full(3,np.nan),
                       joint=s.last.j,rotation=f.rotation,posture=f.support)
            self.actions.append(rec)
            s.timing.append(timing)
            if self.teacher:
                self.teacher.query(s,plan,self.index,obs,action)
            try:
                delta = action
                if self.planner:
                    delta = self.planner.decide(s,plan,self.index,obs,action,timing)
                begin = now()
                cmd = command(k,s.last,f,delta)
                k.step(cmd)
                rec['issued'] = delta
                timing['command_ms'] = (now()-begin)*1000
            except ValueError as err:
                timing['error'] = str(err)
                if not self.planner:
                    timing['command_ms'] = (now()-begin)*1000
                raise
            finally:
                timing['total_ms'] = sum(v for k,v in timing.items() if k.endswith('_ms') and k!='total_ms')
            self.index += 1
            yield cmd
            since = now()

    def finish(self,s):
        if self.actions:
            np.savez_compressed(s.out/'network.npz',**{
                k:np.stack([r[k] for r in self.actions]) for k in self.actions[0]})
        if self.teacher:
            self.teacher.finish(s)
        if self.planner:
            self.planner.finish(s)
