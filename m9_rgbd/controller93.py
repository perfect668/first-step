"""Controller process. Sole protocol: observe, do, wait; no access to simulator output.
In lift trials no grip is imposed on the preconditioner until verification ends.
"""
from pathlib import Path
import numpy as np
from common9 import digest,array_sha
from control9 import Control as Base,Channel,now_ms
from condition9 import condition
from eye9 import predict
from rig93 import validate,TR
from fuse93 import fuse,SETTINGS
from cloth import Grip
from verify_grip93 import Trial,accept
from lift_path import programs
import policy

class StopProbe(ValueError):
    pass

class Control(Base):
    def __init__(self,port,group):
        super().__init__(port,True,False,None,False)
        self.mode,self.verify=SETTINGS['group'][group]
        self.pending=False
        self.trial=None
        self.frame=None
        self.close_number=0

    def sense(self):
        try:self.acquire()
        except Exception as exc:
            raise RuntimeError('invalid acquisition or reconstruction') from exc

    def acquire(self):
        tick=self.env.tick
        self.sensed_at=start=now_ms()
        p=self.port.request('observe',tick)
        recv=now_ms()
        validate(p,self.mode,tick)
        rgb=p['views'][TR]['raw']
        raw,net,crop=predict(rgb)
        t1=now_ms()
        fused,diag,fit=fuse(raw,p,self.mode)
        t2=now_ms()
        q,info=condition(fused,self.grip,self.env.mesh)
        t3=now_ms()
        code=array_sha(rgb)
        assert np.isfinite(q).all() and q.shape==(1891,3) and self.cache_tick<tick
        self.cache_tick=tick
        self.estimate=q
        if self.initial is None:
            assert tick==1440
            self.initial=q.copy()
        self.frame=dict(tick=tick,packet=p,used=q,diag=diag,tip=self.last.tip,
                        locked=bool(len(self.grip.ids)))
        self.note('observation',context=self.context,rgb=code,crop=crop,frame_ms=recv-start,
            vision_ms=net,vision_rpc_ms=t1-recv,fusion_ms=t2-t1,geometry_ms=t3-t2,sensor_ms=t3-start,
            raw_hash=digest(raw),fused_hash=digest(fused),used_hash=digest(q),
            correction=info,grip=self.grip.state(),mode=self.mode,fit=fit,pending=self.pending)
        self.measurements.append(dict(tick=tick,raw=raw,fused=fused,used=q,diag=diag,j=self.last.j.copy(),
            gap=self.last.gap,tip=self.last.tip.copy(),rgb=code,crop=crop))

    def start_trial(self,pre):
        start=now_ms()
        g=self.close_number
        key='scan' if g==1 else 'rescan'
        selected=next(e['selected'] for e in reversed(self.events) if e['event']==key)
        i=selected if g==1 else selected['i']
        assert self.frame['tick']==self.env.tick==pre['tick']+(10 if g==1 else 5)
        self.trial=Trial(pre,self.frame,self.grip,[i,i+(31 if g==1 else 1)],self.env.mesh)
        self.pending=True
        self.grip=Grip.empty(self.last.tip,self.last.gap)
        self.note('probe_start',grasp=g,pre=pre['tick'],probe_ms=now_ms()-start)

    def witness(self,phase):
        assert phase==('lift_edge' if self.close_number==1 else 'free_fold')
        self.context=phase+'_probe'
        _=self.q
        begin=now_ms()
        self.trial.add(self.frame)
        step=len(self.trial.motion.rows)
        self.note('probe_frame',grasp=self.close_number,step=step,probe_ms=now_ms()-begin)
        if step==self.trial.rules['commands']:
            start=now_ms()
            result=self.trial.decision()
            self.grip=accept(self.last.tip,result)
            self.pending=False
            self.trial=None
            self.note('verified_close',grasp=self.close_number,probe_ms=now_ms()-start,**result)
            print('VERIFIED',self.env.tick,result['label'],result['reason'],result['ids'],flush=True)
            if result['label']!='held':
                raise StopProbe('independent verification %d %s %s'%(self.close_number,result['label'],result['reason']))

    def send(self,phase,cmd,close,release):
        pre=self.frame
        super().send(phase,cmd,close,release)
        self.controls[-1]['generate_ms']=None
        if not self.verify:return
        try:
            if close:
                assert not self.pending
                self.close_number+=1
                self.start_trial(pre)
            elif self.pending:self.witness(phase)
        except StopProbe:raise
        except Exception as exc:raise RuntimeError('probe instrumentation') from exc

    def save(self,out):
        for x in self.controls:
            if x['generate_ms'] is None:x['generate_ms']=np.nan
        super().save(out)

def play(s):
    active=programs()[0] if s.verify else policy.full
    stopped=None
    try:active(s)
    except ValueError as err:
        stopped=str(err)
        s.note('stopped',reason=stopped)
        print('CONTROL STOP',stopped,flush=True)
    return stopped

def drive(pipe,group):
    s=Control(Channel(pipe),group)
    stop=play(s)
    # Output path is not provided until the last action has been decided.
    pipe.send(('end',s.env.tick,stop))
    out=Path(pipe.recv())
    s.save(out)
    pipe.close()
