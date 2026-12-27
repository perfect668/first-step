"""Sealed M9 controller. Has no execution episode, scene offsets or score API.
See Body.serve for the complete (synchronous) message protocol.
"""
from types import SimpleNamespace as NS
from time import perf_counter as clock
from pathlib import Path
import os
import numpy as np
from common9 import STAGES,LENGTHS,POLICY,nominal,read,dump,digest,array_sha
from features7 import Policy,observe
from kin7 import StudentArm,Schedule,command
from motion import OPEN,CLOSED,STRIDE
from paths import release_stream
from cloth import Grip
from screen import Entry
from pinch import capture
from score import Rays,regions
from eye9 import predict
from condition9 import condition
from worlds import Snapshot
import policy

def stack(out,data):
    if data:np.savez_compressed(out,**{k:np.stack([r[k] for r in data]) for k in data[0]})

def now_ms():return clock()*1000.

class Channel:
    def __init__(self,pipe):self._pipe=pipe
    def request(self,*message):
        self._pipe.send(message)
        return self._pipe.recv()

class Control:
    def __init__(self,port,visual,refine,seed,audit=False):
        self.port=port
        self.visual=visual
        self.refine=refine
        self.seed=seed
        self.audit=audit
        self.cfg,m=nominal()
        self.env=NS(mesh=m,tick=1440)
        self.kin=StudentArm(self.cfg)
        self.last=self.kin.at
        self.guard=Entry(self.cfg,self.kin)
        self.grip=Grip.empty(self.last.tip,OPEN)
        self.policy=Policy(POLICY)
        self.opened_planner=False
        self.rays=Rays(Path(os.environ['M5_LIB'])/'vertical.so')
        self.region=regions(self.cfg)['right_calf']
        self.controls=[]
        self.measurements=[]
        self.events=[]
        self.actions=[]
        self.timing=[]
        self.cache_tick=-1
        self.initial=None
        self.context='S0'
        self.index=0

    def note(self,event,**info):
        self.events.append(dict(tick=self.env.tick,event=event,**info))

    def sense(self):
        tick=self.env.tick
        self.sensed_at=start=now_ms()
        item=self.port.request('observe',tick)
        recv=now_ms()
        if self.visual:
            rgb=item
            assert type(rgb) is np.ndarray and rgb.shape==(1080,1920,3) and rgb.dtype==np.uint8
            raw,net,crop=predict(rgb)
            t1=now_ms()
            q,info=condition(raw,self.grip,self.env.mesh)
            t2=now_ms()
            code=array_sha(rgb)
        else:
            assert type(item) is np.ndarray and item.shape==(1891,3) and item.dtype==np.float32
            raw=q=item
            t1=t2=recv
            code=crop=''
            info={}
            net=0.
        assert np.isfinite(q).all() and q.shape==(1891,3)
        self.cache_tick=tick
        self.estimate=q
        if self.initial is None:
            assert tick==1440
            self.initial=q.copy()
        snap=dict(tick=tick,context=self.context,rgb=code,crop=crop,
                  frame_ms=recv-start,vision_ms=net,vision_rpc_ms=t1-recv,
                  geometry_ms=t2-t1,sensor_ms=t2-start,raw_hash=digest(raw),used_hash=digest(q),
                  correction=info,grip=self.grip.state())
        self.note('observation',**{k:v for k,v in snap.items() if k!='tick'})
        self.measurements.append(dict(tick=tick,raw=raw,used=q,j=self.last.j.copy(),gap=self.last.gap,
                                     tip=self.last.tip.copy(),rgb=code,crop=crop))

    @property
    def q(self):
        if self.env.tick!=self.cache_tick:self.sense()
        return self.estimate

    def fraction(self):
        n,_=self.rays.project(self.q[None],self.env.mesh['faces'],self.region)
        return float(n[0]/len(self.region.xy))

    def held(self,phase):
        k=self.kin
        if phase=='spread':k.schedule=Schedule.cover(self.last)
        if phase in ('to_knee','spread'):self.index=0
        plan=k.schedule
        for cursor in range(LENGTHS[STAGES.index(phase)]):
            idx=self.index
            f=plan.frames[idx]
            tick=self.env.tick
            assert f.phase==phase and f.cursor==cursor and len(self.grip.ids)>0 and k.at is self.last
            self.context=phase
            q=self.q
            start=self.sensed_at
            t=now_ms()
            x=observe(q,self.last.tip,self.last.gap,phase,cursor,plan.anchor)
            u=self.policy(x)
            t1=now_ms()
            timing=dict(tick=tick,phase=phase,cursor=cursor,network_ms=t1-t,ik_ms=None,
                        mppi_ms=None,wall_to_action_ms=None,cycle_ms=None)
            rec=dict(tick=tick,frame=idx,cursor=cursor,phase=phase,obs=x,anchor=plan.anchor,action=u,
                     issued=np.full(3,np.nan),joint=self.last.j,rotation=f.rotation,posture=f.support,
                     observation=digest(q))
            self.actions.append(rec)
            self.timing.append(timing)
            try:
                delta=u
                if self.refine:
                    if not self.opened_planner:
                        self.port.request('setup',tick,self.initial,self.policy,self.seed,self.audit)
                        self.opened_planner=True
                    obs=Snapshot(q.copy(),self.grip.clone(),self.last.j.copy(),tick,phase)
                    r0=now_ms()
                    delta,stats,why=self.port.request('plan',tick,obs,plan,idx,x,u)
                    timing.update(stats,mppi_rpc_ms=now_ms()-r0)
                    if why:raise ValueError(why)
                t2=now_ms()
                try:
                    cmd=command(k,self.last,f,delta)
                    k.step(cmd)
                    rec['issued']=delta
                finally:timing['ik_ms']=now_ms()-t2
            except ValueError as err:
                timing['error']=str(err)
                timing['until_reject_ms']=now_ms()-start
                raise
            timing['wall_to_action_ms']=now_ms()-start
            self.index+=1
            yield cmd

    def send(self,phase,cmd,close,release):
        tick=self.env.tick
        t=now_ms()
        j,gap=self.port.request('do',tick,phase,cmd,bool(close),bool(release))
        done=now_ms()
        np.testing.assert_array_equal(j,cmd.j)
        assert gap==cmd.gap
        self.last=cmd
        self.env.tick+=STRIDE
        self.controls.append(dict(tick=tick,phase=phase,gap=gap,j=j,tip=cmd.tip,
                                  close=bool(close),release=bool(release),step_ms=done-t))
        if phase in STAGES:
            self.timing[-1].update(cycle_ms=done-self.sensed_at,physics_rpc_ms=done-t)
        self.grip.T,self.grip.width=cmd.tip,cmd.gap
        if close:
            self.context=phase+'_measurement'
            # Both modes independently test the exact M5 closed geometry on
            # their own freshly acquired surface. No execution grip message.
            grasp=capture(self.grip,self.q,self.env.mesh)
            self.note('estimated_close',**self.grip.state(),**grasp)
            print('ESTIMATE',self.env.tick,self.grip.ids,grasp['method'],flush=True)

    def play(self,phase,commands,close=False,release=False,until=None):
        start=self.env.tick
        self.context=phase
        if phase in STAGES:
            assert not close and not release
            commands=self.held(phase)
        elif phase=='let_go':commands=release_stream(self.kin,self.last,True)
        if release:
            self.note('estimated_release',**self.grip.state())
            self.grip=Grip.empty(self.last.tip,self.last.gap)
        it=iter(commands)
        while True:
            begin=now_ms()
            try:cmd=next(it)
            except StopIteration:break
            elapsed=now_ms()-begin
            at_close=close and abs(cmd.gap-CLOSED)<1.e-10
            self.send(phase,cmd,at_close,release)
            self.controls[-1]['generate_ms']=elapsed
            release=False
            if at_close:close=False
            if until is not None:
                self.context='spread_check'
                if until(self):break
        assert not close and not release
        self.note('stage',phase=phase,first=start+1)

    def settle(self,name):
        n=self.cfg['settling']['timeout']
        assert n==1440 and n%STRIDE==0
        self.port.request('wait',self.env.tick,name,n)
        self.env.tick+=n
        self.context=name
        self.note('wait',name=name,ticks=n)

    def save(self,out):
        self.guard.close()
        dump(out/'observer.json',self.events)
        dump(out/'timing.json',self.timing)
        stack(out/'commands.npz',self.controls)
        stack(out/'network.npz',self.actions)
        stack(out/'estimate.npz',self.measurements)

def drive(pipe,visual,refine,noise_seed,output,audit):
    s=Control(Channel(pipe),visual,refine,noise_seed,audit)
    stopped=None
    try:policy.full(s)
    except ValueError as err:
        stopped=str(err)
        s.note('stopped',reason=stopped)
        print('CONTROL STOP',stopped,flush=True)
    s.save(Path(output))
    pipe.send(('end',s.env.tick,stopped))
    pipe.close()
