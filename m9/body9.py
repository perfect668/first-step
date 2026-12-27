"""Continuous execution and scoring side. No policy or planner objects here."""
from time import perf_counter as clock
import multiprocessing as mp
import numpy as np
from common9 import N,read,dump,digest,TOP
from scene7 import Initial
from motion import STRIDE,CLOSED
from simulation import stability,stable

class Push:
    def __init__(self,body,enabled):
        self.spec=read(N/'protocol9.json')['perturb']
        self.count=0
        self.live=False
        self.seen=False
        self.enabled=enabled
        self.trace=[]
        self.s=body

    def prepare(self,phase):
        if not self.enabled or phase!=self.spec['phase']:return
        s=self.s
        if self.count==self.spec['after_controls']:
            self.seen=True
            if len(s.grip.ids):
                self.live=True
                self.ids=np.array(self.spec['ids'])
                assert not np.intersect1d(self.ids,s.grip.ids).size
                self.start=s.env.tick
                self.origin=s.q[self.ids].copy()
                self.axis=np.array(self.spec['axis'],'d')
                self.f0=s.w.force.numpy().copy()
                self.force=self.f0.copy()
                s.note('push_start',ids=self.ids,origin=self.origin)
        self.count+=1

    def apply(self):
        s=self.s
        u=self.spec
        n=s.env.tick-self.start+1
        assert 1<=n<=u['duration_ticks']
        h=.5*(1.-np.cos(np.pi*n/u['duration_ticks']))*u['travel_m']
        z=(s.q[self.ids]-self.origin)@self.axis
        load=np.clip(h-z,0.,u['travel_m'])*u['stiffness_N_per_m']
        self.force[self.ids]=self.f0[self.ids]+load[:,None]*self.axis
        s.w.set_forces(self.force)
        self.trace.append(dict(tick=s.env.tick+1,stroke=h,before=z,load_N=load))

    def after(self):
        s=self.s
        if s.env.tick-self.start>=self.spec['duration_ticks']:
            s.w.set_forces(self.f0)
            self.live=False
            s.note('push_end',positions=s.q[self.ids])

    def save(self,out):
        dump(out/'push.json',dict(enabled=self.enabled,at_progress=self.seen,
             initiated=bool(self.trace),complete=len(self.trace)==self.spec['duration_ticks'],
             trace=self.trace,spec=self.spec))

class Body(Initial):
    def __init__(self,out,record,visual,disturb):
        super().__init__(out,record)
        self.push=Push(self,disturb)
        self.visual=visual
        self.cam=None
        self.observed=[]
        self.spans=[]
        self.start=None

    def tick_step(self,phase,cmd,close,release):
        prev=self.last
        if release:self.release()
        self.push.prepare(phase)
        self.kin.step(cmd)
        for sub in self.kin.ticks(prev,cmd):
            g=self.grip
            g.T,g.width=sub.tip,sub.gap
            if len(g.ids):
                assert abs(g.width-CLOSED)<1.e-9
                g.drive(self.w)
            if self.push.live:self.push.apply()
            self.env.advance()
            self.q,self.v=self.env.observe()
            if self.push.live:self.push.after()
            if close and abs(g.width-CLOSED)<1.e-10:
                self.close()
                close=False
            self.sample(phase,sub)
        assert not close
        self.last=cmd

    def wait_fixed(self,name,n):
        assert n==self.cfg['settling']['timeout']==1440 and name in ('S1','S2')
        for _ in range(n):
            self.env.advance()
            self.q,self.v=self.env.observe()
            self.sample('settle_'+name,self.last)
        tail=self.rows[-self.cfg['settling']['window']-1:]
        check=stability(np.stack([r[-2] for r in tail]),np.stack([r[-1] for r in tail]))
        self.note('stage',phase='settle_'+name,first=self.env.tick-n+1)
        # Never send the stability test, q/v, events, masks or scores back.
        self.score(name,check,stable(check,self.cfg),n)

    def observe(self):
        tick=self.env.tick
        assert not self.observed or tick>self.observed[-1]
        self.observed.append(tick)
        if self.visual:
            if self.cam is None:
                from camera9 import Live
                self.cam=Live(self.out,self.last.j,self.last.gap)
            return self.cam.expose(tick,self.q,self.last.j,self.last.gap)
        return self.q.copy()

    def close_stage(self):
        if self.start is not None:
            self.note('stage',phase=self.phase,first=self.start+1)
            self.start=None

    def serve(self,port):
        from accelerator9 import PlanningService
        planner=PlanningService()
        while True:
            kind,tick,*args=port.recv()
            assert tick==self.env.tick
            if kind in ('setup','plan'):
                port.send(planner.request(kind,tick,*args))
            elif kind=='observe':
                port.send(self.observe())
            elif kind=='do':
                phase,cmd,close,release=args
                if self.start is None or self.phase!=phase:
                    self.close_stage()
                    self.start=tick
                    self.phase=phase
                t=clock()
                self.tick_step(phase,cmd,close,release)
                self.spans.append((tick,phase,1000*(clock()-t)))
                # Only proprioception, even if the robot missed the hem.
                port.send((self.last.j,self.last.gap))
            elif kind=='wait':
                self.close_stage()
                self.wait_fixed(*args)
                port.send(None)
            elif kind=='end':
                planner.save(self.out)
                self.close_stage()
                if args[0] is not None:self.note('stopped',reason=args[0])
                break
            else:raise RuntimeError(kind)

    def save(self):
        self.push.save(self.out)
        dump(self.out/'acquire.json',dict(observed=self.observed,
             render=self.cam.samples if self.cam else [],steps=self.spans))
        self.dump()

def execution(out,record,group,disturb=False,audit=False):
    from control9 import drive
    np.random.seed(record['seed'])
    ctx=mp.get_context('spawn')
    start=clock()
    body=Body(out,record,group in 'CD',disturb)
    setup=clock()-start
    parent,child=ctx.Pipe(duplex=True)
    # No execution object, true rest pose, initial offset, actual binding,
    # disturbance flag, score, or scenario record crosses this spawn boundary.
    proc=ctx.Process(target=drive,args=(child,group in 'CD',group in 'BD',record['seed'],out,audit))
    proc.start()
    child.close()
    try:body.serve(parent)
    finally:
        parent.close()
        proc.join(25)
        if proc.is_alive():
            proc.terminate()
            proc.join()
    if proc.exitcode!=0:raise RuntimeError(('Control process',proc.exitcode))
    wall=clock()-start
    body.save()
    dump(out/'condition.json',dict(scene=record,group=group,disturb=disturb,
        started_empty=True,reset_s=setup,execution_s=wall-setup,total_unscored_s=wall,
        physical_tick=body.env.tick,initial_stable=body.env.passed))
    print('EXECUTED',record['id'],group,body.env.tick,round(wall,2),flush=True)
