"""Receding-horizon, prior-guided MPPI with resident EnJade worlds."""
from dataclasses import replace
import time
import numpy as np
from enjade.common import runtime as gpu
from enjade import Simulation, SimulationCfg, SolverSettings, ContactSettings, ShellMaterial
from cloth import build, flags, sync, check_sync, check
from rule import propose, heading, rotation, Observation
from maths import score, bounded, mix
from score import measure


def barrier():
    gpu.synchronize()
    return time.perf_counter()


def move(g,w,run,cmd,delta,initial,free,sub):
    if cmd.event=="release":
        g.release(w,free,initial,cmd.gap)
    p=g.T[:3,3].copy()
    yaw=heading(g.T[:3,0])
    for j in range(1,sub+1):
        g.T[:3,3]=p+delta*(j/sub)
        g.T[:3,:3]=rotation(yaw+cmd.dyaw*(j/sub))
        if len(g.ids):
            g.drive(w)
        run.launch(1)
    g.width=cmd.gap
    s=run.result()
    check(not s["error"],s)


class Planner:
    def __init__(self,initial,faces,pair,scene,rule,cfg,batch):
        self.initial,self.pair,self.scene,self.rule,self.cfg=initial,pair,scene,rule,cfg
        self.H,self.sub,self.B=cfg["horizon"],scene["substeps"],batch
        self.one,self.solo=build(initial,faces,scene,1)
        self.group,self.run=build(initial,faces,scene,batch)
        self.buffers={}
        self.faces=faces
        self.free=flags(self.one.world).numpy()
        check(self.free.all() and np.all(self.free & 1), "initial flags")
        check(self.run.independent and self.group.batch_execution=="concurrent","concurrency")
        for w in self.group.worlds:
            check(np.array_equal(flags(w).numpy(),self.free),"batch flags")

    def nominal(self,obs,grip,stage,audit=False):
        g=sync(self.one,self.solo,obs.points,grip,self.free)[0]
        if audit:
            check_sync(self.one,self.solo,[g],obs.points,grip)
        q=obs.points
        # Frozen dataclass. Only this private state advances during nominal rollout.
        st=replace(stage)
        commands,allowed,tip,ab,mse=[],[],[],[],[]
        world=self.one.world
        for t in range(self.H):
            o=Observation(q,g.T.copy(),g.width,obs.joints.copy(),g.ids.copy(),g.local.copy())
            cmd=propose(o,st,self.rule,self.scene)
            allowed.append(st.stage in ("arc","align"))
            commands.append(cmd)
            move(g,world,self.solo,cmd,cmd.delta,self.initial,self.free,self.sub)
            st=cmd.next_state
            q=world.positions()
            ab.append(q[[0,483]].astype(float))
            mse.append(float(measure(q,self.pair)[1]))
            tip.append(g.T[:3,3].copy())
        check(self.solo.result()["completed"]==self.sub*self.H,"nominal clock")
        return commands,np.array(allowed),np.array(tip),np.array(ab),np.array(mse)

    def retry_candidate(self,q,grip,commands,moves,factor=1):
        # Retry the identical five controls, with more contact storage. No new noise.
        if factor not in self.buffers:
            contact=dict(self.scene["contact"],capacity=self.cfg["retry_capacity"]*factor)
            model=ShellMaterial(**self.scene["material"]).create_model(self.initial,self.faces,
                   contact=ContactSettings(**contact),planes=[(0,0,1,0)])
            cfg=SimulationCfg(dt=1/self.scene["physics_hz"],sweeps=5,
                         solver=SolverSettings(inner=10,hybrid_dat_coordinates="auto"))
            rescue=Simulation(model,cfg=cfg,num_envs=1,batch_execution="concurrent",
                                   cache_capacity=self.cfg["retry_cache"]*factor)
            self.buffers[factor]=(rescue,rescue.capture_run())
        self.rescue,self.replay=self.buffers[factor]
        g=sync(self.rescue,self.replay,q,grip,self.free)[0]
        ab,mse=[],[]
        for cmd,delta in zip(commands,moves):
            try:
                move(g,self.rescue.world,self.replay,cmd,delta,self.initial,self.free,self.sub)
            except RuntimeError:
                result=self.replay.result()
                if not result["error"]:
                    raise
                return result["error"],None,None
            pts=self.rescue.world.positions()
            ab.append(pts[[0,483]].astype(float))
            mse.append(measure(pts,self.pair)[1])
        check(self.replay.result()["completed"]==self.H*self.sub,"retry clock")
        return 0,ab,mse

    def candidates(self,q,grip,commands,moves,order=None,audit=False):
        k=len(moves)
        if order is None:
            order=np.arange(k)
        check(k%self.B==0 and len(order)==k,"batch count")
        tip=np.empty_like(moves)
        ab=np.empty((k,self.H,2,3))
        mse=np.empty((k,self.H))
        sync_ms=0.
        errors=np.zeros(k,dtype=int)
        retried=np.zeros(k,dtype=int)
        failed_at=np.zeros(k,dtype=int)
        doubled=np.zeros(k,dtype=int)
        for start in range(0,k,self.B):
            idx=order[start:start+self.B]
            t=time.perf_counter()
            hands=sync(self.group,self.run,q,grip,self.free)
            sync_ms+=(time.perf_counter()-t)*1000
            if audit:
                check_sync(self.group,self.run,hands,q,grip)
            p=np.repeat(grip.T[None,:3,3],self.B,axis=0)
            yaw=heading(grip.T[:3,0])
            for h,cmd in enumerate(commands):
                if cmd.event=="release":
                    for w,g in zip(self.group.worlds,hands):
                        g.release(w,self.free,self.initial,cmd.gap)
                delta=moves[idx,h]
                for j in range(1,self.sub+1):
                    if len(hands[0].ids):
                        rot=rotation(yaw+cmd.dyaw*(j/self.sub))
                        target=p+delta*(j/self.sub)
                        for w,g,x in zip(self.group.worlds,hands,target):
                            g.T[:3,3]=x
                            g.T[:3,:3]=rot
                            g.drive(w)
                    self.run.launch(1)
                p=p+delta
                yaw+=cmd.dyaw
                for g in hands:
                    g.width=cmd.gap
                status=self.run.result()
                for i,clock in zip(idx,status["worlds"]):
                    if clock["error"]:
                        errors[i]=clock["error"]
                        failed_at[i]=clock["failed_frame"]
                    else:
                        check(clock["completed"]==(h+1)*self.sub,clock)
                pts=self.group.positions()
                tip[idx,h]=p
                ab[idx,h]=pts[:,[0,483],:]
                mse[idx,h]=measure(pts,self.pair)[1]
            for i in idx[errors[idx]!=0]:
                retried[i]=errors[i]
                err,x,mis=self.retry_candidate(q,grip,commands,moves[i])
                if err:
                    doubled[i]=err
                    err,x,mis=self.retry_candidate(q,grip,commands,moves[i],factor=2)
                check(not err,("retry exhausted",int(i),err))
                errors[i]=err
                ab[i],mse[i]=x,mis
        return ab,tip,mse,sync_ms,errors,retried,failed_at,doubled

    def decide(self,obs,grip,stage,rng,k,noise=None,order=None,audit=False):
        cfg=self.cfg
        start=barrier()
        cmds,mask,nomtip,nomab,nommse=self.nominal(obs,grip,stage,audit)
        t1=barrier()
        nominal=np.stack([cmd.delta for cmd in cmds])
        if noise is None:
            noise=rng.normal(0,cfg["sigma_m"],(k,self.H,3))
        noise=noise*mask[None,:,None]
        moves=bounded(nominal[None]+noise,self.rule["max_step_m"])
        t2=barrier()
        ab,tip,mse,sync_ms,errors,retried,failed_at,doubled=self.candidates(obs.points,grip,cmds,moves,order,audit)
        t3=barrier()
        zref=nomtip[:,2]
        terms=score(ab,tip,moves,zref,cfg)
        costs,w,mixed=mix(terms,moves,cfg["temperature"],errors!=0)
        plain=score(nomab[None],nomtip[None],nominal[None],zref,cfg)[0]
        t4=barrier()
        bundle=dict(doubled=doubled,errors=errors,retried=retried,failed_at=failed_at,nominal=nominal,nomtip=nomtip,nomab=nomab,nommse=nommse,
            mask=mask,noise=noise,delta=moves,tip=tip,ab=ab,mse=mse,terms=terms,plain=plain,
            cost=costs,weight=w,mixed=mixed,dyaw=np.array([c.dyaw for c in cmds]),
            gap=np.array([c.gap for c in cmds]),release=np.array([c.event=="release" for c in cmds]))
        times=dict(nominal_ms=(t1-start)*1000,sample_ms=(t2-t1)*1000,sync_ms=sync_ms,
            roll_ms=(t3-t2)*1000-sync_ms,score_mix_ms=(t4-t3)*1000)
        return cmds,bundle,times

    def diagnostic(self,obs,grip,cmds,seq):
        # Separate post-decision diagnostic. Never fed into the control loop.
        g=sync(self.one,self.solo,obs.points,grip,self.free)[0]
        ab,tip,mse=[],[],[]
        for cmd,delta in zip(cmds,seq):
            move(g,self.one.world,self.solo,cmd,delta,self.initial,self.free,self.sub)
            q=self.one.world.positions()
            ab.append(q[[0,483]].astype(float))
            tip.append(g.T[:3,3].copy())
            mse.append(measure(q,self.pair)[1])
        return np.array(ab),np.array(tip),np.array(mse)
