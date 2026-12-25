"""Execution-only disturbance, H1 feasibility checks and diagnostic decisions."""
from pathlib import Path
from dataclasses import replace
import numpy as np
from cloth import flags, actual_ids, check, state_hash
from fold import solve, save, table
from rule import propose, heading
from planner import Planner, barrier
from maths import score


class Push:
    """External temporary motion constraint on the ungrasped B patch, execution only."""
    def __init__(self,config,initial,enabled):
        c=config["push"]
        self.enabled=enabled
        self.start,self.duration=c["tick"],c["ticks"]
        self.ids=np.array(c["ids"])
        v=initial[483,:2].astype(float)-initial[0,:2]
        self.shift=c["meters"]*np.r_[-v[1],v[0],0.]/np.linalg.norm(v)
        self.base=None
        self.active=False
        self.completed=False
        self.maximum=0.

    def begin(self,stage,frame):
        if self.enabled and frame["tick"]==self.start:
            check(stage.stage=="arc" and stage.elapsed==8 and 0 in np.flatnonzero(
                  frame["bound"]) and not frame["bound"][self.ids].any(),"push trigger")
            self.base=frame["q"][self.ids].astype(float).copy()
            self.before=frame["corner_cm"]

    def drive(self,world,tick):
        j=tick-self.start
        if not self.enabled or not 1<=j<=self.duration:
            return
        if j==1:
            self.previous=flags(world).numpy()
            self.targets=world.target.numpy()[self.ids].copy()
            mask=self.previous.copy()
            mask[self.ids]&=~1
            flags(world).copy_(mask)
            self.active=True
        t=j/self.duration
        self.goal=self.base+self.shift*(t*t*t*(10-15*t+6*t*t))
        for i,p in zip(self.ids,self.goal):
            world.target[int(i)].copy_(p.astype(np.float32))

    def after(self,world,tick):
        if not self.active:
            return
        actual=world.positions()[self.ids]
        self.maximum=max(self.maximum,float(np.max(np.linalg.norm(actual-self.goal,axis=1))))
        if tick==self.start+self.duration:
            self.last=actual.astype(float)
            flags(world).copy_(self.previous)
            for i,p in zip(self.ids,self.targets):
                world.target[int(i)].copy_(p)
            self.active=False
            self.completed=True

    def report(self,frames):
        if not self.enabled:
            return dict(recovery="not_applied",steps=None)
        i=self.start+self.duration
        if not self.completed or len(frames)<=i:
            return dict(recovery="early_failure",steps=None)
        end=frames[i]["corner_cm"]
        t=next((j for j in range(i+5,len(frames),5) if frames[j]["corner_cm"]<self.before),None)
        status="no_increase" if end<=self.before else ("unrecovered" if t is None else "recovered")
        return dict(recovery=status,steps=(t-i)//5 if status=="recovered" else None,
            start=self.start,end=i,pre_cm=self.before,end_cm=end,ids=self.ids,
            direction_m=self.shift,initial_patch=self.base,actual_m=self.last-self.base,
            B_mm=float(np.linalg.norm(self.last[-1]-self.base[-1])*1000),target_error_m=self.maximum)


def preflight(robot,obs,cmd,scene):
    q=obs.joints
    previous=obs.gap
    path=[]
    for j in range(1,scene["substeps"]+1):
        u=j/scene["substeps"]
        p=obs.tip[:3,3]+cmd.delta*u
        yaw=heading(obs.tip[:3,0])+cmd.dyaw*u
        gap=obs.gap+(cmd.gap-obs.gap)*u
        q,tip,error=solve(robot,p,yaw,gap,scene,q,previous)
        path.append((q,tip,gap,error))
        previous=gap
    return path


def decide(obs,grip,stage,robot,scene,rule,planner,rng,k):
    # Inclusive wall time. No rendering or audit I/O within the interval.
    start=barrier()
    raw=propose(obs,stage,rule,scene)
    cmd=raw
    stats=dict(nominal_ms=0.,sample_ms=0.,sync_ms=0.,roll_ms=0.,score_mix_ms=0.)
    bundle=cmds=None
    if planner is not None:
        cmds,bundle,stats=planner.decide(obs,grip,stage,rng,k)
        check(np.array_equal(raw.delta,cmds[0].delta),"prior changed")
        cmd=replace(raw,delta=bundle["mixed"][0].copy())
    t=barrier()
    fallback=failed=""
    try:
        path=preflight(robot,obs,cmd,scene)
    except ValueError as exc:
        path=None
        if planner is not None:
            fallback=" ".join(str(exc).split())
            cmd=raw
            try:
                path=preflight(robot,obs,raw,scene)
            except ValueError as again:
                failed=" ".join(str(again).split())
        else:
            failed=" ".join(str(exc).split())
    end=barrier()
    stats.update(feasibility_ms=(end-t)*1000,total_ms=(end-start)*1000,
                 fallback=fallback,failed=failed)
    return cmd,path,stats,cmds,bundle,raw


def metrics(b,raw,cmd):
    w,c=b["weight"],b["cost"]
    best=int(c.argmin())
    return dict(ess=1/float(w@w),max_weight=float(w.max()),best_id=best,
        better_count=int(np.sum(c<b["plain"].sum())),nominal_cost=float(b["plain"].sum()),
        best_cost=float(c.min()),weighted_cost=float(w[np.isfinite(c)]@c[np.isfinite(c)]),
        larger=int(np.count_nonzero(b["doubled"])),retry=int(np.count_nonzero(b["retried"])),invalid=int(np.count_nonzero(b["errors"])),
        nominal_end_mm=b["plain"][-1,0]*1000,best_end_mm=b["terms"][best,-1,0]*1000,
        nominal_mse=b["nommse"][-1],best_mse=b["mse"][best,-1],
        open_steps=int(b["release"].any()*(~b["mask"]).sum()),
        mixed_change_mm=float(np.linalg.norm(raw.delta-b["mixed"][0])*1000),
        sent_change_mm=float(np.linalg.norm(raw.delta-cmd.delta)*1000),
        below_table=int(np.sum((b["tip"][:,:,2]<0).any(1))))


def validate(out,sim,run,obs,grip,stage,robot,scene,rule,cfg,initial,faces,pair):
    original=state_hash(sim.world,grip,run)
    big=Planner(initial,faces,pair,scene,rule,cfg,32)
    small=Planner(initial,faces,pair,scene,rule,cfg,8)
    rng=np.random.default_rng(cfg["seed"])
    z=np.zeros((32,5,3))
    _,zero,_=big.decide(obs,grip,stage,rng,32,noise=z,audit=True)
    err=float(np.max(abs(zero["mixed"]-zero["nominal"])))
    nom_path=float(np.max(abs(zero["ab"]-zero["nomab"])))
    cmd,path,stats,cmds,b,raw=decide(obs,grip,stage,robot,scene,rule,big,rng,32)
    other=rng.permutation(32)
    _,alt,_=small.decide(obs,grip,stage,rng,32,noise=b["noise"],order=other,audit=True)
    err_cost=float(np.max(abs(b["cost"]-alt["cost"])))
    err_act=float(np.max(abs(b["mixed"]-alt["mixed"])))
    after=state_hash(sim.world,grip,run)
    report=dict(tick=run.result()["completed"],check32_vs_8=True,zero_delta_m=err,
             zero_path_m=nom_path,permutation=other,cost_max=err_cost,mixed_max_m=err_act,
             original_before=original,original_after=after,original_unchanged=original==after,
             clocks=big.run.result(),nominal_clock=big.solo.result(),times=stats,
             actual_delta=cmd.delta,actual_target=path[-1][1],**metrics(b,raw,cmd))
    save(out/"checks.json",report)
    np.savez_compressed(out/"sample.npz",**b,alt_cost=alt["cost"],alt_mixed=alt["mixed"],
              zero_mixed=zero["mixed"],sent=cmd.delta,pose=obs.tip,ids=obs.ids,local=obs.local,
              q=obs.points,source_velocity=sim.world.velocities(),joints=obs.joints)
    check(err<1.e-12 and nom_path<1.e-6 and err_cost<1.e-6 and err_act<1.e-8 and
          original==after and report["sent_change_mm"]>1.e-6 and not stats["fallback"],report)
    print("self checks passed",err,nom_path,err_cost,err_act,report["sent_change_mm"],flush=True)


def benchmark(out,sim,run,obs,grip,stage,robot,scene,rule,cfg,initial,faces,pair,k):
    before=state_hash(sim.world,grip,run)
    engine=Planner(initial,faces,pair,scene,rule,cfg,cfg["batch"])
    rng=np.random.default_rng(cfg["seed"])
    rows=[]
    for i in range(cfg["bench_repeats"]+1):
        cmd,path,stats,_,b,raw=decide(obs,grip,stage,robot,scene,rule,engine,rng,k)
        check(path is not None,"infeasible")
        rows.append(dict(K=k,batch=engine.B,chunks=k//engine.B,trial=i,measured=i>0,
                         **stats,**metrics(b,raw,cmd)))
    check(before==state_hash(sim.world,grip,run),"source changed in benchmark")
    table(out/"benchmark.csv",rows)
    print("K",k,"wall_ms",[round(x["total_ms"],2) for x in rows],flush=True)
