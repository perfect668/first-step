"""Independent forward replay of recorded FK commands, then two more passive seconds."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from cloth import Grip, build, flags, actual_ids
from score import measure, pairs
from h1 import H1, tf
from fold import table, save
from rule import State, Observation, propose


def check_case(root, name, cfg, scene, robot, faces, pair):
    out = root/name
    with np.load(out/"trajectory.npz") as raw:
        z=dict(raw)
    with (out/"actions.csv").open() as f:
        cmds=list(csv.DictReader(f))
    result=json.loads((out/"result.json").read_text())
    if "settled" not in result["events"]:
        return dict(case=name, skipped="no settled endpoint")
    # Only the initial flat geometry is supplied. No recorded lifted positions or
    # velocities are written. Rebuild each world with its own independent clock.
    sim, run = build(z["q"][0],faces,scene,1)
    world=sim.world
    free=flags(world).numpy()
    g=Grip.empty(z["T"][0], z["gap_m"][0])
    n=len(z["q"])
    tick_hz=scene["physics_hz"]
    sub=scene["substeps"]
    max_dx=max_dv=0.
    extra=[]
    state=State()
    for t in range(n+tick_hz*2):
        i=min(t,n-1)
        if t:
            if t<n:
                pose=robot.poses(z["joint"][t],z["gap_m"][t])[robot.flange]@robot.tool
                pose[2,3]-=scene["table_z_m"]
                np.testing.assert_allclose(pose,z["T"][t],rtol=0,atol=1.e-10)
                g.T,g.width=pose,z["gap_m"][t]
                if (t-1)%sub==0 and cmds[(t-1)//sub]["event"]=="release":
                    g.release(world,free,z["q"][0],g.width)
                if len(g.ids):
                    g.drive(world)
            status=run.launch(1).result()
            assert not status["error"] and status["completed"]==t
            if t<n and t%sub==0 and cmds[t//sub-1]["event"]=="bind":
                g.close(world.positions(),scene)
                g.bind(world,free)
        q,v=world.positions(),world.velocities()
        if t<n:
            max_dx=max(max_dx,float(np.abs(q-z["q"][i]).max()))
            max_dv=max(max_dv,float(np.abs(v-z["v"][i]).max()))
            np.testing.assert_array_equal(actual_ids(world),np.flatnonzero(z["bound"][t]))
            if t%sub==0 and t<n-1:
                obs=Observation(z["q"][t],z["T"][t],z["gap_m"][t],z["joint"][t],g.ids,g.local)
                decision=propose(obs,state,cfg,scene)
                r=cmds[t//sub]
                assert (decision.phase,decision.event,decision.next_state.stage)==(
                    r["phase"],r["event"],r["next_stage"])
                np.testing.assert_allclose([*decision.delta,decision.dyaw,decision.gap],
                    [float(r[k]) for k in ("dx","dy","dz","dyaw","gap_m")], rtol=0,atol=1.e-11)
                state=decision.next_state
        if t>=n-1:
            assert len(actual_ids(world))==0 and np.isfinite(q).all()
            dist,mse=measure(q,pair)
            extra.append(dict(tick=t,extra_s=(t-n+1)/tick_hz,corner_cm=dist,cloth_cm2=mse,
                A_z_mm=float(q[0,2])*1000,B_z_mm=float(q[-1,2])*1000))
    table(out/"passive.csv",extra)
    res=dict(case=name, compared_frames=n, max_abs_q_m=max_dx, max_abs_v_m_s=max_dv,
             exact=max_dx==0. and max_dv==0., max_corner_cm=max(r["corner_cm"] for r in extra),
             end_cm=extra[-1]["corner_cm"], end_cloth_cm2=extra[-1]["cloth_cm2"])
    print(res,flush=True)
    return res


def main(root):
    cfg=json.loads((root/"config.json").read_text())
    scene=json.loads((root/"scene.json").read_text())
    robot=H1(scene["h1_assets"],scene["base_z_m"],scene["tip_extension_m"])
    z=np.load(root/"mesh.npz")
    results=[check_case(root,name,cfg,scene,robot,z["faces"],pairs(z["mirror"]))
             for name,_,_ in cfg["cases"]]
    save(root/"recheck.json",results)


if __name__=="__main__":
    main(Path(sys.argv[1]))
