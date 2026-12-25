"""Adaptation of the M2 execution loop with preflight, an external push and a planner hook."""
from pathlib import Path
from dataclasses import asdict
import argparse
import hashlib
import json
import time
import traceback
import numpy as np
from fold import M1, H1, Grip, mesh, pairs, build, flags, actual_ids, snapshot, flatten, save, table
from fold import solve, placement, heading, grasp_pose, motion_window, settled, measure, State, Observation
from cloth import state_hash, check
from execution import Push, Planner, validate, benchmark, decide, metrics, score


def run_one(out,case,cfg,scene,robot,topo,plan,mode,disturb,seed,k):
    name, dx, angle = case
    out.mkdir(exist_ok=True, parents=True)
    rest, faces, mirror = topo
    pair = pairs(mirror)
    initial = placement(rest, dx, angle)
    push=Push(plan,initial,disturb)
    engine=None
    decisions,rollouts,late=[],[],[]
    rng=np.random.default_rng(seed)
    start = time.perf_counter()
    hz, sub = scene["physics_hz"], scene["substeps"]
    settle = cfg["settle"]
    frames, actions = [], []
    events = {}
    phase, reason, failure_phase = "start", None, None
    kept, success = False, False
    windows = []
    captured = []
    stage = State()
    max_error = 0.
    status = None

    def record(phase, residual):
        nonlocal max_error
        tick = len(frames)
        q, v = world.positions(), world.velocities()
        if not (np.isfinite(q).all() and np.isfinite(v).all()):
            raise ValueError("nonfinite cloth")
        ids = actual_ids(world)
        if push.active:
            check(np.isin(push.ids,ids).all(),"push mask")
            ids=np.setdiff1d(ids,push.ids)
        if not np.array_equal(ids, grip.ids):
            raise ValueError("binding changed unexpectedly")
        err = float(np.max(np.linalg.norm(q[ids]-grip.target(),axis=1),initial=0.)*1000)
        if err > .01:
            raise ValueError(f"slipped {err} mm")
        max_error = max(max_error, err)
        mask = np.zeros(len(q),bool)
        mask[ids] = True
        corner, cloth = measure(q, pair)
        speeds = np.linalg.norm(v.astype(float), axis=1)
        speed = np.max(abs(joints-frames[-1]["joint"])*hz/robot.speed) if frames else 0.
        rec = dict(external=int(push.active),tick=tick, time_s=tick/hz, phase=phase, gap_m=grip.width,
                   count=len(ids), bound=mask, pin_error_mm=err, corner_cm=float(corner),
                   cloth_cm2=float(cloth), rms_m_s=float(np.sqrt(np.mean(speeds**2))),
                   peak_m_s=float(speeds.max()), q=q, v=v, T=grip.T.copy(), joint=joints.copy(),
                   fk_error=residual, yaw_rad=heading(grip.T[:3,0]), speed_ratio=float(speed),
                   joint_margin_rad=float(np.min(np.minimum(joints-robot.lo, robot.hi-joints))))
        frames.append(rec)
        return rec

    try:
        sim, run = build(initial, faces, scene, 1)
        world = sim.world
        free = flags(world).numpy()
        if not np.all(free & 1):
            raise ValueError("pre-attached vertices")
        gap = scene["jaw_open_m"]
        p, yaw = grasp_pose(world.positions())
        p[2] = cfg["hover_m"]
        joints, tip, res = solve(robot, p, yaw, gap, scene, np.array(cfg["seed_rad"]))
        grip = Grip.empty(tip, gap)
        record(phase, res)
        if mode=="mppi":
            engine=Planner(initial,faces,pair,scene,cfg,plan,plan["batch"])
        for step in range(1, cfg["episode_cap_controls"]+1):
            obs = Observation(frames[-1]["q"], grip.T.copy(), grip.width, joints.copy(),
                              grip.ids.copy(), grip.local.copy())
            phase = stage.stage
            if mode in ("check","bench") and step==plan["diagnostic_step"]+1:
                args=(out,sim,run,obs,grip,stage,robot,scene,cfg,plan,initial,faces,pair)
                if mode=="check":
                    validate(*args)
                else:
                    benchmark(*args,k)
                return
            eligible=stage.stage in ("arc","align")
            planner=engine if eligible else None
            before=state_hash(world,grip,run) if planner else None
            cmd,path,timing,cmds,bundle,raw=decide(obs,grip,stage,robot,scene,cfg,planner,rng,k)
            phase = cmd.phase
            if eligible:
                row=dict(step=step,from_tick=len(frames)-1,stage=stage.stage,
                         elapsed=stage.elapsed,**timing)
                if planner:
                    row.update(metrics(bundle,raw,cmd))
                    row["executed"]=bool(path is not None)
                    bundle.update(sent=cmd.delta if path is not None else np.full(3,np.nan),source_tip=obs.tip)
                    rollouts.append(bundle)
                    if stage.stage=="align":
                        ab,tip,mse=engine.diagnostic(obs,grip,cmds,bundle["mixed"])
                        s=score(ab[None],tip[None],bundle["mixed"][None],
                                bundle["nomtip"][:,2],plan)[0]
                        late.append(dict(step=step,open_steps=row["open_steps"],
                            nominal_cost=row["nominal_cost"],mixed_cost=float(s.sum()),
                            nominal_end_mm=row["nominal_end_mm"],mixed_end_mm=s[-1,0]*1000,
                            nominal_mse=row["nominal_mse"],mixed_mse=mse[-1],
                            best_end_mm=row["best_end_mm"],best_mse=row["best_mse"]))
                    after=state_hash(world,grip,run)
                    row.update(before=before,after=after)
                    check(before==after,"source modified during planning")
                decisions.append(row)
            if path is None:
                raise ValueError(timing["failed"])
            actions.append(dict(step=step, from_tick=len(frames)-1, phase=phase,
                **asdict(stage), dx=cmd.delta[0], dy=cmd.delta[1], dz=cmd.delta[2],
                dyaw=cmd.dyaw, gap_m=cmd.gap, event=cmd.event, next_stage=cmd.next_state.stage))
            if cmd.event == "release":
                events["pre_release"] = snapshot(frames[-1])
                kept = bool(0 in grip.ids and np.array_equal(grip.ids, captured))
                if not kept:
                    raise ValueError("lost A before planned release")
                grip.release(world, free, initial, obs.gap)
            for j in range(1, sub+1):
                joints,grip.T,gap,res=path[j-1]
                grip.width = gap
                if len(grip.ids):
                    grip.drive(world)
                push.drive(world,len(frames))
                status = run.launch(1).result()
                push.after(world,len(frames))
                if status["error"] or status["completed"] != len(frames):
                    raise ValueError(f"EnJade {status}")
                if cmd.event == "bind" and j == sub:
                    # Sample actual free positions once, with the jaws fully closed.
                    grip.close(world.positions(), scene)
                    captured = grip.ids.tolist()
                    grip.bind(world, free)
                    events["grasp"] = dict(tick=len(frames), **grip.state())
                rec = record(phase, res)
                if cmd.event == "release" and j == 1:
                    events["post_release"] = snapshot(rec)
            if cmd.event == "bind" and 0 not in captured:
                reason = "empty_grasp" if not captured else "missed_A"
                failure_phase = phase
                break
            if stage.stage == "open" and cmd.next_state.stage == "withdraw":
                events["fully_open"] = snapshot(rec)
            if stage.stage == "withdraw" and cmd.next_state.stage == "settle":
                events["withdrawn"] = snapshot(rec)
            stage = cmd.next_state
            push.begin(stage,rec)
            if phase == "settle":
                if stage.elapsed < settle["window_controls"]:
                    continue
                window = frames[-sub*settle["window_controls"]-1:]
                stats = motion_window(np.stack([x["q"] for x in window]),
                                      np.stack([x["v"] for x in window]))
                ok = stage.elapsed >= settle["min_wait_controls"] and settled(stats,settle["limits"])
                windows.append(dict(tick=rec["tick"], wait_controls=stage.elapsed, **stats, passed=ok))
                if ok:
                    events["settled"] = snapshot(rec)
                    success = bool(kept and not rec["count"] and
                                   rec["corner_cm"] <= cfg["corner_limit_cm"])
                    if not success:
                        reason, failure_phase = "corner_over_2cm", "settle"
                    break
                if stage.elapsed >= settle["max_wait_controls"]:
                    reason, failure_phase = "settle_timeout", "settle"
                    break
        else:
            reason, failure_phase = "episode_timeout", phase
    except Exception as exc:
        if mode in ("check","bench"):
            raise
        reason, failure_phase = str(exc), phase
        (out/"failure.log").write_text(traceback.format_exc())
    if frames:
        np.savez(out/"trajectory.npz", **{k:np.array([x[k] for x in frames])
                                          for k in ["q","v","T","bound","gap_m","phase","joint"]})
        table(out/"physics.csv", [flatten(r) for r in frames])
        table(out/"states.csv", [flatten(r) for r in frames[::sub]])
    table(out/"actions.csv", actions)
    table(out/"decisions.csv",decisions)
    table(out/"late.csv",late)
    if rollouts:
        np.savez(out/"candidates.npz",**{name:np.stack([a[name] for a in rollouts]) for name in rollouts[0]})
    table(out/"windows.csv", windows)
    final = events.get("settled", {})
    result = dict(case=name, shift_x_m=dx, angle_deg=angle, captured=captured, kept=kept,
              pre_cm=events.get("pre_release",{}).get("corner_cm"), final_cm=final.get("corner_cm"),
              cloth_cm2=final.get("cloth_cm2"), controls=max(0,len(frames)-1)//sub,
              ticks=max(0,len(frames)-1), success=success, failure=reason, failure_phase=failure_phase,
              last_window=windows[-1] if windows else None, events=events, max_pin_error_mm=max_error, status=status,
              max_speed_ratio=max((r["speed_ratio"] for r in frames), default=None),
              min_margin_rad=min((r["joint_margin_rad"] for r in frames), default=None),
              max_fk_error=max((r["fk_error"] for r in frames), default=None),
              elapsed_s=time.perf_counter()-start)
    result.update(mode=mode,condition="push" if disturb else "normal",seed=seed,
              K=k if engine else 0,batch=engine.B if engine else 0,decisions=len(decisions),
              fallbacks=sum(bool(r["fallback"]) for r in decisions),push=push.report(frames))
    if engine:
        result["clocks"]=engine.run.result()
    if frames:
        for key in ("pre_release","post_release","fully_open","settled"):
            if key in events:
                e=events[key]
                xy=frames[e["tick"]]["q"][:,:2].astype(float)
                e["over20"]=int((np.linalg.norm(xy[pair[0]]-xy[pair[1]],axis=1)>.020).sum())
    save(out/"result.json", result)
    if mode=="direct" and not disturb:
        entries=(M1.parent/"m2/evidence/raw.sha256").read_text().splitlines()
        expected=next(row.split()[0] for row in entries if row.endswith(name+"/trajectory.npz"))
        actual=hashlib.sha256((out/"trajectory.npz").read_bytes()).hexdigest()
        save(out/"baseline.json",dict(expected=expected,actual=actual,exact=actual==expected))
        check(expected==actual,"M2 mismatch")
    print(name, captured, 'pre', result['pre_cm'], 'final', result['final_cm'], 'mse',
          result['cloth_cm2'], 'steps', result['controls'], failure_phase, reason,flush=True)
    if frames:
        rec = frames[-1]
        print("last",rec["corner_cm"],rec["cloth_cm2"],"speed",rec["rms_m_s"],rec["peak_m_s"],
              "B",rec["q"][-1],"min margin",result["min_margin_rad"],flush=True)
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("--case",type=int,default=0)
    ap.add_argument("--mode",choices=["direct","mppi","check","bench"],default="direct")
    ap.add_argument("--push",action="store_true")
    ap.add_argument("--k",type=int,default=32)
    a=ap.parse_args()
    plan=json.loads(Path(__file__).with_name("config.json").read_text())
    cfg=json.loads((M1.parent/"m2/config.json").read_text())
    scene=json.loads((M1/"scene.json").read_text())
    check(cfg["steps"]["arc"]==80 and cfg["steps"]["align"]==6,"M2")
    robot=H1(scene["h1_assets"],scene["base_z_m"],scene["tip_extension_m"])
    run_one(a.out,cfg["cases"][a.case],cfg,scene,robot,mesh(scene),
            plan,a.mode,a.push,plan["seed"]+a.case,a.k)


if __name__=="__main__":
    main()
