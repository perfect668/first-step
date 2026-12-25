"""M1: push one live lifted state to four EnJade worlds in the same CUDA process."""
from pathlib import Path
import csv
import json
from dataclasses import asdict
import sys
import time
import subprocess

import numpy as np
from enjade.common import runtime as gpu
from cloth import (mesh, build, check, flags, Grip, sync, check_sync, digest, actual_ids, state_hash)
from h1 import H1, schedule, sha

BASE = Path(__file__).resolve().parent
REF = "8d4b3c334b4d2cdac0c2012a9de39143db673485"
NORMAL = ("hold", "repeat", "left", "open")
SWAP = ("hold", "repeat", "open", "left")


def save(p, data):
    p.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n")


def table(p, rows):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def end():
    gpu.synchronize()
    return time.perf_counter()


def distances(x, y):
    diff = np.linalg.norm(x.astype(float)-y, axis=-1)*1000
    return float(np.sqrt(np.mean(diff**2))), float(diff.max())


def rollout(batch, run, hands, free, rest, order, cfg, stride=1):
    # One batched graph launch per physical tick. No q/v writes in this loop.
    sub, total = cfg["substeps"], cfg["substeps"]*cfg["horizon"]
    q, vel, T, gaps, bound = [], [], [], [], []
    for tick in range(1, total+1):
        for w, g, action in zip(batch.worlds, hands, order, strict=True):
            if action == "open" and tick == 1:
                g.release(w, free, rest, cfg["jaw_open_m"])
            elif action == "left":
                g.T[1, 3] += cfg["left_step_m"]/sub
                g.drive(w)
        run.launch(1)
        if tick % stride:
            continue
        status = run.result()
        check(status["error"] == 0 and status["completed"] == tick, status)
        q.append(batch.positions())
        vel.append(batch.velocities())
        T.append(np.stack([g.T for g in hands]))
        gaps.append([g.width for g in hands])
        bound.append(np.stack([(flags(w).numpy() & 1) == 0 for w in batch.worlds]))
    return dict(q=np.stack(q), v=np.stack(vel), T=np.stack(T), gap=np.array(gaps),
                bound=np.stack(bound)), status


def fork(out, label, source, source_run, grip, batch, run, free, rest, cfg, repeated=False):
    before = state_hash(source.world, grip, source_run)
    q = source.world.positions()
    v = source.world.velocities()
    obs = grip.clone()
    check(len(obs.ids) > 0 and 0 in obs.ids, "no A grip at split")
    check(np.max(np.abs(v)) > 0, "source velocity already zero")
    incoming = digest(q)
    check(not np.array_equal(q, rest), "flat split")
    info = dict(source_frame=source_run.result()["completed"], original_before=before,
                q_sha256=incoming, v_sha256=digest(v), source_peak_speed_m_s=float(
                    np.linalg.norm(v, axis=1).max()), observation=obs.state(), trials={})
    base = None
    rows, pair, swap, timings = [], [], [], []
    mask = np.zeros(len(q), bool)
    mask[obs.ids] = True
    for variant, order in [("normal", NORMAL), ("swapped", SWAP)]:
        hands = sync(batch, run, q, obs, free)
        records = check_sync(batch, run, hands, q, obs)
        data, status = rollout(batch, run, hands, free, rest, order, cfg)
        check(len(status["worlds"]) == 4 and all(w["completed"] == 25 and not w["error"]
              for w in status["worlds"]), status)
        for key, x in dict(q=q, v=np.zeros_like(q), T=obs.T, gap=obs.width, bound=mask).items():
            data[key] = np.concatenate([np.broadcast_to(x, (1, 4, *np.shape(x))), data[key]])
            check(np.isfinite(data[key]).all(), key)
        np.savez(out / f"{label}_{variant}.npz", **data, order=order)
        x = data["q"]
        checks = []
        for i, action in enumerate(order):
            expected = np.zeros_like(mask) if action == "open" else mask
            check((data["bound"][1:, i] == expected).all(), action+" binding")
            if action != "open":
                target = obs.local @ data["T"][:, i, :3, :3].transpose(0,2,1)
                target += data["T"][:, i, None, :3, 3]
                pin_mm = float(np.linalg.norm(x[:, i][:, obs.ids]-target, axis=-1).max()*1000)
                check(pin_mm < .01, ("slip", pin_mm))
            else:
                pin_mm = None
            checks.append(dict(action=action, max_grip_error_mm=pin_mm))
        info["trials"][variant] = dict(order=order, synced=records, status=status, checks=checks,
                                        execution=batch.execution_report())
        for t in range(len(x)):
            rms, maximum = distances(x[t, 0], x[t, 1])
            pair.append(dict(variant=variant, tick=t, control_step=t/cfg["substeps"],
                             rms_mm=rms, max_mm=maximum))
            for i, action in enumerate(order):
                p = x[t, i, 0].astype(float)
                rows.append(dict(variant=variant, tick=t, control_step=t/cfg["substeps"],
                    time_s=t/cfg["physics_hz"], world=i, action=action,
                    A_left_mm=(p[1]-float(q[0,1]))*1000, A_z_mm=p[2]*1000,
                    A_x_m=p[0], A_y_m=p[1], B_z_mm=float(x[t,i,-1,2])*1000,
                    tip_y_m=data["T"][t,i,1,3], gap_mm=data["gap"][t,i]*1000,
                    pinned=int(data["bound"][t,i].sum()),
                    peak_speed_m_s=float(np.linalg.norm(data["v"][t,i],axis=1).max())))
                if base is not None:
                    ref = NORMAL.index(action)
                    rms2, max2 = distances(base["q"][t,ref], x[t,i])
                    swap.append(dict(tick=t, action=action, original=ref, swapped=i,
                                     rms_mm=rms2, max_mm=max2,
                                     max_velocity_diff_m_s=float(np.linalg.norm(
                                         base["v"][t,ref]-data["v"][t,i],axis=-1).max())))
        if base is None:
            base = data
        check(state_hash(source.world, grip, source_run) == before, "source changed")
    for kind, values in [("physics",rows), ("holds",pair), ("swap",swap)]:
        table(out/f"{label}_{kind}.csv",values)
    table(out/f"{label}_steps.csv", [r for r in rows if r["tick"]%cfg["substeps"] == 0])
    info.update(hold_max_mm=max(r["max_mm"] for r in pair), swap_max_mm=max(r["max_mm"] for r in swap),
                swap_max_velocity_m_s=max(r["max_velocity_diff_m_s"] for r in swap),
                final=[r for r in rows if r["variant"]=="normal" and r["tick"]==25])
    if repeated:
        # Warm both readback schedules before measuring. Alternate their order.
        for k in range(cfg["measured_repeats"]+1):
            if k == 1:
                (out/"sampling").touch()
            for stride in ([1,5] if k%2 else [5,1]):
                t0 = end()
                hands = sync(batch, run, q, obs, free)
                t1 = end()
                data, status = rollout(batch, run, hands, free, rest, NORMAL, cfg, stride)
                t2 = end()
                delta = distances(data["q"], base["q"][stride::stride])[1]
                dv = float(np.max(np.abs(data["v"]-base["v"][stride::stride])))
                check(delta < .001 and dv < .00001 and
                      np.array_equal(data["bound"],base["bound"][stride::stride]),
                      ("readback mismatch",delta,dv))
                timings.append(dict(iteration=k, measured=int(k>0), stride=stride, sync_ms=(t1-t0)*1000,
                                    batch_25_ms=(t2-t1)*1000, combined_ms=(t2-t0)*1000,
                                    completed=status["completed"], error=status["error"],
                                    max_vs_first_mm=delta, max_dv_m_s=dv))
        (out/"sampling").unlink()
        table(out/"timing.csv", timings)
        info["timing_ms"] = {
            mode:{key:dict(zip(["p50","p95"],np.percentile(
                [r[key] for r in timings if r["measured"] and r["stride"]==stride],
                [50,95]).tolist())) for key in ("sync_ms","batch_25_ms","combined_ms")}
            for mode,stride in (("physics",1),("control",5))}
    info["original_after"] = state_hash(source.world, grip, source_run)
    info["original_unchanged"] = before == info["original_after"]
    save(out/f"{label}.json", info)
    check(info["original_unchanged"], "source mutated")
    print(label, [(r['action'],round(float(r['A_left_mm']),3),round(float(r['A_z_mm']),3)) for r in info["final"]],
          info["hold_max_mm"], info["swap_max_mm"], info.get("timing_ms"), flush=True)
    return info

def main(out):
    cfg = json.loads((BASE/"scene.json").read_text())
    save(out/"scene.json",cfg)
    ref = subprocess.check_output(["git","-C","enjade","rev-parse","HEAD"],text=True).strip()
    check(ref == REF, ref)
    subprocess.run(["git","-C","enjade","diff","--quiet","HEAD","--"],check=True)
    robot = H1(cfg["h1_assets"], cfg["base_z_m"], cfg["tip_extension_m"])
    phases, joints, frames, widths, report = schedule(cfg, robot)
    report.update(urdf=str(robot.urdf), urdf_sha256=sha(robot.urdf),
                  reference_sha256=sha(robot.reference), mesh_sha256=robot.mesh_hashes,
                  flange_ref_error_m=robot.ref_error, flange_to_R_tcp=robot.tcp.tolist(),
                  flange_to_tip=robot.tool.tolist(), fixed_home=robot.home)
    # Counterfactual grippers need no complete robot in the planner. Check
    # the full left-shift path separately against the same seven right joints.
    reach = []
    for case in ("hold", "hold_high"):
        k = report["stage_ends"][case]
        seed = joints[k].copy()
        for tick in range(cfg["horizon"]*cfg["substeps"]+1):
            goal = frames[k].copy()
            goal[2, 3] += cfg["table_z_m"]
            goal[1, 3] += cfg["left_step_m"]*tick/cfg["substeps"]
            arm, actual = robot.solve(goal, seed)
            robot.poses(arm, cfg["jaw_closed_m"])
            speed = float(np.max(np.abs(arm-seed)*cfg["physics_hz"]/robot.speed))
            check(speed <= 1, ("arm speed", speed))
            reach.append(dict(observation=case, tick=tick, max_speed_ratio=speed,
                min_margin_rad=float(np.minimum(arm-robot.lo,robot.hi-arm).min()),
                position_error_m=float(np.linalg.norm(actual[:3,3]-goal[:3,3])),
                **{f"q{i+1}":val for i,val in enumerate(arm)}))
            seed = arm
    table(out/"left_ik.csv",reach)
    save(out/"h1.json",report)
    print("H1 path",len(phases),"angles and rates OK",flush=True)
    rest, faces, mirror = mesh(cfg)
    np.savez(out/"mesh.npz", rest=rest, faces=faces, mirror=mirror)
    source, run0 = build(rest, faces, cfg, 1)
    batch, run = build(rest, faces, cfg, 4)
    check(run.independent and batch.batch_execution == "concurrent", "expected four clocks")
    free = flags(source.world).numpy()
    check(np.all(free & 1), "initial pins")
    for w in batch.worlds:
        check(np.array_equal(flags(w).numpy(), free), "inconsistent flags")
    model = source.world.model
    model.save(out/"model.npz")
    manifest = dict(ref=ref, solver=asdict(batch.pcg_options), contact=asdict(model.contact),
                    mesh_sha256=digest(rest, faces, mirror), vertex_count=len(rest),
                    triangles=len(faces), rest_sha256=digest(rest),
                    batch_execution=batch.batch_execution, independent_clocks=run.independent,
                    source_and_batch=1+batch.num_envs, nominal_dt_s=batch.dt,
                    nominal_control_s=batch.dt*cfg["substeps"], sweeps=batch.sweeps,
                    A=0, B=len(rest)-1, aot={str(f):sha(f) for f in
                    sorted(Path("enjade/build/native").rglob("*manifest.json"))})
    save(out/"model.json", manifest)
    g = Grip.empty(frames[0], widths[0])
    qs, vs, held, events, trace = [], [], [], [], []
    ends = report["stage_ends"]
    findings = []
    for k,(phase,T,width) in enumerate(zip(phases,frames,widths,strict=True)):
        g.T = T.copy()
        g.width = width
        if k in [ends["miss_close"],ends["close"]]:
            pos = source.world.positions()
            g.close(pos, cfg)
            events.append(dict(frame=k, phase=phase, nearest_vertex_m=float(
                np.linalg.norm(pos-T[:3,3],axis=1).min()), **g.state()))
            save(out/"grasp.json",events)
            if phase=="miss_close":
                check(not len(g.ids),"phantom grasp")
            else:
                check(0 in g.ids and len(g.ids)>=2,"failed to close on patch A")
            g.bind(source.world, free)
        if len(g.ids):
            g.drive(source.world)
        if k:
            s = run0.launch(1).result()
            check(s["completed"]==k and not s["error"],s)
        q = source.world.positions()
        v = source.world.velocities()
        check(np.isfinite(q).all() and np.isfinite(v).all(), "source non-finite")
        check(np.array_equal(actual_ids(source.world),g.ids),"pin state")
        pin = float(np.max(np.linalg.norm(q[g.ids]-g.target(),axis=1),initial=0.)*1000)
        check(pin<.01, ("source pin error",k,pin))
        qs.append(q)
        vs.append(v)
        held.append((flags(source.world).numpy() & 1)==0)
        trace.append(dict(frame=k, phase=phase, time_s=k/cfg["physics_hz"],
            gap_m=width, pinned=len(g.ids), pin_error_mm=pin,
            A_z_mm=float(q[0,2])*1000, B_z_mm=float(q[-1,2])*1000,
            **{f"tip_{i}{j}":T[i,j] for i in range(3) for j in range(4)},
            **{f"q{i+1}":angle for i,angle in enumerate(joints[k])}))
        if k in (ends["hold"],ends["hold_high"]):
            findings.append(fork(out,"low" if k==ends["hold"] else "high",
                source,run0,g,batch,run,free,rest,cfg,repeated=k==ends["hold"]))
    table(out/"source.csv",trace)
    np.savez(out/"source.npz", q=qs, v=vs, joint=joints, tip=frames, gap=widths,
             pinned=held, phase=phases)
    check(findings[0]["q_sha256"] != findings[1]["q_sha256"], "stale observation")
    save(out/"source_check.json",dict(status=run0.result(), max_pin_error_mm=max(r["pin_error_mm"] for r in trace),
         miss_lift_A_delta_mm=trace[ends["miss_lift"]]["A_z_mm"]-trace[ends["miss_close"]]["A_z_mm"],
         A_heights_mm=[trace[ends[k]]["A_z_mm"] for k in ["close","hold","hold_high"]],
         distinct_observations=True, solver_steps_per_branch=cfg["substeps"]*cfg["horizon"]))
    check(all(np.array_equal(w.model.rest.numpy() if hasattr(w.model.rest,"numpy") else
              w.model.rest,rest) for w in [source.world,*batch.worlds]),"rest shape changed")
    for info in findings:
        a, b, left, released = info["final"]
        check(info["hold_max_mm"] < .001 and info["swap_max_mm"] < .001, "repeat/permutation")
        check(abs(left["A_left_mm"] - cfg["horizon"]*cfg["left_step_m"]*1000) < .01,
              "left endpoint")
        check(released["pinned"] == 0 and released["A_z_mm"] < a["A_z_mm"]-10, "release")
    print("DONE",out,flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
