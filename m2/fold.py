"""Single H1 rollouts. M1 supplies the articulated robot, material, contacts and grasp."""
import argparse
from dataclasses import asdict
from pathlib import Path
import csv
import hashlib
import json
import shutil
import subprocess
import time
import traceback
import numpy as np
from scipy.spatial.transform import Rotation
from h1 import H1, tf, sha
from cloth import Grip, mesh, build, flags, actual_ids
from rule import State, Observation, propose, grasp_pose, rotation, heading
from score import measure, pairs, self_test, motion_window, settled

BASE = Path(__file__).resolve().parent
M1 = BASE.parent/"m1"


def save(p, data):
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False,
                 default=lambda x: x.tolist())+"\n", encoding="utf-8")


def table(p, data):
    if not data:
        return
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def placement(rest, shift, angle):
    q = rest.astype(float)
    center = (q[0]+q[-1])*.5
    r = Rotation.from_euler("z", angle, degrees=True).as_matrix()
    return ((q-center)@r.T+center+[shift, 0, 0]).astype(np.float32)


def solve(robot, p, yaw, gap, scene, seed, prev_gap=None):
    goal = tf(p+[0, 0, scene["table_z_m"]], rotation(yaw))
    q, tip = robot.solve(goal, seed)
    fk = robot.poses(q, gap)[robot.flange] @ robot.tool
    residual = float(np.max(np.abs(fk-goal)))
    if residual > 1.e-7 or np.max(abs(fk-tip)) > 1.e-8:
        raise ValueError(f"FK error {residual}")
    hz = scene["physics_hz"]
    if prev_gap is not None:
        speed = np.max(abs(q-seed)*hz/robot.speed)
        jaw_speed = abs(gap-prev_gap)*hz/2
        if speed > 1 or jaw_speed > robot.limits["R_gripper_joint1"][2]:
            raise ValueError(f"speed limit {speed}, slider {jaw_speed}")
    fk[2, 3] -= scene["table_z_m"]
    return q, fk, residual


def snapshot(rec):
    q = rec["q"]
    return dict(tick=rec["tick"], A_m=q[0], B_m=q[-1], corner_cm=rec["corner_cm"],
                cloth_cm2=rec["cloth_cm2"], bound=np.flatnonzero(rec["bound"]))


def flatten(rec):
    row = {k:v for k,v in rec.items() if not isinstance(v, np.ndarray)}
    for key, vec in [("A", rec["q"][0]), ("B", rec["q"][-1]), ("tip", rec["T"][:3,3])]:
        row.update({f"{key}_{axis}_m": x for axis, x in zip("xyz",vec)})
    row.update({f"q{i+1}": val for i,val in enumerate(rec["joint"])})
    row.update({f"r{i}{j}":rec["T"][i,j] for i,j in np.ndindex(3,3)})
    return row


def run_one(root, case, cfg, scene, robot, topo):
    name, dx, angle = case
    out = root/name
    out.mkdir()
    rest, faces, mirror = topo
    pair = pairs(mirror)
    initial = placement(rest, dx, angle)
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
        rec = dict(tick=tick, time_s=tick/hz, phase=phase, gap_m=grip.width,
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
        for step in range(1, cfg["episode_cap_controls"]+1):
            obs = Observation(frames[-1]["q"], grip.T.copy(), grip.width, joints.copy(),
                              grip.ids.copy(), grip.local.copy())
            phase = stage.stage
            cmd = propose(obs, stage, cfg, scene)
            phase = cmd.phase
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
                u = j/sub
                p = obs.tip[:3,3] + cmd.delta*u
                yaw = heading(obs.tip[:3,0]) + cmd.dyaw*u
                gap = obs.gap + (cmd.gap-obs.gap)*u
                joints, grip.T, res = solve(robot, p, yaw, gap, scene, joints, grip.width)
                grip.width = gap
                if len(grip.ids):
                    grip.drive(world)
                status = run.launch(1).result()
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
        reason, failure_phase = str(exc), phase
        (out/"failure.log").write_text(traceback.format_exc())
    if frames:
        np.savez(out/"trajectory.npz", **{k:np.array([x[k] for x in frames])
                                          for k in ["q","v","T","bound","gap_m","phase","joint"]})
        table(out/"physics.csv", [flatten(r) for r in frames])
        table(out/"states.csv", [flatten(r) for r in frames[::sub]])
    table(out/"actions.csv", actions)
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
    save(out/"result.json", result)
    print(name, captured, 'pre', result['pre_cm'], 'final', result['final_cm'], 'mse',
          result['cloth_cm2'], 'steps', result['controls'], failure_phase, reason,flush=True)
    if frames:
        rec = frames[-1]
        print("last",rec["corner_cm"],rec["cloth_cm2"],"speed",rec["rms_m_s"],rec["peak_m_s"],
              "B",rec["q"][-1],"min margin",result["min_margin_rad"],flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--config", type=Path, default=BASE/"config.json")
    args = parser.parse_args()
    out = args.out
    cfg = json.loads(args.config.read_text())
    scene = json.loads((M1/"scene.json").read_text())
    assert scene["physics_hz"]==120 and scene["substeps"]==5
    assert subprocess.check_output(["git","-C","enjade","rev-parse","HEAD"],text=True).strip()==cfg["enjade"]
    subprocess.run(["git","-C","enjade","diff","--quiet","HEAD","--"],check=True)
    out.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(args.config,out/"config.json")
    shutil.copyfile(M1/"scene.json",out/"scene.json")
    topo = rest, faces, mirror = mesh(scene)
    np.savez(out/"mesh.npz", rest=rest, faces=faces, mirror=mirror)
    test = self_test(rest, mirror)
    print('scoring', test, flush=True)
    save(out/"score_test.json", test)
    robot = H1(scene["h1_assets"],scene["base_z_m"],scene["tip_extension_m"])
    known = json.loads((M1/"evidence/h1.json").read_text())
    assert robot.mesh_hashes == known["mesh_sha256"] and sha(robot.urdf)==known["urdf_sha256"]
    assert sha(robot.reference)==known["reference_sha256"]
    save(out/"limits.json",dict(order=robot.arm, lower=robot.lo, upper=robot.hi, speed=robot.speed,
         slider_speed=robot.limits["R_gripper_joint1"][2], urdf=sha(robot.urdf)))
    cases = cfg["cases"][:1] if args.pilot else cfg["cases"]
    results = []
    for case in cases:
        r = run_one(out,case,cfg,scene,robot,topo)
        results.append(r)
        table(out/"results.csv", [{k:v for k,v in t.items() if k not in ("events","status","last_window")} for t in results])
    print("completed",len(results),"successes",sum(r["success"] for r in results), flush=True)


if __name__ == "__main__":
    main()
