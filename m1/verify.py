"""Recompute M1 acceptance from evidence, optionally with full server trajectories."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"evidence"
RAW = "--raw" in sys.argv
paths = ["source.npz","mesh.npz","model.npz"]


def load(name):
    return json.loads((OUT/(name+".json")).read_text(encoding="utf8"))


def rows(name):
    with (OUT/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        a=np.ascontiguousarray(a)
        h.update(str((a.dtype,a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def audit_npz(label, variant, info, trial):
    src=np.load(OUT/"source.npz",allow_pickle=False)
    k=info["source_frame"]
    q,v=src["q"][k],src["v"][k]
    check(digest(q)==info["q_sha256"] and digest(v)==info["v_sha256"],"source hashes")
    name=label+"_"+variant+".npz"
    paths.append(name)
    data=dict(np.load(OUT/name,allow_pickle=False))
    pos,vel=data["q"],data["v"]
    check(pos.shape==vel.shape==(26,4,484,3) and np.isfinite(pos).all()
          and np.isfinite(vel).all(),"shape/finiteness")
    check((pos[0]==q).all() and not vel[0].any() and v.any(),"direct write")
    check((data["T"][0]==src["tip"][k]).all() and (data["gap"][0]==src["gap"][k]).all(),
          "gripper at sync")
    check((data["bound"][0]==src["pinned"][k]).all(),"initial pins")
    check(data["order"].tolist()==trial["order"],"action order")
    for i,act in enumerate(trial["order"]):
        pins=data["bound"][1:,i]
        if act=="open":
            check(not pins.any() and (data["gap"][1:,i]>.04).all(),"released vertices")
        else:
            check((pins==src["pinned"][k]).all(),"binding changed")
            obs=info["observation"]
            goal=np.array(obs["local_m"])@data["T"][:,i,:3,:3].transpose(0,2,1)
            goal+=data["T"][:,i,None,:3,3]
            np.testing.assert_allclose(goal,pos[:,i][:,obs["ids"]],atol=1e-6,rtol=0)
    for row in rows(label+"_physics"):
        if row["variant"]!=variant:
            continue
        t,i=int(row["tick"]),int(row["world"])
        np.testing.assert_allclose([float(row["A_left_mm"]),float(row["A_z_mm"])],
            [(float(pos[t,i,0,1])-float(q[0,1]))*1000,float(pos[t,i,0,2])*1000],atol=1e-7)
    np.testing.assert_array_equal(pos[:,0],pos[:,1])
    return data


def run():
    cfg,h,model=load("scene"),load("h1"),load("model")
    proc=load("process")
    check(proc["exit"]==0 and model["independent_clocks"] and
          model["batch_execution"]=="concurrent","execution")
    src=rows("source")
    check(len(src)==load("source_check")["status"]["completed"]+1 and
          load("source_check")["status"]["error"]==0,"source clock")
    q=np.array([[float(r[f"q{i}"]) for i in range(1,8)] for r in src])
    lo,hi=np.array(h["joint_bounds_rad"]).T
    check(np.all((q>=lo)&(q<=hi)) and np.all(abs(np.diff(q,axis=0))*cfg["physics_hz"]
          <=h["speed_limits_rad_s"]),"arm limits")
    check(all(float(r["min_margin_rad"])>0 and float(r["max_speed_ratio"])<1
              for r in rows("left_ik")),"left IK")
    miss,hit=load("grasp")
    check(miss["ids"]==[] and hit["ids"]==[0,22,44],"grasp gating")
    check(not any(int(r["pinned"]) for r in src[:hit["frame"]]),"pre-grasp pin")
    check(abs(load("source_check")["miss_lift_A_delta_mm"])<.01,"miss lifted corner")
    check(np.all(np.abs(hit["local_m"])<=cfg["box_half_extent_m"]),"grasp volume")
    check(load("low")["q_sha256"]!=load("high")["q_sha256"],"stale observation")
    if RAW:
        m=np.load(OUT/"mesh.npz")
        check(digest(m["rest"],m["faces"],m["mirror"])==model["mesh_sha256"],"topology")
        np.testing.assert_array_equal(m["rest"],np.load(OUT/"model.npz")["rest"])
        source=np.load(OUT/"source.npz")
        for e in (miss,hit):
            T=np.array(e["T"])
            local=(source["q"][e["frame"]]-T[:3,3])@T[:3,:3]
            check(np.flatnonzero((np.abs(local)<=cfg["box_half_extent_m"]).all(1)).tolist()
                  ==e["ids"],"wrong captured set")
    for label in ("low","high"):
        info=load(label)
        check(info["original_before"]==info["original_after"] and info["original_unchanged"],
              "source changed")
        check(len(rows(label+"_holds"))==52 and len(rows(label+"_swap"))==104,"pairs")
        for kind in ("holds","swap"):
            check(max(float(r["max_mm"]) for r in rows(label+"_"+kind))==0,"divergence")
        data={}
        for variant in ("normal","swapped"):
            trial=info["trials"][variant]
            check(len(trial["status"]["worlds"])==4 and all(
                w["completed"]==25 and w["error"]==0 for w in trial["status"]["worlds"]),"clocks")
            check(len(trial["synced"])==4 and all(
                s["q_sha256"]==info["q_sha256"] and s["nonzero_velocity_components"]==0
                and s["device_ids"]==hit["ids"] and all(s[key]==v for key,v in info["observation"].items())
                for s in trial["synced"]),"sync")
            if RAW:
                data[variant]=audit_npz(label,variant,info,trial)
            for act in ("hold","repeat","left","open"):
                steps=[r for r in rows(label+"_steps") if r["variant"]==variant and r["action"]==act]
                check([int(r["tick"]) for r in steps]==[0,5,10,15,20,25],"control steps")
                for k,r in enumerate(steps):
                    check(int(r["world"])==trial["order"].index(act),"permutation")
                    if act=="open" and k:
                        check(int(r["pinned"])==0,"release")
                    else:
                        check(int(r["pinned"])==3,"lost pin")
                        check(abs(float(r["A_left_mm"])-(10*k if act=="left" else 0))<.01,"travel")
                if act=="open":
                    check(float(steps[-1]["A_z_mm"])<2,"corner did not drop")
        if RAW:
            for key in ("q","v","bound","T","gap"):
                np.testing.assert_array_equal(data["normal"][key],data["swapped"][key][:,[0,1,3,2]])
        print(label, "two synchronized batches, all 4 clocks x 25 ticks, hold and swap PASS")
    for stride,mode in [(1,"physics"),(5,"control")]:
        trials=[r for r in rows("timing") if int(r["measured"]) and int(r["stride"])==stride]
        check(len(trials)==cfg["measured_repeats"] and all(int(r["completed"])==25 and
              not int(r["error"]) and float(r["max_vs_first_mm"])==float(r["max_dv_m_s"])==0
              for r in trials),"timed runs")
        for key,t in load("low")["timing_ms"][mode].items():
            np.testing.assert_allclose(np.percentile([float(r[key]) for r in trials],[50,95]),
                                       [t["p50"],t["p95"]])
    samples=rows("nvml")
    check(max(int(r["used_bytes"]) for r in samples)/2**20==proc["peak_MiB"],"GPU peak")
    check(max(int(r["used_bytes"]) for r in samples if int(r["timed_group"]))/2**20
          ==proc["timed_peak_MiB"],"warm peak")
    if RAW:
        raw={n:hashlib.sha256((OUT/n).read_bytes()).hexdigest() for n in paths}
        if (OUT/"trajectories.json").exists():
            check(load("trajectories")==raw,"raw data hash")
        else:
            (OUT/"trajectories.json").write_text(json.dumps(raw,indent=2)+"\n")
    print("PASS", "including raw trajectories" if RAW else "summary and CSV (NPZ excluded)")


if __name__=="__main__":
    run()
