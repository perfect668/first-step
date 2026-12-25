"""Offline audit with Python + NumPy. --raw also checks every saved candidate and live cloth."""
from pathlib import Path
import argparse
from hashlib import sha256
import numpy as np
from maths import bounded,score,mix
from tables import rows,load


def check(ok,label):
    if not ok:
        raise ValueError(label)


def close(a,b,tol=1.e-9):
    np.testing.assert_allclose(a,b,atol=tol,rtol=1.e-9)


def recompute(z,cfg,limit):
    axes=z["mask"]
    check(not z["noise"][:,~axes].any(),"noise after open")
    moves=bounded(z["nominal"][None]+z["noise"],limit)
    close(moves,z["delta"])
    tip=z["nomtip"][0]-z["nominal"][0]+np.cumsum(moves,axis=1)
    close(tip,z["tip"])
    terms=score(z["ab"],tip,moves,z["nomtip"][:,2],cfg)
    close(terms,z["terms"])
    plain=score(z["nomab"][None],z["nomtip"][None],z["nominal"][None],z["nomtip"][:,2],cfg)
    close(plain[0],z["plain"])
    costs,w,mixed=mix(terms,moves,cfg["temperature"],z["errors"]!=0)
    close(costs,z["cost"])
    close(w,z["weight"])
    close(w.sum(),1.)
    close(mixed,z["mixed"])
    check(np.max(np.linalg.norm(moves,axis=2))<=limit+1.e-10,"translation cap")
    return mixed


def raw(case,events,decisions,r,cfg,rule,scene):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"m2"))
    from score import measure, pairs, motion_window, settled
    j,i=np.indices((22,22))
    pair=pairs(((21-i)*22+21-j).ravel())
    with np.load(case/"trajectory.npz") as f:
        z=dict(f)
    q=z["q"]
    check(len(q)==r["ticks"]+1 and q.shape[1:]==(484,3) and np.isfinite(q).all()
          and np.isfinite(z["v"]).all(),"execution trajectory")
    dist,mse=measure(q,pair)
    for name,e in events.items():
        t=e["tick"]
        if name=="grasp":
            transform=np.array(e["T"])
            local=(q[t]-transform[:3,3])@transform[:3,:3]
            ids=np.flatnonzero((np.abs(local)<=scene["box_half_extent_m"]).all(1))
            check(ids.tolist()==e["ids"],"closure box")
            close(local[ids],e["local_m"])
        else:
            close([dist[t],mse[t]],[e["corner_cm"],e["cloth_cm2"]])
            if "over20" in e:
                check(np.sum(np.linalg.norm(q[t,pair[0],:2].astype(float)-q[t,pair[1],:2],axis=1)>.02)
                      ==e["over20"],"mirror count")
    mask=np.zeros_like(z["bound"])
    if "grasp" in events:
        g=events["grasp"]
        end=events.get("pre_release",{}).get("tick",len(q)-1)
        mask[g["tick"]:end+1,g["ids"]]=True
        T=z["T"][g["tick"]:end+1]
        goals=np.array(g["local_m"])@T[:,:3,:3].transpose(0,2,1)+T[:,None,:3,3]
        close(goals,q[g["tick"]:end+1,g["ids"]],1.e-6)
    check(np.array_equal(mask,z["bound"]),"pin history")
    if r["condition"]=="push" and "end" in r["push"]:
        p=r["push"]
        for s in range(16):
            u=s/15
            close(q[175+s,p["ids"]],np.array(p["initial_patch"])+np.array(p["direction_m"])
                  *(u**3*(10-15*u+6*u*u)),1.e-6)
    for row in rows(case/"windows.csv"):
        k=int(row["tick"])
        stats=motion_window(q[k-60:k+1],z["v"][k-60:k+1])
        for key,x in stats.items():
            close(float(row[key]),x)
        ok=int(row["wait_controls"])>=24 and settled(stats,rule["settle"]["limits"])
        check(ok==(row["passed"]=="True"),"settled")
    if not r["K"] or not decisions:
        return
    rng=np.random.default_rng(r["seed"])
    with np.load(case/"candidates.npz") as f:
        bundles=dict(f)
    for idx,row in enumerate(decisions):
        t=int(row["from_tick"])
        a={key:x[idx] for key,x in bundles.items()}
        close(a["source_tip"],z["T"][t])
        eps=rng.normal(0,cfg["sigma_m"],a["noise"].shape)*a["mask"][None,:,None]
        close(a["noise"],eps)
        mixed=recompute(a,cfg,rule["max_step_m"])
        close(a["mask"],np.arange(5)+int(row["step"])<=113)
        close(a["release"],np.arange(5)+int(row["step"])==114)
        if not row["failed"]:
            close(a["sent"],a["nominal"][0] if row["fallback"] else mixed[0])
            close(z["T"][t+5,:3,3]-z["T"][t,:3,3],a["sent"],1.e-7)


def verify(root,dense):
    base=Path(__file__).resolve().parents[1]
    for p,h in load(root/"inputs.json").items():
        if (base/p).exists() or dense:
            check(sha256((base/p).read_bytes()).hexdigest()==h,p)
    cfg,scene,rule=[load(root/f"{x}.json") for x in ["config","scene","rule"]]
    cases=rows(root/"results.csv")
    check(len(cases)==20 and len({(r["case"],r["scenario"],r["mode"]) for r in cases})==20,"pair count")
    check(load(root/"control_check/baseline.json")["exact"],"M2 baseline")
    test=load(root/"tests/checks.json")
    check(test["original_before"]==test["original_after"] and test["zero_delta_m"]<1.e-12
          and test["cost_max"]<1.e-6 and test["mixed_max_m"]<1.e-8 and test["sent_change_mm"]>0,
          "synchronization")
    with np.load(root/"tests/sample.npz") as a:
        mixed=recompute(a,cfg,rule["max_step_m"])
        close(mixed[0],a["sent"])
        close(a["alt_cost"],a["cost"],1.e-6)
        close(a["alt_mixed"],mixed,1.e-8)
        close(a["zero_mixed"],a["nominal"])
    count=rounds=0
    for item in cases:
        name,scenario,mode=[item[k] for k in ("case","scenario","mode")]
        case=root/scenario/name/mode
        r=load(case/"result.json")
        ev=r["events"]
        commands=rows(case/"actions.csv")
        steps=rows(case/"states.csv")
        ds=rows(case/"decisions.csv")
        check(int(item["steps"])==r["controls"] and r["decisions"]==len(ds),"steps")
        if scenario=="normal" and mode=="direct":
            check(load(case/"baseline.json")["exact"],"M2 reference")
        if "settled" in ev:
            last=ev["settled"]
            close([last["corner_cm"],last["cloth_cm2"]],[float(item["final_cm"]),float(item["final_cm2"])])
            check(r["kept"] and 0 in r["captured"] and last["bound"]==[] and
                  ev["fully_open"]["tick"]<last["tick"] and
                  r["success"]==(last["corner_cm"]<=2),"settled score")
            check(rows(case/"windows.csv")[-1]["passed"]=="True","last window")
        else:
            check(not r["success"] and not item["final_cm"] and r["failure"],"missing score")
        check(r["max_speed_ratio"]<=1 and r["min_margin_rad"]>=0,"H1 constraints")
        if scenario=="push" and "end" in r["push"]:
            p=r["push"]
            check(p["start"]==175 and p["end"]==190 and steps[35]["phase"]=="lift","trigger")
            vec=np.array([float(steps[0][f"B_{d}_m"])-float(steps[0][f"A_{d}_m"]) for d in "xy"])
            close(np.array(p["direction_m"])[:2]@vec,0.,1.e-7)
            close(np.linalg.norm(p["actual_m"],axis=1),.06,1.e-6)
            close([float(steps[i]["corner_cm"]) for i in [35,38]],[p["pre_cm"],p["end_cm"]])
            delay=next((i for i,t in enumerate(steps[39:],1) if float(t["corner_cm"])<p["pre_cm"]),None)
            expected="no_increase" if p["end_cm"]<=p["pre_cm"] else (
                "unrecovered" if delay is None else "recovered")
            check(p["recovery"]==expected and p["steps"]==(delay if expected=="recovered" else None),"recovery")
        check(all(28<=int(x["step"])<=113 and x["stage"] in ("arc","align") for x in ds),"eligible")
        if mode=="mppi":
            rounds+=len(ds)
            check(all(x["before"]==x["after"] for x in ds),"source mutation")
        if dense:
            raw(case,ev,ds,r,cfg,rule,scene)
        for action in commands:
            check(np.linalg.norm([float(action[k]) for k in ("dx","dy","dz")])<=.016000001,"step limit")
        count+=int(r["success"])
    for timing in rows(root/"timing.csv"):
        k=int(timing["K"])
        if timing["scenario"]=="single":
            sample=[x for x in rows(root/f"bench_{k}"/"benchmark.csv") if x["measured"]=="True"]
        else:
            sample=[x for c,_,_ in rule["cases"] for x in rows(root/timing["scenario"]/c/timing["mode"]/"decisions.csv")]
        close(np.percentile([float(x["total_ms"]) for x in sample],[50,95]),
              [float(timing["p50_ms"]),float(timing["p95_ms"])])
    print("Audit passed",len(cases),"attempts",count,"task successes",rounds,"MPPI decisions","dense",dense)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",nargs="?",type=Path,default=Path(__file__).parent/"evidence")
    ap.add_argument("--raw",action="store_true")
    args=ap.parse_args()
    verify(args.root,args.raw)
