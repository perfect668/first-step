"""Summarize locked, paired attempts. Incomplete episodes keep null scores."""
from pathlib import Path
import csv
import json
import sys
import numpy as np


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def rows(p):
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(p,items):
    if not items:
        return
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


def number(x,key):
    return float(x[key])


def stats(runs,prefix):
    z=[number(r,"total_ms") for r in runs]
    return {prefix+"count":len(z),prefix+"p50_ms":np.median(z),prefix+"p95_ms":np.percentile(z,95)}


def classify(r):
    if r["success"]:
        return ""
    s=str(r["failure"])
    if "unreachable" in s:
        return "inverse_kinematics"
    if "'error': 5" in s:
        return "capacity"
    return s[:120]


def summary(root,dest):
    dest.mkdir(exist_ok=True)
    all_cases=load(root/"rule.json")["cases"]
    results,paired,timing,diagnostics,history=[],[],[],[],[]
    groups=[]
    for scenario in ["normal","push"]:
        group={"direct":[],"mppi":[]}
        for name,dx,angle in all_cases:
            both=[]
            for mode in group:
                d=root/scenario/name/mode
                r=load(d/"result.json")
                m=load(d/"process.json")
                ds=rows(d/"decisions.csv")
                group[mode]+=ds
                e,p=r["events"],r["push"]
                a=dict(scenario=scenario,case=name,mode=mode,seed=r["seed"],K=r["K"],batch=r["batch"],
                    captured=" ".join(map(str,r["captured"])),held=r["kept"],
                    steps=r["controls"],ticks=r["ticks"],passed=r["success"],
                    failed_phase=r["failure_phase"],reason=classify(r))
                for event,col in [("pre_release","pre"),("fully_open","open"),("settled","final")]:
                    for key,u in [("corner_cm","cm"),("cloth_cm2","cm2"),("over20","over20")]:
                        a[col+"_"+u]=e.get(event,{}).get(key)
                a.update(push_mm=p.get("B_mm"),before_push_cm=p.get("pre_cm"),end_push_cm=p.get("end_cm"),
                         recovery=p["recovery"],recover_steps=p["steps"],fallbacks=r["fallbacks"],
                         peak_MiB=m["peak_MiB"],**stats(ds,"decision_"))
                results.append(a)
                both.append(a)
                for t in rows(d/"states.csv"):
                    history.append(dict(scenario=scenario,case=name,mode=mode,
                        step=int(t["tick"])//5,tick=t["tick"],phase=t["phase"],
                        corner_cm=t["corner_cm"],cloth_cm2=t["cloth_cm2"],
                        A_z_m=t["A_z_m"],B_x_m=t["B_x_m"],B_y_m=t["B_y_m"]))
                if mode=="mppi":
                    late=rows(d/"late.csv")
                    diagnostics.append(dict(scenario=scenario,case=name,rounds=len(ds),
                        with_better=sum(int(r["better_count"])>0 for r in ds),
                        mean_ess=np.mean([float(r["ess"]) for r in ds]),
                        max_weight_mean=np.mean([float(r["max_weight"]) for r in ds]),
                        median_change_mm=np.median([float(r["sent_change_mm"]) for r in ds]),
                        sampled_below=sum(int(x["below_table"]) for x in ds),
                        retries=sum(int(x.get("retry",0)) for x in ds),
                        invalid=sum(int(x.get("invalid",0)) for x in ds),
                        lookahead_in_open=sum(int(x["open_steps"])>0 for x in late),
                        sees_full_open=any(int(x["open_steps"])>=8 for x in late),
                        cheaper=sum(float(x["mixed_cost"])<float(x["nominal_cost"]) for x in late),
                        last_predicted_mm=float(late[-1]["mixed_end_mm"]) if late else None,
                        last_nominal_mm=float(late[-1]["nominal_end_mm"]) if late else None,
                        achieved_cm=a["final_cm"]))
            aa,bb=both
            pair=dict(scenario=scenario,case=name,direct=aa["passed"],mppi=bb["passed"],
                direct_recovery=aa["recovery"],mppi_recovery=bb["recovery"],
                direct_steps=aa["recover_steps"],mppi_steps=bb["recover_steps"])
            for k in ["pre_cm","pre_cm2","pre_over20","open_cm","open_cm2","open_over20",
                      "final_cm","final_cm2","final_over20","recover_steps","decision_p50_ms"]:
                pair["delta_"+k]=None if aa[k] is None or bb[k] is None else bb[k]-aa[k]
            paired.append(pair)
        for mode,dec in group.items():
            sub=[a for a in results if a["scenario"]==scenario and a["mode"]==mode]
            z=[a for a in sub if a["final_cm"] is not None]
            means={"mean_"+k:float(np.mean([a[k] for a in z])) if z else None
                   for k in ["final_cm","final_cm2","final_over20"]}
            groups.append(dict(scenario=scenario,mode=mode,n=len(sub),success=sum(a["passed"] for a in sub),
                settled=len(z),**means,fallbacks=sum(a["fallbacks"] for a in sub),
                recovered=sum(a["recovery"]=="recovered" for a in sub),
                no_increase=sum(a["recovery"]=="no_increase" for a in sub)))
            timing.append(time_row(scenario,mode,sub[0]["K"],dec,max(a["peak_MiB"] for a in sub)))
    for k in load(root/"config.json")["bench_K"]:
        d=root/f"bench_{k}"
        samples=[a for a in rows(d/"benchmark.csv") if a["measured"]=="True"]
        timing.append(time_row("single","mppi",k,samples,load(d/"process.json")["peak_MiB"]))
    for name,items in [("results",results),("paired",paired),("groups",groups),("timing",timing),
                       ("diagnostics",diagnostics),("history",history)]:
        write(dest/(name+".csv"),items)
    for r in groups:
        print(r)
    return results


def time_row(scenario,mode,k,ds,peak):
    r=dict(scenario=scenario,mode=mode,K=k,parallel=min(k,32),batches=k//32,
           peak_MiB=peak,**stats(ds,""))
    for key in ["nominal_ms","sample_ms","sync_ms","roll_ms","score_mix_ms","feasibility_ms"]:
        r[key+"_p50"]=np.median([float(x[key]) for x in ds])
    return r


if __name__=="__main__":
    summary(Path(sys.argv[1]),Path(sys.argv[2]))
