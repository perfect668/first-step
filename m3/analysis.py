"""Pairwise denominators and diagnostic summaries. Never pool unmatched final results."""
from pathlib import Path
import sys
import numpy as np
from tables import write,rows,load


def analyse(root):
    data=rows(root/"results.csv")
    summaries=[]
    per=[]
    for scenario in ["normal","push"]:
        selected=[r for r in data if r["scenario"]==scenario]
        direct=selected[::2]
        mppi=selected[1::2]
        a=[r for r,s in zip(direct,mppi) if r["final_cm"] and s["final_cm"]]
        b=[s for r,s in zip(direct,mppi) if r["final_cm"] and s["final_cm"]]
        d=dict(scenario=scenario,matched=len(a),cases=" ".join(r["case"] for r in a))
        for key in ["pre_cm","open_cm","final_cm","final_cm2","final_over20"]:
            x,y=[np.array([float(r[key]) for r in items]) for items in [a,b]]
            d.update({key+"_direct":x.mean() if len(x) else None,key+"_mppi":y.mean() if len(y) else None,
                      key+"_delta":(y-x).mean() if len(x) else None,key+"_better":int((y<x).sum())})
        ds=[]
        for f in mppi:
            p=root/scenario/f["case"]/"mppi"
            decisions=rows(p/"decisions.csv")
            ds.extend(decisions)
            late=rows(p/"late.csv")
            q=np.load(p/"trajectory.npz")["T"]
            tip=np.load(p/"candidates.npz")["tip"]
            per.append(dict(scenario=scenario,case=f["case"],min_live_z_mm=float(q[:,2,3].min()*1000),
               min_planned_z_mm=tip[:,:,:,2].min()*1000,decisions=len(decisions),
               last_five_complete=len(late)>=5,
               last5_release_seen=sum(int(x["open_steps"])>0 for x in late[-5:]),
               last5_blend_cheaper=sum(float(x["mixed_cost"])<float(x["nominal_cost"]) for x in late[-5:]),
               last5_end_ab_improved=sum(float(x["mixed_end_mm"])<float(x["nominal_end_mm"]) for x in late[-5:]),
               last5_end_mse_improved=sum(float(x["mixed_mse"])<float(x["nominal_mse"]) for x in late[-5:]),
               last_prediction_mse=late[-1]["mixed_mse"] if late else None,
               last_prediction_corner_mm=late[-1]["mixed_end_mm"] if late else None,
               actual_corner_mm=10*float(f["final_cm"]) if f["final_cm"] else None,
               actual_mse=f["final_cm2"]))
        d.update(rounds=len(ds),better_available=sum(int(r["better_count"])>0 for r in ds),
                 mean_ess=np.mean([float(r["ess"]) for r in ds]),
                 mean_top_weight=np.mean([float(r["max_weight"]) for r in ds]),
                 retries=sum(int(r["retry"]) for r in ds),invalid=sum(int(r["invalid"]) for r in ds),
                 below_table=sum(int(r["below_table"]) for r in ds),
                 actual_delta_median_mm=np.median([float(r["sent_change_mm"]) for r in ds if r["executed"]=="True"]))
        summaries.append(d)
    write(root/"matched.csv",summaries)
    write(root/"horizon.csv",per)


if __name__=="__main__":
    analyse(Path(sys.argv[1]))
