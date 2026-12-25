"""Statistics for diagnosing MPPI. The evaluation-only metrics never enter the weights."""
from pathlib import Path
import numpy as np
import sys
from tables import load,rows,write


def examine(root):
    stages=[]
    paired=[]
    distribution=[]
    for condition in ("normal","push"):
        for name,_,_ in load(root/"rule.json")["cases"]:
            folder=root/condition/name
            d=folder/"mppi"
            r=load(d/"result.json")
            direct=load(folder/"direct/result.json")
            with np.load(d/"candidates.npz") as z:
                tip=z["tip"]
                scores,w,p=z["cost"],z["weight"],z["plain"].sum((1,2))
                above=tip[:,:,:,2]>=0.
                below=(~above).any(2)
                contact_weight=(w*below).sum(1)
                terms=z["terms"]
                masks=z["mask"]
                ab=z["ab"]
                candidate_mse=z["mse"]
                plain_mse=z["nommse"]
                attempts=z["retried"]!=0
                invalid=z["errors"]!=0
            dec=rows(d/"decisions.csv")
            for j,row in enumerate(dec):
                t=int(row["step"])
                key={"scenario":condition,"case":name,"step":t}
                bid=int(row["best_id"])
                best_in_goal=terms[j,bid,-1,0]<row_float(row,"nominal_end_mm")*.001
                feasible=(~invalid[j])&(~below[j])
                vals=terms[j,:,-1,0]
                mean_start=(p[j]-np.min(scores[j]))
                distribution.append(dict(**key,prior_minus_best=mean_start,cheaper=int((scores[j]<p[j]).sum()),
                    cheaper_nonpenetrating=int(((scores[j]<p[j]) & feasible).sum()),
                    lower_mse=int((candidate_mse[j,:,-1]<plain_mse[j,-1]).sum()),
                    cheapest_better_distance=bool(best_in_goal),
                    cheapest_better_mse=bool(candidate_mse[j,bid,-1]<plain_mse[j,-1]),
                    weight_below_table=contact_weight[j],num_below_table=below[j].sum(),
                    num_candidates=len(w[j]),num_accepted=int((~invalid[j]).sum()),
                    ess=1/(w[j]@w[j]),largest_weight=w[j].max(),
                    min_tip_z_mm=tip[j,:,:,2].min()*1000,retried=attempts[j].sum(),
                    retry_twice=int(row.get("larger",0)),released_steps=int((~masks[j]).sum()),
                    finite_horizon_end=int(np.isfinite(vals).sum()),
                    worst_predicted_abs_z_mm=float(np.max(np.abs(ab[j,:,:,:,2]))*1000)))
            late=rows(d/"late.csv")
            for item in late[-5:]:
                step=int(item["step"])
                k=step-28
                end=step+4
                info=rows(d/"states.csv")[end]
                stages.append(dict(scenario=condition,case=name,step=step,horizon_end=end,
                     released_controls=item["open_steps"],nominal_mm=item["nominal_end_mm"],
                     blended_mm=item["mixed_end_mm"],actually_reached_mm=float(info["corner_cm"])*10,
                     actual_mse=info["cloth_cm2"],nominal_mse=item["nominal_mse"],
                     blended_mse=item["mixed_mse"],final_mppi_mse=r["cloth_cm2"],
                     final_rule_mse=direct["cloth_cm2"],nominal_cost=item["nominal_cost"],
                     mixed_cost=item["mixed_cost"],cheaper_candidates=(scores[k]<p[k]).sum()))
            if condition=="push":
                for controller in ["direct","mppi"]:
                    route=folder/controller
                    rec=load(route/"result.json")
                    push=rec["push"]
                    for state in rows(route/"states.csv"):
                        t=int(state["tick"])
                        if t<175:
                            continue
                        paired.append(dict(case=name,mode=controller,tick=t,step=t//5,
                              since_end=(t-190)//5,A_B_cm=state["corner_cm"],
                              relative_to_pre_cm=float(state["corner_cm"])-push["pre_cm"],
                              current_mse=state["cloth_cm2"],motion=push["recovery"],
                              recovery_delay=push["steps"]))
    write(root/"predictions.csv",stages)
    write(root/"candidate_stats.csv",distribution)
    write(root/"recovery.csv",paired)


def row_float(row,key):
    return float(row[key])


if __name__=="__main__":
    examine(Path(sys.argv[1]))
