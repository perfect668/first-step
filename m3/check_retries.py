"""Post-hoc only: revisit any candidate invalid in the full run. Never change its saved action."""
import sys
from pathlib import Path
import numpy as np
from planner import Planner
from tables import load, rows, write
from cloth import Grip, mesh
from score import pairs
from rule import Observation,State,Action
from maths import mix,score


def main(root):
    cfg,rule,scene=[load(root/f"{x}.json") for x in ("config","rule","scene")]
    _,faces,mirror=mesh(scene)
    result=[]
    for case in sorted(root.glob("*/*/mppi")):
        with np.load(case/"candidates.npz") as file:
            if not np.any(file["errors"]):
                continue
            data=dict(file)
        g=load(case/"result.json")["events"]["grasp"]
        inp=rows(case/"actions.csv")
        src=dict(np.load(case/"trajectory.npz"))
        p=Planner(src["q"][0],faces,pairs(mirror),scene,rule,
                  dict(cfg,retry_capacity=524288,retry_cache=2097152),2)
        for idx in np.where(data["errors"].any(1))[0]:
            step=int(idx+28)
            t=(step-1)*5
            e=inp[step-1]
            stage=State(e["stage"],int(e["elapsed"]),*[float(e[k]) for k in ("yaw_pick","yaw_drop","z_pick")])
            hand=Grip(src["T"][t].copy(),src["gap_m"][t],np.array(g["ids"]),np.array(g["local_m"]))
            obs=Observation(src["q"][t],hand.T,hand.width,src["joint"][t],hand.ids,hand.local)
            # Use the saved orientations, widths and releases. Replanning would
            # alter the very sequence under examination.
            cmds=[Action(data["nominal"][idx,j],data["dyaw"][idx,j],
                         data["gap"][idx,j],"release" if data["release"][idx,j] else "",
                         "replay",stage) for j in range(5)]
            bad=data["errors"][idx].copy()
            terms=data["terms"][idx].copy()
            for i in np.flatnonzero(bad):
                err,ab,mse=p.retry_candidate(obs.points,hand,cmds,data["delta"][idx,i])
                bad[i]=err
                if not err:
                    terms[i]=score(np.array(ab)[None],data["tip"][idx,i][None],
                        data["delta"][idx,i][None],data["nomtip"][idx,:,2],cfg)[0]
                c,w,m=mix(terms,data["delta"][idx],cfg["temperature"],bad!=0)
                result.append(dict(scenario=case.parent.parent.name,case=case.parent.name,step=step,route=int(i),
                     initial_error=data["retried"][idx,i],retry_error=data["errors"][idx,i],
                     diagnostic_error=err,diagnostic_weight=w[i],delta_mm=np.linalg.norm(
                         m[0]-data["mixed"][idx,0])*1000))
                print(result[-1],flush=True)
    write(root/"extra_retry.csv",result)


if __name__=="__main__":
    main(Path(sys.argv[1]))
