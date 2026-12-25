"""Curate M3 review artifacts without distributing raw robot meshes or large trajectories."""
from pathlib import Path
import shutil
import argparse
import hashlib
import numpy as np
from tables import load,rows,write,summary
from maths import TERMS


def collect(src,dst,files):
    dst.mkdir(parents=True,exist_ok=True)
    for f in files:
        if (src/f).is_file():
            shutil.copyfile(src/f,dst/f)


def detailed_sample(folder,source,step):
    d=rows(source/"decisions.csv")
    idx=next((i for i,r in enumerate(d) if int(r["step"])==step),None)
    if idx is None:
        return
    z=np.load(source/"candidates.npz")
    a={k:z[k][idx] for k in z.files}
    np.savez_compressed(folder/f"step{step}.npz",**a)
    csv=[]
    for i in range(len(a["cost"])):
        for h in range(5):
            r=dict(route=i,horizon_step=h+1,can_perturb=int(a["mask"][h]),
                   release=int(a["release"][h]),retry_code=int(a["retried"][i]),
                   error=int(a["errors"][i]),first_failure_tick=int(a["failed_at"][i]))
            for label,xyz in [("nominal",a["nominal"][h]),("noise",a["noise"][i,h]),
                   ("delta",a["delta"][i,h]),("tip",a["tip"][i,h]),("A",a["ab"][i,h,0]),
                   ("B",a["ab"][i,h,1]),("mixed",a["mixed"][h]),("sent_first",a["sent"])]:
                r.update({label+"_"+axis:val for axis,val in zip("xyz",xyz)})
            r.update({"cost_"+term:val for term,val in zip(TERMS,a["terms"][i,h])})
            r.update(total=a["cost"][i],weight=a["weight"][i],mse_eval_cm2=a["mse"][i,h])
            csv.append(r)
    write(folder/f"step{step}.csv",csv)


def export(root,dest,v1,v2):
    dest.mkdir(exist_ok=False,parents=True)
    files=["config.json","rule.json","scene.json","environment.txt","suite.log","inputs.json",
           "results.csv","paired.csv","candidate_stats.csv","predictions.csv","recovery.csv","matched.csv","horizon.csv","extra_retry.csv","timing.csv","groups.csv","diagnostics.csv","history.csv","verify.log"]
    collect(root,dest,files)
    if v1:
        early=dest/"first_run"
        early.mkdir()
        summary(v1,early)
        collect(v1,early,["config.json","inputs.json","suite.log"])
        for mode in ["normal","push"]:
            for c,_,_ in load(v1/"rule.json")["cases"]:
                f=Path(mode)/c/"mppi"
                collect(v1/f,early/f,["result.json","failure.log"])
    if v2:
        early=dest/"second_run"
        collect(v2,early,files)
        for rel in ["normal/x_minus/mppi/result.json","normal/x_minus/mppi/decisions.csv"]:
            collect((v2/rel).parent,(early/rel).parent,[Path(rel).name])
    for n in ["tests","control_check","bench_64","bench_128","bench_256"]:
        collect(root/n,dest/n,["baseline.json","checks.json","sample.npz","process.json","benchmark.csv","stdout.log"])
    for r in rows(root/"results.csv"):
        n=Path(r["scenario"])/r["case"]/r["mode"]
        collect(root/n,dest/n,["result.json","actions.csv","states.csv","process.json","decisions.csv",
                              "baseline.json","windows.csv","failure.log","late.csv"])
        if r["case"]=="standard" and r["mode"]=="mppi":
            for k in (36,113):
                detailed_sample(dest/n,root/n,k)
    collect(root/"media",dest/"media",[f.name for f in (root/"media").iterdir()
                          if f.suffix in (".mp4",".png",".json",".sha256")])
    with (dest/"raw.sha256").open("w") as out:
        for p in sorted(root.glob("*/*/*/*")):
            if p.name in ("trajectory.npz","candidates.npz","memory.csv","physics.csv"):
                out.write(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+str(p.relative_to(root))+"\n")
    print("Review set",dest)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("dest",type=Path)
    ap.add_argument("--v1",type=Path)
    ap.add_argument("--v2",type=Path)
    args=ap.parse_args()
    export(args.root,args.dest,args.v1,args.v2)
