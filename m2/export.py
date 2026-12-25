"""Build the review folder. Large arrays stay on the GPU server."""
from pathlib import Path
import argparse
import csv
from hashlib import sha256
import json
import shutil


def copy(src, dst, names):
    dst.mkdir(parents=True,exist_ok=True)
    for name in names:
        if (src/name).is_file():
            shutil.copyfile(src/name,dst/name)


def archive_pilots(src,dst):
    entries=[]
    for i in range(1,12):
        trial=src/f"p{i}"
        cfg=json.loads((trial/"config.json").read_text())
        r=json.loads((trial/"standard/result.json").read_text())
        entries.append(dict(pilot=i,version=cfg["version"],height_m=cfg["arc_height_m"],
              release_m=cfg["release_height_m"],arc_steps=cfg["steps"]["arc"],
              ticks=r["ticks"],phase=r["failure_phase"],outcome="passed" if r["success"] else
              ("ik_not_converged" if "unreachable" in r["failure"] else r["failure"]),
              final_cm=r["final_cm"],cloth_cm2=r["cloth_cm2"]))
        copy(trial,dst/f"p{i}",["config.json"])
        copy(trial/"standard",dst/f"p{i}",["result.json","failure.log"])
        if i in (1,3):
            copy(trial/"standard",dst/f"p{i}",["movie.json","pilot.mp4","states.csv","actions.csv"])
    with (dst/"pilots.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(entries[0]))
        w.writeheader()
        w.writerows(entries)


def export(src, dest, pilot_root):
    dest.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((src/"config.json").read_text())
    copy(src,dest,["environment.txt","config.json","scene.json","limits.json","score_test.json",
         "inputs.sha256","simulation.log","verify.log","recheck.json","results.csv","events.csv",
         "pairs.csv","alignment.csv","errors.png","alignment.png"])
    for name,_,_ in cfg["cases"]:
        folder=src/name
        copy(folder,dest/name,["result.json","failure.log","physics.csv","states.csv","actions.csv",
             "windows.csv","passive.csv","movie.json","fold.mp4"])
        if name=="standard":
            last=json.loads((folder/"result.json").read_text())["ticks"]
            copy(folder,dest/name,[f"fold_{last}.png"])
    manifest={str(p.relative_to(src)):sha256(p.read_bytes()).hexdigest()
              for p in sorted(src.rglob("*.npz"))}
    (dest/"raw.sha256").write_text("".join(f"{h}  {p}\n" for p,h in manifest.items()))
    if pilot_root is not None:
        archive_pilots(pilot_root,dest/"pilots")
    print("Review directory",dest)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("dest",type=Path)
    ap.add_argument("--pilots",type=Path)
    a=ap.parse_args()
    export(a.root,a.dest,a.pilots)
