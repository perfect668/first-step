"""Isolated simulation processes with whole-card NVML sampling, before rendering."""
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import time
import pynvml as nv

BASE=Path(__file__).resolve().parent
source=BASE.parent
out=Path(sys.argv[1]).resolve()
plan=json.loads((BASE/"config.json").read_text())
cfg=json.loads((source/"m2/config.json").read_text())
nv.nvmlInit()
gpu=nv.nvmlDeviceGetHandleByIndex(0)
assert nv.nvmlDeviceGetCount()==1


def save(p,data):
    p.write_text(json.dumps(data,indent=2)+"\n")


def launch(name,mode,index=0,push=False,k=32):
    dest=out/name
    dest.mkdir(parents=True,exist_ok=False)
    cmd=[sys.executable,"-u",str(BASE/"episode.py"),str(dest),"--mode",mode,
         "--case",str(index),"--k",str(k)]
    if push:
        cmd.append("--push")
    samples=[]
    stamp=datetime.now(timezone.utc).isoformat()
    t0=time.monotonic()

    def sample():
        info=nv.nvmlDeviceGetMemoryInfo(gpu,version=nv.nvmlMemory_v2)
        samples.append((time.monotonic()-t0,info.used,info.reserved))
    sample()
    with (dest/"stdout.log").open("w") as log:
        proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
        while proc.poll() is None:
            sample()
            time.sleep(.005)
        sample()
    with (dest/"memory.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["elapsed_s","used_bytes","reserved_bytes"])
        w.writerows(samples)
    rec=dict(gpu=nv.nvmlDeviceGetName(gpu),driver=nv.nvmlSystemGetDriverVersion(),
          scope="NVML v2 used, entire card, 5ms target, excludes reserved, no rendering",
          started=stamp,samples=len(samples),elapsed_s=samples[-1][0],exit=proc.returncode,
          max_gap_ms=max(b[0]-a[0] for a,b in zip(samples,samples[1:]))*1000,
          baseline_MiB=samples[0][1]/2**20,peak_MiB=max(x[1] for x in samples)/2**20)
    save(dest/"process.json",rec)
    print(name,round(rec["elapsed_s"],2),rec["peak_MiB"],(dest/"stdout.log").read_text().splitlines()[0][:180],flush=True)
    if proc.returncode:
        print((dest/"stdout.log").read_text()[-1300:])
        raise RuntimeError(name)


def main():
    deps=[BASE/n for n in ["config.json","episode.py","planner.py","maths.py","execution.py","suite.py"]]
    deps.extend(source/n for n in ["m1/h1.py","m1/scene.json","m1/cloth.py","m2/fold.py",
                "m2/rule.py","m2/score.py","m2/config.json","m2/evidence/raw.sha256"])
    hashes={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in deps}
    save(out/"inputs.json",hashes)
    for p,name in [(BASE/"config.json","config.json"),(source/"m2/config.json","rule.json"),
                   (source/"m1/scene.json","scene.json")]:
        shutil.copyfile(p,out/name)
    launch("control_check","direct")
    launch("tests","check")
    for i,(name,_,_) in enumerate(cfg["cases"]):
        for scenario in ["normal","push"]:
            for mode in ["direct","mppi"]:
                launch(f"{scenario}/{name}/{mode}",mode,i,scenario=="push",plan["K"])
    for k in plan["bench_K"]:
        launch(f"bench_{k}","bench",k=k)
    for p in deps:
        assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes[str(p.relative_to(source))]
    print("20 episodes and three single-decision benchmarks finished",flush=True)


if __name__=="__main__":
    try:
        main()
    finally:
        nv.nvmlShutdown()
