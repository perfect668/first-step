"""Run the trials in fresh processes and sample device memory outside them."""
import sys
from pathlib import Path
import time
import json
import shutil
import subprocess
import numpy as np
import pynvml as nv
from assess import save,write

here=Path(__file__).resolve().parent
out=Path(sys.argv[1]).resolve()
shutil.copyfile(here/'config.json',out/'config.json')
nv.nvmlInit()
assert nv.nvmlDeviceGetCount()==1
card=nv.nvmlDeviceGetHandleByIndex(0)
def trial(job):
    cmd=[sys.executable,"-u",str(here/"run_case.py"),str(out),job]
    mem=[]
    begin=time.monotonic()
    def sample():
        val=nv.nvmlDeviceGetMemoryInfo(card,version=nv.nvmlMemory_v2)
        mem.append(dict(s=time.monotonic()-begin,used_MiB=val.used/2**20,reserved_MiB=val.reserved/2**20))
    sample()
    with (out/(job+".log")).open("w") as f:
        p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
        while p.poll() is None:
            sample()
            time.sleep(.005)
    sample()
    print((out/(job+".log")).read_text()[-1300:],flush=True)
    if p.returncode:
        raise RuntimeError(job)
    write(out/(job+"_nvml.csv"),mem)
    return dict(name=job,elapsed_s=mem[-1]['s'],baseline_MiB=mem[0]['used_MiB'],
            peak_MiB=max(m['used_MiB'] for m in mem),samples=len(mem),
            max_gap_ms=float(1000*np.diff([m['s'] for m in mem]).max()))

try:
    jobs=['on','off','reset1','reset2','reset3','speed1','speed4']
    recs=[trial(j) for j in jobs]
    write(out/"memory.csv",recs)
    write(out/"resets.csv",[json.loads((out/(j+".json")).read_text()) for j in jobs if j.startswith("reset")])
    import csv
    stats=[]
    for r in recs[-2:]:
        job=r["name"]
        data=list(csv.DictReader((out/(job+".csv")).open()))
        for k in [1,25]:
            values=[float(x["ms"]) for x in data if int(x["steps"])==k]
            stats.append(dict(worlds=job[-1],steps=k,count=len(values),median_ms=np.median(values),
                      p95_ms=np.percentile(values,95),peak_MiB=r['peak_MiB'],baseline_MiB=r['baseline_MiB']))
    write(out/"timing.csv",stats)
finally:
    nv.nvmlShutdown()
