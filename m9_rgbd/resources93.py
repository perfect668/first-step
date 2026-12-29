"""Finite subprocess monitor. Whole-device GPU used, sampled during the command."""
import subprocess,time,shutil,sys,os
from pathlib import Path
from common9 import Z,dump,read,table
import numpy as np

def sample():
    row=subprocess.check_output(['nvidia-smi','-i','0','--format=csv,noheader,nounits',
        '--query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu'],text=True).strip().split(',')
    return dict(t=time.time(),used_MiB=int(row[0]),free_MiB=int(row[1]),util=int(row[2]),temp=int(row[3]),
                free_bytes=shutil.disk_usage(Z).free,shm_bytes=shutil.disk_usage('/dev/shm').free)
def monitor(target,cmd,cwd=None):
    assert not target.exists(),target
    target.parent.mkdir(parents=True,exist_ok=True)
    print('Start',time.time(),cmd,flush=True)
    data=[sample()]
    child=subprocess.Popen(cmd,cwd=cwd)
    failures=[]
    while child.poll() is None:
        try:child.wait(.50)
        except subprocess.TimeoutExpired:pass
        try:data.append(sample())
        except Exception as err:failures.append(str(err))
    code=child.returncode
    rec=dict(rc=code,cmd=cmd,seconds=data[-1]['t']-data[0]['t'],peak_MiB=max(v['used_MiB'] for v in data),
             start_MiB=data[0]['used_MiB'],min_bytes=min(r['free_bytes'] for r in data),sensors_failed=failures,
             start=data[0]['t'],end=data[-1]['t'],n=len(data))
    table(target.with_suffix('.csv'),data)
    dump(target,rec)
    print('End',code,round(rec['seconds'],2),rec['peak_MiB'],flush=True)
    return code
if __name__=='__main__':
    name=sys.argv[1]
    assert name.isalnum()
    raise SystemExit(monitor(Z/'dev'/name/'gpu.json',sys.argv[2:]))
