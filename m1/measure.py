"""Parent-process whole-card NVML sampling, excluding offline drawing."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
import pynvml as nv

out = Path(sys.argv[1])
nv.nvmlInit()
gpu = nv.nvmlDeviceGetHandleByIndex(0)
if nv.nvmlDeviceGetCount() != 1:
    raise RuntimeError("Select the single GPU used by M0")
samples = []
cmd = [sys.executable, "-u", str(Path(__file__).with_name("simulate.py")), str(out)]
start = datetime.now(timezone.utc).isoformat()
t0 = time.monotonic()


def sample():
    info = nv.nvmlDeviceGetMemoryInfo(gpu, version=nv.nvmlMemory_v2)
    samples.append((time.monotonic()-t0, info.used, info.reserved, int((out/"sampling").exists())))


sample()
with (out/"simulation.log").open("x") as log:
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    while proc.poll() is None:
        sample()
        time.sleep(.005)
    sample()
with (out/"nvml.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["elapsed_s","used_bytes","reserved_bytes","timed_group"])
    w.writerows(samples)
timed = [r[1] for r in samples if r[3]]
record = dict(gpu=nv.nvmlDeviceGetName(gpu), driver=nv.nvmlSystemGetDriverVersion(),
              scope="NVML v2 used, all processes, excludes driver reserved, includes source",
              start_utc=start, command=cmd, cwd=str(Path.cwd()), exit=proc.returncode,
              sample_target_ms=5, samples=len(samples), timed_samples=len(timed),
              max_interval_ms=max(b[0]-a[0] for a,b in zip(samples,samples[1:]))*1000,
              baseline_MiB=samples[0][1]/2**20, peak_MiB=max(r[1] for r in samples)/2**20,
              timed_peak_MiB=max(timed,default=0)/2**20, process_s=samples[-1][0])
nv.nvmlShutdown()
(out/"process.json").write_text(json.dumps(record, indent=2)+"\n")
print((out/"simulation.log").read_text(), flush=True)
print(record)
sys.exit(proc.returncode or int(not timed))
