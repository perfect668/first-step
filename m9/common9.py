"""M9 constants. No evaluation data is read on import."""
import os, hashlib, csv
from datetime import datetime, timezone
from pathlib import Path
from common7 import BASE, read, sha, dump, load, table, digest, STAGES, PROTECT, LENGTHS

N=BASE/'m9'
M,E=BASE/'m7',BASE/'m8'
Z,R,O,RGBD=(Path(os.environ[k]).resolve() for k in ('Z','R','O','RGBD'))
SENSOR=Z/'eye.sock'
TOP='kinect_top_rgb'
PARENT='20140287db2a726bb358f7056941cea6b1c0109b'
POLICY=M/'models/online.npz'
FILES=dict(weights=R/'weights/visual.pt',dino=R/'weights/dinov2_vits14_pretrain.pth',
           policy=POLICY,calibration=R/'calibration.json')
DEVELOPMENT=('tr00','ab01','ab02','ab05')
ARMS='ABCD'  # M9 codes only
TESTS=('normal','disturb')
KEYS=[f'm9_{i:02d}' for i in range(20)]

def hashes():
    ref=read(E/'evidence/freeze.json')
    got={k:sha(p) for k,p in FILES.items()}
    assert all(ref[k]==v for k,v in got.items())
    return got

def utc():return datetime.now(timezone.utc).isoformat()
def array_sha(a):return hashlib.sha256(memoryview(a).cast('B')).hexdigest()

def rows(path):
    with Path(path).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))

def nominal():
    from simulation import config, grid
    c=config()
    b=c['blanket']
    mesh=grid(b['center'],b['size'],b['count'])
    assert len(mesh['faces'])==3600 and len(mesh['rest'])==1891
    return c,mesh
