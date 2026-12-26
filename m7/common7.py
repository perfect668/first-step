"""Shared data contracts. This module has no simulator or torch dependency."""
from pathlib import Path
import csv
import hashlib
import json
import os
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PARENT = 'd2879f3e8750e3969747d5a4b840fb361785c171'
REMOVE = ('to_knee','turn','place')
RETURN = ('spread','to_foot','drape')
STAGES = REMOVE+RETURN
LENGTHS = (38,39,52,39,36,27)
PROTECT = ('other_calf','right_thigh','left_thigh','trunk')
TOTAL = 9400


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as s:
        for chunk in iter(lambda:s.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()


def digest(*values):
    h = hashlib.sha256()
    for x in values:
        a = np.ascontiguousarray(x)
        h.update(str((a.dtype,a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def dump(p,v):
    p = Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(v,indent=2,allow_nan=False,ensure_ascii=False,
                            default=lambda x:x.tolist())+'\n',encoding='utf-8')


def load(p):
    with np.load(p,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def table(p,rows,fields=None):
    if fields is None:
        fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(p).open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def scenes():
    return read(HERE/'split.json')['scenes']


def spec(key):
    if key.startswith('m9'):
        raise ValueError('Reserved for M9')
    return next(r for r in scenes() if r['id']==key)


def root():
    return Path(os.environ['O']).resolve()


def teacher(key):
    return root()/'teacher'/key


def params():
    cfg = read(BASE/'m6/m6.json')
    assert cfg['H']==5 and cfg['batch']==4 and cfg['K']==8
    return cfg
