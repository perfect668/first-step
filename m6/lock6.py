"""Hash prior source, geometry and the complete online controller before collecting pairs."""
import json
import hashlib
from pathlib import Path
import subprocess
import sys
import time

M = Path(__file__).resolve().parent
ROOT = M.parent
PARENT = '6b027b0bcf00e0f098be92989ccf3934863cd8ec'
ONLINE = ('base.json','m6.json','worlds.py','paths.py','cost6.py','roll6.py','planner6.py',
          'run6.py','validate6.py','smoke.py','reset6.py','reset_cases.npz',
          'reorder6.py','lock6.py','paired.py','prepare.sh','baseline.sh')


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def keep(p,obj):
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def check(base,manifest):
    files = read(manifest)
    for name,value in files.items():
        assert sha(base/name)==value,name
    return len(files)


def version(path):
    return subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()


def snapshot():
    cfg = read(ROOT/'m4/config.json')
    params = read(M/'m6.json')
    assert params['parent']==PARENT and params['scenario_seed']==cfg['seed']
    assert params['K']%params['batch']==0 and params['H']==5 and params['temperature']>0
    care = Path(cfg['care_root'])
    enjade = ROOT.parent/'enjade'
    assert version(enjade)=='8d4b3c334b4d2cdac0c2012a9de39143db673485'
    subprocess.run(['git','-C',str(enjade),'diff','--quiet','HEAD','--'],check=True)
    assert version(care)==cfg['care_commit']
    base = check(ROOT,M/'base.json')
    assets = check(care,ROOT/'m4/evidence/assets.json')
    return dict(parent=PARENT,files=base,assets=assets,enjade=version(enjade),care=version(care),
                params=params,hashes={k:sha(M/k) for k in ONLINE})


def freeze(out):
    record = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),run=str(out),**snapshot())
    assert not (out/'lock.json').exists()
    source = out/'source'
    source.mkdir()
    for name,value in record['hashes'].items():
        (source/name).write_bytes((M/name).read_bytes())
        assert sha(source/name)==value
    keep(out/'lock.json',record)
    print('FROZEN',record['utc'],out,record['files'],record['assets'],flush=True)


def verify(out):
    expected = read(out/'lock.json')
    for key,value in snapshot().items():
        assert expected[key]==value,key
    print('LOCK OK',out,flush=True)


if __name__=='__main__':
    (verify if '--check' in sys.argv else freeze)(Path(sys.argv[1]))
