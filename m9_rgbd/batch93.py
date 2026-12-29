"""One finite list. An episode is executed once, even if the M5 result is false.
An interrupted attempt is logged separately. Restarting uses these same IDs only.
"""
import sys,os,time,subprocess,shutil
from pathlib import Path
from common9 import Z,read,sha,dump,table,utc,SENSOR
from freeze93 import F,validate,D
from online93 import run
from resources93 import monitor
from queue9 import atomic,lock
from paired93 import quartet
from evaluate93 import GROUPS,score

root=Z/'formal'
def trial(sid,g):
    f=validate(True)
    s=next(x for x in f['records'] if x['id']==sid)
    p=root/sid/g
    assert g in GROUPS and not (p/'complete.json').exists()
    run(p,s,g,sha(F))

def done(p,h):
    if not (p/'complete.json').exists():return False
    d=read(p/'complete.json')
    assert d['seal']==h and d['result']==read(p/'result.json')
    for k,v in d['files'].items():assert sha(p/k)==v,(p,k)
    return True

def next_attempt(s,g,h):
    sid=s['id']
    p=root/sid/g
    base=Z/'attempts'/sid/g
    base.mkdir(parents=True,exist_ok=True)
    idx=len(list(base.glob('try_*')))
    directory=base/f'try_{idx:02d}'
    directory.mkdir()
    if p.is_dir() and not (p/'executed.json').exists():
        # No terminal response was persisted. Keep the partial output intact.
        assert not (p/'complete.json').exists() and not p.is_symlink()
        assert p.resolve().parent.parent==root.resolve()
        p.rename(directory/'interrupted')
    if (p/'executed.json').exists():
        assert read(p/'executed.json')['seal']==h and (p/'raw.npz').is_file()
    resume=(p/'executed.json').exists()
    mark=dict(id=sid,group=g,attempt=idx,start=utc(),recovered=resume,seal=h,
              partial=(directory/'interrupted').exists(),outcome='running')
    atomic(directory/'attempt.json',mark)
    cmd=[sys.executable,'-Bu',str(Path(__file__).resolve()),'trial',sid,g]
    with (directory/'log.txt').open('w') as output:
        sub=[sys.executable,'-Bu',str(D/'batch93.py'),'measure',str(directory/'resources.json'),*cmd]
        rc=subprocess.call(sub,stdout=output,stderr=subprocess.STDOUT)
    mark.update(end=utc(),rc=rc,outcome='complete' if done(p,h) else 'technical')
    atomic(directory/'attempt.json',mark)
    if mark['outcome']!='complete':
        print('TECHNICAL STOP',sid,g,directory,flush=True)
        print((directory/'log.txt').read_text(errors='replace')[-1700:],flush=True)
        raise RuntimeError('incomplete execution; inspect the attempt, resume with the same seal')
    return idx

def execute():
    with lock(Z/'sim.lock'), lock(Z/'batch93.lock'):
        f=validate()
        h=sha(F)
        assert SENSOR.is_socket()
        eye=read(Z/'eye.json')
        assert all(eye[k]==v for k,v in f['eye'].items())
        assert len(f['records'])==20
        root.mkdir(exist_ok=True)
        assert all(p.name in {s['id'] for s in f['records']} for p in root.iterdir())
        progress=[]
        for s in f['records']:
            sid=s['id']
            for g in GROUPS:
                p=root/sid/g
                if not done(p,h):
                    if shutil.disk_usage(Z).free<5*2**30:raise RuntimeError('reserve archival room, resume after capacity check')
                    atomic(Z/'progress.json',dict(utc=utc(),n=len(progress),current=[sid,g],seal=h))
                    print('RUN',len(progress)+1,sid,g,utc(),flush=True)
                    next_attempt(s,g,h)
                r,_=score(p)
                progress.append(r)
                table(Z/'episodes_live.csv',progress)
                print('SCORED',len(progress),sid,g,r['primary'],r['strict'],r['passed'],r['first_failure'],
                       round(r['wall_s'],2),flush=True)
            data=quartet(root,s,h,False)
            dump(Z/'attempts'/sid/'pairs.json',data)
            print('PAIR CHECK',sid,data[-1]['through_tick'],flush=True)
        assert len(progress)==80
        validate()
        atomic(Z/'progress.json',dict(utc=utc(),n=len(progress),current=None,seal=h))
        print('FINISHED',len(progress),'all checks',utc(),flush=True)
if __name__=='__main__':
    arg=sys.argv[1:]
    if not arg:execute()
    elif arg[0]=='trial':trial(*arg[1:])
    elif arg[0]=='measure':raise SystemExit(monitor(Path(arg[1]),arg[2:]))
    else:raise ValueError(arg)
