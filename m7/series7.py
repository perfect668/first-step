"""Episode-level dispatcher. Fresh process, fresh drop. One GPU job at a time."""
from pathlib import Path
import subprocess
import time,sys,os
import numpy as np
from common7 import HERE,read,dump,sha,root,scenes,spec,teacher,table,STAGES
from lock7 import verify,now


def execute(key,group,dest,model=None,keep=False):
    cond = dict(scene=spec(key),group=group,model_sha256=None if model is None else sha(model))
    log = dest.parent/(dest.name+'.log')
    marker = dest/'complete.json'
    if marker.is_file():
        assert read(marker)['condition']==cond and read(marker)['result']==read(dest/'result.json')
        print('previous',key,group,flush=True)
        return read(marker)
    assert not dest.exists(),f'Preserve incomplete attempts separately: {dest}'
    args = [sys.executable,'-Bu',str(HERE/'run7.py'),key,group,str(dest)]
    if model is not None:
        args += ['--model',str(model)]
    if keep:
        args.append('--raw')
    dest.parent.mkdir(parents=True,exist_ok=True)
    begin,t0 = now(),time.perf_counter()
    print('START',begin,key,group,dest,flush=True)
    with log.open('x') as output:
        result = subprocess.run(args,stdout=output,stderr=subprocess.STDOUT)
    if result.returncode:
        print(log.read_text()[-2000:],flush=True)
        raise RuntimeError((dest,result.returncode))
    assert all(read(dest/'condition.json')[k]==v for k,v in cond.items())
    states = read(dest/'states.json')
    rec = dict(condition=cond,start=begin,end=now(),elapsed_s=time.perf_counter()-t0,
               result=read(dest/'result.json'),samples=read(dest/'record.json')['samples'],
               initial=read(dest/'initial.json'),log_hash=sha(log))
    dump(marker,rec)
    print('DONE',key,group,rec['samples'],rec['result']['passed'],
          [round(100*r['target']['fraction'],2) for r in states.values()],
          rec['result']['reasons'],round(rec['elapsed_s'],2),flush=True)
    return rec


def check_pilot(o):
    first = o/'teacher/tr00'
    d = read(first/'record.json')
    assert d['samples']==205 and d['command_fk_max_m']<1e-7
    from common7 import BASE
    assert d['source']==read(BASE/'m5/evidence/raw_sha256.json')['main/raw.npz']
    probe = o/'pilot/direct'
    assert read(first/'initial.json')==read(probe/'initial.json')
    assert read(probe/'record.json')['samples']>=129
    assert read(probe/'condition.json')['model_sha256']==sha(o/'training/pilot/step4000.npz')
    print('Pilot',read(probe/'result.json'),flush=True)


def collect(o):
    check_pilot(o)
    items = scenes()
    train = [v['id'] for v in items if v['split']=='train']
    valid = [v['id'] for v in items if v['split']=='validation']
    reserve = [v['id'] for v in items if v['split']=='train_reserve']
    for key in train+valid:
        if key!='tr00':
            execute(key,'A',teacher(key))
    count = lambda:sum(read(teacher(k)/'result.json')['passed'] for k in train)
    for i in range(0,len(reserve),8):
        if count()>=12:
            break
        print('SUPPLEMENT',count(),i,flush=True)
        for key in reserve[i:i+8]:
            execute(key,'A',teacher(key))
            train.append(key)
    keys = train+valid
    data = {k:read(teacher(k)/'initial.json') for k in keys}
    assert len({d['q'] for d in data.values()})==len(keys)
    assert len({d['topology'] for d in data.values()})==1
    assert len({d['static'] for d in data.values()})==1
    dump(o/'dataset.json',dict(train=train,validation=valid,passes=count(),initial=data,utc=now()))
    print('DEMONSTRATIONS_READY',len(train),count(),len(valid),flush=True)


def imitate(o,name,model):
    assert model.is_file()
    cases = read(o/'dataset.json')['train']
    rec = []
    for key in cases:
        m = execute(key,'D',o/'imitation'/name/key,model)
        assert m['initial']==read(teacher(key)/'initial.json')
        rec.append(m)
    dump(o/'imitation'/name/'runs.json',rec)
    print('IMITATION_READY',name,flush=True)


def validation(o,name,model):
    cases = read(o/'dataset.json')['validation']
    rec = []
    for key in cases:
        m = execute(key,'B',o/'validation'/name/key,model)
        assert m['initial']==read(teacher(key)/'initial.json')
        rec.append(m)
    dump(o/'validation'/name/'runs.json',rec)
    print('VALIDATION_READY',name,flush=True)


if __name__=='__main__':
    o = root()
    verify(o)
    op = sys.argv[1]
    if op=='collect':
        collect(o)
    elif op=='imitate':
        imitate(o,sys.argv[2],Path(sys.argv[3]))
    elif op=='validate':
        validation(o,sys.argv[2],Path(sys.argv[3]))
    else:
        raise ValueError(op)
