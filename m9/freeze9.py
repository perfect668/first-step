"""Release gate: old fixtures -> immutable run definition -> held-out trials."""
from pathlib import Path
import os,sys,subprocess
import numpy as np
from common9 import *
from queue9 import atomic,DRAIN,lock
from time import time

RUNFILES=tuple('env9.sh protocol9.json common9.py camera9.py eye9.py condition9.py separate9.cc control9.py body9.py accelerator9.py planner9.py trial9.py'.split())
DEVCODE='probe9.py windows9.py compare9.py diagnostic9.py hidden9.py'.split()
GATE=Z/'freeze.json'

def files():
    names={str(p.relative_to(BASE)):sha(p) for folder in ('m1','m4','m5','m6','m7')
           for p in sorted((BASE/folder).iterdir())
           if p.is_file() and p.suffix in ('.py','.cc','.json','.sh')}
    for p in [E/n for n in ['env8.sh','input8.py','infer8.py','model8.py','evidence/freeze.json']]+[
             M/'config/cameras.json',*[N/name for name in RUNFILES]]:
        names[str(p.relative_to(BASE))]=sha(p)
    return names

def split():
    from common7 import spec
    try:spec('m9_00')
    except ValueError as e:assert 'Reserved' in str(e)
    else:raise AssertionError('do not bypass M7 split gate')
    r=[x for x in read(M/'split.json')['scenes'] if x['split']=='reserve_M9']
    assert [x['id'] for x in r]==KEYS and len(set(x['seed'] for x in r))==len(KEYS)
    return r

def prefix(p):
    from clock7 import unpack
    m=load(p/'motion.npz')
    f=load(p/'frames.npz')
    ts=read(p/'timing.json')
    j=(ts[0]['tick'] if ts else m['tick'][-1])-1440
    assert j%5==0 and j>=0
    q=unpack(p/'q120.zst')[:j+1]
    np.testing.assert_array_equal(q[::5],f['q'][:j//5+1])
    out=digest(q,f['v'][:j//5+1],*(m[k][:j+1] for k in ('tick','j','gap','tip','count','ids','goal')))
    return dict(hash=out,last=int(j+1440),network=bool(ts))

def checks():
    dev=Z/'dev'
    old=dev/'old'
    x=rows(old/'same_tick.csv')
    assert len(x)==22 and all(r['rgb']==r['full_rgb'] for r in x)
    assert len([r for r in x if r['action_mm']])>=4
    win=read(old/'checks.json')
    assert win['windows']==8 and win['missed_gt']==5 and win['earlier_20']==1
    samples={}
    for name in ('fold','held','pull','spread'):
        item={mode:read(dev/'probes'/(name+'-'+mode)/'check.json') for mode in ('truth','raw','conditioned')}
        assert item['raw']['errors'] and not item['truth']['errors'] and not item['conditioned']['errors']
        final=item['conditioned']['samples'][-1]
        assert final['completed']==25 and final['pin_mm']<.002
        samples[name]=dict(raw_code=item['raw']['errors'][0]['error'],
                     correction_mm=item['conditioned']['conditioning']['mean_mm'],drift5_mm=final['mean_mm'])
    paired=read(dev/'positive/paired.json')
    assert len(paired)==2 and paired[0]['through_2130']==paired[1]['through_2130']
    assert paired[0]['sensor_ticks']==paired[1]['sensor_ticks']==[2130,2135,2140,2145]
    assert paired[1]['swap'] and len(paired[1]['input'])==3
    counter=read(dev/'positive/hidden.json')
    assert [r['group'] for r in counter]==['C','D'] and all(t['passed'] for t in counter)
    starts={}
    for k in DEVELOPMENT:
        p=dev/'first/normal'/k
        groups='CDAB' if k=='ab02' else 'CD'
        starts[k]={}
        for g in groups:
            meta=read(p/g/'complete.json')
            before=prefix(p/g)
            starts[k][g]=dict(through_first_query=before,receipt=sha(p/g/'complete.json'),
                         result=meta['result'],wall_s=meta['wall_s'])
        for a,b in zip(groups[::2],groups[1::2]):
            assert starts[k][a]['through_first_query']==starts[k][b]['through_first_query']
    p=dev/'first/disturb/ab02/A'
    data=read(p/'push.json')
    assert data['complete'] and len(data['trace'])==30 and data['trace'][-1]['stroke']==.05
    assert read(p/'initial.json')==read(dev/'first/normal/ab02/A/initial.json')
    refs=[old/n for n in ['same_tick.csv','windows.csv','checks.csv','checks.json']]
    refs+=[dev/'positive'/n for n in ['paired.json','hidden.json']]
    refs+=sorted((dev/'probes').glob('*/check.json'))
    return dict(shots=len(x),windows=win,zero_motion=samples,old=starts,
                push_ab02=sha(p/'complete.json'),diagnostics={str(p.relative_to(dev)):sha(p) for p in refs})

def libraries():
    lib=Path(os.environ['M5_LIB'])
    return {p.name:sha(p) for p in [lib/'depth.so',lib/'intersect.so',lib/'vertical.so',Z/'lib/separate9.so']}

def freeze():
    with lock(Z/'freeze.lock'):
        if GATE.exists():return verify()
        assert time()<DRAIN
        for t in TESTS:assert not any((Z/t).glob('m9_*'))
        dev=checks()
        eye=read(Z/'eye.json')
        assert eye['source']==sha(N/'eye9.py') and eye['inference']==sha(E/'infer8.py')
        assets=hashes()
        assert assets==eye['artifacts'] and eye['batch']==1 and eye['bf16']
        meta=dict(parent=PARENT,source=files(),models=assets,parameters=read(N/'protocol9.json'),
            seeds=split(),libraries=libraries(),calibration=read(FILES['calibration']),
            old_checks=dev,development_source={name:sha(N/name) for name in DEVCODE},
            python=sys.version,torch=eye['torch'],gpu=eye['gpu'],rig_version='rig-v2',mppi=read(BASE/'m6/m6.json'),
            created=utc(),created_epoch=time())
        atomic(GATE,meta)
        print('FROZEN',GATE,sha(GATE),flush=True)
        return verify()

def verify():
    meta=read(GATE)
    assert meta['parent']==PARENT and meta['source']==files()
    assert meta['models']==hashes() and meta['libraries']==libraries()
    assert split()==meta['seeds'] and meta['parameters']==read(N/'protocol9.json')
    return sha(GATE)

if __name__=='__main__':
    print(freeze() if sys.argv[1:] == ['--seal'] else verify())
