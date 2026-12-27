"""M9-only entry. Frozen placement order. One GPU worker at a time."""
import argparse,sys,subprocess,shutil,time,traceback,os,math
from pathlib import Path
from common9 import *
from queue9 import atomic,stamp,DRAIN,HALT,lock
from freeze9 import verify,freeze,GATE,files,prefix
from progress9 import update

def guard(p):
    return lock(Z/'locks'/(str(p.relative_to(Z)).replace('/','_')+'.lock'))

def same(t,key):
    root=Z/t/key
    rows={}
    initial=[]
    for g in ARMS:
        p=root/g
        if not (p/'complete.json').is_file():return
        initial.append(read(p/'initial.json'))
        rows[g]=prefix(p)
        assert read(p/'condition.json')['started_empty']
    assert all(x==initial[0] for x in initial[1:])
    if t=='disturb':assert initial[0]==read(Z/'normal'/key/'A/initial.json')
    for a,b in ('CD','AB'):assert rows[a]==rows[b],(key,a,b)
    atomic(Z/'pairs'/t/(key+'.json'),dict(key=key,test=t,initial=initial[0],pre_network=rows))

def worker(t,key,g):
    assert t in TESTS and g in ARMS and key in KEYS
    p=Z/t/key/g
    with guard(p):
        if (p/'complete.json').is_file():return
        from trial9 import finish,run
        seal=verify()
        meta=read(GATE)
        record=next(x for x in meta['seeds'] if x['id']==key)
        assert record['split']=='reserve_M9'
        if (p/'executed.json').is_file():
            assert read(p/'executed.json')['seal']==seal
            finish(p)
        else:
            # Retain previous partial bytes, never call them a physical failure.
            if p.exists():
                stash=Z/'interrupted'/t/key/(g+'-'+str(time.time_ns()))
                stash.parent.mkdir(parents=True,exist_ok=True)
                p.rename(stash)
            if time.time()>=DRAIN:raise SystemExit(75)
            run(p,record,g,t=='disturb',False,seal)

def order(t):
    # Complete missing arms of partial quartets first during a restart.
    def finished(k,g):return (Z/t/k/g/'complete.json').is_file()
    def rank(k):
        done=sum(finished(k,g) for g in ARMS)
        return (int(done==0),KEYS.index(k))
    for k in sorted(KEYS,key=rank):
        for g in 'CDAB':
            if not finished(k,g):yield k,g

def limit(g):
    import numpy as np
    v=[read(f)['wall_s'] for t in TESTS for f in (Z/t).glob('m9_*/'+g+'/complete.json')]
    return max(35,1.18*max(v)+15) if len(v)>=4 else dict(C=130,D=410,A=110,B=380)[g]

def series():
    mutex=lock(Z/'locks/dispatch.lock')
    seal=freeze()
    errors=[]
    resource=False
    t0=time.time()
    update('M9')
    for t in TESTS:
        for key,g in order(t):
            p=Z/t/key/g
            if time.time()>=DRAIN or time.time()+limit(g)>HALT-15 or (Z/'queue/drain-formal').exists():
                print('DRAIN',stamp(),t,key,g,flush=True)
                update('drained',errors)
                return
            if shutil.disk_usage(Z).free<4*2**30:
                update('storage guard',errors)
                return
            assert sha(GATE)==seal
            name=f'{t}/{key}/{g}'
            info=update(name,errors)
            print('DISPATCH',stamp(),name,info['completed'],info['eta_all'],flush=True)
            cmd=[sys.executable,'-u',str(N/'formal9.py'),'--one',t,key,g]
            trace=Z/'logs'/t/(key+'_'+g+'.log')
            trace.parent.mkdir(parents=True,exist_ok=True)
            with trace.open('ab') as f:
                f.write(('BEGIN '+stamp()+' '+seal+'\n').encode())
                r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
            if r.returncode!=0 or not (p/'complete.json').exists():
                err=dict(name=name,code=r.returncode,log=str(trace.relative_to(Z)),command=cmd)
                errors.append(err)
                atomic(Z/'interruptions'/t/(key+'_'+g+'.json'),err)
                print('INFRASTRUCTURE',stamp(),err,flush=True)
                update(None,errors)
                if len(errors)>=3:raise RuntimeError('three interruptions, inspect inputs before restarting')
                continue
            done=read(p/'complete.json')
            assert done['seal']==seal and read(p/'executed.json')['start']>=read(GATE)['created_epoch']
            same(t,key)
            info=update(None,errors)
            print('FINISHED',stamp(),name,round(done['wall_s'],2),done['result']['passed'],
                  info['quartets'],info['eta_all'],flush=True)
        if errors:raise RuntimeError('incomplete set '+t)
        for k in KEYS:
            if not (Z/'pairs'/t/(k+'.json')).is_file():same(t,k)
            assert (Z/'pairs'/t/(k+'.json')).is_file()
        print('SET_COMPLETE',t,stamp(),flush=True)
    info=update(None,errors)
    assert info['count']==160 and not errors
    print('SERIES_COMPLETE',stamp(),round(time.time()-t0),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--one',nargs=3)
    a=p.parse_args()
    if a.one:worker(*a.one)
    else:series()
