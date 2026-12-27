"""M9.2: one fixed switch, full single-frame closed loops. One sim lane only."""
from pathlib import Path
import argparse,os,sys,time,subprocess,shutil
from common9 import N,Z,sha,read,load,hashes,M
from stream9 import MODES,DEVS,dev,draw,blockhash,BATCH,BLOCK,SEED
from queue9 import atomic,stamp,DRAIN,HALT,END,REVIEW,lock,note
from freeze9 import verify,GATE,files,libraries

V=Z/'revision'
LOCK=V/'lock.json'
PRE=V/'supplement.json'
STOCK='stock'
FIT='fit'
FOLDERS=('development','supplement')
SRC=('localfit9.py','stream9.py','variant9.py','fitchecks9.py')
def root(cohort,key,mode):
    assert cohort in FOLDERS and mode in MODES
    if cohort=='development':
        assert key in DEVS
        if mode==STOCK:
            from branch9 import path
            return path('first',key,'RGB')
    else:
        assert key.startswith('s92_') and len(key)==8 and key[4:].isdigit()
    return V/cohort/key/mode

def measurement(cohort,key,mode):
    return V/'measures'/cohort/key/(mode+'.json')

def gate():
    main=read(Z/'completed_m9.json')
    assert main['status']=='verified' and main['seal']==verify()
    if not LOCK.exists():
        assert time.time()<DRAIN
        ds=Z/'dev/m91/diagnosis'
        assert read(ds/'branch_summary.json')['counts']['branches']==26
        assert not any((V/'development').glob('*/fit/complete.json'))
        assert read(V/'validation/alignment_dev.json')['implementation']==sha(N/'localfit9.py')
        assert {r['key'] for r in read(V/'validation/alignment_dev.json')['observations']}==set(DEVS)
        meta=dict(utc8=stamp(),epoch=time.time(),formal=main['seal'],sources={k:sha(N/k) for k in SRC},
             treatment='First-pick near_plan only. 6x2 independent material line fits. Original geometry elsewhere.',
             design=dict(current_frame='top RGB',arm='C',mppi=False,disturb=False,
                         original='stock',variant='fit',from_empty=True,order=['stock','fit']),
             records=dev(),diagnosis={k:sha(ds/k) for k in ('branches.json','branch_summary.json','branch_pairs.csv')},
             baselines={k:sha(root('development',k,STOCK)/'complete.json') for k in DEVS},
             models=read(GATE)['models'],checked=sha(V/'validation/alignment_dev.json'),
             schedule=dict(seed=SEED,strata=BLOCK,batch=BATCH,limits=[12.,13.,.65],old_sha=sha(M/'split.json')))
        atomic(LOCK,meta)
    cheap()
    return sha(LOCK)

def cheap():
    g=read(LOCK)
    assert g['formal']==sha(GATE)
    assert g['sources']=={k:sha(N/k) for k in SRC}
    assert g['records']==dev() and g['schedule']['old_sha']==sha(M/'split.json')
    assert read(GATE)['source']==files() and read(GATE)['libraries']==libraries()
    return sha(LOCK)

def block(number,create=False):
    # The entire 20-placement block is persisted before its first pair.
    path=V/'blocks'/f'block_{number:03d}.json'
    rows=draw(number+1)[-BLOCK:]
    if create and not path.is_file():
        assert PRE.is_file() and time.time()<DRAIN
        atomic(path,dict(index=number,generated=stamp(),epoch=time.time(),stream=sha(PRE),rows=rows,hash=blockhash(rows)))
    b=read(path)
    assert b['rows']==rows and b['hash']==blockhash(rows) and b['stream']==sha(PRE)
    return b['rows']

def preregister():
    # This second receipt locks the variant after the matched development run.
    assert all(measurement('development',k,m).is_file() for k in DEVS for m in MODES)
    meta=dict(treatment=sha(LOCK),closure='original capture at both actual and RGB-estimated jaw',
       development={k+'/'+m:sha(measurement('development',k,m)) for k in DEVS for m in MODES},
       seed=SEED,block=BLOCK,batch=BATCH,block0=blockhash(draw(1)),
       rule='In deterministic order until the absolute dispatch fence. Finish both members when possible. No selection.',
       start_review=stamp(REVIEW),last_dispatch=stamp(DRAIN),deadline=stamp(END))
    if not PRE.exists():
        assert time.time()<DRAIN and not any((V/'supplement').glob('*/*/complete.json'))
        atomic(PRE,dict(**meta,time=stamp(),epoch=time.time()))
    assert all(read(PRE)[k]==v for k,v in meta.items())

def record(cohort,key):
    if cohort=='development':return next(r for r in dev() if r['id']==key)
    j=int(key[4:])
    r=block(j//BLOCK)[j%BLOCK]
    assert r['id']==key
    return r

def check_earlier(p,cohort,key,mode,seal):
    reused=cohort=='development' and mode==STOCK
    if reused:
        assert sha(p/'complete.json')==read(LOCK)['baselines'][key]
    else:
        assert read(p/'complete.json')['seal']==seal
        after=read(LOCK)['epoch']
        if cohort=='supplement':
            after=read(V/'blocks'/f'block_{int(key[4:])//BLOCK:03d}.json')['epoch']
            assert after>=read(PRE)['epoch']>=read(LOCK)['epoch']
        started=read(p/'executed.json')['start']
        assert after<=started<DRAIN

def single(cohort,key,mode):
    out=root(cohort,key,mode)
    dest=measurement(cohort,key,mode)
    guard=V/'locks'/cohort/(key+'-'+mode+'.lock')
    with lock(guard):
        seal=cheap()
        item=record(cohort,key)
        if not (out/'complete.json').is_file():
            assert not (cohort=='development' and mode==STOCK)
            from trial9 import run,finish
            if (out/'executed.json').is_file():
                assert read(out/'executed.json')['seal']==seal
                finish(out)
            else:
                if out.exists():
                    # Manual review before re-running a partial physics process.
                    raise RuntimeError('inspect interrupted working directory '+str(out))
                from localfit9 import controller
                with controller(mode==FIT):
                    if time.time()+2>=DRAIN:raise SystemExit(75)
                    run(out,item,'C',False,True,seal)
        check_earlier(out,cohort,key,mode,seal)
        if not dest.is_file():
            from measurefit9 import measure
            dest.parent.mkdir(parents=True,exist_ok=True)
            measure(out,item,cohort,mode,dest,seal)
        row=read(dest)['row']
        assert row['receipt']==sha(out/'complete.json') and row['seal']==seal
        note('MEASURED',cohort,key,mode,round(row['wall_s'],2),row['first'],row['passed'])

def launch(cohort,key,mode):
    if (measurement(cohort,key,mode)).is_file():return 0
    if time.time()+2>=DRAIN:return 75
    trace=V/'logs'/cohort/f'{key}_{mode}.log'
    trace.parent.mkdir(parents=True,exist_ok=True)
    cmd=[sys.executable,'-Bu',str(N/'variant9.py'),'one',cohort,key,mode]
    with trace.open('ab') as f:
        f.write(('BEGIN '+stamp()+' '+sha(LOCK)+'\n').encode())
        done=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
    if done.returncode not in (0,75):
        atomic(V/'interruptions'/cohort/(key+'_'+mode+'.json'),
                dict(time=stamp(),code=done.returncode,trace=str(trace),cmd=cmd))
    return done.returncode

def ready(cohort,key):
    return all(measurement(cohort,key,m).is_file() for m in MODES)

def check_pair(cohort,key):
    left,right=[read(measurement(cohort,key,m))['row'] for m in MODES]
    for k in ('seed','initial','camera_start','mesh_start','S0_pct','S0_stable','seal'):
        assert left[k]==right[k],(cohort,key,k,left[k],right[k])
    assert left['mode']==STOCK and right['mode']==FIT
    note('PAIR',cohort,key,'bound',left['first'],right['first'],'passed',left['passed'],right['passed'])

def series(cohort):
    from livefit9 import write,capacity
    with lock(V/'dispatch.lock'):
        assert time.time()<DRAIN
        seal=gate()
        if cohort=='supplement':preregister()
        note('READY',cohort,seal)
        issues=[]
        def stop(why):
            info=write(None,issues,why)
            note('DRAIN',why,info[cohort]['complete'],info[cohort]['pairs'],issues)
            if issues:raise SystemExit(2)
        index=0
        while True:
            if cohort=='development':
                if index>=len(DEVS):return stop('development_done')
                key=DEVS[index]
            else:
                key=f's92_{index:04d}'
            if ready(cohort,key):
                check_pair(cohort,key)
                index+=1
                continue
            counts=capacity()
            need=sum(not measurement(cohort,key,m).exists() and
                     not (root(cohort,key,m)/'complete.json').is_file() for m in MODES)
            if time.time()+max(3,need*counts['bound_s'])>=DRAIN-6 or (V/'pause').exists():return stop('time_or_pause')
            if shutil.disk_usage(Z).free<4*2**30:return stop('disk')
            if cohort=='supplement':
                if index%BLOCK==0:
                    assert hashes()==read(LOCK)['models']
                row=block(index//BLOCK,True)[index%BLOCK]
                assert row['id']==key
                batch=index//BATCH
                marker=V/'batches'/f'batch_{batch:03d}.json'
                if not marker.exists():
                    chosen=block(index//BLOCK)[index%BLOCK:index%BLOCK+BATCH]
                    assert index%BATCH==0 and len(chosen)==BATCH
                    atomic(marker,dict(index=batch,start=stamp(),epoch=time.time(),rows=chosen,stream=sha(PRE)))
                assert read(marker)['rows'][index%BATCH]==row
            for mode in MODES:
                if measurement(cohort,key,mode).is_file():continue
                if time.time()+counts['bound_s']>=DRAIN-6 or (V/'pause').exists():return stop('time_or_pause')
                code='/'.join((cohort,key,mode))
                note('START',code,counts)
                write(code,issues,'active')
                ret=launch(cohort,key,mode)
                if ret==75:return stop('deadline')
                if ret:
                    issues.append(code)
                    note('INFRA',code,ret)
                write(None,issues,'active')
                if len(issues)>=2:return stop('inspect_errors')
            if ready(cohort,key):check_pair(cohort,key)
            index+=1
            if cohort=='supplement' and index%BATCH==0:
                note('BATCH',index//BATCH,'complete through',key)
                if issues:return stop('inspect_errors')
                write(None,issues,'batch_done')

if __name__=='__main__':
    if sys.argv[1]=='one':single(*sys.argv[2:])
    else:
        assert sys.argv[1] in FOLDERS
        series(sys.argv[1])
