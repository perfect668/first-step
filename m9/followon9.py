"""Explicit future hand-off. Never scheduled. One four-pair batch at most.
Default action only prints the next incomplete records. Only the operator,
after the overnight job is stopped, may request a separate foreground run.
"""
import argparse,os,sys,subprocess,shutil,time,json
from pathlib import Path
from common9 import Z,N,read,sha,table
from queue9 import stamp,END,lock,atomic,ticks
from stream9 import draw,BLOCK,BATCH,MODES,matching

def next_records(lookup):
    n=0
    while True:
        keys=[f's92_{i:04d}' for i in range(n*BATCH,(n+1)*BATCH)]
        missing=[(k,m) for k in keys for m in MODES if not lookup(k,m)]
        if missing:return n,keys,missing
        n+=1

def child(key,mode,seal):
    from measurefit9 import measure
    from trial9 import run,finish
    from localfit9 import controller
    rem=read(Z/'current.json')
    assert rem['seal']==seal and [key,mode] in rem['missing']
    assert mode in MODES
    item=next(x for x in rem['records'] if x['id']==key)
    dest=Z/'measures'/key/(mode+'.json')
    p=Z/'episodes'/key/mode
    if dest.exists():
        assert sha(p/'complete.json')==read(dest)['row']['receipt']
        return
    if not (p/'complete.json').exists():
        if (p/'executed.json').exists():
            assert read(p/'executed.json')['seal']==seal
            finish(p)
        else:
            if p.exists():
                # Preserve unfinished worker bytes in this separate result tree.
                assert p.resolve().is_relative_to((Z/'episodes').resolve()) and not p.is_symlink()
                saved=Z/'interrupted'/key/(mode+'_'+str(time.time_ns()))
                saved.parent.mkdir(parents=True,exist_ok=True)
                p.rename(saved)
            with controller(mode=='fit'):run(p,item,'C',False,True,seal)
    dest.parent.mkdir(parents=True,exist_ok=True)
    measure(p,item,'supplement',mode,dest,seal)

def main(run=False):
    from variant9 import V,LOCK,PRE
    folder=Z.with_name(Z.name+'_manual')
    def lookup(k,m):
        for src in [V/'measures/supplement',folder/'measures']:
            p=src/k/(m+'.json')
            if p.is_file():return p
        return None
    batch,keys,missing=next_records(lookup)
    rows=draw((batch*BATCH)//BLOCK+1)[batch*BATCH:(batch+1)*BATCH]
    assert keys==[a['id'] for a in rows]
    note=dict(batch=batch+1,records=rows,missing=missing,seal=sha(LOCK),new_results=str(folder))
    print(json.dumps(note,ensure_ascii=False,indent=2),flush=True)
    if not run:return
    if time.time()<END:raise SystemExit('Overnight session still reserved. No new job.')
    closed=read(Z/'progress.json')
    if not closed.get('stopped') or closed['running']:raise SystemExit('Original session still active.')
    from variant9 import cheap
    from freeze9 import verify
    assert verify()==read(LOCK)['formal']
    assert cheap()==read(PRE)['treatment']==note['seal']
    if shutil.disk_usage(Z).free<4*2**30:raise SystemExit('Check available space before continuing')
    with lock(folder/'manual.lock'):
        assert (batch,keys,missing)==next_records(lookup)
        (folder/'lib').mkdir(exist_ok=True)
        lib=folder/'lib/separate9.so'
        if not lib.exists():shutil.copyfile(Z/'lib/separate9.so',lib)
        assert sha(lib)==sha(Z/'lib/separate9.so')
        for k,m in missing:
            rec=V/'supplement'/k/m
            own=folder/'episodes'/k/m
            if (rec/'executed.json').is_file() and not own.exists():
                # Never rerun a completed physical trajectory on a scoring failure.
                shutil.copytree(rec,own)
        atomic(folder/'current.json',dict(**note,start=stamp()))
        env=dict(os.environ,Z=str(folder))
        sock=folder/'eye.sock'
        if sock.exists():
            raise SystemExit('Manual socket already exists. Inspect the prior manual run.')
        with (folder/'vision.log').open('ab') as stream:
            eye=subprocess.Popen([os.environ['TRAIN_PY'],'-Bu',str(N/'eye9.py')],stdout=stream,
                                 stderr=subprocess.STDOUT,env=env)
            try:
                for i in range(180):
                    if eye.poll() is not None:raise RuntimeError('visual service stopped; inspect vision.log')
                    if sock.is_socket() and (folder/'eye.json').exists() and read(folder/'eye.json')['pid']==eye.pid:break
                    time.sleep(.5)
                else:raise TimeoutError('visual service')
                for k,m in missing:
                    with (folder/(k+'_'+m+'.log')).open('ab') as trace:
                        subprocess.run([sys.executable,'-Bu',__file__,'--child',k,m,note['seal']],env=env,
                                stdout=trace,stderr=subprocess.STDOUT,check=True)
                    print('Completed',stamp(),k,m,flush=True)
            finally:
                if eye.poll() is None:
                    eye.terminate()
                    try:eye.wait(timeout=12)
                    except subprocess.TimeoutExpired:eye.kill();eye.wait()
        results=[]
        for k in keys:
            a,b=[read(lookup(k,m))['row'] for m in MODES]
            for col in ('seed','initial','camera_start','mesh_start','seal'):assert a[col]==b[col]
            results.append(dict(key=k,stock_bound=a['first'],fit_bound=b['first'],stock_pass=a['passed'],
              fit_pass=b['passed'],outcome=matching([a['passed'],b['passed']]),old=a['receipt'],new=b['receipt']))
        out=folder/f'batch_{batch+1:03d}.csv'
        table(out,results)
        print('Paired results',out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group()
    g.add_argument('--next-batch',action='store_true',help='manually start one new foreground batch after the session')
    g.add_argument('--child',nargs=3,help=argparse.SUPPRESS)
    x=p.parse_args()
    if x.child:
        assert Z.name.endswith('_manual') and time.time()>=END
        child(*x.child)
    else:main(x.next_batch)
